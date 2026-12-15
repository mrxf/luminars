//! Native Adobe Lightroom / Camera Raw (`.xmp`) Preset & Creative Profile importer.
//!
//! Supports both:
//! 1. **Lightroom / ACR Parameter Presets (`crs:PresetType="Normal"`)**:
//!    Maps Basic Tone, White Balance offsets, 8-band HSL Mixer, Parametric + RGB/R/G/B Point
//!    Tone Curves, 3-Way Color Grading / Split Toning, Camera Primary Calibration, Clarity,
//!    Texture, Sharpening, Denoise, Vignette, and Film Grain directly into a Luminars [`Recipe`].
//! 2. **Adobe Creative Profiles (`crs:PresetType="Look"`) with Embedded 16-bit 3D LUTs**:
//!    Decodes `crs:RGBTable` / `crs:Table_<UUID>` (Adobe Base85 + Zlib + 16-bit wrapping residual
//!    grid + primaries/gamma footer) into a standard sRGB Rec.709 [`Lut3D`] that can be rendered
//!    directly by Luminars CPU/WGSL backends or exported to Adobe `.cube`.

use crate::color::{linear_to_srgb, srgb_to_linear};
use crate::error::{LuminarsError, Result};
use crate::io::Lut3D;
use crate::recipe::Recipe;
use flate2::read::ZlibDecoder;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Exact 85-character alphabet used by Adobe Camera Raw / DNG SDK `crs:Table_*` encoding.
const ADOBE_B85_ALPHABET: &[u8; 85] =
    b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?`'|()[]{}@%$#";

/// Metadata extracted from an Adobe `.xmp` Preset or Creative Profile.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct XmpMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cluster: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub copyright: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub look_uuid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub look_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub look_amount: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rgb_table_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lut_primaries: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lut_gamma: Option<String>,
}

/// Complete parsed representation of an Adobe `.xmp` file.
#[derive(Debug, Clone)]
pub struct ParsedXmp {
    pub metadata: XmpMetadata,
    pub recipe: Recipe,
    pub embedded_lut: Option<Lut3D>,
    pub warnings: Vec<String>,
}

/// Parse an Adobe `.xmp` Preset or Creative Profile file from disk.
pub fn parse_xmp_file(path: &Path) -> Result<ParsedXmp> {
    let text = std::fs::read_to_string(path).map_err(|source| LuminarsError::Io {
        path: Some(path.to_path_buf()),
        source,
    })?;
    parse_xmp_str(&text)
}

/// Extract only the embedded 3D LUT from an Adobe Creative Profile `.xmp` file.
pub fn extract_lut_from_xmp_file(path: &Path) -> Result<Lut3D> {
    let parsed = parse_xmp_file(path)?;
    parsed.embedded_lut.ok_or_else(|| {
        LuminarsError::InvalidLut(format!(
            "XMP file {} does not contain an embedded crs:RGBTable 3D LUT",
            path.display()
        ))
    })
}

/// Scan sibling `.xmp` files in `dir` for a Creative Profile whose `crs:UUID` matches `target_uuid`.
pub fn find_companion_profile_by_uuid(dir: &Path, target_uuid: &str) -> Option<PathBuf> {
    let target = target_uuid.trim();
    if target.is_empty() {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        let is_xmp = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("xmp"));
        if !is_xmp || !p.is_file() {
            continue;
        }
        if let Ok(text) = std::fs::read_to_string(&p) {
            let root_attrs = parse_root_description_attrs(&text);
            if let Some(uuid) = root_attrs.get("UUID")
                && uuid.eq_ignore_ascii_case(target)
                && root_attrs.contains_key("RGBTable")
            {
                return Some(p);
            }
        }
    }
    None
}

/// Parse an Adobe `.xmp` XML string into a [`Recipe`], optional embedded [`Lut3D`], and metadata.
pub fn parse_xmp_str(xml: &str) -> Result<ParsedXmp> {
    let root_attrs = parse_root_description_attrs(xml);
    if root_attrs.is_empty() {
        return Err(LuminarsError::InvalidRecipe(
            "no Adobe crs: attributes found in XMP document".into(),
        ));
    }

    let mut metadata = XmpMetadata {
        name: extract_localized_tag(xml, "crs:Name"),
        group: extract_localized_tag(xml, "crs:Group"),
        cluster: root_attrs.get("Cluster").filter(|s| !s.is_empty()).cloned(),
        preset_type: root_attrs
            .get("PresetType")
            .filter(|s| !s.is_empty())
            .cloned(),
        uuid: root_attrs.get("UUID").filter(|s| !s.is_empty()).cloned(),
        copyright: root_attrs
            .get("Copyright")
            .filter(|s| !s.is_empty())
            .cloned(),
        rgb_table_id: root_attrs
            .get("RGBTable")
            .filter(|s| !s.is_empty())
            .cloned(),
        ..Default::default()
    };

    // Parse optional <crs:Look> companion profile reference
    if let Some(look_block) = extract_tag_inner(xml, "crs:Look") {
        let look_attrs = parse_first_description_attrs(look_block);
        metadata.look_uuid = look_attrs.get("UUID").filter(|s| !s.is_empty()).cloned();
        metadata.look_name = look_attrs.get("Name").filter(|s| !s.is_empty()).cloned();
        metadata.look_amount = look_attrs.get("Amount").and_then(|v| parse_f32(v));
    }

    let mut warnings = Vec::new();
    let mut recipe = Recipe::default();

    // Helpful provenance note
    if let Some(name) = &metadata.name {
        recipe.note = Some(format!("Imported from Adobe XMP: {name}"));
    }

    let get_f = |key: &str| -> Option<f32> { root_attrs.get(key).and_then(|v| parse_f32(v)) };

    // ---- Basic Tone & White Balance ----
    if let Some(v) = get_f("Exposure2012") {
        recipe.color.exposure = v.clamp(-5.0, 5.0);
    }
    if let Some(v) = get_f("IncrementalTemperature") {
        recipe.color.temp_offset = (v * 15.0).clamp(-2000.0, 2000.0);
    }
    if let Some(v) = get_f("IncrementalTint") {
        recipe.color.tint = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Contrast2012") {
        recipe.color.contrast = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Highlights2012") {
        recipe.color.highlights = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Shadows2012") {
        recipe.color.shadows = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Whites2012") {
        recipe.color.whites = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Blacks2012") {
        recipe.color.blacks = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Dehaze") {
        recipe.color.dehaze = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Vibrance") {
        recipe.color.vibrance = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Saturation") {
        recipe.color.saturation = (v / 100.0).clamp(-1.0, 1.0);
    }

    // ---- 8-Band HSL Color Mixer ----
    let map_hsl = |suffix: &str| -> crate::recipe::HslBand {
        let hue = get_f(&format!("HueAdjustment{suffix}"))
            .map(|v| (v * 0.30).clamp(-30.0, 30.0))
            .unwrap_or(0.0);
        let saturation = get_f(&format!("SaturationAdjustment{suffix}"))
            .map(|v| (v / 100.0).clamp(-1.0, 1.0))
            .unwrap_or(0.0);
        let luminance = get_f(&format!("LuminanceAdjustment{suffix}"))
            .map(|v| (v / 100.0).clamp(-1.0, 1.0))
            .unwrap_or(0.0);
        crate::recipe::HslBand {
            hue,
            saturation,
            luminance,
        }
    };
    recipe.color.hsl.red = map_hsl("Red");
    recipe.color.hsl.orange = map_hsl("Orange");
    recipe.color.hsl.yellow = map_hsl("Yellow");
    recipe.color.hsl.green = map_hsl("Green");
    recipe.color.hsl.aqua = map_hsl("Aqua");
    recipe.color.hsl.blue = map_hsl("Blue");
    recipe.color.hsl.purple = map_hsl("Purple");
    recipe.color.hsl.magenta = map_hsl("Magenta");

    // ---- Parametric & Point Tone Curves ----
    if let Some(v) = get_f("ParametricHighlights") {
        recipe.color.tone_curve.highlights = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("ParametricLights") {
        recipe.color.tone_curve.lights = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("ParametricDarks") {
        recipe.color.tone_curve.darks = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("ParametricShadows") {
        recipe.color.tone_curve.shadows = (v / 100.0).clamp(-1.0, 1.0);
    }

    if let Some(pts) = extract_curve_points(xml, "crs:ToneCurvePV2012") {
        recipe.color.tone_curve.rgb = pts;
    }
    if let Some(pts) = extract_curve_points(xml, "crs:ToneCurvePV2012Red") {
        recipe.color.tone_curve.red = pts;
    }
    if let Some(pts) = extract_curve_points(xml, "crs:ToneCurvePV2012Green") {
        recipe.color.tone_curve.green = pts;
    }
    if let Some(pts) = extract_curve_points(xml, "crs:ToneCurvePV2012Blue") {
        recipe.color.tone_curve.blue = pts;
    }

    // ---- 3-Way Color Grading / Split Toning ----
    if let Some(v) = get_f("SplitToningShadowHue") {
        recipe.color.color_grading.shadows.hue = v.rem_euclid(360.0);
    }
    if let Some(v) = get_f("SplitToningShadowSaturation") {
        recipe.color.color_grading.shadows.saturation = (v / 100.0).clamp(0.0, 1.0);
    }
    if let Some(v) = get_f("ColorGradeShadowLum") {
        recipe.color.color_grading.shadows.luminance = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("ColorGradeMidtoneHue") {
        recipe.color.color_grading.midtones.hue = v.rem_euclid(360.0);
    }
    if let Some(v) = get_f("ColorGradeMidtoneSat") {
        recipe.color.color_grading.midtones.saturation = (v / 100.0).clamp(0.0, 1.0);
    }
    if let Some(v) = get_f("ColorGradeMidtoneLum") {
        recipe.color.color_grading.midtones.luminance = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("SplitToningHighlightHue") {
        recipe.color.color_grading.highlights.hue = v.rem_euclid(360.0);
    }
    if let Some(v) = get_f("SplitToningHighlightSaturation") {
        recipe.color.color_grading.highlights.saturation = (v / 100.0).clamp(0.0, 1.0);
    }
    if let Some(v) = get_f("ColorGradeHighlightLum") {
        recipe.color.color_grading.highlights.luminance = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("SplitToningBalance") {
        recipe.color.color_grading.balance = (v / 100.0).clamp(-1.0, 1.0);
    }

    // ---- Camera Primary Calibration ----
    if let Some(v) = get_f("ShadowTint") {
        recipe.color.calibration.shadow_tint = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("RedHue") {
        recipe.color.calibration.red_hue = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("RedSaturation") {
        recipe.color.calibration.red_saturation = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("GreenHue") {
        recipe.color.calibration.green_hue = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("GreenSaturation") {
        recipe.color.calibration.green_saturation = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("BlueHue") {
        recipe.color.calibration.blue_hue = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("BlueSaturation") {
        recipe.color.calibration.blue_saturation = (v / 100.0).clamp(-1.0, 1.0);
    }

    // ---- Detail Panel ----
    if let Some(v) = get_f("Clarity2012") {
        recipe.detail.clarity = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Texture") {
        recipe.detail.texture = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("Sharpness") {
        // ACR default baseline is often 40 even in Look profiles with zero sharpening intent;
        // scale smoothly [0..150] -> [0.0..1.5] only for Normal presets or non-zero overrides.
        let is_look = metadata
            .preset_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("Look"));
        if !is_look && v > 0.0 {
            recipe.detail.sharpening.amount = (v / 100.0).clamp(0.0, 1.5);
        }
    }
    if let Some(v) = get_f("SharpenEdgeMasking") {
        recipe.detail.sharpening.masking = (v / 100.0).clamp(0.0, 1.0);
    }
    if let Some(v) = get_f("LuminanceSmoothing") {
        recipe.detail.denoise.luminance = (v / 100.0).clamp(0.0, 1.0);
    }
    if let Some(v) = get_f("ColorNoiseReduction") {
        recipe.detail.denoise.color = (v / 100.0).clamp(0.0, 1.0);
    }

    // ---- Effects Panel (Vignette & Film Grain) ----
    if let Some(v) = get_f("PostCropVignetteAmount") {
        recipe.effects.vignette.amount = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("PostCropVignetteMidpoint") {
        recipe.effects.vignette.midpoint = (v / 100.0).clamp(0.0, 1.0);
    }
    if let Some(v) = get_f("PostCropVignetteFeather") {
        recipe.effects.vignette.feather = (v / 100.0).clamp(0.1, 1.0);
    }
    if let Some(v) = get_f("PostCropVignetteRoundness") {
        recipe.effects.vignette.roundness = (v / 100.0).clamp(-1.0, 1.0);
    }
    if let Some(v) = get_f("GrainAmount") {
        recipe.effects.grain.amount = (v / 100.0).clamp(0.0, 1.0);
    }
    if let Some(v) = get_f("GrainSize") {
        recipe.effects.grain.size = (0.5 + (v.clamp(0.0, 100.0) / 100.0) * 2.5).clamp(0.5, 3.0);
    }
    if let Some(v) = get_f("GrainFrequency") {
        recipe.effects.grain.roughness = (v / 100.0).clamp(0.0, 1.0);
    }

    // ---- Embedded 3D LUT (`crs:RGBTable` -> `crs:Table_<ID>`) ----
    let mut embedded_lut = None;
    if let Some(table_id) = &metadata.rgb_table_id {
        let key = format!("Table_{table_id}");
        if let Some(encoded) = root_attrs.get(&key) {
            let (mut lut, prim_name, gamma_name) = decode_adobe_rgb_table(encoded)?;
            lut.title = metadata
                .name
                .clone()
                .or_else(|| Some(format!("Adobe XMP RGBTable {table_id}")));
            metadata.lut_primaries = Some(prim_name.to_string());
            metadata.lut_gamma = Some(gamma_name.to_string());
            embedded_lut = Some(lut);
        } else {
            warnings.push(format!(
                "XMP declared crs:RGBTable={table_id} but matching crs:{key} payload was not found."
            ));
        }
    }

    // Warn if the XMP contains non-zero local mask adjustments that aren't mapped to global Recipe
    if has_active_local_corrections(xml) {
        warnings.push(
            "XMP contains active localized gradient/brush masks; global color/curve/HSL/LUT settings were imported, localized masks were skipped."
                .into(),
        );
    }

    recipe.validate()?;

    Ok(ParsedXmp {
        metadata,
        recipe,
        embedded_lut,
        warnings,
    })
}

/// Decode an Adobe Base85-encoded string (`crs:Table_*` format: 4-byte LE groups packed LSB-first).
pub fn decode_adobe_base85(encoded: &str) -> Result<Vec<u8>> {
    let mut lookup = [255u8; 128];
    for (i, &ch) in ADOBE_B85_ALPHABET.iter().enumerate() {
        lookup[ch as usize] = i as u8;
    }

    let cleaned: Vec<u8> = encoded
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return Err(LuminarsError::InvalidLut(
            "empty Adobe Base85 RGBTable payload".into(),
        ));
    }

    let mut out = Vec::with_capacity((cleaned.len() * 4) / 5 + 4);
    let mut i = 0usize;
    while i < cleaned.len() {
        let rem = (cleaned.len() - i).min(5);
        if rem < 2 {
            return Err(LuminarsError::InvalidLut(
                "truncated trailing Adobe Base85 quantum".into(),
            ));
        }
        let mut val = 0u64;
        let mut mul = 1u64;
        for j in 0..rem {
            let byte = cleaned[i + j];
            if byte >= 128 || lookup[byte as usize] == 255 {
                return Err(LuminarsError::InvalidLut(format!(
                    "invalid Adobe Base85 character '{}' at offset {}",
                    byte as char,
                    i + j
                )));
            }
            val += lookup[byte as usize] as u64 * mul;
            mul *= 85;
        }
        if val > u32::MAX as u64 {
            return Err(LuminarsError::InvalidLut(
                "Adobe Base85 quantum overflowed u32".into(),
            ));
        }
        let bytes = (val as u32).to_le_bytes();
        out.extend_from_slice(&bytes[..(rem - 1)]);
        i += rem;
    }
    Ok(out)
}

/// Decode an Adobe `crs:Table_*` payload into an sRGB Rec.709 [`Lut3D`].
///
/// Returns `(lut, primaries_label, gamma_label)`.
pub fn decode_adobe_rgb_table(encoded: &str) -> Result<(Lut3D, &'static str, &'static str)> {
    let decoded = decode_adobe_base85(encoded)?;
    if decoded.len() < 8 {
        return Err(LuminarsError::InvalidLut(
            "Adobe RGBTable payload too short for length header + zlib stream".into(),
        ));
    }

    let expected_uncomp = u32::from_le_bytes(decoded[0..4].try_into().unwrap()) as usize;
    let mut decoder = ZlibDecoder::new(&decoded[4..]);
    let mut raw = Vec::with_capacity(expected_uncomp);
    decoder
        .read_to_end(&mut raw)
        .map_err(|e| LuminarsError::InvalidLut(format!("Adobe RGBTable zlib inflate failed: {e}")))?;

    if raw.len() < 16 {
        return Err(LuminarsError::InvalidLut(
            "decompressed Adobe RGBTable shorter than 16-byte header".into(),
        ));
    }

    let _version = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let _method = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    let dimensions = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let divisions = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;

    if dimensions != 3 || !(2..=65).contains(&divisions) {
        return Err(LuminarsError::InvalidLut(format!(
            "unsupported Adobe RGBTable dimensions={dimensions}, divisions={divisions}"
        )));
    }

    let n = divisions;
    let data_bytes = n * n * n * 6;
    if raw.len() < 16 + data_bytes {
        return Err(LuminarsError::InvalidLut(format!(
            "Adobe RGBTable truncated: expected at least {} bytes, got {}",
            16 + data_bytes,
            raw.len()
        )));
    }

    // Reconstruct absolute RGB values in .cube R-fastest order `(b * N + g) * N + r`
    // from Adobe's B-fastest `(r * N + g) * N + b` 16-bit wrapping residual encoding.
    let mut native_table = vec![[0.0f32; 3]; n * n * n];
    let max_idx = (n - 1) as f32;
    let payload = &raw[16..16 + data_bytes];

    for r in 0..n {
        let id_r = ((r as f32 / max_idx) * 65535.0).round() as u16;
        for g in 0..n {
            let id_g = ((g as f32 / max_idx) * 65535.0).round() as u16;
            for b in 0..n {
                let id_b = ((b as f32 / max_idx) * 65535.0).round() as u16;
                let src_idx = ((r * n + g) * n + b) * 6;
                let dr = u16::from_le_bytes([payload[src_idx], payload[src_idx + 1]]);
                let dg = u16::from_le_bytes([payload[src_idx + 2], payload[src_idx + 3]]);
                let db = u16::from_le_bytes([payload[src_idx + 4], payload[src_idx + 5]]);

                let out_r = id_r.wrapping_add(dr) as f32 / 65535.0;
                let out_g = id_g.wrapping_add(dg) as f32 / 65535.0;
                let out_b = id_b.wrapping_add(db) as f32 / 65535.0;

                let dst_idx = (b * n + g) * n + r;
                native_table[dst_idx] = [out_r, out_g, out_b];
            }
        }
    }

    // Parse optional 28-byte color space footer
    let footer = &raw[16 + data_bytes..];
    let (primaries, gamma) = if footer.len() >= 8 {
        (
            u32::from_le_bytes(footer[0..4].try_into().unwrap()),
            u32::from_le_bytes(footer[4..8].try_into().unwrap()),
        )
    } else {
        (0u32, 1u32)
    };

    let prim_label = match primaries {
        0 => "sRGB / Rec.709",
        1 => "Adobe RGB (1998)",
        2 => "ProPhoto RGB",
        3 => "Display P3",
        _ => "Unknown (treated as sRGB)",
    };
    let gamma_label = match gamma {
        0 => "Linear",
        1 => "sRGB",
        2 => "ProPhoto 1.8",
        _ => "Unknown (treated as sRGB)",
    };

    let native_lut = Lut3D {
        title: None,
        size: n,
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        table: native_table,
    };

    // Fast path: already sRGB primaries + sRGB gamma
    if primaries == 0 && gamma == 1 {
        return Ok((native_lut, prim_label, gamma_label));
    }

    // Convert non-sRGB / linear Creative Profiles onto an sRGB Rec.709 lattice so
    // Luminars CPU/WGSL backends and exported .cube files render accurately.
    let mut srgb_table = Vec::with_capacity(n * n * n);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let srgb_in = [r as f32 / max_idx, g as f32 / max_idx, b as f32 / max_idx];
                let lin_rec709 = [
                    srgb_to_linear(srgb_in[0]),
                    srgb_to_linear(srgb_in[1]),
                    srgb_to_linear(srgb_in[2]),
                ];
                let lin_target = rec709_to_primaries(lin_rec709, primaries);
                let enc_target = [
                    encode_lut_gamma(lin_target[0], gamma),
                    encode_lut_gamma(lin_target[1], gamma),
                    encode_lut_gamma(lin_target[2], gamma),
                ];
                let mapped_enc = native_lut.sample(enc_target);
                let mapped_lin_target = [
                    decode_lut_gamma(mapped_enc[0], gamma),
                    decode_lut_gamma(mapped_enc[1], gamma),
                    decode_lut_gamma(mapped_enc[2], gamma),
                ];
                let mapped_lin_rec709 = primaries_to_rec709(mapped_lin_target, primaries);
                srgb_table.push([
                    linear_to_srgb(mapped_lin_rec709[0]),
                    linear_to_srgb(mapped_lin_rec709[1]),
                    linear_to_srgb(mapped_lin_rec709[2]),
                ]);
            }
        }
    }

    Ok((
        Lut3D {
            title: None,
            size: n,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            table: srgb_table,
        },
        prim_label,
        gamma_label,
    ))
}

#[inline]
fn encode_lut_gamma(lin: f32, gamma_code: u32) -> f32 {
    let x = lin.clamp(0.0, 1.0);
    match gamma_code {
        0 => x,
        2 => {
            // ProPhoto / ROMM RGB 1.8 transfer curve
            if x < 1.0 / 512.0 {
                x * 16.0
            } else {
                x.powf(1.0 / 1.8)
            }
        }
        _ => linear_to_srgb(x),
    }
}

#[inline]
fn decode_lut_gamma(enc: f32, gamma_code: u32) -> f32 {
    let x = enc.clamp(0.0, 1.0);
    match gamma_code {
        0 => x,
        2 => {
            if x < 16.0 / 512.0 {
                x / 16.0
            } else {
                x.powf(1.8)
            }
        }
        _ => srgb_to_linear(x),
    }
}

#[inline]
fn mat3_mul(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2]).clamp(0.0, 1.0),
        (m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2]).clamp(0.0, 1.0),
        (m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]).clamp(0.0, 1.0),
    ]
}

fn rec709_to_primaries(rgb: [f32; 3], primaries: u32) -> [f32; 3] {
    match primaries {
        1 => {
            // Linear Rec.709 (D65) -> Linear Adobe RGB (1998, D65)
            const M: [[f32; 3]; 3] = [
                [0.715146, 0.284856, 0.000000],
                [0.000000, 1.000000, 0.000000],
                [0.000000, 0.041166, 0.958839],
            ];
            mat3_mul(M, rgb)
        }
        2 => {
            // Linear Rec.709 (D65) -> Linear ProPhoto RGB (Bradford-adapted D50)
            const M: [[f32; 3]; 3] = [
                [0.529317, 0.330092, 0.140588],
                [0.098368, 0.873465, 0.028169],
                [0.016879, 0.117663, 0.865457],
            ];
            mat3_mul(M, rgb)
        }
        3 => {
            // Linear Rec.709 (D65) -> Linear Display P3 (D65)
            const M: [[f32; 3]; 3] = [
                [0.822462, 0.177538, 0.000000],
                [0.033194, 0.966806, 0.000000],
                [0.017083, 0.072397, 0.910520],
            ];
            mat3_mul(M, rgb)
        }
        _ => rgb,
    }
}

fn primaries_to_rec709(rgb: [f32; 3], primaries: u32) -> [f32; 3] {
    match primaries {
        1 => {
            // Linear Adobe RGB (1998) -> Linear Rec.709
            const M: [[f32; 3]; 3] = [
                [1.398355, -0.398355, 0.000000],
                [0.000000, 1.000000, 0.000000],
                [0.000000, -0.042934, 1.042934],
            ];
            mat3_mul(M, rgb)
        }
        2 => {
            // Linear ProPhoto RGB (D50) -> Linear Rec.709 (Bradford-adapted D65)
            const M: [[f32; 3]; 3] = [
                [2.034193, -0.727420, -0.306766],
                [-0.228811, 1.231729, -0.002922],
                [-0.008565, -0.153273, 1.161839],
            ];
            mat3_mul(M, rgb)
        }
        3 => {
            // Linear Display P3 -> Linear Rec.709
            const M: [[f32; 3]; 3] = [
                [1.224940, -0.224940, 0.000000],
                [-0.042057, 1.042057, 0.000000],
                [-0.019638, -0.078636, 1.098274],
            ];
            mat3_mul(M, rgb)
        }
        _ => rgb,
    }
}

// ---- Lightweight Adobe XMP CRS XML Helpers ----

fn parse_root_description_attrs(xml: &str) -> HashMap<String, String> {
    parse_first_description_attrs(xml)
}

fn parse_first_description_attrs(xml: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(start) = xml.find("<rdf:Description") else {
        return map;
    };
    let rest = &xml[start..];
    let Some(tag_end) = find_xml_tag_end(rest) else {
        return map;
    };
    let header = &rest[..tag_end];
    extract_crs_attrs(header, &mut map);
    map
}

fn find_xml_tag_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut quote: Option<u8> = None;
    for (i, &b) in bytes.iter().enumerate() {
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => {
                if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    return Some(i);
                }
            }
        }
    }
    None
}

fn extract_crs_attrs(tag: &str, out: &mut HashMap<String, String>) {
    let bytes = tag.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(rel) = tag[i..].find("crs:") {
            let name_start = i + rel + 4;
            let mut j = name_start;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
            {
                j += 1;
            }
            let attr_name = &tag[name_start..j];
            // Skip whitespace before '='
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let q = bytes[j];
                    j += 1;
                    let val_start = j;
                    while j < bytes.len() && bytes[j] != q {
                        j += 1;
                    }
                    let val = unescape_xml(&tag[val_start..j]);
                    if !attr_name.is_empty() {
                        out.insert(attr_name.to_string(), val);
                    }
                    i = (j + 1).min(bytes.len());
                    continue;
                }
            }
            i = j.max(i + 1);
        } else {
            break;
        }
    }
}

fn extract_tag_inner<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let start = xml.find(&open)?;
    let after_open = &xml[start..];
    let gt = find_xml_tag_end(after_open)?;
    if after_open[..gt].ends_with('/') {
        return None;
    }
    let body_start = start + gt + 1;
    let body_end = body_start + xml[body_start..].find(&close)?;
    Some(&xml[body_start..body_end])
}

fn extract_localized_tag(xml: &str, tag: &str) -> Option<String> {
    let inner = extract_tag_inner(xml, tag)?;
    let li_start = inner.find("<rdf:li")?;
    let after_li = &inner[li_start..];
    let gt = find_xml_tag_end(after_li)?;
    if after_li[..gt].ends_with('/') {
        return None;
    }
    let val_start = li_start + gt + 1;
    let val_end = val_start + inner[val_start..].find("</rdf:li>")?;
    let text = unescape_xml(inner[val_start..val_end].trim());
    if text.is_empty() { None } else { Some(text) }
}

fn extract_curve_points(xml: &str, tag: &str) -> Option<Vec<[f32; 2]>> {
    let inner = extract_tag_inner(xml, tag)?;
    let mut pts = Vec::new();
    let mut cursor = inner;
    while let Some(li_pos) = cursor.find("<rdf:li>") {
        let after = &cursor[li_pos + 8..];
        let Some(end_pos) = after.find("</rdf:li>") else {
            break;
        };
        let pair = after[..end_pos].trim();
        let mut parts = pair.split(',');
        if let (Some(xs), Some(ys)) = (parts.next(), parts.next())
            && let (Some(x), Some(y)) = (parse_f32(xs), parse_f32(ys))
        {
            pts.push([(x / 255.0).clamp(0.0, 1.0), (y / 255.0).clamp(0.0, 1.0)]);
        }
        cursor = &after[end_pos + 9..];
    }

    if pts.len() < 2 {
        return None;
    }
    // Skip pure linear identity curves `[(0, 0), (1, 1)]`
    if pts.len() == 2
        && pts[0][0].abs() < 1e-4
        && pts[0][1].abs() < 1e-4
        && (pts[1][0] - 1.0).abs() < 1e-4
        && (pts[1][1] - 1.0).abs() < 1e-4
    {
        return None;
    }
    pts.truncate(32);
    Some(pts)
}

fn has_active_local_corrections(xml: &str) -> bool {
    for tag in [
        "crs:CircularGradientBasedCorrections",
        "crs:GradientBasedCorrections",
        "crs:PaintBasedCorrections",
        "crs:MaskGroupBasedCorrections",
    ] {
        if let Some(block) = extract_tag_inner(xml, tag) {
            let mut attrs = HashMap::new();
            extract_crs_attrs(block, &mut attrs);
            for (k, v) in &attrs {
                if k.starts_with("Local")
                    && !k.contains("Hue")
                    && let Some(num) = parse_f32(v)
                    && num.abs() > 1e-4
                {
                    return true;
                }
            }
        }
    }
    false
}

fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

fn parse_f32(s: &str) -> Option<f32> {
    s.trim().parse::<f32>().ok().filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    fn encode_adobe_base85(data: &[u8]) -> String {
        let mut out = String::new();
        let mut i = 0;
        while i < data.len() {
            let rem = (data.len() - i).min(4);
            let mut buf = [0u8; 4];
            buf[..rem].copy_from_slice(&data[i..i + rem]);
            let mut val = u32::from_le_bytes(buf) as u64;
            for _ in 0..(rem + 1) {
                out.push(ADOBE_B85_ALPHABET[(val % 85) as usize] as char);
                val /= 85;
            }
            i += rem;
        }
        out
    }

    #[test]
    fn adobe_base85_and_rgb_table_roundtrip() {
        // Synthesize a 4x4x4 warm Adobe RGBTable in sRGB space
        let n = 4usize;
        let max_idx = (n - 1) as f32;
        let mut raw = Vec::new();
        raw.extend_from_slice(&1u32.to_le_bytes()); // version
        raw.extend_from_slice(&1u32.to_le_bytes()); // method
        raw.extend_from_slice(&3u32.to_le_bytes()); // dims
        raw.extend_from_slice(&(n as u32).to_le_bytes()); // divisions

        for r in 0..n {
            let id_r = ((r as f32 / max_idx) * 65535.0).round() as u16;
            for g in 0..n {
                let id_g = ((g as f32 / max_idx) * 65535.0).round() as u16;
                for b in 0..n {
                    let id_b = ((b as f32 / max_idx) * 65535.0).round() as u16;
                    let tgt_r = (((r as f32 / max_idx) * 1.05 + 0.04).min(1.0) * 65535.0).round() as u16;
                    let tgt_g = id_g;
                    let tgt_b = (((b as f32 / max_idx) * 0.85).min(1.0) * 65535.0).round() as u16;
                    raw.extend_from_slice(&tgt_r.wrapping_sub(id_r).to_le_bytes());
                    raw.extend_from_slice(&tgt_g.wrapping_sub(id_g).to_le_bytes());
                    raw.extend_from_slice(&tgt_b.wrapping_sub(id_b).to_le_bytes());
                }
            }
        }
        // 28-byte footer: primaries=0 (sRGB), gamma=1 (sRGB)
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&[0u8; 16]);
        raw.extend_from_slice(&2.0f32.to_le_bytes());

        let mut enc_z = ZlibEncoder::new(Vec::new(), Compression::default());
        enc_z.write_all(&raw).unwrap();
        let compressed = enc_z.finish().unwrap();

        let mut payload = Vec::with_capacity(4 + compressed.len());
        payload.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        payload.extend_from_slice(&compressed);

        let b85 = encode_adobe_base85(&payload);
        let (lut, prim, gamma) = decode_adobe_rgb_table(&b85).unwrap();
        assert_eq!(lut.size, 4);
        assert_eq!(prim, "sRGB / Rec.709");
        assert_eq!(gamma, "sRGB");

        let mid = lut.sample([0.5, 0.5, 0.5]);
        assert!((mid[0] - 0.565).abs() < 0.01, "got {mid:?}");
        assert!((mid[1] - 0.500).abs() < 0.01, "got {mid:?}");
        assert!((mid[2] - 0.425).abs() < 0.01, "got {mid:?}");
    }

    #[test]
    fn parse_lightroom_xmp_preset_maps_all_panels() {
        let sample = r#"
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:PresetType="Normal"
   crs:UUID="1111222233334444"
   crs:Contrast2012="+15"
   crs:Highlights2012="-25"
   crs:Shadows2012="+20"
   crs:Dehaze="-10"
   crs:Vibrance="+30"
   crs:HueAdjustmentBlue="+10"
   crs:LuminanceAdjustmentBlue="-20"
   crs:SplitToningShadowHue="180"
   crs:SplitToningShadowSaturation="12"
   crs:RedHue="+5"
   crs:GreenSaturation="-10"
   crs:GrainAmount="25"
   crs:GrainSize="50">
   <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Test Film</rdf:li></rdf:Alt></crs:Name>
   <crs:ToneCurvePV2012>
    <rdf:Seq>
     <rdf:li>0, 8</rdf:li>
     <rdf:li>128, 134</rdf:li>
     <rdf:li>255, 240</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;

        let parsed = parse_xmp_str(sample).unwrap();
        assert_eq!(parsed.metadata.name.as_deref(), Some("Test Film"));
        assert!((parsed.recipe.color.contrast - 0.15).abs() < 1e-4);
        assert!((parsed.recipe.color.highlights + 0.25).abs() < 1e-4);
        assert!((parsed.recipe.color.hsl.blue.hue - 3.0).abs() < 1e-4);
        assert!((parsed.recipe.color.hsl.blue.luminance + 0.20).abs() < 1e-4);
        assert!((parsed.recipe.color.calibration.red_hue - 0.05).abs() < 1e-4);
        assert!((parsed.recipe.color.calibration.green_saturation + 0.10).abs() < 1e-4);
        assert_eq!(parsed.recipe.color.tone_curve.rgb.len(), 3);
        assert!((parsed.recipe.effects.grain.amount - 0.25).abs() < 1e-4);
        assert!(parsed.warnings.is_empty());
    }
}
