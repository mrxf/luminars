//! Versioned, AI-friendly declarative retouching recipe schema.
//!
//! Every spatial parameter in a [`Recipe`] is **resolution-independent** (normalized
//! to image short edge or semantic face scale) so preview renders at 1200px match
//! 60MP full-resolution exports.

use crate::error::{LuminarsError, Result};
use crate::inspection::NormalizedRect;
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const RECIPE_SCHEMA_VERSION: u32 = 1;

/// Top-level declarative retouching recipe generated or edited by an AI Agent.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct Recipe {
    /// Schema version for forward compatibility (current: 1).
    pub schema_version: u32,
    /// Optional human/agent note describing the aesthetic intent of this recipe.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Basic tone, white balance, 8-channel HSL mixer, tone curve, color grading, and 3D LUT.
    pub color: ColorPipeline,
    /// Presence & detail controls: clarity, texture, edge-masked sharpening, and luma/chroma denoise.
    pub detail: DetailPipeline,
    /// Semantic skin smoothing, texture retention, and localized portrait enhancement.
    pub retouch: RetouchPipeline,
    /// Semantic facial geometry warping (applied via smooth inverse displacement field).
    pub liquify: LiquifyPipeline,
    /// Semantic body & posture reshaping (waist, thighs, calves, leg length, chest, arms, head/neck/shoulders, collarbone).
    #[serde(default)]
    pub body_reshape: BodyReshapePipeline,
    /// 2D procedural & content-driven portrait makeup (lipstick, blush, eyeshadow).
    #[serde(default)]
    pub makeup: MakeupPipeline,
    /// Subject-level portrait overrides & feature protection (multi-person retouching).
    #[serde(default)]
    pub portrait: PortraitPipeline,
    /// Non-destructive overlay/generated layers composited in order with mask & opacity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<LayerSpec>,
    /// Framing & transform: crop, horizon straightening, 90-degree rotation, and flips.
    pub geometry: GeometryPipeline,
    /// Post-crop optical/film effects: vignette and deterministic film grain.
    pub effects: EffectsPipeline,
    /// Export configuration (bit depth, JPEG quality).
    pub output: OutputOptions,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            schema_version: RECIPE_SCHEMA_VERSION,
            note: None,
            color: ColorPipeline::default(),
            detail: DetailPipeline::default(),
            retouch: RetouchPipeline::default(),
            liquify: LiquifyPipeline::default(),
            body_reshape: BodyReshapePipeline::default(),
            makeup: MakeupPipeline::default(),
            portrait: PortraitPipeline::default(),
            layers: Vec::new(),
            geometry: GeometryPipeline::default(),
            effects: EffectsPipeline::default(),
            output: OutputOptions::default(),
        }
    }
}

impl Recipe {
    /// Generate the JSON Schema for LLM Structured Outputs and MCP tool definitions.
    pub fn json_schema() -> serde_json::Value {
        serde_json::to_value(schema_for!(Recipe)).expect("Recipe schema serialization cannot fail")
    }

    /// Validate all parameter bounds so hallucinated AI numbers fail fast with clear diagnostics.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != RECIPE_SCHEMA_VERSION {
            return Err(LuminarsError::InvalidRecipe(format!(
                "unsupported schema_version {}, expected {RECIPE_SCHEMA_VERSION}",
                self.schema_version
            )));
        }

        let check = |name: &str, val: f32, min: f32, max: f32| -> Result<()> {
            if !val.is_finite() || val < min || val > max {
                return Err(LuminarsError::InvalidRecipe(format!(
                    "{name} must be within [{min}, {max}], got {val}"
                )));
            }
            Ok(())
        };

        // ---- Color Pipeline ----
        let c = &self.color;
        check("color.exposure", c.exposure, -5.0, 5.0)?;
        check("color.brightness", c.brightness, -1.0, 1.0)?;
        check("color.temp_offset", c.temp_offset, -2000.0, 2000.0)?;
        check("color.tint", c.tint, -1.0, 1.0)?;
        check("color.contrast", c.contrast, -1.0, 1.0)?;
        check("color.highlights", c.highlights, -1.0, 1.0)?;
        check("color.shadows", c.shadows, -1.0, 1.0)?;
        check("color.whites", c.whites, -1.0, 1.0)?;
        check("color.blacks", c.blacks, -1.0, 1.0)?;
        check("color.dehaze", c.dehaze, -1.0, 1.0)?;
        check("color.vibrance", c.vibrance, -1.0, 1.0)?;
        check("color.saturation", c.saturation, -1.0, 1.0)?;
        check("color.skin_tone.hue_shift", c.skin_tone.hue_shift, -30.0, 30.0)?;
        check("color.skin_tone.saturation", c.skin_tone.saturation, -1.0, 1.0)?;
        check("color.skin_tone.luminance", c.skin_tone.luminance, -1.0, 1.0)?;
        check("color.lut_strength", c.lut_strength, 0.0, 1.0)?;
        check("color.lut_skin_protect", c.lut_skin_protect, 0.0, 1.0)?;

        for (band_name, band) in c.hsl.named_bands() {
            check(&format!("color.hsl.{band_name}.hue"), band.hue, -30.0, 30.0)?;
            check(
                &format!("color.hsl.{band_name}.saturation"),
                band.saturation,
                -1.0,
                1.0,
            )?;
            check(
                &format!("color.hsl.{band_name}.luminance"),
                band.luminance,
                -1.0,
                1.0,
            )?;
        }

        let tc = &c.tone_curve;
        check("color.tone_curve.highlights", tc.highlights, -1.0, 1.0)?;
        check("color.tone_curve.lights", tc.lights, -1.0, 1.0)?;
        check("color.tone_curve.darks", tc.darks, -1.0, 1.0)?;
        check("color.tone_curve.shadows", tc.shadows, -1.0, 1.0)?;
        for (ch_name, pts) in [
            ("rgb", &tc.rgb),
            ("red", &tc.red),
            ("green", &tc.green),
            ("blue", &tc.blue),
        ] {
            if pts.len() > 32 {
                return Err(LuminarsError::InvalidRecipe(format!(
                    "color.tone_curve.{ch_name} supports at most 32 control points, got {}",
                    pts.len()
                )));
            }
            for (i, &[x, y]) in pts.iter().enumerate() {
                check(&format!("color.tone_curve.{ch_name}[{i}].x"), x, 0.0, 1.0)?;
                check(&format!("color.tone_curve.{ch_name}[{i}].y"), y, 0.0, 1.0)?;
            }
        }

        let cg = &c.color_grading;
        for (w_name, wheel) in [
            ("shadows", &cg.shadows),
            ("midtones", &cg.midtones),
            ("highlights", &cg.highlights),
        ] {
            check(&format!("color.color_grading.{w_name}.hue"), wheel.hue, 0.0, 360.0)?;
            check(
                &format!("color.color_grading.{w_name}.saturation"),
                wheel.saturation,
                0.0,
                1.0,
            )?;
            check(
                &format!("color.color_grading.{w_name}.luminance"),
                wheel.luminance,
                -1.0,
                1.0,
            )?;
        }
        check("color.color_grading.balance", cg.balance, -1.0, 1.0)?;

        let cal = &c.calibration;
        check("color.calibration.shadow_tint", cal.shadow_tint, -1.0, 1.0)?;
        check("color.calibration.red_hue", cal.red_hue, -1.0, 1.0)?;
        check("color.calibration.red_saturation", cal.red_saturation, -1.0, 1.0)?;
        check("color.calibration.green_hue", cal.green_hue, -1.0, 1.0)?;
        check("color.calibration.green_saturation", cal.green_saturation, -1.0, 1.0)?;
        check("color.calibration.blue_hue", cal.blue_hue, -1.0, 1.0)?;
        check("color.calibration.blue_saturation", cal.blue_saturation, -1.0, 1.0)?;

        // ---- Detail Pipeline ----
        let d = &self.detail;
        check("detail.clarity", d.clarity, -1.0, 1.0)?;
        check("detail.texture", d.texture, -1.0, 1.0)?;
        check("detail.sharpening.amount", d.sharpening.amount, 0.0, 1.5)?;
        check(
            "detail.sharpening.radius_ratio",
            d.sharpening.radius_ratio,
            0.001,
            0.015,
        )?;
        check("detail.sharpening.masking", d.sharpening.masking, 0.0, 1.0)?;
        check("detail.denoise.luminance", d.denoise.luminance, 0.0, 1.0)?;
        check("detail.denoise.color", d.denoise.color, 0.0, 1.0)?;

        // ---- Retouch Pipeline ----
        validate_retouch("retouch", &self.retouch, &check)?;

        // ---- Liquify Pipeline ----
        validate_liquify("liquify", &self.liquify, &check)?;

        // ---- Body Reshape Pipeline ----
        validate_body_reshape("body_reshape", &self.body_reshape, &check)?;

        // ---- Makeup Pipeline ----
        validate_makeup("makeup", &self.makeup, &check)?;

        // ---- Portrait (Subject-Level) Pipeline ----
        let mut seen_subjects = std::collections::HashSet::new();
        for (i, subj) in self.portrait.subjects.iter().enumerate() {
            let prefix = format!("portrait.subjects[{i}]");
            if subj.subject_id.trim().is_empty() {
                return Err(LuminarsError::InvalidRecipe(format!(
                    "{prefix}.subject_id must not be empty"
                )));
            }
            if !seen_subjects.insert(subj.subject_id.as_str()) {
                return Err(LuminarsError::InvalidRecipe(format!(
                    "duplicate portrait subject_id '{}'",
                    subj.subject_id
                )));
            }
            check(&format!("{prefix}.strength_scale"), subj.strength_scale, 0.0, 2.0)?;
            check(&format!("{prefix}.feature_protect"), subj.feature_protect, 0.0, 1.0)?;
            if let Some(ref ret) = subj.retouch {
                validate_retouch(&format!("{prefix}.retouch"), ret, &check)?;
            }
            if let Some(ref liq) = subj.liquify {
                validate_liquify(&format!("{prefix}.liquify"), liq, &check)?;
            }
            if let Some(ref mk) = subj.makeup {
                validate_makeup(&format!("{prefix}.makeup"), mk, &check)?;
            }
        }

        // ---- Non-Destructive Layers ----
        let mut seen_layers = std::collections::HashSet::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let prefix = format!("layers[{i}]");
            if layer.id.trim().is_empty() {
                return Err(LuminarsError::InvalidRecipe(format!(
                    "{prefix}.id must not be empty"
                )));
            }
            if !seen_layers.insert(layer.id.as_str()) {
                return Err(LuminarsError::InvalidRecipe(format!(
                    "duplicate layer id '{}'",
                    layer.id
                )));
            }
            check(&format!("{prefix}.opacity"), layer.opacity, 0.0, 1.0)?;
        }

        // ---- Geometry Pipeline ----
        let g = &self.geometry;
        check("geometry.straighten_deg", g.straighten_deg, -45.0, 45.0)?;
        if !matches!(g.rotate_90, -270 | -180 | -90 | 0 | 90 | 180 | 270) {
            return Err(LuminarsError::InvalidRecipe(format!(
                "geometry.rotate_90 must be a multiple of 90 in [-270, 270], got {}",
                g.rotate_90
            )));
        }
        if let Some(crop) = g.crop {
            check("geometry.crop.x", crop.x, 0.0, 0.99)?;
            check("geometry.crop.y", crop.y, 0.0, 0.99)?;
            check("geometry.crop.width", crop.width, 0.01, 1.0)?;
            check("geometry.crop.height", crop.height, 0.01, 1.0)?;
            if crop.x + crop.width > 1.001 || crop.y + crop.height > 1.001 {
                return Err(LuminarsError::InvalidRecipe(
                    "geometry.crop rectangle exceeds normalized [0, 1] image bounds".into(),
                ));
            }
        }

        // ---- Effects Pipeline ----
        let e = &self.effects;
        check("effects.vignette.amount", e.vignette.amount, -1.0, 1.0)?;
        check("effects.vignette.midpoint", e.vignette.midpoint, 0.0, 1.0)?;
        check("effects.vignette.feather", e.vignette.feather, 0.1, 1.0)?;
        check("effects.vignette.roundness", e.vignette.roundness, -1.0, 1.0)?;
        check("effects.grain.amount", e.grain.amount, 0.0, 1.0)?;
        check("effects.grain.size", e.grain.size, 0.5, 3.0)?;
        check("effects.grain.roughness", e.grain.roughness, 0.0, 1.0)?;

        // ---- Output ----
        if !(1..=100).contains(&self.output.jpeg_quality) {
            return Err(LuminarsError::InvalidRecipe(format!(
                "output.jpeg_quality must be in [1, 100], got {}",
                self.output.jpeg_quality
            )));
        }

        Ok(())
    }
}

/// Linear-light global tone, white balance, 8-band HSL mixer, tone curve, color grading, and 3D LUT.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct ColorPipeline {
    /// Exposure compensation in photographic stops (`[-5.0, +5.0]`, applied as `rgb * 2^exposure` in linear light).
    pub exposure: f32,
    /// Perceptual midtone brightness (`[-1.0, +1.0]`; lifts/deepens midtones while pinning black=0 and white=1).
    pub brightness: f32,
    /// White balance temperature shift in Kelvin-like delta (`[-2000, +2000]`; negative = cooler, positive = warmer).
    pub temp_offset: f32,
    /// Green-magenta tint shift (`[-1.0, +1.0]`; negative = greener, positive = magenta).
    pub tint: f32,
    /// Filmic S-curve contrast (`[-1.0, +1.0]`).
    pub contrast: f32,
    /// Highlight recovery / boost (`[-1.0, +1.0]`).
    pub highlights: f32,
    /// Shadow lift / deepen (`[-1.0, +1.0]`).
    pub shadows: f32,
    /// White point endpoint adjustment (`[-1.0, +1.0]`).
    pub whites: f32,
    /// Black point endpoint adjustment (`[-1.0, +1.0]`).
    pub blacks: f32,
    /// Atmospheric dehaze / haze addition (`[-1.0, +1.0]`; positive removes mist and restores contrast/chroma).
    pub dehaze: f32,
    /// Intelligent saturation favoring less-saturated tones while protecting skin (`[-1.0, +1.0]`).
    pub vibrance: f32,
    /// Uniform saturation shift (`[-1.0, +1.0]`).
    pub saturation: f32,
    /// Standard Lightroom 8-band HSL color mixer (Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta).
    pub hsl: HslMixer,
    /// Targeted HSL controls restricted to semantic skin mask.
    pub skin_tone: SkinToneAdjust,
    /// Parametric and/or point-based RGB & per-channel Tone Curve.
    pub tone_curve: ToneCurve,
    /// Three-way split toning / Color Grading wheels (Shadows, Midtones, Highlights + Balance).
    pub color_grading: ColorGrading,
    /// Camera primary calibration (RGB primary hue/saturation + shadow tint, matching ACR/Lightroom Calibration).
    pub calibration: CameraCalibration,
    /// Optional path to an Adobe `.cube` 3D LUT file (or an Adobe `.xmp` Creative Profile containing `crs:RGBTable`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lut_path: Option<PathBuf>,
    /// Blending opacity of the 3D LUT (`[0.0, 1.0]`).
    pub lut_strength: f32,
    /// Skin chroma protection when applying a 3D LUT / color match (`[0.0, 1.0]`; higher preserves
    /// natural skin hue while still transferring tonal contrast and full background color grading).
    pub lut_skin_protect: f32,
}

impl Default for ColorPipeline {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            brightness: 0.0,
            temp_offset: 0.0,
            tint: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            dehaze: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            hsl: HslMixer::default(),
            skin_tone: SkinToneAdjust::default(),
            tone_curve: ToneCurve::default(),
            color_grading: ColorGrading::default(),
            calibration: CameraCalibration::default(),
            lut_path: None,
            lut_strength: 1.0,
            lut_skin_protect: 0.0,
        }
    }
}

/// Lightroom / ACR Camera Calibration primary hue/saturation & shadow tint controls.
///
/// All values are normalized to `[-1.0, +1.0]` (mapping directly from ACR `[-100, +100]`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct CameraCalibration {
    /// Green-magenta tint bias in deep shadows (`[-1.0, +1.0]`).
    pub shadow_tint: f32,
    /// Red primary hue rotation (`[-1.0, +1.0]`; positive shifts Red toward Orange/Yellow).
    pub red_hue: f32,
    /// Red primary saturation (`[-1.0, +1.0]`).
    pub red_saturation: f32,
    /// Green primary hue rotation (`[-1.0, +1.0]`; positive shifts Green toward Cyan/Blue).
    pub green_hue: f32,
    /// Green primary saturation (`[-1.0, +1.0]`).
    pub green_saturation: f32,
    /// Blue primary hue rotation (`[-1.0, +1.0]`; positive shifts Blue toward Purple/Magenta).
    pub blue_hue: f32,
    /// Blue primary saturation (`[-1.0, +1.0]`).
    pub blue_saturation: f32,
}

impl CameraCalibration {
    pub fn is_noop(&self) -> bool {
        self.shadow_tint.abs() < 1e-4
            && self.red_hue.abs() < 1e-4
            && self.red_saturation.abs() < 1e-4
            && self.green_hue.abs() < 1e-4
            && self.green_saturation.abs() < 1e-4
            && self.blue_hue.abs() < 1e-4
            && self.blue_saturation.abs() < 1e-4
    }

    /// Build a row-normalized 3×3 linear RGB primary calibration matrix (`M * [1,1,1]^T = [1,1,1]^T`).
    ///
    /// Preserves exact neutral grays while rotating & scaling Red, Green, and Blue primaries
    /// smoothly in linear Rec.709 light.
    pub fn to_linear_matrix(&self) -> [[f32; 3]; 3] {
        if self.red_hue.abs() < 1e-4
            && self.red_saturation.abs() < 1e-4
            && self.green_hue.abs() < 1e-4
            && self.green_saturation.abs() < 1e-4
            && self.blue_hue.abs() < 1e-4
            && self.blue_saturation.abs() < 1e-4
        {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }

        // Rotate each basis primary around the neutral gray axis u = (1, 1, 1)/sqrt(3)
        // using Rodrigues' rotation formula, then scale its chromatic deviation from gray.
        let inv_s3 = 1.0 / 3.0f32.sqrt();
        let u = [inv_s3, inv_s3, inv_s3];
        let rotate_and_sat = |basis: [f32; 3], hue: f32, sat: f32| -> [f32; 3] {
            // Negative angle aligns positive hue with ACR convention (R->Y, G->C, B->M)
            let theta = -hue * 24.0f32.to_radians();
            let (s, c) = theta.sin_cos();
            let dot = basis[0] * u[0] + basis[1] * u[1] + basis[2] * u[2];
            let cross = [
                u[1] * basis[2] - u[2] * basis[1],
                u[2] * basis[0] - u[0] * basis[2],
                u[0] * basis[1] - u[1] * basis[0],
            ];
            let mut v = [
                basis[0] * c + cross[0] * s + u[0] * dot * (1.0 - c),
                basis[1] * c + cross[1] * s + u[1] * dot * (1.0 - c),
                basis[2] * c + cross[2] * s + u[2] * dot * (1.0 - c),
            ];
            let avg = (v[0] + v[1] + v[2]) / 3.0;
            let scale = (1.0 + sat * 0.45).clamp(0.25, 1.85);
            v[0] = avg + (v[0] - avg) * scale;
            v[1] = avg + (v[1] - avg) * scale;
            v[2] = avg + (v[2] - avg) * scale;
            v
        };

        let col_r = rotate_and_sat([1.0, 0.0, 0.0], self.red_hue, self.red_saturation);
        let col_g = rotate_and_sat([0.0, 1.0, 0.0], self.green_hue, self.green_saturation);
        let col_b = rotate_and_sat([0.0, 0.0, 1.0], self.blue_hue, self.blue_saturation);

        let mut m = [
            [col_r[0], col_g[0], col_b[0]],
            [col_r[1], col_g[1], col_b[1]],
            [col_r[2], col_g[2], col_b[2]],
        ];

        // Normalize each row to sum to 1.0 so neutral grays remain invariant
        for row in &mut m {
            let sum = row[0] + row[1] + row[2];
            if sum.abs() > 1e-5 {
                row[0] /= sum;
                row[1] /= sum;
                row[2] /= sum;
            }
        }
        m
    }
}

/// Per-hue-band HSL adjustment (`hue` in degrees, `saturation` and `luminance` in `[-1.0, +1.0]`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct HslBand {
    pub hue: f32,
    pub saturation: f32,
    pub luminance: f32,
}

impl HslBand {
    pub fn is_noop(&self) -> bool {
        self.hue.abs() < 1e-4 && self.saturation.abs() < 1e-4 && self.luminance.abs() < 1e-4
    }
}

/// Lightroom 8-channel HSL Color Mixer.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct HslMixer {
    pub red: HslBand,
    pub orange: HslBand,
    pub yellow: HslBand,
    pub green: HslBand,
    pub aqua: HslBand,
    pub blue: HslBand,
    pub purple: HslBand,
    pub magenta: HslBand,
}

impl HslMixer {
    pub fn bands_array(&self) -> [HslBand; 8] {
        [
            self.red,
            self.orange,
            self.yellow,
            self.green,
            self.aqua,
            self.blue,
            self.purple,
            self.magenta,
        ]
    }

    pub fn named_bands(&self) -> [(&'static str, &HslBand); 8] {
        [
            ("red", &self.red),
            ("orange", &self.orange),
            ("yellow", &self.yellow),
            ("green", &self.green),
            ("aqua", &self.aqua),
            ("blue", &self.blue),
            ("purple", &self.purple),
            ("magenta", &self.magenta),
        ]
    }

    pub fn is_noop(&self) -> bool {
        self.bands_array().iter().all(|b| b.is_noop())
    }
}

/// Parametric + point-based Tone Curve (RGB master + independent R/G/B channels).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct ToneCurve {
    /// Parametric highlight region curve (`[-1.0, +1.0]`).
    pub highlights: f32,
    /// Parametric light-midtone region curve (`[-1.0, +1.0]`).
    pub lights: f32,
    /// Parametric dark-midtone region curve (`[-1.0, +1.0]`).
    pub darks: f32,
    /// Parametric shadow region curve (`[-1.0, +1.0]`).
    pub shadows: f32,
    /// Optional master RGB point curve control knots `[x, y]` in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rgb: Vec<[f32; 2]>,
    /// Optional Red channel point curve knots `[x, y]` in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub red: Vec<[f32; 2]>,
    /// Optional Green channel point curve knots `[x, y]` in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub green: Vec<[f32; 2]>,
    /// Optional Blue channel point curve knots `[x, y]` in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blue: Vec<[f32; 2]>,
}

impl ToneCurve {
    pub fn is_noop(&self) -> bool {
        self.highlights.abs() < 1e-4
            && self.lights.abs() < 1e-4
            && self.darks.abs() < 1e-4
            && self.shadows.abs() < 1e-4
            && self.rgb.is_empty()
            && self.red.is_empty()
            && self.green.is_empty()
            && self.blue.is_empty()
    }
}

/// Single Lightroom Color Grading wheel (`hue` in `[0, 360]`, `saturation` in `[0, 1]`, `luminance` in `[-1, 1]`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct ColorWheel {
    pub hue: f32,
    pub saturation: f32,
    pub luminance: f32,
}

impl ColorWheel {
    pub fn is_noop(&self) -> bool {
        self.saturation.abs() < 1e-4 && self.luminance.abs() < 1e-4
    }
}

/// Three-way Color Grading (Split Toning across Shadows, Midtones, Highlights).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct ColorGrading {
    pub shadows: ColorWheel,
    pub midtones: ColorWheel,
    pub highlights: ColorWheel,
    /// Shifts tonal balance between shadows and highlights (`[-1.0, +1.0]`).
    pub balance: f32,
}

impl ColorGrading {
    pub fn is_noop(&self) -> bool {
        self.shadows.is_noop() && self.midtones.is_noop() && self.highlights.is_noop()
    }
}

/// Skin-specific hue, saturation, and luminance adjustments.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct SkinToneAdjust {
    /// Hue shift in degrees (`[-30.0, +30.0]`; negative = rosier, positive = yellower).
    pub hue_shift: f32,
    /// Skin saturation delta (`[-1.0, +1.0]`).
    pub saturation: f32,
    /// Skin brightness lift (`[-1.0, +1.0]`).
    pub luminance: f32,
}

/// Lightroom Presence & Detail controls: Clarity, Texture, Sharpening, and Denoise.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct DetailPipeline {
    /// Mid-frequency local contrast (`[-1.0, +1.0]`; positive adds punch, negative softens dreamy glow).
    pub clarity: f32,
    /// Fine micro-contrast (`[-1.0, +1.0]`; accentuates or softens fine surface detail without haloing).
    pub texture: f32,
    /// Edge-masked luminance Unsharp Mask sharpening.
    pub sharpening: SharpenConfig,
    /// Edge-preserving luminance and color (chroma) noise reduction.
    pub denoise: DenoiseConfig,
}

impl DetailPipeline {
    pub fn is_noop(&self) -> bool {
        self.clarity.abs() < 1e-4
            && self.texture.abs() < 1e-4
            && self.sharpening.amount < 1e-4
            && self.denoise.luminance < 1e-4
            && self.denoise.color < 1e-4
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct SharpenConfig {
    /// Sharpening strength (`[0.0, 1.5]`).
    pub amount: f32,
    /// Resolution-independent sharpening radius relative to image short edge (`[0.001, 0.015]`).
    pub radius_ratio: f32,
    /// Edge masking (`[0.0, 1.0]`; higher values restrict sharpening to strong edges, protecting smooth skin/sky).
    pub masking: f32,
}

impl Default for SharpenConfig {
    fn default() -> Self {
        Self {
            amount: 0.0,
            radius_ratio: 0.0025,
            masking: 0.25,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct DenoiseConfig {
    /// Edge-preserving luminance noise reduction (`[0.0, 1.0]`).
    pub luminance: f32,
    /// Chroma (color blotch) noise reduction preserving luminance sharpness (`[0.0, 1.0]`).
    pub color: f32,
}

/// Semantic portrait retouching controls.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct RetouchPipeline {
    /// Repair isolated skin spots from surrounding clean skin independently of smoothing.
    pub auto_blemish_removal: BlemishRemovalConfig,
    /// Edge-preserving Frequency Separation skin smoothing (high-frequency pore preservation).
    pub frequency_separation: FrequencySeparationConfig,
    /// Creamy / dewy skin texture finish (mid-tone shading softening, velvet glow, specular luster).
    pub skin_finish: SkinFinishConfig,
    /// Perceptual CIE Lab skin-tone unification (removes blotchy redness/yellowing or aligns across subjects).
    pub skin_unify: SkinUnifyConfig,
    /// Brighten sclera / catchlights inside semantic eye mask (`[0.0, 1.0]`).
    pub eye_brighten: f32,
    /// Layered eye retouching (sclera redness removal, iris clarity, specular catchlight boost).
    pub eye_detail: EyeRetouchConfig,
    /// Neutralize yellow cast and lift luminance inside teeth mask (`[0.0, 1.0]`, lip-protected).
    pub teeth_whiten: f32,
    /// Lip texture refinement (vertical lip-wrinkle smoothing & subtle moisture sheen).
    pub lip_retouch: LipRetouchConfig,
    /// Hair refinement (`RemoveWhiteHair` & `HairGloss` inside semantic hair mask).
    pub hair_retouch: HairRetouchConfig,
    /// Restore isolated, low-chroma bright strands from neighboring hair.
    pub gray_hair_removal: GrayHairRemoval,
    /// Tint the hair body while retaining root shadows and specular highlights.
    pub hair_recolor: HairRecolor,
    /// Reduce or enhance broad hair highlights ([-1, 1]).
    pub hair_shine: f32,
    /// Soften or accentuate local strand contrast ([-1, 1]).
    pub hair_texture: f32,
    /// Neutral-gray Dodge & Burn 3D facial light sculpting (contour, under-eye bags, nasolabial folds).
    pub light_sculpt: LightSculptConfig,
}

impl RetouchPipeline {
    pub fn hair_active(&self) -> bool {
        (self.gray_hair_removal.strength > 0.0 && self.gray_hair_removal.threshold < 1.0)
            || self.hair_recolor.strength > 0.0
            || self.hair_shine != 0.0
            || self.hair_texture != 0.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct GrayHairRemoval {
    /// Blending strength in [0, 1]. Zero disables strand repair.
    pub strength: f32,
    /// Minimum strand confidence in [0, 1]. Higher values are more selective.
    pub threshold: f32,
}

impl Default for GrayHairRemoval {
    fn default() -> Self {
        Self {
            strength: 0.0,
            threshold: 0.42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct HairRecolor {
    /// Dye swatch in 8-bit sRGB, e.g. [112, 65, 44] for chestnut.
    pub color_srgb: [u8; 3],
    /// Blending strength in [0, 1]. Zero disables dye.
    pub strength: f32,
}

impl Default for HairRecolor {
    fn default() -> Self {
        Self {
            color_srgb: [112, 65, 44],
            strength: 0.0,
        }
    }
}

/// Hair refinement controls (`RemoveWhiteHair` & `HairGloss` inside semantic hair mask).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct HairRetouchConfig {
    /// Recolor isolated white/grey hair strands to natural dark hair tone (`[0.0, 1.0]`).
    pub remove_white_hair: f32,
    /// Subtle specular hair gloss boost (`[0.0, 1.0]`).
    pub gloss: f32,
}

impl HairRetouchConfig {
    pub fn is_noop(&self) -> bool {
        self.remove_white_hair < 1e-4 && self.gloss < 1e-4
    }
}

/// Neutral-gray Dodge & Burn facial light sculpting controls (compiled into a first-class [`LightField`]).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct LightSculptConfig {
    pub enabled: bool,
    /// 3D facial Dodge & Burn contour strength (`[0.0, 1.0]`; lifts T-zone/cheekbones, contours jawline).
    pub dodge_burn_strength: f32,
    /// Targeted under-eye bag / dark-trough lift (`[0.0, 1.0]`, eye-mask protected).
    pub eye_bag_reduce: f32,
    /// Targeted nasolabial fold shadow softening (`[0.0, 1.0]`, skin-mask gated).
    pub nasolabial_soften: f32,
}

impl Default for LightSculptConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            dodge_burn_strength: 0.0,
            eye_bag_reduce: 0.0,
            nasolabial_soften: 0.0,
        }
    }
}

impl LightSculptConfig {
    pub fn is_noop(&self) -> bool {
        !self.enabled
            || (self.dodge_burn_strength < 1e-4
                && self.eye_bag_reduce < 1e-4
                && self.nasolabial_soften < 1e-4)
    }
}

/// Kind of non-destructive layer attached to a [`Recipe`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    #[default]
    Retouch,
    Makeup,
    LightField,
    Generated,
    Background,
}

/// Blend mode for non-destructive layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LayerBlendMode {
    #[default]
    Normal,
    SoftLight,
    Multiply,
    Screen,
}

/// Content-addressed non-destructive layer specification for generated or cached overlays.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct LayerSpec {
    pub id: String,
    pub kind: LayerKind,
    pub visible: bool,
    pub opacity: f32,
    pub blend: LayerBlendMode,
    /// Content-addressed artifact/asset reference (e.g. `"sha256:..."` or `"content_id"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_ref: Option<String>,
    /// Optional subject binding (`face_0`, etc.).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subject_id: Option<String>,
    /// Optional provenance note (model/provider/seed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<String>,
}

impl Default for LayerSpec {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: LayerKind::Retouch,
            visible: true,
            opacity: 1.0,
            blend: LayerBlendMode::Normal,
            source_ref: None,
            subject_id: None,
            provenance: None,
        }
    }
}

/// Perceptual CIE Lab skin-tone unification controls.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct SkinUnifyConfig {
    pub enabled: bool,
    /// Overall unification blend strength (`[0.0, 1.0]`, default `0.35`).
    pub strength: f32,
    /// Chroma (`a*`/`b*`) unification factor (`[0.0, 1.0]`, default `0.75`).
    pub chroma_unify: f32,
    /// Gentle low-frequency luminance (`L*`) equalization (`[0.0, 1.0]`, default `0.20`).
    pub luma_unify: f32,
    /// Optional reference subject ID (e.g. `"face_0"`) for multi-person skin-tone alignment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_subject: Option<String>,
}

impl Default for SkinUnifyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            strength: 0.35,
            chroma_unify: 0.75,
            luma_unify: 0.20,
            reference_subject: None,
        }
    }
}

/// Layered eye retouch controls (sclera, iris, catchlights).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct EyeRetouchConfig {
    /// Sclera whitening & capillary redness neutralization (`[0.0, 1.0]`).
    pub sclera_whiten: f32,
    /// Mid-tone iris ring clarity / micro-contrast (`[0.0, 1.0]`).
    pub iris_clarity: f32,
    /// Specular catchlight sparkle boost (`[0.0, 1.0]`).
    pub catchlight_boost: f32,
}

impl EyeRetouchConfig {
    pub fn is_noop(&self) -> bool {
        self.sclera_whiten < 1e-4 && self.iris_clarity < 1e-4 && self.catchlight_boost < 1e-4
    }
}

/// Localized lip texture & moisture controls.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct LipRetouchConfig {
    /// Smooth fine lip wrinkles while preserving lip contour (`[0.0, 1.0]`).
    pub wrinkle_smooth: f32,
    /// Subtle specular moisture lift inside lip mask (`[0.0, 1.0]`).
    pub moisture_boost: f32,
}

impl LipRetouchConfig {
    pub fn is_noop(&self) -> bool {
        self.wrinkle_smooth < 1e-4 && self.moisture_boost < 1e-4
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct BlemishRemovalConfig {
    pub enabled: bool,
    /// Sensitivity threshold (`[0.0, 1.0]`; higher = only remove prominent blemishes).
    pub threshold: f32,
    /// Blending strength of blemish suppression (`[0.0, 1.0]`).
    pub strength: f32,
}

impl Default for BlemishRemovalConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: 0.45,
            strength: 0.75,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct FrequencySeparationConfig {
    /// Skin chroma and fine-detail smoothing strength, with base shading preserved (`[0.0, 1.0]`).
    pub skin_evenness: f32,
    /// Separate CIE Lab `a*/b*` chroma blotch smoothing (`[0.0, 1.0]`, preserves luminance pores).
    pub chroma_evenness: f32,
    /// Fraction of high-frequency skin pores/micro-texture preserved (`[0.0, 1.0]`, commercial default ~0.85).
    pub texture_preserve: f32,
    /// Resolution-independent separation radius as a fraction of image short edge (`[0.002, 0.05]`).
    pub radius_ratio: f32,
}

impl Default for FrequencySeparationConfig {
    fn default() -> Self {
        Self {
            skin_evenness: 0.0,
            chroma_evenness: 0.0,
            texture_preserve: 0.85,
            radius_ratio: 0.012,
        }
    }
}

/// Creamy / dewy skin texture finish controls (applied inside semantic skin mask).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct SkinFinishConfig {
    /// Mid-frequency shading softening for dewy/hydrated skin smoothing (`[0.0, 1.0]`).
    /// Smooths uneven skin transitions while preserving strong facial edges and fine pores.
    pub mid_tone_smooth: f32,
    /// Creamy subsurface-like soft-focus glow inside skin (`[0.0, 1.0]`).
    /// Adds velvety diffusion and lifts harsh micro-shadows without hazing eyes, lashes, or hair.
    pub creamy_glow: f32,
    /// Specular luster control on lit skin planes (`[-1.0, +1.0]`).
    /// Positive values add hydrated dewy sheen with highlight shoulder protection;
    /// negative values suppress oily shine into a matte-velvet finish.
    pub dewy_luster: f32,
}

impl SkinFinishConfig {
    pub fn is_noop(&self) -> bool {
        self.mid_tone_smooth <= 1e-4
            && self.creamy_glow <= 1e-4
            && self.dewy_luster.abs() <= 1e-4
    }
}

/// Semantic facial liquify controls (mapped to smooth inverse displacement fields).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct LiquifyPipeline {
    /// Target face index (`None` applies to all detected faces).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_face_index: Option<usize>,
    /// Slim lower jawline (`[-1.0, +1.0]`).
    pub jawline_slim: f32,
    /// Soften prominent cheekbones (`[-1.0, +1.0]`).
    pub cheekbone_reduce: f32,
    /// Subtle eye enlargement (`[-0.5, +1.0]`).
    pub eye_enlarge: f32,
    /// Subtle nasal bridge slimming (`[-0.5, +1.0]`).
    pub nose_slim: f32,
    /// Subtle mouth-corner smile lift (`[-0.5, +1.0]`).
    pub smile_lift: f32,
    /// Double-chin reduction via upward jawline tuck + sub-mental shadow lift (`[0.0, +1.0]`).
    pub double_chin_reduce: f32,
    /// Background protection damping outside face envelope (`[0.0, 1.0]`, default `0.7`).
    pub background_protect: f32,
}

impl Default for LiquifyPipeline {
    fn default() -> Self {
        Self {
            target_face_index: None,
            jawline_slim: 0.0,
            cheekbone_reduce: 0.0,
            eye_enlarge: 0.0,
            nose_slim: 0.0,
            smile_lift: 0.0,
            double_chin_reduce: 0.0,
            background_protect: 0.7,
        }
    }
}

impl LiquifyPipeline {
    pub fn is_noop(&self) -> bool {
        self.jawline_slim.abs() < 1e-4
            && self.cheekbone_reduce.abs() < 1e-4
            && self.eye_enlarge.abs() < 1e-4
            && self.nose_slim.abs() < 1e-4
            && self.smile_lift.abs() < 1e-4
            && self.double_chin_reduce < 1e-4
    }

    /// Return a scaled copy of this liquify configuration clamped to valid parameter ranges.
    pub fn scaled(&self, scale: f32) -> Self {
        Self {
            target_face_index: self.target_face_index,
            jawline_slim: (self.jawline_slim * scale).clamp(-1.0, 1.0),
            cheekbone_reduce: (self.cheekbone_reduce * scale).clamp(-1.0, 1.0),
            eye_enlarge: (self.eye_enlarge * scale).clamp(-0.5, 1.0),
            nose_slim: (self.nose_slim * scale).clamp(-0.5, 1.0),
            smile_lift: (self.smile_lift * scale).clamp(-0.5, 1.0),
            double_chin_reduce: (self.double_chin_reduce * scale).clamp(0.0, 1.0),
            background_protect: self.background_protect,
        }
    }
}

/// Semantic body & posture reshaping controls aligned with PixCake's body/posture suite:
/// head/neck/shoulders (`PoseRefine`), arms, waist, chest (`RepairBreast`), hips, thighs,
/// calves, leg lengthening, and collarbone light sculpting (`CollarBoneEnhance`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct BodyReshapePipeline {
    /// Target body index (`None` applies to all detected bodies).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_body_index: Option<usize>,
    /// Subtle head size reduction (`[-0.3, +1.0]`).
    pub head_shrink: f32,
    /// Swan-neck elongation (`[-0.3, +1.0]`).
    pub neck_lengthen: f32,
    /// Trapezius / shoulder-line slimming (`[-0.5, +1.0]`).
    pub shoulder_slim: f32,
    /// Upper/lower arm slimming along shoulder->elbow->wrist axes (`[-0.5, +1.0]`).
    pub arm_slim: f32,
    /// Waist slimming between ribcage and hips (`[-0.5, +1.0]`).
    pub waist_slim: f32,
    /// Lower-abdomen / belly flattening via WarpField tuck + LightField bulge-shadow flattening (`[0.0, +1.0]`).
    pub abdomen_flatten: f32,
    /// Chest / bust enhancement (`[-0.5, +1.0]`).
    pub chest_enhance: f32,
    /// Hip / glute contour enhancement (`[-0.5, +1.0]`).
    pub hip_enhance: f32,
    /// Thigh slimming along hip->knee axes (`[-0.5, +1.0]`).
    pub thigh_slim: f32,
    /// Calf slimming along knee->ankle axes (`[-0.5, +1.0]`).
    pub calf_slim: f32,
    /// Vertical leg lengthening between hips and ankles (`[0.0, +1.0]`).
    pub leg_lengthen: f32,
    /// Collarbone highlight/shadow 3D sculpting via `LightField` (`[0.0, +1.0]`).
    pub collarbone_enhance: f32,
    /// Background straight-line protection damping outside body envelope (`[0.0, 1.0]`, default `0.85`).
    pub background_protect: f32,
}

impl Default for BodyReshapePipeline {
    fn default() -> Self {
        Self {
            target_body_index: None,
            head_shrink: 0.0,
            neck_lengthen: 0.0,
            shoulder_slim: 0.0,
            arm_slim: 0.0,
            waist_slim: 0.0,
            abdomen_flatten: 0.0,
            chest_enhance: 0.0,
            hip_enhance: 0.0,
            thigh_slim: 0.0,
            calf_slim: 0.0,
            leg_lengthen: 0.0,
            collarbone_enhance: 0.0,
            background_protect: 0.85,
        }
    }
}

impl BodyReshapePipeline {
    pub fn is_warp_noop(&self) -> bool {
        self.head_shrink.abs() < 1e-4
            && self.neck_lengthen.abs() < 1e-4
            && self.shoulder_slim.abs() < 1e-4
            && self.arm_slim.abs() < 1e-4
            && self.waist_slim.abs() < 1e-4
            && self.abdomen_flatten < 1e-4
            && self.chest_enhance.abs() < 1e-4
            && self.hip_enhance.abs() < 1e-4
            && self.thigh_slim.abs() < 1e-4
            && self.calf_slim.abs() < 1e-4
            && self.leg_lengthen.abs() < 1e-4
    }

    pub fn is_noop(&self) -> bool {
        self.is_warp_noop() && self.collarbone_enhance.abs() < 1e-4
    }
}

/// Lipstick surface finish controlling specular sheen vs velvet softness.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LipFinish {
    Matte,
    #[default]
    Satin,
    Creamy,
    Glossy,
}

/// 2D lipstick overlay controls (teeth-protected, content-ID addressable).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct LipstickConfig {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_id: Option<String>,
    /// Target lipstick color in sRGB `[0.0, 1.0]`.
    pub color_srgb: [f32; 3],
    pub finish: LipFinish,
    /// Blend opacity (`[0.0, 1.0]`).
    pub opacity: f32,
}

impl Default for LipstickConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            content_id: None,
            color_srgb: [0.74, 0.24, 0.30],
            finish: LipFinish::Satin,
            opacity: 0.0,
        }
    }
}

/// 2D cheek blush controls (anchored to cheek landmarks, intersected with protected skin mask).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct BlushConfig {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_id: Option<String>,
    pub color_srgb: [f32; 3],
    /// Blend opacity (`[0.0, 1.0]`).
    pub opacity: f32,
    /// Relative Gaussian spread radius (`[0.3, 1.5]`, default `1.0`).
    pub spread: f32,
}

impl Default for BlushConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            content_id: None,
            color_srgb: [0.88, 0.48, 0.42],
            opacity: 0.0,
            spread: 1.0,
        }
    }
}

/// 2D upper-eyelid eyeshadow controls (sclera/iris protected via eye mask subtraction).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct EyeshadowConfig {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_id: Option<String>,
    pub color_srgb: [f32; 3],
    /// Blend opacity (`[0.0, 1.0]`).
    pub opacity: f32,
}

impl Default for EyeshadowConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            content_id: None,
            color_srgb: [0.42, 0.29, 0.24],
            opacity: 0.0,
        }
    }
}

/// 2D portrait makeup pipeline (lipstick, blush, eyeshadow).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct MakeupPipeline {
    pub lipstick: LipstickConfig,
    pub blush: BlushConfig,
    pub eyeshadow: EyeshadowConfig,
}

impl MakeupPipeline {
    pub fn is_noop(&self) -> bool {
        (!self.lipstick.enabled || self.lipstick.opacity < 1e-4)
            && (!self.blush.enabled || self.blush.opacity < 1e-4)
            && (!self.eyeshadow.enabled || self.eyeshadow.opacity < 1e-4)
    }

    pub fn scaled(&self, scale: f32) -> Self {
        let mut out = self.clone();
        out.lipstick.opacity = (out.lipstick.opacity * scale).clamp(0.0, 1.0);
        out.blush.opacity = (out.blush.opacity * scale).clamp(0.0, 1.0);
        out.eyeshadow.opacity = (out.eyeshadow.opacity * scale).clamp(0.0, 1.0);
        out
    }
}

/// Subject-level portrait retouching & feature protection controls.
///
/// Backward-compatible with v1 recipes: when `subjects` is empty, global `retouch` and
/// `liquify` apply across the frame as before, while `protect_features` keeps eyes/teeth
/// isolated from skin smoothing when semantic masks are available.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct PortraitPipeline {
    /// Protect eyes, brows, lips, teeth, and hair from skin smoothing/tone adjustments (default: `true`).
    pub protect_features: bool,
    /// Per-subject portrait retouching and liquify overrides keyed by stable `subject_id` (e.g. `"face_0"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects: Vec<SubjectPortraitRecipe>,
}

impl Default for PortraitPipeline {
    fn default() -> Self {
        Self {
            protect_features: true,
            subjects: Vec::new(),
        }
    }
}

impl PortraitPipeline {
    pub fn has_subject_overrides(&self) -> bool {
        self.subjects
            .iter()
            .any(|s| s.enabled && (s.retouch.is_some() || s.liquify.is_some() || s.makeup.is_some()))
    }

    pub fn subject(&self, subject_id: &str) -> Option<&SubjectPortraitRecipe> {
        self.subjects.iter().find(|s| s.subject_id == subject_id)
    }

    pub fn subject_mut(&mut self, subject_id: &str) -> Option<&mut SubjectPortraitRecipe> {
        self.subjects.iter_mut().find(|s| s.subject_id == subject_id)
    }
}

/// Per-subject portrait retouch & geometry override for multi-person photos.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct SubjectPortraitRecipe {
    /// Stable subject identifier returned by `inspect_portrait` (e.g. `"face_0"`, `"face_1"`).
    pub subject_id: String,
    /// Master enable switch for this subject's overrides.
    pub enabled: bool,
    /// Global intensity multiplier applied to this subject's retouch & liquify (`[0.0, 2.0]`, default `1.0`).
    pub strength_scale: f32,
    /// Protection strength for this subject's eyes/lips/teeth during skin smoothing (`[0.0, 1.0]`, default `1.0`).
    pub feature_protect: f32,
    /// Optional subject-specific retouching parameters (skin, blemish, eye, teeth).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retouch: Option<RetouchPipeline>,
    /// Optional subject-specific facial liquify parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub liquify: Option<LiquifyPipeline>,
    /// Optional subject-specific 2D makeup parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub makeup: Option<MakeupPipeline>,
}

impl Default for SubjectPortraitRecipe {
    fn default() -> Self {
        Self {
            subject_id: String::new(),
            enabled: true,
            strength_scale: 1.0,
            feature_protect: 1.0,
            retouch: None,
            liquify: None,
            makeup: None,
        }
    }
}

impl SubjectPortraitRecipe {
    /// Compute the effective retouch pipeline for this subject after applying `strength_scale`.
    pub fn effective_retouch(&self) -> Option<RetouchPipeline> {
        if !self.enabled {
            return None;
        }
        let mut r = self.retouch.clone()?;
        let s = self.strength_scale;
        r.frequency_separation.skin_evenness =
            (r.frequency_separation.skin_evenness * s).clamp(0.0, 1.0);
        r.frequency_separation.chroma_evenness =
            (r.frequency_separation.chroma_evenness * s).clamp(0.0, 1.0);
        r.auto_blemish_removal.strength =
            (r.auto_blemish_removal.strength * s).clamp(0.0, 1.0);
        r.skin_finish.mid_tone_smooth = (r.skin_finish.mid_tone_smooth * s).clamp(0.0, 1.0);
        r.skin_finish.creamy_glow = (r.skin_finish.creamy_glow * s).clamp(0.0, 1.0);
        r.skin_finish.dewy_luster = (r.skin_finish.dewy_luster * s).clamp(-1.0, 1.0);
        r.skin_unify.strength = (r.skin_unify.strength * s).clamp(0.0, 1.0);
        r.eye_brighten = (r.eye_brighten * s).clamp(0.0, 1.0);
        r.eye_detail.sclera_whiten = (r.eye_detail.sclera_whiten * s).clamp(0.0, 1.0);
        r.eye_detail.iris_clarity = (r.eye_detail.iris_clarity * s).clamp(0.0, 1.0);
        r.eye_detail.catchlight_boost = (r.eye_detail.catchlight_boost * s).clamp(0.0, 1.0);
        r.teeth_whiten = (r.teeth_whiten * s).clamp(0.0, 1.0);
        r.lip_retouch.wrinkle_smooth = (r.lip_retouch.wrinkle_smooth * s).clamp(0.0, 1.0);
        r.lip_retouch.moisture_boost = (r.lip_retouch.moisture_boost * s).clamp(0.0, 1.0);
        r.hair_retouch.remove_white_hair =
            (r.hair_retouch.remove_white_hair * s).clamp(0.0, 1.0);
        r.hair_retouch.gloss = (r.hair_retouch.gloss * s).clamp(0.0, 1.0);
        r.light_sculpt.dodge_burn_strength =
            (r.light_sculpt.dodge_burn_strength * s).clamp(0.0, 1.0);
        r.light_sculpt.eye_bag_reduce = (r.light_sculpt.eye_bag_reduce * s).clamp(0.0, 1.0);
        r.light_sculpt.nasolabial_soften = (r.light_sculpt.nasolabial_soften * s).clamp(0.0, 1.0);
        Some(r)
    }

    /// Compute the effective liquify pipeline for this subject after applying `strength_scale`.
    pub fn effective_liquify(&self) -> Option<LiquifyPipeline> {
        if !self.enabled {
            return None;
        }
        self.liquify.as_ref().map(|l| l.scaled(self.strength_scale))
    }

    /// Compute the effective makeup pipeline for this subject after applying `strength_scale`.
    pub fn effective_makeup(&self) -> Option<MakeupPipeline> {
        if !self.enabled {
            return None;
        }
        self.makeup.as_ref().map(|m| m.scaled(self.strength_scale))
    }
}

fn validate_retouch<F>(prefix: &str, r: &RetouchPipeline, check: &F) -> Result<()>
where
    F: Fn(&str, f32, f32, f32) -> Result<()>,
{
    check(
        &format!("{prefix}.auto_blemish_removal.threshold"),
        r.auto_blemish_removal.threshold,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.auto_blemish_removal.strength"),
        r.auto_blemish_removal.strength,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.frequency_separation.skin_evenness"),
        r.frequency_separation.skin_evenness,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.frequency_separation.chroma_evenness"),
        r.frequency_separation.chroma_evenness,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.frequency_separation.texture_preserve"),
        r.frequency_separation.texture_preserve,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.frequency_separation.radius_ratio"),
        r.frequency_separation.radius_ratio,
        0.002,
        0.05,
    )?;
    check(
        &format!("{prefix}.skin_finish.mid_tone_smooth"),
        r.skin_finish.mid_tone_smooth,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.skin_finish.creamy_glow"),
        r.skin_finish.creamy_glow,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.skin_finish.dewy_luster"),
        r.skin_finish.dewy_luster,
        -1.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.gray_hair_removal.strength"),
        r.gray_hair_removal.strength,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.gray_hair_removal.threshold"),
        r.gray_hair_removal.threshold,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.hair_recolor.strength"),
        r.hair_recolor.strength,
        0.0,
        1.0,
    )?;
    check(&format!("{prefix}.hair_shine"), r.hair_shine, -1.0, 1.0)?;
    check(&format!("{prefix}.hair_texture"), r.hair_texture, -1.0, 1.0)?;
    check(
        &format!("{prefix}.skin_unify.strength"),
        r.skin_unify.strength,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.skin_unify.chroma_unify"),
        r.skin_unify.chroma_unify,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.skin_unify.luma_unify"),
        r.skin_unify.luma_unify,
        0.0,
        1.0,
    )?;
    check(&format!("{prefix}.eye_brighten"), r.eye_brighten, 0.0, 1.0)?;
    check(
        &format!("{prefix}.eye_detail.sclera_whiten"),
        r.eye_detail.sclera_whiten,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.eye_detail.iris_clarity"),
        r.eye_detail.iris_clarity,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.eye_detail.catchlight_boost"),
        r.eye_detail.catchlight_boost,
        0.0,
        1.0,
    )?;
    check(&format!("{prefix}.teeth_whiten"), r.teeth_whiten, 0.0, 1.0)?;
    check(
        &format!("{prefix}.lip_retouch.wrinkle_smooth"),
        r.lip_retouch.wrinkle_smooth,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.lip_retouch.moisture_boost"),
        r.lip_retouch.moisture_boost,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.hair_retouch.remove_white_hair"),
        r.hair_retouch.remove_white_hair,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.hair_retouch.gloss"),
        r.hair_retouch.gloss,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.light_sculpt.dodge_burn_strength"),
        r.light_sculpt.dodge_burn_strength,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.light_sculpt.eye_bag_reduce"),
        r.light_sculpt.eye_bag_reduce,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.light_sculpt.nasolabial_soften"),
        r.light_sculpt.nasolabial_soften,
        0.0,
        1.0,
    )?;
    Ok(())
}

fn validate_liquify<F>(prefix: &str, l: &LiquifyPipeline, check: &F) -> Result<()>
where
    F: Fn(&str, f32, f32, f32) -> Result<()>,
{
    check(&format!("{prefix}.jawline_slim"), l.jawline_slim, -1.0, 1.0)?;
    check(
        &format!("{prefix}.cheekbone_reduce"),
        l.cheekbone_reduce,
        -1.0,
        1.0,
    )?;
    check(&format!("{prefix}.eye_enlarge"), l.eye_enlarge, -0.5, 1.0)?;
    check(&format!("{prefix}.nose_slim"), l.nose_slim, -0.5, 1.0)?;
    check(&format!("{prefix}.smile_lift"), l.smile_lift, -0.5, 1.0)?;
    check(
        &format!("{prefix}.double_chin_reduce"),
        l.double_chin_reduce,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.background_protect"),
        l.background_protect,
        0.0,
        1.0,
    )?;
    Ok(())
}

fn validate_body_reshape<F>(prefix: &str, b: &BodyReshapePipeline, check: &F) -> Result<()>
where
    F: Fn(&str, f32, f32, f32) -> Result<()>,
{
    check(&format!("{prefix}.head_shrink"), b.head_shrink, -0.3, 1.0)?;
    check(&format!("{prefix}.neck_lengthen"), b.neck_lengthen, -0.3, 1.0)?;
    check(&format!("{prefix}.shoulder_slim"), b.shoulder_slim, -0.5, 1.0)?;
    check(&format!("{prefix}.arm_slim"), b.arm_slim, -0.5, 1.0)?;
    check(&format!("{prefix}.waist_slim"), b.waist_slim, -0.5, 1.0)?;
    check(
        &format!("{prefix}.abdomen_flatten"),
        b.abdomen_flatten,
        0.0,
        1.0,
    )?;
    check(&format!("{prefix}.chest_enhance"), b.chest_enhance, -0.5, 1.0)?;
    check(&format!("{prefix}.hip_enhance"), b.hip_enhance, -0.5, 1.0)?;
    check(&format!("{prefix}.thigh_slim"), b.thigh_slim, -0.5, 1.0)?;
    check(&format!("{prefix}.calf_slim"), b.calf_slim, -0.5, 1.0)?;
    check(&format!("{prefix}.leg_lengthen"), b.leg_lengthen, 0.0, 1.0)?;
    check(
        &format!("{prefix}.collarbone_enhance"),
        b.collarbone_enhance,
        0.0,
        1.0,
    )?;
    check(
        &format!("{prefix}.background_protect"),
        b.background_protect,
        0.0,
        1.0,
    )?;
    Ok(())
}

fn validate_makeup<F>(prefix: &str, m: &MakeupPipeline, check: &F) -> Result<()>
where
    F: Fn(&str, f32, f32, f32) -> Result<()>,
{
    check(&format!("{prefix}.lipstick.opacity"), m.lipstick.opacity, 0.0, 1.0)?;
    for (i, &c) in m.lipstick.color_srgb.iter().enumerate() {
        check(&format!("{prefix}.lipstick.color_srgb[{i}]"), c, 0.0, 1.0)?;
    }
    check(&format!("{prefix}.blush.opacity"), m.blush.opacity, 0.0, 1.0)?;
    check(&format!("{prefix}.blush.spread"), m.blush.spread, 0.3, 1.5)?;
    for (i, &c) in m.blush.color_srgb.iter().enumerate() {
        check(&format!("{prefix}.blush.color_srgb[{i}]"), c, 0.0, 1.0)?;
    }
    check(
        &format!("{prefix}.eyeshadow.opacity"),
        m.eyeshadow.opacity,
        0.0,
        1.0,
    )?;
    for (i, &c) in m.eyeshadow.color_srgb.iter().enumerate() {
        check(&format!("{prefix}.eyeshadow.color_srgb[{i}]"), c, 0.0, 1.0)?;
    }
    Ok(())
}

/// Framing & geometric transform controls (applied after semantic liquify, before post-crop effects).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct GeometryPipeline {
    /// Optional normalized crop rectangle in `[0.0, 1.0]` coordinates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crop: Option<NormalizedRect>,
    /// Fine horizon straightening angle in degrees (`[-45.0, +45.0]`; positive = clockwise).
    pub straighten_deg: f32,
    /// Automatically zoom/inscribe after straightening so no black corners appear (default: `true`).
    pub auto_crop_straighten: bool,
    /// Lossless quarter-turn rotation (`-270, -180, -90, 0, 90, 180, 270`, clockwise).
    pub rotate_90: i32,
    /// Mirror image horizontally.
    pub flip_horizontal: bool,
    /// Mirror image vertically.
    pub flip_vertical: bool,
}

impl Default for GeometryPipeline {
    fn default() -> Self {
        Self {
            crop: None,
            straighten_deg: 0.0,
            auto_crop_straighten: true,
            rotate_90: 0,
            flip_horizontal: false,
            flip_vertical: false,
        }
    }
}

impl GeometryPipeline {
    pub fn is_noop(&self) -> bool {
        self.crop.is_none()
            && self.straighten_deg.abs() < 1e-4
            && self.rotate_90 == 0
            && !self.flip_horizontal
            && !self.flip_vertical
    }
}

/// Post-crop optical and film effects (Vignette & Grain).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct EffectsPipeline {
    pub vignette: VignetteConfig,
    pub grain: GrainConfig,
}

impl EffectsPipeline {
    pub fn is_noop(&self) -> bool {
        self.vignette.amount.abs() < 1e-4 && self.grain.amount < 1e-4
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct VignetteConfig {
    /// Post-crop vignette strength (`[-1.0, +1.0]`; negative darkens corners, positive brightens).
    pub amount: f32,
    /// Radial midpoint where vignette begins (`[0.0, 1.0]`, default: `0.5`).
    pub midpoint: f32,
    /// Transition softness (`[0.1, 1.0]`, default: `0.55`).
    pub feather: f32,
    /// Shape roundness (`[-1.0, +1.0]`; `-1` follows image rectangle, `+1` is circular).
    pub roundness: f32,
}

impl Default for VignetteConfig {
    fn default() -> Self {
        Self {
            amount: 0.0,
            midpoint: 0.5,
            feather: 0.55,
            roundness: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct GrainConfig {
    /// Film grain intensity (`[0.0, 1.0]`).
    pub amount: f32,
    /// Relative grain particle scale (`[0.5, 3.0]`, default: `1.0`).
    pub size: f32,
    /// Grain contrast / clumping roughness (`[0.0, 1.0]`, default: `0.5`).
    pub roughness: f32,
}

impl Default for GrainConfig {
    fn default() -> Self {
        Self {
            amount: 0.0,
            size: 1.0,
            roughness: 0.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct OutputOptions {
    /// JPEG compression quality (`1..=100`).
    pub jpeg_quality: u8,
    /// Export 16-bit precision when writing PNG/TIFF.
    pub bit_depth_16: bool,
}

impl Default for OutputOptions {
    fn default() -> Self {
        Self {
            jpeg_quality: 94,
            bit_depth_16: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hair_defaults_and_limits() {
        let mut recipe: Recipe = serde_json::from_str(r#"{"retouch":{"eye_brighten":0.2}}"#).unwrap();
        assert!(!recipe.retouch.hair_active());
        recipe.retouch.hair_shine = -1.0;
        recipe.retouch.hair_texture = 1.0;
        recipe.validate().unwrap();
        assert!(recipe.retouch.hair_active());
        for field in ["hair_texture", "hair_shine"] {
            let bad: Recipe = serde_json::from_value(serde_json::json!({"retouch":{(field):1.1}})).unwrap();
            assert!(bad.validate().is_err());
        }
        recipe.retouch.gray_hair_removal.threshold = f32::NAN;
        assert!(recipe.validate().is_err());
        recipe.retouch.gray_hair_removal = GrayHairRemoval::default();
        recipe.retouch.hair_recolor.strength = -0.1;
        assert!(recipe.validate().is_err());
        assert!(serde_json::from_str::<Recipe>(r#"{"retouch":{"hair_recolor":{"color_srgb":[256,0,0]}}}"#).is_err());
    }

    #[test]
    fn default_recipe_validates_and_generates_schema() {
        let recipe = Recipe::default();
        recipe.validate().unwrap();
        let schema = Recipe::json_schema();
        assert!(schema.get("properties").is_some());
    }

    #[test]
    fn out_of_range_exposure_is_rejected() {
        let mut recipe = Recipe::default();
        recipe.color.exposure = 9.0;
        assert!(recipe.validate().is_err());
    }

    #[test]
    fn invalid_crop_or_rotation_is_rejected() {
        let mut recipe = Recipe::default();
        recipe.geometry.rotate_90 = 45;
        assert!(recipe.validate().is_err());

        recipe.geometry.rotate_90 = 0;
        recipe.geometry.crop = Some(NormalizedRect {
            x: 0.6,
            y: 0.0,
            width: 0.5,
            height: 0.5,
        });
        assert!(recipe.validate().is_err());
    }

    #[test]
    fn subject_portrait_recipe_validates_and_rejects_duplicates() {
        let mut recipe = Recipe::default();
        recipe.portrait.subjects.push(SubjectPortraitRecipe {
            subject_id: "face_0".into(),
            enabled: true,
            strength_scale: 1.2,
            feature_protect: 0.9,
            retouch: Some(RetouchPipeline {
                eye_brighten: 0.4,
                ..Default::default()
            }),
            liquify: None,
            makeup: None,
        });
        recipe.validate().unwrap();

        // Duplicate subject_id must fail validation
        recipe.portrait.subjects.push(SubjectPortraitRecipe {
            subject_id: "face_0".into(),
            ..Default::default()
        });
        assert!(recipe.validate().is_err());
    }

    #[test]
    fn legacy_v1_json_without_portrait_field_deserializes_cleanly() {
        let legacy = r#"{"schema_version":1,"color":{"exposure":0.25}}"#;
        let parsed: Recipe = serde_json::from_str(legacy).unwrap();
        parsed.validate().unwrap();
        assert!(parsed.portrait.protect_features);
        assert!(parsed.portrait.subjects.is_empty());
    }

    #[test]
    fn skin_finish_defaults_and_limits() {
        let mut recipe: Recipe = serde_json::from_str(r#"{"retouch":{"eye_brighten":0.1}}"#).unwrap();
        assert!(recipe.retouch.skin_finish.is_noop());
        recipe.retouch.skin_finish.mid_tone_smooth = 0.6;
        recipe.retouch.skin_finish.creamy_glow = 0.45;
        recipe.retouch.skin_finish.dewy_luster = -0.5;
        assert!(!recipe.retouch.skin_finish.is_noop());
        recipe.validate().unwrap();

        for (field, val) in [
            ("mid_tone_smooth", -0.1),
            ("mid_tone_smooth", 1.1),
            ("creamy_glow", -0.1),
            ("creamy_glow", 1.1),
            ("dewy_luster", -1.1),
            ("dewy_luster", 1.1),
        ] {
            let bad: Recipe = serde_json::from_value(serde_json::json!({
                "retouch": { "skin_finish": { (field): val } }
            }))
            .unwrap();
            assert!(bad.validate().is_err(), "expected {field}={val} to fail validation");
        }
    }
}
