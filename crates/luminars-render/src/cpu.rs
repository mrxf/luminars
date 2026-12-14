//! Production-quality Rayon CPU linear-light rendering pipeline.
//!
//! Serves both as:
//! 1. The zero-dependency fallback on headless servers / CI runners without GPU drivers.
//! 2. The mathematical golden reference against which WGSL GPU shaders are validated.

use crate::backend::{RenderBackend, RenderInput};
use crate::tiling::plan_tiles;
use luminars_core::color::{
    hsl_to_rgb, linear_luma, linear_to_srgb, rgb_to_hsl, srgb_to_linear, white_balance_gains,
};
use luminars_core::{ColorPipeline, FaceSummary, LinearImage, LiquifyPipeline, Lut3D, MaskBuffer, Recipe, Result};
use luminars_vision::{guided_filter, guided_filter_upsample};
use rayon::prelude::*;

#[derive(Debug, Default, Clone)]
pub struct CpuBackend;

impl RenderBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu-rayon-linear-f32"
    }

    fn render(&self, input: &RenderInput<'_>) -> Result<LinearImage> {
        input.recipe.validate()?;

        let img = input.image;
        let full_short_edge = img.short_edge();

        // Determine spatial filter radius once using full image scale (resolution-independent!)
        let fs_radius = ((full_short_edge as f32 * input.recipe.retouch.frequency_separation.radius_ratio)
            .round() as u32)
            .clamp(2, 64);

        let mask_gf_radius = ((full_short_edge as f32 * 0.015).round() as usize).clamp(2, 64);
        let fine_gf_radius = ((full_short_edge as f32 * 0.008).round() as usize).clamp(2, 64);

        let needs_tiling = img.width > input.options.max_tile_size
            || img.height > input.options.max_tile_size;

        let graded_and_retouched = if needs_tiling {
            let halo = (fs_radius * 4 + mask_gf_radius as u32 * 2).max(24);
            let tiles = plan_tiles(img.width, img.height, input.options.max_tile_size, halo);
            let mut dst = LinearImage::new(img.width, img.height)?;

            for tile in tiles {
                let patch = img.extract_region(tile.src_x, tile.src_y, tile.src_w, tile.src_h)?;
                let skin_patch = extract_upsampled_mask_for_tile(
                    input.analysis.map(|a| &a.skin_mask),
                    img.width,
                    img.height,
                    &patch,
                    tile.src_x,
                    tile.src_y,
                    Some((mask_gf_radius, 2e-3)),
                )?;
                let blemish_patch = extract_upsampled_mask_for_tile(
                    input.analysis.and_then(|a| a.blemish_mask.as_ref()),
                    img.width,
                    img.height,
                    &patch,
                    tile.src_x,
                    tile.src_y,
                    None,
                )?;
                let eye_patch = if input.recipe.retouch.eye_brighten > 1e-4 {
                    extract_upsampled_mask_for_tile(
                        input.analysis.and_then(|a| a.eye_mask.as_ref()),
                        img.width,
                        img.height,
                        &patch,
                        tile.src_x,
                        tile.src_y,
                        Some((fine_gf_radius, 1e-3)),
                    )?
                } else {
                    None
                };
                let teeth_patch = if input.recipe.retouch.teeth_whiten > 1e-4 {
                    extract_upsampled_mask_for_tile(
                        input.analysis.and_then(|a| a.teeth_mask.as_ref()),
                        img.width,
                        img.height,
                        &patch,
                        tile.src_x,
                        tile.src_y,
                        Some((fine_gf_radius, 1e-3)),
                    )?
                } else {
                    None
                };

                let masks = PatchMasks {
                    skin: skin_patch.as_ref(),
                    blemish: blemish_patch.as_ref(),
                    eye: eye_patch.as_ref(),
                    teeth: teeth_patch.as_ref(),
                };

                let processed = render_patch(
                    &patch,
                    input.recipe,
                    &masks,
                    input.lut,
                    fs_radius as usize,
                )?;

                for dy in 0..tile.dst_h {
                    let src_row = (tile.pad_top + dy) as usize * processed.width as usize;
                    let dst_row = (tile.dst_y + dy) as usize * dst.width as usize;
                    for dx in 0..tile.dst_w {
                        dst.pixels[dst_row + (tile.dst_x + dx) as usize] =
                            processed.pixels[src_row + (tile.pad_left + dx) as usize];
                    }
                }
            }
            dst
        } else {
            let skin_mask = match input.analysis {
                Some(a) => Some(guided_filter_upsample(&a.skin_mask, img, 0.015, 2e-3)?),
                None => None,
            };
            let blemish_mask = match input.analysis.and_then(|a| a.blemish_mask.as_ref()) {
                Some(m) => Some(m.resize_bilinear(img.width, img.height)?),
                None => None,
            };
            let eye_mask = if input.recipe.retouch.eye_brighten > 1e-4 {
                match input.analysis.and_then(|a| a.eye_mask.as_ref()) {
                    Some(m) => Some(guided_filter_upsample(m, img, 0.008, 1e-3)?),
                    None => None,
                }
            } else {
                None
            };
            let teeth_mask = if input.recipe.retouch.teeth_whiten > 1e-4 {
                match input.analysis.and_then(|a| a.teeth_mask.as_ref()) {
                    Some(m) => Some(guided_filter_upsample(m, img, 0.008, 1e-3)?),
                    None => None,
                }
            } else {
                None
            };

            let masks = PatchMasks {
                skin: skin_mask.as_ref(),
                blemish: blemish_mask.as_ref(),
                eye: eye_mask.as_ref(),
                teeth: teeth_mask.as_ref(),
            };
            render_patch(img, input.recipe, &masks, input.lut, fs_radius as usize)?
        };

        // Stage 3: Inverse-warp geometric liquify (runs on whole frame with smooth falloff)
        if !input.recipe.liquify.is_noop()
            && let Some(analysis) = input.analysis
            && !analysis.faces.is_empty()
        {
            return apply_liquify(&graded_and_retouched, &input.recipe.liquify, &analysis.faces);
        }

        Ok(graded_and_retouched)
    }
}

pub(crate) struct PatchMasks<'a> {
    pub skin: Option<&'a MaskBuffer>,
    pub blemish: Option<&'a MaskBuffer>,
    pub eye: Option<&'a MaskBuffer>,
    pub teeth: Option<&'a MaskBuffer>,
}

fn extract_upsampled_mask_for_tile(
    coarse: Option<&MaskBuffer>,
    full_w: u32,
    full_h: u32,
    patch: &LinearImage,
    src_x: i32,
    src_y: i32,
    gf_params: Option<(usize, f32)>,
) -> Result<Option<MaskBuffer>> {
    let Some(mask) = coarse else {
        return Ok(None);
    };
    let sx = mask.width as f32 / full_w as f32;
    let sy = mask.height as f32 / full_h as f32;
    let mut data = Vec::with_capacity((patch.width as usize) * (patch.height as usize));
    for dy in 0..patch.height as i32 {
        let fy = ((src_y + dy) as f32 + 0.5) * sy - 0.5;
        for dx in 0..patch.width as i32 {
            let fx = ((src_x + dx) as f32 + 0.5) * sx - 0.5;
            data.push(mask.sample_bilinear(fx, fy));
        }
    }
    let upsampled = MaskBuffer {
        width: patch.width,
        height: patch.height,
        data,
    };
    if let Some((radius, eps)) = gf_params {
        let guidance = patch.to_luma_mask();
        let refined = guided_filter(&guidance, &upsampled, radius, eps)?;
        Ok(Some(refined))
    } else {
        Ok(Some(upsampled))
    }
}

/// Core pixel pipeline operating on a single image or tile patch.
pub(crate) fn render_patch(
    src: &LinearImage,
    recipe: &Recipe,
    masks: &PatchMasks<'_>,
    lut: Option<&Lut3D>,
    fs_radius: usize,
) -> Result<LinearImage> {
    // Stage 1: Linear color grading + skin tone HSL + 3D LUT
    let mut graded = apply_color_pipeline(src, &recipe.color, masks.skin, lut)?;

    // Stage 2: Edge-preserving Frequency Separation smoothing + blemish suppression
    let fs = &recipe.retouch.frequency_separation;
    let blemish_active = recipe.retouch.auto_blemish_removal.enabled && masks.blemish.is_some();
    if fs.skin_evenness > 1e-4 || blemish_active {
        graded = apply_frequency_separation(
            &graded,
            recipe,
            masks.skin,
            masks.blemish,
            fs_radius,
        )?;
    }

    // Stage 2b: Semantic eye brightening & teeth whitening (driven by BiSeNet masks)
    let eye_active = recipe.retouch.eye_brighten > 1e-4 && masks.eye.is_some();
    let teeth_active = recipe.retouch.teeth_whiten > 1e-4 && masks.teeth.is_some();
    if eye_active || teeth_active {
        graded = apply_localized_feature_retouch(&graded, recipe, masks)?;
    }

    Ok(graded)
}

/// Stage 1: Physically-grounded linear color grading.
pub fn apply_color_pipeline(
    src: &LinearImage,
    color: &ColorPipeline,
    skin_mask: Option<&MaskBuffer>,
    lut: Option<&Lut3D>,
) -> Result<LinearImage> {
    let exp_mult = 2.0f32.powf(color.exposure);
    let wb = white_balance_gains(color.temp_offset, color.tint);
    let has_skin_adjust = color.skin_tone.hue_shift.abs() > 1e-4
        || color.skin_tone.saturation.abs() > 1e-4
        || color.skin_tone.luminance.abs() > 1e-4;

    let pixels: Vec<[f32; 4]> = src
        .pixels
        .par_iter()
        .enumerate()
        .map(|(idx, px)| {
            // 1. Exposure + White Balance in linear light
            let mut r = (px[0] * exp_mult * wb[0]).max(0.0);
            let mut g = (px[1] * exp_mult * wb[1]).max(0.0);
            let mut b = (px[2] * exp_mult * wb[2]).max(0.0);

            // 2. Smooth highlight / shadow tonal shaping in linear space
            let y = linear_luma([r, g, b]);
            if color.highlights.abs() > 1e-4 || color.shadows.abs() > 1e-4 {
                let shadow_w = (1.0 - (y / 0.25).clamp(0.0, 1.0)).powi(2);
                let high_w = ((y - 0.35) / 0.65).clamp(0.0, 1.0).powi(2);
                let tone_ev = color.shadows * 0.9 * shadow_w + color.highlights * 0.8 * high_w;
                let gain = 2.0f32.powf(tone_ev);
                r *= gain;
                g *= gain;
                b *= gain;
            }

            // 3. Soft shoulder roll-off to keep highlights filmic when exposure > 0
            r = soft_shoulder(r);
            g = soft_shoulder(g);
            b = soft_shoulder(b);

            // 4. Filmic S-curve contrast in perceptual (sRGB) space around mid-gray (0.5)
            let mut sr = linear_to_srgb(r);
            let mut sg = linear_to_srgb(g);
            let mut sb = linear_to_srgb(b);

            if color.contrast.abs() > 1e-4 {
                let k = 1.0 + color.contrast * 0.85;
                sr = apply_contrast(sr, k);
                sg = apply_contrast(sg, k);
                sb = apply_contrast(sb, k);
            }

            // 5. Vibrance (skin-protected) & Saturation
            if color.saturation.abs() > 1e-4 || color.vibrance.abs() > 1e-4 {
                let sw = skin_mask.map(|m| m.data[idx]).unwrap_or(0.0);
                let l = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
                let max_c = sr.max(sg).max(sb);
                let min_c = sr.min(sg).min(sb);
                let sat = max_c - min_c;
                // Vibrance boosts low-sat pixels more and backs off on skin
                let vib_boost = color.vibrance * (1.0 - sat) * (1.0 - 0.65 * sw);
                let total_sat = (1.0 + color.saturation + vib_boost).clamp(0.0, 2.2);
                sr = (l + (sr - l) * total_sat).clamp(0.0, 1.0);
                sg = (l + (sg - l) * total_sat).clamp(0.0, 1.0);
                sb = (l + (sb - l) * total_sat).clamp(0.0, 1.0);
            }

            // 6. Targeted skin-tone HSL adjustment
            if has_skin_adjust {
                let sw = skin_mask.map(|m| m.data[idx]).unwrap_or(0.0);
                if sw > 1e-3 {
                    let mut hsl = rgb_to_hsl([sr, sg, sb]);
                    hsl[0] = (hsl[0] + color.skin_tone.hue_shift * sw).rem_euclid(360.0);
                    hsl[1] = (hsl[1] * (1.0 + color.skin_tone.saturation * 0.5 * sw)).clamp(0.0, 1.0);
                    hsl[2] = (hsl[2] + color.skin_tone.luminance * 0.18 * sw).clamp(0.0, 1.0);
                    let adj = hsl_to_rgb(hsl);
                    sr = adj[0];
                    sg = adj[1];
                    sb = adj[2];
                }
            }

            // 7. Optional 3D LUT (.cube) trilinear interpolation in sRGB space
            if let Some(lut3d) = lut
                && color.lut_strength > 1e-4
            {
                let mapped = lut3d.sample([sr, sg, sb]);
                let t = color.lut_strength;
                sr = sr + (mapped[0] - sr) * t;
                sg = sg + (mapped[1] - sg) * t;
                sb = sb + (mapped[2] - sb) * t;
            }

            [
                srgb_to_linear(sr),
                srgb_to_linear(sg),
                srgb_to_linear(sb),
                px[3],
            ]
        })
        .collect();

    LinearImage::from_pixels(src.width, src.height, pixels)
}

/// Stage 2: Edge-preserving Frequency Separation skin smoothing + blemish suppression.
///
/// Unlike naive Gaussian blur separation (which halos around hair and jawline), we extract
/// the low-frequency layer with a **Guided Filter** guided by luminance, then blend
/// `reconstructed = smoothed_low + high * texture_preserve` strictly inside the skin mask.
fn apply_frequency_separation(
    src: &LinearImage,
    recipe: &Recipe,
    skin_mask: Option<&MaskBuffer>,
    blemish_mask: Option<&MaskBuffer>,
    radius: usize,
) -> Result<LinearImage> {
    let w = src.width;
    let h = src.height;
    let n = (w as usize) * (h as usize);

    let guidance = src.to_luma_mask();
    let mut ch_r = Vec::with_capacity(n);
    let mut ch_g = Vec::with_capacity(n);
    let mut ch_b = Vec::with_capacity(n);
    for px in &src.pixels {
        ch_r.push(px[0]);
        ch_g.push(px[1]);
        ch_b.push(px[2]);
    }

    // Edge-preserving low-frequency base layer (eps controls edge-stopping sensitivity)
    let low_r = guided_filter(&guidance, &MaskBuffer { width: w, height: h, data: ch_r }, radius, 0.015)?;
    let low_g = guided_filter(&guidance, &MaskBuffer { width: w, height: h, data: ch_g }, radius, 0.015)?;
    let low_b = guided_filter(&guidance, &MaskBuffer { width: w, height: h, data: ch_b }, radius, 0.015)?;

    // Second wider pass on low frequency for commercial "neutral-gray" tone evenness
    let smooth_radius = (radius * 2).min(64);
    let even_r = guided_filter(&guidance, &low_r, smooth_radius, 0.04)?;
    let even_g = guided_filter(&guidance, &low_g, smooth_radius, 0.04)?;
    let even_b = guided_filter(&guidance, &low_b, smooth_radius, 0.04)?;

    let evenness = recipe.retouch.frequency_separation.skin_evenness;
    let tex_preserve = recipe.retouch.frequency_separation.texture_preserve;
    let blemish_cfg = &recipe.retouch.auto_blemish_removal;

    let pixels: Vec<[f32; 4]> = (0..n)
        .into_par_iter()
        .map(|idx| {
            let orig = src.pixels[idx];
            let sw = skin_mask.map(|m| m.data[idx]).unwrap_or(0.0);
            if sw <= 1e-4 {
                return orig;
            }

            // Signed high-frequency skin pore detail (no 8-bit clipping!)
            let hi_r = orig[0] - low_r.data[idx];
            let hi_g = orig[1] - low_g.data[idx];
            let hi_b = orig[2] - low_b.data[idx];

            // Even out blotchy low-frequency shading while preserving pores
            let base_r = low_r.data[idx] + (even_r.data[idx] - low_r.data[idx]) * evenness;
            let base_g = low_g.data[idx] + (even_g.data[idx] - low_g.data[idx]) * evenness;
            let base_b = low_b.data[idx] + (even_b.data[idx] - low_b.data[idx]) * evenness;

            // Optional localized blemish attenuation (suppresses high-frequency spot deficit)
            let mut detail_scale = tex_preserve;
            if blemish_cfg.enabled
                && let Some(bm) = blemish_mask
            {
                let b_score = bm.data[idx];
                if b_score > blemish_cfg.threshold {
                    let norm = ((b_score - blemish_cfg.threshold)
                        / (1.0 - blemish_cfg.threshold).max(1e-4))
                    .clamp(0.0, 1.0);
                    detail_scale *= 1.0 - norm * blemish_cfg.strength;
                }
            }

            let ret_r = (base_r + hi_r * detail_scale).max(0.0);
            let ret_g = (base_g + hi_g * detail_scale).max(0.0);
            let ret_b = (base_b + hi_b * detail_scale).max(0.0);

            [
                orig[0] + (ret_r - orig[0]) * sw,
                orig[1] + (ret_g - orig[1]) * sw,
                orig[2] + (ret_b - orig[2]) * sw,
                orig[3],
            ]
        })
        .collect();

    LinearImage::from_pixels(w, h, pixels)
}

/// Stage 2b: Localized eye brightening (sclera/catchlight lift preserving dark pupils) and
/// teeth whitening (warm/yellow cast neutralization + gentle luminance lift).
fn apply_localized_feature_retouch(
    src: &LinearImage,
    recipe: &Recipe,
    masks: &PatchMasks<'_>,
) -> Result<LinearImage> {
    let eye_strength = recipe.retouch.eye_brighten;
    let teeth_strength = recipe.retouch.teeth_whiten;

    let pixels: Vec<[f32; 4]> = src
        .pixels
        .par_iter()
        .enumerate()
        .map(|(idx, &orig)| {
            let mut r = orig[0];
            let mut g = orig[1];
            let mut b = orig[2];

            // Eye brightening: protect dark pupils/lashes via luminance gate, lift sclera & catchlights
            if eye_strength > 1e-4
                && let Some(em) = masks.eye
            {
                let ew = em.data[idx];
                if ew > 1e-3 {
                    let y = linear_luma([r, g, b]);
                    let sclera_gate = smoothstep(0.06, 0.28, y);
                    let w = ew * sclera_gate * eye_strength;
                    let gain = 1.0 + 0.35 * w;
                    // Subtle desaturation removes reddish/tired veins in sclera
                    let neutral = linear_luma([r * gain, g * gain, b * gain]);
                    let desat = 0.25 * w;
                    r = soft_shoulder(r * gain * (1.0 - desat) + neutral * desat);
                    g = soft_shoulder(g * gain * (1.0 - desat) + neutral * desat);
                    b = soft_shoulder(b * gain * (1.0 - desat) + neutral * desat);
                }
            }

            // Teeth whitening: neutralize yellow hue cast and gently brighten mid-high tooth pixels
            if teeth_strength > 1e-4
                && let Some(tm) = masks.teeth
            {
                let tw = tm.data[idx];
                if tw > 1e-3 {
                    let y = linear_luma([r, g, b]);
                    let tooth_gate = smoothstep(0.08, 0.30, y);
                    let w = tw * tooth_gate * teeth_strength;
                    let mut hsl = rgb_to_hsl([
                        linear_to_srgb(r),
                        linear_to_srgb(g),
                        linear_to_srgb(b),
                    ]);
                    // Yellow-warm hue window (~18°..75°): attenuate saturation more strongly
                    let yellow_w = if (15.0..=80.0).contains(&hsl[0]) {
                        1.0
                    } else {
                        0.4
                    };
                    hsl[1] = (hsl[1] * (1.0 - 0.65 * w * yellow_w)).clamp(0.0, 1.0);
                    hsl[2] = (hsl[2] + 0.12 * w).clamp(0.0, 1.0);
                    let srgb = hsl_to_rgb(hsl);
                    r = srgb_to_linear(srgb[0]);
                    g = srgb_to_linear(srgb[1]);
                    b = srgb_to_linear(srgb[2]);
                }
            }

            [r, g, b, orig[3]]
        })
        .collect();

    LinearImage::from_pixels(src.width, src.height, pixels)
}

#[inline]
fn find_anchor(face: &FaceSummary, name: &str, fallback: [f32; 2]) -> [f32; 2] {
    face.anchors
        .iter()
        .find(|a| a.name == name)
        .map(|a| [a.position.x, a.position.y])
        .unwrap_or(fallback)
}

/// Stage 3: Smooth inverse-warp liquify driven by canonical FaceMesh anchors (falling back to
/// face bounding-box ratios when landmarks are unavailable).
///
/// Inverse warping (`src = dst + disp`) avoids holes and naturally anchors backgrounds at zero
/// displacement outside the face's influence radius.
fn apply_liquify(
    src: &LinearImage,
    liquify: &LiquifyPipeline,
    faces: &[FaceSummary],
) -> Result<LinearImage> {
    let target_faces: Vec<&FaceSummary> = match liquify.target_face_index {
        Some(idx) => faces.iter().filter(|f| f.index == idx).collect(),
        None => faces.iter().collect(),
    };
    if target_faces.is_empty() {
        return Ok(src.clone());
    }

    // Pre-extract semantic anchors once per face so the per-pixel inner loop stays allocation-free
    struct FaceWarpAnchors {
        fw: f32,
        fh: f32,
        jaw_left: [f32; 2],
        jaw_right: [f32; 2],
        cheek_left: [f32; 2],
        cheek_right: [f32; 2],
        eye_left: [f32; 2],
        eye_right: [f32; 2],
        nose_left: [f32; 2],
        nose_right: [f32; 2],
    }

    let prepared: Vec<FaceWarpAnchors> = target_faces
        .iter()
        .map(|face| {
            let cx = face.bbox.x + face.bbox.width * 0.5;
            let fw = face.bbox.width.max(1e-4);
            let fh = face.bbox.height.max(1e-4);
            let y0 = face.bbox.y;

            FaceWarpAnchors {
                fw,
                fh,
                jaw_left: find_anchor(face, "jaw_left", [cx - fw * 0.42, y0 + fh * 0.72]),
                jaw_right: find_anchor(face, "jaw_right", [cx + fw * 0.42, y0 + fh * 0.72]),
                cheek_left: find_anchor(face, "cheek_left", [cx - fw * 0.46, y0 + fh * 0.50]),
                cheek_right: find_anchor(face, "cheek_right", [cx + fw * 0.46, y0 + fh * 0.50]),
                eye_left: find_anchor(face, "left_eye_center", [cx - fw * 0.20, y0 + fh * 0.38]),
                eye_right: find_anchor(face, "right_eye_center", [cx + fw * 0.20, y0 + fh * 0.38]),
                nose_left: find_anchor(face, "nose_left_wing", [cx - fw * 0.11, y0 + fh * 0.58]),
                nose_right: find_anchor(face, "nose_right_wing", [cx + fw * 0.11, y0 + fh * 0.58]),
            }
        })
        .collect();

    let w = src.width as f32;
    let h = src.height as f32;

    let pixels: Vec<[f32; 4]> = (0..src.height)
        .into_par_iter()
        .flat_map_iter(|y| {
            let faces_ref = &prepared;
            (0..src.width).map(move |x| {
                let u = (x as f32 + 0.5) / w;
                let v = (y as f32 + 0.5) / h;
                let mut du = 0.0f32;
                let mut dv = 0.0f32;

                for face in faces_ref {
                    let fw = face.fw;
                    let fh = face.fh;

                    // Jawline slimming: pull left/right lower cheek contours inward toward midline
                    if liquify.jawline_slim.abs() > 1e-4 {
                        let rad_x = fw * 0.32;
                        let rad_y = fh * 0.26;
                        for (side, anchor) in [(-1.0f32, face.jaw_left), (1.0f32, face.jaw_right)] {
                            let dx = (u - anchor[0]) / rad_x;
                            let dy = (v - anchor[1]) / rad_y;
                            let falloff = (-0.5 * (dx * dx + dy * dy)).exp();
                            du += side * liquify.jawline_slim * fw * 0.055 * falloff;
                        }
                    }

                    // Cheekbone reduction: upper-mid cheek contour
                    if liquify.cheekbone_reduce.abs() > 1e-4 {
                        let rad_x = fw * 0.28;
                        let rad_y = fh * 0.22;
                        for (side, anchor) in [(-1.0f32, face.cheek_left), (1.0f32, face.cheek_right)]
                        {
                            let dx = (u - anchor[0]) / rad_x;
                            let dy = (v - anchor[1]) / rad_y;
                            let falloff = (-0.5 * (dx * dx + dy * dy)).exp();
                            du += side * liquify.cheekbone_reduce * fw * 0.045 * falloff;
                        }
                    }

                    // Eye enlargement: radial pinch in inverse coordinates centered on FaceMesh eyes
                    if liquify.eye_enlarge.abs() > 1e-4 {
                        let rad = fw * 0.15;
                        for anchor in [face.eye_left, face.eye_right] {
                            let dx = u - anchor[0];
                            let dy = v - anchor[1];
                            let r2 = (dx * dx + dy * dy) / (rad * rad);
                            if r2 < 3.0 {
                                let falloff = (-0.5 * r2).exp();
                                let s = liquify.eye_enlarge * 0.14 * falloff;
                                du -= dx * s;
                                dv -= dy * s;
                            }
                        }
                    }

                    // Nose wing slimming: gently pull left/right nasal alae inward
                    if liquify.nose_slim.abs() > 1e-4 {
                        let rad_x = fw * 0.11;
                        let rad_y = fh * 0.12;
                        for (side, anchor) in [(-1.0f32, face.nose_left), (1.0f32, face.nose_right)]
                        {
                            let dx = (u - anchor[0]) / rad_x;
                            let dy = (v - anchor[1]) / rad_y;
                            let falloff = (-0.5 * (dx * dx + dy * dy)).exp();
                            du += side * liquify.nose_slim * fw * 0.032 * falloff;
                        }
                    }
                }

                let src_x = (u + du) * w - 0.5;
                let src_y = (v + dv) * h - 0.5;
                src.sample_bicubic(src_x, src_y)
            })
        })
        .collect();

    LinearImage::from_pixels(src.width, src.height, pixels)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn soft_shoulder(x: f32) -> f32 {
    if x <= 0.85 {
        x.max(0.0)
    } else {
        // Asymptotic knee compressing [0.85, +inf) smoothly into [0.85, 1.0)
        0.85 + 0.15 * ((x - 0.85) / (x - 0.85 + 0.15))
    }
}

#[inline]
fn apply_contrast(v: f32, k: f32) -> f32 {
    let centered = (v - 0.5) * k + 0.5;
    centered.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_recipe_preserves_image() {
        let mut img = LinearImage::new(16, 16).unwrap();
        for p in &mut img.pixels {
            *p = [0.25, 0.40, 0.60, 1.0];
        }
        let recipe = Recipe::default();
        let backend = CpuBackend;
        let out = backend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: None,
                lut: None,
                options: Default::default(),
            })
            .unwrap();
        for (a, b) in img.pixels.iter().zip(out.pixels.iter()) {
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn positive_exposure_brightens_linearly() {
        let mut img = LinearImage::new(8, 8).unwrap();
        for p in &mut img.pixels {
            *p = [0.1, 0.1, 0.1, 1.0];
        }
        let mut recipe = Recipe::default();
        recipe.color.exposure = 1.0; // +1 EV = 2x linear light
        let out = CpuBackend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: None,
                lut: None,
                options: Default::default(),
            })
            .unwrap();
        assert!((out.pixels[0][0] - 0.2).abs() < 1e-3);
    }

    #[test]
    fn eye_brighten_and_teeth_whiten_respect_semantic_masks() {
        let mut img = LinearImage::new(16, 16).unwrap();
        // Warm yellowish-white pixel inside masks
        for p in &mut img.pixels {
            *p = [0.40, 0.36, 0.20, 1.0];
        }

        let skin_mask = MaskBuffer::filled(16, 16, 0.0).unwrap();
        let mut eye_mask = MaskBuffer::filled(16, 16, 0.0).unwrap();
        let mut teeth_mask = MaskBuffer::filled(16, 16, 0.0).unwrap();
        // Top-left quadrant = eyes, bottom-right quadrant = teeth
        for y in 0..8 {
            for x in 0..8 {
                eye_mask.data[(y * 16 + x) as usize] = 1.0;
            }
        }
        for y in 8..16 {
            for x in 8..16 {
                teeth_mask.data[(y * 16 + x) as usize] = 1.0;
            }
        }

        let analysis = luminars_vision::VisionAnalysis {
            backend_name: "test".into(),
            skin_mask,
            eye_mask: Some(eye_mask),
            teeth_mask: Some(teeth_mask),
            blemish_mask: None,
            blemish_count: 0,
            faces: Vec::new(),
        };

        let mut recipe = Recipe::default();
        recipe.retouch.eye_brighten = 0.8;
        recipe.retouch.teeth_whiten = 0.8;

        let out = CpuBackend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: Some(&analysis),
                lut: None,
                options: Default::default(),
            })
            .unwrap();

        // Eye region brightened
        let eye_px = out.pixels[2 * 16 + 2];
        assert!(linear_luma([eye_px[0], eye_px[1], eye_px[2]]) > linear_luma([0.40, 0.36, 0.20]));

        // Teeth region neutralized yellow (blue channel increases relative to red) and brightened
        let teeth_px = out.pixels[12 * 16 + 12];
        assert!(teeth_px[2] > 0.24, "expected whiter teeth (higher B), got {:?}", teeth_px);

        // Unmasked top-right quadrant unchanged
        let bg_px = out.pixels[2 * 16 + 12];
        assert!((bg_px[0] - 0.40).abs() < 1e-3);
    }

    #[test]
    fn anchor_driven_liquify_warps_face_while_preserving_background() {
        let mut img = LinearImage::new(32, 32).unwrap();
        for y in 0..32 {
            for x in 0..32 {
                // Vertical stripe pattern so horizontal warp is clearly observable
                let v = if x % 2 == 0 { 0.8 } else { 0.2 };
                img.pixels[(y * 32 + x) as usize] = [v, v, v, 1.0];
            }
        }

        let face = FaceSummary {
            index: 0,
            confidence: 0.99,
            bbox: luminars_core::NormalizedRect {
                x: 0.25,
                y: 0.25,
                width: 0.5,
                height: 0.5,
            },
            area_ratio: 0.25,
            pose_deg: Some([0.0, 0.0, 0.0]),
            anchors: vec![
                luminars_core::NamedAnchor {
                    name: "jaw_left".into(),
                    position: luminars_core::NormalizedPoint { x: 0.32, y: 0.62 },
                },
                luminars_core::NamedAnchor {
                    name: "jaw_right".into(),
                    position: luminars_core::NormalizedPoint { x: 0.68, y: 0.62 },
                },
                luminars_core::NamedAnchor {
                    name: "nose_left_wing".into(),
                    position: luminars_core::NormalizedPoint { x: 0.45, y: 0.52 },
                },
                luminars_core::NamedAnchor {
                    name: "nose_right_wing".into(),
                    position: luminars_core::NormalizedPoint { x: 0.55, y: 0.52 },
                },
            ],
        };

        let analysis = luminars_vision::VisionAnalysis {
            backend_name: "test".into(),
            skin_mask: MaskBuffer::filled(32, 32, 0.0).unwrap(),
            eye_mask: None,
            teeth_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: vec![face],
        };

        let mut recipe = Recipe::default();
        recipe.liquify.jawline_slim = 0.6;
        recipe.liquify.nose_slim = 0.5;

        let out = CpuBackend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: Some(&analysis),
                lut: None,
                options: Default::default(),
            })
            .unwrap();

        // Corner pixel far from face must remain unchanged (background lock)
        assert!((out.pixels[0][0] - img.pixels[0][0]).abs() < 1e-3);
        // Pixel right at jaw_left anchor (x=10, y=20) should have shifted
        let idx = 20 * 32 + 10;
        assert!((out.pixels[idx][0] - img.pixels[idx][0]).abs() > 0.01);
    }
}
