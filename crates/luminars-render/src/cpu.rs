//! Production-quality Rayon CPU linear-light rendering pipeline.
//!
//! Executes the full Lightroom-grade + AI portrait retouching stack:
//! - Source: protected skin mask and sparse local blemish healing.
//! - Stage 1: Exposure, White Balance, Highlights/Shadows/Whites/Blacks, Dehaze, Soft Shoulder,
//!   Perceptual Brightness, Contrast, Skin-Protected Vibrance & Saturation, 8-Band HSL Mixer,
//!   Skin-Targeted HSL, 3-Way Color Grading, 256-entry Tone Curve LUT, and `.cube` 3D LUT.
//! - Stage 1b: Denoise (edge-preserving luminance + opponent chroma), Clarity, Texture, and
//!   edge-masked Unsharp Mask Sharpening.
//! - Stage 2 & 2b: Edge-preserving Guided Filter Frequency Separation,
//!   semantic eye brightening, and teeth whitening.
//! - Stage 3: FaceMesh anchor-driven inverse-warp liquify (Catmull-Rom bicubic).
//! - Stage 4: Geometry & Framing (rotate 90, flip, straighten with auto-crop, normalized crop).
//! - Stage 5: Post-Crop Vignette & Deterministic Film Grain.
//!
//! Serves both as the zero-dependency fallback on headless/CI hosts and the mathematical
//! golden reference against which `WgpuBackend` WGSL Compute Shaders are verified (`Δ < 1e-3`).

use crate::backend::{RenderBackend, RenderInput};
use crate::curve::{
    BakedToneCurve, HSL_BAND_ANCHORS, ResolvedGeometry, hash_to_signed_f32, pcg_hash,
};
use crate::light_field::LightField;
use crate::makeup::{MakeupMasks, apply_makeup_2d};
use crate::portrait::{ProtectedSkinMasks, heal_spots, protected_skin_masks};
use crate::tiling::plan_tiles;
use crate::warp::WarpField;
use luminars_core::color::{
    hsl_to_rgb, lab_to_linear_rgb, linear_luma, linear_rgb_to_lab, linear_to_srgb, rgb_to_hsl,
    srgb_to_linear, white_balance_gains,
};
use luminars_core::{
    ColorGrading, ColorPipeline, DetailPipeline, EffectsPipeline, FaceSummary, GeometryPipeline,
    HairRetouchConfig, HslMixer, LinearImage, LiquifyPipeline, Lut3D, MaskBuffer, Recipe, Result,
    RetouchPipeline, SkinUnifyConfig,
};
use luminars_vision::{
    GuidedGuidanceStats, MaskKind, PortraitAnalysis, box_filter, guided_filter,
    guided_filter_upsample, subtract_mask, union_masks,
};
use rayon::prelude::*;

#[derive(Debug, Default, Clone)]
pub struct CpuBackend;

/// Resolution-independent spatial filter radii computed once from full-image dimensions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PatchRadii {
    pub fs_radius: usize,
    pub heal_radius: usize,
    pub clarity_radius: usize,
    pub texture_radius: usize,
    pub sharpen_radius: usize,
    pub denoise_luma_radius: usize,
    pub denoise_color_radius: usize,
    pub mask_gf_radius: usize,
    pub fine_gf_radius: usize,
}

impl PatchRadii {
    pub fn from_short_edge(short_edge: u32, recipe: &Recipe) -> Self {
        let se = short_edge as f32;
        Self {
            heal_radius: ((se * 0.016).round() as usize).clamp(3, 64),
            fs_radius: ((se * recipe.retouch.frequency_separation.radius_ratio).round() as usize)
                .clamp(2, 64),
            clarity_radius: ((se * 0.025).round() as usize).clamp(4, 48),
            texture_radius: ((se * 0.006).round() as usize).clamp(2, 16),
            sharpen_radius: ((se * recipe.detail.sharpening.radius_ratio).round() as usize)
                .clamp(1, 12),
            denoise_luma_radius: ((se * 0.005).round() as usize).clamp(2, 16),
            denoise_color_radius: ((se * 0.012).round() as usize).clamp(3, 24),
            mask_gf_radius: ((se * 0.015).round() as usize).clamp(2, 64),
            fine_gf_radius: ((se * 0.008).round() as usize).clamp(2, 64),
        }
    }

    pub fn required_halo(&self, recipe: &Recipe) -> u32 {
        // Sequential filters accumulate support. Include donor samples,
        // both guided passes (each has support 2r) and all enabled details.
        let mut h = 2 * self.mask_gf_radius;
        if recipe.retouch.auto_blemish_removal.enabled {
            h += self.heal_radius;
        }
        if recipe.retouch.frequency_separation.skin_evenness > 1e-4
            || recipe.retouch.frequency_separation.chroma_evenness > 1e-4
            || !recipe.retouch.skin_finish.is_noop()
        {
            h += 2 * (self.fs_radius + (2 * self.fs_radius).min(64));
        }
        for (strength, radius) in [
            (recipe.detail.clarity.abs(), self.clarity_radius),
            (recipe.detail.texture.abs(), self.texture_radius),
            (recipe.detail.sharpening.amount, self.sharpen_radius),
            (recipe.detail.denoise.color, self.denoise_color_radius),
            (recipe.detail.denoise.luminance, self.denoise_luma_radius),
        ] {
            if strength > 1e-4 { h += 2 * radius; }
        }
        h.max(24) as u32
    }
}

impl RenderBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu-rayon-linear-f32"
    }

    fn render(&self, input: &RenderInput<'_>) -> Result<LinearImage> {
        input.recipe.validate()?;

        let img = input.image;
        let radii = PatchRadii::from_short_edge(img.short_edge(), input.recipe);
        let baked_curve = BakedToneCurve::from_recipe(&input.recipe.color.tone_curve);

        let need_blemish_mask = input.recipe.retouch.auto_blemish_removal.enabled
            && input.recipe.retouch.auto_blemish_removal.strength > 1e-4
            && input.recipe.retouch.auto_blemish_removal.threshold < 1.0;
        let need_patch_skin = need_blemish_mask
            || input.recipe.color.vibrance.abs() > 1e-4
            || input.recipe.color.skin_tone.hue_shift.abs() > 1e-4
            || input.recipe.color.skin_tone.saturation.abs() > 1e-4
            || input.recipe.color.skin_tone.luminance.abs() > 1e-4
            || (input.lut.is_some()
                && input.recipe.color.lut_strength > 1e-4
                && input.recipe.color.lut_skin_protect > 1e-4)
            || input.recipe.retouch.frequency_separation.skin_evenness > 1e-4
            || input.recipe.retouch.frequency_separation.chroma_evenness > 1e-4
            || !input.recipe.retouch.skin_finish.is_noop();
        let need_eye_mask = input.recipe.retouch.eye_brighten > 1e-4
            || !input.recipe.retouch.eye_detail.is_noop();
        let need_teeth_mask = input.recipe.retouch.teeth_whiten > 1e-4;
        let need_lip_mask = !input.recipe.retouch.lip_retouch.is_noop() || need_teeth_mask;

        // Fast single-pass path when no spatial neighborhood filters, masks, or geometry transforms run
        // (e.g. direct scenic film stock rendering). Produces bit-identical pixels in one memory pass.
        if input.analysis.is_none()
            && input.recipe.detail.is_noop()
            && !input.recipe.retouch.hair_active()
            && input.recipe.geometry.is_noop()
        {
            return apply_color_and_effects_fused(
                img,
                &input.recipe.color,
                &input.recipe.effects,
                input.lut,
                &baked_curve,
            );
        }

        let has_spatial_patch_ops = (input.analysis.is_some()
            && (need_patch_skin
                || need_blemish_mask
                || need_eye_mask
                || need_teeth_mask
                || need_lip_mask))
            || !input.recipe.detail.is_noop()
            || input.recipe.retouch.hair_active();

        let needs_tiling = has_spatial_patch_ops
            && (img.width > input.options.max_tile_size
                || img.height > input.options.max_tile_size);

        // Build feature-protected global skin mask when portrait.protect_features is enabled
        let protected_global_skin: Option<MaskBuffer> = input.analysis.map(|a| {
            if !input.recipe.portrait.protect_features {
                return a.skin_mask.clone();
            }
            let sw = a.skin_mask.width;
            let sh = a.skin_mask.height;
            let mut protect: Option<MaskBuffer> = None;
            for m in [
                a.eye_mask.as_ref(),
                a.teeth_mask.as_ref(),
                a.lip_mask.as_ref(),
                a.hair_mask.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                let aligned: std::borrow::Cow<'_, MaskBuffer> = if m.width == sw && m.height == sh {
                    std::borrow::Cow::Borrowed(m)
                } else if let Ok(resized) = m.resize_bilinear(sw, sh) {
                    std::borrow::Cow::Owned(resized)
                } else {
                    continue;
                };
                protect = Some(match protect {
                    Some(acc) => union_masks(&acc, &aligned),
                    None => aligned.into_owned(),
                });
            }
            match protect {
                Some(p) => subtract_mask(&a.skin_mask, &p, 1.0),
                None => a.skin_mask.clone(),
            }
        });

        let mut frame = if needs_tiling {
            let mut halo = radii.required_halo(input.recipe);
            if input.recipe.retouch.hair_active() {
                halo += crate::hair::halo(img.short_edge()) as u32;
            }
            let tiles = plan_tiles(img.width, img.height, input.options.max_tile_size, halo);
            let mut dst = LinearImage::new(img.width, img.height)?;

            for tile in tiles {
                let patch = img.extract_region(tile.src_x, tile.src_y, tile.src_w, tile.src_h)?;
                let skin_patch = if need_patch_skin {
                    extract_upsampled_mask_for_tile(
                        protected_global_skin.as_ref(),
                        img.width,
                        img.height,
                        &patch,
                        tile.src_x,
                        tile.src_y,
                        None,
                    )?
                } else {
                    None
                };
                let blemish_patch = if need_blemish_mask {
                    extract_upsampled_mask_for_tile(
                        input.analysis.and_then(|a| a.blemish_mask.as_ref()),
                        img.width,
                        img.height,
                        &patch,
                        tile.src_x,
                        tile.src_y,
                        None,
                    )?
                } else {
                    None
                };
                let eye_patch = if need_eye_mask {
                    extract_upsampled_mask_for_tile(
                        input.analysis.and_then(|a| a.eye_mask.as_ref()),
                        img.width,
                        img.height,
                        &patch,
                        tile.src_x,
                        tile.src_y,
                        Some((radii.fine_gf_radius, 1e-3)),
                    )?
                } else {
                    None
                };
                let teeth_patch = if need_teeth_mask {
                    extract_upsampled_mask_for_tile(
                        input.analysis.and_then(|a| a.teeth_mask.as_ref()),
                        img.width,
                        img.height,
                        &patch,
                        tile.src_x,
                        tile.src_y,
                        Some((radii.fine_gf_radius, 1e-3)),
                    )?
                } else {
                    None
                };
                let lip_patch = if need_lip_mask {
                    extract_upsampled_mask_for_tile(
                        input.analysis.and_then(|a| a.lip_mask.as_ref()),
                        img.width,
                        img.height,
                        &patch,
                        tile.src_x,
                        tile.src_y,
                        Some((radii.fine_gf_radius, 1e-3)),
                    )?
                } else {
                    None
                };

                let masks = PatchMasks {
                    skin: skin_patch.as_ref(),
                    blemish: blemish_patch.as_ref(),
                    eye: eye_patch.as_ref(),
                    teeth: teeth_patch.as_ref(),
                    lip: lip_patch.as_ref(),
                };

                let processed = crate::hair::process_patch(
                    input, &patch, tile.src_x, tile.src_y,
                    |src| render_patch(src, input.recipe, &masks, input.lut, &baked_curve, radii),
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
            let skin_mask = if need_patch_skin {
                match protected_global_skin.as_ref() {
                    Some(m) => Some(if m.width == img.width && m.height == img.height {
                        m.clone()
                    } else {
                        m.resize_bilinear(img.width, img.height)?
                    }),
                    None => None,
                }
            } else {
                None
            };
            let blemish_mask = if need_blemish_mask {
                match input.analysis.and_then(|a| a.blemish_mask.as_ref()) {
                    Some(m) => Some(m.resize_bilinear(img.width, img.height)?),
                    None => None,
                }
            } else {
                None
            };
            let eye_mask = if need_eye_mask {
                match input.analysis.and_then(|a| a.eye_mask.as_ref()) {
                    Some(m) => Some(guided_filter_upsample(m, img, 0.008, 1e-3)?),
                    None => None,
                }
            } else {
                None
            };
            let teeth_mask = if need_teeth_mask {
                match input.analysis.and_then(|a| a.teeth_mask.as_ref()) {
                    Some(m) => Some(guided_filter_upsample(m, img, 0.008, 1e-3)?),
                    None => None,
                }
            } else {
                None
            };
            let lip_mask = if need_lip_mask {
                match input.analysis.and_then(|a| a.lip_mask.as_ref()) {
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
                lip: lip_mask.as_ref(),
            };
            crate::hair::process_patch(input, img, 0, 0, |src| {
                render_patch(src, input.recipe, &masks, input.lut, &baked_curve, radii)
            })?
        };

        // Stage 2b-hair: Hair refinement (RemoveWhiteHair & HairGloss inside BiSeNet hair mask)
        // Use bilinear upsampling rather than guided filtering so bright white hair strands
        // embedded in dark hair are NOT punched out of the mask by bright-wall intensity correlation.
        if !input.recipe.retouch.hair_retouch.is_noop()
            && let Some(hair_coarse) = input.analysis.and_then(|a| a.hair_mask.as_ref())
        {
            let hair_m = hair_coarse.resize_bilinear(frame.width, frame.height)?;
            frame = apply_hair_retouch(&frame, &hair_m, &input.recipe.retouch.hair_retouch)?;
        }

        // Stage 2b-global: Perceptual Lab skin-tone unification (whole-frame global pass)
        if input.recipe.retouch.skin_unify.enabled
            && input.recipe.retouch.skin_unify.strength > 1e-4
            && let Some(ref global_skin) = protected_global_skin
            && global_skin.data.iter().any(|&v| v > 1e-4)
        {
            let full_skin = upsample_skin_mask(global_skin, &frame, radii.mask_gf_radius)?;
            let ref_lab = if let Some(ref ref_sid) = input.recipe.retouch.skin_unify.reference_subject
                && let Some(analysis) = input.analysis
            {
                let pa = PortraitAnalysis::from_vision_analysis("render", analysis);
                pa.masks
                    .effective_skin_mask(Some(ref_sid), 1.0)
                    .map(|m| upsample_skin_mask(&m, &frame, radii.mask_gf_radius))
                    .transpose()?
                    .and_then(|rm| estimate_robust_skin_lab(&frame, &rm))
            } else {
                None
            };
            frame = apply_skin_tone_unify(
                &frame,
                &full_skin,
                &input.recipe.retouch.skin_unify,
                ref_lab,
                radii.fs_radius,
            )?;
        }

        // Stage 2c: Per-subject portrait retouch overrides (multi-person isolation)
        if let Some(analysis) = input.analysis
            && input.recipe.portrait.has_subject_overrides()
            && !analysis.faces.is_empty()
        {
            let pa = PortraitAnalysis::from_vision_analysis("render", analysis);
            for subj in &input.recipe.portrait.subjects {
                let Some(subj_retouch) = subj.effective_retouch() else {
                    continue;
                };
                if pa.subject(&subj.subject_id).is_none() {
                    continue;
                }
                let prot_strength = if input.recipe.portrait.protect_features {
                    subj.feature_protect
                } else {
                    0.0
                };
                let subj_skin = pa
                    .masks
                    .effective_skin_mask(Some(&subj.subject_id), prot_strength)
                    .map(|m| upsample_skin_mask(&m, &frame, radii.mask_gf_radius))
                    .transpose()?;
                let subj_blemish = pa
                    .masks
                    .for_subject(&subj.subject_id, MaskKind::Blemish)
                    .map(|m| m.resize_bilinear(frame.width, frame.height))
                    .transpose()?;
                let subj_eye = if subj_retouch.eye_brighten > 1e-4
                    || !subj_retouch.eye_detail.is_noop()
                {
                    pa.masks
                        .for_subject(&subj.subject_id, MaskKind::Eyes)
                        .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                        .transpose()?
                } else {
                    None
                };
                let subj_teeth = if subj_retouch.teeth_whiten > 1e-4 {
                    pa.masks
                        .for_subject(&subj.subject_id, MaskKind::Teeth)
                        .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                        .transpose()?
                } else {
                    None
                };
                let subj_lip = if !subj_retouch.lip_retouch.is_noop()
                    || subj_retouch.teeth_whiten > 1e-4
                {
                    pa.masks
                        .for_subject(&subj.subject_id, MaskKind::Lips)
                        .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                        .transpose()?
                } else {
                    None
                };

                let fs_radius = ((frame.short_edge() as f32
                    * subj_retouch.frequency_separation.radius_ratio)
                    .round() as usize)
                    .clamp(2, 64);
                if subj_retouch.auto_blemish_removal.enabled
                    && subj_skin.is_some()
                    && subj_blemish.is_some()
                {
                    frame = heal_spots(
                        &frame,
                        subj_skin.as_ref(),
                        subj_blemish.as_ref(),
                        &subj_retouch.auto_blemish_removal,
                        radii.heal_radius,
                    )
                    .into_owned();
                }
                if (subj_retouch.frequency_separation.skin_evenness > 1e-4
                    || !subj_retouch.skin_finish.is_noop())
                    && let Some(ref s_skin) = subj_skin
                {
                    let subj_prot = protected_skin_masks(&frame, s_skin, radii.mask_gf_radius)?;
                    frame =
                        apply_frequency_separation(&frame, &subj_retouch, &subj_prot, fs_radius)?;
                }
                if subj_retouch.frequency_separation.chroma_evenness > 1e-4
                    && let Some(ref s_skin) = subj_skin
                {
                    frame = apply_chroma_evenness(
                        &frame,
                        s_skin,
                        subj_retouch.frequency_separation.chroma_evenness,
                        fs_radius,
                    )?;
                }
                if subj_retouch.skin_unify.enabled
                    && subj_retouch.skin_unify.strength > 1e-4
                    && let Some(ref s_skin) = subj_skin
                {
                    let ref_lab = if let Some(ref ref_sid) = subj_retouch.skin_unify.reference_subject {
                        pa.masks
                            .effective_skin_mask(Some(ref_sid), 1.0)
                            .map(|m| upsample_skin_mask(&m, &frame, radii.mask_gf_radius))
                            .transpose()?
                            .and_then(|rm| estimate_robust_skin_lab(&frame, &rm))
                    } else {
                        None
                    };
                    frame = apply_skin_tone_unify(
                        &frame,
                        s_skin,
                        &subj_retouch.skin_unify,
                        ref_lab,
                        fs_radius,
                    )?;
                }
                let eye_active = (subj_retouch.eye_brighten > 1e-4
                    || !subj_retouch.eye_detail.is_noop())
                    && subj_eye.is_some();
                let teeth_active = subj_retouch.teeth_whiten > 1e-4 && subj_teeth.is_some();
                let lip_active = !subj_retouch.lip_retouch.is_noop() && subj_lip.is_some();
                if eye_active || teeth_active || lip_active {
                    let subj_masks = PatchMasks {
                        skin: subj_skin.as_ref(),
                        blemish: subj_blemish.as_ref(),
                        eye: subj_eye.as_ref(),
                        teeth: subj_teeth.as_ref(),
                        lip: subj_lip.as_ref(),
                    };
                    frame = apply_localized_feature_retouch_params(
                        &frame,
                        &subj_retouch,
                        &subj_masks,
                    )?;
                }
            }
        }

        // Stage 2c-light: Neutral-gray Dodge & Burn LightField (face sculpt + collarbone enhance)
        if let Some(analysis) = input.analysis {
            let has_global_light = !input.recipe.retouch.light_sculpt.is_noop() && !analysis.faces.is_empty();
            let has_subj_light = !analysis.faces.is_empty()
                && input.recipe.portrait.subjects.iter().any(|s| {
                    s.enabled
                        && s.effective_retouch()
                            .is_some_and(|r| !r.light_sculpt.is_noop())
                });
            let has_collarbone = input.recipe.body_reshape.collarbone_enhance > 1e-4
                && !analysis.bodies.is_empty();
            let has_abdomen = input.recipe.body_reshape.abdomen_flatten > 1e-4
                && !analysis.bodies.is_empty();
            let has_double_chin = !analysis.faces.is_empty()
                && (input.recipe.liquify.double_chin_reduce > 1e-4
                    || input.recipe.portrait.subjects.iter().any(|s| {
                        s.enabled
                            && s.effective_liquify()
                                .is_some_and(|l| l.double_chin_reduce > 1e-4)
                    }));

            if has_global_light || has_subj_light || has_collarbone || has_abdomen || has_double_chin
            {
                let pa = PortraitAnalysis::from_vision_analysis("render", analysis);
                let mut lf = LightField::new(frame.width, frame.height);
                let global_eye_m = analysis
                    .eye_mask
                    .as_ref()
                    .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                    .transpose()?;

                if has_global_light || has_subj_light {
                    for face in &analysis.faces {
                        let sid = face.stable_subject_id();
                        if let Some(subj) = input.recipe.portrait.subject(&sid)
                            && let Some(sr) = subj.effective_retouch()
                            && !sr.light_sculpt.is_noop()
                        {
                            let prot = if input.recipe.portrait.protect_features {
                                subj.feature_protect
                            } else {
                                0.0
                            };
                            let s_skin = pa
                                .masks
                                .effective_skin_mask(Some(&sid), prot)
                                .map(|m| upsample_skin_mask(&m, &frame, radii.mask_gf_radius))
                                .transpose()?;
                            let s_eye = pa
                                .masks
                                .for_subject(&sid, MaskKind::Eyes)
                                .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                                .transpose()?;
                            lf.accumulate_face_sculpt(
                                &frame,
                                face,
                                &sr.light_sculpt,
                                s_skin.as_ref(),
                                s_eye.as_ref().or(global_eye_m.as_ref()),
                            );
                        } else if has_global_light {
                            let s_skin = pa
                                .masks
                                .effective_skin_mask(
                                    Some(&sid),
                                    if input.recipe.portrait.protect_features {
                                        1.0
                                    } else {
                                        0.0
                                    },
                                )
                                .map(|m| upsample_skin_mask(&m, &frame, radii.mask_gf_radius))
                                .transpose()?;
                            lf.accumulate_face_sculpt(
                                &frame,
                                face,
                                &input.recipe.retouch.light_sculpt,
                                s_skin.as_ref(),
                                global_eye_m.as_ref(),
                            );
                        }
                    }
                }

                if has_collarbone || has_abdomen {
                    let body_skin = if has_collarbone {
                        protected_global_skin
                            .as_ref()
                            .map(|m| upsample_skin_mask(m, &frame, radii.mask_gf_radius))
                            .transpose()?
                    } else {
                        None
                    };
                    for body in &analysis.bodies {
                        if input
                            .recipe
                            .body_reshape
                            .target_body_index
                            .is_none_or(|idx| idx == body.index)
                        {
                            if has_collarbone {
                                lf.accumulate_collarbone_sculpt(
                                    body,
                                    input.recipe.body_reshape.collarbone_enhance,
                                    body_skin.as_ref(),
                                );
                            }
                            if has_abdomen {
                                lf.accumulate_abdomen_flatten(
                                    &frame,
                                    body,
                                    input.recipe.body_reshape.abdomen_flatten,
                                );
                            }
                        }
                    }
                }
                if has_double_chin {
                    let global_skin_m = protected_global_skin
                        .as_ref()
                        .map(|m| upsample_skin_mask(m, &frame, radii.mask_gf_radius))
                        .transpose()?;
                    for face in &analysis.faces {
                        let sid = face.stable_subject_id();
                        let dc = input
                            .recipe
                            .portrait
                            .subject(&sid)
                            .and_then(|s| s.effective_liquify())
                            .map(|l| l.double_chin_reduce)
                            .unwrap_or(input.recipe.liquify.double_chin_reduce);
                        if dc > 1e-4 {
                            lf.accumulate_double_chin_sculpt(
                                &frame,
                                face,
                                dc,
                                global_skin_m.as_ref(),
                            );
                        }
                    }
                }
                frame = lf.apply_to_image(&frame)?;
            }
        }

        // Stage 2d: 2D Portrait Makeup (global + per-subject overrides)
        if let Some(analysis) = input.analysis {
            if !input.recipe.makeup.is_noop() {
                let skin_m = protected_global_skin
                    .as_ref()
                    .map(|m| upsample_skin_mask(m, &frame, radii.mask_gf_radius))
                    .transpose()?;
                let eye_m = analysis
                    .eye_mask
                    .as_ref()
                    .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                    .transpose()?;
                let teeth_m = analysis
                    .teeth_mask
                    .as_ref()
                    .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                    .transpose()?;
                let lip_m = analysis
                    .lip_mask
                    .as_ref()
                    .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                    .transpose()?;
                let face_refs: Vec<&FaceSummary> = analysis.faces.iter().collect();
                frame = apply_makeup_2d(
                    &frame,
                    &input.recipe.makeup,
                    &MakeupMasks {
                        skin: skin_m.as_ref(),
                        eye: eye_m.as_ref(),
                        teeth: teeth_m.as_ref(),
                        lip: lip_m.as_ref(),
                    },
                    &face_refs,
                )?;
            }

            if input.recipe.portrait.has_subject_overrides() && !analysis.faces.is_empty() {
                let pa = PortraitAnalysis::from_vision_analysis("render", analysis);
                for subj in &input.recipe.portrait.subjects {
                    let Some(subj_makeup) = subj.effective_makeup() else {
                        continue;
                    };
                    if subj_makeup.is_noop() {
                        continue;
                    }
                    let Some(sa) = pa.subject(&subj.subject_id) else {
                        continue;
                    };
                    let prot_strength = if input.recipe.portrait.protect_features {
                        subj.feature_protect
                    } else {
                        0.0
                    };
                    let skin_m = pa
                        .masks
                        .effective_skin_mask(Some(&subj.subject_id), prot_strength)
                        .map(|m| upsample_skin_mask(&m, &frame, radii.mask_gf_radius))
                        .transpose()?;
                    let eye_m = pa
                        .masks
                        .for_subject(&subj.subject_id, MaskKind::Eyes)
                        .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                        .transpose()?;
                    let teeth_m = pa
                        .masks
                        .for_subject(&subj.subject_id, MaskKind::Teeth)
                        .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                        .transpose()?;
                    let lip_m = pa
                        .masks
                        .for_subject(&subj.subject_id, MaskKind::Lips)
                        .map(|m| guided_filter_upsample(m, &frame, 0.008, 1e-3))
                        .transpose()?;
                    frame = apply_makeup_2d(
                        &frame,
                        &subj_makeup,
                        &MakeupMasks {
                            skin: skin_m.as_ref(),
                            eye: eye_m.as_ref(),
                            teeth: teeth_m.as_ref(),
                            lip: lip_m.as_ref(),
                        },
                        &[&sa.face],
                    )?;
                }
            }
        }

        // Stage 3: Unified WarpField inverse-warp (facial liquify + body/posture reshape in one pass)
        if let Some(analysis) = input.analysis {
            let mut per_face_liquify: Vec<(&FaceSummary, LiquifyPipeline)> = Vec::new();
            for face in &analysis.faces {
                let sid = face.stable_subject_id();
                if let Some(subj_liq) = input
                    .recipe
                    .portrait
                    .subject(&sid)
                    .and_then(|s| s.effective_liquify())
                {
                    if !subj_liq.is_noop() {
                        per_face_liquify.push((face, subj_liq));
                    }
                } else if !input.recipe.liquify.is_noop()
                    && input
                        .recipe
                        .liquify
                        .target_face_index
                        .is_none_or(|idx| idx == face.index)
                {
                    per_face_liquify.push((face, input.recipe.liquify.clone()));
                }
            }

            let body_warp_active =
                !input.recipe.body_reshape.is_warp_noop() && !analysis.bodies.is_empty();

            if !per_face_liquify.is_empty() || body_warp_active {
                let mut wf = WarpField::new(frame.width, frame.height);
                for (face, liq) in &per_face_liquify {
                    wf.accumulate_face_liquify(face, liq);
                }
                if body_warp_active {
                    for body in &analysis.bodies {
                        if input
                            .recipe
                            .body_reshape
                            .target_body_index
                            .is_none_or(|idx| idx == body.index)
                        {
                            wf.accumulate_body_reshape(body, &input.recipe.body_reshape);
                        }
                    }
                }
                frame = wf.apply_to_image(&frame)?;
            }
        }

        // Stage 4: Geometry & Framing (rotate90, flip, straighten w/ auto-crop, normalized crop)
        if !input.recipe.geometry.is_noop() {
            frame = apply_geometry(&frame, &input.recipe.geometry)?;
        }

        // Stage 5: Post-Crop Effects (Vignette & Deterministic Film Grain)
        if !input.recipe.effects.is_noop() {
            apply_effects_in_place(&mut frame, &input.recipe.effects);
        }

        Ok(frame)
    }
}

pub(crate) struct PatchMasks<'a> {
    pub skin: Option<&'a MaskBuffer>,
    pub blemish: Option<&'a MaskBuffer>,
    pub eye: Option<&'a MaskBuffer>,
    pub teeth: Option<&'a MaskBuffer>,
    pub lip: Option<&'a MaskBuffer>,
}

fn upsample_skin_mask(coarse: &MaskBuffer, target: &LinearImage, radius: usize) -> Result<MaskBuffer> {
    if coarse.width == target.width && coarse.height == target.height {
        return refine_skin_mask(coarse, target, radius);
    }
    let mask = coarse.resize_bilinear(target.width, target.height)?;
    refine_skin_mask(&mask, target, radius)
}

/// RAW shadows have very little linear contrast. Use perceptual luminance
/// to align the mask, then limit spill on dark, excluded features. Avoid a
/// hard cut along approximate landmark ellipses on otherwise continuous skin.
fn refine_skin_mask(mask: &MaskBuffer, target: &LinearImage, radius: usize) -> Result<MaskBuffer> {
    let mut guide = target.to_luma_mask();
    guide.data.par_iter_mut().for_each(|y| {
        *y = y.max(0.0).sqrt();
    });
    let mut refined = guided_filter(&guide, mask, radius, 2e-3)?;
    let surround = box_filter(
        &guide.data,
        target.width as usize,
        target.height as usize,
        radius,
    );
    refined
        .data
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, value)| {
            let deficit = (surround[i] - guide.data[i]) / surround[i].max(0.04);
            let excluded = 1.0 - smoothstep(0.0, 0.5, mask.data[i]);
            *value *= 1.0 - excluded * smoothstep(0.06, 0.30, deficit);
        });
    Ok(refined)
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
    let pw = patch.width as usize;
    let mut data = vec![0.0f32; pw * (patch.height as usize)];
    data.par_chunks_mut(pw).enumerate().for_each(|(dy, out_row)| {
        let fy = ((src_y + dy as i32) as f32 + 0.5) * sy - 0.5;
        for (dx, dst) in out_row.iter_mut().enumerate() {
            let fx = ((src_x + dx as i32) as f32 + 0.5) * sx - 0.5;
            *dst = mask.sample_bilinear(fx, fy);
        }
    });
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

/// Core pixel pipeline operating on a single image or tile patch (Stages 1, 1b, 2, 2b).
pub(crate) fn render_patch(
    src: &LinearImage,
    recipe: &Recipe,
    masks: &PatchMasks<'_>,
    lut: Option<&Lut3D>,
    baked_curve: &BakedToneCurve,
    radii: PatchRadii,
) -> Result<LinearImage> {
    let active_skin_mask = masks
        .skin
        .filter(|m| m.data.iter().any(|&v| v > 1e-4));
    let skin_masks = active_skin_mask
        .map(|m| protected_skin_masks(src, m, radii.mask_gf_radius))
        .transpose()?;
    let skin_ref = skin_masks
        .as_ref()
        .map(|m| &m.skin)
        .filter(|m| m.data.iter().any(|&v| v > 1e-4));
    let has_any_skin = skin_masks
        .as_ref()
        .is_some_and(|m| m.skin.data.iter().any(|&v| v > 1e-4) || m.lit.data.iter().any(|&v| v > 1e-4));
    let healed = heal_spots(
        src,
        skin_ref,
        masks.blemish,
        &recipe.retouch.auto_blemish_removal,
        radii.heal_radius,
    );
    // Stage 1: Linear color grading, 8-band HSL, tone curve, color grading, 3D LUT
    let mut img = apply_color_pipeline(&healed, &recipe.color, skin_ref, lut, baked_curve)?;
    drop(healed);

    // Stage 1b: Presence & Detail (Denoise -> Clarity -> Texture -> Edge-Masked Sharpening)
    if !recipe.detail.is_noop() {
        img = apply_detail_pipeline(&img, &recipe.detail, radii)?;
    }

    // Stage 2: Edge-preserving Frequency Separation, Creamy/Dewy Skin Finish & Lab Chroma Evenness
    let fs = &recipe.retouch.frequency_separation;
    let sf = &recipe.retouch.skin_finish;
    if has_any_skin
        && (fs.skin_evenness > 1e-4 || !sf.is_noop())
        && let Some(skin_m) = skin_masks.as_ref()
    {
        img = apply_frequency_separation(&img, &recipe.retouch, skin_m, radii.fs_radius)?;
    }
    if fs.chroma_evenness > 1e-4
        && let Some(sm) = skin_ref
    {
        img = apply_chroma_evenness(&img, sm, fs.chroma_evenness, radii.fs_radius)?;
    }

    // Stage 2b: Semantic layered eye retouch, lip-protected teeth whitening, and lip wrinkle repair
    let eye_active =
        (recipe.retouch.eye_brighten > 1e-4 || !recipe.retouch.eye_detail.is_noop())
            && masks.eye.is_some();
    let teeth_active = recipe.retouch.teeth_whiten > 1e-4 && masks.teeth.is_some();
    let lip_active = !recipe.retouch.lip_retouch.is_noop() && masks.lip.is_some();
    if eye_active || teeth_active || lip_active {
        img = apply_localized_feature_retouch(&img, recipe, masks)?;
    }

    Ok(img)
}

#[derive(Clone, Copy)]
struct PrecomputedColorParams {
    exp_mult: f32,
    wb: [f32; 3],
    has_tone: bool,
    has_hsl: bool,
    has_skin_adjust: bool,
    has_grading: bool,
    has_calibration: bool,
    calib_mat: [[f32; 3]; 3],
    calib_shadow_tint: f32,
}

impl PrecomputedColorParams {
    fn new(color: &ColorPipeline) -> Self {
        Self {
            exp_mult: 2.0f32.powf(color.exposure),
            wb: white_balance_gains(color.temp_offset, color.tint),
            has_tone: color.highlights.abs() > 1e-4
                || color.shadows.abs() > 1e-4
                || color.whites.abs() > 1e-4
                || color.blacks.abs() > 1e-4,
            has_hsl: !color.hsl.is_noop(),
            has_skin_adjust: color.skin_tone.hue_shift.abs() > 1e-4
                || color.skin_tone.saturation.abs() > 1e-4
                || color.skin_tone.luminance.abs() > 1e-4,
            has_grading: !color.color_grading.is_noop(),
            has_calibration: !color.calibration.is_noop(),
            calib_mat: color.calibration.to_linear_matrix(),
            calib_shadow_tint: color.calibration.shadow_tint,
        }
    }
}

#[inline(always)]
fn shade_color_pixel(
    px: [f32; 4],
    sw: f32,
    color: &ColorPipeline,
    params: &PrecomputedColorParams,
    lut: Option<&Lut3D>,
    baked_curve: &BakedToneCurve,
) -> [f32; 4] {
    // 1. Exposure + White Balance in linear light
    let mut r = (px[0] * params.exp_mult * params.wb[0]).max(0.0);
    let mut g = (px[1] * params.exp_mult * params.wb[1]).max(0.0);
    let mut b = (px[2] * params.exp_mult * params.wb[2]).max(0.0);

    // 1b. Camera Primary Calibration (3x3 neutral-preserving primary matrix + shadow tint)
    if params.has_calibration {
        let cr =
            (params.calib_mat[0][0] * r + params.calib_mat[0][1] * g + params.calib_mat[0][2] * b)
                .max(0.0);
        let cg =
            (params.calib_mat[1][0] * r + params.calib_mat[1][1] * g + params.calib_mat[1][2] * b)
                .max(0.0);
        let cb =
            (params.calib_mat[2][0] * r + params.calib_mat[2][1] * g + params.calib_mat[2][2] * b)
                .max(0.0);
        r = cr;
        g = cg;
        b = cb;
        if params.calib_shadow_tint.abs() > 1e-4 {
            let y = linear_luma([r, g, b]);
            let sw_t = (1.0 - (y / 0.30).clamp(0.0, 1.0)).powi(2);
            g = (g * (1.0 - params.calib_shadow_tint * 0.14 * sw_t)).max(0.0);
            r = (r * (1.0 + params.calib_shadow_tint * 0.07 * sw_t)).max(0.0);
            b = (b * (1.0 + params.calib_shadow_tint * 0.07 * sw_t)).max(0.0);
        }
    }

    // 2. Smooth Highlights / Shadows / Whites / Blacks in linear space
    if params.has_tone {
        let y = linear_luma([r, g, b]);
        let shadow_w = (1.0 - (y / 0.28).clamp(0.0, 1.0)).powi(2);
        let high_w = smoothstep(0.24, 1.05, y);
        let black_w = (1.0 - (y / 0.14).clamp(0.0, 1.0)).powi(2);
        let white_w = ((y - 0.65) / 0.35).clamp(0.0, 1.0).powi(2);

        let tone_ev = color.shadows * 1.25 * shadow_w
            + color.highlights * 1.45 * high_w
            + color.blacks * 0.7 * black_w
            + color.whites * 0.65 * white_w;
        let gain = 2.0f32.powf(tone_ev);
        r *= gain;
        g *= gain;
        b *= gain;

        if color.blacks.abs() > 1e-4 {
            let lift = if color.blacks > 0.0 {
                color.blacks * 0.03 * black_w
            } else {
                color.blacks * 0.025 * black_w
            };
            r = (r + lift).max(0.0);
            g = (g + lift).max(0.0);
            b = (b + lift).max(0.0);
        }
    }

    // 3. Atmospheric Dehaze (dark-channel veil subtraction + contrast recovery)
    if color.dehaze.abs() > 1e-4 {
        let min_c = r.min(g).min(b);
        let veil = min_c.min(0.35) * color.dehaze * 0.45;
        let gain = 1.0 + color.dehaze * 0.28;
        r = ((r - veil) * gain).max(0.0);
        g = ((g - veil) * gain).max(0.0);
        b = ((b - veil) * gain).max(0.0);
    }

    // 4. Soft shoulder roll-off to keep highlights filmic when exposure > 0
    r = soft_shoulder(r);
    g = soft_shoulder(g);
    b = soft_shoulder(b);

    // 5. Perceptual sRGB stage: Brightness (midtone gamma) & Contrast
    let mut sr = linear_to_srgb(r);
    let mut sg = linear_to_srgb(g);
    let mut sb = linear_to_srgb(b);

    if color.brightness.abs() > 1e-4 {
        let gamma = 2.0f32.powf(-color.brightness * 0.85);
        sr = sr.clamp(0.0, 1.0).powf(gamma);
        sg = sg.clamp(0.0, 1.0).powf(gamma);
        sb = sb.clamp(0.0, 1.0).powf(gamma);
    }

    if color.contrast.abs() > 1e-4 {
        let k = 1.0 + color.contrast * 0.85;
        sr = apply_contrast(sr, k);
        sg = apply_contrast(sg, k);
        sb = apply_contrast(sb, k);
    }

    // 6. Vibrance (skin-protected) & Saturation (+ dehaze chroma restoration)
    let eff_sat = color.saturation + color.dehaze * 0.18;
    if eff_sat.abs() > 1e-4 || color.vibrance.abs() > 1e-4 {
        let l = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
        let max_c = sr.max(sg).max(sb);
        let min_c = sr.min(sg).min(sb);
        let sat = max_c - min_c;
        let vib_boost = color.vibrance * (1.0 - sat) * (1.0 - 0.65 * sw);
        let total_sat = (1.0 + eff_sat + vib_boost).clamp(0.0, 2.2);
        sr = (l + (sr - l) * total_sat).clamp(0.0, 1.0);
        sg = (l + (sg - l) * total_sat).clamp(0.0, 1.0);
        sb = (l + (sb - l) * total_sat).clamp(0.0, 1.0);
    }

    // 7. Standard Lightroom 8-Band HSL Color Mixer
    if params.has_hsl {
        let adj = apply_hsl_mixer([sr, sg, sb], &color.hsl);
        sr = adj[0];
        sg = adj[1];
        sb = adj[2];
    }

    // 8. Targeted skin-tone HSL adjustment
    if params.has_skin_adjust && sw > 1e-3 {
        let mut hsl = rgb_to_hsl([sr, sg, sb]);
        hsl[0] = (hsl[0] + color.skin_tone.hue_shift * sw).rem_euclid(360.0);
        hsl[1] = (hsl[1] * (1.0 + color.skin_tone.saturation * 0.5 * sw)).clamp(0.0, 1.0);
        let lum_gate = if color.skin_tone.luminance > 0.0 {
            smoothstep(0.06, 0.32, hsl[2]) * (1.0 - smoothstep(0.64, 0.86, hsl[2]))
        } else {
            1.0
        };
        hsl[2] = (hsl[2] + color.skin_tone.luminance * 0.22 * sw * lum_gate).clamp(0.0, 1.0);
        let adj = hsl_to_rgb(hsl);
        sr = adj[0];
        sg = adj[1];
        sb = adj[2];
    }

    // 9. Three-way Color Grading (Shadows / Midtones / Highlights + Balance)
    if params.has_grading {
        let adj = apply_color_grading([sr, sg, sb], &color.color_grading);
        sr = adj[0];
        sg = adj[1];
        sb = adj[2];
    }

    // 10. Baked 256-entry Tone Curve (Parametric + RGB + R/G/B Point Curves)
    if baked_curve.active {
        let adj = baked_curve.apply_srgb([sr, sg, sb]);
        sr = adj[0];
        sg = adj[1];
        sb = adj[2];
    }

    // 11. Optional 3D LUT (.cube) trilinear interpolation in sRGB space (with optional skin protection)
    if let Some(lut3d) = lut
        && color.lut_strength > 1e-4
    {
        let mapped = lut3d.sample([sr, sg, sb]);
        let prot = (sw * color.lut_skin_protect).clamp(0.0, 1.0);
        if prot > 1e-4 {
            let base_l = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
            let map_l = 0.2126 * mapped[0] + 0.7152 * mapped[1] + 0.0722 * mapped[2];
            let t_luma = color.lut_strength * (1.0 - 0.35 * prot);
            let t_chroma = color.lut_strength * (1.0 - 0.85 * prot);
            let target_l = base_l + (map_l - base_l) * t_luma;
            let bc0 = sr - base_l;
            let bc1 = sg - base_l;
            let bc2 = sb - base_l;
            let mc0 = mapped[0] - map_l;
            let mc1 = mapped[1] - map_l;
            let mc2 = mapped[2] - map_l;
            sr = (target_l + bc0 + (mc0 - bc0) * t_chroma).clamp(0.0, 1.0);
            sg = (target_l + bc1 + (mc1 - bc1) * t_chroma).clamp(0.0, 1.0);
            sb = (target_l + bc2 + (mc2 - bc2) * t_chroma).clamp(0.0, 1.0);
        } else {
            let t = color.lut_strength;
            sr = sr + (mapped[0] - sr) * t;
            sg = sg + (mapped[1] - sg) * t;
            sb = sb + (mapped[2] - sb) * t;
        }
    }

    [
        srgb_to_linear(sr),
        srgb_to_linear(sg),
        srgb_to_linear(sb),
        px[3],
    ]
}

/// Stage 1: Complete Lightroom Basic + HSL + Tone Curve + Color Grading + 3D LUT pipeline.
pub fn apply_color_pipeline(
    src: &LinearImage,
    color: &ColorPipeline,
    skin_mask: Option<&MaskBuffer>,
    lut: Option<&Lut3D>,
    baked_curve: &BakedToneCurve,
) -> Result<LinearImage> {
    let params = PrecomputedColorParams::new(color);
    let pixels: Vec<[f32; 4]> = src
        .pixels
        .par_iter()
        .enumerate()
        .map(|(idx, &px)| {
            let sw = skin_mask.map(|m| m.data[idx]).unwrap_or(0.0);
            shade_color_pixel(px, sw, color, &params, lut, baked_curve)
        })
        .collect();

    LinearImage::from_pixels(src.width, src.height, pixels)
}

#[inline]
fn apply_hsl_mixer(srgb: [f32; 3], mixer: &HslMixer) -> [f32; 3] {
    let mut hsl = rgb_to_hsl(srgb);
    let chroma_gate = smoothstep(0.02, 0.12, hsl[1]);
    if chroma_gate <= 1e-4 {
        return srgb;
    }

    let h = hsl[0];
    let bands = mixer.bands_array();

    // Locate bracketing hue anchors on the 360-degree circle
    let mut i0 = 7usize;
    let mut i1 = 0usize;
    let mut t = 0.0f32;
    for i in 0..8 {
        let a = HSL_BAND_ANCHORS[i];
        let b = if i == 7 { 360.0 } else { HSL_BAND_ANCHORS[i + 1] };
        if h >= a && h <= b {
            i0 = i;
            i1 = (i + 1) % 8;
            t = (h - a) / (b - a);
            break;
        }
    }

    // Cosine smooth interpolation between adjacent bands
    let w1 = 0.5 - 0.5 * (t * std::f32::consts::PI).cos();
    let w0 = 1.0 - w1;
    let dh = (bands[i0].hue * w0 + bands[i1].hue * w1) * chroma_gate;
    let ds = (bands[i0].saturation * w0 + bands[i1].saturation * w1) * chroma_gate;
    let dl = (bands[i0].luminance * w0 + bands[i1].luminance * w1) * chroma_gate;

    hsl[0] = (hsl[0] + dh).rem_euclid(360.0);
    hsl[1] = (hsl[1] * (1.0 + ds * 0.75)).clamp(0.0, 1.0);
    let luma_bell = 1.0 - (2.0 * hsl[2] - 1.0).abs();
    hsl[2] = (hsl[2] + dl * 0.22 * luma_bell).clamp(0.0, 1.0);
    hsl_to_rgb(hsl)
}

#[inline]
fn apply_color_grading(srgb: [f32; 3], cg: &ColorGrading) -> [f32; 3] {
    let y_p = 0.2126 * srgb[0] + 0.7152 * srgb[1] + 0.0722 * srgb[2];
    let pivot = (0.5 - cg.balance * 0.25).clamp(0.15, 0.85);
    let w_sh = (1.0 - y_p / pivot).clamp(0.0, 1.0).powf(1.5);
    let w_hi = ((y_p - pivot) / (1.0 - pivot)).clamp(0.0, 1.0).powf(1.5);
    let w_mid = (1.0 - w_sh - w_hi).max(0.0);

    let mut out = srgb;
    for (wheel, w) in [
        (&cg.shadows, w_sh),
        (&cg.midtones, w_mid),
        (&cg.highlights, w_hi),
    ] {
        if w <= 1e-4 || wheel.is_noop() {
            continue;
        }
        let tint_rgb = hsl_to_rgb([wheel.hue, 1.0, 0.5]);
        let tint = [tint_rgb[0] - 0.5, tint_rgb[1] - 0.5, tint_rgb[2] - 0.5];
        let sat_scale = wheel.saturation * 0.35 * w;
        let lum_shift = wheel.luminance * 0.15 * w;
        for c in 0..3 {
            out[c] = (out[c] + tint[c] * sat_scale + lum_shift).clamp(0.0, 1.0);
        }
    }
    out
}

/// Stage 1b: Presence & Detail (Denoise, Clarity, Texture, Edge-Masked Sharpening).
fn apply_detail_pipeline(
    src: &LinearImage,
    detail: &DetailPipeline,
    radii: PatchRadii,
) -> Result<LinearImage> {
    let mut cur = src.clone();
    let w = cur.width;
    let h = cur.height;
    let n = (w as usize) * (h as usize);

    // 1. Luminance & Color (Chroma) Denoise
    if detail.denoise.luminance > 1e-4 {
        let guidance = cur.to_luma_mask();
        let eps = 0.004 + detail.denoise.luminance * 0.015;
        let (fr, fg, fb) = guided_filter_rgb(&cur, &guidance, radii.denoise_luma_radius, eps)?;
        let blend = detail.denoise.luminance * 0.85;
        let pixels: Vec<[f32; 4]> = (0..n)
            .into_par_iter()
            .map(|idx| {
                let p = cur.pixels[idx];
                [
                    p[0] + (fr.data[idx] - p[0]) * blend,
                    p[1] + (fg.data[idx] - p[1]) * blend,
                    p[2] + (fb.data[idx] - p[2]) * blend,
                    p[3],
                ]
            })
            .collect();
        cur = LinearImage::from_pixels(w, h, pixels)?;
    }

    if detail.denoise.color > 1e-4 {
        // Linear opponent decomposition: preserve luminance Y identically while smoothing R-Y and B-Y
        let guidance = cur.to_luma_mask();
        let mut cb_data = Vec::with_capacity(n);
        let mut cr_data = Vec::with_capacity(n);
        for (idx, p) in cur.pixels.iter().enumerate() {
            let y = guidance.data[idx];
            cb_data.push((p[0] - y) * 0.5 + 0.5); // R - Y mapped into [0, 1]
            cr_data.push((p[2] - y) * 0.5 + 0.5); // B - Y mapped into [0, 1]
        }
        let cb_smooth = guided_filter(
            &guidance,
            &MaskBuffer { width: w, height: h, data: cb_data },
            radii.denoise_color_radius,
            0.02,
        )?;
        let cr_smooth = guided_filter(
            &guidance,
            &MaskBuffer { width: w, height: h, data: cr_data },
            radii.denoise_color_radius,
            0.02,
        )?;

        let blend = detail.denoise.color;
        let pixels: Vec<[f32; 4]> = (0..n)
            .into_par_iter()
            .map(|idx| {
                let p = cur.pixels[idx];
                let y = guidance.data[idx];
                let dr = (cb_smooth.data[idx] - 0.5) * 2.0;
                let db = (cr_smooth.data[idx] - 0.5) * 2.0;
                let nr = (y + dr).max(0.0);
                let nb = (y + db).max(0.0);
                let ng = ((y - 0.2126 * nr - 0.0722 * nb) / 0.7152).max(0.0);
                [
                    p[0] + (nr - p[0]) * blend,
                    p[1] + (ng - p[1]) * blend,
                    p[2] + (nb - p[2]) * blend,
                    p[3],
                ]
            })
            .collect();
        cur = LinearImage::from_pixels(w, h, pixels)?;
    }

    // 2. Clarity (mid-frequency local contrast weighted to midtones)
    if detail.clarity.abs() > 1e-4 {
        let guidance = cur.to_luma_mask();
        let (br, bg, bb) = guided_filter_rgb(&cur, &guidance, radii.clarity_radius, 0.04)?;
        let strength = detail.clarity * 0.65;
        let pixels: Vec<[f32; 4]> = (0..n)
            .into_par_iter()
            .map(|idx| {
                let p = cur.pixels[idx];
                let y_srgb = linear_to_srgb(guidance.data[idx]);
                let mid_w = (4.0 * y_srgb * (1.0 - y_srgb)).clamp(0.0, 1.0);
                let k = strength * mid_w;
                [
                    soft_shoulder((p[0] + (p[0] - br.data[idx]) * k).max(0.0)),
                    soft_shoulder((p[1] + (p[1] - bg.data[idx]) * k).max(0.0)),
                    soft_shoulder((p[2] + (p[2] - bb.data[idx]) * k).max(0.0)),
                    p[3],
                ]
            })
            .collect();
        cur = LinearImage::from_pixels(w, h, pixels)?;
    }

    // 3. Texture (fine-frequency micro-contrast)
    if detail.texture.abs() > 1e-4 {
        let guidance = cur.to_luma_mask();
        let (br, bg, bb) = guided_filter_rgb(&cur, &guidance, radii.texture_radius, 0.015)?;
        let k = detail.texture * 0.55;
        let pixels: Vec<[f32; 4]> = (0..n)
            .into_par_iter()
            .map(|idx| {
                let p = cur.pixels[idx];
                [
                    soft_shoulder((p[0] + (p[0] - br.data[idx]) * k).max(0.0)),
                    soft_shoulder((p[1] + (p[1] - bg.data[idx]) * k).max(0.0)),
                    soft_shoulder((p[2] + (p[2] - bb.data[idx]) * k).max(0.0)),
                    p[3],
                ]
            })
            .collect();
        cur = LinearImage::from_pixels(w, h, pixels)?;
    }

    // 4. Edge-Masked Luminance Sharpening (USM)
    if detail.sharpening.amount > 1e-4 {
        let luma = cur.to_luma_mask();
        let blur_y = guided_filter(&luma, &luma, radii.sharpen_radius, 0.05)?;
        let amount = detail.sharpening.amount * 1.4;
        let masking = detail.sharpening.masking;
        let pixels: Vec<[f32; 4]> = (0..n)
            .into_par_iter()
            .map(|idx| {
                let p = cur.pixels[idx];
                let y = luma.data[idx];
                let edge = y - blur_y.data[idx];
                let edge_mask = if masking <= 1e-4 {
                    1.0
                } else {
                    smoothstep(masking * 0.02, masking * 0.08 + 0.005, edge.abs())
                };
                let y_sharp = (y + edge * amount * edge_mask).max(0.0);
                let scale = if y > 1e-4 {
                    (y_sharp / y).clamp(0.5, 2.0)
                } else {
                    1.0
                };
                [
                    soft_shoulder(p[0] * scale),
                    soft_shoulder(p[1] * scale),
                    soft_shoulder(p[2] * scale),
                    p[3],
                ]
            })
            .collect();
        cur = LinearImage::from_pixels(w, h, pixels)?;
    }

    Ok(cur)
}

fn guided_filter_rgb(
    src: &LinearImage,
    guidance: &MaskBuffer,
    radius: usize,
    eps: f32,
) -> Result<(MaskBuffer, MaskBuffer, MaskBuffer)> {
    let w = src.width;
    let h = src.height;
    let n = (w as usize) * (h as usize);
    let mut ch_r = Vec::with_capacity(n);
    let mut ch_g = Vec::with_capacity(n);
    let mut ch_b = Vec::with_capacity(n);
    for px in &src.pixels {
        ch_r.push(px[0]);
        ch_g.push(px[1]);
        ch_b.push(px[2]);
    }
    let stats = GuidedGuidanceStats::new(guidance, radius, eps);
    let fr = stats.filter(guidance, &MaskBuffer { width: w, height: h, data: ch_r }, radius)?;
    let fg = stats.filter(guidance, &MaskBuffer { width: w, height: h, data: ch_g }, radius)?;
    let fb = stats.filter(guidance, &MaskBuffer { width: w, height: h, data: ch_b }, radius)?;
    Ok((fr, fg, fb))
}

/// Stage 2: Edge-preserving Frequency Separation & Creamy/Dewy Skin Finish.
fn apply_frequency_separation(
    src: &LinearImage,
    retouch: &RetouchPipeline,
    skin_masks: &ProtectedSkinMasks,
    radius: usize,
) -> Result<LinearImage> {
    let w = src.width;
    let h = src.height;
    let n = (w as usize) * (h as usize);

    let guidance = src.to_luma_mask();
    let (low_r, low_g, low_b) = guided_filter_rgb(src, &guidance, radius, 0.015)?;

    let smooth_radius = (radius * 2).min(64);
    let even_stats = GuidedGuidanceStats::new(&guidance, smooth_radius, 0.04);
    let even_r = even_stats.filter(&guidance, &low_r, smooth_radius)?;
    let even_g = even_stats.filter(&guidance, &low_g, smooth_radius)?;
    let even_b = even_stats.filter(&guidance, &low_b, smooth_radius)?;

    let evenness = retouch.frequency_separation.skin_evenness;
    let tex_preserve = retouch.frequency_separation.texture_preserve;
    let mid_smooth = retouch.skin_finish.mid_tone_smooth;
    let creamy_glow = retouch.skin_finish.creamy_glow;
    let dewy_luster = retouch.skin_finish.dewy_luster;

    let pixels: Vec<[f32; 4]> = (0..n)
        .into_par_iter()
        .map(|idx| {
            let orig = src.pixels[idx];
            let sw = skin_masks.skin.data[idx];
            let sw_lit = skin_masks.lit.data[idx];
            if sw <= 1e-4 && sw_lit <= 1e-4 {
                return orig;
            }
            let low = [low_r.data[idx], low_g.data[idx], low_b.data[idx]];
            let even = [even_r.data[idx], even_g.data[idx], even_b.data[idx]];
            let y0 = guidance.data[idx];
            let low_y = linear_luma(low);
            let even_y = linear_luma(even);
            let edge = (y0 - low_y).abs() / (y0 + low_y + 0.01);
            let edge_protect = 1.0 - smoothstep(0.08, 0.32, edge);
            let mut rgb = [orig[0], orig[1], orig[2]];

            // 2a: Classic edge-preserving chroma & bounded fine-detail frequency separation.
            // Keep the WGSL path (`freq_sep_retouch.wgsl`) strictly in sync.
            if evenness > 1e-4 && sw > 1e-4 {
                let blend = sw * evenness * edge_protect;
                let dy = ((low_y - y0) * (1.0 - tex_preserve)).clamp(-0.06 * y0, 0.06 * y0);
                for c in 0..3 {
                    let fine = (low[c] - low_y) - (rgb[c] - y0);
                    let coarse = (even[c] - even_y) - (low[c] - low_y);
                    let chroma = fine * (1.0 - tex_preserve) + coarse;
                    rgb[c] = (rgb[c] + blend * (chroma + dy)).clamp(0.0, 1.0);
                }
            }

            // 2b: Mid-frequency shading softening (dewy/hydrated skin smoothing)
            // Softens patchy midtone transitions while keeping strong contours and fine pores.
            if mid_smooth > 1e-4 && sw > 1e-4 {
                let mid_edge = (low_y - even_y).abs() / (low_y + even_y + 0.02);
                let struct_protect = edge_protect * (1.0 - smoothstep(0.14, 0.42, mid_edge));
                let mid_blend = sw * mid_smooth * struct_protect;
                if mid_blend > 1e-5 {
                    let y_cur = linear_luma(rgb);
                    let mid_dy = (even_y - low_y).clamp(-0.18 * y_cur, 0.24 * y_cur);
                    let luma_scale = (y_cur + mid_blend * mid_dy) / y_cur.max(1e-4);
                    for c in 0..3 {
                        rgb[c] = (rgb[c] * luma_scale).clamp(0.0, 1.0);
                    }
                    let chroma_blend = mid_blend * 0.45;
                    let sy = linear_luma(rgb);
                    for c in 0..3 {
                        let target_c = even[c] - even_y;
                        let cur_c = rgb[c] - sy;
                        rgb[c] = (rgb[c] + chroma_blend * (target_c - cur_c)).clamp(0.0, 1.0);
                    }
                }
            }

            // 2c: Creamy subsurface-like velvet glow (skin-confined soft-focus diffusion)
            if creamy_glow > 1e-4 && sw > 1e-4 {
                let glow_w = sw * creamy_glow * (0.45 + 0.55 * edge_protect);
                if glow_w > 1e-5 {
                    for c in 0..3 {
                        let s_cur = linear_to_srgb(rgb[c]);
                        let s_even = linear_to_srgb(even[c]);
                        let screen_c = 1.0 - (1.0 - s_cur) * (1.0 - s_even * 0.68);
                        let veil_c = s_cur + 0.28 * (s_even - s_cur);
                        let creamy_srgb = veil_c + 0.55 * (screen_c - veil_c);
                        let mixed_srgb = s_cur + glow_w * (creamy_srgb - s_cur);
                        rgb[c] = soft_shoulder(srgb_to_linear(mixed_srgb));
                    }
                }
            }

            // 2d: Dewy specular luster (+1) or matte-velvet anti-shine (-1) on lit skin planes
            if dewy_luster.abs() > 1e-4 && sw_lit > 1e-4 {
                let y_cur = linear_luma(rgb);
                let rel_y = y_cur / even_y.max(0.02);
                if dewy_luster > 0.0 {
                    let spec_gate = smoothstep(0.98, 1.28, rel_y)
                        * smoothstep(0.06, 0.18, y_cur)
                        * (1.0 - smoothstep(0.82, 0.98, y_cur));
                    let broad_sheen = smoothstep(0.20, 0.55, linear_to_srgb(even_y))
                        * smoothstep(0.92, 1.12, rel_y);
                    let dewy_w = sw_lit * dewy_luster * (0.65 * spec_gate + 0.35 * broad_sheen);
                    if dewy_w > 1e-5 {
                        let gain = 1.0 + 0.42 * dewy_w;
                        let lifted = [rgb[0] * gain, rgb[1] * gain, rgb[2] * gain];
                        let neutral = linear_luma(lifted);
                        let desat = 0.18 * dewy_w;
                        for c in 0..3 {
                            let mixed = lifted[c] * (1.0 - desat) + neutral * desat;
                            rgb[c] = soft_shoulder(mixed);
                        }
                    }
                } else {
                    let matte = -dewy_luster;
                    let local_peak =
                        smoothstep(1.06, 1.38, rel_y) * smoothstep(0.18, 0.45, y_cur);
                    let broad_glare = smoothstep(0.35, 0.72, y_cur);
                    let peak_w = sw_lit * matte * local_peak;
                    let glare_w = sw_lit * matte * broad_glare;
                    if peak_w > 1e-5 {
                        let blend = 0.72 * peak_w;
                        for c in 0..3 {
                            let target = rgb[c].min(even[c] * 1.08);
                            rgb[c] = (rgb[c] + blend * (target - rgb[c])).clamp(0.0, 1.0);
                        }
                    }
                    if glare_w > 1e-5 {
                        let atten = 1.0 - 0.26 * glare_w;
                        let y_mid = linear_luma(rgb);
                        let chroma_boost = 1.0 + 0.16 * glare_w;
                        for c in 0..3 {
                            let ch = rgb[c] - y_mid;
                            rgb[c] = ((y_mid + ch * chroma_boost) * atten).clamp(0.0, 1.0);
                        }
                    }
                }
            }

            [rgb[0], rgb[1], rgb[2], orig[3]]
        })
        .collect();

    LinearImage::from_pixels(w, h, pixels)
}

/// Separate CIE Lab `a*/b*` chroma blotch smoothing (eliminates redness/patchiness while keeping `L*` pores crisp).
fn apply_chroma_evenness(
    src: &LinearImage,
    skin_mask: &MaskBuffer,
    chroma_evenness: f32,
    radius: usize,
) -> Result<LinearImage> {
    let w = src.width;
    let h = src.height;
    let n = (w as usize) * (h as usize);
    let guidance = src.to_luma_mask();
    let mut lab_l = vec![0.0f32; n];
    let mut lab_a = vec![0.0f32; n];
    let mut lab_b = vec![0.0f32; n];
    lab_l
        .par_iter_mut()
        .zip(lab_a.par_iter_mut())
        .zip(lab_b.par_iter_mut())
        .zip(src.pixels.par_iter())
        .for_each(|(((l_out, a_out), b_out), px)| {
            let lab = linear_rgb_to_lab([px[0], px[1], px[2]]);
            *l_out = lab[0];
            *a_out = ((lab[1] + 128.0) / 256.0).clamp(0.0, 1.0);
            *b_out = ((lab[2] + 128.0) / 256.0).clamp(0.0, 1.0);
        });
    let chroma_radius = (radius * 2).clamp(3, 64);
    let stats = GuidedGuidanceStats::new(&guidance, chroma_radius, 0.025);
    let mask_a = MaskBuffer {
        width: w,
        height: h,
        data: lab_a,
    };
    let mask_b = MaskBuffer {
        width: w,
        height: h,
        data: lab_b,
    };
    let smooth_a = stats.filter(&guidance, &mask_a, chroma_radius)?;
    let smooth_b = stats.filter(&guidance, &mask_b, chroma_radius)?;
    let lab_a = &mask_a.data;
    let lab_b = &mask_b.data;

    let pixels: Vec<[f32; 4]> = (0..n)
        .into_par_iter()
        .map(|idx| {
            let orig = src.pixels[idx];
            let sw = skin_mask.data[idx];
            let t = sw * chroma_evenness;
            if t <= 1e-4 {
                return orig;
            }
            let a_orig = lab_a[idx] * 256.0 - 128.0;
            let b_orig = lab_b[idx] * 256.0 - 128.0;
            let a_sm = smooth_a.data[idx] * 256.0 - 128.0;
            let b_sm = smooth_b.data[idx] * 256.0 - 128.0;
            let rgb = lab_to_linear_rgb([
                lab_l[idx],
                a_orig + (a_sm - a_orig) * t,
                b_orig + (b_sm - b_orig) * t,
            ]);
            [rgb[0], rgb[1], rgb[2], orig[3]]
        })
        .collect();
    LinearImage::from_pixels(w, h, pixels)
}

/// Estimate robust trimmed-mean CIE Lab `(L*, a*, b*)` inside a protected skin mask,
/// excluding specular highlights (`L* > 90`) and deep shadows (`L* < 20`).
fn estimate_robust_skin_lab(src: &LinearImage, skin_mask: &MaskBuffer) -> Option<[f32; 3]> {
    let mut ls = Vec::new();
    let mut as_ = Vec::new();
    let mut bs = Vec::new();
    let step = (src.pixels.len() / 65_536).max(1);

    for idx in (0..src.pixels.len()).step_by(step) {
        if skin_mask.data[idx] < 0.5 {
            continue;
        }
        let px = src.pixels[idx];
        let lab = linear_rgb_to_lab([px[0], px[1], px[2]]);
        if (20.0..=90.0).contains(&lab[0]) {
            ls.push(lab[0]);
            as_.push(lab[1]);
            bs.push(lab[2]);
        }
    }
    if ls.len() < 16 {
        return None;
    }

    fn trimmed_mean(vals: &mut [f32]) -> f32 {
        vals.sort_by(|a, b| a.total_cmp(b));
        let trim = vals.len() / 5; // 20% trimmed mean
        let slice = &vals[trim..vals.len() - trim];
        let sum: f64 = slice.iter().map(|&v| v as f64).sum();
        (sum / slice.len().max(1) as f64) as f32
    }

    Some([
        trimmed_mean(&mut ls),
        trimmed_mean(&mut as_),
        trimmed_mean(&mut bs),
    ])
}

/// Stage 2b-unify: Perceptual CIE Lab skin-tone unification.
///
/// Shifts low-frequency `(a*, b*)` and gently `L*` toward either the subject's own robust
/// skin median (removing local blotches/redness) or an external reference subject's skin tone
/// while preserving high-frequency pores and 3D facial shading.
fn apply_skin_tone_unify(
    src: &LinearImage,
    skin_mask: &MaskBuffer,
    cfg: &SkinUnifyConfig,
    reference_lab: Option<[f32; 3]>,
    radius: usize,
) -> Result<LinearImage> {
    let target = match reference_lab.or_else(|| estimate_robust_skin_lab(src, skin_mask)) {
        Some(t) => t,
        None => return Ok(src.clone()),
    };

    let w = src.width;
    let h = src.height;
    let n = (w as usize) * (h as usize);
    let guidance = src.to_luma_mask();

    let mut lab_l = vec![0.0f32; n];
    let mut lab_a = vec![0.0f32; n];
    let mut lab_b = vec![0.0f32; n];
    lab_l
        .par_iter_mut()
        .zip(lab_a.par_iter_mut())
        .zip(lab_b.par_iter_mut())
        .zip(src.pixels.par_iter())
        .for_each(|(((l_out, a_out), b_out), px)| {
            let lab = linear_rgb_to_lab([px[0], px[1], px[2]]);
            *l_out = (lab[0] / 100.0).clamp(0.0, 1.0);
            *a_out = ((lab[1] + 128.0) / 256.0).clamp(0.0, 1.0);
            *b_out = ((lab[2] + 128.0) / 256.0).clamp(0.0, 1.0);
        });

    let r_low = (radius * 2).clamp(4, 64);
    let mask_l = MaskBuffer {
        width: w,
        height: h,
        data: lab_l,
    };
    let mask_a = MaskBuffer {
        width: w,
        height: h,
        data: lab_a,
    };
    let mask_b = MaskBuffer {
        width: w,
        height: h,
        data: lab_b,
    };
    let low_l = guided_filter(&guidance, &mask_l, r_low, 0.04)?;
    let chroma_stats = GuidedGuidanceStats::new(&guidance, r_low, 0.03);
    let low_a = chroma_stats.filter(&guidance, &mask_a, r_low)?;
    let low_b = chroma_stats.filter(&guidance, &mask_b, r_low)?;
    let lab_l = &mask_l.data;
    let lab_a = &mask_a.data;
    let lab_b = &mask_b.data;

    let strength = cfg.strength;
    let c_w = cfg.chroma_unify * strength;
    let l_w = cfg.luma_unify * strength;

    let pixels: Vec<[f32; 4]> = (0..n)
        .into_par_iter()
        .map(|idx| {
            let orig = src.pixels[idx];
            let sw = skin_mask.data[idx];
            if sw <= 1e-4 {
                return orig;
            }
            let l_cur = lab_l[idx] * 100.0;
            let a_cur = lab_a[idx] * 256.0 - 128.0;
            let b_cur = lab_b[idx] * 256.0 - 128.0;

            let ll = low_l.data[idx] * 100.0;
            let la = low_a.data[idx] * 256.0 - 128.0;
            let lb = low_b.data[idx] * 256.0 - 128.0;

            // Protect deep shadows, but allow highlight-glare compression ("De-Shine / 压泛光")
            // when sunlit/specular skin patches exceed target skin luminance.
            let shadow_gate = smoothstep(18.0, 32.0, l_cur);
            let raw_dl = target[0] - ll;
            let (luma_gate, max_neg, chroma_gate) = if raw_dl < 0.0 && l_cur > target[0] + 4.0 {
                // Bright skin glare patch: pull L* down & restore warm skin chroma into washed-out glare
                let glare_boost = 1.0 + 0.65 * smoothstep(target[0] + 6.0, 88.0, l_cur);
                (shadow_gate * glare_boost, -22.0, shadow_gate)
            } else {
                let hi_soft = 1.0 - smoothstep(82.0, 94.0, l_cur);
                (shadow_gate * hi_soft, -12.0, shadow_gate * hi_soft)
            };
            let dl = (raw_dl * l_w * sw * luma_gate).clamp(max_neg, 14.0);
            let da = ((target[1] - la) * c_w * sw * chroma_gate).clamp(-16.0, 16.0);
            let db = ((target[2] - lb) * c_w * sw * chroma_gate).clamp(-16.0, 16.0);

            let rgb = lab_to_linear_rgb([
                (l_cur + dl).clamp(0.0, 100.0),
                a_cur + da,
                b_cur + db,
            ]);
            [rgb[0], rgb[1], rgb[2], orig[3]]
        })
        .collect();

    LinearImage::from_pixels(w, h, pixels)
}

/// Stage 2b-hair: Recolor isolated white/grey hair strands (`RemoveWhiteHair`) to the subject's
/// natural dark hair tone while preserving strand texture & optional specular gloss.
fn apply_hair_retouch(
    src: &LinearImage,
    hair_mask: &MaskBuffer,
    cfg: &HairRetouchConfig,
) -> Result<LinearImage> {
    if cfg.is_noop() {
        return Ok(src.clone());
    }

    // Estimate natural dark hair Lab target from 30th-percentile pixels inside hair_mask
    let mut ls = Vec::new();
    let mut as_ = Vec::new();
    let mut bs = Vec::new();
    for (idx, px) in src.pixels.iter().enumerate() {
        if hair_mask.data[idx] > 0.65 {
            let lab = linear_rgb_to_lab([px[0], px[1], px[2]]);
            if lab[0] < 45.0 {
                ls.push(lab[0]);
                as_.push(lab[1]);
                bs.push(lab[2]);
            }
        }
    }
    if ls.len() < 32 {
        return Ok(src.clone());
    }
    ls.sort_by(|a, b| a.total_cmp(b));
    as_.sort_by(|a, b| a.total_cmp(b));
    bs.sort_by(|a, b| a.total_cmp(b));
    let p35 = (ls.len() * 35) / 100;
    let dark_l = ls[p35].clamp(6.0, 32.0);
    let dark_a = as_[as_.len() / 2];
    let dark_b = bs[bs.len() / 2];

    let rwh = cfg.remove_white_hair;
    let gloss = cfg.gloss;

    // Precompute Lab L* map for bidirectional dark-hair bracketing.
    // A white/grey hair strand is a thin bright filament bracketed by dark hair on BOTH sides
    // along at least one of the 4 axes (H, V, D1, D2). By contrast, a bright wall pixel at the
    // hair boundary or a forehead skin pixel only has dark hair on ONE side (if any), so its
    // opposing-pair max luminance stays bright — eliminating halos completely while catching
    // every white strand inside the hair.
    let w = src.width as usize;
    let h = src.height as usize;
    let luma_l: Vec<f32> = src
        .pixels
        .iter()
        .map(|p| linear_rgb_to_lab([p[0], p[1], p[2]])[0])
        .collect();
    let short = src.short_edge() as f32;
    let d1 = ((short * 0.003).round() as isize).clamp(2, 6);
    let d2 = ((short * 0.007).round() as isize).clamp(5, 13);
    let d3 = ((short * 0.013).round() as isize).clamp(9, 22);
    let radii = [d1, d2, d3];

    let sample_l = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, (w as isize) - 1) as usize;
        let cy = y.clamp(0, (h as isize) - 1) as usize;
        luma_l[cy * w + cx]
    };

    let pixels: Vec<[f32; 4]> = src
        .pixels
        .par_iter()
        .enumerate()
        .map(|(idx, &orig)| {
            let hw = hair_mask.data[idx];
            if hw <= 0.15 {
                return orig;
            }
            let x = (idx % w) as isize;
            let y = (idx / w) as isize;
            let mut lab = linear_rgb_to_lab([orig[0], orig[1], orig[2]]);
            let mut modified = false;
            let mut white_hair_w = 0.0f32;

            if rwh > 1e-4 && lab[0] > dark_l + 4.0 {
                let chroma = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
                let low_chroma = 1.0 - smoothstep(10.0, 22.0, chroma);
                if low_chroma > 1e-3 {
                    // Minimum opposing-pair max luminance across 4 axes and 3 strand widths
                    let mut bracket_l = 100.0f32;
                    for &d in &radii {
                        let d_diag = ((d as f32) * 0.7071).round().max(1.0) as isize;
                        let p_h = sample_l(x - d, y).max(sample_l(x + d, y));
                        let p_v = sample_l(x, y - d).max(sample_l(x, y + d));
                        let p_d1 = sample_l(x - d_diag, y - d_diag)
                            .max(sample_l(x + d_diag, y + d_diag));
                        let p_d2 = sample_l(x - d_diag, y + d_diag)
                            .max(sample_l(x + d_diag, y - d_diag));
                        bracket_l = bracket_l.min(p_h).min(p_v).min(p_d1).min(p_d2);
                    }

                    let mask_gate = smoothstep(0.20, 0.55, hw);
                    let dark_bracket = 1.0 - smoothstep(dark_l + 15.0, dark_l + 30.0, bracket_l);
                    let ridge_excess = smoothstep(3.5, 13.0, lab[0] - bracket_l);
                    let abs_excess = smoothstep(dark_l + 5.0, dark_l + 18.0, lab[0]);
                    white_hair_w =
                        mask_gate * dark_bracket * ridge_excess * abs_excess * low_chroma * rwh;
                    if white_hair_w > 1e-3 {
                        // Recolor to natural dark hair while keeping 10% relative strand texture
                        let target_l = dark_l + (lab[0] - dark_l) * 0.10;
                        lab[0] = lab[0] + (target_l - lab[0]) * white_hair_w;
                        lab[1] = lab[1] + (dark_a - lab[1]) * white_hair_w;
                        lab[2] = lab[2] + (dark_b - lab[2]) * white_hair_w;
                        modified = true;
                    }
                }
            }

            if gloss > 1e-4 && white_hair_w < 0.25 {
                let sheen = smoothstep(28.0, 52.0, lab[0]) * (1.0 - smoothstep(65.0, 82.0, lab[0]));
                let lift = smoothstep(0.50, 0.85, hw) * sheen * gloss * 4.0 * (1.0 - white_hair_w);
                if lift > 1e-3 {
                    lab[0] = (lab[0] + lift).clamp(0.0, 95.0);
                    modified = true;
                }
            }

            if modified {
                let rgb = lab_to_linear_rgb(lab);
                [rgb[0], rgb[1], rgb[2], orig[3]]
            } else {
                orig
            }
        })
        .collect();

    LinearImage::from_pixels(src.width, src.height, pixels)
}

/// Stage 2b: Localized eye brightening & teeth whitening.
fn apply_localized_feature_retouch(
    src: &LinearImage,
    recipe: &Recipe,
    masks: &PatchMasks<'_>,
) -> Result<LinearImage> {
    apply_localized_feature_retouch_params(src, &recipe.retouch, masks)
}

fn apply_localized_feature_retouch_params(
    src: &LinearImage,
    retouch: &RetouchPipeline,
    masks: &PatchMasks<'_>,
) -> Result<LinearImage> {
    let eye_strength = retouch.eye_brighten;
    let eye_detail = &retouch.eye_detail;
    let teeth_strength = retouch.teeth_whiten;
    let lip_retouch = &retouch.lip_retouch;

    // Precompute local luminance blur only if iris clarity or lip wrinkle smoothing is requested
    let need_luma_blur = (eye_detail.iris_clarity > 1e-4 && masks.eye.is_some())
        || (lip_retouch.wrinkle_smooth > 1e-4 && masks.lip.is_some());
    let (luma_buf, luma_low) = if need_luma_blur {
        let luma = src.to_luma_mask();
        let r = ((src.short_edge() as f32 * 0.008).round() as usize).clamp(2, 12);
        let low = guided_filter(&luma, &luma, r, 0.015)?;
        (Some(luma), Some(low))
    } else {
        (None, None)
    };

    let pixels: Vec<[f32; 4]> = src
        .pixels
        .par_iter()
        .enumerate()
        .map(|(idx, &orig)| {
            let mut r = orig[0];
            let mut g = orig[1];
            let mut b = orig[2];

            // 1. Layered Eye Retouch (legacy eye_brighten + sclera_whiten + iris_clarity + catchlight_boost)
            if (eye_strength > 1e-4 || !eye_detail.is_noop())
                && let Some(em) = masks.eye
            {
                let ew = em.data[idx];
                if ew > 1e-3 {
                    let y = linear_luma([r, g, b]);

                    // 1a. Sclera brightening & capillary redness neutralization
                    let sclera_eff = eye_strength.max(eye_detail.sclera_whiten);
                    if sclera_eff > 1e-4 {
                        let sclera_gate = smoothstep(0.06, 0.28, y);
                        let w = ew * sclera_gate * sclera_eff;
                        if eye_detail.sclera_whiten > 1e-4 {
                            // Neutralize positive red cast (Lab a* > 0) in sclera
                            let mut lab = linear_rgb_to_lab([r, g, b]);
                            let red_reduce = ew * sclera_gate * eye_detail.sclera_whiten;
                            if lab[1] > 0.0 {
                                lab[1] *= 1.0 - 0.65 * red_reduce;
                            }
                            lab[0] = (lab[0] + 5.5 * red_reduce).clamp(0.0, 98.0);
                            let adj = lab_to_linear_rgb(lab);
                            r = adj[0];
                            g = adj[1];
                            b = adj[2];
                        }
                        if eye_strength > 1e-4 {
                            let w_leg = ew * sclera_gate * eye_strength;
                            let gain = 1.0 + 0.35 * w_leg;
                            let neutral = linear_luma([r * gain, g * gain, b * gain]);
                            let desat = 0.25 * w_leg;
                            r = soft_shoulder(r * gain * (1.0 - desat) + neutral * desat);
                            g = soft_shoulder(g * gain * (1.0 - desat) + neutral * desat);
                            b = soft_shoulder(b * gain * (1.0 - desat) + neutral * desat);
                        }
                        let _ = w;
                    }

                    // 1b. Mid-tone iris ring clarity (local micro-contrast without touching dark pupil or bright sclera)
                    if eye_detail.iris_clarity > 1e-4
                        && let (Some(lb), Some(ll)) = (&luma_buf, &luma_low)
                    {
                        let iris_gate = smoothstep(0.03, 0.09, y) * (1.0 - smoothstep(0.24, 0.38, y));
                        let w_iris = ew * iris_gate * eye_detail.iris_clarity;
                        if w_iris > 1e-4 && y > 1e-4 {
                            let detail = lb.data[idx] - ll.data[idx];
                            let y_boost = (y + detail * 1.1 * w_iris).max(0.0);
                            let scale = (y_boost / y).clamp(0.65, 1.5);
                            r = soft_shoulder(r * scale);
                            g = soft_shoulder(g * scale);
                            b = soft_shoulder(b * scale);
                        }
                    }

                    // 1c. Specular catchlight boost
                    if eye_detail.catchlight_boost > 1e-4 {
                        let catch_gate = smoothstep(0.35, 0.65, y);
                        let w_catch = ew * catch_gate * eye_detail.catchlight_boost;
                        if w_catch > 1e-4 {
                            let gain = 1.0 + 0.45 * w_catch;
                            r = soft_shoulder(r * gain);
                            g = soft_shoulder(g * gain);
                            b = soft_shoulder(b * gain);
                        }
                    }
                }
            }

            // 2. Lip-Protected Teeth Whitening (prevents desaturating lip border)
            if teeth_strength > 1e-4
                && let Some(tm) = masks.teeth
            {
                let lip_prot = masks.lip.map(|lm| lm.data[idx]).unwrap_or(0.0);
                let tw = tm.data[idx] * (1.0 - lip_prot).clamp(0.0, 1.0);
                if tw > 1e-3 {
                    let y = linear_luma([r, g, b]);
                    let tooth_gate = smoothstep(0.08, 0.30, y);
                    let w = tw * tooth_gate * teeth_strength;
                    let mut hsl = rgb_to_hsl([
                        linear_to_srgb(r),
                        linear_to_srgb(g),
                        linear_to_srgb(b),
                    ]);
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

            // 3. Lip Wrinkle Repair & Subtle Moisture Sheen
            if !lip_retouch.is_noop()
                && let Some(lm) = masks.lip
            {
                let lw = lm.data[idx];
                if lw > 1e-3 {
                    let y = linear_luma([r, g, b]);
                    if lip_retouch.wrinkle_smooth > 1e-4
                        && let (Some(lb), Some(ll)) = (&luma_buf, &luma_low)
                        && y > 1e-4
                    {
                        let w_wr = lw * lip_retouch.wrinkle_smooth;
                        let y_target = lb.data[idx] + (ll.data[idx] - lb.data[idx]) * (0.75 * w_wr);
                        let scale = (y_target / y).clamp(0.7, 1.35);
                        r = (r * scale).max(0.0);
                        g = (g * scale).max(0.0);
                        b = (b * scale).max(0.0);
                    }
                    if lip_retouch.moisture_boost > 1e-4 {
                        let sheen_gate = smoothstep(0.18, 0.52, y);
                        let w_m = lw * sheen_gate * lip_retouch.moisture_boost;
                        let gain = 1.0 + 0.25 * w_m;
                        r = soft_shoulder(r * gain);
                        g = soft_shoulder(g * gain);
                        b = soft_shoulder(b * gain);
                    }
                }
            }

            [r, g, b, orig[3]]
        })
        .collect();

    LinearImage::from_pixels(src.width, src.height, pixels)
}

/// Stage 4: Geometry & Framing (rotate90, flip, straighten w/ inscribed auto-crop, crop).
pub fn apply_geometry(src: &LinearImage, geom: &GeometryPipeline) -> Result<LinearImage> {
    let rg = ResolvedGeometry::from_recipe(src.width, src.height, geom);
    let out_w = rg.out_w;
    let out_h = rg.out_h;
    let rot_w = if rg.rot_quadrants % 2 == 1 {
        src.height as f32
    } else {
        src.width as f32
    };
    let rot_h = if rg.rot_quadrants % 2 == 1 {
        src.width as f32
    } else {
        src.height as f32
    };
    let aspect = rot_w / rot_h;

    let pixels: Vec<[f32; 4]> = (0..out_h)
        .into_par_iter()
        .flat_map_iter(|y| {
            (0..out_w).map(move |x| {
                // 1. Output normalized coords -> cropped space inside rotated frame
                let u_out = (x as f32 + 0.5) / out_w as f32;
                let v_out = (y as f32 + 0.5) / out_h as f32;
                let (u_src, v_src) = rg.source_uv(u_out, v_out, aspect);
                let src_x = u_src * src.width as f32 - 0.5;
                let src_y = v_src * src.height as f32 - 0.5;
                let mut px = src.sample_bicubic(src_x, src_y);
                px[0] = px[0].max(0.0);
                px[1] = px[1].max(0.0);
                px[2] = px[2].max(0.0);
                px
            })
        })
        .collect();

    LinearImage::from_pixels(out_w, out_h, pixels)
}

#[derive(Clone, Copy)]
struct PrecomputedEffectsParams {
    wf: f32,
    hf: f32,
    vig_active: bool,
    grain_active: bool,
    vig_amount: f32,
    sx: f32,
    sy: f32,
    edge0: f32,
    edge1: f32,
    grain_amount: f32,
    grain_size: f32,
    grain_roughness: f32,
}

impl PrecomputedEffectsParams {
    fn new(w: u32, h: u32, effects: &EffectsPipeline) -> Self {
        let wf = w as f32;
        let hf = h as f32;
        let aspect = wf / hf;
        let vig = &effects.vignette;
        let grain = &effects.grain;
        let circ_scale_x = if aspect >= 1.0 { aspect } else { 1.0 };
        let circ_scale_y = if aspect < 1.0 { 1.0 / aspect } else { 1.0 };
        let round_t = (vig.roundness * 0.5 + 0.5).clamp(0.0, 1.0);
        let sx = 1.0 + (circ_scale_x - 1.0) * round_t;
        let sy = 1.0 + (circ_scale_y - 1.0) * round_t;
        let edge0 = (vig.midpoint * 0.85).clamp(0.0, 0.95);
        let edge1 = (edge0 + vig.feather * 0.75 + 0.05).min(1.5);
        Self {
            wf,
            hf,
            vig_active: vig.amount.abs() > 1e-4,
            grain_active: grain.amount > 1e-4,
            vig_amount: vig.amount,
            sx,
            sy,
            edge0,
            edge1,
            grain_amount: grain.amount,
            grain_size: grain.size,
            grain_roughness: grain.roughness,
        }
    }
}

#[inline(always)]
fn shade_effects_pixel(
    mut px: [f32; 4],
    x: u32,
    ny_sy_sq: f32,
    gy_hash: u32,
    y_hash: u32,
    ep: &PrecomputedEffectsParams,
) -> [f32; 4] {
    if ep.vig_active {
        let nx = ((x as f32 + 0.5) / ep.wf) * 2.0 - 1.0;
        let dist = ((nx * ep.sx).powi(2) + ny_sy_sq).sqrt() / 1.414_213_5;
        let v_mask = smoothstep(ep.edge0, ep.edge1, dist);
        let gain = 2.0f32.powf(ep.vig_amount * 1.8 * v_mask);
        px[0] = soft_shoulder(px[0] * gain);
        px[1] = soft_shoulder(px[1] * gain);
        px[2] = soft_shoulder(px[2] * gain);
    }

    if ep.grain_active {
        let gx = (x as f32 / ep.grain_size).floor() as u32;
        let coarse = hash_to_signed_f32(pcg_hash(gx ^ gy_hash));
        let fine = hash_to_signed_f32(pcg_hash(x ^ y_hash));
        let noise = coarse * (1.0 - 0.5 * ep.grain_roughness) + fine * (0.5 * ep.grain_roughness);

        let y_srgb = linear_to_srgb(linear_luma([px[0], px[1], px[2]]));
        let mid_w = (4.0 * y_srgb * (1.0 - y_srgb)).clamp(0.15, 1.0);
        let delta = noise * ep.grain_amount * 0.10 * mid_w;

        let sr = (linear_to_srgb(px[0]) + delta).clamp(0.0, 1.0);
        let sg = (linear_to_srgb(px[1]) + delta).clamp(0.0, 1.0);
        let sb = (linear_to_srgb(px[2]) + delta).clamp(0.0, 1.0);
        px[0] = srgb_to_linear(sr);
        px[1] = srgb_to_linear(sg);
        px[2] = srgb_to_linear(sb);
    }

    px
}

fn apply_color_and_effects_fused(
    src: &LinearImage,
    color: &ColorPipeline,
    effects: &EffectsPipeline,
    lut: Option<&Lut3D>,
    baked_curve: &BakedToneCurve,
) -> Result<LinearImage> {
    let w = src.width;
    let h = src.height;
    let w_usize = w as usize;
    let cp = PrecomputedColorParams::new(color);
    let ep = PrecomputedEffectsParams::new(w, h, effects);
    let has_effects = ep.vig_active || ep.grain_active;

    let mut pixels = vec![[0.0f32; 4]; w_usize * (h as usize)];
    pixels
        .par_chunks_mut(w_usize)
        .enumerate()
        .for_each(|(y_usize, out_row)| {
            let y = y_usize as u32;
            let src_row = &src.pixels[y_usize * w_usize..(y_usize + 1) * w_usize];
            if has_effects {
                let ny = ((y as f32 + 0.5) / ep.hf) * 2.0 - 1.0;
                let ny_sy_sq = (ny * ep.sy).powi(2);
                let gy = (y as f32 / ep.grain_size).floor() as u32;
                let gy_hash = pcg_hash(gy.wrapping_add(0x9e37_79b9));
                let y_hash = pcg_hash(y.wrapping_add(0x85eb_ca6b));
                for (x_usize, (dst, &src_px)) in
                    out_row.iter_mut().zip(src_row.iter()).enumerate()
                {
                    let graded = shade_color_pixel(src_px, 0.0, color, &cp, lut, baked_curve);
                    *dst = shade_effects_pixel(graded, x_usize as u32, ny_sy_sq, gy_hash, y_hash, &ep);
                }
            } else {
                for (dst, &src_px) in out_row.iter_mut().zip(src_row.iter()) {
                    *dst = shade_color_pixel(src_px, 0.0, color, &cp, lut, baked_curve);
                }
            }
        });

    LinearImage::from_pixels(w, h, pixels)
}

fn apply_effects_in_place(img: &mut LinearImage, effects: &EffectsPipeline) {
    let w = img.width;
    let h = img.height;
    let w_usize = w as usize;
    let ep = PrecomputedEffectsParams::new(w, h, effects);
    if !ep.vig_active && !ep.grain_active {
        return;
    }
    img.pixels
        .par_chunks_mut(w_usize)
        .enumerate()
        .for_each(|(y_usize, row)| {
            let y = y_usize as u32;
            let ny = ((y as f32 + 0.5) / ep.hf) * 2.0 - 1.0;
            let ny_sy_sq = (ny * ep.sy).powi(2);
            let gy = (y as f32 / ep.grain_size).floor() as u32;
            let gy_hash = pcg_hash(gy.wrapping_add(0x9e37_79b9));
            let y_hash = pcg_hash(y.wrapping_add(0x85eb_ca6b));
            for (x_usize, px) in row.iter_mut().enumerate() {
                *px = shade_effects_pixel(*px, x_usize as u32, ny_sy_sq, gy_hash, y_hash, &ep);
            }
        });
}

/// Stage 5: Post-Crop Vignette & Deterministic Photographic Film Grain.
pub fn apply_effects(src: &LinearImage, effects: &EffectsPipeline) -> Result<LinearImage> {
    let mut out = src.clone();
    apply_effects_in_place(&mut out, effects);
    Ok(out)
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
    fn shadowed_eye_survives_mask_upsampling_and_retouch_across_tile_boundary() {
        let mut img = LinearImage::new(128, 96).unwrap();
        img.pixels.fill([0.12, 0.08, 0.06, 1.0]);
        let mut skin = MaskBuffer::filled(64, 48, 1.0).unwrap();
        // A small dark feature straddles the seam at x=64. The feature
        // is missing from the parser's eye class but excluded by landmarks.
        for y in 23..25 {
            for x in 29..35 {
                skin.data[y * 64 + x] = 0.0;
            }
        }
        for x in 59..69 {
            img.pixels[48 * 128 + x] = [0.022, 0.015, 0.012, 1.0];
        }
        let analysis = luminars_vision::VisionAnalysis {
            backend_name: "test".into(),
            skin_mask: skin,
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            hair_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: Vec::new(),
            bodies: Vec::new(),
        };
        let mut recipe = Recipe::default();
        recipe.color.skin_tone.luminance = 0.34;
        recipe.retouch.frequency_separation.skin_evenness = 0.56;
        recipe.retouch.frequency_separation.chroma_evenness = 0.65;
        recipe.retouch.skin_unify.enabled = true;
        recipe.retouch.skin_unify.strength = 0.72;
        recipe.retouch.skin_unify.luma_unify = 0.78;
        for max_tile_size in [64, 2048] {
            let out = CpuBackend
                .render(&RenderInput {
                    image: &img,
                    recipe: &recipe,
                    analysis: Some(&analysis),
                    lut: None,
                    options: crate::RenderOptions { max_tile_size },
                })
                .unwrap();
            for x in [63, 64] {
                let i = 48 * 128 + x;
                assert!((out.pixels[i][1] - img.pixels[i][1]).abs() < 0.001);
            }
            assert!(out.pixels[24 * 128 + 64][1] > 0.10, "skin lift must remain active");
        }
    }

    #[test]
    fn smoothing_keeps_dark_edges_when_skin_detection_is_imperfect() {
        let mut img = LinearImage::new(48, 48).unwrap();
        img.pixels.fill([0.30, 0.22, 0.16, 1.0]);
        let skin = MaskBuffer::filled(48, 48, 1.0).unwrap();
        let lash = 24 * 48 + 24;
        let bump = 12 * 48 + 12;
        img.pixels[lash] = [0.022, 0.016, 0.01, 1.0];
        img.pixels[bump] = [0.28, 0.20, 0.14, 1.0];
        let mut retouch = RetouchPipeline::default();
        retouch.frequency_separation.skin_evenness = 0.8;
        let skin_masks = protected_skin_masks(&img, &skin, 6).unwrap();
        let out = apply_frequency_separation(&img, &retouch, &skin_masks, 6).unwrap();
        assert_eq!(out.pixels[lash], img.pixels[lash]);
        assert!(out.pixels[bump][1] > img.pixels[bump][1] + 0.001);
    }

    #[test]
    fn identity_recipe_preserves_image() {
        let mut img = LinearImage::new(16, 16).unwrap();
        for p in &mut img.pixels {
            *p = [0.25, 0.40, 0.60, 1.0];
        }
        let recipe = Recipe::default();
        let out = CpuBackend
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
        recipe.color.exposure = 1.0;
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
    fn brightness_whites_blacks_and_hsl_behave_as_expected() {
        let mut img = LinearImage::new(8, 8).unwrap();
        // Midtone pixel
        img.pixels[0] = [0.2, 0.2, 0.2, 1.0];
        // Saturated red pixel
        img.pixels[1] = [0.6, 0.05, 0.05, 1.0];
        // Deep black pixel
        img.pixels[2] = [0.005, 0.005, 0.005, 1.0];

        let mut recipe = Recipe::default();
        recipe.color.brightness = 0.5;
        recipe.color.blacks = 0.6;
        recipe.color.hsl.red.saturation = -0.8;

        let out = CpuBackend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: None,
                lut: None,
                options: Default::default(),
            })
            .unwrap();

        assert!(out.pixels[0][0] > 0.28, "brightness should lift midtones");
        assert!(out.pixels[2][0] > 0.015, "positive blacks should lift deep toe");
        // Desaturated red has narrower R-G spread relative to brightness
        let orig_spread = img.pixels[1][0] - img.pixels[1][1];
        let new_spread = out.pixels[1][0] - out.pixels[1][1];
        assert!(new_spread < orig_spread, "negative red HSL saturation should mute red");
    }

    #[test]
    fn geometry_crop_rotate_and_post_crop_vignette_work() {
        let mut img = LinearImage::new(40, 20).unwrap();
        for p in &mut img.pixels {
            *p = [0.4, 0.4, 0.4, 1.0];
        }
        let mut recipe = Recipe::default();
        recipe.geometry.rotate_90 = 90; // 40x20 -> 20x40
        recipe.geometry.crop = Some(luminars_core::NormalizedRect {
            x: 0.1,
            y: 0.1,
            width: 0.5,
            height: 0.5,
        }); // -> 10x20
        recipe.effects.vignette.amount = -0.8;

        let out = CpuBackend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: None,
                lut: None,
                options: Default::default(),
            })
            .unwrap();

        assert_eq!(out.width, 10);
        assert_eq!(out.height, 20);
        let center = out.pixels[(10 * 10 + 5) as usize][0];
        let corner = out.pixels[0][0];
        assert!(center > corner + 0.1, "negative vignette must darken corners ({corner}) vs center ({center})");
    }

    #[test]
    fn eye_brighten_and_teeth_whiten_respect_semantic_masks() {
        let mut img = LinearImage::new(16, 16).unwrap();
        for p in &mut img.pixels {
            *p = [0.40, 0.36, 0.20, 1.0];
        }

        let skin_mask = MaskBuffer::filled(16, 16, 0.0).unwrap();
        let mut eye_mask = MaskBuffer::filled(16, 16, 0.0).unwrap();
        let mut teeth_mask = MaskBuffer::filled(16, 16, 0.0).unwrap();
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
            hair_mask: None,
            backend_name: "test".into(),
            skin_mask,
            eye_mask: Some(eye_mask),
            teeth_mask: Some(teeth_mask),
            lip_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: Vec::new(),
            bodies: Vec::new(),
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

        let eye_px = out.pixels[2 * 16 + 2];
        assert!(linear_luma([eye_px[0], eye_px[1], eye_px[2]]) > linear_luma([0.40, 0.36, 0.20]));

        let teeth_px = out.pixels[12 * 16 + 12];
        assert!(teeth_px[2] > 0.24, "expected whiter teeth (higher B), got {:?}", teeth_px);

        let bg_px = out.pixels[2 * 16 + 12];
        assert!((bg_px[0] - 0.40).abs() < 1e-3);
    }

    #[test]
    fn anchor_driven_liquify_warps_face_while_preserving_background() {
        let mut img = LinearImage::new(32, 32).unwrap();
        for y in 0..32 {
            for x in 0..32 {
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
            hair_mask: None,
            backend_name: "test".into(),
            skin_mask: MaskBuffer::filled(32, 32, 0.0).unwrap(),
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: vec![face],
            bodies: Vec::new(),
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

        assert!((out.pixels[0][0] - img.pixels[0][0]).abs() < 1e-3);
        let idx = 20 * 32 + 10;
        assert!((out.pixels[idx][0] - img.pixels[idx][0]).abs() > 0.01);
    }

    #[test]
    fn multi_face_subject_override_isolates_retouch_and_liquify() {
        let mut img = LinearImage::new(64, 64).unwrap();
        for y in 0..64u32 {
            for x in 0..64u32 {
                // Smooth horizontal gradient + texture so both retouch and liquify are measurable
                let v = 0.25 + 0.35 * (x as f32 / 64.0) + if (x + y) % 2 == 0 { 0.04 } else { 0.0 };
                img.pixels[(y * 64 + x) as usize] = [v, v * 0.85, v * 0.72, 1.0];
            }
        }

        let mut eye_mask = MaskBuffer::filled(64, 64, 0.0).unwrap();
        // Eyes on both faces: left face (x: 12..18, y: 26..30), right face (x: 46..52, y: 26..30)
        for y in 26..30 {
            for x in 12..18 {
                eye_mask.data[(y * 64 + x) as usize] = 1.0;
            }
            for x in 46..52 {
                eye_mask.data[(y * 64 + x) as usize] = 1.0;
            }
        }

        let face0 = FaceSummary {
            index: 0,
            confidence: 0.96,
            bbox: luminars_core::NormalizedRect {
                x: 0.08,
                y: 0.2,
                width: 0.3,
                height: 0.5,
            },
            area_ratio: 0.15,
            pose_deg: Some([0.0, 0.0, 0.0]),
            anchors: Vec::new(),
        };
        let face1 = FaceSummary {
            index: 1,
            confidence: 0.94,
            bbox: luminars_core::NormalizedRect {
                x: 0.62,
                y: 0.2,
                width: 0.3,
                height: 0.5,
            },
            area_ratio: 0.15,
            pose_deg: Some([0.0, 0.0, 0.0]),
            anchors: Vec::new(),
        };

        let analysis = luminars_vision::VisionAnalysis {
            backend_name: "test-multi".into(),
            skin_mask: MaskBuffer::filled(64, 64, 1.0).unwrap(),
            eye_mask: Some(eye_mask),
            teeth_mask: None,
            lip_mask: None,
            hair_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: vec![face0, face1],
            bodies: Vec::new(),
        };

        let mut recipe = Recipe::default();
        recipe.portrait.subjects.push(luminars_core::SubjectPortraitRecipe {
            subject_id: "face_0".into(),
            enabled: true,
            strength_scale: 1.0,
            feature_protect: 1.0,
            retouch: Some(RetouchPipeline {
                eye_brighten: 0.9,
                ..Default::default()
            }),
            liquify: Some(LiquifyPipeline {
                jawline_slim: 0.7,
                ..Default::default()
            }),
            makeup: None,
        });

        let out = CpuBackend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: Some(&analysis),
                lut: None,
                options: Default::default(),
            })
            .unwrap();

        // face_0 eye should be noticeably brightened
        let f0_eye = 28 * 64 + 15;
        assert!(
            out.pixels[f0_eye][0] > img.pixels[f0_eye][0] + 0.03,
            "face_0 eye should brighten: before={} after={}",
            img.pixels[f0_eye][0],
            out.pixels[f0_eye][0]
        );

        // face_1 eye must remain unchanged
        let f1_eye = 28 * 64 + 49;
        assert!(
            (out.pixels[f1_eye][0] - img.pixels[f1_eye][0]).abs() < 1e-3,
            "face_1 eye should stay untouched: before={} after={}",
            img.pixels[f1_eye][0],
            out.pixels[f1_eye][0]
        );
    }

    #[test]
    fn p1_blemish_inpainting_restores_surround_skin_color() {
        let w = 32u32;
        let h = 32u32;
        let clean_skin = [0.40, 0.24, 0.16, 1.0];
        let acne_spot = [0.18, 0.06, 0.05, 1.0];
        let mut img = LinearImage::new(w, h).unwrap();
        let mut blemish = MaskBuffer::filled(w, h, 0.0).unwrap();

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let dx = x as f32 - 16.0;
                let dy = y as f32 - 16.0;
                if dx * dx + dy * dy <= 4.0 {
                    img.pixels[idx] = acne_spot;
                    blemish.data[idx] = 0.95;
                } else {
                    img.pixels[idx] = clean_skin;
                }
            }
        }

        let analysis = luminars_vision::VisionAnalysis {
            backend_name: "test-p1".into(),
            skin_mask: MaskBuffer::filled(w, h, 1.0).unwrap(),
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            hair_mask: None,
            blemish_mask: Some(blemish),
            blemish_count: 1,
            faces: Vec::new(),
            bodies: Vec::new(),
        };

        let mut recipe = Recipe::default();
        recipe.retouch.auto_blemish_removal.enabled = true;
        recipe.retouch.auto_blemish_removal.threshold = 0.3;
        recipe.retouch.auto_blemish_removal.strength = 0.95;

        let out = CpuBackend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: Some(&analysis),
                lut: None,
                options: Default::default(),
            })
            .unwrap();

        let center = out.pixels[(16 * w + 16) as usize];
        // Center of blemish should now closely match clean surround skin
        assert!(
            (center[0] - clean_skin[0]).abs() < 0.06 && (center[1] - clean_skin[1]).abs() < 0.05,
            "blemish should be inpainted toward surround skin {clean_skin:?}, got {center:?}"
        );
    }

    #[test]
    fn p1_chroma_evenness_smooths_red_blotch_while_preserving_luma_pores() {
        let w = 32u32;
        let h = 32u32;
        let mut img = LinearImage::new(w, h).unwrap();

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                // High-frequency pore checkerboard in L*
                let pore = if (x + y) % 2 == 0 { 1.5 } else { -1.5 };
                // Reddish blotch in center (elevated a*)
                let in_blotch = (12..20).contains(&x) && (12..20).contains(&y);
                let a = if in_blotch { 26.0 } else { 11.0 };
                let rgb = lab_to_linear_rgb([65.0 + pore, a, 16.0]);
                img.pixels[idx] = [rgb[0], rgb[1], rgb[2], 1.0];
            }
        }

        let analysis = luminars_vision::VisionAnalysis {
            backend_name: "test-p1-chroma".into(),
            skin_mask: MaskBuffer::filled(w, h, 1.0).unwrap(),
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            hair_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: Vec::new(),
            bodies: Vec::new(),
        };

        let mut recipe = Recipe::default();
        recipe.retouch.frequency_separation.chroma_evenness = 0.85;

        let out = CpuBackend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: Some(&analysis),
                lut: None,
                options: Default::default(),
            })
            .unwrap();

        let blotch_before = linear_rgb_to_lab([
            img.pixels[16 * 32 + 16][0],
            img.pixels[16 * 32 + 16][1],
            img.pixels[16 * 32 + 16][2],
        ]);
        let blotch_after = linear_rgb_to_lab([
            out.pixels[16 * 32 + 16][0],
            out.pixels[16 * 32 + 16][1],
            out.pixels[16 * 32 + 16][2],
        ]);
        assert!(
            blotch_after[1] < blotch_before[1] - 3.0,
            "chroma_evenness should calm red blotch a*: before={} after={}",
            blotch_before[1],
            blotch_after[1]
        );

        // Luminance pore contrast between adjacent pixels (16,16) and (16,17) must remain intact
        let neighbor_after = linear_rgb_to_lab([
            out.pixels[16 * 32 + 17][0],
            out.pixels[16 * 32 + 17][1],
            out.pixels[16 * 32 + 17][2],
        ]);
        assert!(
            (blotch_after[0] - neighbor_after[0]).abs() > 2.0,
            "chroma_evenness must preserve high-frequency L* pores: {} vs {}",
            blotch_after[0],
            neighbor_after[0]
        );
    }

    #[test]
    fn p1_skin_tone_unify_and_lip_protected_teeth_retouch() {
        let w = 32u32;
        let h = 32u32;
        let mut img = LinearImage::new(w, h).unwrap();
        let mut lip_mask = MaskBuffer::filled(w, h, 0.0).unwrap();
        let mut teeth_mask = MaskBuffer::filled(w, h, 0.0).unwrap();

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                // Left half warmer/redder skin, right half cooler skin
                let a = if x < 16 { 22.0 } else { 8.0 };
                let rgb = lab_to_linear_rgb([66.0, a, 18.0]);
                img.pixels[idx] = [rgb[0], rgb[1], rgb[2], 1.0];
            }
        }
        // Lip region at (4..12, 20..26) with overlapping teeth border at x=8..12
        for y in 20..26 {
            for x in 4..12 {
                let idx = (y * w + x) as usize;
                img.pixels[idx] = [0.48, 0.14, 0.14, 1.0];
                lip_mask.data[idx] = 1.0;
            }
            for x in 8..16 {
                let idx = (y * w + x) as usize;
                teeth_mask.data[idx] = 1.0;
                if x >= 12 {
                    // Yellowish teeth pixels outside lips
                    img.pixels[idx] = [0.45, 0.42, 0.24, 1.0];
                }
            }
        }

        let analysis = luminars_vision::VisionAnalysis {
            backend_name: "test-p1-unify".into(),
            skin_mask: MaskBuffer::filled(w, h, 1.0).unwrap(),
            eye_mask: None,
            teeth_mask: Some(teeth_mask),
            lip_mask: Some(lip_mask),
            hair_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: Vec::new(),
            bodies: Vec::new(),
        };

        let mut recipe = Recipe::default();
        recipe.retouch.skin_unify.enabled = true;
        recipe.retouch.skin_unify.strength = 0.85;
        recipe.retouch.skin_unify.chroma_unify = 0.9;
        recipe.retouch.teeth_whiten = 0.85;

        let out = CpuBackend
            .render(&RenderInput {
                image: &img,
                recipe: &recipe,
                analysis: Some(&analysis),
                lut: None,
                options: Default::default(),
            })
            .unwrap();

        // 1. Skin tone unify should narrow a* gap between left (x=6,y=6) and right (x=26,y=6)
        let left_lab = linear_rgb_to_lab([
            out.pixels[6 * 32 + 6][0],
            out.pixels[6 * 32 + 6][1],
            out.pixels[6 * 32 + 6][2],
        ]);
        let right_lab = linear_rgb_to_lab([
            out.pixels[6 * 32 + 26][0],
            out.pixels[6 * 32 + 26][1],
            out.pixels[6 * 32 + 26][2],
        ]);
        assert!(
            (left_lab[1] - right_lab[1]).abs() < 10.0,
            "skin_unify should reduce a* spread from 14.0, got {} vs {}",
            left_lab[1],
            right_lab[1]
        );

        // 2. Teeth outside lip mask (x=14, y=22) should whiten (higher blue channel)
        let tooth_out = out.pixels[22 * 32 + 14];
        assert!(tooth_out[2] > 0.28, "teeth should whiten, got {tooth_out:?}");

        // 3. Lip pixel overlapped by teeth_mask (x=10, y=22) must be protected from teeth whitening & skin unify
        let lip_orig = img.pixels[22 * 32 + 10];
        let lip_out = out.pixels[22 * 32 + 10];
        assert!(
            (lip_out[0] - lip_orig[0]).abs() < 0.02 && (lip_out[2] - lip_orig[2]).abs() < 0.02,
            "lip border must stay protected: before={lip_orig:?} after={lip_out:?}"
        );
    }
}
