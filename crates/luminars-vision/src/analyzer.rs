//! Built-in zero-dependency heuristic vision provider and quantitative image telemetry builder.

use crate::mask_ops::{box_filter, guided_filter};
use crate::traits::{VisionAnalysis, VisionProvider};
use luminars_core::color::{linear_rgb_to_lab, linear_to_srgb};
use luminars_core::{ImageInspection, LabStats, LinearImage, MaskBuffer, Result};

/// Built-in CPU heuristic vision provider.
///
/// Uses perceptual CIE Lab + YCbCr skin-locus probability followed by Guided Filter
/// edge snapping, plus Difference-of-Gaussians isolated blemish scoring inside skin.
/// Serves as an immediate out-of-the-box baseline before plugging in ONNX models
/// (BiSeNet + MediaPipe FaceMesh).
#[derive(Debug, Default, Clone)]
pub struct HeuristicVisionProvider;

impl VisionProvider for HeuristicVisionProvider {
    fn name(&self) -> &'static str {
        "heuristic-lab-ycbcr-v1"
    }

    fn analyze_proxy(&self, proxy: &LinearImage) -> Result<VisionAnalysis> {
        let w = proxy.width as usize;
        let h = proxy.height as usize;
        let mut raw_skin = Vec::with_capacity(w * h);

        for px in &proxy.pixels {
            let r = linear_to_srgb(px[0]);
            let g = linear_to_srgb(px[1]);
            let b = linear_to_srgb(px[2]);

            // Standard BT.601 YCbCr in [0, 255]
            let r255 = r * 255.0;
            let g255 = g * 255.0;
            let b255 = b * 255.0;
            let cb = 128.0 - 0.168_736 * r255 - 0.331_264 * g255 + 0.5 * b255;
            let cr = 128.0 + 0.5 * r255 - 0.418_688 * g255 - 0.081_312 * b255;

            // Smooth Gaussian probability over empirical human skin chroma range
            // (covers light to deep skin tones via Cr/Cb locus + Lab a*/b* warm check)
            let cb_dist = ((cb - 103.0) / 22.0).powi(2);
            let cr_dist = ((cr - 153.0) / 20.0).powi(2);
            let ycbcr_prob = (-0.5 * (cb_dist + cr_dist)).exp();

            let lab = linear_rgb_to_lab([px[0], px[1], px[2]]);
            let l_ok = smoothstep(15.0, 28.0, lab[0]) * (1.0 - smoothstep(88.0, 96.0, lab[0]));
            let warm_ok = smoothstep(2.0, 8.0, lab[1]) * smoothstep(2.0, 9.0, lab[2]);
            // Exclude lip / lipstick locus where redness a* dominates yellowness b*
            let lip_redness = smoothstep(13.5, 22.0, lab[1]) * smoothstep(0.0, 6.0, lab[1] - lab[2]);
            let not_lip = 1.0 - lip_redness;

            let prob = (ycbcr_prob * l_ok * warm_ok * not_lip).clamp(0.0, 1.0);
            raw_skin.push(prob);
        }

        let coarse_skin = MaskBuffer {
            width: proxy.width,
            height: proxy.height,
            data: raw_skin,
        };
        let guidance = proxy.to_luma_mask();
        let radius = ((proxy.short_edge() as f32 * 0.015).round() as usize).clamp(2, 16);
        let skin_mask = guided_filter(&guidance, &coarse_skin, radius, 2e-3)?;

        // Isolated blemish candidate detector inside skin using local luminance/redness dip
        let (blemish_mask, blemish_count) = detect_blemish_candidates(proxy, &skin_mask);

        Ok(VisionAnalysis {
            backend_name: self.name().to_string(),
            skin_mask,
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            hair_mask: None,
            blemish_mask: Some(blemish_mask),
            blemish_count,
            faces: Vec::new(),
            bodies: Vec::new(),
        })
    }
}

/// Detect isolated dark/reddish blemishes inside the skin mask using multi-criteria
/// filtering: green-channel DoG deficit + Lab `a*` local redness spike + skin-edge isolation.
pub(crate) fn detect_blemish_candidates(proxy: &LinearImage, skin_mask: &MaskBuffer) -> (MaskBuffer, usize) {
    let w = proxy.width as usize;
    let h = proxy.height as usize;

    // 1. Emphasize green channel (blemishes/acne absorb green light strongly due to hemoglobin)
    let green: Vec<f32> = proxy.pixels.iter().map(|p| linear_to_srgb(p[1])).collect();
    let blur_small = box_filter(&green, w, h, 1);
    let blur_large = box_filter(&green, w, h, 5);

    // 2. Local Lab a* (redness) spike to distinguish inflamed acne from neutral shading
    let lab_a: Vec<f32> = proxy
        .pixels
        .iter()
        .map(|p| linear_rgb_to_lab([p[0], p[1], p[2]])[1])
        .collect();
    let a_small = box_filter(&lab_a, w, h, 1);
    let a_large = box_filter(&lab_a, w, h, 5);

    // 3. Skin interior gate: avoid false positives along hair/eye/jawline boundary transitions
    let skin_eroded = box_filter(&skin_mask.data, w, h, 3);

    let mut mask = vec![0.0f32; w * h];
    for idx in 0..(w * h) {
        let skin = skin_mask.data[idx];
        let interior = smoothstep(0.55, 0.85, skin_eroded[idx]);
        if skin < 0.45 || interior <= 1e-3 {
            continue;
        }
        // Negative green-channel spike relative to local surround
        let deficit = (blur_large[idx] - blur_small[idx]).max(0.0);
        let green_score = smoothstep(0.035, 0.11, deficit);

        // Positive redness spike relative to local skin surround
        let red_spike = (a_small[idx] - a_large[idx]).max(0.0);
        let red_boost = 0.75 + 0.25 * smoothstep(1.2, 5.5, red_spike);

        let score = (green_score * red_boost * skin * interior).clamp(0.0, 1.0);
        mask[idx] = score;
    }

    // Count local maxima above threshold as distinct candidate blemishes
    let mut count = 0usize;
    let step = 4usize;
    for y in (step..h.saturating_sub(step)).step_by(step) {
        for x in (step..w.saturating_sub(step)).step_by(step) {
            let v = mask[y * w + x];
            if v > 0.55 {
                count += 1;
            }
        }
    }

    (
        MaskBuffer {
            width: proxy.width,
            height: proxy.height,
            data: mask,
        },
        count,
    )
}

/// Build the structured [`ImageInspection`] telemetry report for AI Agents.
pub fn build_inspection_report(
    source_path: &str,
    full_width: u32,
    full_height: u32,
    proxy: &LinearImage,
    analysis: &VisionAnalysis,
) -> ImageInspection {
    let total = proxy.pixels.len().max(1) as f64;
    let mut hi_clip = 0usize;
    let mut lo_clip = 0usize;

    let mut g_l_sum = 0.0f64;
    let mut g_l2_sum = 0.0f64;
    let mut g_a_sum = 0.0f64;
    let mut g_b_sum = 0.0f64;

    let mut s_weight = 0.0f64;
    let mut s_l_sum = 0.0f64;
    let mut s_l2_sum = 0.0f64;
    let mut s_a_sum = 0.0f64;
    let mut s_b_sum = 0.0f64;

    for (idx, px) in proxy.pixels.iter().enumerate() {
        let sr = linear_to_srgb(px[0]);
        let sg = linear_to_srgb(px[1]);
        let sb = linear_to_srgb(px[2]);

        if sr >= 0.99 || sg >= 0.99 || sb >= 0.99 {
            hi_clip += 1;
        }
        if sr <= 0.01 && sg <= 0.01 && sb <= 0.01 {
            lo_clip += 1;
        }

        let lab = linear_rgb_to_lab([px[0], px[1], px[2]]);
        let (l, a, b) = (lab[0] as f64, lab[1] as f64, lab[2] as f64);

        g_l_sum += l;
        g_l2_sum += l * l;
        g_a_sum += a;
        g_b_sum += b;

        let sw = analysis.skin_mask.data[idx] as f64;
        if sw > 0.35 {
            s_weight += sw;
            s_l_sum += l * sw;
            s_l2_sum += l * l * sw;
            s_a_sum += a * sw;
            s_b_sum += b * sw;
        }
    }

    let g_l_mean = g_l_sum / total;
    let g_l_std = (g_l2_sum / total - g_l_mean * g_l_mean).max(0.0).sqrt();
    let global_lab = LabStats {
        l_mean: round2(g_l_mean as f32),
        l_std: round2(g_l_std as f32),
        a_mean: round2((g_a_sum / total) as f32),
        b_mean: round2((g_b_sum / total) as f32),
    };

    let skin_coverage_ratio = (s_weight / total) as f32;
    let skin_lab = if s_weight > total * 0.005 {
        let sl = s_l_sum / s_weight;
        let sl_std = (s_l2_sum / s_weight - sl * sl).max(0.0).sqrt();
        Some(LabStats {
            l_mean: round2(sl as f32),
            l_std: round2(sl_std as f32),
            a_mean: round2((s_a_sum / s_weight) as f32),
            b_mean: round2((s_b_sum / s_weight) as f32),
        })
    } else {
        None
    };

    let highlight_clip_ratio = (hi_clip as f64 / total) as f32;
    let shadow_clip_ratio = (lo_clip as f64 / total) as f32;

    let mut diagnostics = Vec::new();
    if let Some(skin) = skin_lab {
        if skin.l_mean < 60.0 {
            let est_ev = ((68.0 - skin.l_mean) / 22.0).clamp(0.15, 1.5);
            diagnostics.push(format!(
                "Skin luminance L*={:.1} is underexposed (commercial portrait target ~65-74); consider color.exposure ≈ +{:.2} EV or skin_tone.luminance lift.",
                skin.l_mean, est_ev
            ));
        } else if skin.l_mean > 78.0 {
            diagnostics.push(format!(
                "Skin luminance L*={:.1} is bright/near-overexposed; consider reducing color.exposure or color.highlights.",
                skin.l_mean
            ));
        } else {
            diagnostics.push(format!(
                "Skin luminance L*={:.1} is well within commercial portrait target range (65-74).",
                skin.l_mean
            ));
        }

        if skin.b_mean > 22.0 {
            diagnostics.push(format!(
                "Skin b*={:.1} indicates noticeable yellow/warm cast; consider temp_offset -150..-350 or skin_tone.hue_shift -2..-6.",
                skin.b_mean
            ));
        } else if skin.b_mean < 8.0 {
            diagnostics.push(format!(
                "Skin b*={:.1} appears cool/pale; consider warming temp_offset +150..+300.",
                skin.b_mean
            ));
        }
    } else {
        diagnostics.push(
            "No dominant skin region detected by heuristic mask; treat as non-portrait or connect ONNX BiSeNet model."
                .to_string(),
        );
    }

    if highlight_clip_ratio > 0.03 {
        diagnostics.push(format!(
            "Highlight clipping at {:.1}% of frame; keep exposure increases conservative and pull color.highlights negative.",
            highlight_clip_ratio * 100.0
        ));
    }
    if shadow_clip_ratio > 0.08 {
        diagnostics.push(format!(
            "Deep shadows at {:.1}% of frame; consider lifting color.shadows +0.15..+0.35.",
            shadow_clip_ratio * 100.0
        ));
    }
    if analysis.blemish_count > 3 {
        diagnostics.push(format!(
            "Detected {} localized skin blemish candidates; consider enabling retouch.auto_blemish_removal and moderate frequency_separation.skin_evenness (0.35-0.55) with texture_preserve >= 0.80.",
            analysis.blemish_count
        ));
    }

    ImageInspection {
        source_path: source_path.to_string(),
        width: full_width,
        height: full_height,
        megapixels: round2((full_width as f32 * full_height as f32) / 1_000_000.0),
        highlight_clip_ratio: round4(highlight_clip_ratio),
        shadow_clip_ratio: round4(shadow_clip_ratio),
        global_lab,
        skin_coverage_ratio: round4(skin_coverage_ratio),
        skin_lab,
        blemish_candidate_count: analysis.blemish_count,
        faces: analysis.faces.clone(),
        bodies: analysis.bodies.clone(),
        vision_backend: analysis.backend_name.clone(),
        diagnostics,
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}
