//! Built-in zero-dependency heuristic vision provider and quantitative image telemetry builder.

use crate::mask_ops::{box_filter, guided_filter};
use crate::traits::{VisionAnalysis, VisionProvider};
use luminars_core::color::{linear_rgb_to_lab, linear_to_srgb};
use luminars_core::{ImageInspection, LabStats, LinearImage, MaskBuffer, Result};

/// Built-in CPU heuristic vision provider.
///
/// Uses perceptual CIE Lab + YCbCr skin-locus probability followed by Guided Filter
/// edge snapping, plus directional isolated blemish scoring inside skin.
/// Serves as an immediate out-of-the-box baseline before plugging in ONNX models
/// (BiSeNet + MediaPipe FaceMesh).
#[derive(Debug, Default, Clone)]
pub struct HeuristicVisionProvider;

impl VisionProvider for HeuristicVisionProvider {
    fn name(&self) -> &'static str {
        "heuristic-lab-ycbcr-v2"
    }

    fn analyze_proxy(&self, proxy: &LinearImage) -> Result<VisionAnalysis> {
        let w = proxy.width as usize;
        let h = proxy.height as usize;
        let mut lip_signal = Vec::with_capacity(w * h);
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

            // Strong red/magenta relative to yellow is common in lips.
            // Use a soft spatial gate so small red acne spots can still be repaired.
            let lip = smoothstep(13.0, 25.0, lab[1] - lab[2] * 0.85);
            lip_signal.push(lip);
            let prob = (ycbcr_prob * l_ok * warm_ok).clamp(0.0, 1.0);
            raw_skin.push(prob);
        }

        let radius = ((proxy.short_edge() as f32 * 0.015).round() as usize).clamp(2, 16);
        let lip_area = box_filter(&lip_signal, w, h, radius);
        for i in 0..raw_skin.len() {
            raw_skin[i] *=
                1.0 - smoothstep(0.08, 0.36, lip_area[i]) * (0.55 + 0.45 * lip_signal[i]);
        }
        let coarse_skin = MaskBuffer {
            width: proxy.width,
            height: proxy.height,
            data: raw_skin,
        };
        let guidance = proxy.to_luma_mask();
        let mut skin_mask = guided_filter(&guidance, &coarse_skin, radius, 2e-3)?;
        // A filter may reduce confidence, but never turn excluded eyes, lips or
        // deep shadows back into skin. Keep this invariant at both resolutions.
        for (sw, raw) in skin_mask.data.iter_mut().zip(&coarse_skin.data) {
            *sw = sw.min(*raw);
        }

        // Isolated blemish candidate detector inside skin using local luminance/redness dip
        let (blemish_mask, blemish_count) = detect_blemish_candidates(proxy, &skin_mask);

        Ok(VisionAnalysis {
            backend_name: self.name().to_string(),
            hair_mask: crate::hair::estimate_dark_hair(proxy, &skin_mask),
            skin_mask,
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            blemish_mask: Some(blemish_mask),
            blemish_count,
            faces: Vec::new(),
            bodies: Vec::new(),
        })
    }
}

/// Detect isolated dark/reddish spots inside the skin mask using a directional neighborhood test.
pub(crate) fn detect_blemish_candidates(
    proxy: &LinearImage,
    skin_mask: &MaskBuffer,
) -> (MaskBuffer, usize) {
    let w = proxy.width as usize;
    let h = proxy.height as usize;

    // Look for compact green deficits surrounded by *clean skin*. A line
    // (lash, wrinkle, lip seam) has a different directional profile from a spot.
    let green: Vec<_> = proxy.pixels.iter().map(|p| linear_to_srgb(p[1])).collect();
    let red: Vec<_> = proxy.pixels.iter().map(|p| linear_to_srgb(p[0])).collect();
    let g = box_filter(&green, w, h, 1);
    let r = box_filter(&red, w, h, 1);
    let radius = ((w.min(h) as f32 * 0.015).round() as usize).clamp(3, 10);
    let diagonal = (radius as f32 * 0.707).round() as usize;
    // A wider guard band keeps the rims of nostrils, mouth corners, lashes
    // and other extended features out of the sparse donor reconstruction.
    let excluded: Vec<_> = skin_mask
        .data
        .iter()
        .zip(&g)
        .map(|(&sw, &value)| 1.0 - smoothstep(0.2, 0.5, sw) * smoothstep(0.13, 0.23, value))
        .collect();
    let nearby = box_filter(&excluded, w, h, radius * 2);
    let mut mask = vec![0.0f32; w * h];
    let mut count = 0;
    for y in radius..h.saturating_sub(radius) {
        for x in radius..w.saturating_sub(radius) {
            let i = y * w + x;
            if skin_mask.data[i] < 0.25 || nearby[i] > 0.05 {
                continue;
            }
            let mut votes = 0;
            let mut clean = 0;
            let mut green_sum = 0.0;
            let mut red_sum = 0.0;
            for offset in [radius, radius * w, diagonal * (w + 1), diagonal * (w - 1)] {
                for j in [i - offset, i + offset] {
                    if skin_mask.data[j] > 0.42 {
                        clean += 1;
                        green_sum += g[j];
                        red_sum += r[j];
                        if g[j] > g[i] + 0.018 {
                            votes += 1;
                        }
                    }
                }
            }
            if clean < 6 || votes < 5 {
                continue;
            }
            let dip = green_sum / clean as f32 - g[i];
            let redness = r[i] - red_sum / clean as f32 + dip;
            let score = smoothstep(0.018, 0.105, dip + redness.max(0.0) * 0.65)
                * smoothstep(0.015, 0.05, dip)
                * (1.0 - smoothstep(0.23, 0.36, dip));
            mask[i] = score
                * smoothstep(0.25, 0.60, skin_mask.data[i])
                * (1.0 - smoothstep(0.005, 0.05, nearby[i]));
        }
    }
    // Feather the repair footprint and count local peaks, breaking ties by index.
    let feather = box_filter(&mask, w, h, (radius / 3).max(1));
    for (v, f) in mask.iter_mut().zip(feather) {
        *v = v.max((1.6 * f).min(1.0));
    }
    for y in radius..h.saturating_sub(radius) {
        for x in radius..w.saturating_sub(radius) {
            let i = y * w + x;
            let d = radius / 2;
            if mask[i] > 0.55
                && (y - d..=y + d).all(|yy| {
                    (x - d..=x + d).all(|xx| {
                        let j = yy * w + xx;
                        mask[j] < mask[i] || (mask[j] == mask[i] && j >= i)
                    })
                })
            {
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
        diagnostics.push(format!(
            "Skin L*={:.1} (std {:.1}). Preserve the subject's complexion. Check local contrast, dark features and highlights in portrait_quality before adding exposure.",
            skin.l_mean, skin.l_std
        ));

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
            "No dominant skin region detected. Check vision_backend and verify the portrait mask before retouching."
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
            "Detected {} localized skin blemish candidates; consider enabling retouch.auto_blemish_removal and start with frequency_separation.skin_evenness 0.2-0.4 and texture_preserve >= 0.8. Inspect the eyes, lips and nostrils before increasing smoothing.",
            analysis.blemish_count
        ));
    }

    let hair_coverage_ratio = analysis.hair_mask.as_ref().map(|mask| {
        round4((mask.data.iter().map(|&p| p as f64).sum::<f64>()
            / mask.data.len().max(1) as f64) as f32)
    });
    if hair_coverage_ratio.is_some() && analysis.backend_name.starts_with("heuristic") {
        diagnostics.push("Dark hair estimated from skin and crown position. Check edges in a preview or install the SegFormer face parser.".into());
    }

    ImageInspection {
        hair_coverage_ratio,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_ignores_deep_features_but_finds_isolated_spots() {
        let mut img = LinearImage::new(256, 192).unwrap();
        img.pixels.fill([0.42, 0.23, 0.15, 1.0]);
        for y in 80..83 {
            for x in 145..148 {
                img.pixels[y * 256 + x] = [0.35, 0.115, 0.084, 1.];
            }
        }
        for y in 76..86 {
            for x in 68..84 {
                img.pixels[y * 256 + x] = [0.008, 0.006, 0.005, 1.];
            }
        }
        let a = HeuristicVisionProvider.analyze_proxy(&img).unwrap();
        let spots = &a.blemish_mask.as_ref().unwrap().data;
        assert!(spots[81 * 256 + 146] > 0.55);
        assert!(a.skin_mask.data[81 * 256 + 76] < 0.01);
        for y in 74..88 {
            assert!(spots[y * 256 + 66..y * 256 + 86].iter().all(|s| *s < 0.01));
        }
    }
}
