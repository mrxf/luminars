//! Matched portrait measurements for iterative CLI / MCP edits.
//! Use the original mask throughout. Re-segmenting the brightened image would
//! change the population and can hide both washout and lost shadow detail.
use luminars_core::{LinearImage, Recipe, color::linear_rgb_to_lab};
use luminars_render::ResolvedGeometry;
use luminars_vision::{VisionAnalysis, box_filter};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PortraitQuality {
    pub skin_samples: usize,
    pub dark_samples: usize,
    pub skin_l_before: f32,
    pub skin_l_after: f32,
    pub skin_p95_after: f32,
    /// RMS local L* residual around the skin and its internal edges.
    pub local_contrast_before: f32,
    pub local_contrast_after: f32,
    /// Dark structures surrounded by skin, not a claim of anatomical detection.
    pub dark_feature_lift: Option<f32>,
    pub warnings: Vec<String>,
}

fn lightness(px: [f32; 4]) -> f32 {
    linear_rgb_to_lab([px[0], px[1], px[2]])[0]
}

fn rounded(n: f32) -> f32 {
    (n * 100.).round() / 100.
}

pub(crate) fn assess_portrait(
    src: &LinearImage,
    dst: &LinearImage,
    analysis: &VisionAnalysis,
    recipe: &Recipe,
) -> Option<PortraitQuality> {
    if !recipe.liquify.is_noop() && !analysis.faces.is_empty() {
        return None;
    }
    let geo = ResolvedGeometry::from_recipe(src.width, src.height, &recipe.geometry);
    let aspect = if geo.rot_quadrants % 2 == 1 {
        src.height as f32 / src.width as f32
    } else {
        src.width as f32 / src.height as f32
    };
    let scale = (512.0 / dst.long_edge() as f32).min(1.0);
    let w = (dst.width as f32 * scale).round() as usize;
    let h = (dst.height as f32 * scale).round() as usize;
    if w.min(h) < 12 {
        return None;
    }
    let mask = &analysis.skin_mask;
    let mut skin = Vec::with_capacity(w * h);
    let mut before = Vec::with_capacity(w * h);
    let mut after = Vec::with_capacity(w * h);
    for j in 0..h {
        for i in 0..w {
            let u = (i as f32 + 0.5) / w as f32;
            let v = (j as f32 + 0.5) / h as f32;
            let (x, y) = geo.source_uv(u, v, aspect);
            skin.push(
                mask.sample_bilinear(x * mask.width as f32 - 0.5, y * mask.height as f32 - 0.5),
            );
            before.push(lightness(src.sample_bilinear(
                x * src.width as f32 - 0.5,
                y * src.height as f32 - 0.5,
            )));
            after.push(lightness(dst.sample_bilinear(
                u * dst.width as f32 - 0.5,
                v * dst.height as f32 - 0.5,
            )));
        }
    }
    let radius = (w.min(h) / 30).max(3);
    let area = box_filter(&skin, w, h, radius);
    let old_mean = box_filter(&before, w, h, radius);
    let new_mean = box_filter(&after, w, h, radius);
    let mut skin_l = Vec::new();
    let (mut sum_before, mut sum_after) = (0., 0.);
    let (mut contrast_before, mut contrast_after) = (0., 0.);
    let (mut dark_sum, mut dark_samples, mut count) = (0., 0, 0);
    for i in 0..w * h {
        if area[i] < 0.4 {
            continue;
        }
        if skin[i] > 0.5 {
            sum_before += before[i];
            sum_after += after[i];
            skin_l.push(after[i]);
        }
        let residual = before[i] - old_mean[i];
        if before[i] < 32.0 && residual < -10.0 {
            dark_sum += after[i] - before[i];
            dark_samples += 1;
        }
        contrast_before += residual * residual;
        contrast_after += (after[i] - new_mean[i]).powi(2);
        count += 1;
    }
    let n = skin_l.len();
    if n < (w * h / 200).max(32) {
        return None;
    }
    let p95 = *skin_l
        .select_nth_unstable_by(n * 95 / 100, f32::total_cmp)
        .1;
    let dark = (dark_samples >= 12).then(|| rounded(dark_sum / dark_samples as f32));
    let local_before = (contrast_before / count as f32).sqrt();
    let local_after = (contrast_after / count as f32).sqrt();
    let mut warnings = Vec::new();
    if dark.is_some_and(|d| d > 4.0) {
        warnings.push(
            "Dark facial structures lifted by more than 4 L*. Check eyes, brows and nostrils."
                .into(),
        );
    }
    if local_before > 1.0 && local_after < local_before * 0.80 {
        warnings.push(
            "Local contrast dropped over 20%. Reduce smoothing and review at full size.".into(),
        );
    }
    if (sum_after - sum_before) / n as f32 > 7.0 || p95 > 92.0 {
        warnings.push("Check skin highlights and stacked exposure / HSL lifts.".into());
    }
    Some(PortraitQuality {
        skin_samples: n,
        dark_samples,
        skin_l_before: rounded(sum_before / n as f32),
        skin_l_after: rounded(sum_after / n as f32),
        skin_p95_after: rounded(p95),
        local_contrast_before: rounded(local_before),
        local_contrast_after: rounded(local_after),
        dark_feature_lift: dark,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use luminars_core::{MaskBuffer, NormalizedRect};
    #[test]
    fn quality_tracks_crop_and_reports_dark_feature_washout() {
        let mut src = LinearImage::new(128, 96).unwrap();
        for (i, p) in src.pixels.iter_mut().enumerate() {
            let y = if i % 128 < 32 {
                0.65
            } else if i % 128 == 72 {
                0.005
            } else {
                0.22
            };
            *p = [y, y, y, 1.];
        }
        let a = VisionAnalysis {
            hair_mask: None,
            backend_name: "test".into(),
            skin_mask: MaskBuffer::filled(128, 96, 1.).unwrap(),
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: vec![],
            bodies: vec![],
        };
        let mut r = Recipe::default();
        r.geometry.crop = Some(NormalizedRect {
            x: 0.25,
            y: 0.,
            width: 0.75,
            height: 1.,
        });
        r.geometry.flip_horizontal = true;
        let mut dst = luminars_render::cpu::apply_geometry(&src, &r.geometry).unwrap();
        let q = assess_portrait(&src, &dst, &a, &r).unwrap();
        assert!(q.warnings.is_empty());
        assert_eq!(q.dark_feature_lift, Some(0.));
        assert_eq!(q.skin_l_before, q.skin_l_after);
        dst.pixels.fill([0.22, 0.22, 0.22, 1.]);
        let q = assess_portrait(&src, &dst, &a, &r).unwrap();
        assert!(q.dark_feature_lift.unwrap() > 25.);
        assert!(q.local_contrast_after < 0.1);
        assert!(q.warnings.len() >= 2);
    }
}
