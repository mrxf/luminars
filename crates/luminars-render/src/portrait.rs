//! Shared, deterministic source-space preparation for CPU and GPU portrait passes.
use luminars_core::{BlemishRemovalConfig, LinearImage, MaskBuffer, Result};
use luminars_vision::{box_filter, guided_filter};
use rayon::prelude::*;
use std::borrow::Cow;

fn ramp(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Dual skin masks derived in a single guided-filter pass:
/// - `skin`: excludes dark features and bright specular highlights (healing, skin color, smoothing).
/// - `lit`: excludes dark features while preserving lit skin planes (dewy luster / anti-shine).
pub(crate) struct ProtectedSkinMasks {
    pub skin: MaskBuffer,
    pub lit: MaskBuffer,
}

/// Refine without growing the mask into excluded features. Relative luminance
/// protects dark structures on a variety of complexions and under uneven light.
pub(crate) fn protected_skin_masks(
    src: &LinearImage,
    coarse: &MaskBuffer,
    radius: usize,
) -> Result<ProtectedSkinMasks> {
    let y = src.to_luma_mask();
    let local = box_filter(&y.data, src.width as usize, src.height as usize, radius);
    let refined = guided_filter(&y, coarse, radius, 2e-3)?;
    let n = refined.data.len();
    let mut skin_data = vec![0.0f32; n];
    let mut lit_data = vec![0.0f32; n];
    if n >= 16_384 {
        skin_data
            .par_iter_mut()
            .zip(lit_data.par_iter_mut())
            .enumerate()
            .for_each(|(i, (skin_out, lit_out))| {
                let value = y.data[i];
                let ratio = value / local[i].max(1e-5);
                let dark_guard = ramp(0.012, 0.047, value) * ramp(0.15, 0.46, ratio);
                let hi_guard = 1.0 - ramp(0.65, 0.90, value);
                let base = refined.data[i].min(coarse.data[i]) * dark_guard;
                *lit_out = base;
                *skin_out = base * hi_guard;
            });
    } else {
        for i in 0..n {
            let value = y.data[i];
            let ratio = value / local[i].max(1e-5);
            let dark_guard = ramp(0.012, 0.047, value) * ramp(0.15, 0.46, ratio);
            let hi_guard = 1.0 - ramp(0.65, 0.90, value);
            let base = refined.data[i].min(coarse.data[i]) * dark_guard;
            lit_data[i] = base;
            skin_data[i] = base * hi_guard;
        }
    }
    Ok(ProtectedSkinMasks {
        skin: MaskBuffer {
            width: refined.width,
            height: refined.height,
            data: skin_data,
        },
        lit: MaskBuffer {
            width: refined.width,
            height: refined.height,
            data: lit_data,
        },
    })
}

/// Sparse inpainting from opposing clean skin samples. Pairing cancels the
/// first-order shading gradient. Reject sharp transitions, missing donors and
/// unreliable masks rather than copying across a facial boundary. Read only
/// from the original pixels so traversal order and tile boundaries cannot feed
/// previously healed samples back into the reconstruction.
pub(crate) fn heal_spots<'a>(
    src: &'a LinearImage,
    skin: Option<&MaskBuffer>,
    spots: Option<&MaskBuffer>,
    cfg: &BlemishRemovalConfig,
    radius: usize,
) -> Cow<'a, LinearImage> {
    let mut result = Cow::Borrowed(src);
    let (Some(skin), Some(spots)) = (skin, spots) else {
        return result;
    };
    if !cfg.enabled || cfg.strength <= 0.0 || cfg.threshold >= 1.0 {
        return result;
    }
    let w = src.width as usize;
    let h = src.height as usize;
    let d = (radius as f32 * 0.707).round() as usize;
    for y in radius..h.saturating_sub(radius) {
        for x in radius..w.saturating_sub(radius) {
            let i = y * w + x;
            let score = spots.data[i];
            if score <= cfg.threshold || skin.data[i] <= 0.15 {
                continue;
            }
            let p = src.pixels[i];
            let mut sum = [0.0; 3];
            let mut weight = 0.0;

            for step in [
                radius,
                w * radius,
                d * (w + 1),
                d * (w - 1),
                radius + w * (radius / 2),
                w * radius + radius / 2,
                w * radius - radius / 2,
                w * (radius / 2) - radius,
            ] {
                let a = i - step;
                let b = i + step;
                let confidence = skin.data[a].min(skin.data[b]);
                if confidence <= 0.25 {
                    continue;
                }
                let u = src.pixels[a];
                let v = src.pixels[b];
                let delta = (u[1] - v[1]).abs() / (u[1] + v[1] + 0.03);
                let wt = ramp(0.25, 0.65, confidence)
                    * (1.0 - ramp(0.05, 0.45, spots.data[a].max(spots.data[b])))
                    * (1.0 - ramp(0.12, 0.32, delta))
                    / (1.0 + 32.0 * delta * delta);
                for c in 0..3 {
                    sum[c] += wt * 0.5 * (u[c] + v[c]);
                }
                weight += wt;
            }
            if weight <= 0.25 {
                continue;
            }
            let donor = sum.map(|v| v / weight);
            let ratio = p[1] / donor[1].max(1e-5);
            let blend = cfg.strength
                * ramp(cfg.threshold, (cfg.threshold + 0.42).min(1.0), score)
                * ramp(0.25, 2.25, weight)
                * ramp(0.15, 0.5, skin.data[i])
                * ramp(0.08, 0.28, ratio)
                * (1.0 - ramp(0.90, 1.06, ratio));
            if blend <= 0.0 {
                continue;
            }
            let out = &mut result.to_mut().pixels[i];
            for c in 0..3 {
                out[c] = p[c] + blend * (donor[c] - p[c]);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuBackend, RenderBackend, RenderInput, RenderOptions};
    use luminars_core::{Recipe, color::linear_luma};
    use luminars_vision::VisionAnalysis;

    fn scene() -> (LinearImage, VisionAnalysis) {
        let mut img = LinearImage::new(128, 96).unwrap();
        for (i, p) in img.pixels.iter_mut().enumerate() {
            let shade = 0.07 * (i % 128) as f32 / 128.;
            *p = [0.42 + shade, 0.22 + shade, 0.16 + shade, 1.];
        }
        let mut spots = MaskBuffer::filled(128, 96, 0.).unwrap();
        for row in 44..50 {
            for x in 62..67 {
                let i = row * 128 + x;
                img.pixels[i] = [0.31, 0.11, 0.08, 1.];
                spots.data[i] = 1.;
            }
        }
        let a = VisionAnalysis {
            hair_mask: None,
            backend_name: "test".into(),
            skin_mask: MaskBuffer::filled(128, 96, 1.).unwrap(),
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            blemish_mask: Some(spots),
            blemish_count: 1,
            faces: Vec::new(),
            bodies: Vec::new(),
        };
        (img, a)
    }

    fn render(img: &LinearImage, analysis: &VisionAnalysis, r: &Recipe, tile: u32) -> LinearImage {
        CpuBackend
            .render(&RenderInput {
                image: img,
                analysis: Some(analysis),
                recipe: r,
                lut: None,
                options: RenderOptions {
                    max_tile_size: tile,
                },
            })
            .unwrap()
    }

    #[test]
    fn heals_from_skin_without_smoothing_unmarked_pixels() {
        let (img, mut a) = scene();
        let mut r = Recipe::default();
        r.retouch.auto_blemish_removal.enabled = true;
        let out = render(&img, &a, &r, 2048);
        let i = 47 * 128 + 64;
        assert!(out.pixels[i][1] > 0.20);
        for (j, p) in img.pixels.iter().enumerate() {
            if a.blemish_mask.as_ref().unwrap().data[j] == 0. {
                assert!((p[1] - out.pixels[j][1]).abs() < 1e-5);
            }
        }
        a.skin_mask.data.fill(0.);
        a.skin_mask.data[i] = 1.;
        let out = render(&img, &a, &r, 2048);
        assert!((out.pixels[i][1] - img.pixels[i][1]).abs() < 1e-5);
    }

    #[test]
    fn strong_smoothing_cannot_fill_dark_features_or_change_base_shading() {
        let (mut img, mut a) = scene();
        let eye = 24 * 128 + 41;
        let lip = 72 * 128 + 60;
        img.pixels[eye] = [0.008, 0.006, 0.005, 1.];
        img.pixels[lip] = [0.33, 0.08, 0.10, 1.];
        a.skin_mask.data[lip] = 0.;
        let mut r = Recipe::default();
        let fs = &mut r.retouch.frequency_separation;
        fs.skin_evenness = 1.;
        fs.texture_preserve = 1.;
        fs.radius_ratio = 0.05;
        let out = render(&img, &a, &r, 2048);
        let luma = |p: [f32; 4]| linear_luma([p[0], p[1], p[2]]);
        for (p, q) in img.pixels.iter().zip(&out.pixels) {
            assert!((luma(*p) - luma(*q)).abs() < 1e-5);
        }
        r.retouch.frequency_separation.texture_preserve = 0.;
        r.color.skin_tone.luminance = 0.25;
        let out = render(&img, &a, &r, 2048);
        for i in [eye, lip] {
            for c in 0..3 {
                assert!((out.pixels[i][c] - img.pixels[i][c]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn healing_and_frequency_separation_are_continuous_across_tiles() {
        let (img, a) = scene();
        let mut r = Recipe::default();
        r.retouch.auto_blemish_removal.enabled = true;
        r.retouch.frequency_separation.skin_evenness = 0.84;
        r.retouch.frequency_separation.texture_preserve = 0.48;
        r.retouch.frequency_separation.radius_ratio = 0.02;
        let tiled = render(&img, &a, &r, 64);
        let whole = render(&img, &a, &r, 2048);
        for y in 20..76 {
            for x in 40..88 {
                let i = y * 128 + x;
                for c in 0..3 {
                    assert!((tiled.pixels[i][c] - whole.pixels[i][c]).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn skin_finish_softens_midtones_and_adds_creamy_glow_while_protecting_features() {
        let (mut img, mut a) = scene();
        let eye = 24 * 128 + 41;
        let lip = 72 * 128 + 60;
        img.pixels[eye] = [0.008, 0.006, 0.005, 1.];
        img.pixels[lip] = [0.33, 0.08, 0.10, 1.];
        a.skin_mask.data[lip] = 0.;

        // Add a soft mid-frequency dark patch inside skin (e.g. uneven shading)
        for row in 32..42 {
            for x in 20..30 {
                img.pixels[row * 128 + x] = [0.34, 0.17, 0.12, 1.];
            }
        }

        let mut r = Recipe::default();
        r.retouch.skin_finish.mid_tone_smooth = 0.8;
        r.retouch.skin_finish.creamy_glow = 0.6;
        r.retouch.skin_finish.dewy_luster = 0.5;
        let out = render(&img, &a, &r, 2048);

        let luma = |p: [f32; 4]| linear_luma([p[0], p[1], p[2]]);
        let patch_idx = 37 * 128 + 25;
        let clean_idx = 50 * 128 + 90;
        // Mid-tone shadow patch is lifted smoothly toward surrounding skin
        assert!(luma(out.pixels[patch_idx]) > luma(img.pixels[patch_idx]) + 0.01);
        // Creamy glow softly elevates skin luminosity without clipping
        assert!(luma(out.pixels[clean_idx]) > luma(img.pixels[clean_idx]) + 0.005);
        assert!(out.pixels[clean_idx][0] <= 1.0);

        // Dark eye and excluded lip remain untouched
        for i in [eye, lip] {
            for c in 0..3 {
                assert!(
                    (out.pixels[i][c] - img.pixels[i][c]).abs() < 1e-5,
                    "feature pixel {i} channel {c} changed: {} -> {}",
                    img.pixels[i][c],
                    out.pixels[i][c]
                );
            }
        }
    }

    #[test]
    fn dewy_luster_boosts_highlights_and_negative_suppresses_oily_shine() {
        let (mut img, a) = scene();
        // Place a bright specular highlight patch on skin
        for row in 40..50 {
            for x in 55..65 {
                img.pixels[row * 128 + x] = [0.76, 0.66, 0.60, 1.];
            }
        }
        let hi_idx = 45 * 128 + 60;
        let luma = |p: [f32; 4]| linear_luma([p[0], p[1], p[2]]);

        let mut dewy = Recipe::default();
        dewy.retouch.skin_finish.dewy_luster = 0.85;
        let dewy_out = render(&img, &a, &dewy, 2048);
        assert!(luma(dewy_out.pixels[hi_idx]) > luma(img.pixels[hi_idx]) + 0.01);
        assert!(dewy_out.pixels[hi_idx][0] <= 1.0);

        let mut matte = Recipe::default();
        matte.retouch.skin_finish.dewy_luster = -0.85;
        let matte_out = render(&img, &a, &matte, 2048);
        assert!(luma(matte_out.pixels[hi_idx]) < luma(img.pixels[hi_idx]) - 0.02);
    }

    #[test]
    fn skin_finish_is_continuous_across_tiles() {
        let (mut img, a) = scene();
        for row in 42..54 {
            for x in 58..70 {
                img.pixels[row * 128 + x] = [0.72, 0.58, 0.50, 1.];
            }
        }
        for luster in [0.65, -0.65] {
            let mut r = Recipe::default();
            r.retouch.frequency_separation.radius_ratio = 0.02;
            r.retouch.skin_finish.mid_tone_smooth = 0.7;
            r.retouch.skin_finish.creamy_glow = 0.55;
            r.retouch.skin_finish.dewy_luster = luster;
            let tiled = render(&img, &a, &r, 64);
            let whole = render(&img, &a, &r, 2048);
            for y in 20..76 {
                for x in 40..88 {
                    let i = y * 128 + x;
                    for c in 0..3 {
                        assert!(
                            (tiled.pixels[i][c] - whole.pixels[i][c]).abs() < 1e-4,
                            "tile mismatch at ({x},{y}) ch {c} luster={luster}: {} vs {}",
                            tiled.pixels[i][c],
                            whole.pixels[i][c]
                        );
                    }
                }
            }
        }
    }
}
