//! 2D procedural & content-driven portrait makeup renderer (Lipstick, Blush, Eyeshadow).
//!
//! Operates in linear light / CIE Lab with strict feature-protection masks so:
//! - Lipstick respects lip boundaries and NEVER bleeds onto teeth;
//! - Blush anchors to cheeks inside protected skin without tinting eyes or background;
//! - Eyeshadow tints the upper-eyelid crescent while keeping sclera/iris 100% clean.

use luminars_core::color::{linear_luma, linear_to_srgb, srgb_to_linear};
use luminars_core::{FaceSummary, LinearImage, LipFinish, MakeupPipeline, MaskBuffer, Result};
use rayon::prelude::*;

/// Masks passed into the 2D makeup renderer (all at target image resolution).
pub struct MakeupMasks<'a> {
    pub skin: Option<&'a MaskBuffer>,
    pub eye: Option<&'a MaskBuffer>,
    pub teeth: Option<&'a MaskBuffer>,
    pub lip: Option<&'a MaskBuffer>,
}

/// Apply 2D makeup layers (eyeshadow → blush → lipstick) onto `src`.
pub fn apply_makeup_2d(
    src: &LinearImage,
    makeup: &MakeupPipeline,
    masks: &MakeupMasks<'_>,
    faces: &[&FaceSummary],
) -> Result<LinearImage> {
    if makeup.is_noop() {
        return Ok(src.clone());
    }

    let w = src.width;
    let h = src.height;
    let wf = w as f32;
    let hf = h as f32;

    let lip_target = [
        srgb_to_linear(makeup.lipstick.color_srgb[0]),
        srgb_to_linear(makeup.lipstick.color_srgb[1]),
        srgb_to_linear(makeup.lipstick.color_srgb[2]),
    ];
    let blush_target = [
        srgb_to_linear(makeup.blush.color_srgb[0]),
        srgb_to_linear(makeup.blush.color_srgb[1]),
        srgb_to_linear(makeup.blush.color_srgb[2]),
    ];
    let shadow_target = [
        srgb_to_linear(makeup.eyeshadow.color_srgb[0]),
        srgb_to_linear(makeup.eyeshadow.color_srgb[1]),
        srgb_to_linear(makeup.eyeshadow.color_srgb[2]),
    ];

    // Precompute cheek & upper-eyelid anchor coordinates for each target face
    struct MakeupFaceAnchors {
        fw: f32,
        fh: f32,
        cheek_left: [f32; 2],
        cheek_right: [f32; 2],
        lid_left: [f32; 2],
        lid_right: [f32; 2],
    }

    let anchors: Vec<MakeupFaceAnchors> = faces
        .iter()
        .map(|f| {
            let cx = f.bbox.x + f.bbox.width * 0.5;
            let fw = f.bbox.width.max(1e-4);
            let fh = f.bbox.height.max(1e-4);
            let y0 = f.bbox.y;

            let eye_l = find_anchor(f, "left_eye_center", [cx - fw * 0.20, y0 + fh * 0.38]);
            let eye_r = find_anchor(f, "right_eye_center", [cx + fw * 0.20, y0 + fh * 0.38]);
            let cheek_l = find_anchor(f, "cheek_left", [cx - fw * 0.28, y0 + fh * 0.56]);
            let cheek_r = find_anchor(f, "cheek_right", [cx + fw * 0.28, y0 + fh * 0.56]);

            // Shift blush slightly inward from outer cheek contour onto apple of cheek
            let apple_l = [cheek_l[0] + fw * 0.08, cheek_l[1] + fh * 0.03];
            let apple_r = [cheek_r[0] - fw * 0.08, cheek_r[1] + fh * 0.03];

            // Upper eyelid sits slightly above and outward from eye center
            let lid_l = [eye_l[0] - fw * 0.02, eye_l[1] - fh * 0.045];
            let lid_r = [eye_r[0] + fw * 0.02, eye_r[1] - fh * 0.045];

            MakeupFaceAnchors {
                fw,
                fh,
                cheek_left: apple_l,
                cheek_right: apple_r,
                lid_left: lid_l,
                lid_right: lid_r,
            }
        })
        .collect();

    let do_eyeshadow = makeup.eyeshadow.enabled && makeup.eyeshadow.opacity > 1e-4 && !anchors.is_empty();
    let do_blush = makeup.blush.enabled && makeup.blush.opacity > 1e-4 && !anchors.is_empty();
    let do_lipstick = makeup.lipstick.enabled && makeup.lipstick.opacity > 1e-4 && masks.lip.is_some();

    let pixels: Vec<[f32; 4]> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let v = (y as f32 + 0.5) / hf;
            let anchors_ref = &anchors;
            (0..w).map(move |x| {
                let idx = (y * w + x) as usize;
                let u = (x as f32 + 0.5) / wf;
                let orig = src.pixels[idx];
                let mut r = orig[0];
                let mut g = orig[1];
                let mut b = orig[2];

                let skin_w = masks.skin.map(|m| m.data[idx]).unwrap_or(1.0);
                let eye_w = masks.eye.map(|m| m.data[idx]).unwrap_or(0.0);
                let teeth_w = masks.teeth.map(|m| m.data[idx]).unwrap_or(0.0);

                // 1. Eyeshadow (upper eyelid crescent, strictly excludes eye sclera/iris)
                if do_eyeshadow {
                    let mut lid_alpha = 0.0f32;
                    for fa in anchors_ref {
                        let rx = fa.fw * 0.13;
                        let ry = fa.fh * 0.055;
                        for lid in [fa.lid_left, fa.lid_right] {
                            let dx = (u - lid[0]) / rx;
                            let dy = (v - lid[1]) / ry;
                            let d2 = dx * dx + dy * dy;
                            if d2 < 4.5 {
                                lid_alpha = lid_alpha.max((-0.5 * d2).exp());
                            }
                        }
                    }
                    let eff = lid_alpha * (1.0 - eye_w).clamp(0.0, 1.0) * makeup.eyeshadow.opacity;
                    if eff > 1e-4 {
                        // Soft multiply/tint blend preserves eyelid crease shading
                        let mul_r = r * (0.35 + 0.65 * shadow_target[0] * 2.2);
                        let mul_g = g * (0.35 + 0.65 * shadow_target[1] * 2.2);
                        let mul_b = b * (0.35 + 0.65 * shadow_target[2] * 2.2);
                        r = r + (mul_r.min(r) * 0.6 + shadow_target[0] * 0.4 - r) * eff * 0.65;
                        g = g + (mul_g.min(g) * 0.6 + shadow_target[1] * 0.4 - g) * eff * 0.65;
                        b = b + (mul_b.min(b) * 0.6 + shadow_target[2] * 0.4 - b) * eff * 0.65;
                    }
                }

                // 2. Blush (soft dual-cheek Gaussian, restricted to protected skin mask)
                if do_blush && skin_w > 1e-3 {
                    let mut cheek_alpha = 0.0f32;
                    let spread = makeup.blush.spread;
                    for fa in anchors_ref {
                        let rx = fa.fw * 0.17 * spread;
                        let ry = fa.fh * 0.13 * spread;
                        for ch in [fa.cheek_left, fa.cheek_right] {
                            let dx = (u - ch[0]) / rx;
                            let dy = (v - ch[1]) / ry;
                            let d2 = dx * dx + dy * dy;
                            if d2 < 4.5 {
                                cheek_alpha = cheek_alpha.max((-0.5 * d2).exp());
                            }
                        }
                    }
                    let eff = cheek_alpha * skin_w * (1.0 - eye_w).clamp(0.0, 1.0) * makeup.blush.opacity;
                    if eff > 1e-4 {
                        // Luminance-preserving tint so cheek texture and 3D shading stay natural
                        let y_src = linear_luma([r, g, b]).max(1e-4);
                        let y_tgt = linear_luma(blush_target).max(1e-4);
                        let scale = (y_src / y_tgt).clamp(0.4, 1.6);
                        let tr = blush_target[0] * scale;
                        let tg = blush_target[1] * scale;
                        let tb = blush_target[2] * scale;
                        let blend = eff * 0.55;
                        r = (r + (tr - r) * blend).max(0.0);
                        g = (g + (tg - g) * blend).max(0.0);
                        b = (b + (tb - b) * blend).max(0.0);
                    }
                }

                // 3. Lipstick (teeth-protected, with Matte/Satin/Creamy/Glossy finish modeling)
                if do_lipstick
                    && let Some(lm) = masks.lip
                {
                    let lw = lm.data[idx] * (1.0 - teeth_w).clamp(0.0, 1.0);
                    let eff = lw * makeup.lipstick.opacity;
                    if eff > 1e-4 {
                        let y_src = linear_luma([r, g, b]);
                        let y_tgt = linear_luma(lip_target).max(1e-4);

                        // Preserve natural lip shading & crease depth by modulating target color with relative luma
                        let shade = (0.35 + 0.65 * (y_src / y_tgt).clamp(0.25, 1.85)).clamp(0.25, 1.6);
                        let mut lr = lip_target[0] * shade;
                        let mut lg = lip_target[1] * shade;
                        let mut lb = lip_target[2] * shade;

                        // Surface finish specular modeling
                        let spec_gate = smoothstep(0.22, 0.55, linear_to_srgb(y_src));
                        match makeup.lipstick.finish {
                            LipFinish::Matte => {
                                // Dampen specular highlights for velvet matte look
                                let damp = 1.0 - 0.22 * spec_gate;
                                lr *= damp;
                                lg *= damp;
                                lb *= damp;
                            }
                            LipFinish::Satin => {
                                let lift = 1.0 + 0.12 * spec_gate;
                                lr *= lift;
                                lg *= lift;
                                lb *= lift;
                            }
                            LipFinish::Creamy => {
                                let lift = 1.0 + 0.18 * spec_gate;
                                lr *= lift;
                                lg *= lift;
                                lb *= lift;
                            }
                            LipFinish::Glossy => {
                                // Add crisp neutral specular sheen on bright lip ridges
                                let sheen = 0.28 * spec_gate * eff;
                                lr += sheen;
                                lg += sheen;
                                lb += sheen;
                            }
                        }

                        r = (r + (lr - r) * eff).max(0.0);
                        g = (g + (lg - g) * eff).max(0.0);
                        b = (b + (lb - b) * eff).max(0.0);
                    }
                }

                [r, g, b, orig[3]]
            })
        })
        .collect();

    LinearImage::from_pixels(w, h, pixels)
}

#[inline]
fn find_anchor(face: &FaceSummary, name: &str, fallback: [f32; 2]) -> [f32; 2] {
    face.anchors
        .iter()
        .find(|a| a.name == name)
        .map(|a| [a.position.x, a.position.y])
        .unwrap_or(fallback)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use luminars_core::NormalizedRect;

    #[test]
    fn lipstick_tints_lips_protects_teeth_and_differentiates_glossy_vs_matte() {
        let w = 32u32;
        let h = 32u32;
        let mut img = LinearImage::new(w, h).unwrap();
        let mut lip_mask = MaskBuffer::filled(w, h, 0.0).unwrap();
        let mut teeth_mask = MaskBuffer::filled(w, h, 0.0).unwrap();

        for p in &mut img.pixels {
            *p = [0.32, 0.24, 0.20, 1.0];
        }
        // Lip area (10..22, 16..24), teeth overlap (14..18, 18..22)
        for y in 16..24 {
            for x in 10..22 {
                let idx = (y * w + x) as usize;
                lip_mask.data[idx] = 1.0;
                // Add a bright ridge pixel at (12, 18) to test Glossy vs Matte finish
                if x == 12 && y == 18 {
                    img.pixels[idx] = [0.55, 0.45, 0.40, 1.0];
                }
            }
        }
        for y in 18..22 {
            for x in 14..18 {
                let idx = (y * w + x) as usize;
                teeth_mask.data[idx] = 1.0;
                img.pixels[idx] = [0.55, 0.54, 0.50, 1.0];
            }
        }

        let masks = MakeupMasks {
            skin: None,
            eye: None,
            teeth: Some(&teeth_mask),
            lip: Some(&lip_mask),
        };

        let mut matte_mk = MakeupPipeline::default();
        matte_mk.lipstick.enabled = true;
        matte_mk.lipstick.opacity = 0.8;
        matte_mk.lipstick.color_srgb = [0.78, 0.14, 0.18];
        matte_mk.lipstick.finish = LipFinish::Matte;

        let mut glossy_mk = matte_mk.clone();
        glossy_mk.lipstick.finish = LipFinish::Glossy;

        let out_matte = apply_makeup_2d(&img, &matte_mk, &masks, &[]).unwrap();
        let out_glossy = apply_makeup_2d(&img, &glossy_mk, &masks, &[]).unwrap();

        // Lip pixel (11, 20) should shift strongly redder (R/G ratio increases)
        let lip_px = out_matte.pixels[20 * 32 + 11];
        assert!(lip_px[0] > lip_px[1] * 2.0, "lipstick should tint lip red, got {lip_px:?}");

        // Teeth pixel (16, 20) inside overlap must remain completely untouched
        let tooth_orig = img.pixels[20 * 32 + 16];
        let tooth_out = out_matte.pixels[20 * 32 + 16];
        assert!(
            (tooth_out[0] - tooth_orig[0]).abs() < 1e-4 && (tooth_out[1] - tooth_orig[1]).abs() < 1e-4,
            "teeth must be protected from lipstick: before={tooth_orig:?} after={tooth_out:?}"
        );

        // Specular ridge pixel (12, 18) must be brighter under Glossy than Matte
        let y_matte = linear_luma([
            out_matte.pixels[18 * 32 + 12][0],
            out_matte.pixels[18 * 32 + 12][1],
            out_matte.pixels[18 * 32 + 12][2],
        ]);
        let y_glossy = linear_luma([
            out_glossy.pixels[18 * 32 + 12][0],
            out_glossy.pixels[18 * 32 + 12][1],
            out_glossy.pixels[18 * 32 + 12][2],
        ]);
        assert!(
            y_glossy > y_matte + 0.05,
            "Glossy finish should have higher specular luma than Matte: glossy={y_glossy} matte={y_matte}"
        );
    }

    #[test]
    fn blush_and_eyeshadow_respect_skin_and_eye_protection() {
        let w = 64u32;
        let h = 64u32;
        let mut img = LinearImage::new(w, h).unwrap();
        for p in &mut img.pixels {
            *p = [0.35, 0.28, 0.22, 1.0];
        }
        let skin = MaskBuffer::filled(w, h, 1.0).unwrap();
        let mut eye = MaskBuffer::filled(w, h, 0.0).unwrap();
        // Left eye center ~ (0.38, 0.42) -> pixel ~(24, 27)
        for y in 25..29 {
            for x in 22..27 {
                eye.data[(y * w + x) as usize] = 1.0;
            }
        }
        let face = FaceSummary {
            index: 0,
            confidence: 0.99,
            bbox: NormalizedRect {
                x: 0.25,
                y: 0.20,
                width: 0.50,
                height: 0.55,
            },
            area_ratio: 0.275,
            pose_deg: Some([0.0, 0.0, 0.0]),
            anchors: Vec::new(),
        };

        let mut mk = MakeupPipeline::default();
        mk.blush.enabled = true;
        mk.blush.opacity = 0.8;
        mk.blush.color_srgb = [0.92, 0.32, 0.32];
        mk.eyeshadow.enabled = true;
        mk.eyeshadow.opacity = 0.8;
        mk.eyeshadow.color_srgb = [0.25, 0.14, 0.12];

        let out = apply_makeup_2d(
            &img,
            &mk,
            &MakeupMasks {
                skin: Some(&skin),
                eye: Some(&eye),
                teeth: None,
                lip: None,
            },
            &[&face],
        )
        .unwrap();

        // Eye pixel (24, 27) must remain untouched (protected from eyeshadow & blush)
        let eye_orig = img.pixels[27 * 64 + 24];
        let eye_out = out.pixels[27 * 64 + 24];
        assert!(
            (eye_out[0] - eye_orig[0]).abs() < 1e-4,
            "eye sclera/iris must be protected: before={eye_orig:?} after={eye_out:?}"
        );

        // Cheek pixel around (25, 34) should pick up warmer blush red
        let cheek_out = out.pixels[34 * 64 + 25];
        assert!(
            cheek_out[0] > img.pixels[34 * 64 + 25][0] + 0.02,
            "blush should warm cheek R channel, got {cheek_out:?}"
        );
    }
}
