//! First-class neutral-gray Dodge & Burn exposure-delta field ([`LightField`]).
//!
//! Accumulates 3D facial contour sculpting (T-zone/cheekbone dodge, jawline/hollow burn),
//! under-eye bag dark-trough lift, and nasolabial fold shadow softening into one linear-light
//! exposure-stop delta field (`diff_ev` + `alpha`) gated by protected skin masks so high-frequency
//! pores stay crisp and zero grey cast appears at boundaries.

use luminars_core::color::linear_luma;
use luminars_core::{BodyPose, FaceSummary, LightSculptConfig, LinearImage, MaskBuffer, Result, coco_kp};
use luminars_vision::box_filter;
use rayon::prelude::*;

/// Resolution-independent neutral-gray exposure-delta field (`rgb_out = rgb * 2^(diff_ev * alpha)`).
#[derive(Debug, Clone)]
pub struct LightField {
    pub width: u32,
    pub height: u32,
    /// Per-pixel signed exposure delta in stops (`+` = dodge/lift, `-` = burn/contour).
    pub diff_ev: Vec<f32>,
    /// Per-pixel coverage alpha in `[0.0, 1.0]` (skin-masked & feature-protected).
    pub alpha: Vec<f32>,
}

impl LightField {
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width as usize) * (height as usize);
        Self {
            width,
            height,
            diff_ev: vec![0.0; n],
            alpha: vec![0.0; n],
        }
    }

    /// Accumulate a single face's [`LightSculptConfig`] (Dodge & Burn + under-eye bags + nasolabial folds).
    ///
    /// - `src`: current image (used only to detect local dark-trough shadows for eye bags / nasolabial folds)
    /// - `skin_mask`: feature-protected skin mask at `src` resolution
    /// - `eye_mask`: optional eye mask to guarantee under-eye lift never bleeds onto sclera/lashes
    pub fn accumulate_face_sculpt(
        &mut self,
        src: &LinearImage,
        face: &FaceSummary,
        cfg: &LightSculptConfig,
        skin_mask: Option<&MaskBuffer>,
        eye_mask: Option<&MaskBuffer>,
    ) {
        if cfg.is_noop() {
            return;
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;

        // Precompute local luminance deficit (local_surround - pixel) only when dark-trough lifting is active
        let need_trough = cfg.eye_bag_reduce > 1e-4 || cfg.nasolabial_soften > 1e-4;
        let luma_deficit: Option<Vec<f32>> = if need_trough {
            let luma: Vec<f32> = src
                .pixels
                .iter()
                .map(|p| linear_luma([p[0], p[1], p[2]]))
                .collect();
            let rad = ((src.short_edge() as f32 * 0.03).round() as usize).clamp(3, 32);
            let surround = box_filter(&luma, w, h, rad);
            Some(
                luma.iter()
                    .zip(surround.iter())
                    .map(|(&y, &s)| ((s - y) / s.max(0.04)).clamp(0.0, 1.0))
                    .collect(),
            )
        } else {
            None
        };

        let cx = face.bbox.x + face.bbox.width * 0.5;
        let fw = face.bbox.width.max(1e-4);
        let fh = face.bbox.height.max(1e-4);
        let y0 = face.bbox.y;

        let eye_l = find_anchor(face, "left_eye_center", [cx - fw * 0.20, y0 + fh * 0.38]);
        let eye_r = find_anchor(face, "right_eye_center", [cx + fw * 0.20, y0 + fh * 0.38]);
        let nose_l = find_anchor(face, "nose_left_wing", [cx - fw * 0.11, y0 + fh * 0.58]);
        let nose_r = find_anchor(face, "nose_right_wing", [cx + fw * 0.11, y0 + fh * 0.58]);
        let mouth_l = find_anchor(face, "mouth_left", [cx - fw * 0.18, y0 + fh * 0.74]);
        let mouth_r = find_anchor(face, "mouth_right", [cx + fw * 0.18, y0 + fh * 0.74]);
        let jaw_l = find_anchor(face, "jaw_left", [cx - fw * 0.42, y0 + fh * 0.72]);
        let jaw_r = find_anchor(face, "jaw_right", [cx + fw * 0.42, y0 + fh * 0.72]);

        // Canonical 3D Dodge & Burn zones
        let forehead = [cx, y0 + fh * 0.22];
        let nose_bridge = [cx, y0 + fh * 0.48];
        let chin = [cx, y0 + fh * 0.88];
        let cheek_hi_l = [cx - fw * 0.26, y0 + fh * 0.50];
        let cheek_hi_r = [cx + fw * 0.26, y0 + fh * 0.50];
        let hollow_l = [jaw_l[0] + fw * 0.05, y0 + fh * 0.64];
        let hollow_r = [jaw_r[0] - fw * 0.05, y0 + fh * 0.64];

        // Under-eye trough centers (just below each eye)
        let bag_l = [eye_l[0], eye_l[1] + fh * 0.075];
        let bag_r = [eye_r[0], eye_r[1] + fh * 0.075];

        // Nasolabial fold midpoints (between nose wing and mouth corner)
        let fold_l = [
            0.5 * (nose_l[0] + mouth_l[0]) - fw * 0.02,
            0.5 * (nose_l[1] + mouth_l[1]),
        ];
        let fold_r = [
            0.5 * (nose_r[0] + mouth_r[0]) + fw * 0.02,
            0.5 * (nose_r[1] + mouth_r[1]),
        ];

        let db = cfg.dodge_burn_strength;
        let bag = cfg.eye_bag_reduce;
        let naso = cfg.nasolabial_soften;
        let def_ref = luma_deficit.as_deref();

        for y in 0..h {
            let v = (y as f32 + 0.5) / hf;
            for x in 0..w {
                let idx = y * w + x;
                let sw = skin_mask.map(|m| m.data[idx]).unwrap_or(1.0);
                if sw <= 1e-4 {
                    continue;
                }
                let eye_prot = 1.0 - eye_mask.map(|m| m.data[idx]).unwrap_or(0.0);
                let u = (x as f32 + 0.5) / wf;
                let mut ev = 0.0f32;

                // 1. Neutral-gray 3D Dodge & Burn facial contour
                if db > 1e-4 {
                    // Dodge: forehead, nose bridge, upper cheekbones, chin
                    let d_fore = gauss2d(u, v, forehead, fw * 0.20, fh * 0.10);
                    let d_nose = gauss2d(u, v, nose_bridge, fw * 0.055, fh * 0.14);
                    let d_chin = gauss2d(u, v, chin, fw * 0.11, fh * 0.07);
                    let d_chk = gauss2d(u, v, cheek_hi_l, fw * 0.13, fh * 0.08)
                        .max(gauss2d(u, v, cheek_hi_r, fw * 0.13, fh * 0.08));
                    let dodge = (d_fore * 0.75 + d_nose * 1.0 + d_chk * 0.8 + d_chin * 0.65).min(1.2);

                    // Burn: outer cheek hollows & jawline perimeter
                    let b_hol = gauss2d(u, v, hollow_l, fw * 0.13, fh * 0.14)
                        .max(gauss2d(u, v, hollow_r, fw * 0.13, fh * 0.14));
                    let b_jaw = gauss2d(u, v, jaw_l, fw * 0.14, fh * 0.14)
                        .max(gauss2d(u, v, jaw_r, fw * 0.14, fh * 0.14));
                    let burn = (b_hol * 0.85 + b_jaw * 0.75).min(1.0);

                    ev += db * (0.28 * dodge - 0.24 * burn) * eye_prot;
                }

                // 2. Under-eye bag / dark-trough lift (gated by local shadow deficit)
                if bag > 1e-4
                    && let Some(def) = def_ref
                {
                    let b_w = gauss2d(u, v, bag_l, fw * 0.11, fh * 0.042)
                        .max(gauss2d(u, v, bag_r, fw * 0.11, fh * 0.042));
                    if b_w > 1e-3 {
                        // Lift primarily shadowed trough pixels; mild baseline lift for diffuse dark circles
                        let trough_gate = 0.35 + 0.65 * smoothstep(0.05, 0.35, def[idx]);
                        ev += bag * 0.45 * b_w * trough_gate * eye_prot;
                    }
                }

                // 3. Nasolabial fold softening (gated by local shadow deficit)
                if naso > 1e-4
                    && let Some(def) = def_ref
                {
                    let n_w = gauss2d(u, v, fold_l, fw * 0.065, fh * 0.085)
                        .max(gauss2d(u, v, fold_r, fw * 0.065, fh * 0.085));
                    if n_w > 1e-3 {
                        let trough_gate = 0.25 + 0.75 * smoothstep(0.04, 0.30, def[idx]);
                        ev += naso * 0.42 * n_w * trough_gate;
                    }
                }

                if ev.abs() > 1e-4 {
                    self.diff_ev[idx] = (self.diff_ev[idx] + ev).clamp(-0.75, 0.75);
                    self.alpha[idx] = self.alpha[idx].max(sw);
                }
            }
        }
    }

    /// Accumulate 3D collarbone highlight/shadow sculpting (`CollarBoneEnhance`) anchored
    /// between `LEFT_SHOULDER` and `RIGHT_SHOULDER`, strictly gated by `skin_mask`.
    pub fn accumulate_collarbone_sculpt(
        &mut self,
        body: &BodyPose,
        strength: f32,
        skin_mask: Option<&MaskBuffer>,
    ) {
        if strength <= 1e-4 {
            return;
        }
        let (Some(ls), Some(rs)) = (
            body.kp(coco_kp::LEFT_SHOULDER, 0.25),
            body.kp(coco_kp::RIGHT_SHOULDER, 0.25),
        ) else {
            return;
        };
        let shoulder_w = ((ls[0] - rs[0]).powi(2) + (ls[1] - rs[1]).powi(2)).sqrt();
        if shoulder_w < 0.04 {
            return;
        }
        let mid = [(ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5];
        let cl_l = [mid[0] + (ls[0] - mid[0]) * 0.45, mid[1] + shoulder_w * 0.05];
        let cl_r = [mid[0] + (rs[0] - mid[0]) * 0.45, mid[1] + shoulder_w * 0.05];
        let rx = shoulder_w * 0.22;
        let ry = shoulder_w * 0.028;

        let w = self.width as usize;
        let h = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;

        for y in 0..h {
            let v = (y as f32 + 0.5) / hf;
            for x in 0..w {
                let idx = y * w + x;
                let sw = skin_mask.map(|m| m.data[idx]).unwrap_or(1.0);
                if sw <= 1e-4 {
                    continue;
                }
                let u = (x as f32 + 0.5) / wf;
                let ridge = gauss2d(u, v, cl_l, rx, ry).max(gauss2d(u, v, cl_r, rx, ry));
                let shadow = gauss2d(u, v, [cl_l[0], cl_l[1] - ry * 1.4], rx, ry * 1.1)
                    .max(gauss2d(u, v, [cl_r[0], cl_r[1] - ry * 1.4], rx, ry * 1.1))
                    .max(gauss2d(u, v, [cl_l[0], cl_l[1] + ry * 1.5], rx, ry * 1.1))
                    .max(gauss2d(u, v, [cl_r[0], cl_r[1] + ry * 1.5], rx, ry * 1.1));
                let ev = strength * (0.22 * ridge - 0.14 * shadow);
                if ev.abs() > 1e-4 {
                    self.diff_ev[idx] = (self.diff_ev[idx] + ev).clamp(-0.75, 0.75);
                    self.alpha[idx] = self.alpha[idx].max(sw);
                }
            }
        }
    }

    /// Accumulate lower-abdomen bulge flattening (`abdomen_flatten`) via neutral-gray
    /// Dodge & Burn: softly burns upper-belly spherical highlight and dodges lower-belly
    /// crease/waistband shadow so frontal protruding belly visually flattens while keeping
    /// clothing weave and skin texture intact.
    pub fn accumulate_abdomen_flatten(
        &mut self,
        src: &LinearImage,
        body: &BodyPose,
        strength: f32,
    ) {
        if strength <= 1e-4 {
            return;
        }
        let (Some(ls), Some(rs), Some(lh), Some(rh)) = (
            body.kp(coco_kp::LEFT_SHOULDER, 0.25),
            body.kp(coco_kp::RIGHT_SHOULDER, 0.25),
            body.kp(coco_kp::LEFT_HIP, 0.25),
            body.kp(coco_kp::RIGHT_HIP, 0.25),
        ) else {
            return;
        };

        let ms = [(ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5];
        let mh = [(lh[0] + rh[0]) * 0.5, (lh[1] + rh[1]) * 0.5];
        let torso_h = (mh[1] - ms[1]).abs().max(0.08);
        let hip_w = ((lh[0] - rh[0]).powi(2) + (lh[1] - rh[1]).powi(2))
            .sqrt()
            .max(0.05);

        let w = self.width as usize;
        let h = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;

        // Local surround luminance to identify bulge highlight (pixel > surround) & lower shadow (surround > pixel)
        let luma: Vec<f32> = src
            .pixels
            .iter()
            .map(|p| linear_luma([p[0], p[1], p[2]]))
            .collect();
        let rad = ((src.short_edge() as f32 * 0.038).round() as usize).clamp(4, 36);
        let surround = box_filter(&luma, w, h, rad);

        // Lower-abdomen center (spans navel to lower belly/shorts waistband)
        let cx = mh[0];
        let upper_bulge = [cx, mh[1] - torso_h * 0.14];
        let lower_shadow = [cx, mh[1] + torso_h * 0.08];
        let rx = hip_w * 0.62;
        let ry_hi = torso_h * 0.16;
        let ry_lo = torso_h * 0.16;

        for y in 0..h {
            let v = (y as f32 + 0.5) / hf;
            if v < upper_bulge[1] - ry_hi * 2.5 || v > lower_shadow[1] + ry_lo * 2.5 {
                continue;
            }
            for x in 0..w {
                let u = (x as f32 + 0.5) / wf;
                if (u - cx).abs() > rx * 2.4 {
                    continue;
                }
                let idx = y * w + x;
                let s = surround[idx].max(0.04);
                let y_cur = luma[idx];

                let hi_w = gauss2d(u, v, upper_bulge, rx, ry_hi);
                let lo_w = gauss2d(u, v, lower_shadow, rx * 1.05, ry_lo);
                let env = hi_w.max(lo_w);
                if env <= 1e-3 {
                    continue;
                }

                // 1. Calm upper-belly forward highlight bulge
                let excess = ((y_cur - s) / s).clamp(0.0, 0.8);
                let burn = hi_w * (0.10 + 0.24 * smoothstep(0.01, 0.20, excess));

                // 2. Lift lower-belly / waistband under-shadow trough
                let deficit = ((s - y_cur) / s).clamp(0.0, 1.0);
                let dodge = lo_w * (0.12 + 0.42 * smoothstep(0.02, 0.25, deficit));

                let ev = strength * (dodge - burn);
                if ev.abs() > 1e-4 {
                    self.diff_ev[idx] = (self.diff_ev[idx] + ev).clamp(-0.75, 0.75);
                    self.alpha[idx] = self.alpha[idx].max(env);
                }
            }
        }
    }

    /// Accumulate sub-mental double-chin shadow lift (`double_chin_reduce`) below `chin`.
    pub fn accumulate_double_chin_sculpt(
        &mut self,
        src: &LinearImage,
        face: &FaceSummary,
        strength: f32,
        skin_mask: Option<&MaskBuffer>,
    ) {
        if strength <= 1e-4 {
            return;
        }
        let cx = face.bbox.x + face.bbox.width * 0.5;
        let fw = face.bbox.width.max(1e-4);
        let fh = face.bbox.height.max(1e-4);
        let chin = find_anchor(face, "chin", [cx, face.bbox.y + fh * 0.96]);

        let w = self.width as usize;
        let h = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;

        let luma: Vec<f32> = src
            .pixels
            .iter()
            .map(|p| linear_luma([p[0], p[1], p[2]]))
            .collect();
        let rad = ((src.short_edge() as f32 * 0.025).round() as usize).clamp(3, 28);
        let surround = box_filter(&luma, w, h, rad);

        let sub_chin = [chin[0], chin[1] + fh * 0.055];
        let rx = fw * 0.26;
        let ry = fh * 0.085;

        for y in 0..h {
            let v = (y as f32 + 0.5) / hf;
            if (v - sub_chin[1]).abs() > ry * 2.5 {
                continue;
            }
            for x in 0..w {
                let u = (x as f32 + 0.5) / wf;
                if (u - sub_chin[0]).abs() > rx * 2.5 {
                    continue;
                }
                let idx = y * w + x;
                let sw = skin_mask.map(|m| m.data[idx]).unwrap_or(1.0);
                if sw <= 1e-4 {
                    continue;
                }
                let g = gauss2d(u, v, sub_chin, rx, ry);
                if g <= 1e-3 {
                    continue;
                }
                let s = surround[idx].max(0.04);
                let deficit = ((s - luma[idx]) / s).clamp(0.0, 1.0);
                let ev = strength * 0.36 * g * (0.30 + 0.70 * smoothstep(0.03, 0.28, deficit));
                if ev > 1e-4 {
                    self.diff_ev[idx] = (self.diff_ev[idx] + ev).clamp(-0.75, 0.75);
                    self.alpha[idx] = self.alpha[idx].max(sw * g);
                }
            }
        }
    }

    /// Apply this linear-light exposure-delta field onto `src`, preserving skin hue and pores.
    pub fn apply_to_image(&self, src: &LinearImage) -> Result<LinearImage> {
        let pixels: Vec<[f32; 4]> = src
            .pixels
            .par_iter()
            .enumerate()
            .map(|(idx, &orig)| {
                let a = self.alpha[idx];
                let ev = self.diff_ev[idx] * a;
                if ev.abs() <= 1e-4 {
                    return orig;
                }
                let gain = 2.0f32.powf(ev);
                [
                    soft_shoulder((orig[0] * gain).max(0.0)),
                    soft_shoulder((orig[1] * gain).max(0.0)),
                    soft_shoulder((orig[2] * gain).max(0.0)),
                    orig[3],
                ]
            })
            .collect();

        LinearImage::from_pixels(src.width, src.height, pixels)
    }
}

#[inline]
fn gauss2d(u: f32, v: f32, center: [f32; 2], rx: f32, ry: f32) -> f32 {
    let dx = (u - center[0]) / rx.max(1e-4);
    let dy = (v - center[1]) / ry.max(1e-4);
    let d2 = dx * dx + dy * dy;
    if d2 > 6.0 {
        0.0
    } else {
        (-0.5 * d2).exp()
    }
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

#[inline]
fn soft_shoulder(x: f32) -> f32 {
    if x <= 0.85 {
        x
    } else {
        let t = x - 0.85;
        0.85 + 0.15 * (t / (t + 0.15))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use luminars_core::NormalizedRect;

    #[test]
    fn light_field_dodge_burn_and_eye_bag_lift_work_with_eye_protection() {
        let w = 64u32;
        let h = 64u32;
        let mut img = LinearImage::new(w, h).unwrap();
        for p in &mut img.pixels {
            *p = [0.30, 0.22, 0.17, 1.0];
        }

        // Face bbox [0.2, 0.2, 0.6, 0.6] -> x: 12..51, y: 12..51
        let face = FaceSummary {
            index: 0,
            confidence: 0.99,
            bbox: NormalizedRect {
                x: 0.2,
                y: 0.2,
                width: 0.6,
                height: 0.6,
            },
            area_ratio: 0.36,
            pose_deg: Some([0.0, 0.0, 0.0]),
            anchors: Vec::new(),
        };

        // Dark under-eye trough below left eye (left eye ~ (24, 27), trough ~ (24, 30))
        for y in 29..32 {
            for x in 21..28 {
                img.pixels[(y * w + x) as usize] = [0.16, 0.11, 0.09, 1.0];
            }
        }
        let mut eye_mask = MaskBuffer::filled(w, h, 0.0).unwrap();
        for y in 25..29 {
            for x in 22..27 {
                eye_mask.data[(y * w + x) as usize] = 1.0;
            }
        }
        let skin_mask = MaskBuffer::filled(w, h, 1.0).unwrap();

        let cfg = LightSculptConfig {
            enabled: true,
            dodge_burn_strength: 0.8,
            eye_bag_reduce: 0.9,
            nasolabial_soften: 0.6,
        };

        let mut lf = LightField::new(w, h);
        lf.accumulate_face_sculpt(&img, &face, &cfg, Some(&skin_mask), Some(&eye_mask));
        let out = lf.apply_to_image(&img).unwrap();

        // 1. Nose bridge (x=32, y=31) should be dodged brighter
        let nose_before = img.pixels[31 * 64 + 32][0];
        let nose_after = out.pixels[31 * 64 + 32][0];
        assert!(
            nose_after > nose_before + 0.02,
            "nose bridge should dodge brighter: before={nose_before} after={nose_after}"
        );

        // 2. Dark under-eye trough (x=24, y=30) should lift noticeably
        let bag_before = img.pixels[30 * 64 + 24][0];
        let bag_after = out.pixels[30 * 64 + 24][0];
        assert!(
            bag_after > bag_before + 0.03,
            "under-eye trough should lift: before={bag_before} after={bag_after}"
        );

        // 3. Protected eye pixel (x=24, y=27) must remain unchanged
        let eye_before = img.pixels[27 * 64 + 24][0];
        let eye_after = out.pixels[27 * 64 + 24][0];
        assert!(
            (eye_after - eye_before).abs() < 1e-4,
            "eye pixel must be protected: before={eye_before} after={eye_after}"
        );
    }
}
