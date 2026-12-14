//! First-class RG32F inverse displacement field ([`WarpField`]) for geometric portrait shaping.
//!
//! Accumulates multi-face liquify, jawline/cheekbone/nose/eye shaping, and mouth-corner smile
//! lifts into one normalized `dx_dy` field with smooth background protection so straight
//! background lines stay intact and images are resampled only once.

use luminars_core::{BodyPose, BodyReshapePipeline, FaceSummary, LinearImage, LiquifyPipeline, Result, coco_kp};
use luminars_vision::box_filter;
use rayon::prelude::*;

/// Dense inverse displacement field in normalized `[0, 1]` UV offsets (`[du, dv]` per pixel).
///
/// Matches the RG32F `xy shift map` architecture: multiple geometric effects write into one
/// shared field, optional smoothing ensures $C^1$ continuity, and [`WarpField::apply_to_image`]
/// performs a single Catmull-Rom bicubic sampling pass.
#[derive(Debug, Clone)]
pub struct WarpField {
    pub width: u32,
    pub height: u32,
    /// Per-pixel `[du, dv]` inverse UV offset (`src_uv = dst_uv + [du, dv]`).
    pub dx_dy: Vec<[f32; 2]>,
}

impl WarpField {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            dx_dy: vec![[0.0, 0.0]; (width as usize) * (height as usize)],
        }
    }

    /// Accumulate a single face's [`LiquifyPipeline`] into this displacement field,
    /// applying smooth elliptical background protection outside the face envelope.
    pub fn accumulate_face_liquify(&mut self, face: &FaceSummary, liquify: &LiquifyPipeline) {
        if liquify.is_noop() {
            return;
        }

        let cx = face.bbox.x + face.bbox.width * 0.5;
        let cy = face.bbox.y + face.bbox.height * 0.5;
        let fw = face.bbox.width.max(1e-4);
        let fh = face.bbox.height.max(1e-4);
        let y0 = face.bbox.y;

        let jaw_left = find_anchor(face, "jaw_left", [cx - fw * 0.42, y0 + fh * 0.72]);
        let jaw_right = find_anchor(face, "jaw_right", [cx + fw * 0.42, y0 + fh * 0.72]);
        let cheek_left = find_anchor(face, "cheek_left", [cx - fw * 0.46, y0 + fh * 0.50]);
        let cheek_right = find_anchor(face, "cheek_right", [cx + fw * 0.46, y0 + fh * 0.50]);
        let eye_left = find_anchor(face, "left_eye_center", [cx - fw * 0.20, y0 + fh * 0.38]);
        let eye_right = find_anchor(face, "right_eye_center", [cx + fw * 0.20, y0 + fh * 0.38]);
        let nose_left = find_anchor(face, "nose_left_wing", [cx - fw * 0.11, y0 + fh * 0.58]);
        let nose_right = find_anchor(face, "nose_right_wing", [cx + fw * 0.11, y0 + fh * 0.58]);
        let mouth_left = find_anchor(face, "mouth_left", [cx - fw * 0.18, y0 + fh * 0.74]);
        let mouth_right = find_anchor(face, "mouth_right", [cx + fw * 0.18, y0 + fh * 0.74]);
        let chin = find_anchor(face, "chin", [cx, y0 + fh * 0.96]);

        let w = self.width as usize;
        let h = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let bg_prot = liquify.background_protect.clamp(0.0, 1.0);

        // Smooth face envelope radii for background protection (keeps walls/doorframes straight)
        let env_rx = fw * 0.78;
        let env_ry = fh * 0.82;

        self.dx_dy
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (y as f32 + 0.5) / hf;
                let ey = (v - cy) / env_ry;
                let ey2 = ey * ey;

                for (x, cell) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) / wf;
                    let ex = (u - cx) / env_rx;
                    let env_r = (ex * ex + ey2).sqrt();

                    // Background protection factor: 1.0 inside face envelope, smoothly falls to 0 outside
                    let bg_gate = if bg_prot <= 1e-4 {
                        1.0
                    } else {
                        let outside = smoothstep(0.78, 1.12, env_r);
                        1.0 - bg_prot * outside
                    };
                    if bg_gate <= 1e-4 {
                        continue;
                    }

                    let mut du = 0.0f32;
                    let mut dv = 0.0f32;

                    if liquify.jawline_slim.abs() > 1e-4 {
                        let rad_x = fw * 0.32;
                        let rad_y = fh * 0.26;
                        for (side, anchor) in [(-1.0f32, jaw_left), (1.0f32, jaw_right)] {
                            let dx = (u - anchor[0]) / rad_x;
                            let dy = (v - anchor[1]) / rad_y;
                            let falloff = (-0.5 * (dx * dx + dy * dy)).exp();
                            du += side * liquify.jawline_slim * fw * 0.055 * falloff;
                        }
                    }

                    if liquify.cheekbone_reduce.abs() > 1e-4 {
                        let rad_x = fw * 0.28;
                        let rad_y = fh * 0.22;
                        for (side, anchor) in [(-1.0f32, cheek_left), (1.0f32, cheek_right)] {
                            let dx = (u - anchor[0]) / rad_x;
                            let dy = (v - anchor[1]) / rad_y;
                            let falloff = (-0.5 * (dx * dx + dy * dy)).exp();
                            du += side * liquify.cheekbone_reduce * fw * 0.045 * falloff;
                        }
                    }

                    if liquify.eye_enlarge.abs() > 1e-4 {
                        let rad = fw * 0.15;
                        for anchor in [eye_left, eye_right] {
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

                    if liquify.nose_slim.abs() > 1e-4 {
                        let rad_x = fw * 0.11;
                        let rad_y = fh * 0.12;
                        for (side, anchor) in [(-1.0f32, nose_left), (1.0f32, nose_right)] {
                            let dx = (u - anchor[0]) / rad_x;
                            let dy = (v - anchor[1]) / rad_y;
                            let falloff = (-0.5 * (dx * dx + dy * dy)).exp();
                            du += side * liquify.nose_slim * fw * 0.032 * falloff;
                        }
                    }

                    if liquify.smile_lift.abs() > 1e-4 {
                        let rad_x = fw * 0.12;
                        let rad_y = fh * 0.10;
                        for (side, anchor) in [(-1.0f32, mouth_left), (1.0f32, mouth_right)] {
                            let dx = (u - anchor[0]) / rad_x;
                            let dy = (v - anchor[1]) / rad_y;
                            let falloff = (-0.5 * (dx * dx + dy * dy)).exp();
                            // Inverse warp: positive dv samples lower pixels -> visually lifts corners up
                            dv += liquify.smile_lift * fh * 0.024 * falloff;
                            du -= side * liquify.smile_lift * fw * 0.012 * falloff;
                        }
                    }

                    if liquify.double_chin_reduce > 1e-4 {
                        let rad_x = fw * 0.28;
                        let rad_y = fh * 0.14;
                        let sub_chin = [chin[0], chin[1] + fh * 0.04];
                        let dx = (u - sub_chin[0]) / rad_x;
                        let dy = (v - sub_chin[1]) / rad_y;
                        let d2 = dx * dx + dy * dy;
                        if d2 < 4.5 {
                            let falloff = (-0.5 * d2).exp();
                            // Inverse warp: positive dv samples lower neck pixels -> tucks double chin upward
                            dv += liquify.double_chin_reduce * fh * 0.045 * falloff;
                        }
                    }

                    cell[0] += du * bg_gate;
                    cell[1] += dv * bg_gate;
                }
            });
        let _ = h;
    }

    /// Accumulate a single person's [`BodyReshapePipeline`] (waist, thighs, calves, leg length,
    /// chest, hips, arms, head, neck, shoulders) into this unified displacement field with
    /// tight body-envelope background protection.
    pub fn accumulate_body_reshape(&mut self, body: &BodyPose, cfg: &BodyReshapePipeline) {
        if cfg.is_warp_noop() {
            return;
        }

        const MIN_CONF: f32 = 0.25;
        let ls = body.kp(coco_kp::LEFT_SHOULDER, MIN_CONF);
        let rs = body.kp(coco_kp::RIGHT_SHOULDER, MIN_CONF);
        let le = body.kp(coco_kp::LEFT_ELBOW, MIN_CONF);
        let re = body.kp(coco_kp::RIGHT_ELBOW, MIN_CONF);
        let lw = body.kp(coco_kp::LEFT_WRIST, MIN_CONF);
        let rw = body.kp(coco_kp::RIGHT_WRIST, MIN_CONF);
        let lh = body.kp(coco_kp::LEFT_HIP, MIN_CONF);
        let rh = body.kp(coco_kp::RIGHT_HIP, MIN_CONF);
        let lk = body.kp(coco_kp::LEFT_KNEE, MIN_CONF);
        let rk = body.kp(coco_kp::RIGHT_KNEE, MIN_CONF);
        let la = body.kp(coco_kp::LEFT_ANKLE, MIN_CONF);
        let ra = body.kp(coco_kp::RIGHT_ANKLE, MIN_CONF);
        let nose = body.kp(coco_kp::NOSE, MIN_CONF);

        let mid_shoulder = match (ls, rs) {
            (Some(a), Some(b)) => Some([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]),
            _ => None,
        };
        let mid_hip = match (lh, rh) {
            (Some(a), Some(b)) => Some([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]),
            _ => None,
        };
        let shoulder_w = match (ls, rs) {
            (Some(a), Some(b)) => ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt().max(0.05),
            _ => (body.bbox.width * 0.42).max(0.05),
        };
        let torso_h = match (mid_shoulder, mid_hip) {
            (Some(s), Some(h)) => (h[1] - s[1]).abs().max(0.08),
            _ => (body.bbox.height * 0.30).max(0.08),
        };
        let hip_w = match (lh, rh) {
            (Some(a), Some(b)) => ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt().max(0.04),
            _ => shoulder_w * 0.85,
        };

        let w = self.width as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let bg_prot = cfg.background_protect.clamp(0.0, 1.0);

        // Tight body bbox bounds for background straight-line protection
        let bx0 = body.bbox.x;
        let by0 = body.bbox.y;
        let bx1 = body.bbox.x + body.bbox.width;
        let by1 = body.bbox.y + body.bbox.height;
        let pad_x = (body.bbox.width * 0.08).max(0.015);
        let pad_y = (body.bbox.height * 0.04).max(0.015);

        let leg_top_y = mid_hip.map(|h| h[1]);
        let leg_bot_y = match (la, ra) {
            (Some(a), Some(b)) => Some((a[1] + b[1]) * 0.5),
            (Some(a), None) | (None, Some(a)) => Some(a[1]),
            _ => None,
        };

        self.dx_dy
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (y as f32 + 0.5) / hf;
                // Quick vertical skip outside padded body bbox when background protection is full
                if bg_prot > 0.99 && (v < by0 - pad_y || v > by1 + pad_y) {
                    return;
                }
                let dy_out = (by0 - v).max(0.0).max(v - by1) / pad_y;

                for (x, cell) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) / wf;
                    let dx_out = (bx0 - u).max(0.0).max(u - bx1) / pad_x;
                    let d_out = (dx_out * dx_out + dy_out * dy_out).sqrt();
                    let bg_gate = if bg_prot <= 1e-4 {
                        1.0
                    } else {
                        1.0 - bg_prot * smoothstep(0.0, 1.0, d_out)
                    };
                    if bg_gate <= 1e-4 {
                        continue;
                    }

                    let mut du = 0.0f32;
                    let mut dv = 0.0f32;

                    // 1. Waist slimming (symmetrical inward pull between ribcage and hips)
                    if cfg.waist_slim.abs() > 1e-4
                        && let (Some(ms), Some(mh)) = (mid_shoulder, mid_hip)
                    {
                        let waist_a = [
                            ms[0] + (mh[0] - ms[0]) * 0.42,
                            ms[1] + (mh[1] - ms[1]) * 0.42,
                        ];
                        let waist_b = [
                            ms[0] + (mh[0] - ms[0]) * 0.94,
                            ms[1] + (mh[1] - ms[1]) * 0.94,
                        ];
                        let [sdu, sdv] = bone_axis_slim(
                            u,
                            v,
                            waist_a,
                            waist_b,
                            shoulder_w * 0.62,
                            cfg.waist_slim * shoulder_w * 0.14,
                        );
                        du += sdu;
                        dv += sdv;
                    }

                    // 1b. Lower-abdomen / belly flattening (gentle inward compression + upward tuck)
                    if cfg.abdomen_flatten > 1e-4
                        && let (Some(ms), Some(mh)) = (mid_shoulder, mid_hip)
                    {
                        let belly_c = [
                            ms[0] + (mh[0] - ms[0]) * 0.88,
                            ms[1] + (mh[1] - ms[1]) * 0.90,
                        ];
                        let rx = hip_w * 0.68;
                        let ry = torso_h * 0.24;
                        let dx = (u - belly_c[0]) / rx;
                        let dy = (v - belly_c[1]) / ry;
                        let d2 = dx * dx + dy * dy;
                        if d2 < 4.5 {
                            let falloff = (-0.5 * d2).exp();
                            // Inward radial compression flattens front/3-quarter bulge
                            let comp = cfg.abdomen_flatten * 0.12 * falloff;
                            du += (u - belly_c[0]) * comp;
                            dv += (v - belly_c[1]) * comp * 0.65;
                            // Gentle upward tuck on lower belly droop
                            dv += cfg.abdomen_flatten * ry * 0.18 * falloff;
                        }
                    }

                    // 2. Chest / bust enhancement (smooth radial outward expansion below shoulders)
                    if cfg.chest_enhance.abs() > 1e-4
                        && let Some(ms) = mid_shoulder
                    {
                        let rad = shoulder_w * 0.30;
                        let chest_l = [ms[0] - shoulder_w * 0.28, ms[1] + torso_h * 0.34];
                        let chest_r = [ms[0] + shoulder_w * 0.28, ms[1] + torso_h * 0.34];
                        for center in [chest_l, chest_r] {
                            let dx = u - center[0];
                            let dy = v - center[1];
                            let r2 = (dx * dx + dy * dy) / (rad * rad);
                            if r2 < 3.5 {
                                let falloff = (-0.5 * r2).exp();
                                let s = cfg.chest_enhance * 0.18 * falloff;
                                du -= dx * s;
                                dv -= dy * s * 0.85;
                            }
                        }
                    }

                    // 3. Hip / glute contour enhancement (outward lateral push at hip level)
                    if cfg.hip_enhance.abs() > 1e-4
                        && let (Some(l_hip), Some(r_hip)) = (lh, rh)
                    {
                        let rad_x = hip_w * 0.55;
                        let rad_y = torso_h * 0.38;
                        let center_x = (l_hip[0] + r_hip[0]) * 0.5;
                        for hip in [l_hip, r_hip] {
                            let side = if hip[0] < center_x { -1.0f32 } else { 1.0f32 };
                            let anchor = [hip[0] + side * hip_w * 0.32, hip[1] + torso_h * 0.08];
                            let dx = (u - anchor[0]) / rad_x;
                            let dy = (v - anchor[1]) / rad_y;
                            let d2 = dx * dx + dy * dy;
                            if d2 < 4.0 {
                                let falloff = (-0.5 * d2).exp();
                                // Inverse warp: sampling inward expands outer hip silhouette outward
                                du -= side * cfg.hip_enhance * hip_w * 0.09 * falloff;
                            }
                        }
                    }

                    // 4. Thigh slimming (hip -> knee bone axes)
                    if cfg.thigh_slim.abs() > 1e-4 {
                        let thigh_r = hip_w * 0.42;
                        let amp = cfg.thigh_slim * hip_w * 0.11;
                        if let (Some(a), Some(b)) = (lh, lk) {
                            let [sdu, sdv] = bone_axis_slim(u, v, a, b, thigh_r, amp);
                            du += sdu;
                            dv += sdv;
                        }
                        if let (Some(a), Some(b)) = (rh, rk) {
                            let [sdu, sdv] = bone_axis_slim(u, v, a, b, thigh_r, amp);
                            du += sdu;
                            dv += sdv;
                        }
                    }

                    // 5. Calf slimming (knee -> ankle bone axes)
                    if cfg.calf_slim.abs() > 1e-4 {
                        let calf_r = hip_w * 0.32;
                        let amp = cfg.calf_slim * hip_w * 0.085;
                        if let (Some(a), Some(b)) = (lk, la) {
                            let [sdu, sdv] = bone_axis_slim(u, v, a, b, calf_r, amp);
                            du += sdu;
                            dv += sdv;
                        }
                        if let (Some(a), Some(b)) = (rk, ra) {
                            let [sdu, sdv] = bone_axis_slim(u, v, a, b, calf_r, amp);
                            du += sdu;
                            dv += sdv;
                        }
                    }

                    // 6. Arm slimming (shoulder -> elbow -> wrist bone axes)
                    if cfg.arm_slim.abs() > 1e-4 {
                        let arm_r = shoulder_w * 0.24;
                        let amp = cfg.arm_slim * shoulder_w * 0.065;
                        for seg in [(ls, le), (le, lw), (rs, re), (re, rw)] {
                            if let (Some(a), Some(b)) = seg {
                                let [sdu, sdv] = bone_axis_slim(u, v, a, b, arm_r, amp);
                                du += sdu;
                                dv += sdv;
                            }
                        }
                    }

                    // 7. Leg lengthening (smooth vertical elongation between hips and ankles)
                    if cfg.leg_lengthen > 1e-4
                        && let (Some(y_top), Some(y_bot)) = (leg_top_y, leg_bot_y)
                        && y_bot > y_top + 0.08
                    {
                        let span = y_bot - y_top;
                        if v >= y_top && v <= y_bot {
                            let t = (v - y_top) / span;
                            // Smooth bell curve peaking mid-leg so hips & shoes stay anchored
                            let bell = (std::f32::consts::PI * t).sin();
                            let horiz_gate = smoothstep(
                                bx0 - pad_x,
                                bx0 + body.bbox.width * 0.15,
                                u,
                            ) * (1.0
                                - smoothstep(
                                    bx1 - body.bbox.width * 0.15,
                                    bx1 + pad_x,
                                    u,
                                ));
                            // Shift sample point smoothly toward mid-leg to stretch vertically
                            let stretch = cfg.leg_lengthen * 0.085 * span;
                            dv += (0.5 - t) * bell * stretch * horiz_gate;
                        }
                    }

                    // 8. Head shrink (radial inward contraction centered on head)
                    if cfg.head_shrink.abs() > 1e-4
                        && let Some(n) = nose
                    {
                        let rad = shoulder_w * 0.42;
                        let head_c = [n[0], n[1] - shoulder_w * 0.06];
                        let dx = u - head_c[0];
                        let dy = v - head_c[1];
                        let r2 = (dx * dx + dy * dy) / (rad * rad);
                        if r2 < 3.5 {
                            let falloff = (-0.5 * r2).exp();
                            let s = cfg.head_shrink * 0.10 * falloff;
                            du += dx * s;
                            dv += dy * s;
                        }
                    }

                    // 9. Swan-neck elongation (gentle upward lift in neck region)
                    if cfg.neck_lengthen.abs() > 1e-4
                        && let (Some(n), Some(ms)) = (nose, mid_shoulder)
                    {
                        let neck_c = [(n[0] + ms[0]) * 0.5, (n[1] + ms[1]) * 0.55];
                        let rx = shoulder_w * 0.36;
                        let ry = (ms[1] - n[1]).abs().max(0.04) * 0.65;
                        let dx = (u - neck_c[0]) / rx;
                        let dy = (v - neck_c[1]) / ry;
                        let d2 = dx * dx + dy * dy;
                        if d2 < 4.0 {
                            let falloff = (-0.5 * d2).exp();
                            dv += cfg.neck_lengthen * ry * 0.18 * falloff;
                        }
                    }

                    // 10. Shoulder / trapezius slimming (smooth downward tuck above shoulders)
                    if cfg.shoulder_slim.abs() > 1e-4
                        && let (Some(l_sh), Some(r_sh)) = (ls, rs)
                    {
                        let rx = shoulder_w * 0.25;
                        let ry = torso_h * 0.16;
                        for sh in [l_sh, r_sh] {
                            let trap = [sh[0], sh[1] - ry * 0.35];
                            let dx = (u - trap[0]) / rx;
                            let dy = (v - trap[1]) / ry;
                            let d2 = dx * dx + dy * dy;
                            if d2 < 4.0 {
                                let falloff = (-0.5 * d2).exp();
                                // Inverse warp: sampling slightly higher pushes trapezius slope down
                                dv -= cfg.shoulder_slim * ry * 0.22 * falloff;
                            }
                        }
                    }

                    cell[0] += du * bg_gate;
                    cell[1] += dv * bg_gate;
                }
            });
    }

    /// Smooth the displacement field with a separable box filter to guarantee smooth gradients.
    pub fn smooth_field(&mut self, radius: usize) {
        if radius == 0 || self.width == 0 || self.height == 0 {
            return;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let du: Vec<f32> = self.dx_dy.iter().map(|d| d[0]).collect();
        let dv: Vec<f32> = self.dx_dy.iter().map(|d| d[1]).collect();
        let su = box_filter(&du, w, h, radius);
        let sv = box_filter(&dv, w, h, radius);
        for (i, cell) in self.dx_dy.iter_mut().enumerate() {
            cell[0] = su[i];
            cell[1] = sv[i];
        }
    }

    /// Return maximum displacement magnitude in pixels (useful for regression metrics).
    pub fn max_displacement_px(&self) -> f32 {
        let wf = self.width as f32;
        let hf = self.height as f32;
        self.dx_dy
            .iter()
            .map(|&[du, dv]| ((du * wf).powi(2) + (dv * hf).powi(2)).sqrt())
            .fold(0.0f32, f32::max)
    }

    /// Execute a single Catmull-Rom bicubic resampling pass using this displacement field.
    pub fn apply_to_image(&self, src: &LinearImage) -> Result<LinearImage> {
        let w = src.width as f32;
        let h = src.height as f32;
        let fw = self.width as usize;
        let fh = self.height as usize;

        let pixels: Vec<[f32; 4]> = (0..src.height)
            .into_par_iter()
            .flat_map_iter(|y| {
                let fy = ((y as f32 + 0.5) / h * fh as f32 - 0.5)
                    .round()
                    .clamp(0.0, (fh.saturating_sub(1)) as f32) as usize;
                (0..src.width).map(move |x| {
                    let fx = ((x as f32 + 0.5) / w * fw as f32 - 0.5)
                        .round()
                        .clamp(0.0, (fw.saturating_sub(1)) as f32) as usize;
                    let [du, dv] = self.dx_dy[fy * fw + fx];
                    let u = (x as f32 + 0.5) / w;
                    let v = (y as f32 + 0.5) / h;
                    let src_x = (u + du) * w - 0.5;
                    let src_y = (v + dv) * h - 0.5;
                    src.sample_bicubic(src_x, src_y)
                })
            })
            .collect();

        LinearImage::from_pixels(src.width, src.height, pixels)
    }
}

/// Smooth bone-axis perpendicular slimming inverse displacement.
///
/// Pulls silhouette pixels symmetrically inward toward segment `a -> b` with a sine
/// longitudinal envelope (`0` at joint endpoints so knees/hips/ankles never kink).
#[inline]
fn bone_axis_slim(
    u: f32,
    v: f32,
    a: [f32; 2],
    b: [f32; 2],
    perp_radius: f32,
    amplitude: f32,
) -> [f32; 2] {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    if len2 < 1e-6 || perp_radius < 1e-4 {
        return [0.0, 0.0];
    }
    let apx = u - a[0];
    let apy = v - a[1];
    let t = (apx * abx + apy * aby) / len2;
    if t <= 0.0 || t >= 1.0 {
        return [0.0, 0.0];
    }
    let len = len2.sqrt();
    // Unit perpendicular normal to segment a -> b
    let nx = -aby / len;
    let ny = abx / len;
    let d_perp = apx * nx + apy * ny;
    let r_norm = d_perp / perp_radius;
    if r_norm.abs() > 2.6 {
        return [0.0, 0.0];
    }
    let env_t = (std::f32::consts::PI * t).sin();
    // Smooth signed radial profile: zero on bone centerline, peaks near silhouette edge, fades outside
    let profile = r_norm * (-0.5 * r_norm * r_norm).exp() * 1.648_72;
    let disp = amplitude * profile * env_t;
    [nx * disp, ny * disp]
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
    fn warp_field_background_protect_keeps_distant_background_zero() {
        let face = FaceSummary {
            index: 0,
            confidence: 0.99,
            bbox: NormalizedRect {
                x: 0.35,
                y: 0.30,
                width: 0.30,
                height: 0.35,
            },
            area_ratio: 0.105,
            pose_deg: Some([0.0, 0.0, 0.0]),
            anchors: Vec::new(),
        };
        let liq = LiquifyPipeline {
            jawline_slim: 0.85,
            smile_lift: 0.6,
            background_protect: 1.0,
            ..Default::default()
        };

        let mut wf = WarpField::new(64, 64);
        wf.accumulate_face_liquify(&face, &liq);

        // Background corner (x=4, y=32) must have zero displacement
        let bg = wf.dx_dy[32 * 64 + 4];
        assert!(
            bg[0].abs() < 1e-5 && bg[1].abs() < 1e-5,
            "background should remain protected: {bg:?}"
        );

        // Jawline region inside face should have measurable horizontal displacement
        assert!(wf.max_displacement_px() > 0.3);
    }

    #[test]
    fn body_reshape_warps_waist_thighs_chest_and_protects_background() {
        use luminars_core::BodyKeypoint;
        let mut kps = vec![BodyKeypoint { x: 0.5, y: 0.5, confidence: 0.0 }; 17];
        let mut set = |idx: usize, x: f32, y: f32| {
            kps[idx] = BodyKeypoint { x, y, confidence: 0.95 };
        };
        set(coco_kp::NOSE, 0.50, 0.12);
        set(coco_kp::LEFT_SHOULDER, 0.40, 0.24);
        set(coco_kp::RIGHT_SHOULDER, 0.60, 0.24);
        set(coco_kp::LEFT_ELBOW, 0.34, 0.38);
        set(coco_kp::RIGHT_ELBOW, 0.66, 0.38);
        set(coco_kp::LEFT_HIP, 0.43, 0.50);
        set(coco_kp::RIGHT_HIP, 0.57, 0.50);
        set(coco_kp::LEFT_KNEE, 0.44, 0.72);
        set(coco_kp::RIGHT_KNEE, 0.56, 0.72);
        set(coco_kp::LEFT_ANKLE, 0.45, 0.92);
        set(coco_kp::RIGHT_ANKLE, 0.55, 0.92);

        let body = BodyPose {
            index: 0,
            confidence: 0.94,
            bbox: NormalizedRect {
                x: 0.30,
                y: 0.06,
                width: 0.40,
                height: 0.90,
            },
            keypoints: kps,
        };
        let cfg = BodyReshapePipeline {
            waist_slim: 0.65,
            chest_enhance: 0.50,
            thigh_slim: 0.60,
            calf_slim: 0.45,
            leg_lengthen: 0.40,
            arm_slim: 0.40,
            background_protect: 1.0,
            ..Default::default()
        };

        let mut wf = WarpField::new(64, 96);
        wf.accumulate_body_reshape(&body, &cfg);

        // Mirror/wall pixel far right (x=61, y=48) must have zero displacement
        let wall = wf.dx_dy[48 * 64 + 61];
        assert!(
            wall[0].abs() < 1e-5 && wall[1].abs() < 1e-5,
            "background mirror/wall must remain completely untouched: {wall:?}"
        );
        // Waist/thigh/leg regions inside body must have measurable displacement
        assert!(wf.max_displacement_px() > 0.5);
    }
}
