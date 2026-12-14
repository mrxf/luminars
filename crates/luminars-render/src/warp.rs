//! First-class RG32F inverse displacement field ([`WarpField`]) for geometric portrait shaping.
//!
//! Accumulates multi-face liquify, jawline/cheekbone/nose/eye shaping, and mouth-corner smile
//! lifts into one normalized `dx_dy` field with smooth background protection so straight
//! background lines stay intact and images are resampled only once.

use luminars_core::{FaceSummary, LinearImage, LiquifyPipeline, Result};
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

                    cell[0] += du * bg_gate;
                    cell[1] += dv * bg_gate;
                }
            });
        let _ = h;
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
}
