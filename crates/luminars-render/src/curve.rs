//! Shared mathematical helpers for Tone Curve spline baking, 8-band HSL lookup,
//! geometry transform parameters, and deterministic film grain hashing.
//!
//! Sharing these exact primitives between `CpuBackend` and `WgpuBackend` guarantees
//! `< 1e-3` pixel-level parity across all platforms.

use luminars_core::{GeometryPipeline, ToneCurve};

pub const TONE_CURVE_LUT_LEN: usize = 256;

/// Pre-baked 256-entry 1D Tone Curve LUT stored as `[master, red, green, blue]` per index.
///
/// Uploading this compact 4 KB table to GPU ensures identical curve evaluation on CPU and WGSL.
#[derive(Debug, Clone)]
pub struct BakedToneCurve {
    pub active: bool,
    pub table: [[f32; 4]; TONE_CURVE_LUT_LEN],
}

impl BakedToneCurve {
    pub fn from_recipe(curve: &ToneCurve) -> Self {
        if curve.is_noop() {
            let mut table = [[0.0f32; 4]; TONE_CURVE_LUT_LEN];
            for (i, slot) in table.iter_mut().enumerate() {
                let x = i as f32 / (TONE_CURVE_LUT_LEN - 1) as f32;
                *slot = [x, x, x, x];
            }
            return Self {
                active: false,
                table,
            };
        }

        let master_pts = build_curve_points(&curve.rgb);
        let red_pts = build_curve_points(&curve.red);
        let green_pts = build_curve_points(&curve.green);
        let blue_pts = build_curve_points(&curve.blue);

        let has_param = curve.shadows.abs() > 1e-4
            || curve.darks.abs() > 1e-4
            || curve.lights.abs() > 1e-4
            || curve.highlights.abs() > 1e-4;

        let mut table = [[0.0f32; 4]; TONE_CURVE_LUT_LEN];
        for (i, slot) in table.iter_mut().enumerate() {
            let x = i as f32 / (TONE_CURVE_LUT_LEN - 1) as f32;

            // 1. Parametric curve applied first in master domain
            let mut m = x;
            if has_param {
                let w_sh = bell(x, 0.125, 0.20);
                let w_dk = bell(x, 0.375, 0.22);
                let w_lt = bell(x, 0.625, 0.22);
                let w_hi = bell(x, 0.875, 0.20);
                let delta = (curve.shadows * w_sh
                    + curve.darks * w_dk
                    + curve.lights * w_lt
                    + curve.highlights * w_hi)
                    * 0.18;
                m = (m + delta).clamp(0.0, 1.0);
            }
            // 2. Master RGB point curve
            if !curve.rgb.is_empty() {
                m = eval_monotone_cubic(&master_pts, m);
            }

            let r = if !curve.red.is_empty() {
                eval_monotone_cubic(&red_pts, x)
            } else {
                x
            };
            let g = if !curve.green.is_empty() {
                eval_monotone_cubic(&green_pts, x)
            } else {
                x
            };
            let b = if !curve.blue.is_empty() {
                eval_monotone_cubic(&blue_pts, x)
            } else {
                x
            };

            *slot = [m, r, g, b];
        }

        Self {
            active: true,
            table,
        }
    }

    #[inline]
    pub fn sample_channel(&self, x: f32, lane: usize) -> f32 {
        let pos = x.clamp(0.0, 1.0) * (TONE_CURVE_LUT_LEN - 1) as f32;
        let i0 = (pos.floor() as usize).min(TONE_CURVE_LUT_LEN - 1);
        let i1 = (i0 + 1).min(TONE_CURVE_LUT_LEN - 1);
        let f = pos - i0 as f32;
        let a = self.table[i0][lane];
        let b = self.table[i1][lane];
        a + (b - a) * f
    }

    #[inline]
    pub fn apply_srgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        if !self.active {
            return rgb;
        }
        let mr = self.sample_channel(rgb[0], 0);
        let mg = self.sample_channel(rgb[1], 0);
        let mb = self.sample_channel(rgb[2], 0);
        [
            self.sample_channel(mr, 1),
            self.sample_channel(mg, 2),
            self.sample_channel(mb, 3),
        ]
    }
}

#[inline]
fn bell(x: f32, center: f32, width: f32) -> f32 {
    let d = (x - center) / width;
    (-0.5 * d * d).exp() * (x * (1.0 - x) * 4.0).clamp(0.0, 1.0)
}

fn build_curve_points(raw: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if raw.is_empty() {
        return vec![[0.0, 0.0], [1.0, 1.0]];
    }
    let mut pts = raw.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));

    // Deduplicate identical x coordinates keeping the last point
    let mut dedup: Vec<[f32; 2]> = Vec::with_capacity(pts.len() + 2);
    for p in pts {
        if let Some(last) = dedup.last_mut()
            && (last[0] - p[0]).abs() < 1e-4
        {
            *last = p;
            continue;
        }
        dedup.push(p);
    }

    if dedup.first().map(|p| p[0]).unwrap_or(1.0) > 1e-4 {
        dedup.insert(0, [0.0, 0.0]);
    }
    if dedup.last().map(|p| p[0]).unwrap_or(0.0) < 1.0 - 1e-4 {
        dedup.push([1.0, 1.0]);
    }
    dedup
}

/// Fritsch-Carlson monotone cubic Hermite interpolation (prevents unnatural curve overshoot).
fn eval_monotone_cubic(pts: &[[f32; 2]], x: f32) -> f32 {
    let n = pts.len();
    if n == 0 {
        return x;
    }
    if n == 1 || x <= pts[0][0] {
        return pts[0][1].clamp(0.0, 1.0);
    }
    if x >= pts[n - 1][0] {
        return pts[n - 1][1].clamp(0.0, 1.0);
    }
    if n == 2 {
        let t = (x - pts[0][0]) / (pts[1][0] - pts[0][0]).max(1e-6);
        return (pts[0][1] + (pts[1][1] - pts[0][1]) * t).clamp(0.0, 1.0);
    }

    let mut d = vec![0.0f32; n - 1];
    let mut h = vec![0.0f32; n - 1];
    for i in 0..(n - 1) {
        h[i] = (pts[i + 1][0] - pts[i][0]).max(1e-6);
        d[i] = (pts[i + 1][1] - pts[i][1]) / h[i];
    }

    let mut m = vec![0.0f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..(n - 1) {
        if d[i - 1] * d[i] <= 0.0 {
            m[i] = 0.0;
        } else {
            m[i] = 0.5 * (d[i - 1] + d[i]);
        }
    }

    // Fritsch-Carlson monotonicity limiter
    for i in 0..(n - 1) {
        if d[i].abs() < 1e-6 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let a = m[i] / d[i];
            let b = m[i + 1] / d[i];
            let s2 = a * a + b * b;
            if s2 > 9.0 {
                let tau = 3.0 / s2.sqrt();
                m[i] = tau * a * d[i];
                m[i + 1] = tau * b * d[i];
            }
        }
    }

    // Locate segment
    let mut seg = 0usize;
    for i in 0..(n - 1) {
        if x >= pts[i][0] && x <= pts[i + 1][0] {
            seg = i;
            break;
        }
    }

    let t = (x - pts[seg][0]) / h[seg];
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    (h00 * pts[seg][1] + h10 * h[seg] * m[seg] + h01 * pts[seg + 1][1] + h11 * h[seg] * m[seg + 1])
        .clamp(0.0, 1.0)
}

/// Standard Lightroom 8-band HSL anchor hues in degrees.
pub const HSL_BAND_ANCHORS: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 315.0];

/// Compute output dimensions and inscribed auto-crop scale for [`GeometryPipeline`].
#[derive(Debug, Clone, Copy)]
pub struct ResolvedGeometry {
    pub out_w: u32,
    pub out_h: u32,
    pub crop_x: f32,
    pub crop_y: f32,
    pub crop_w: f32,
    pub crop_h: f32,
    /// Quarter-turns clockwise normalized to `{0, 1, 2, 3}`.
    pub rot_quadrants: u32,
    pub cos_theta: f32,
    pub sin_theta: f32,
    /// Zoom factor `<= 1.0` applied to source offsets so rotated image stays inside frame.
    pub inv_zoom: f32,
    pub flip_h: bool,
    pub flip_v: bool,
}

impl ResolvedGeometry {
    /// Inverse geometry shared by rendering and matched before/after measurements.
    /// Aspect is the rotated source width divided by its height, before cropping.
    pub fn source_uv(&self, u_out: f32, v_out: f32, aspect: f32) -> (f32, f32) {
        let u_crop = self.crop_x + u_out * self.crop_w;
        let v_crop = self.crop_y + v_out * self.crop_h;

        // 2. Inverse straighten rotation around center (0.5, 0.5) with aspect correction
        let dx = (u_crop - 0.5) * self.inv_zoom * aspect;
        let dy = (v_crop - 0.5) * self.inv_zoom;
        // Inverse of clockwise theta is counter-clockwise (-theta)
        let rx = dx * self.cos_theta + dy * self.sin_theta;
        let ry = -dx * self.sin_theta + dy * self.cos_theta;
        let mut u_rot = rx / aspect + 0.5;
        let mut v_rot = ry + 0.5;

        // 3. Flips in rotated frame
        if self.flip_h {
            u_rot = 1.0 - u_rot;
        }
        if self.flip_v {
            v_rot = 1.0 - v_rot;
        }

        // 4. Inverse quarter-turn rotation back to source UV
        match self.rot_quadrants {
            1 => (v_rot, 1.0 - u_rot),       // 90° CW -> inverse is 90° CCW
            2 => (1.0 - u_rot, 1.0 - v_rot), // 180°
            3 => (1.0 - v_rot, u_rot),       // 270° CW -> inverse is 90° CW
            _ => (u_rot, v_rot),
        }
    }

    pub fn from_recipe(src_w: u32, src_h: u32, g: &GeometryPipeline) -> Self {
        let rot_quadrants = (g.rotate_90.rem_euclid(360) / 90) as u32;
        let (rot_w, rot_h) = if rot_quadrants % 2 == 1 {
            (src_h, src_w)
        } else {
            (src_w, src_h)
        };

        let (crop_x, crop_y, crop_w, crop_h) = match g.crop {
            Some(c) => (c.x, c.y, c.width, c.height),
            None => (0.0, 0.0, 1.0, 1.0),
        };

        let out_w = ((rot_w as f32 * crop_w).round() as u32).max(1);
        let out_h = ((rot_h as f32 * crop_h).round() as u32).max(1);

        let rad = g.straighten_deg.to_radians();
        let cos_theta = rad.cos();
        let sin_theta = rad.sin();

        let inv_zoom = if g.auto_crop_straighten && g.straighten_deg.abs() > 1e-4 {
            let a = rad.abs();
            let aspect = (rot_w as f32 / rot_h as f32).max(rot_h as f32 / rot_w as f32);
            // Largest axis-aligned inscribed rectangle of same aspect ratio inside rotated rect
            1.0 / (a.cos() + a.sin() * aspect)
        } else {
            1.0
        };

        Self {
            out_w,
            out_h,
            crop_x,
            crop_y,
            crop_w,
            crop_h,
            rot_quadrants,
            cos_theta,
            sin_theta,
            inv_zoom,
            flip_h: g.flip_horizontal,
            flip_v: g.flip_vertical,
        }
    }
}

/// Deterministic PCG-like integer hash matching WGSL `pcg_hash` bit-for-bit.
#[inline]
pub fn pcg_hash(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let shift = (state >> 28).wrapping_add(4);
    let word = ((state >> shift) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Convert a `u32` hash into a zero-mean float in `[-1.0, +1.0]`.
#[inline]
pub fn hash_to_signed_f32(h: u32) -> f32 {
    ((h & 0x00ff_ffff) as f32 / 16_777_215.0) * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tone_curve_identity_and_s_curve_behave_monotonically() {
        let id = BakedToneCurve::from_recipe(&ToneCurve::default());
        assert!(!id.active);
        assert!((id.sample_channel(0.5, 0) - 0.5).abs() < 1e-5);

        let mut tc = ToneCurve::default();
        tc.rgb = vec![[0.0, 0.04], [0.25, 0.20], [0.75, 0.82], [1.0, 0.98]];
        let baked = BakedToneCurve::from_recipe(&tc);
        assert!(baked.active);
        // Matte black lift at 0.0 -> 0.04
        assert!((baked.sample_channel(0.0, 0) - 0.04).abs() < 1e-3);
        // S-curve deepens 0.25 and brightens 0.75
        assert!(baked.sample_channel(0.25, 0) < 0.22);
        assert!(baked.sample_channel(0.75, 0) > 0.80);
        // Monotonic across entire domain
        for i in 1..TONE_CURVE_LUT_LEN {
            assert!(baked.table[i][0] >= baked.table[i - 1][0] - 1e-5);
        }
    }
}
