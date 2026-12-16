//! O(N) edge-preserving spatial filters for proxy-to-full-res mask alignment.
//!
//! Implements the **Guided Image Filter** (He et al., ECCV 2010 / TPAMI 2013) via
//! separable O(N) sliding-window box filters, allowing a 512x512 semantic skin mask
//! to snap cleanly to full-resolution hair/eyelash/jawline edges.

use luminars_core::{LinearImage, MaskBuffer, Result};
use rayon::prelude::*;

const PARALLEL_PIXEL_THRESHOLD: usize = 16_384;

#[inline]
fn box_filter_row(row: &[f32], out_row: &mut [f32], radius: usize) {
    let width = row.len();
    let r = radius as isize;
    let w = width as isize;
    let inv = 1.0 / (2 * radius + 1) as f32;

    let mut acc = 0.0f32;
    for dx in -r..=r {
        let idx = dx.clamp(0, w - 1) as usize;
        acc += row[idx];
    }
    out_row[0] = acc * inv;

    for x in 1..width {
        let add_idx = ((x as isize) + r).clamp(0, w - 1) as usize;
        let sub_idx = ((x as isize) - r - 1).clamp(0, w - 1) as usize;
        acc += row[add_idx] - row[sub_idx];
        out_row[x] = acc * inv;
    }
}

#[inline]
fn box_filter_vertical_band(
    horiz: &[f32],
    out_band: &mut [f32],
    width: usize,
    height: usize,
    y_start: usize,
    radius: usize,
) {
    let band_h = out_band.len() / width;
    if band_h == 0 {
        return;
    }
    let r = radius as isize;
    let h = height as isize;
    let inv = 1.0 / (2 * radius + 1) as f32;

    // Row-wide running accumulator stays in L1 cache and vectorizes cleanly with SIMD.
    let mut acc = vec![0.0f32; width];
    let y0 = y_start as isize;
    for dy in -r..=r {
        let idx = (y0 + dy).clamp(0, h - 1) as usize;
        let src_row = &horiz[idx * width..(idx + 1) * width];
        for x in 0..width {
            acc[x] += src_row[x];
        }
    }
    let first_out = &mut out_band[0..width];
    for x in 0..width {
        first_out[x] = acc[x] * inv;
    }

    for local_y in 1..band_h {
        let y = (y_start + local_y) as isize;
        let add_y = (y + r).clamp(0, h - 1) as usize;
        let sub_y = (y - r - 1).clamp(0, h - 1) as usize;
        let add_row = &horiz[add_y * width..(add_y + 1) * width];
        let sub_row = &horiz[sub_y * width..(sub_y + 1) * width];
        let out_row = &mut out_band[local_y * width..(local_y + 1) * width];
        for x in 0..width {
            acc[x] += add_row[x] - sub_row[x];
            out_row[x] = acc[x] * inv;
        }
    }
}

/// Fast O(N) separable box filter on a single-channel `f32` buffer.
pub fn box_filter(src: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || width == 0 || height == 0 {
        return src.to_vec();
    }

    let n = width * height;
    let mut horiz = vec![0.0f32; n];
    let mut out = vec![0.0f32; n];

    if n >= PARALLEL_PIXEL_THRESHOLD {
        horiz
            .par_chunks_mut(width)
            .zip(src.par_chunks(width))
            .for_each(|(out_row, row)| box_filter_row(row, out_row, radius));

        let threads = rayon::current_num_threads().max(1);
        let band_rows = height.div_ceil(threads).max(64);
        out.par_chunks_mut(width * band_rows)
            .enumerate()
            .for_each(|(band_idx, out_band)| {
                let y_start = band_idx * band_rows;
                box_filter_vertical_band(&horiz, out_band, width, height, y_start, radius);
            });
    } else {
        for y in 0..height {
            box_filter_row(
                &src[y * width..(y + 1) * width],
                &mut horiz[y * width..(y + 1) * width],
                radius,
            );
        }
        box_filter_vertical_band(&horiz, &mut out, width, height, 0, radius);
    }

    out
}

/// Precomputed guidance statistics (`mean_I` and `1 / (var_I + eps)`) reusable across RGB channels.
pub struct GuidedGuidanceStats {
    pub width: u32,
    pub height: u32,
    mean_i: Vec<f32>,
    inv_var_eps: Vec<f32>,
}

impl GuidedGuidanceStats {
    pub fn new(guidance: &MaskBuffer, radius: usize, eps: f32) -> Self {
        let w = guidance.width as usize;
        let h = guidance.height as usize;
        let n = w * h;
        let mean_i = box_filter(&guidance.data, w, h, radius);
        let ii: Vec<f32> = if n >= PARALLEL_PIXEL_THRESHOLD {
            guidance.data.par_iter().map(|&gv| gv * gv).collect()
        } else {
            guidance.data.iter().map(|&gv| gv * gv).collect()
        };
        let mean_ii = box_filter(&ii, w, h, radius);
        let inv_var_eps: Vec<f32> = if n >= PARALLEL_PIXEL_THRESHOLD {
            mean_ii
                .par_iter()
                .zip(mean_i.par_iter())
                .map(|(&mii, &mi)| 1.0 / ((mii - mi * mi).max(0.0) + eps))
                .collect()
        } else {
            mean_ii
                .iter()
                .zip(mean_i.iter())
                .map(|(&mii, &mi)| 1.0 / ((mii - mi * mi).max(0.0) + eps))
                .collect()
        };
        Self {
            width: guidance.width,
            height: guidance.height,
            mean_i,
            inv_var_eps,
        }
    }

    pub fn filter(&self, guidance: &MaskBuffer, input: &MaskBuffer, radius: usize) -> Result<MaskBuffer> {
        assert_eq!(guidance.width, input.width);
        assert_eq!(guidance.height, input.height);
        assert_eq!(self.width, guidance.width);
        assert_eq!(self.height, guidance.height);

        let w = guidance.width as usize;
        let h = guidance.height as usize;
        let n = w * h;

        let mean_p = box_filter(&input.data, w, h, radius);
        let ip: Vec<f32> = if n >= PARALLEL_PIXEL_THRESHOLD {
            guidance
                .data
                .par_iter()
                .zip(input.data.par_iter())
                .map(|(&gv, &pv)| gv * pv)
                .collect()
        } else {
            guidance
                .data
                .iter()
                .zip(input.data.iter())
                .map(|(&gv, &pv)| gv * pv)
                .collect()
        };
        let mean_ip = box_filter(&ip, w, h, radius);

        let mut a = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        if n >= PARALLEL_PIXEL_THRESHOLD {
            a.par_iter_mut()
                .zip(b.par_iter_mut())
                .enumerate()
                .for_each(|(idx, (av_out, bv_out))| {
                    let mi = self.mean_i[idx];
                    let mp = mean_p[idx];
                    let av = (mean_ip[idx] - mi * mp) * self.inv_var_eps[idx];
                    *av_out = av;
                    *bv_out = mp - av * mi;
                });
        } else {
            for idx in 0..n {
                let mi = self.mean_i[idx];
                let mp = mean_p[idx];
                let av = (mean_ip[idx] - mi * mp) * self.inv_var_eps[idx];
                a[idx] = av;
                b[idx] = mp - av * mi;
            }
        }

        let mean_a = box_filter(&a, w, h, radius);
        let mean_b = box_filter(&b, w, h, radius);

        let q: Vec<f32> = if n >= PARALLEL_PIXEL_THRESHOLD {
            (0..n)
                .into_par_iter()
                .map(|idx| (mean_a[idx] * guidance.data[idx] + mean_b[idx]).clamp(0.0, 1.0))
                .collect()
        } else {
            (0..n)
                .map(|idx| (mean_a[idx] * guidance.data[idx] + mean_b[idx]).clamp(0.0, 1.0))
                .collect()
        };

        Ok(MaskBuffer {
            width: guidance.width,
            height: guidance.height,
            data: q,
        })
    }
}

/// Apply a grayscale Guided Filter using `guidance` (`I`) to refine `input` (`p`).
///
/// - `radius`: window radius in pixels (scales with resolution).
/// - `eps`: regularization parameter (e.g., `1e-3`..`1e-2`); smaller preserves sharper edges.
pub fn guided_filter(guidance: &MaskBuffer, input: &MaskBuffer, radius: usize, eps: f32) -> Result<MaskBuffer> {
    assert_eq!(guidance.width, input.width);
    assert_eq!(guidance.height, input.height);
    let stats = GuidedGuidanceStats::new(guidance, radius, eps);
    stats.filter(guidance, input, radius)
}

/// Upsample a coarse proxy mask to match `target` resolution and refine its boundaries
/// against `target`'s luminance edges via Guided Filter.
pub fn guided_filter_upsample(
    coarse_mask: &MaskBuffer,
    target: &LinearImage,
    radius_ratio: f32,
    eps: f32,
) -> Result<MaskBuffer> {
    let upsampled = if coarse_mask.width == target.width && coarse_mask.height == target.height {
        coarse_mask.clone()
    } else {
        coarse_mask.resize_bilinear(target.width, target.height)?
    };
    let guidance = target.to_luma_mask();
    let radius = ((target.short_edge() as f32 * radius_ratio).round() as usize).clamp(2, 64);
    guided_filter(&guidance, &upsampled, radius, eps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guided_filter_preserves_sharp_step_edge() {
        let w = 32u32;
        let h = 16u32;
        let mut guide = vec![0.0f32; (w * h) as usize];
        let mut noisy = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let right = x >= 16;
                guide[idx] = if right { 0.9 } else { 0.1 };
                // Slightly blurred / misaligned coarse mask near the boundary
                noisy[idx] = if x >= 18 {
                    1.0
                } else if x >= 14 {
                    0.5
                } else {
                    0.0
                };
            }
        }
        let g = MaskBuffer { width: w, height: h, data: guide };
        let p = MaskBuffer { width: w, height: h, data: noisy };
        let refined = guided_filter(&g, &p, 4, 1e-3).unwrap();

        // Left of edge should snap low, right of edge should snap high
        let left_val = refined.data[(8 * w + 15) as usize];
        let right_val = refined.data[(8 * w + 16) as usize];
        assert!(right_val - left_val > 0.4, "edge contrast too weak: {left_val} vs {right_val}");
    }
}
