//! O(N) edge-preserving spatial filters for proxy-to-full-res mask alignment.
//!
//! Implements the **Guided Image Filter** (He et al., ECCV 2010 / TPAMI 2013) via
//! separable O(N) sliding-window box filters, allowing a 512x512 semantic skin mask
//! to snap cleanly to full-resolution hair/eyelash/jawline edges.

use luminars_core::{LinearImage, MaskBuffer, Result};

/// Fast O(N) separable box filter on a single-channel `f32` buffer.
pub fn box_filter(src: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || width == 0 || height == 0 {
        return src.to_vec();
    }

    let mut horiz = vec![0.0f32; width * height];
    let r = radius as isize;
    let w = width as isize;
    let h = height as isize;

    // Horizontal pass with running sum
    for y in 0..height {
        let row = &src[y * width..(y + 1) * width];
        let out_row = &mut horiz[y * width..(y + 1) * width];

        let mut acc = 0.0f32;
        for dx in -r..=r {
            let idx = dx.clamp(0, w - 1) as usize;
            acc += row[idx];
        }
        let inv = 1.0 / (2 * radius + 1) as f32;
        out_row[0] = acc * inv;

        for x in 1..width {
            let add_idx = ((x as isize) + r).clamp(0, w - 1) as usize;
            let sub_idx = ((x as isize) - r - 1).clamp(0, w - 1) as usize;
            acc += row[add_idx] - row[sub_idx];
            out_row[x] = acc * inv;
        }
    }

    // Vertical pass with running sum
    let mut out = vec![0.0f32; width * height];
    let inv = 1.0 / (2 * radius + 1) as f32;
    for x in 0..width {
        let mut acc = 0.0f32;
        for dy in -r..=r {
            let idx = dy.clamp(0, h - 1) as usize;
            acc += horiz[idx * width + x];
        }
        out[x] = acc * inv;

        for y in 1..height {
            let add_y = ((y as isize) + r).clamp(0, h - 1) as usize;
            let sub_y = ((y as isize) - r - 1).clamp(0, h - 1) as usize;
            acc += horiz[add_y * width + x] - horiz[sub_y * width + x];
            out[y * width + x] = acc * inv;
        }
    }

    out
}

/// Apply a grayscale Guided Filter using `guidance` (`I`) to refine `input` (`p`).
///
/// - `radius`: window radius in pixels (scales with resolution).
/// - `eps`: regularization parameter (e.g., `1e-3`..`1e-2`); smaller preserves sharper edges.
pub fn guided_filter(guidance: &MaskBuffer, input: &MaskBuffer, radius: usize, eps: f32) -> Result<MaskBuffer> {
    assert_eq!(guidance.width, input.width);
    assert_eq!(guidance.height, input.height);

    let w = guidance.width as usize;
    let h = guidance.height as usize;
    let n = w * h;

    let mean_i = box_filter(&guidance.data, w, h, radius);
    let mean_p = box_filter(&input.data, w, h, radius);

    let mut ii = Vec::with_capacity(n);
    let mut ip = Vec::with_capacity(n);
    for idx in 0..n {
        let gv = guidance.data[idx];
        ii.push(gv * gv);
        ip.push(gv * input.data[idx]);
    }

    let mean_ii = box_filter(&ii, w, h, radius);
    let mean_ip = box_filter(&ip, w, h, radius);

    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for idx in 0..n {
        let var_i = (mean_ii[idx] - mean_i[idx] * mean_i[idx]).max(0.0);
        let cov_ip = mean_ip[idx] - mean_i[idx] * mean_p[idx];
        let av = cov_ip / (var_i + eps);
        let bv = mean_p[idx] - av * mean_i[idx];
        a.push(av);
        b.push(bv);
    }

    let mean_a = box_filter(&a, w, h, radius);
    let mean_b = box_filter(&b, w, h, radius);

    let mut q = Vec::with_capacity(n);
    for idx in 0..n {
        q.push((mean_a[idx] * guidance.data[idx] + mean_b[idx]).clamp(0.0, 1.0));
    }

    Ok(MaskBuffer {
        width: guidance.width,
        height: guidance.height,
        data: q,
    })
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
