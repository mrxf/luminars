//! MediaPipe BlazeFace short-range (128x128, 896-anchor) Stage 0 face detector.
//!
//! Enables reliable small-face detection on full-body portraits and true multi-face
//! detection on group photos before running ROI-cropped BiSeNet and FaceMesh.

use crate::bisenet::TensorLayout;
use luminars_core::color::linear_to_srgb;
use luminars_core::{LinearImage, NormalizedRect};

pub const BLAZEFACE_INPUT_SIZE: u32 = 128;
pub const BLAZEFACE_NUM_ANCHORS: usize = 896;

/// Letterbox transform metadata needed to map 128x128 detector boxes back to `[0, 1]` image space.
#[derive(Debug, Clone, Copy)]
pub struct LetterboxInfo {
    pub img_w: f32,
    pub img_h: f32,
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

/// One detected face bounding box in normalized `[0, 1]` image coordinates.
#[derive(Debug, Clone, Copy)]
pub struct BlazeFaceDetection {
    pub confidence: f32,
    pub bbox: NormalizedRect,
}

/// Preprocess a linear image into a letterboxed 128x128 RGB tensor normalized to `[-1.0, 1.0]`.
pub fn preprocess_blazeface(
    proxy: &LinearImage,
    layout: TensorLayout,
) -> (Vec<f32>, LetterboxInfo) {
    let size = BLAZEFACE_INPUT_SIZE as usize;
    let img_w = proxy.width as f32;
    let img_h = proxy.height as f32;
    let scale = (BLAZEFACE_INPUT_SIZE as f32) / img_w.max(img_h).max(1.0);
    let pad_x = (BLAZEFACE_INPUT_SIZE as f32 - img_w * scale) * 0.5;
    let pad_y = (BLAZEFACE_INPUT_SIZE as f32 - img_h * scale) * 0.5;

    let hw = size * size;
    let mut tensor = vec![-1.0f32; 3 * hw]; // zero-padded black -> -1.0 in [-1, 1]

    for y in 0..size {
        let src_y = (y as f32 + 0.5 - pad_y) / scale - 0.5;
        if src_y < -0.5 || src_y > img_h - 0.5 {
            continue;
        }
        for x in 0..size {
            let src_x = (x as f32 + 0.5 - pad_x) / scale - 0.5;
            if src_x < -0.5 || src_x > img_w - 0.5 {
                continue;
            }
            let px = proxy.sample_bilinear(src_x, src_y);
            let r = linear_to_srgb(px[0]) * 2.0 - 1.0;
            let g = linear_to_srgb(px[1]) * 2.0 - 1.0;
            let b = linear_to_srgb(px[2]) * 2.0 - 1.0;
            let idx = y * size + x;
            match layout {
                TensorLayout::Nchw => {
                    tensor[idx] = r;
                    tensor[hw + idx] = g;
                    tensor[2 * hw + idx] = b;
                }
                TensorLayout::Nhwc => {
                    let base = idx * 3;
                    tensor[base] = r;
                    tensor[base + 1] = g;
                    tensor[base + 2] = b;
                }
            }
        }
    }

    (
        tensor,
        LetterboxInfo {
            img_w,
            img_h,
            scale,
            pad_x,
            pad_y,
        },
    )
}

/// Generate the 896 MediaPipe short-range SSD anchor centers `(ax, ay)` in `[0, 1]`.
pub fn generate_blazeface_anchors() -> Vec<[f32; 2]> {
    let mut anchors = Vec::with_capacity(BLAZEFACE_NUM_ANCHORS);
    // Stride 8 -> 16x16x2 = 512; Stride 16 (3 stacked layers) -> 8x8x6 = 384; total = 896
    for (stride, repeats) in [(8usize, 2usize), (16usize, 6usize)] {
        let cells = (BLAZEFACE_INPUT_SIZE as usize) / stride;
        for y in 0..cells {
            let cy = (y as f32 + 0.5) / cells as f32;
            for x in 0..cells {
                let cx = (x as f32 + 0.5) / cells as f32;
                for _ in 0..repeats {
                    anchors.push([cx, cy]);
                }
            }
        }
    }
    anchors
}

/// Decode BlazeFace raw regressors (`896 * 16`) and score logits (`896`) with MediaPipe weighted NMS.
pub fn postprocess_blazeface(
    regressors: &[f32],
    logits: &[f32],
    letterbox: LetterboxInfo,
    score_threshold: f32,
    iou_threshold: f32,
) -> Vec<BlazeFaceDetection> {
    if regressors.len() < BLAZEFACE_NUM_ANCHORS * 16 || logits.len() < BLAZEFACE_NUM_ANCHORS {
        return Vec::new();
    }
    let anchors = generate_blazeface_anchors();
    let inv_size = 1.0 / (BLAZEFACE_INPUT_SIZE as f32);

    // Candidate row: (score, cx, cy, w, h) in 128x128 normalized coordinates
    let mut candidates: Vec<[f32; 5]> = Vec::new();
    for (i, &[ax, ay]) in anchors.iter().enumerate() {
        let logit = logits[i].clamp(-80.0, 80.0);
        let score = 1.0 / (1.0 + (-logit).exp());
        if score < score_threshold {
            continue;
        }
        let base = i * 16;
        let cx = regressors[base] * inv_size + ax;
        let cy = regressors[base + 1] * inv_size + ay;
        let w = (regressors[base + 2] * inv_size).abs();
        let h = (regressors[base + 3] * inv_size).abs();
        if w > 1e-4 && h > 1e-4 {
            candidates.push([score, cx, cy, w, h]);
        }
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    // Sort descending by confidence
    candidates.sort_by(|a, b| b[0].total_cmp(&a[0]));

    // MediaPipe weighted NMS
    let mut blended: Vec<[f32; 5]> = Vec::new();
    while !candidates.is_empty() {
        let top = candidates[0];
        let mut keep_next = Vec::new();
        let mut w_sum = 0.0f32;
        let mut acc = [0.0f32; 4];

        for c in candidates {
            if box_iou(top, c) > iou_threshold {
                let s = c[0];
                w_sum += s;
                acc[0] += c[1] * s;
                acc[1] += c[2] * s;
                acc[2] += c[3] * s;
                acc[3] += c[4] * s;
            } else {
                keep_next.push(c);
            }
        }
        if w_sum > 1e-6 {
            blended.push([
                top[0],
                acc[0] / w_sum,
                acc[1] / w_sum,
                acc[2] / w_sum,
                acc[3] / w_sum,
            ]);
        }
        candidates = keep_next;
    }

    // Unletterbox into normalized [0, 1] image coordinates
    let size = BLAZEFACE_INPUT_SIZE as f32;
    let mut out: Vec<BlazeFaceDetection> = blended
        .into_iter()
        .filter_map(|[score, cx_n, cy_n, w_n, h_n]| {
            let cx_px = (cx_n * size - letterbox.pad_x) / letterbox.scale;
            let cy_px = (cy_n * size - letterbox.pad_y) / letterbox.scale;
            let bw_px = (w_n * size) / letterbox.scale;
            let bh_px = (h_n * size) / letterbox.scale;

            let x0 = ((cx_px - bw_px * 0.5) / letterbox.img_w).clamp(0.0, 1.0);
            let y0 = ((cy_px - bh_px * 0.5) / letterbox.img_h).clamp(0.0, 1.0);
            let x1 = ((cx_px + bw_px * 0.5) / letterbox.img_w).clamp(0.0, 1.0);
            let y1 = ((cy_px + bh_px * 0.5) / letterbox.img_h).clamp(0.0, 1.0);
            let width = x1 - x0;
            let height = y1 - y0;
            if width < 0.015 || height < 0.015 {
                return None;
            }
            Some(BlazeFaceDetection {
                confidence: score,
                bbox: NormalizedRect {
                    x: x0,
                    y: y0,
                    width,
                    height,
                },
            })
        })
        .collect();

    // Deterministic left-to-right ordering for stable subject IDs (face_0, face_1, ...)
    out.sort_by(|a, b| a.bbox.x.total_cmp(&b.bbox.x));
    out
}

fn box_iou(a: [f32; 5], b: [f32; 5]) -> f32 {
    let ax1 = a[1] - a[3] * 0.5;
    let ay1 = a[2] - a[4] * 0.5;
    let ax2 = a[1] + a[3] * 0.5;
    let ay2 = a[2] + a[4] * 0.5;

    let bx1 = b[1] - b[3] * 0.5;
    let by1 = b[2] - b[4] * 0.5;
    let bx2 = b[1] + b[3] * 0.5;
    let by2 = b[2] + b[4] * 0.5;

    let ix1 = ax1.max(bx1);
    let iy1 = ay1.max(by1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let union = a[3] * a[4] + b[3] * b[4] - inter;
    if union <= 1e-9 {
        0.0
    } else {
        inter / union
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blazeface_anchor_count_and_weighted_nms_work() {
        let anchors = generate_blazeface_anchors();
        assert_eq!(anchors.len(), BLAZEFACE_NUM_ANCHORS);

        let mut regs = vec![0.0f32; BLAZEFACE_NUM_ANCHORS * 16];
        let mut logits = vec![-10.0f32; BLAZEFACE_NUM_ANCHORS];

        // Activate two overlapping anchors near center
        let idx0 = 200usize;
        logits[idx0] = 6.0;
        regs[idx0 * 16 + 2] = 24.0;
        regs[idx0 * 16 + 3] = 28.0;

        logits[idx0 + 1] = 4.0;
        regs[(idx0 + 1) * 16 + 2] = 26.0;
        regs[(idx0 + 1) * 16 + 3] = 30.0;

        let lb = LetterboxInfo {
            img_w: 512.0,
            img_h: 512.0,
            scale: 0.25,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let dets = postprocess_blazeface(&regs, &logits, lb, 0.5, 0.3);
        assert_eq!(dets.len(), 1, "overlapping detections should merge via weighted NMS");
        assert!(dets[0].confidence > 0.99);
        assert!(dets[0].bbox.width > 0.15);
    }
}
