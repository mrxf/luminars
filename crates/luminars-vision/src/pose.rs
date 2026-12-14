//! YOLOv8-Pose (640x640, COCO-17 keypoints) multi-person body skeleton detector.
//!
//! Decodes `[1, 56, 8400]` (or `[1, 8400, 56]`) outputs into normalized [`BodyPose`]
//! skeletons sorted left-to-right for semantic body reshaping and posture refinement.

use crate::bisenet::TensorLayout;
use luminars_core::color::linear_to_srgb;
use luminars_core::{BodyKeypoint, BodyPose, LinearImage, NormalizedRect};

pub const POSE_INPUT_SIZE: u32 = 640;
pub const POSE_NUM_KEYPOINTS: usize = 17;
pub const POSE_CHANNELS: usize = 56; // 4 bbox + 1 score + 17*3 keypoints

#[derive(Debug, Clone, Copy)]
pub struct PoseLetterbox {
    pub img_w: f32,
    pub img_h: f32,
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

/// Preprocess a linear image into a 640x640 YOLO-letterboxed RGB `[0, 1]` tensor.
pub fn preprocess_yolov8_pose(
    proxy: &LinearImage,
    input_size: u32,
    layout: TensorLayout,
) -> (Vec<f32>, PoseLetterbox) {
    let size = input_size as usize;
    let img_w = proxy.width as f32;
    let img_h = proxy.height as f32;
    let scale = (input_size as f32) / img_w.max(img_h).max(1.0);
    let pad_x = ((input_size as f32 - img_w * scale) * 0.5).floor();
    let pad_y = ((input_size as f32 - img_h * scale) * 0.5).floor();

    let hw = size * size;
    let pad_val = 114.0 / 255.0;
    let mut tensor = vec![pad_val; 3 * hw];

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
            let r = linear_to_srgb(px[0]);
            let g = linear_to_srgb(px[1]);
            let b = linear_to_srgb(px[2]);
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
        PoseLetterbox {
            img_w,
            img_h,
            scale,
            pad_x,
            pad_y,
        },
    )
}

/// Decode YOLOv8-Pose output (`[1, 56, N]` or `[1, N, 56]`) into normalized [`BodyPose`] list.
pub fn postprocess_yolov8_pose(
    raw: &[f32],
    dim1: usize,
    dim2: usize,
    lb: PoseLetterbox,
    score_threshold: f32,
    iou_threshold: f32,
) -> Vec<BodyPose> {
    // Detect whether tensor is [1, 56, N] (channels-first, standard Ultralytics) or [1, N, 56]
    let (channels_first, num_preds) = if dim1 == POSE_CHANNELS {
        (true, dim2)
    } else if dim2 == POSE_CHANNELS {
        (false, dim1)
    } else {
        return Vec::new();
    };
    if raw.len() < num_preds * POSE_CHANNELS {
        return Vec::new();
    }

    let get = |c: usize, i: usize| -> f32 {
        if channels_first {
            raw[c * num_preds + i]
        } else {
            raw[i * POSE_CHANNELS + c]
        }
    };

    struct Candidate {
        score: f32,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
        kps: Vec<BodyKeypoint>,
    }

    let mut cands = Vec::new();
    for i in 0..num_preds {
        let score = get(4, i);
        if score < score_threshold {
            continue;
        }
        let cx = get(0, i);
        let cy = get(1, i);
        let w = get(2, i).abs();
        let h = get(3, i).abs();
        if w < 8.0 || h < 8.0 {
            continue;
        }

        let mut kps = Vec::with_capacity(POSE_NUM_KEYPOINTS);
        for k in 0..POSE_NUM_KEYPOINTS {
            let kx = ((get(5 + k * 3, i) - lb.pad_x) / lb.scale / lb.img_w).clamp(0.0, 1.0);
            let ky = ((get(5 + k * 3 + 1, i) - lb.pad_y) / lb.scale / lb.img_h).clamp(0.0, 1.0);
            let kc = get(5 + k * 3 + 2, i).clamp(0.0, 1.0);
            kps.push(BodyKeypoint {
                x: kx,
                y: ky,
                confidence: kc,
            });
        }
        cands.push(Candidate {
            score,
            cx,
            cy,
            w,
            h,
            kps,
        });
    }

    cands.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Greedy NMS
    let mut kept: Vec<Candidate> = Vec::new();
    for c in cands {
        let suppressed = kept.iter().any(|k| {
            let ax1 = k.cx - k.w * 0.5;
            let ay1 = k.cy - k.h * 0.5;
            let ax2 = k.cx + k.w * 0.5;
            let ay2 = k.cy + k.h * 0.5;
            let bx1 = c.cx - c.w * 0.5;
            let by1 = c.cy - c.h * 0.5;
            let bx2 = c.cx + c.w * 0.5;
            let by2 = c.cy + c.h * 0.5;
            let inter = (ax2.min(bx2) - ax1.max(bx1)).max(0.0)
                * (ay2.min(by2) - ay1.max(by1)).max(0.0);
            let union = k.w * k.h + c.w * c.h - inter;
            union > 1e-6 && (inter / union) > iou_threshold
        });
        if !suppressed {
            kept.push(c);
        }
    }

    let mut bodies: Vec<BodyPose> = kept
        .into_iter()
        .map(|c| {
            let x0 = ((c.cx - c.w * 0.5 - lb.pad_x) / lb.scale / lb.img_w).clamp(0.0, 1.0);
            let y0 = ((c.cy - c.h * 0.5 - lb.pad_y) / lb.scale / lb.img_h).clamp(0.0, 1.0);
            let x1 = ((c.cx + c.w * 0.5 - lb.pad_x) / lb.scale / lb.img_w).clamp(0.0, 1.0);
            let y1 = ((c.cy + c.h * 0.5 - lb.pad_y) / lb.scale / lb.img_h).clamp(0.0, 1.0);
            BodyPose {
                index: 0,
                confidence: c.score,
                bbox: NormalizedRect {
                    x: x0,
                    y: y0,
                    width: (x1 - x0).max(1e-4),
                    height: (y1 - y0).max(1e-4),
                },
                keypoints: c.kps,
            }
        })
        .collect();

    bodies.sort_by(|a, b| a.bbox.x.total_cmp(&b.bbox.x));
    for (idx, b) in bodies.iter_mut().enumerate() {
        b.index = idx;
    }
    bodies
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yolov8_pose_decodes_channels_first_and_runs_nms() {
        let n = 4usize;
        let mut raw = vec![0.0f32; POSE_CHANNELS * n];
        // Candidate 0: high score person centered at (320, 320), size 200x500
        raw[0 * n + 0] = 320.0;
        raw[1 * n + 0] = 320.0;
        raw[2 * n + 0] = 200.0;
        raw[3 * n + 0] = 500.0;
        raw[4 * n + 0] = 0.92;
        // Left shoulder (kp 5) at (280, 180)
        raw[(5 + 5 * 3) * n + 0] = 280.0;
        raw[(5 + 5 * 3 + 1) * n + 0] = 180.0;
        raw[(5 + 5 * 3 + 2) * n + 0] = 0.95;

        // Candidate 1: overlapping lower-score duplicate -> should be suppressed by NMS
        raw[0 * n + 1] = 322.0;
        raw[1 * n + 1] = 320.0;
        raw[2 * n + 1] = 200.0;
        raw[3 * n + 1] = 500.0;
        raw[4 * n + 1] = 0.70;

        let lb = PoseLetterbox {
            img_w: 640.0,
            img_h: 640.0,
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let bodies = postprocess_yolov8_pose(&raw, POSE_CHANNELS, n, lb, 0.35, 0.45);
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0].keypoints.len(), 17);
        let ls = bodies[0].kp(luminars_core::coco_kp::LEFT_SHOULDER, 0.5).unwrap();
        assert!((ls[0] - 280.0 / 640.0).abs() < 1e-4);
        assert!((ls[1] - 180.0 / 640.0).abs() < 1e-4);
    }
}
