//! MediaPipe FaceMesh (468 canonical 3D facial landmarks) pre- and post-processing.
//!
//! Features:
//! - Optional 2-stage ROI crop from a coarse face bounding box (e.g. BiSeNet face region)
//!   with square padding so landmarks remain crisp even on full-body portraits.
//! - Automatic detection of pixel-space (`0..input_size`) vs normalized (`0..1`) outputs.
//! - Extracts canonical named anchors (`jaw_left`, `jaw_right`, `cheek_left`, `cheek_right`,
//!   `left_eye_center`, `right_eye_center`, `nose_tip`, `nose_left_wing`, `nose_right_wing`,
//!   `chin`, `forehead`) and 3D head pose `(yaw, pitch, roll)` directly into [`FaceSummary`].

use crate::bisenet::TensorLayout;
use luminars_core::color::linear_to_srgb;
use luminars_core::{
    FaceSummary, LinearImage, LuminarsError, NamedAnchor, NormalizedPoint, NormalizedRect, Result,
};

pub const FACEMESH_NUM_LANDMARKS: usize = 468;

/// Canonical MediaPipe FaceMesh landmark indices used for semantic portrait liquify & pose.
pub mod landmark_idx {
    pub const NOSE_TIP: usize = 1;
    pub const FOREHEAD: usize = 10;
    pub const CHIN: usize = 152;
    pub const MOUTH_LEFT: usize = 61;
    pub const MOUTH_RIGHT: usize = 291;
    pub const LEFT_EYE_OUTER: usize = 33;
    pub const LEFT_EYE_INNER: usize = 133;
    pub const RIGHT_EYE_INNER: usize = 362;
    pub const RIGHT_EYE_OUTER: usize = 263;
    pub const NOSE_LEFT_WING: usize = 129;
    pub const NOSE_RIGHT_WING: usize = 358;
    pub const CHEEK_LEFT: usize = 234;
    pub const CHEEK_RIGHT: usize = 454;
    pub const JAW_LEFT: usize = 172;
    pub const JAW_RIGHT: usize = 397;
}

/// Square crop region in normalized full-image coordinates `[0, 1]`.
#[derive(Debug, Clone, Copy)]
pub struct FaceRoiCrop {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl FaceRoiCrop {
    /// Full-frame identity ROI.
    pub fn full_frame() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        }
    }

    /// Expand a tight face bbox into a padded square ROI (MediaPipe FaceMesh expects ~25% margin).
    pub fn from_face_bbox(bbox: NormalizedRect, img_w: u32, img_h: u32) -> Self {
        let w = img_w as f32;
        let h = img_h as f32;
        let cx_px = (bbox.x + bbox.width * 0.5) * w;
        let cy_px = (bbox.y + bbox.height * 0.5) * h;
        let side_px = (bbox.width * w).max(bbox.height * h) * 1.45;
        let clamped_side = side_px.min(w.max(h)).max(32.0);

        let x0 = ((cx_px - clamped_side * 0.5) / w).clamp(0.0, 1.0);
        let y0 = ((cy_px - clamped_side * 0.5) / h).clamp(0.0, 1.0);
        let x1 = ((cx_px + clamped_side * 0.5) / w).clamp(0.0, 1.0);
        let y1 = ((cy_px + clamped_side * 0.5) / h).clamp(0.0, 1.0);

        let width = (x1 - x0).max(0.05);
        let height = (y1 - y0).max(0.05);
        Self {
            x: x0,
            y: y0,
            width,
            height,
        }
    }

    /// Map a point normalized inside this ROI `[0, 1]` back to full-image `[0, 1]` coordinates.
    #[inline]
    pub fn map_to_full(&self, u: f32, v: f32) -> NormalizedPoint {
        NormalizedPoint {
            x: (self.x + u * self.width).clamp(0.0, 1.0),
            y: (self.y + v * self.height).clamp(0.0, 1.0),
        }
    }
}

/// Input normalization convention for FaceMesh ONNX exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceMeshNorm {
    /// Standard `[0.0, 1.0]` sRGB range (most TFLite-converted MediaPipe ONNX exports).
    ZeroToOne,
    /// Symmetric `[-1.0, 1.0]` range (`2.0 * srgb - 1.0`).
    MinusOneToOne,
}

/// Crop `roi` from `proxy`, resize to `(input_w, input_h)`, and pack into NCHW or NHWC `f32`.
pub fn preprocess_facemesh(
    proxy: &LinearImage,
    roi: FaceRoiCrop,
    input_w: u32,
    input_h: u32,
    layout: TensorLayout,
    norm: FaceMeshNorm,
) -> Result<Vec<f32>> {
    let x0 = (roi.x * proxy.width as f32).floor() as i32;
    let y0 = (roi.y * proxy.height as f32).floor() as i32;
    let crop_w = ((roi.width * proxy.width as f32).round() as u32).max(1);
    let crop_h = ((roi.height * proxy.height as f32).round() as u32).max(1);

    let cropped = proxy.extract_region(x0, y0, crop_w, crop_h)?;
    let resized = cropped.resize(input_w, input_h)?;

    let hw = (input_w as usize) * (input_h as usize);
    let mut tensor = vec![0.0f32; 3 * hw];

    let map_val = |lin: f32| -> f32 {
        let s = linear_to_srgb(lin);
        match norm {
            FaceMeshNorm::ZeroToOne => s,
            FaceMeshNorm::MinusOneToOne => s * 2.0 - 1.0,
        }
    };

    match layout {
        TensorLayout::Nchw => {
            for (idx, px) in resized.pixels.iter().enumerate() {
                tensor[idx] = map_val(px[0]);
                tensor[hw + idx] = map_val(px[1]);
                tensor[2 * hw + idx] = map_val(px[2]);
            }
        }
        TensorLayout::Nhwc => {
            for (idx, px) in resized.pixels.iter().enumerate() {
                let base = idx * 3;
                tensor[base] = map_val(px[0]);
                tensor[base + 1] = map_val(px[1]);
                tensor[base + 2] = map_val(px[2]);
            }
        }
    }

    Ok(tensor)
}

/// Decode raw FaceMesh landmark floats (`>= 468 * 3`) into a structured [`FaceSummary`].
///
/// Automatically detects whether coordinates are in `[0, input_size]` pixels or `[0, 1]`
/// normalized space, projects them through `roi` back into full-image normalized space,
/// estimates 3D pose `(yaw, pitch, roll)`, and populates semantic liquify anchors.
pub fn postprocess_facemesh(
    raw_landmarks: &[f32],
    confidence_logit: Option<f32>,
    roi: FaceRoiCrop,
    input_w: u32,
    input_h: u32,
    face_index: usize,
) -> Result<Option<FaceSummary>> {
    if raw_landmarks.len() < FACEMESH_NUM_LANDMARKS * 3 {
        return Err(LuminarsError::Vision(format!(
            "FaceMesh output too small: expected >= {} floats, got {}",
            FACEMESH_NUM_LANDMARKS * 3,
            raw_landmarks.len()
        )));
    }

    let confidence = match confidence_logit {
        Some(logit) => {
            // If model already outputs a probability in [0, 1], keep it; otherwise apply sigmoid.
            if (0.0..=1.0).contains(&logit) {
                logit
            } else {
                1.0 / (1.0 + (-logit).exp())
            }
        }
        None => 0.95,
    };
    if confidence < 0.35 {
        return Ok(None);
    }

    // Detect whether coordinates are pixel-scaled (0..192) or already normalized (0..1)
    let max_coord = raw_landmarks[..FACEMESH_NUM_LANDMARKS * 3]
        .chunks_exact(3)
        .map(|p| p[0].abs().max(p[1].abs()))
        .fold(0.0f32, f32::max);
    let scale_x = if max_coord > 2.0 {
        1.0 / input_w as f32
    } else {
        1.0
    };
    let scale_y = if max_coord > 2.0 {
        1.0 / input_h as f32
    } else {
        1.0
    };

    let mut pts = Vec::with_capacity(FACEMESH_NUM_LANDMARKS);
    let mut min_x = 1.0f32;
    let mut min_y = 1.0f32;
    let mut max_x = 0.0f32;
    let mut max_y = 0.0f32;

    for chunk in raw_landmarks[..FACEMESH_NUM_LANDMARKS * 3].chunks_exact(3) {
        let u = (chunk[0] * scale_x).clamp(0.0, 1.0);
        let v = (chunk[1] * scale_y).clamp(0.0, 1.0);
        let full_pt = roi.map_to_full(u, v);
        min_x = min_x.min(full_pt.x);
        min_y = min_y.min(full_pt.y);
        max_x = max_x.max(full_pt.x);
        max_y = max_y.max(full_pt.y);
        pts.push(full_pt);
    }

    let width = (max_x - min_x).max(1e-4);
    let height = (max_y - min_y).max(1e-4);
    let bbox = NormalizedRect {
        x: min_x,
        y: min_y,
        width,
        height,
    };

    let midpoint = |a: NormalizedPoint, b: NormalizedPoint| NormalizedPoint {
        x: 0.5 * (a.x + b.x),
        y: 0.5 * (a.y + b.y),
    };

    let left_eye = midpoint(pts[landmark_idx::LEFT_EYE_OUTER], pts[landmark_idx::LEFT_EYE_INNER]);
    let right_eye = midpoint(pts[landmark_idx::RIGHT_EYE_INNER], pts[landmark_idx::RIGHT_EYE_OUTER]);
    let nose_tip = pts[landmark_idx::NOSE_TIP];
    let forehead = pts[landmark_idx::FOREHEAD];
    let chin = pts[landmark_idx::CHIN];

    // Estimate 3D head pose [yaw, pitch, roll] in degrees from canonical symmetry ratios
    let eye_dx = right_eye.x - left_eye.x;
    let eye_dy = right_eye.y - left_eye.y;
    let roll_deg = eye_dy.atan2(eye_dx.max(1e-5)).to_degrees();

    let eye_mid_x = 0.5 * (left_eye.x + right_eye.x);
    let inter_ocular = (eye_dx * eye_dx + eye_dy * eye_dy).sqrt().max(1e-4);
    let yaw_deg = (((nose_tip.x - eye_mid_x) / inter_ocular) * 60.0).clamp(-75.0, 75.0);

    let eye_mid_y = 0.5 * (left_eye.y + right_eye.y);
    let face_v_span = (chin.y - forehead.y).max(1e-4);
    let nose_ratio = (nose_tip.y - eye_mid_y) / face_v_span;
    // Neutral frontal ratio is ~0.24
    let pitch_deg = ((nose_ratio - 0.24) * 120.0).clamp(-60.0, 60.0);

    let anchors = vec![
        NamedAnchor { name: "left_eye_center".into(), position: left_eye },
        NamedAnchor { name: "right_eye_center".into(), position: right_eye },
        NamedAnchor { name: "nose_tip".into(), position: nose_tip },
        NamedAnchor { name: "nose_left_wing".into(), position: pts[landmark_idx::NOSE_LEFT_WING] },
        NamedAnchor { name: "nose_right_wing".into(), position: pts[landmark_idx::NOSE_RIGHT_WING] },
        NamedAnchor { name: "cheek_left".into(), position: pts[landmark_idx::CHEEK_LEFT] },
        NamedAnchor { name: "cheek_right".into(), position: pts[landmark_idx::CHEEK_RIGHT] },
        NamedAnchor { name: "jaw_left".into(), position: pts[landmark_idx::JAW_LEFT] },
        NamedAnchor { name: "jaw_right".into(), position: pts[landmark_idx::JAW_RIGHT] },
        NamedAnchor { name: "mouth_left".into(), position: pts[landmark_idx::MOUTH_LEFT] },
        NamedAnchor { name: "mouth_right".into(), position: pts[landmark_idx::MOUTH_RIGHT] },
        NamedAnchor { name: "chin".into(), position: chin },
        NamedAnchor { name: "forehead".into(), position: forehead },
    ];

    Ok(Some(FaceSummary {
        index: face_index,
        confidence: round3(confidence),
        bbox,
        area_ratio: round4(width * height),
        pose_deg: Some([round2(yaw_deg), round2(pitch_deg), round2(roll_deg)]),
        anchors,
    }))
}

#[inline]
fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facemesh_decodes_pixel_coords_roi_and_anchors() {
        // Synthesize 468 landmarks in 192x192 pixel coordinates centered inside ROI
        let mut raw = vec![96.0f32; FACEMESH_NUM_LANDMARKS * 3];
        let set_pt = |buf: &mut [f32], idx: usize, x: f32, y: f32| {
            buf[idx * 3] = x;
            buf[idx * 3 + 1] = y;
            buf[idx * 3 + 2] = 0.0;
        };
        set_pt(&mut raw, landmark_idx::FOREHEAD, 96.0, 32.0);
        set_pt(&mut raw, landmark_idx::CHIN, 96.0, 160.0);
        set_pt(&mut raw, landmark_idx::MOUTH_LEFT, 70.0, 128.0);
        set_pt(&mut raw, landmark_idx::MOUTH_RIGHT, 122.0, 134.0);
        set_pt(&mut raw, landmark_idx::LEFT_EYE_OUTER, 58.0, 76.0);
        set_pt(&mut raw, landmark_idx::LEFT_EYE_INNER, 78.0, 76.0);
        set_pt(&mut raw, landmark_idx::RIGHT_EYE_INNER, 114.0, 76.0);
        set_pt(&mut raw, landmark_idx::RIGHT_EYE_OUTER, 134.0, 76.0);
        set_pt(&mut raw, landmark_idx::NOSE_TIP, 96.0, 106.0);
        set_pt(&mut raw, landmark_idx::NOSE_LEFT_WING, 82.0, 110.0);
        set_pt(&mut raw, landmark_idx::NOSE_RIGHT_WING, 110.0, 110.0);
        set_pt(&mut raw, landmark_idx::CHEEK_LEFT, 44.0, 96.0);
        set_pt(&mut raw, landmark_idx::CHEEK_RIGHT, 148.0, 96.0);
        set_pt(&mut raw, landmark_idx::JAW_LEFT, 54.0, 134.0);
        set_pt(&mut raw, landmark_idx::JAW_RIGHT, 138.0, 134.0);

        let roi = FaceRoiCrop {
            x: 0.25,
            y: 0.25,
            width: 0.5,
            height: 0.5,
        };
        let face = postprocess_facemesh(&raw, Some(4.0), roi, 192, 192, 0)
            .unwrap()
            .expect("expected face");

        assert!(face.confidence > 0.95);
        let pose = face.pose_deg.unwrap();
        assert!(pose[0].abs() < 1.0, "expected ~0 yaw, got {}", pose[0]);
        assert!(pose[2].abs() < 1.0, "expected ~0 roll, got {}", pose[2]);
        let mouth = |name: &str| face.anchors.iter().find(|a| a.name == name).unwrap().position;
        assert!(mouth("mouth_left").x < mouth("mouth_right").x);
        assert!(mouth("mouth_left").y < mouth("mouth_right").y);

        let nose = face.anchors.iter().find(|a| a.name == "nose_tip").unwrap();
        assert!((nose.position.x - 0.5).abs() < 1e-3);
    }
}
