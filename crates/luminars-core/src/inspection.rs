//! Quantitative image telemetry returned to AI Agents (`inspect_image`).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Normalized 2D bounding box in `[0.0, 1.0]` image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NormalizedRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Normalized 2D point in `[0.0, 1.0]` image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NormalizedPoint {
    pub x: f32,
    pub y: f32,
}

/// Detected face summary for semantic liquify and skin analysis.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FaceSummary {
    pub index: usize,
    pub confidence: f32,
    pub bbox: NormalizedRect,
    /// Fraction of total frame area occupied by this face.
    pub area_ratio: f32,
    /// Estimated pose angles in degrees (yaw, pitch, roll), if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pose_deg: Option<[f32; 3]>,
    /// Key anchor landmarks in normalized coordinates (eyes, nose tip, jawline, cheeks).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchors: Vec<NamedAnchor>,
}

impl FaceSummary {
    /// Deterministic subject identifier derived from the face index (`face_0`, `face_1`, ...).
    pub fn stable_subject_id(&self) -> String {
        format!("face_{}", self.index)
    }
}

/// Per-face quality and occlusion telemetry returned by `inspect_portrait`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct FaceQuality {
    /// Overall face detection / landmark confidence in `[0.0, 1.0]`.
    pub landmark_confidence: f32,
    /// Estimated skin parsing coverage inside the face ROI in `[0.0, 1.0]`.
    pub parsing_coverage: f32,
    /// Estimated yaw/pitch severity in `[0.0, 1.0]` (`0.0` = frontal, `1.0` = steep profile).
    pub pose_extremity: f32,
}

/// Canonical COCO-17 body keypoint indices.
pub mod coco_kp {
    pub const NOSE: usize = 0;
    pub const LEFT_EYE: usize = 1;
    pub const RIGHT_EYE: usize = 2;
    pub const LEFT_EAR: usize = 3;
    pub const RIGHT_EAR: usize = 4;
    pub const LEFT_SHOULDER: usize = 5;
    pub const RIGHT_SHOULDER: usize = 6;
    pub const LEFT_ELBOW: usize = 7;
    pub const RIGHT_ELBOW: usize = 8;
    pub const LEFT_WRIST: usize = 9;
    pub const RIGHT_WRIST: usize = 10;
    pub const LEFT_HIP: usize = 11;
    pub const RIGHT_HIP: usize = 12;
    pub const LEFT_KNEE: usize = 13;
    pub const RIGHT_KNEE: usize = 14;
    pub const LEFT_ANKLE: usize = 15;
    pub const RIGHT_ANKLE: usize = 16;
}

/// Single normalized 2D body keypoint with detection confidence.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct BodyKeypoint {
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
}

/// Detected full/half-body skeleton (COCO-17 keypoints) for semantic body reshaping & posture.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct BodyPose {
    pub index: usize,
    pub confidence: f32,
    pub bbox: NormalizedRect,
    /// 17 COCO keypoints in normalized `[0.0, 1.0]` image coordinates.
    pub keypoints: Vec<BodyKeypoint>,
}

impl BodyPose {
    pub fn stable_body_id(&self) -> String {
        format!("body_{}", self.index)
    }

    pub fn kp(&self, idx: usize, min_conf: f32) -> Option<[f32; 2]> {
        let k = self.keypoints.get(idx)?;
        if k.confidence >= min_conf {
            Some([k.x, k.y])
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct NamedAnchor {
    pub name: String,
    pub position: NormalizedPoint,
}

/// Summary statistics in CIE L*a*b* perceptual color space.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
pub struct LabStats {
    pub l_mean: f32,
    pub l_std: f32,
    pub a_mean: f32,
    pub b_mean: f32,
}

/// Quantitative diagnostic report designed to give VLM/LLM agents "retoucher's eyes".
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ImageInspection {
    pub source_path: String,
    pub width: u32,
    pub height: u32,
    pub megapixels: f32,
    /// Fraction of pixels near clipped white (`sRGB >= 0.99`).
    pub highlight_clip_ratio: f32,
    /// Fraction of pixels crushed near pure black (`sRGB <= 0.01`).
    pub shadow_clip_ratio: f32,
    /// Global image perceptual Lab statistics.
    pub global_lab: LabStats,
    /// Fraction of image covered by estimated or segmented skin mask.
    pub skin_coverage_ratio: f32,
    /// Soft hair area divided by image area. Absent when no reliable mask was found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hair_coverage_ratio: Option<f32>,
    /// Perceptual Lab statistics inside the skin mask.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skin_lab: Option<LabStats>,
    /// Number of detected isolated blemish-like spots inside the skin region.
    pub blemish_candidate_count: usize,
    /// Detected faces (populated by ONNX FaceMesh / InsightFace provider, or heuristic fallback).
    pub faces: Vec<FaceSummary>,
    /// Detected human body skeletons (populated by ONNX YOLOv8-Pose when available).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bodies: Vec<BodyPose>,
    /// Which vision backend produced the segmentation/face analysis.
    pub vision_backend: String,
    /// Concise, actionable natural-language diagnostics derived from the numbers above.
    pub diagnostics: Vec<String>,
}
