//! Versioned subject-level [`PortraitAnalysis`] and traceable [`MaskRegistry`].
//!
//! Decouples vision analysis outputs from rendering effects so multi-person photos
//! share one immutable, content-addressed analysis artifact across iterative recipe edits.

use crate::traits::VisionAnalysis;
use luminars_core::{FaceQuality, FaceSummary, MaskBuffer, NormalizedRect};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const PORTRAIT_ANALYSIS_SCHEMA_VERSION: u32 = 1;

/// Semantic category of a mask stored in [`MaskRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MaskKind {
    Skin,
    FaceSkin,
    Eyes,
    Brows,
    Lips,
    Teeth,
    Hair,
    Blemish,
    FeatureProtect,
    SubjectRegion,
}

/// Traceable provenance operation applied when constructing a mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MaskOp {
    Semantic { provider: String },
    SubjectEllipticalRoi { subject_id: String },
    Union,
    Intersect,
    Subtract,
    Protect { strength: f32 },
}

/// A single versioned mask entry in [`MaskRegistry`].
#[derive(Debug, Clone)]
pub struct MaskRecord {
    pub id: String,
    pub kind: MaskKind,
    pub subject_id: Option<String>,
    pub alpha: Arc<MaskBuffer>,
    pub ops: Vec<MaskOp>,
    pub version: u64,
}

/// Centralized, deterministic registry of global and per-subject masks.
#[derive(Debug, Clone, Default)]
pub struct MaskRegistry {
    pub masks: BTreeMap<String, MaskRecord>,
    pub by_subject: BTreeMap<String, Vec<String>>,
}

impl MaskRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a mask record and index it by subject when present.
    pub fn register(&mut self, record: MaskRecord) {
        let id = record.id.clone();
        if let Some(ref sid) = record.subject_id {
            let list = self.by_subject.entry(sid.clone()).or_default();
            if !list.contains(&id) {
                list.push(id.clone());
            }
        }
        self.masks.insert(id, record);
    }

    pub fn get(&self, id: &str) -> Option<&MaskRecord> {
        self.masks.get(id)
    }

    /// Look up a global (non-subject-scoped) mask by semantic kind.
    pub fn global(&self, kind: MaskKind) -> Option<&MaskBuffer> {
        self.masks
            .values()
            .find(|r| r.subject_id.is_none() && r.kind == kind)
            .map(|r| r.alpha.as_ref())
    }

    /// Look up a subject-scoped mask by `subject_id` and semantic kind.
    pub fn for_subject(&self, subject_id: &str, kind: MaskKind) -> Option<&MaskBuffer> {
        let ids = self.by_subject.get(subject_id)?;
        for id in ids {
            if let Some(rec) = self.masks.get(id)
                && rec.kind == kind
            {
                return Some(rec.alpha.as_ref());
            }
        }
        None
    }

    /// Compute an effective skin mask (`skin * (1 - protect_strength * feature_protect)`),
    /// either globally (`subject_id = None`) or isolated to a specific subject.
    pub fn effective_skin_mask(
        &self,
        subject_id: Option<&str>,
        protect_strength: f32,
    ) -> Option<MaskBuffer> {
        let base_skin = match subject_id {
            Some(sid) => self
                .for_subject(sid, MaskKind::FaceSkin)
                .or_else(|| self.for_subject(sid, MaskKind::Skin))?,
            None => self.global(MaskKind::Skin)?,
        };
        let p_strength = protect_strength.clamp(0.0, 1.0);
        if p_strength <= 1e-4 {
            return Some(base_skin.clone());
        }
        let protect = match subject_id {
            Some(sid) => self
                .for_subject(sid, MaskKind::FeatureProtect)
                .or_else(|| self.global(MaskKind::FeatureProtect)),
            None => self.global(MaskKind::FeatureProtect),
        };
        match protect {
            Some(prot) => Some(subtract_mask(base_skin, prot, p_strength)),
            None => Some(base_skin.clone()),
        }
    }
}

/// Structured analysis summary for one detected person/face subject.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SubjectAnalysis {
    pub subject_id: String,
    pub face: FaceSummary,
    pub quality: FaceQuality,
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Immutable, versioned portrait analysis artifact shared by all portrait rendering nodes.
#[derive(Debug, Clone)]
pub struct PortraitAnalysis {
    pub schema_version: u32,
    pub analysis_id: String,
    pub backend_name: String,
    pub proxy_width: u32,
    pub proxy_height: u32,
    pub subjects: Vec<SubjectAnalysis>,
    pub masks: MaskRegistry,
    pub global_capabilities: Vec<String>,
    pub missing_capabilities: Vec<String>,
}

impl PortraitAnalysis {
    /// Construct a structured [`PortraitAnalysis`] from a [`VisionAnalysis`] and content fingerprint.
    pub fn from_vision_analysis(image_fingerprint: &str, vision: &VisionAnalysis) -> Self {
        let w = vision.skin_mask.width;
        let h = vision.skin_mask.height;
        let mut masks = MaskRegistry::new();

        // 1. Register global semantic masks
        masks.register(MaskRecord {
            id: "global:skin".into(),
            kind: MaskKind::Skin,
            subject_id: None,
            alpha: Arc::new(vision.skin_mask.clone()),
            ops: vec![MaskOp::Semantic {
                provider: vision.backend_name.clone(),
            }],
            version: 1,
        });

        if let Some(ref eye) = vision.eye_mask {
            masks.register(MaskRecord {
                id: "global:eyes".into(),
                kind: MaskKind::Eyes,
                subject_id: None,
                alpha: Arc::new(eye.clone()),
                ops: vec![MaskOp::Semantic {
                    provider: vision.backend_name.clone(),
                }],
                version: 1,
            });
        }
        if let Some(ref teeth) = vision.teeth_mask {
            masks.register(MaskRecord {
                id: "global:teeth".into(),
                kind: MaskKind::Teeth,
                subject_id: None,
                alpha: Arc::new(teeth.clone()),
                ops: vec![MaskOp::Semantic {
                    provider: vision.backend_name.clone(),
                }],
                version: 1,
            });
        }
        if let Some(ref lips) = vision.lip_mask {
            masks.register(MaskRecord {
                id: "global:lips".into(),
                kind: MaskKind::Lips,
                subject_id: None,
                alpha: Arc::new(lips.clone()),
                ops: vec![MaskOp::Semantic {
                    provider: vision.backend_name.clone(),
                }],
                version: 1,
            });
        }
        if let Some(ref hair) = vision.hair_mask {
            masks.register(MaskRecord {
                id: "global:hair".into(),
                kind: MaskKind::Hair,
                subject_id: None,
                alpha: Arc::new(hair.clone()),
                ops: vec![MaskOp::Semantic {
                    provider: vision.backend_name.clone(),
                }],
                version: 1,
            });
        }
        if let Some(ref blemish) = vision.blemish_mask {
            masks.register(MaskRecord {
                id: "global:blemish".into(),
                kind: MaskKind::Blemish,
                subject_id: None,
                alpha: Arc::new(blemish.clone()),
                ops: vec![MaskOp::Semantic {
                    provider: vision.backend_name.clone(),
                }],
                version: 1,
            });
        }

        let aligned_hair: Option<MaskBuffer> = vision.hair_mask.as_ref().and_then(|hair| {
            if hair.width == w && hair.height == h {
                Some(hair.clone())
            } else {
                hair.resize_bilinear(w, h).ok()
            }
        });

        // Global feature protection mask: union of eyes + teeth + lips + hair
        let mut global_protect: Option<MaskBuffer> = None;
        for m in [
            vision.eye_mask.as_ref(),
            vision.teeth_mask.as_ref(),
            vision.lip_mask.as_ref(),
            aligned_hair.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            let aligned: std::borrow::Cow<'_, MaskBuffer> = if m.width == w && m.height == h {
                std::borrow::Cow::Borrowed(m)
            } else if let Ok(resized) = m.resize_bilinear(w, h) {
                std::borrow::Cow::Owned(resized)
            } else {
                continue;
            };
            global_protect = Some(match global_protect {
                Some(acc) => union_masks(&acc, &aligned),
                None => aligned.into_owned(),
            });
        }
        if let Some(prot) = global_protect.as_ref() {
            masks.register(MaskRecord {
                id: "global:feature_protect".into(),
                kind: MaskKind::FeatureProtect,
                subject_id: None,
                alpha: Arc::new(prot.clone()),
                ops: vec![MaskOp::Union],
                version: 1,
            });
        }

        // 2. Build per-subject analysis and isolated soft ROI masks
        let mut subjects = Vec::with_capacity(vision.faces.len());
        for face in &vision.faces {
            let sid = face.stable_subject_id();
            let region = build_subject_soft_region_mask(w, h, face.bbox);
            let face_skin = intersect_masks(&vision.skin_mask, &region);

            let parsing_coverage = compute_roi_mean(&face_skin, face.bbox);
            let pose_extremity = face
                .pose_deg
                .map(|[yaw, pitch, _]| ((yaw.abs() / 45.0).max(pitch.abs() / 35.0)).clamp(0.0, 1.0))
                .unwrap_or(0.0);
            let quality = FaceQuality {
                landmark_confidence: face.confidence.clamp(0.0, 1.0),
                parsing_coverage,
                pose_extremity,
            };

            let mut capabilities = vec!["skin_evenness".to_string(), "liquify".to_string()];
            if vision.blemish_mask.is_some() {
                capabilities.push("blemish_removal".to_string());
            }
            if vision.eye_mask.is_some() {
                capabilities.push("eye_brighten".to_string());
            }
            if vision.teeth_mask.is_some() {
                capabilities.push("teeth_whiten".to_string());
            }
            if vision.lip_mask.is_some() {
                capabilities.push("lip_retouch".to_string());
            }
            capabilities.push("skin_unify".to_string());

            let mut warnings = Vec::new();
            if quality.landmark_confidence < 0.6 {
                warnings.push("low_landmark_confidence".to_string());
            }
            if quality.parsing_coverage < 0.15 {
                warnings.push("low_skin_parsing_coverage".to_string());
            }
            if quality.pose_extremity > 0.65 {
                warnings.push("steep_pose_angle".to_string());
            }

            masks.register(MaskRecord {
                id: format!("subject:{sid}:region"),
                kind: MaskKind::SubjectRegion,
                subject_id: Some(sid.clone()),
                alpha: Arc::new(region.clone()),
                ops: vec![MaskOp::SubjectEllipticalRoi {
                    subject_id: sid.clone(),
                }],
                version: 1,
            });
            masks.register(MaskRecord {
                id: format!("subject:{sid}:face_skin"),
                kind: MaskKind::FaceSkin,
                subject_id: Some(sid.clone()),
                alpha: Arc::new(face_skin),
                ops: vec![MaskOp::Intersect],
                version: 1,
            });
            if let Some(ref eye) = vision.eye_mask {
                masks.register(MaskRecord {
                    id: format!("subject:{sid}:eyes"),
                    kind: MaskKind::Eyes,
                    subject_id: Some(sid.clone()),
                    alpha: Arc::new(intersect_masks(eye, &region)),
                    ops: vec![MaskOp::Intersect],
                    version: 1,
                });
            }
            if let Some(ref teeth) = vision.teeth_mask {
                masks.register(MaskRecord {
                    id: format!("subject:{sid}:teeth"),
                    kind: MaskKind::Teeth,
                    subject_id: Some(sid.clone()),
                    alpha: Arc::new(intersect_masks(teeth, &region)),
                    ops: vec![MaskOp::Intersect],
                    version: 1,
                });
            }
            if let Some(ref lips) = vision.lip_mask {
                masks.register(MaskRecord {
                    id: format!("subject:{sid}:lips"),
                    kind: MaskKind::Lips,
                    subject_id: Some(sid.clone()),
                    alpha: Arc::new(intersect_masks(lips, &region)),
                    ops: vec![MaskOp::Intersect],
                    version: 1,
                });
            }
            if let Some(ref hair) = aligned_hair {
                masks.register(MaskRecord {
                    id: format!("subject:{sid}:hair"),
                    kind: MaskKind::Hair,
                    subject_id: Some(sid.clone()),
                    alpha: Arc::new(intersect_masks(hair, &region)),
                    ops: vec![MaskOp::Intersect],
                    version: 1,
                });
            }
            if let Some(ref blemish) = vision.blemish_mask {
                masks.register(MaskRecord {
                    id: format!("subject:{sid}:blemish"),
                    kind: MaskKind::Blemish,
                    subject_id: Some(sid.clone()),
                    alpha: Arc::new(intersect_masks(blemish, &region)),
                    ops: vec![MaskOp::Intersect],
                    version: 1,
                });
            }
            if let Some(ref prot) = global_protect {
                masks.register(MaskRecord {
                    id: format!("subject:{sid}:feature_protect"),
                    kind: MaskKind::FeatureProtect,
                    subject_id: Some(sid.clone()),
                    alpha: Arc::new(intersect_masks(prot, &region)),
                    ops: vec![MaskOp::Intersect],
                    version: 1,
                });
            }

            subjects.push(SubjectAnalysis {
                subject_id: sid,
                face: face.clone(),
                quality,
                capabilities,
                warnings,
            });
        }

        // 3. Global capabilities & missing capabilities
        let mut global_capabilities = vec!["skin_evenness".to_string(), "color_grading".to_string()];
        let mut missing_capabilities = Vec::new();
        if vision.blemish_mask.is_some() {
            global_capabilities.push("blemish_removal".to_string());
        } else {
            missing_capabilities.push("blemish_removal".to_string());
        }
        if vision.eye_mask.is_some() {
            global_capabilities.push("eye_brighten".to_string());
        } else {
            missing_capabilities.push("eye_brighten".to_string());
        }
        if vision.teeth_mask.is_some() {
            global_capabilities.push("teeth_whiten".to_string());
        } else {
            missing_capabilities.push("teeth_whiten".to_string());
        }
        if vision.lip_mask.is_some() {
            global_capabilities.push("lip_retouch".to_string());
        } else {
            missing_capabilities.push("lip_retouch".to_string());
        }
        global_capabilities.push("skin_unify".to_string());
        if !vision.faces.is_empty() {
            global_capabilities.push("subject_retouch".to_string());
            global_capabilities.push("liquify".to_string());
        } else {
            missing_capabilities.push("face_detection".to_string());
        }
        if !vision.bodies.is_empty() {
            global_capabilities.push("body_reshape".to_string());
            global_capabilities.push("collarbone_enhance".to_string());
        } else {
            missing_capabilities.push("body_pose".to_string());
        }

        let mut hasher = Sha256::new();
        hasher.update(image_fingerprint.as_bytes());
        hasher.update(b"|");
        hasher.update(vision.backend_name.as_bytes());
        hasher.update(format!("|{w}x{h}|{}", subjects.len()).as_bytes());
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(16);
        for b in &digest[..8] {
            hex.push_str(&format!("{b:02x}"));
        }

        Self {
            schema_version: PORTRAIT_ANALYSIS_SCHEMA_VERSION,
            analysis_id: format!("pa_{hex}"),
            backend_name: vision.backend_name.clone(),
            proxy_width: w,
            proxy_height: h,
            subjects,
            masks,
            global_capabilities,
            missing_capabilities,
        }
    }

    pub fn subject(&self, subject_id: &str) -> Option<&SubjectAnalysis> {
        self.subjects.iter().find(|s| s.subject_id == subject_id)
    }
}

/// Element-wise max (fuzzy union) of two same-sized masks.
pub fn union_masks(a: &MaskBuffer, b: &MaskBuffer) -> MaskBuffer {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(&x, &y)| x.max(y).clamp(0.0, 1.0))
        .collect();
    MaskBuffer {
        width: a.width,
        height: a.height,
        data,
    }
}

/// Element-wise product (fuzzy intersection) of two same-sized masks.
pub fn intersect_masks(a: &MaskBuffer, b: &MaskBuffer) -> MaskBuffer {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(&x, &y)| (x * y).clamp(0.0, 1.0))
        .collect();
    MaskBuffer {
        width: a.width,
        height: a.height,
        data,
    }
}

/// Subtract `protect * strength` from `base`: `base * (1 - strength * protect)`.
pub fn subtract_mask(base: &MaskBuffer, protect: &MaskBuffer, strength: f32) -> MaskBuffer {
    assert_eq!(base.width, protect.width);
    assert_eq!(base.height, protect.height);
    let s = strength.clamp(0.0, 1.0);
    let data = base
        .data
        .iter()
        .zip(protect.data.iter())
        .map(|(&b, &p)| (b * (1.0 - s * p.clamp(0.0, 1.0))).clamp(0.0, 1.0))
        .collect();
    MaskBuffer {
        width: base.width,
        height: base.height,
        data,
    }
}

/// Build a smooth elliptical ROI mask around a normalized face bounding box.
///
/// Uses a slightly expanded ellipse (`1.35x` width, `1.45x` height) with smooth cubic falloff
/// between inner radius `0.72` and outer radius `1.0` so per-subject retouch blends seamlessly
/// across cheeks, forehead, and jawline without rectangular seams.
pub fn build_subject_soft_region_mask(width: u32, height: u32, bbox: NormalizedRect) -> MaskBuffer {
    let w = width as usize;
    let h = height as usize;
    let cx = bbox.x + bbox.width * 0.5;
    let cy = bbox.y + bbox.height * 0.5;
    let rx = (bbox.width * 0.68).max(1e-3);
    let ry = (bbox.height * 0.72).max(1e-3);

    let mut data = vec![0.0f32; w * h];
    for y in 0..h {
        let ny = (y as f32 + 0.5) / (h.max(1) as f32);
        let dy = (ny - cy) / ry;
        let dy2 = dy * dy;
        for x in 0..w {
            let nx = (x as f32 + 0.5) / (w.max(1) as f32);
            let dx = (nx - cx) / rx;
            let r = (dx * dx + dy2).sqrt();
            let alpha = if r <= 0.72 {
                1.0
            } else if r >= 1.0 {
                0.0
            } else {
                let t = (r - 0.72) / (1.0 - 0.72);
                1.0 - t * t * (3.0 - 2.0 * t)
            };
            data[y * w + x] = alpha;
        }
    }
    MaskBuffer {
        width,
        height,
        data,
    }
}

fn compute_roi_mean(mask: &MaskBuffer, bbox: NormalizedRect) -> f32 {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let x0 = ((bbox.x * w as f32).floor() as isize).clamp(0, w as isize) as usize;
    let y0 = ((bbox.y * h as f32).floor() as isize).clamp(0, h as isize) as usize;
    let x1 = (((bbox.x + bbox.width) * w as f32).ceil() as isize).clamp(0, w as isize) as usize;
    let y1 = (((bbox.y + bbox.height) * h as f32).ceil() as isize).clamp(0, h as isize) as usize;
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += mask.data[y * w + x] as f64;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_multi_face_vision() -> VisionAnalysis {
        let w = 64u32;
        let h = 64u32;
        let skin_mask = MaskBuffer {
            width: w,
            height: h,
            data: vec![1.0; (w * h) as usize],
        };
        let mut eye_data = vec![0.0f32; (w * h) as usize];
        // Put eye pixels inside face_0 (left half)
        for y in 24..28 {
            for x in 12..20 {
                eye_data[(y * w + x) as usize] = 1.0;
            }
        }
        let eye_mask = MaskBuffer {
            width: w,
            height: h,
            data: eye_data,
        };

        let faces = vec![
            FaceSummary {
                index: 0,
                confidence: 0.95,
                bbox: NormalizedRect {
                    x: 0.1,
                    y: 0.25,
                    width: 0.3,
                    height: 0.4,
                },
                area_ratio: 0.12,
                pose_deg: Some([5.0, 2.0, 0.0]),
                anchors: Vec::new(),
            },
            FaceSummary {
                index: 1,
                confidence: 0.88,
                bbox: NormalizedRect {
                    x: 0.6,
                    y: 0.25,
                    width: 0.3,
                    height: 0.4,
                },
                area_ratio: 0.12,
                pose_deg: Some([35.0, 0.0, 0.0]),
                anchors: Vec::new(),
            },
        ];

        VisionAnalysis {
            backend_name: "test-vision".into(),
            skin_mask,
            eye_mask: Some(eye_mask),
            teeth_mask: None,
            lip_mask: None,
            hair_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces,
            bodies: Vec::new(),
        }
    }

    #[test]
    fn multi_face_portrait_analysis_isolates_subjects_and_protects_eyes() {
        let vision = synthetic_multi_face_vision();
        let pa = PortraitAnalysis::from_vision_analysis("img_hash_123", &vision);

        assert_eq!(pa.subjects.len(), 2);
        assert_eq!(pa.subjects[0].subject_id, "face_0");
        assert_eq!(pa.subjects[1].subject_id, "face_1");
        assert!(pa.subjects[1].warnings.iter().any(|w| w == "steep_pose_angle"));

        // face_0 mask should be strong on left face center, zero on right face center
        let f0_skin = pa.masks.effective_skin_mask(Some("face_0"), 1.0).unwrap();
        let f1_skin = pa.masks.effective_skin_mask(Some("face_1"), 1.0).unwrap();

        let left_cheek = (32 * 64 + 16) as usize;
        let right_cheek = (32 * 64 + 48) as usize;
        let left_eye = (26 * 64 + 16) as usize;

        assert!(f0_skin.data[left_cheek] > 0.8);
        assert!(f0_skin.data[right_cheek] < 0.05);
        assert!(f1_skin.data[right_cheek] > 0.8);
        assert!(f1_skin.data[left_cheek] < 0.05);

        // Protected eye pixel must have skin weight suppressed to ~0
        assert!(
            f0_skin.data[left_eye] < 0.01,
            "eye pixel should be protected from skin mask, got {}",
            f0_skin.data[left_eye]
        );
    }
}
