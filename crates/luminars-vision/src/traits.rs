//! Pluggable Computer Vision provider traits for proxy-resolution inference.

use luminars_core::{BodyPose, FaceSummary, LinearImage, MaskBuffer, Result};

/// Semantic masks and geometric anchors inferred at proxy resolution (typically 512..1024px).
///
/// The rendering engine upsamples these masks to full resolution using an edge-aware
/// [`crate::mask_ops::guided_filter_upsample`] so hair strands, eyelashes, and clothing
/// edges remain razor-sharp even on 60MP exports.
#[derive(Debug, Clone)]
pub struct VisionAnalysis {
    pub backend_name: String,
    /// Soft skin probability mask `[0.0, 1.0]` at proxy resolution.
    pub skin_mask: MaskBuffer,
    /// Hair matte. May be at render resolution after optional neural refinement.
    pub hair_mask: Option<MaskBuffer>,
    /// Optional eye/sclera mask `[0.0, 1.0]` at proxy resolution.
    pub eye_mask: Option<MaskBuffer>,
    /// Optional teeth mask `[0.0, 1.0]` at proxy resolution.
    pub teeth_mask: Option<MaskBuffer>,
    /// Optional upper/lower lip mask `[0.0, 1.0]` at proxy resolution.
    pub lip_mask: Option<MaskBuffer>,
    /// Isolated blemish probability map `[0.0, 1.0]` at proxy resolution.
    pub blemish_mask: Option<MaskBuffer>,
    pub blemish_count: usize,
    /// Detected faces with normalized bounding boxes and optional facial anchors.
    pub faces: Vec<FaceSummary>,
    /// Detected full/half-body skeletons (COCO-17 keypoints) for semantic body reshaping.
    pub bodies: Vec<BodyPose>,
}

/// Trait implemented by both the built-in heuristic analyzer and ONNX Runtime (`ort`) providers
/// (BiSeNet semantic parsing + MediaPipe FaceMesh / InsightFace landmarks).
pub trait VisionProvider: Send + Sync {
    fn name(&self) -> &'static str;

    /// Analyze a proxy-resolution linear image (recommended long edge: 512px).
    fn analyze_proxy(&self, proxy: &LinearImage) -> Result<VisionAnalysis>;

    /// Called only for hair edits. None keeps the cached semantic analysis.
    fn refine_hair(
        &self,
        _image: &LinearImage,
        _analysis: &VisionAnalysis,
    ) -> Result<Option<VisionAnalysis>> {
        Ok(None)
    }
}
