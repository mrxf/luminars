pub mod analyzer;
pub mod bisenet;
pub mod blazeface;
pub mod color_match;
pub mod facemesh;
mod hair;
#[cfg(any(feature = "onnx", test))]
mod matting;
pub mod mask_ops;
pub mod onnx;
pub mod portrait;
pub mod pose;
pub mod traits;

pub use analyzer::{HeuristicVisionProvider, build_inspection_report};
pub use bisenet::{
    BISENET_NUM_CLASSES, BiSeNetMasks, CelebAClass, TensorLayout, postprocess_bisenet,
    preprocess_bisenet,
};
pub use blazeface::{
    BLAZEFACE_INPUT_SIZE, BLAZEFACE_NUM_ANCHORS, BlazeFaceDetection, LetterboxInfo,
    generate_blazeface_anchors, postprocess_blazeface, preprocess_blazeface,
};
pub use color_match::{
    ColorMatchConfig, ColorMatchMode, ColorMatchOutput, ColorStyleSummary,
    distill_lut_from_image_pair, match_color_style, summarize_color_style,
};
pub use facemesh::{
    FACEMESH_NUM_LANDMARKS, FaceMeshNorm, FaceRoiCrop, landmark_idx, postprocess_facemesh,
    preprocess_facemesh,
};
pub use mask_ops::{GuidedGuidanceStats, box_filter, guided_filter, guided_filter_upsample};
#[cfg(feature = "onnx")]
pub use onnx::OnnxVisionProvider;
pub use onnx::{
    ExecutionProvider, ModelRegistry, ModelRegistryReport, ModelSpec, ModelStatus, ModelTask,
    compute_file_sha256, create_best_vision_provider, verify_model_sha256,
};
pub use portrait::{
    MaskKind, MaskOp, MaskRecord, MaskRegistry, PORTRAIT_ANALYSIS_SCHEMA_VERSION, PortraitAnalysis,
    SubjectAnalysis, build_subject_soft_region_mask, intersect_masks, subtract_mask, union_masks,
};
pub use pose::{
    POSE_CHANNELS, POSE_INPUT_SIZE, POSE_NUM_KEYPOINTS, PoseLetterbox, postprocess_yolov8_pose,
    preprocess_yolov8_pose,
};
pub use traits::{VisionAnalysis, VisionProvider};
