pub mod analyzer;
pub mod bisenet;
pub mod facemesh;
mod hair;
#[cfg(any(feature = "onnx", test))]
mod matting;
pub mod mask_ops;
pub mod onnx;
pub mod traits;

pub use analyzer::{HeuristicVisionProvider, build_inspection_report};
pub use bisenet::{
    BISENET_NUM_CLASSES, BiSeNetMasks, CelebAClass, TensorLayout, postprocess_bisenet,
    preprocess_bisenet,
};
pub use facemesh::{
    FACEMESH_NUM_LANDMARKS, FaceMeshNorm, FaceRoiCrop, landmark_idx, postprocess_facemesh,
    preprocess_facemesh,
};
pub use mask_ops::{box_filter, guided_filter, guided_filter_upsample};
#[cfg(feature = "onnx")]
pub use onnx::OnnxVisionProvider;
pub use onnx::{
    ExecutionProvider, ModelRegistry, ModelRegistryReport, ModelSpec, ModelStatus, ModelTask,
    compute_file_sha256, create_best_vision_provider, verify_model_sha256,
};
pub use traits::{VisionAnalysis, VisionProvider};
