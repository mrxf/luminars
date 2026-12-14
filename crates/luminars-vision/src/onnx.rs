//! ONNX model registry & execution-provider configuration scaffold.
//!
//! Designed so pretrained lightweight ONNX models (BiSeNet CelebAMask-HQ, MediaPipe
//! FaceMesh 468-pt, LaMa inpainting) are loaded lazily from a local cache directory
//! rather than embedded into the Rust binary.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Preferred hardware execution provider for ONNX Runtime (`ort`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProvider {
    /// Automatically choose CoreML (macOS), DirectML/CUDA (Windows/Linux), or CPU.
    Auto,
    CoreMl,
    DirectMl,
    Cuda,
    Cpu,
}

/// Declarative descriptor for an external ONNX model artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    pub task: ModelTask,
    pub filename: String,
    pub input_size: (u32, u32),
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelTask {
    FaceParsing,
    FaceLandmarks,
    BlemishInpainting,
}

/// Manages local model paths (`$LUMINARS_MODEL_DIR` or `~/.cache/luminars/models`).
#[derive(Debug, Clone)]
pub struct ModelRegistry {
    pub root_dir: PathBuf,
    pub provider: ExecutionProvider,
}

impl ModelRegistry {
    pub fn default_cache() -> Self {
        let root_dir = std::env::var_os("LUMINARS_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(".luminars/models"));
        Self {
            root_dir,
            provider: ExecutionProvider::Auto,
        }
    }

    /// Recommended MVP model catalog (~45MB total).
    pub fn recommended_catalog() -> Vec<ModelSpec> {
        vec![
            ModelSpec {
                id: "bisenet-celebamask-hq".into(),
                task: ModelTask::FaceParsing,
                filename: "bisenet_face_parsing_512.onnx".into(),
                input_size: (512, 512),
                sha256: None,
            },
            ModelSpec {
                id: "mediapipe-facemesh-468".into(),
                task: ModelTask::FaceLandmarks,
                filename: "face_landmark_468.onnx".into(),
                input_size: (192, 192),
                sha256: None,
            },
            ModelSpec {
                id: "lama-inpaint-512".into(),
                task: ModelTask::BlemishInpainting,
                filename: "lama_fp16_512.onnx".into(),
                input_size: (512, 512),
                sha256: None,
            },
        ]
    }

    pub fn resolve_path(&self, spec: &ModelSpec) -> PathBuf {
        self.root_dir.join(&spec.filename)
    }

    pub fn is_available(&self, spec: &ModelSpec) -> bool {
        self.resolve_path(spec).is_file()
    }
}
