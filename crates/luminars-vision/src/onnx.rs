//! ONNX Runtime (`ort`) model registry, SHA256 integrity verification, and
//! [`OnnxVisionProvider`] (BiSeNet 19-class face parsing + MediaPipe FaceMesh 468-pt).
//!
//! Pretrained lightweight ONNX models are stored externally in `$LUMINARS_MODEL_DIR`
//! (default `.luminars/models`) and loaded lazily at runtime. When compiled without
//! `--features onnx` or when no model files are present locally, [`create_best_vision_provider`]
//! transparently falls back to [`crate::HeuristicVisionProvider`].

use crate::analyzer::HeuristicVisionProvider;
use crate::traits::VisionProvider;
use luminars_core::{LuminarsError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Preferred hardware execution provider for ONNX Runtime (`ort`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProvider {
    /// Automatically choose CoreML (macOS), DirectML/CUDA (Windows/Linux), or CPU.
    Auto,
    CoreMl,
    DirectMl,
    Cuda,
    Cpu,
}

impl ExecutionProvider {
    pub fn from_env() -> Self {
        match std::env::var("LUMINARS_ONNX_EP")
            .ok()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("coreml") => Self::CoreMl,
            Some("directml") | Some("dml") => Self::DirectMl,
            Some("cuda") => Self::Cuda,
            Some("cpu") => Self::Cpu,
            _ => Self::Auto,
        }
    }
}

/// Declarative descriptor for an external ONNX model artifact.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ModelSpec {
    pub id: String,
    pub task: ModelTask,
    pub filename: String,
    pub input_size: (u32, u32),
    /// Optional lowercase hex SHA256 digest checked prior to session loading.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Short description of expected input/output contract.
    pub contract_note: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelTask {
    FaceDetection,
    FaceParsing,
    FaceLandmarks,
    BodyPose,
    BlemishInpainting,
    ColorMatchLut,
    SegFormerFaceParsing,
    HairMatting,
}

/// Per-model local availability and integrity report.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ModelStatus {
    pub id: String,
    pub task: ModelTask,
    pub path: String,
    pub exists: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256_actual: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256_verified: Option<bool>,
    pub contract_note: String,
}

/// Summary of the ONNX runtime configuration and model catalog status.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ModelRegistryReport {
    pub onnx_feature_enabled: bool,
    pub root_dir: String,
    pub execution_provider: ExecutionProvider,
    pub active_vision_backend: String,
    pub models: Vec<ModelStatus>,
}

/// Manages local model paths (`$LUMINARS_MODEL_DIR` or `.luminars/models`).
#[derive(Debug, Clone)]
pub struct ModelRegistry {
    pub root_dir: PathBuf,
    pub provider: ExecutionProvider,
    pub catalog: Vec<ModelSpec>,
}

impl ModelRegistry {
    pub fn default_cache() -> Self {
        let root_dir = std::env::var_os("LUMINARS_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(".luminars/models"));
        Self {
            root_dir,
            provider: ExecutionProvider::from_env(),
            catalog: Self::recommended_catalog(),
        }
    }

    pub fn with_dir(root_dir: impl Into<PathBuf>, provider: ExecutionProvider) -> Self {
        Self {
            root_dir: root_dir.into(),
            provider,
            catalog: Self::recommended_catalog(),
        }
    }

    /// Supported model contracts. Model weights are supplied separately.
    pub fn recommended_catalog() -> Vec<ModelSpec> {
        vec![
            ModelSpec {
                id: "bisenet-celebamask-hq".into(),
                task: ModelTask::FaceParsing,
                filename: "bisenet_face_parsing_512.onnx".into(),
                input_size: (512, 512),
                sha256: None,
                contract_note:
                    "Input: [1,3,512,512] or [1,512,512,3] ImageNet-normalized RGB; Output: [1,19,H,W] CelebAMask-HQ logits"
                        .into(),
            },
            ModelSpec {
                id: "mediapipe-facemesh-468".into(),
                task: ModelTask::FaceLandmarks,
                filename: "face_landmark_468.onnx".into(),
                input_size: (192, 192),
                sha256: None,
                contract_note:
                    "Input: [1,192,192,3] or [1,3,192,192] [0,1] RGB; Output: >=1404 floats (468x3 landmarks) + optional confidence"
                        .into(),
            },
            ModelSpec {
                id: "lama-inpaint-512".into(),
                task: ModelTask::BlemishInpainting,
                filename: "lama_fp16_512.onnx".into(),
                input_size: (512, 512),
                sha256: None,
                contract_note:
                    "Optional future inpainting model: Input RGB + binary mask [1,1,512,512]"
                        .into(),
            },
            ModelSpec {
                id: "blazeface-short-range".into(),
                task: ModelTask::FaceDetection,
                filename: "face_detection_short_range.onnx".into(),
                input_size: (128, 128),
                sha256: None,
                contract_note:
                    "Input: [1,3,128,128] letterboxed RGB in [-1,1]; Output: regressors [1,896,16] + logits [1,896,1]"
                        .into(),
            },
            ModelSpec {
                id: "yolov8n-pose-640".into(),
                task: ModelTask::BodyPose,
                filename: "yolov8n_pose_640.onnx".into(),
                input_size: (640, 640),
                sha256: None,
                contract_note:
                    "Input: [1,3,640,640] letterboxed RGB in [0,1]; Output: [1,56,8400] COCO-17 multi-person skeletons"
                        .into(),
            },
            ModelSpec {
                id: "adalut-color-match".into(),
                task: ModelTask::ColorMatchLut,
                filename: "adalut_color_match_256.onnx".into(),
                input_size: (256, 256),
                sha256: None,
                contract_note:
                    "Neural Color Match / AdaLUT / Style-Transfer: Input 2x[1,3,256,256] or [1,6,256,256]; Output 3D LUT [1,3,N,N,N], basis weights [1,K], or stylized RGB [1,3,H,W]"
                        .into(),
            },
            ModelSpec {
                id: "segformer-b2-face-parsing".into(),
                task: ModelTask::SegFormerFaceParsing,
                filename: "segformer_b2.onnx".into(),
                input_size: (512, 512),
                sha256: None,
                contract_note: "ImageNet RGB [1,3,512,512] -> [1,19,H,W] face logits (yakhyo label order, hair=17)".into(),
            },
            ModelSpec {
                id: "vitmatte-b-composition-1k".into(),
                task: ModelTask::HairMatting,
                filename: "vitmatte_b_512.onnx".into(),
                input_size: (512, 512),
                sha256: None,
                contract_note: "NCHW [1,4,512,512] RGB in [-1,1] + trimap 0/128/255 divided by 255 -> [1,1,512,512] alpha".into(),
            },
        ]
    }

    pub fn find_task(&self, task: ModelTask) -> Option<&ModelSpec> {
        self.catalog.iter().find(|m| m.task == task)
    }

    pub fn resolve_path(&self, spec: &ModelSpec) -> PathBuf {
        self.root_dir.join(&spec.filename)
    }

    pub fn is_available(&self, spec: &ModelSpec) -> bool {
        self.resolve_path(spec).is_file()
    }

    /// Inspect local model availability and verify SHA256 digests when configured.
    pub fn inspect_status(&self, active_vision_backend: &str) -> ModelRegistryReport {
        let models = self
            .catalog
            .iter()
            .map(|spec| {
                let path = self.resolve_path(spec);
                let exists = path.is_file();
                let size_bytes = std::fs::metadata(&path).ok().map(|m| m.len());
                let (sha256_actual, sha256_verified) = if exists {
                    match compute_file_sha256(&path) {
                        Ok(actual) => {
                            let verified = spec
                                .sha256
                                .as_deref()
                                .map(|expected| expected.eq_ignore_ascii_case(&actual));
                            (Some(actual), verified)
                        }
                        Err(_) => (None, Some(false)),
                    }
                } else {
                    (None, None)
                };

                ModelStatus {
                    id: spec.id.clone(),
                    task: spec.task,
                    path: path.display().to_string(),
                    exists,
                    size_bytes,
                    sha256_actual,
                    sha256_verified,
                    contract_note: spec.contract_note.clone(),
                }
            })
            .collect();

        ModelRegistryReport {
            onnx_feature_enabled: cfg!(feature = "onnx"),
            root_dir: self.root_dir.display().to_string(),
            execution_provider: self.provider,
            active_vision_backend: active_vision_backend.to_string(),
            models,
        }
    }
}

/// Stream a file through SHA-256 and return its lowercase hex digest.
pub fn compute_file_sha256(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path).map_err(|source| LuminarsError::Io {
        path: Some(path.to_path_buf()),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|source| LuminarsError::Io {
            path: Some(path.to_path_buf()),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Verify a model file against an optional expected SHA-256 hex digest.
pub fn verify_model_sha256(path: &Path, expected: Option<&str>) -> Result<()> {
    let Some(expected_hex) = expected else {
        return Ok(());
    };
    let actual = compute_file_sha256(path)?;
    if !actual.eq_ignore_ascii_case(expected_hex) {
        return Err(LuminarsError::Vision(format!(
            "SHA256 mismatch for {}: expected {expected_hex}, got {actual}",
            path.display()
        )));
    }
    Ok(())
}

/// Select the strongest available [`VisionProvider`].
///
/// When compiled with `--features onnx` and a face parser or FaceMesh exists
/// under `registry`, initializes [`OnnxVisionProvider`]. Otherwise transparently falls
/// back to [`HeuristicVisionProvider`].
pub fn create_best_vision_provider(registry: &ModelRegistry) -> Arc<dyn VisionProvider> {
    #[cfg(feature = "onnx")]
    {
        match runtime::OnnxVisionProvider::try_from_registry(registry) {
            Ok(Some(provider)) => {
                tracing::info!(
                    backend = provider.name(),
                    model_dir = %registry.root_dir.display(),
                    ep = ?registry.provider,
                    "initialized ONNX Runtime vision provider"
                );
                return Arc::new(provider);
            }
            Ok(None) => {
                tracing::info!(
                    model_dir = %registry.root_dir.display(),
                    "no local ONNX models found; using built-in heuristic vision provider"
                );
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    model_dir = %registry.root_dir.display(),
                    "failed to initialize ONNX vision provider; falling back to heuristic provider"
                );
            }
        }
    }

    #[cfg(not(feature = "onnx"))]
    tracing::debug!(
        model_dir = %registry.root_dir.display(),
        "compiled without `onnx` feature; using built-in heuristic vision provider"
    );

    Arc::new(HeuristicVisionProvider)
}

#[cfg(feature = "onnx")]
pub mod runtime {
    use super::*;
    use crate::analyzer::{HeuristicVisionProvider, detect_blemish_candidates};
    use crate::bisenet::{TensorLayout, postprocess_bisenet, preprocess_bisenet};
    use crate::blazeface::{BlazeFaceDetection, postprocess_blazeface, preprocess_blazeface};
    use crate::facemesh::{
        FaceMeshNorm, FaceRoiCrop, postprocess_facemesh, preprocess_facemesh,
    };
    use crate::pose::{postprocess_yolov8_pose, preprocess_yolov8_pose};
    use crate::traits::VisionAnalysis;
    use luminars_core::{BodyPose, FaceSummary, LinearImage, MaskBuffer, NormalizedRect};
    use ort::environment::Environment;
    use ort::ep::{self, ExecutionProviderDispatch};
    use ort::session::Session;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::value::{TensorRef, ValueType};
    use std::sync::{Mutex, OnceLock};

    static ORT_ENV: OnceLock<Environment> = OnceLock::new();

    pub(crate) fn shared_ort_env() -> Result<&'static Environment> {
        if let Some(env) = ORT_ENV.get() {
            return Ok(env);
        }
        let env = ort::init()
            .with_name("luminars")
            .build()
            .map_err(|e| LuminarsError::Vision(format!("failed to init ONNX Runtime env: {e}")))?;
        let _ = ORT_ENV.set(env);
        Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
    }

    #[derive(Debug, Clone, Copy)]
    struct InputShapeSpec {
        width: u32,
        height: u32,
        layout: TensorLayout,
    }

    struct LoadedModel {
        session: Mutex<Session>,
        input: InputShapeSpec,
    }

    /// Production ONNX Runtime vision provider chaining Stage 0 BlazeFace / YOLOv8-Pose detection,
    /// Stage 1 SegFormer-B2 or BiSeNet 19-class face parsing (full-frame or per-face ROI) + optional ViTMatte,
    /// and Stage 2 MediaPipe FaceMesh 468-landmark detection.
    pub struct OnnxVisionProvider {
        detector: Option<LoadedModel>,
        parser: Option<LoadedModel>,
        segformer: bool,
        matte: Option<LoadedModel>,
        facemesh: Option<LoadedModel>,
        pose: Option<LoadedModel>,
        fallback: HeuristicVisionProvider,
    }

    impl OnnxVisionProvider {
        /// SegFormer-B2 and BiSeNet share a label order and preprocessing contract.
        /// Avoid loading both sets of weights. A bad optional model must not
        /// disable the other providers, or bypass digest verification.
        pub fn try_from_registry(registry: &ModelRegistry) -> Result<Option<Self>> {
            let load = |task, layout| -> Result<Option<LoadedModel>> {
                let Some(spec) = registry.find_task(task).filter(|s| registry.is_available(s)) else {
                    return Ok(None);
                };
                let path = registry.resolve_path(spec);
                verify_model_sha256(&path, spec.sha256.as_deref())?;
                load_session(&path, spec.input_size, layout, registry.provider).map(Some)
            };
            let optional = |task| match load(task, TensorLayout::Nchw) {
                Ok(model) => model,
                Err(err) => {
                    tracing::warn!(?task, error = %err, "skipping unavailable optional vision model");
                    None
                }
            };
            let detector = optional(ModelTask::FaceDetection);
            let (parser, segformer) = match optional(ModelTask::SegFormerFaceParsing) {
                Some(model) => (Some(model), true),
                None => (load(ModelTask::FaceParsing, TensorLayout::Nchw)?, false),
            };
            let facemesh = load(ModelTask::FaceLandmarks, TensorLayout::Nhwc)?;
            let pose = optional(ModelTask::BodyPose);
            if detector.is_none() && parser.is_none() && facemesh.is_none() && pose.is_none() {
                return Ok(None);
            }
            let matte = if parser.is_some() {
                optional(ModelTask::HairMatting)
            } else {
                None
            };
            Ok(Some(Self {
                detector,
                parser,
                segformer,
                matte,
                facemesh,
                pose,
                fallback: HeuristicVisionProvider,
            }))
        }

        /// Load explicitly from individual ONNX file paths (useful in custom integrations and tests).
        pub fn from_paths(
            bisenet_path: Option<&Path>,
            facemesh_path: Option<&Path>,
            provider: ExecutionProvider,
        ) -> Result<Self> {
            let bisenet = match bisenet_path {
                Some(p) => Some(load_session(p, (512, 512), TensorLayout::Nchw, provider)?),
                None => None,
            };
            let facemesh = match facemesh_path {
                Some(p) => Some(load_session(p, (192, 192), TensorLayout::Nhwc, provider)?),
                None => None,
            };
            if bisenet.is_none() && facemesh.is_none() {
                return Err(LuminarsError::Vision(
                    "OnnxVisionProvider requires at least one of BiSeNet or FaceMesh model paths"
                        .into(),
                ));
            }
            Ok(Self {
                detector: None,
                parser: bisenet,
                segformer: false,
                matte: None,
                facemesh,
                pose: None,
                fallback: HeuristicVisionProvider,
            })
        }

        fn run_pose(model: &LoadedModel, proxy: &LinearImage) -> Result<Vec<BodyPose>> {
            let (buf, lb) = preprocess_yolov8_pose(proxy, model.input.width, model.input.layout);
            let shape = match model.input.layout {
                TensorLayout::Nchw => [
                    1usize,
                    3,
                    model.input.height as usize,
                    model.input.width as usize,
                ],
                TensorLayout::Nhwc => [
                    1usize,
                    model.input.height as usize,
                    model.input.width as usize,
                    3,
                ],
            };
            let input_val = TensorRef::from_array_view((shape, buf.as_slice()))
                .map_err(|e| LuminarsError::Vision(format!("Pose tensor creation failed: {e}")))?;
            let mut session = model
                .session
                .lock()
                .map_err(|_| LuminarsError::Vision("Pose session mutex poisoned".into()))?;
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| LuminarsError::Vision(format!("Pose inference failed: {e}")))?;

            for (_name, value) in outputs.iter() {
                if let Ok((out_shape, slice)) = value.try_extract_tensor::<f32>()
                    && out_shape.len() == 3
                {
                    let d1 = out_shape[1] as usize;
                    let d2 = out_shape[2] as usize;
                    return Ok(postprocess_yolov8_pose(slice, d1, d2, lb, 0.35, 0.45));
                }
            }
            Ok(Vec::new())
        }

        fn run_blazeface(
            model: &LoadedModel,
            proxy: &LinearImage,
        ) -> Result<Vec<BlazeFaceDetection>> {
            let (buf, lb) = preprocess_blazeface(proxy, model.input.layout);
            let shape = match model.input.layout {
                TensorLayout::Nchw => [
                    1usize,
                    3,
                    model.input.height as usize,
                    model.input.width as usize,
                ],
                TensorLayout::Nhwc => [
                    1usize,
                    model.input.height as usize,
                    model.input.width as usize,
                    3,
                ],
            };
            let input_val = TensorRef::from_array_view((shape, buf.as_slice()))
                .map_err(|e| LuminarsError::Vision(format!("BlazeFace tensor creation failed: {e}")))?;

            let mut session = model
                .session
                .lock()
                .map_err(|_| LuminarsError::Vision("BlazeFace session mutex poisoned".into()))?;
            let outputs = session
                .run(ort::inputs![input_val])
                .map_err(|e| LuminarsError::Vision(format!("BlazeFace inference failed: {e}")))?;

            let mut regressors: Option<Vec<f32>> = None;
            let mut logits: Option<Vec<f32>> = None;
            for (_name, value) in outputs.iter() {
                if let Ok((_shape, slice)) = value.try_extract_tensor::<f32>() {
                    if slice.len() >= 896 * 16 && regressors.is_none() {
                        regressors = Some(slice.to_vec());
                    } else if slice.len() >= 896 && slice.len() < 896 * 16 && logits.is_none() {
                        logits = Some(slice.to_vec());
                    }
                }
            }
            match (regressors, logits) {
                (Some(reg), Some(log)) => Ok(postprocess_blazeface(&reg, &log, lb, 0.5, 0.3)),
                _ => Ok(Vec::new()),
            }
        }

        fn run_face_parser(
            model: &LoadedModel,
            proxy: &LinearImage,
        ) -> Result<crate::bisenet::BiSeNetMasks> {
            let buf = preprocess_bisenet(proxy, model.input.width, model.input.height, model.input.layout)?;
            let shape = match model.input.layout {
                TensorLayout::Nchw => {
                    [1usize, 3, model.input.height as usize, model.input.width as usize]
                }
                TensorLayout::Nhwc => {
                    [1usize, model.input.height as usize, model.input.width as usize, 3]
                }
            };
            let array = ndarray::Array4::from_shape_vec(shape, buf)
                .map_err(|e| LuminarsError::Vision(format!("face parser tensor shape error: {e}")))?;

            let mut guard = model
                .session
                .lock()
                .map_err(|_| LuminarsError::Vision("face parser session mutex poisoned".into()))?;
            let input_val = TensorRef::from_array_view(array.view())
                .map_err(|e| LuminarsError::Vision(format!("face parser TensorRef error: {e}")))?;
            let outputs = guard
                .run(ort::inputs![input_val])
                .map_err(|e| LuminarsError::Vision(format!("face parser inference failed: {e}")))?;

            let (out_shape, out_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| LuminarsError::Vision(format!("face parser output extract failed: {e}")))?;

            let dims: Vec<usize> = out_shape.iter().map(|&d| d.max(0) as usize).collect();
            if dims.len() != 4 || dims[0] != 1 || out_data.iter().any(|v| !v.is_finite()) {
                return Err(LuminarsError::Vision(format!(
                    "expected 4D face parser output logits, got shape {dims:?}"
                )));
            }

            // Detect NCHW [1, C, H, W] vs NHWC [1, H, W, C]
            let (classes, out_h, out_w, out_layout) = if matches!(dims[1], 2 | 19) || (!matches!(dims[3], 2 | 19) && dims[1] <= 32) {
                (dims[1], dims[2] as u32, dims[3] as u32, TensorLayout::Nchw)
            } else {
                (dims[3], dims[1] as u32, dims[2] as u32, TensorLayout::Nhwc)
            };

            postprocess_bisenet(out_data, classes, out_w, out_h, out_layout, proxy)
        }

        fn run_matte(model: &LoadedModel, edge: usize, data: Vec<f32>) -> Result<Vec<f32>> {
            let err = |e: String| LuminarsError::Vision(format!("ViTMatte-B: {e}"));
            let array = ndarray::Array4::from_shape_vec([1, 4, edge, edge], data)
                .map_err(|e| err(e.to_string()))?;
            let input = TensorRef::from_array_view(array.view()).map_err(|e| err(e.to_string()))?;
            let mut session = model.session.lock().map_err(|_| err("session poisoned".into()))?;
            let outputs = session.run(ort::inputs![input]).map_err(|e| err(e.to_string()))?;
            let (shape, alpha) = outputs[0].try_extract_tensor::<f32>().map_err(|e| err(e.to_string()))?;
            if !shape.iter().copied().eq([1, 1, edge as i64, edge as i64]) {
                return Err(err(format!("invalid alpha shape {shape:?}")));
            }
            Ok(alpha.to_vec())
        }

        fn run_facemesh(
            model: &LoadedModel,
            proxy: &LinearImage,
            roi: FaceRoiCrop,
        ) -> Result<Option<FaceSummary>> {
            let buf = preprocess_facemesh(
                proxy,
                roi,
                model.input.width,
                model.input.height,
                model.input.layout,
                FaceMeshNorm::ZeroToOne,
            )?;
            let shape = match model.input.layout {
                TensorLayout::Nchw => {
                    [1usize, 3, model.input.height as usize, model.input.width as usize]
                }
                TensorLayout::Nhwc => {
                    [1usize, model.input.height as usize, model.input.width as usize, 3]
                }
            };
            let array = ndarray::Array4::from_shape_vec(shape, buf)
                .map_err(|e| LuminarsError::Vision(format!("FaceMesh tensor shape error: {e}")))?;

            let mut guard = model
                .session
                .lock()
                .map_err(|_| LuminarsError::Vision("FaceMesh session mutex poisoned".into()))?;
            let input_val = TensorRef::from_array_view(array.view())
                .map_err(|e| LuminarsError::Vision(format!("FaceMesh TensorRef error: {e}")))?;
            let outputs = guard
                .run(ort::inputs![input_val])
                .map_err(|e| LuminarsError::Vision(format!("FaceMesh inference failed: {e}")))?;

            // Locate landmark tensor (>= 1404 floats) and optional scalar confidence tensor
            let mut landmarks_vec: Option<Vec<f32>> = None;
            let mut confidence_logit: Option<f32> = None;

            for idx in 0..outputs.len() {
                if let Ok((_, data)) = outputs[idx].try_extract_tensor::<f32>() {
                    if data.len() >= crate::facemesh::FACEMESH_NUM_LANDMARKS * 3
                        && landmarks_vec.is_none()
                    {
                        landmarks_vec = Some(data.to_vec());
                    } else if data.len() == 1 && confidence_logit.is_none() {
                        confidence_logit = Some(data[0]);
                    }
                }
            }

            let raw_landmarks = landmarks_vec.ok_or_else(|| {
                LuminarsError::Vision(
                    "FaceMesh model produced no output tensor with >= 1404 landmark floats".into(),
                )
            })?;

            postprocess_facemesh(
                &raw_landmarks,
                confidence_logit,
                roi,
                model.input.width,
                model.input.height,
                0,
            )
        }
    }

    impl VisionProvider for OnnxVisionProvider {
        fn name(&self) -> &'static str {
            if self.segformer {
                return match (&self.detector, &self.facemesh) {
                    (Some(_), Some(_)) => "onnx-blazeface+segformer-b2+facemesh",
                    (None, Some(_)) => "onnx-segformer-b2+facemesh",
                    (Some(_), None) => "onnx-blazeface+segformer-b2",
                    (None, None) => "onnx-segformer-b2",
                };
            }
            match (&self.detector, &self.parser, &self.facemesh) {
                (Some(_), Some(_), Some(_)) => "onnx-blazeface+bisenet+facemesh",
                (None, Some(_), Some(_)) => "onnx-bisenet+facemesh",
                (Some(_), Some(_), None) => "onnx-blazeface+bisenet",
                (Some(_), None, Some(_)) => "onnx-blazeface+facemesh",
                (None, Some(_), None) => "onnx-bisenet",
                (None, None, Some(_)) => "onnx-facemesh",
                (Some(_), None, None) => "onnx-blazeface",
                (None, None, None) => {
                    if self.pose.is_some() {
                        "onnx-yolov8-pose"
                    } else {
                        "onnx-empty"
                    }
                }
            }
        }

        fn refine_hair(
            &self,
            image: &LinearImage,
            analysis: &VisionAnalysis,
        ) -> Result<Option<VisionAnalysis>> {
            let (Some(model), Some(mask)) = (&self.matte, &analysis.hair_mask) else {
                return Ok(None);
            };
            if model.input.width != model.input.height || model.input.layout != TensorLayout::Nchw {
                return Err(LuminarsError::Vision("expected square NCHW ViTMatte input".into()));
            }
            let edge = model.input.width as usize;
            let mut ran = false;
            let alpha = crate::matting::refine(image, mask, edge, |input| {
                ran = true;
                Self::run_matte(model, edge, input)
            })?;
            if !ran {
                return Ok(None);
            }
            let mut refined = analysis.clone();
            refined.hair_mask = Some(alpha);
            refined.backend_name.push_str("+vitmatte-b");
            Ok(Some(refined))
        }

        fn analyze_proxy(&self, proxy: &LinearImage) -> Result<VisionAnalysis> {
            // Stage 0a: BlazeFace short-range multi-face & small-face detection
            let mut detected_boxes = match &self.detector {
                Some(det) => Self::run_blazeface(det, proxy)?,
                None => Vec::new(),
            };

            // Stage 0b: Multi-person COCO-17 body pose detection (runs early so tiny full-body
            // faces missed by 128x128 BlazeFace can still seed ROI parsing & FaceMesh!)
            let bodies = match &self.pose {
                Some(pose_model) => Self::run_pose(pose_model, proxy)?,
                None => Vec::new(),
            };

            if detected_boxes.is_empty() && !bodies.is_empty() {
                for body in &bodies {
                    if let Some(bbox) = face_bbox_from_body_pose(body, proxy.width, proxy.height) {
                        detected_boxes.push(BlazeFaceDetection {
                            confidence: body.confidence,
                            bbox,
                        });
                    }
                }
            }

            // Determine whether to run per-face ROI face parsing (multi-person or full-body small face)
            let use_roi_parser = !detected_boxes.is_empty()
                && (detected_boxes.len() > 1
                    || detected_boxes[0].bbox.width * detected_boxes[0].bbox.height < 0.14);

            // Stage 1: Semantic face parsing via SegFormer/BiSeNet (ROI-composited or full-frame)
            let (skin_mask, eye_mask, teeth_mask, lip_mask, hair_mask, coarse_face_bbox) =
                if let Some(parser) = &self.parser {
                    if use_roi_parser {
                        // Seed body skin from heuristic provider so arms/legs on full-body shots remain covered
                        let mut full_skin = self.fallback.analyze_proxy(proxy)?.skin_mask;
                        let mut full_eye = MaskBuffer::filled(proxy.width, proxy.height, 0.0)?;
                        let mut full_teeth = MaskBuffer::filled(proxy.width, proxy.height, 0.0)?;
                        let mut full_lip = MaskBuffer::filled(proxy.width, proxy.height, 0.0)?;
                        let mut full_hair = MaskBuffer::filled(proxy.width, proxy.height, 0.0)?;
                        let mut any_hair = false;

                        // Keep small faces large enough for the parser to resolve the eyes.
                        for det in &detected_boxes {
                            let (rx, ry, rw, rh) =
                                expanded_face_roi_px(det.bbox, proxy.width, proxy.height, 1.8);
                            if rw < 16 || rh < 16 {
                                continue;
                            }
                            let crop = proxy.extract_region(rx as i32, ry as i32, rw, rh)?;
                            let parsed = Self::run_face_parser(parser, &crop)?;
                            paste_mask_into(&mut full_skin, &parsed.skin_mask, rx, ry, true);
                            paste_mask_into(&mut full_eye, &parsed.eye_mask, rx, ry, false);
                            paste_mask_into(&mut full_teeth, &parsed.teeth_mask, rx, ry, false);
                            paste_mask_into(&mut full_lip, &parsed.lip_mask, rx, ry, false);
                            if let Some(ref hm) = parsed.hair_mask {
                                paste_mask_into(&mut full_hair, hm, rx, ry, false);
                                any_hair = true;
                            }
                        }
                        (
                            full_skin,
                            Some(full_eye),
                            Some(full_teeth),
                            Some(full_lip),
                            any_hair.then_some(full_hair),
                            Some(detected_boxes[0].bbox),
                        )
                    } else {
                        let parsed = Self::run_face_parser(parser, proxy)?;
                        (
                            parsed.skin_mask,
                            Some(parsed.eye_mask),
                            Some(parsed.teeth_mask),
                            Some(parsed.lip_mask),
                            parsed.hair_mask,
                            parsed.face_bbox,
                        )
                    }
                } else {
                    let heur = self.fallback.analyze_proxy(proxy)?;
                    (
                        heur.skin_mask,
                        heur.eye_mask,
                        heur.teeth_mask,
                        heur.lip_mask,
                        heur.hair_mask,
                        detected_boxes.first().map(|d| d.bbox),
                    )
                };

            // Stage 2: Per-face ROI-cropped FaceMesh 468-pt landmarks
            let target_boxes: Vec<(NormalizedRect, f32)> = if !detected_boxes.is_empty() {
                detected_boxes
                    .iter()
                    .map(|d| (d.bbox, d.confidence))
                    .collect()
            } else if let Some(bbox) = coarse_face_bbox {
                vec![(bbox, 0.9)]
            } else {
                Vec::new()
            };

            let mut faces = Vec::new();
            if let Some(facemesh) = &self.facemesh {
                if target_boxes.is_empty() {
                    if let Some(face) =
                        Self::run_facemesh(facemesh, proxy, FaceRoiCrop::full_frame())?
                    {
                        faces.push(face);
                    }
                } else {
                    for (idx, (bbox, det_conf)) in target_boxes.iter().enumerate() {
                        let roi = FaceRoiCrop::from_face_bbox(*bbox, proxy.width, proxy.height);
                        if let Some(mut face) = Self::run_facemesh(facemesh, proxy, roi)? {
                            face.index = idx;
                            faces.push(face);
                        } else {
                            faces.push(FaceSummary {
                                index: idx,
                                confidence: *det_conf,
                                bbox: *bbox,
                                area_ratio: bbox.width * bbox.height,
                                pose_deg: None,
                                anchors: Vec::new(),
                            });
                        }
                    }
                }
            } else {
                for (idx, (bbox, det_conf)) in target_boxes.iter().enumerate() {
                    faces.push(FaceSummary {
                        index: idx,
                        confidence: *det_conf,
                        bbox: *bbox,
                        area_ratio: bbox.width * bbox.height,
                        pose_deg: None,
                        anchors: Vec::new(),
                    });
                }
            }

            // Stage 3: Isolated blemish detection strictly inside feature-protected skin mask
            // (excludes eyes, lips, teeth, and hair so tiny-face pupils are never flagged as blemishes)
            let blemish_skin = {
                let mut prot: Option<MaskBuffer> = None;
                for m in [
                    eye_mask.as_ref(),
                    teeth_mask.as_ref(),
                    lip_mask.as_ref(),
                    hair_mask.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    prot = Some(match prot {
                        Some(acc) => crate::portrait::union_masks(&acc, m),
                        None => m.clone(),
                    });
                }
                match prot {
                    Some(p) => {
                        // Slightly expand feature protection by 2px so eye/lash rims stay 100% safe
                        let expanded = crate::mask_ops::box_filter(
                            &p.data,
                            p.width as usize,
                            p.height as usize,
                            2,
                        );
                        let prot_exp = MaskBuffer {
                            width: p.width,
                            height: p.height,
                            data: expanded
                                .into_iter()
                                .zip(p.data.iter())
                                .map(|(e, &orig)| (e * 2.2).max(orig).clamp(0.0, 1.0))
                                .collect(),
                        };
                        crate::portrait::subtract_mask(&skin_mask, &prot_exp, 1.0)
                    }
                    None => skin_mask.clone(),
                }
            };
            let (mut blemish_mask, blemish_count) = detect_blemish_candidates(proxy, &blemish_skin);

            // Back up the parser with landmark guards on small faces.
            let mut skin_mask = skin_mask;
            for face in &faces {
                let fw = face.bbox.width.max(0.02);
                let fh = face.bbox.height.max(0.02);
                let cx = face.bbox.x + fw * 0.5;
                let y0 = face.bbox.y;
                let find = |name: &str, fb: [f32; 2]| -> [f32; 2] {
                    face.anchors
                        .iter()
                        .find(|a| a.name == name)
                        .map(|a| [a.position.x, a.position.y])
                        .unwrap_or(fb)
                };
                let eye_l = find("left_eye_center", [cx - fw * 0.20, y0 + fh * 0.38]);
                let eye_r = find("right_eye_center", [cx + fw * 0.20, y0 + fh * 0.38]);
                let nose_tip = find("nose_tip", [cx, y0 + fh * 0.56]);
                let nose_l = find("nose_left_wing", [cx - fw * 0.11, y0 + fh * 0.57]);
                let nose_r = find("nose_right_wing", [cx + fw * 0.11, y0 + fh * 0.57]);
                let nostril_l = [0.5 * (nose_l[0] + nose_tip[0]), nose_tip[1] + fh * 0.035];
                let nostril_r = [0.5 * (nose_r[0] + nose_tip[0]), nose_tip[1] + fh * 0.035];
                let mouth_l = find("mouth_left", [cx - fw * 0.18, y0 + fh * 0.74]);
                let mouth_r = find("mouth_right", [cx + fw * 0.18, y0 + fh * 0.74]);
                let mouth = [
                    (mouth_l[0] + mouth_r[0]) * 0.5,
                    (mouth_l[1] + mouth_r[1]) * 0.5,
                ];
                protect_ellipse(&mut skin_mask, eye_l, fw * 0.14, fh * 0.08);
                protect_ellipse(&mut skin_mask, eye_r, fw * 0.14, fh * 0.08);
                protect_ellipse(&mut skin_mask, nostril_l, fw * 0.065, fh * 0.045);
                protect_ellipse(&mut skin_mask, nostril_r, fw * 0.065, fh * 0.045);
                protect_ellipse(&mut skin_mask, mouth, fw * 0.20, fh * 0.08);
                protect_ellipse(&mut blemish_mask, eye_l, fw * 0.16, fh * 0.10);
                protect_ellipse(&mut blemish_mask, eye_r, fw * 0.16, fh * 0.10);
                protect_ellipse(&mut blemish_mask, nostril_l, fw * 0.08, fh * 0.055);
                protect_ellipse(&mut blemish_mask, nostril_r, fw * 0.08, fh * 0.055);
                protect_ellipse(&mut blemish_mask, mouth, fw * 0.22, fh * 0.10);
            }

            Ok(VisionAnalysis {
                backend_name: self.name().to_string(),
                skin_mask,
                hair_mask,
                eye_mask,
                teeth_mask,
                lip_mask,
                blemish_mask: Some(blemish_mask),
                blemish_count,
                faces,
                bodies,
            })
        }
    }

    fn protect_ellipse(mask: &mut MaskBuffer, center: [f32; 2], rx: f32, ry: f32) {
        let w = mask.width as usize;
        let h = mask.height as usize;
        let wf = mask.width as f32;
        let hf = mask.height as f32;
        let x0 = (((center[0] - rx) * wf).floor() as isize).clamp(0, w as isize) as usize;
        let x1 = (((center[0] + rx) * wf).ceil() as isize).clamp(0, w as isize) as usize;
        let y0 = (((center[1] - ry) * hf).floor() as isize).clamp(0, h as isize) as usize;
        let y1 = (((center[1] + ry) * hf).ceil() as isize).clamp(0, h as isize) as usize;
        for y in y0..y1 {
            let dy = ((y as f32 + 0.5) / hf - center[1]) / ry.max(1e-4);
            for x in x0..x1 {
                let dx = ((x as f32 + 0.5) / wf - center[0]) / rx.max(1e-4);
                // Keep a fully protected core with a soft transition onto skin.
                let t = ((dx * dx + dy * dy - 0.55) / 0.45).clamp(0.0, 1.0);
                mask.data[y * w + x] *= t * t * (3.0 - 2.0 * t);
            }
        }
    }

    fn face_bbox_from_body_pose(body: &BodyPose, img_w: u32, img_h: u32) -> Option<NormalizedRect> {
        use luminars_core::coco_kp;
        let nose = body.kp(coco_kp::NOSE, 0.35)?;
        let mut pts = vec![nose];
        for idx in [
            coco_kp::LEFT_EYE,
            coco_kp::RIGHT_EYE,
            coco_kp::LEFT_EAR,
            coco_kp::RIGHT_EAR,
        ] {
            if let Some(p) = body.kp(idx, 0.35) {
                pts.push(p);
            }
        }
        if pts.len() < 3 {
            return None;
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for [x, y] in &pts {
            min_x = min_x.min(*x);
            max_x = max_x.max(*x);
            min_y = min_y.min(*y);
            max_y = max_y.max(*y);
        }
        // COCO positions are normalized independently on each axis. Estimate the
        // head size in pixels so a portrait frame doesn't stretch a square crop.
        let w = img_w as f32;
        let h = img_h as f32;
        let eye_span = match (body.kp(coco_kp::LEFT_EYE, 0.35), body.kp(coco_kp::RIGHT_EYE, 0.35)) {
            (Some(l), Some(r)) => ((l[0] - r[0]) * w).hypot((l[1] - r[1]) * h),
            _ => 0.0,
        };
        let side = ((max_x - min_x) * w * 1.10)
            .max((max_y - min_y) * h * 2.2)
            .max(eye_span * 2.5)
            .max(0.03 * w.min(h));
        let cx = (min_x + max_x) * 0.5;
        let cy = nose[1] - 0.08 * side / h;
        let x0 = (cx - side * 0.5 / w).clamp(0.0, 1.0);
        let y0 = (cy - side * 0.55 / h).clamp(0.0, 1.0);
        let x1 = (cx + side * 0.5 / w).clamp(0.0, 1.0);
        let y1 = (cy + side * 0.55 / h).clamp(0.0, 1.0);
        Some(NormalizedRect {
            x: x0,
            y: y0,
            width: (x1 - x0).max(0.02),
            height: (y1 - y0).max(0.02),
        })
    }

    #[cfg(test)]
    #[test]
    fn pose_face_crop_is_independent_of_frame_aspect_ratio() {
        use luminars_core::BodyKeypoint;
        let crop = |w: u32, h: u32, ears: bool| {
            let mut body = BodyPose {
                index: 0,
                confidence: 0.99,
                bbox: NormalizedRect { x: 0.0, y: 0.0, width: 1.0, height: 1.0 },
                keypoints: Vec::new(),
            };
            // Identical head in pixel coordinates, centered in different frames.
            for (dx, dy) in [(0., 0.), (20., -18.), (-20., -18.), (45., 0.), (-45., 0.)] {
                body.keypoints.push(BodyKeypoint {
                    x: 0.5 + dx / w as f32,
                    y: 0.5 + dy / h as f32,
                    confidence: 1.0,
                });
            }
            if !ears {
                body.keypoints.truncate(3);
            }
            let rect = face_bbox_from_body_pose(&body, w, h).unwrap();
            [rect.width * w as f32, rect.height * h as f32, (rect.y - 0.5) * h as f32]
        };
        for ears in [true, false] {
            let portrait = crop(320, 512, ears);
            let landscape = crop(512, 320, ears);
            assert!((90.0..110.0).contains(&portrait[0]));
            for (a, b) in portrait.into_iter().zip(landscape) {
                assert!((a - b).abs() < 1e-3, "{portrait:?} vs {landscape:?}");
            }
        }
    }

    fn expanded_face_roi_px(
        bbox: NormalizedRect,
        img_w: u32,
        img_h: u32,
        scale: f32,
    ) -> (u32, u32, u32, u32) {
        let cx = (bbox.x + bbox.width * 0.5) * img_w as f32;
        let cy = (bbox.y + bbox.height * 0.5) * img_h as f32;
        let side = (bbox.width * img_w as f32)
            .max(bbox.height * img_h as f32)
            * scale;
        let half = side * 0.5;
        let x0 = (cx - half).floor().clamp(0.0, (img_w - 1) as f32) as u32;
        let y0 = (cy - half).floor().clamp(0.0, (img_h - 1) as f32) as u32;
        let x1 = (cx + half).ceil().clamp((x0 + 1) as f32, img_w as f32) as u32;
        let y1 = (cy + half).ceil().clamp((y0 + 1) as f32, img_h as f32) as u32;
        (x0, y0, x1 - x0, y1 - y0)
    }

    fn paste_mask_into(
        dst: &mut MaskBuffer,
        src: &MaskBuffer,
        offset_x: u32,
        offset_y: u32,
        replace_inside: bool,
    ) {
        let dw = dst.width as usize;
        let dh = dst.height as usize;
        let sw = src.width as usize;
        let sh = src.height as usize;
        for y in 0..sh {
            let dy = offset_y as usize + y;
            if dy >= dh {
                continue;
            }
            for x in 0..sw {
                let dx = offset_x as usize + x;
                if dx >= dw {
                    continue;
                }
                let val = src.data[y * sw + x];
                let d_idx = dy * dw + dx;
                if replace_inside {
                    // Smoothly blend inside ROI (1.0 in core, feathered at 12% border)
                    let fx = (x as f32 / sw.max(1) as f32).min(1.0 - x as f32 / sw.max(1) as f32);
                    let fy = (y as f32 / sh.max(1) as f32).min(1.0 - y as f32 / sh.max(1) as f32);
                    let edge = (fx.min(fy) / 0.12).clamp(0.0, 1.0);
                    dst.data[d_idx] = dst.data[d_idx] * (1.0 - edge) + val * edge;
                } else {
                    dst.data[d_idx] = dst.data[d_idx].max(val);
                }
            }
        }
    }

    fn build_execution_providers(ep_pref: ExecutionProvider) -> Vec<ExecutionProviderDispatch> {
        let mut eps = Vec::new();
        match ep_pref {
            ExecutionProvider::Auto => {
                #[cfg(feature = "onnx-coreml")]
                eps.push(ep::CoreML::default().build());
                #[cfg(feature = "onnx-directml")]
                eps.push(ep::DirectML::default().build());
                #[cfg(feature = "onnx-cuda")]
                eps.push(ep::CUDA::default().build());
                eps.push(ep::CPU::default().build());
            }
            ExecutionProvider::CoreMl => {
                #[cfg(feature = "onnx-coreml")]
                eps.push(ep::CoreML::default().build());
                eps.push(ep::CPU::default().build());
            }
            ExecutionProvider::DirectMl => {
                #[cfg(feature = "onnx-directml")]
                eps.push(ep::DirectML::default().build());
                eps.push(ep::CPU::default().build());
            }
            ExecutionProvider::Cuda => {
                #[cfg(feature = "onnx-cuda")]
                eps.push(ep::CUDA::default().build());
                eps.push(ep::CPU::default().build());
            }
            ExecutionProvider::Cpu => {
                eps.push(ep::CPU::default().build());
            }
        }
        eps
    }

    fn load_session(
        path: &Path,
        fallback_size: (u32, u32),
        fallback_layout: TensorLayout,
        ep_pref: ExecutionProvider,
    ) -> Result<LoadedModel> {
        let env = shared_ort_env()?;
        let eps = build_execution_providers(ep_pref);
        let session = Session::builder(env)
            .map_err(|e| LuminarsError::Vision(format!("SessionBuilder init error: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| LuminarsError::Vision(format!("SessionBuilder opt error: {e}")))?
            .with_execution_providers(eps)
            .map_err(|e| LuminarsError::Vision(format!("SessionBuilder EP error: {e}")))?
            .commit_from_file(path)
            .map_err(|e| {
                LuminarsError::Vision(format!(
                    "failed to load ONNX model {}: {e}",
                    path.display()
                ))
            })?;

        let input = inspect_input_spec(&session, fallback_size, fallback_layout);
        tracing::info!(
            model = %path.display(),
            input_w = input.width,
            input_h = input.height,
            layout = ?input.layout,
            "loaded ONNX session"
        );
        Ok(LoadedModel {
            session: Mutex::new(session),
            input,
        })
    }

    fn inspect_input_spec(
        session: &Session,
        fallback_size: (u32, u32),
        fallback_layout: TensorLayout,
    ) -> InputShapeSpec {
        let Some(outlet) = session.inputs().first() else {
            return InputShapeSpec {
                width: fallback_size.0,
                height: fallback_size.1,
                layout: fallback_layout,
            };
        };

        if let ValueType::Tensor { shape, .. } = outlet.dtype()
            && shape.len() == 4
        {
            let d1 = shape[1];
            let d2 = shape[2];
            let d3 = shape[3];
            if d1 == 3 || (d1 == 4 && d3 != 3) {
                let h = if d2 > 0 { d2 as u32 } else { fallback_size.1 };
                let w = if d3 > 0 { d3 as u32 } else { fallback_size.0 };
                return InputShapeSpec {
                    width: w,
                    height: h,
                    layout: TensorLayout::Nchw,
                };
            }
            if d3 == 3 || d3 == 4 {
                let h = if d1 > 0 { d1 as u32 } else { fallback_size.1 };
                let w = if d2 > 0 { d2 as u32 } else { fallback_size.0 };
                return InputShapeSpec {
                    width: w,
                    height: h,
                    layout: TensorLayout::Nhwc,
                };
            }
        }

        InputShapeSpec {
            width: fallback_size.0,
            height: fallback_size.1,
            layout: fallback_layout,
        }
    }
}

#[cfg(feature = "onnx")]
pub use runtime::OnnxVisionProvider;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_verification_matches_and_rejects_mismatch() {
        let tmp = std::env::temp_dir().join(format!("luminars_sha_{}.bin", std::process::id()));
        std::fs::write(&tmp, b"luminars-onnx-test").unwrap();

        let digest = compute_file_sha256(&tmp).unwrap();
        assert_eq!(digest.len(), 64);
        verify_model_sha256(&tmp, Some(&digest)).unwrap();
        assert!(verify_model_sha256(&tmp, Some("0000deadbeef")).is_err());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn model_registry_reports_missing_models_cleanly() {
        let tmp = std::env::temp_dir().join(format!("luminars_reg_{}", std::process::id()));
        let reg = ModelRegistry::with_dir(&tmp, ExecutionProvider::Cpu);
        let report = reg.inspect_status("heuristic-lab-ycbcr-v1");
        assert_eq!(report.models.len(), 8);
        assert!(report.models.iter().all(|m| !m.exists));
    }
}
