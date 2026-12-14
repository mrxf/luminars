//! High-level stateful [`LuminarsEngine`] orchestrating decode, vision, cache, and render.

use crate::cache::{AssetCache, CachedAsset, FileFingerprint};
use crate::history::{RevisionSummary, SessionHistory, compute_recipe_diff};
use luminars_core::{
    ContentCatalog, ImageDecoder, ImageEncoder, ImageInspection, Lut3D, OutputFormat, Recipe,
    Result, StandardImageIo, SubjectPortraitRecipe,
};
use luminars_render::{
    RenderBackend, RenderInput, RenderOptions, compose_before_after, create_best_backend,
};
use luminars_vision::{
    ModelRegistry, ModelRegistryReport, PortraitAnalysis, SubjectAnalysis, VisionProvider,
    build_inspection_report, create_best_vision_provider,
};
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Instant;

const VISION_PROXY_LONG_EDGE: u32 = 512;
const DEFAULT_PREVIEW_LONG_EDGE: u32 = 1200;

/// Request payload for `apply_recipe`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ApplyRequest {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub recipe: Recipe,
    /// Render against the cached proxy image (~1200px) for millisecond-scale AI iteration.
    #[serde(default = "default_true")]
    pub preview_mode: bool,
    /// Optional custom max edge for preview mode (defaults to 1200px).
    #[serde(default = "default_preview_edge")]
    pub preview_max_edge: u32,
    /// When true, outputs a side-by-side `Before | After` strip for VLM self-inspection.
    #[serde(default)]
    pub side_by_side_compare: bool,
}

fn default_true() -> bool {
    true
}

fn default_preview_edge() -> u32 {
    DEFAULT_PREVIEW_LONG_EDGE
}

/// Structured result returned after `apply_recipe`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ApplyResponse {
    pub output_path: String,
    pub width: u32,
    pub height: u32,
    pub preview_mode: bool,
    pub side_by_side_compare: bool,
    pub render_backend: String,
    pub vision_backend: String,
    pub cache_hit: bool,
    pub elapsed_ms: u64,
}

/// Request payload for `batch_export`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct BatchExportRequest {
    pub recipe: Recipe,
    pub input_paths: Vec<PathBuf>,
    pub output_dir: PathBuf,
    /// Filename suffix appended before the extension (default: `_retouched`).
    #[serde(default = "default_suffix")]
    pub filename_suffix: String,
    /// Optional output extension override (e.g. `"jpg"`, `"png"`, `"tif"`). Keeps source ext if omitted.
    #[serde(default)]
    pub format_override: Option<String>,
}

fn default_suffix() -> String {
    "_retouched".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct BatchItemResult {
    pub input_path: String,
    pub output_path: Option<String>,
    pub success: bool,
    pub elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct BatchExportResponse {
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub render_backend: String,
    pub total_elapsed_ms: u64,
    pub results: Vec<BatchItemResult>,
}

/// Structured portrait analysis & session state returned by `inspect_portrait`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PortraitInspection {
    pub analysis_id: String,
    pub source_path: String,
    pub width: u32,
    pub height: u32,
    pub vision_backend: String,
    pub subjects: Vec<SubjectAnalysis>,
    pub global_capabilities: Vec<String>,
    pub missing_capabilities: Vec<String>,
    pub current_revision_id: String,
    pub current_recipe: Recipe,
    pub cache_hit: bool,
}

/// Request payload for `preview_portrait_edit` and `apply_portrait_edit`.
///
/// Provide either a full `recipe` or incremental `subject_overrides` (which merge cleanly
/// onto the image's current committed session recipe by `subject_id`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PortraitEditRequest {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    /// Optional full replacement recipe. When omitted, starts from the image's current session recipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<Recipe>,
    /// Optional per-subject overrides merged by `subject_id` onto the base recipe.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subject_overrides: Vec<SubjectPortraitRecipe>,
    /// Optional override for `portrait.protect_features`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protect_features: Option<bool>,
    /// Optional optimistic concurrency token (`"initial"` or `"rev_0001"`).
    /// When set on `apply_portrait_edit`, fails with `revision_conflict` if the session moved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
    /// Render against cached proxy image (~1200px) when true, or full resolution when false.
    #[serde(default = "default_true")]
    pub preview_mode: bool,
    #[serde(default = "default_preview_edge")]
    pub preview_max_edge: u32,
    #[serde(default)]
    pub side_by_side_compare: bool,
}

/// Rollback metadata returned on committed portrait edits.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RollbackHandle {
    pub available: bool,
    /// Pass this `snapshot_id` to `rollback_portrait_edit` to undo this edit.
    pub snapshot_id: String,
}

/// Structured response returned by `preview_portrait_edit` and `apply_portrait_edit`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PortraitEditResponse {
    pub status: String,
    pub analysis_id: String,
    pub revision_id: String,
    pub output_path: String,
    pub width: u32,
    pub height: u32,
    pub preview_mode: bool,
    pub changed_subjects: Vec<String>,
    pub changed_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub rollback: RollbackHandle,
    pub cache_hit: bool,
    pub elapsed_ms: u64,
}

/// Request payload for `rollback_portrait_edit`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RollbackRequest {
    pub input_path: PathBuf,
    /// Target revision ID to restore (e.g. `"rev_0001"` or `"initial"`).
    pub target_revision_id: String,
    /// Optional output path to immediately re-render the rolled-back recipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_path: Option<PathBuf>,
    #[serde(default = "default_true")]
    pub preview_mode: bool,
}

/// Structured response returned by `rollback_portrait_edit`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RollbackResponse {
    pub status: String,
    pub previous_revision_id: String,
    pub restored_revision_id: String,
    pub restored_recipe: Recipe,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_path: Option<String>,
}

/// Core stateful service object shared across CLI invocations, MCP server sessions, and daemons.
pub struct LuminarsEngine {
    decoder: Arc<dyn ImageDecoder>,
    encoder: Arc<dyn ImageEncoder>,
    vision: Arc<dyn VisionProvider>,
    backend: Arc<dyn RenderBackend>,
    registry: ModelRegistry,
    content_catalog: ContentCatalog,
    assets: AssetCache,
    history: SessionHistory,
    luts: RwLock<HashMap<PathBuf, Arc<Lut3D>>>,
}

impl LuminarsEngine {
    /// Construct an engine with default raster I/O, best available vision provider
    /// (ONNX BiSeNet + FaceMesh when `--features onnx` and models are present, else heuristic),
    /// and best available render backend (`wgpu` if enabled & available, else Rayon CPU).
    pub fn with_defaults() -> Self {
        Self::with_model_registry(ModelRegistry::default_cache())
    }

    /// Construct an engine using an explicit [`ModelRegistry`] directory and EP configuration.
    pub fn with_model_registry(registry: ModelRegistry) -> Self {
        let io = Arc::new(StandardImageIo);
        let vision = create_best_vision_provider(&registry);
        Self {
            decoder: io.clone(),
            encoder: io,
            vision,
            backend: create_best_backend(),
            registry,
            content_catalog: ContentCatalog::builtin_starter(),
            assets: AssetCache::new(16),
            history: SessionHistory::new(),
            luts: RwLock::new(HashMap::new()),
        }
    }

    /// Construct an engine with custom pluggable providers (e.g., LibRaw decoder, custom ONNX session).
    pub fn with_components(
        decoder: Arc<dyn ImageDecoder>,
        encoder: Arc<dyn ImageEncoder>,
        vision: Arc<dyn VisionProvider>,
        backend: Arc<dyn RenderBackend>,
        cache_capacity: usize,
    ) -> Self {
        Self {
            decoder,
            encoder,
            vision,
            backend,
            registry: ModelRegistry::default_cache(),
            content_catalog: ContentCatalog::builtin_starter(),
            assets: AssetCache::new(cache_capacity),
            history: SessionHistory::new(),
            luts: RwLock::new(HashMap::new()),
        }
    }

    pub fn render_backend_name(&self) -> &'static str {
        self.backend.name()
    }

    pub fn vision_backend_name(&self) -> &'static str {
        self.vision.name()
    }

    /// Report ONNX runtime feature status, configured Execution Provider, and local model catalog.
    pub fn model_status(&self) -> ModelRegistryReport {
        self.registry.inspect_status(self.vision.name())
    }

    /// Return the verified, content-addressed 2D makeup & asset catalog.
    pub fn content_catalog(&self) -> &ContentCatalog {
        &self.content_catalog
    }

    /// Load or fetch cached proxy + semantic vision analysis for `path`.
    fn get_or_analyze_asset(&self, path: &Path, preview_max_edge: u32) -> Result<(Arc<CachedAsset>, bool)> {
        let fp = FileFingerprint::from_path(path)?;
        if let Some(hit) = self.assets.get(&fp)
            && hit.preview_image.long_edge() <= preview_max_edge.max(DEFAULT_PREVIEW_LONG_EDGE)
        {
            return Ok((hit, true));
        }

        let full = self.decoder.decode_path(path)?;
        let preview = Arc::new(full.downscale_to_max_edge(preview_max_edge.max(256))?);
        let vision_proxy = preview.downscale_to_max_edge(VISION_PROXY_LONG_EDGE)?;
        let analysis = Arc::new(self.vision.analyze_proxy(&vision_proxy)?);
        let fp_str = format!("{}:{}:{}", fp.path.display(), fp.len, fp.modified_ns);
        let portrait = Arc::new(PortraitAnalysis::from_vision_analysis(&fp_str, &analysis));
        let inspection = build_inspection_report(
            &path.display().to_string(),
            full.width,
            full.height,
            &vision_proxy,
            &analysis,
        );

        let asset = Arc::new(CachedAsset {
            full_width: full.width,
            full_height: full.height,
            preview_image: preview,
            analysis,
            portrait,
            inspection,
        });
        self.assets.insert(fp, asset.clone());
        Ok((asset, false))
    }

    fn load_lut_cached(&self, path: &Path) -> Result<Arc<Lut3D>> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Some(existing) = self.luts.read().expect("lut cache poisoned").get(&canonical) {
            return Ok(existing.clone());
        }
        let parsed = Arc::new(Lut3D::from_cube_file(&canonical)?);
        self.luts
            .write()
            .expect("lut cache poisoned")
            .insert(canonical, parsed.clone());
        Ok(parsed)
    }

    /// Tool 1: Quantitative diagnostic inspection (`inspect_image`).
    pub fn inspect_image(&self, path: &Path) -> Result<ImageInspection> {
        let (asset, _hit) = self.get_or_analyze_asset(path, DEFAULT_PREVIEW_LONG_EDGE)?;
        Ok(asset.inspection.clone())
    }

    /// Portrait Tool 1: Structured subject-level portrait analysis and current session state.
    pub fn inspect_portrait(&self, path: &Path) -> Result<PortraitInspection> {
        let (asset, cache_hit) = self.get_or_analyze_asset(path, DEFAULT_PREVIEW_LONG_EDGE)?;
        let (current_recipe, current_revision_id) = self.history.current_state(path);
        Ok(PortraitInspection {
            analysis_id: asset.portrait.analysis_id.clone(),
            source_path: path.display().to_string(),
            width: asset.full_width,
            height: asset.full_height,
            vision_backend: asset.portrait.backend_name.clone(),
            subjects: asset.portrait.subjects.clone(),
            global_capabilities: asset.portrait.global_capabilities.clone(),
            missing_capabilities: asset.portrait.missing_capabilities.clone(),
            current_revision_id,
            current_recipe,
            cache_hit,
        })
    }

    /// Portrait Tool 2: Non-mutating preview of a portrait edit (does not commit a revision).
    pub fn preview_portrait_edit(&self, req: &PortraitEditRequest) -> Result<PortraitEditResponse> {
        self.execute_portrait_edit(req, false)
    }

    /// Portrait Tool 3: Transactional portrait edit that commits a rollbackable snapshot revision.
    pub fn apply_portrait_edit(&self, req: &PortraitEditRequest) -> Result<PortraitEditResponse> {
        self.execute_portrait_edit(req, true)
    }

    fn execute_portrait_edit(
        &self,
        req: &PortraitEditRequest,
        commit_revision: bool,
    ) -> Result<PortraitEditResponse> {
        let started = Instant::now();
        let (asset, cache_hit) = self.get_or_analyze_asset(&req.input_path, req.preview_max_edge)?;
        let (current_recipe, current_revision_id) = self.history.current_state(&req.input_path);

        if commit_revision
            && let Some(ref expected) = req.expected_revision
            && expected != &current_revision_id
        {
            return Err(luminars_core::LuminarsError::InvalidRecipe(format!(
                "revision_conflict: expected revision '{expected}', but current revision is '{current_revision_id}'"
            )));
        }

        let mut candidate = req.recipe.clone().unwrap_or_else(|| current_recipe.clone());
        if let Some(pf) = req.protect_features {
            candidate.portrait.protect_features = pf;
        }
        for ov in &req.subject_overrides {
            if let Some(existing) = candidate.portrait.subject_mut(&ov.subject_id) {
                *existing = ov.clone();
            } else {
                candidate.portrait.subjects.push(ov.clone());
            }
        }
        candidate.validate()?;

        let mut warnings = Vec::new();
        warnings.extend(self.content_catalog.resolve_makeup(&mut candidate.makeup));
        for subj in &mut candidate.portrait.subjects {
            if let Some(ref mut mk) = subj.makeup {
                warnings.extend(self.content_catalog.resolve_makeup(mk));
            }
        }
        for subj in &candidate.portrait.subjects {
            if asset.portrait.subject(&subj.subject_id).is_none() {
                warnings.push(format!(
                    "subject_not_found:{}:no detected face matches this subject_id",
                    subj.subject_id
                ));
            }
        }

        let apply_res = self.apply_recipe(&ApplyRequest {
            input_path: req.input_path.clone(),
            output_path: req.output_path.clone(),
            recipe: candidate.clone(),
            preview_mode: req.preview_mode,
            preview_max_edge: req.preview_max_edge,
            side_by_side_compare: req.side_by_side_compare,
        })?;

        let (revision_id, changed_subjects, changed_paths, rollback) = if commit_revision {
            let snap = self.history.commit(
                &req.input_path,
                asset.portrait.analysis_id.clone(),
                "apply_portrait_edit".to_string(),
                candidate,
                Some(req.output_path.clone()),
            );
            (
                snap.revision_id,
                snap.changed_subjects,
                snap.changed_paths,
                RollbackHandle {
                    available: true,
                    snapshot_id: snap.parent_revision_id,
                },
            )
        } else {
            let (cs, cp) = compute_recipe_diff(&current_recipe, &candidate);
            (
                current_revision_id.clone(),
                cs,
                cp,
                RollbackHandle {
                    available: false,
                    snapshot_id: current_revision_id,
                },
            )
        };

        Ok(PortraitEditResponse {
            status: if commit_revision {
                "applied".to_string()
            } else {
                "previewed".to_string()
            },
            analysis_id: asset.portrait.analysis_id.clone(),
            revision_id,
            output_path: apply_res.output_path,
            width: apply_res.width,
            height: apply_res.height,
            preview_mode: apply_res.preview_mode,
            changed_subjects,
            changed_paths,
            warnings,
            rollback,
            cache_hit: cache_hit || apply_res.cache_hit,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Portrait Tool 4: Roll back an image's session recipe to a previous revision snapshot.
    pub fn rollback_portrait_edit(&self, req: &RollbackRequest) -> Result<RollbackResponse> {
        let (restored_recipe, restored_revision_id, previous_revision_id) =
            self.history
                .rollback_to(&req.input_path, &req.target_revision_id)?;

        let output_path = if let Some(ref out) = req.output_path {
            let rendered = self.apply_recipe(&ApplyRequest {
                input_path: req.input_path.clone(),
                output_path: out.clone(),
                recipe: restored_recipe.clone(),
                preview_mode: req.preview_mode,
                preview_max_edge: DEFAULT_PREVIEW_LONG_EDGE,
                side_by_side_compare: false,
            })?;
            Some(rendered.output_path)
        } else {
            None
        };

        Ok(RollbackResponse {
            status: "rolled_back".to_string(),
            previous_revision_id,
            restored_revision_id,
            restored_recipe,
            output_path,
        })
    }

    /// Portrait Tool 5: List all committed portrait edit revisions for an image.
    pub fn list_portrait_history(&self, path: &Path) -> Vec<RevisionSummary> {
        self.history.list(path)
    }

    /// Tool 2: Render a declarative [`Recipe`] in fast preview mode or full-resolution export mode.
    pub fn apply_recipe(&self, req: &ApplyRequest) -> Result<ApplyResponse> {
        let started = Instant::now();
        req.recipe.validate()?;

        let lut = match &req.recipe.color.lut_path {
            Some(p) => Some(self.load_lut_cached(p)?),
            None => None,
        };

        let (asset, cache_hit) = self.get_or_analyze_asset(&req.input_path, req.preview_max_edge)?;

        let source_img = if req.preview_mode {
            if asset.preview_image.long_edge() > req.preview_max_edge {
                Arc::new(asset.preview_image.downscale_to_max_edge(req.preview_max_edge)?)
            } else {
                asset.preview_image.clone()
            }
        } else {
            Arc::new(self.decoder.decode_path(&req.input_path)?)
        };

        let rendered = self.backend.render(&RenderInput {
            image: &source_img,
            recipe: &req.recipe,
            analysis: Some(&asset.analysis),
            lut: lut.as_deref(),
            options: RenderOptions::default(),
        })?;

        let final_img = if req.side_by_side_compare {
            compose_before_after(&source_img, &rendered)?
        } else {
            rendered
        };

        let fmt = OutputFormat::from_path(
            &req.output_path,
            req.recipe.output.jpeg_quality,
            req.recipe.output.bit_depth_16 && !req.preview_mode,
        );
        self.encoder.encode_path(&final_img, &req.output_path, fmt)?;

        Ok(ApplyResponse {
            output_path: req.output_path.display().to_string(),
            width: final_img.width,
            height: final_img.height,
            preview_mode: req.preview_mode,
            side_by_side_compare: req.side_by_side_compare,
            render_backend: self.backend.name().to_string(),
            vision_backend: asset.analysis.backend_name.clone(),
            cache_hit,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Tool 3: Parallel full-resolution batch export across a shoot using one validated recipe.
    ///
    /// Each image runs its own proxy semantic segmentation/face analysis so masks and liquify
    /// automatically adapt to different poses and compositions across the batch.
    pub fn batch_export(&self, req: &BatchExportRequest) -> Result<BatchExportResponse> {
        let started = Instant::now();
        req.recipe.validate()?;

        std::fs::create_dir_all(&req.output_dir).map_err(|source| {
            luminars_core::LuminarsError::Io {
                path: Some(req.output_dir.clone()),
                source,
            }
        })?;

        let results: Vec<BatchItemResult> = req
            .input_paths
            .par_iter()
            .map(|input_path| {
                let item_start = Instant::now();
                let stem = input_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image");
                let ext = req
                    .format_override
                    .as_deref()
                    .or_else(|| input_path.extension().and_then(|s| s.to_str()))
                    .unwrap_or("jpg");
                let out_path = req
                    .output_dir
                    .join(format!("{stem}{}.{ext}", req.filename_suffix));

                let apply_req = ApplyRequest {
                    input_path: input_path.clone(),
                    output_path: out_path.clone(),
                    recipe: req.recipe.clone(),
                    preview_mode: false,
                    preview_max_edge: DEFAULT_PREVIEW_LONG_EDGE,
                    side_by_side_compare: false,
                };

                match self.apply_recipe(&apply_req) {
                    Ok(_) => BatchItemResult {
                        input_path: input_path.display().to_string(),
                        output_path: Some(out_path.display().to_string()),
                        success: true,
                        elapsed_ms: item_start.elapsed().as_millis() as u64,
                        error: None,
                    },
                    Err(err) => BatchItemResult {
                        input_path: input_path.display().to_string(),
                        output_path: None,
                        success: false,
                        elapsed_ms: item_start.elapsed().as_millis() as u64,
                        error: Some(err.to_string()),
                    },
                }
            })
            .collect();

        let succeeded = results.iter().filter(|r| r.success).count();
        let failed = results.len() - succeeded;

        Ok(BatchExportResponse {
            total: results.len(),
            succeeded,
            failed,
            render_backend: self.backend.name().to_string(),
            total_elapsed_ms: started.elapsed().as_millis() as u64,
            results,
        })
    }
}
