//! High-level stateful [`LuminarsEngine`] orchestrating decode, vision, cache, and render.

use crate::quality::{PortraitQuality, assess_portrait};
use crate::cache::{AssetCache, CachedAsset, FileFingerprint};
use crate::history::{RevisionSummary, SessionHistory, compute_recipe_diff};
use luminars_core::{
    ContentCatalog, ImageDecoder, ImageEncoder, ImageInspection, LinearImage, Lut3D, OutputFormat,
    Recipe, Result, StandardImageIo, SubjectPortraitRecipe, XmpMetadata,
    find_companion_profile_by_uuid, parse_xmp_file,
};
use luminars_render::{
    RenderBackend, RenderInput, RenderOptions, compose_before_after, create_best_backend,
};
use luminars_vision::{
    ColorMatchConfig, ColorStyleSummary, ModelRegistry, ModelRegistryReport, PortraitAnalysis,
    SubjectAnalysis, VisionProvider, build_inspection_report, create_best_vision_provider,
    match_color_style,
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
    /// Matched, pre-encode measures. Absent for non-portraits or unaligned warps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub portrait_quality: Option<PortraitQuality>,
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

/// Request payload for `match_color` ("大师追色").
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MatchColorRequest {
    /// Path to the source image to be color-matched.
    pub source_path: PathBuf,
    /// Path to the reference style photo whose color palette & mood will be transferred.
    pub reference_path: PathBuf,
    /// Color matching algorithm configuration (mode, strength, skin protection, luma preservation, LUT size).
    #[serde(default)]
    pub config: ColorMatchConfig,
    /// Optional path to export the baked Adobe `.cube` 3D LUT file.
    #[serde(default)]
    pub out_lut_path: Option<PathBuf>,
    /// Optional path to export the editable Luminars Recipe JSON file.
    #[serde(default)]
    pub out_recipe_path: Option<PathBuf>,
    /// Optional path to immediately render the matched result image.
    #[serde(default)]
    pub output_image_path: Option<PathBuf>,
    /// Render against the cached proxy image (~1200px) when `output_image_path` is set (default: true).
    #[serde(default = "default_true")]
    pub preview_mode: bool,
    /// Optional custom max edge for preview mode (defaults to 1200px).
    #[serde(default = "default_preview_edge")]
    pub preview_max_edge: u32,
    /// When true and `output_image_path` is set, outputs a side-by-side `Before | After` strip.
    #[serde(default)]
    pub side_by_side_compare: bool,
}

/// Structured result returned after `match_color`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MatchColorResponse {
    pub backend_used: String,
    pub dual_domain_portrait: bool,
    pub lut_size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_lut_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_recipe_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered: Option<ApplyResponse>,
    pub recipe: Recipe,
    pub reference_style: ColorStyleSummary,
    pub diagnostics: Vec<String>,
    pub elapsed_ms: u64,
}

/// Request payload for `import_xmp` (Adobe Lightroom / ACR `.xmp` Preset & Creative Profile).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ImportXmpRequest {
    /// Path to the primary `.xmp` Preset or Creative Profile file.
    pub xmp_path: PathBuf,
    /// Optional explicit companion Creative Profile `.xmp` containing `crs:RGBTable`.
    /// When omitted, Luminars automatically scans the preset's directory for a matching `crs:UUID`.
    #[serde(default)]
    pub profile_xmp_path: Option<PathBuf>,
    /// Optional override for 3D LUT opacity in `[0.0, 1.0]` (defaults to XMP `crs:Look` Amount or `1.0`).
    #[serde(default)]
    pub lut_strength_override: Option<f32>,
    /// Portrait skin chroma protection when applying the XMP 3D LUT (`[0.0, 1.0]`).
    #[serde(default)]
    pub lut_skin_protect: f32,
    /// Optional destination path to export the extracted Adobe `.cube` 3D LUT file.
    #[serde(default)]
    pub out_lut_path: Option<PathBuf>,
    /// Optional destination path to export the translated Luminars Recipe JSON file.
    #[serde(default)]
    pub out_recipe_path: Option<PathBuf>,
    /// Optional source photo path to immediately render with the imported XMP preset/LUT.
    #[serde(default)]
    pub image_path: Option<PathBuf>,
    /// Optional destination path for the rendered photo (requires `image_path`).
    #[serde(default)]
    pub output_image_path: Option<PathBuf>,
    /// Render against the cached proxy image (~1200px) when rendering (default: true).
    #[serde(default = "default_true")]
    pub preview_mode: bool,
    /// Optional custom max edge for preview mode (defaults to 1200px).
    #[serde(default = "default_preview_edge")]
    pub preview_max_edge: u32,
    /// When true and rendering, outputs a side-by-side `Before | After` strip.
    #[serde(default)]
    pub side_by_side_compare: bool,
}

/// Structured result returned after `import_xmp`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ImportXmpResponse {
    pub metadata: XmpMetadata,
    pub has_embedded_lut: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lut_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_companion_profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_lut_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_recipe_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered: Option<ApplyResponse>,
    pub recipe: Recipe,
    pub warnings: Vec<String>,
    pub elapsed_ms: u64,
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
        let (asset, _full, hit) = self.get_or_analyze_asset_with_full(path, preview_max_edge, false)?;
        Ok((asset, hit))
    }

    /// Load or fetch cached proxy + semantic vision analysis for `path`, optionally retaining
    /// the already-decoded full-resolution [`LinearImage`] to avoid decoding RAW/raster inputs twice.
    fn get_or_analyze_asset_with_full(
        &self,
        path: &Path,
        preview_max_edge: u32,
        need_full: bool,
    ) -> Result<(Arc<CachedAsset>, Option<Arc<LinearImage>>, bool)> {
        let fp = FileFingerprint::from_path(path)?;
        if let Some(hit) = self.assets.get(&fp)
            && hit.preview_image.long_edge()
                >= preview_max_edge
                    .max(256)
                    .min(hit.full_width.max(hit.full_height))
        {
            let full = if need_full {
                Some(Arc::new(self.decoder.decode_path(path)?))
            } else {
                None
            };
            return Ok((hit, full, true));
        }

        let full = Arc::new(self.decoder.decode_path(path)?);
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
            hair_preview: Default::default(),
            analysis,
            portrait,
            inspection,
        });
        self.assets.insert(fp, asset.clone());
        let retained_full = if need_full { Some(full) } else { None };
        Ok((asset, retained_full, false))
    }

    fn load_lut_cached(&self, path: &Path) -> Result<Arc<Lut3D>> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Some(existing) = self.luts.read().expect("lut cache poisoned").get(&canonical) {
            return Ok(existing.clone());
        }
        let parsed = Arc::new(Lut3D::from_file(&canonical)?);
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

        let (asset, full_opt, cache_hit) =
            self.get_or_analyze_asset_with_full(&req.input_path, req.preview_max_edge, !req.preview_mode)?;

        let source_img = if req.preview_mode {
            if asset.preview_image.long_edge() > req.preview_max_edge {
                Arc::new(asset.preview_image.downscale_to_max_edge(req.preview_max_edge)?)
            } else {
                asset.preview_image.clone()
            }
        } else {
            match full_opt {
                Some(full) => full,
                None => Arc::new(self.decoder.decode_path(&req.input_path)?),
            }
        };

        let mut analysis = asset.analysis.clone();
        if req.recipe.retouch.hair_active() {
            if analysis.hair_mask.is_none() {
                return Err(luminars_core::LuminarsError::Vision(
                    "no reliable hair mask found; check inspect_image or install SegFormer-B2".into(),
                ));
            }
            // Always refine on the original input, before any crop, warp or recolor.
            let same_size = source_img.width == asset.preview_image.width
                && source_img.height == asset.preview_image.height;
            if same_size && let Some(cached) = asset.hair_preview.get() {
                analysis = cached.clone();
            } else if let Some(refined) = self.vision.refine_hair(&source_img, &analysis)? {
                analysis = Arc::new(refined);
                if same_size {
                    let _ = asset.hair_preview.set(analysis.clone());
                }
            }
        }
        let rendered = self.backend.render(&RenderInput {
            image: &source_img,
            recipe: &req.recipe,
            analysis: Some(&analysis),
            lut: lut.as_deref(),
            options: RenderOptions::default(),
        })?;

        let portrait_quality = assess_portrait(&source_img, &rendered, &asset.analysis, &req.recipe);
        let final_img = if req.side_by_side_compare {
            let aligned;
            let before = if req.recipe.geometry.is_noop() {
                source_img.as_ref()
            } else {
                aligned = luminars_render::cpu::apply_geometry(&source_img, &req.recipe.geometry)?;
                &aligned
            };
            compose_before_after(before, &rendered)?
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
            vision_backend: analysis.backend_name.clone(),
            cache_hit,
            portrait_quality,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Fast direct scenic / non-portrait render path: decodes the source image once and executes
    /// the color/detail/geometry/effects pipeline with `analysis: None` (skipping proxy creation,
    /// skin/feature mask estimation, and post-render portrait quality telemetry).
    pub fn apply_scenic_recipe(&self, req: &ApplyRequest) -> Result<ApplyResponse> {
        let started = Instant::now();
        req.recipe.validate()?;

        let lut = match &req.recipe.color.lut_path {
            Some(p) => Some(self.load_lut_cached(p)?),
            None => None,
        };

        let source_img = if req.preview_mode {
            Arc::new(
                self.decoder
                    .decode_preview_path(&req.input_path, req.preview_max_edge.max(256))?,
            )
        } else {
            Arc::new(self.decoder.decode_path(&req.input_path)?)
        };

        let rendered = self.backend.render(&RenderInput {
            image: &source_img,
            recipe: &req.recipe,
            analysis: None,
            lut: lut.as_deref(),
            options: RenderOptions::default(),
        })?;

        let final_img = if req.side_by_side_compare {
            let aligned;
            let before = if req.recipe.geometry.is_noop() {
                source_img.as_ref()
            } else {
                aligned = luminars_render::cpu::apply_geometry(&source_img, &req.recipe.geometry)?;
                &aligned
            };
            compose_before_after(before, &rendered)?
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
            vision_backend: "skipped-scenic".to_string(),
            cache_hit: false,
            portrait_quality: None,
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

    /// Tool 4: Commercial Color Matching ("大师追色") — transfer color style & mood from a
    /// reference photograph onto a source photograph via OkLab Sliced Optimal Transport
    /// (with Dual-Domain Portrait Matching) or Neural ONNX AdaLUT / Style-Transfer distillation.
    pub fn match_color(&self, req: &MatchColorRequest) -> Result<MatchColorResponse> {
        let started = Instant::now();
        req.config.validate()?;

        let (src_asset, src_hit) =
            self.get_or_analyze_asset(&req.source_path, req.preview_max_edge)?;
        let (ref_asset, _ref_hit) =
            self.get_or_analyze_asset(&req.reference_path, DEFAULT_PREVIEW_LONG_EDGE)?;

        let matched = match_color_style(
            &src_asset.preview_image,
            &ref_asset.preview_image,
            Some(&src_asset.analysis),
            Some(&ref_asset.analysis),
            &req.config,
            &self.registry,
            req.out_lut_path.as_deref(),
        )?;

        let out_lut_path_str = if let Some(lut_path) = &req.out_lut_path {
            matched.lut.write_cube_file(lut_path)?;
            let canonical =
                std::fs::canonicalize(lut_path).unwrap_or_else(|_| lut_path.to_path_buf());
            self.luts
                .write()
                .expect("lut cache poisoned")
                .insert(canonical, Arc::new(matched.lut.clone()));
            Some(lut_path.display().to_string())
        } else {
            None
        };

        let out_recipe_path_str = if let Some(recipe_path) = &req.out_recipe_path {
            if let Some(parent) = recipe_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|source| {
                    luminars_core::LuminarsError::Io {
                        path: Some(parent.to_path_buf()),
                        source,
                    }
                })?;
            }
            let json_text = serde_json::to_string_pretty(&matched.recipe)?;
            std::fs::write(recipe_path, json_text).map_err(|source| {
                luminars_core::LuminarsError::Io {
                    path: Some(recipe_path.clone()),
                    source,
                }
            })?;
            Some(recipe_path.display().to_string())
        } else {
            None
        };

        let rendered = if let Some(out_img_path) = &req.output_image_path {
            let render_start = Instant::now();
            let source_img = if req.preview_mode {
                if src_asset.preview_image.long_edge() > req.preview_max_edge {
                    Arc::new(
                        src_asset
                            .preview_image
                            .downscale_to_max_edge(req.preview_max_edge)?,
                    )
                } else {
                    src_asset.preview_image.clone()
                }
            } else {
                Arc::new(self.decoder.decode_path(&req.source_path)?)
            };

            let rendered_img = self.backend.render(&RenderInput {
                image: &source_img,
                recipe: &matched.recipe,
                analysis: Some(&src_asset.analysis),
                lut: Some(&matched.lut),
                options: RenderOptions::default(),
            })?;

            let portrait_quality = assess_portrait(
                &source_img,
                &rendered_img,
                &src_asset.analysis,
                &matched.recipe,
            );
            let final_img = if req.side_by_side_compare {
                let aligned;
                let before = if matched.recipe.geometry.is_noop() {
                    source_img.as_ref()
                } else {
                    aligned =
                        luminars_render::cpu::apply_geometry(&source_img, &matched.recipe.geometry)?;
                    &aligned
                };
                compose_before_after(before, &rendered_img)?
            } else {
                rendered_img
            };

            let fmt = OutputFormat::from_path(
                out_img_path,
                matched.recipe.output.jpeg_quality,
                matched.recipe.output.bit_depth_16 && !req.preview_mode,
            );
            self.encoder.encode_path(&final_img, out_img_path, fmt)?;

            Some(ApplyResponse {
                output_path: out_img_path.display().to_string(),
                width: final_img.width,
                height: final_img.height,
                preview_mode: req.preview_mode,
                side_by_side_compare: req.side_by_side_compare,
                render_backend: self.backend.name().to_string(),
                vision_backend: src_asset.analysis.backend_name.clone(),
                cache_hit: src_hit,
                portrait_quality,
                elapsed_ms: render_start.elapsed().as_millis() as u64,
            })
        } else {
            None
        };

        Ok(MatchColorResponse {
            backend_used: matched.backend_used,
            dual_domain_portrait: matched.dual_domain_portrait,
            lut_size: matched.lut.size,
            out_lut_path: out_lut_path_str,
            out_recipe_path: out_recipe_path_str,
            rendered,
            recipe: matched.recipe,
            reference_style: matched.reference_style,
            diagnostics: matched.diagnostics,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Tool 5: Import an Adobe Lightroom / Camera Raw `.xmp` Preset and/or Creative Profile
    /// (decoding embedded 16-bit `crs:RGBTable` 3D LUTs), optionally exporting `.cube` + `Recipe`
    /// and immediately rendering a preview or full-resolution photo.
    pub fn import_xmp(&self, req: &ImportXmpRequest) -> Result<ImportXmpResponse> {
        let started = Instant::now();
        let mut parsed = parse_xmp_file(&req.xmp_path)?;
        let mut lut = parsed.embedded_lut.take();
        let mut lut_source_path: Option<PathBuf> = lut.as_ref().map(|_| req.xmp_path.clone());
        let mut matched_companion_profile: Option<String> = None;

        // Resolve explicit or UUID-matched companion Creative Profile (.xmp with crs:RGBTable)
        if let Some(profile_path) = &req.profile_xmp_path {
            let prof = parse_xmp_file(profile_path)?;
            if let Some(prof_lut) = prof.embedded_lut {
                if let (Some(expected_uuid), Some(actual_uuid)) =
                    (&parsed.metadata.look_uuid, &prof.metadata.uuid)
                    && !expected_uuid.eq_ignore_ascii_case(actual_uuid)
                {
                    parsed.warnings.push(format!(
                        "Explicit profile {} (UUID {actual_uuid}) differs from preset crs:Look UUID {expected_uuid}; applying explicit profile LUT as requested.",
                        profile_path.display()
                    ));
                }
                if parsed.metadata.lut_primaries.is_none() {
                    parsed.metadata.lut_primaries = prof.metadata.lut_primaries;
                    parsed.metadata.lut_gamma = prof.metadata.lut_gamma;
                }
                lut = Some(prof_lut);
                lut_source_path = Some(profile_path.clone());
                matched_companion_profile = Some(profile_path.display().to_string());
            } else {
                parsed.warnings.push(format!(
                    "Explicit profile {} does not contain an embedded crs:RGBTable 3D LUT.",
                    profile_path.display()
                ));
            }
        } else if lut.is_none()
            && let Some(look_uuid) = parsed.metadata.look_uuid.clone()
            && let Some(parent_dir) = req.xmp_path.parent()
        {
            if let Some(found) = find_companion_profile_by_uuid(parent_dir, &look_uuid) {
                let prof = parse_xmp_file(&found)?;
                if let Some(prof_lut) = prof.embedded_lut {
                    parsed.metadata.lut_primaries = prof.metadata.lut_primaries;
                    parsed.metadata.lut_gamma = prof.metadata.lut_gamma;
                    lut = Some(prof_lut);
                    lut_source_path = Some(found.clone());
                    matched_companion_profile = Some(found.display().to_string());
                }
            } else {
                parsed.warnings.push(format!(
                    "Preset references companion Look Profile UUID {look_uuid} (Amount={:.2}), which was not found in {}; pass `profile_xmp_path` to pair a Creative Profile LUT.",
                    parsed.metadata.look_amount.unwrap_or(1.0),
                    parent_dir.display()
                ));
            }
        }

        // Configure LUT opacity, skin protection, and recipe.color.lut_path
        let mut recipe = parsed.recipe;
        let out_lut_path_str = if let Some(ref lut_val) = lut {
            recipe.color.lut_strength = req
                .lut_strength_override
                .or(parsed.metadata.look_amount)
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            recipe.color.lut_skin_protect = req.lut_skin_protect.clamp(0.0, 1.0);

            if let Some(out_lut) = &req.out_lut_path {
                lut_val.write_cube_file(out_lut)?;
                let canonical =
                    std::fs::canonicalize(out_lut).unwrap_or_else(|_| out_lut.to_path_buf());
                self.luts
                    .write()
                    .expect("lut cache poisoned")
                    .insert(canonical, Arc::new(lut_val.clone()));
                recipe.color.lut_path = Some(out_lut.clone());
                Some(out_lut.display().to_string())
            } else {
                // Point directly to the .xmp file; Lut3D::from_file decodes .xmp natively!
                recipe.color.lut_path = lut_source_path;
                None
            }
        } else {
            if req.out_lut_path.is_some() {
                parsed.warnings.push(
                    "out_lut_path was requested, but neither the preset nor companion profile contained an embedded 3D LUT."
                        .into(),
                );
            }
            None
        };

        recipe.validate()?;

        let out_recipe_path_str = if let Some(recipe_path) = &req.out_recipe_path {
            if let Some(parent) = recipe_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|source| {
                    luminars_core::LuminarsError::Io {
                        path: Some(parent.to_path_buf()),
                        source,
                    }
                })?;
            }
            let json_text = serde_json::to_string_pretty(&recipe)?;
            std::fs::write(recipe_path, json_text).map_err(|source| {
                luminars_core::LuminarsError::Io {
                    path: Some(recipe_path.clone()),
                    source,
                }
            })?;
            Some(recipe_path.display().to_string())
        } else {
            None
        };

        let rendered = if let (Some(img_path), Some(out_img_path)) =
            (&req.image_path, &req.output_image_path)
        {
            let render_start = Instant::now();
            let (asset, cache_hit) =
                self.get_or_analyze_asset(img_path, req.preview_max_edge)?;
            let source_img = if req.preview_mode {
                if asset.preview_image.long_edge() > req.preview_max_edge {
                    Arc::new(
                        asset
                            .preview_image
                            .downscale_to_max_edge(req.preview_max_edge)?,
                    )
                } else {
                    asset.preview_image.clone()
                }
            } else {
                Arc::new(self.decoder.decode_path(img_path)?)
            };

            let rendered_img = self.backend.render(&RenderInput {
                image: &source_img,
                recipe: &recipe,
                analysis: Some(&asset.analysis),
                lut: lut.as_ref(),
                options: RenderOptions::default(),
            })?;

            let portrait_quality =
                assess_portrait(&source_img, &rendered_img, &asset.analysis, &recipe);
            let final_img = if req.side_by_side_compare {
                let aligned;
                let before = if recipe.geometry.is_noop() {
                    source_img.as_ref()
                } else {
                    aligned = luminars_render::cpu::apply_geometry(&source_img, &recipe.geometry)?;
                    &aligned
                };
                compose_before_after(before, &rendered_img)?
            } else {
                rendered_img
            };

            let fmt = OutputFormat::from_path(
                out_img_path,
                recipe.output.jpeg_quality,
                recipe.output.bit_depth_16 && !req.preview_mode,
            );
            self.encoder.encode_path(&final_img, out_img_path, fmt)?;

            Some(ApplyResponse {
                output_path: out_img_path.display().to_string(),
                width: final_img.width,
                height: final_img.height,
                preview_mode: req.preview_mode,
                side_by_side_compare: req.side_by_side_compare,
                render_backend: self.backend.name().to_string(),
                vision_backend: asset.analysis.backend_name.clone(),
                cache_hit,
                portrait_quality,
                elapsed_ms: render_start.elapsed().as_millis() as u64,
            })
        } else {
            None
        };

        Ok(ImportXmpResponse {
            metadata: parsed.metadata,
            has_embedded_lut: lut.is_some(),
            lut_size: lut.as_ref().map(|l| l.size),
            matched_companion_profile,
            out_lut_path: out_lut_path_str,
            out_recipe_path: out_recipe_path_str,
            rendered,
            recipe,
            warnings: parsed.warnings,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }
}
