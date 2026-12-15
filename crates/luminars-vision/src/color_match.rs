//! Commercial Color Matching ("大师追色") — Dual-Engine Stack:
//!
//! 1. **Pure-Rust OkLab Sliced Wasserstein Optimal Transport (Pitié IDT)** with optional
//!    **Dual-Domain Portrait Matching** (separate skin-to-skin and environment-to-environment
//!    distributions when both source and reference contain portraits) + native `lut_skin_protect`.
//! 2. **Neural ONNX Color Transfer / AdaLUT (`--features onnx`)**:
//!    Automatically adapts to:
//!    - Direct 3D LUT predictor outputs (`[1, 3, N, N, N]` or `[1, N, N, N, 3]`, e.g. AdaLUT/3D-LUT-Net)
//!    - Basis-LUT weight predictors (`[1, K]`, e.g. Image-Adaptive 3D LUT)
//!    - Photorealistic Neural Style Transfer image outputs (`[1, 3, H, W]` / `[1, H, W, 3]`),
//!      distilled into a regularized `33×33×33` Adobe `.cube` 3D LUT via weighted trilinear splatting
//!      + Laplacian diffusion so 60MP GPU/CPU exports run at full sharpness with zero neural blur.

use crate::onnx::ModelRegistry;
use crate::traits::VisionAnalysis;
use luminars_core::color::{
    linear_rgb_to_oklab, linear_to_srgb, oklab_to_srgb, rgb_to_hsl, srgb_to_oklab,
};
use luminars_core::{LinearImage, LuminarsError, Lut3D, MaskBuffer, Recipe, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Strategy selector for color matching.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ColorMatchMode {
    /// Use ONNX Neural AdaLUT / Style-Transfer model if compiled with `--features onnx` and
    /// present in the model directory; otherwise use OkLab Sliced Optimal Transport.
    #[default]
    Auto,
    /// Force pure-Rust OkLab Sliced Wasserstein Optimal Transport (zero external model deps).
    OptimalTransport,
    /// Require the ONNX Neural Color Match model (errors if unavailable).
    NeuralOnnx,
}

/// Tuning knobs for color matching.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ColorMatchConfig {
    pub mode: ColorMatchMode,
    /// Global strength of the matched color style (`[0.0, 1.0]`, default: `0.85`).
    pub strength: f32,
    /// Portrait skin chroma protection (`[0.0, 1.0]`, default: `0.60`).
    /// Preserves healthy skin hue when matching against strongly stylized references.
    pub skin_protect: f32,
    /// How much of the source image's original brightness/exposure to preserve (`[0.0, 1.0]`).
    /// `0.0` copies full reference contrast & tonal curve; `1.0` transfers color palette only.
    pub preserve_luma: f32,
    /// Resolution of the baked Adobe `.cube` 3D LUT (`17` or `33`, default: `33`).
    pub lut_size: usize,
    /// 3D Laplacian lattice smoothing iterations to guarantee banding-free transitions (`0..=6`).
    pub smooth_iterations: usize,
}

impl Default for ColorMatchConfig {
    fn default() -> Self {
        Self {
            mode: ColorMatchMode::Auto,
            strength: 0.85,
            skin_protect: 0.60,
            preserve_luma: 0.25,
            lut_size: 33,
            smooth_iterations: 2,
        }
    }
}

impl ColorMatchConfig {
    pub fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.strength) || !self.strength.is_finite() {
            return Err(LuminarsError::InvalidRecipe(format!(
                "color_match.strength must be in [0.0, 1.0], got {}",
                self.strength
            )));
        }
        if !(0.0..=1.0).contains(&self.skin_protect) || !self.skin_protect.is_finite() {
            return Err(LuminarsError::InvalidRecipe(format!(
                "color_match.skin_protect must be in [0.0, 1.0], got {}",
                self.skin_protect
            )));
        }
        if !(0.0..=1.0).contains(&self.preserve_luma) || !self.preserve_luma.is_finite() {
            return Err(LuminarsError::InvalidRecipe(format!(
                "color_match.preserve_luma must be in [0.0, 1.0], got {}",
                self.preserve_luma
            )));
        }
        if !(9..=65).contains(&self.lut_size) {
            return Err(LuminarsError::InvalidRecipe(format!(
                "color_match.lut_size must be in [9, 65], got {}",
                self.lut_size
            )));
        }
        Ok(())
    }
}

/// Quantitative color-style fingerprint of the reference image (useful for VLM reasoning).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ColorStyleSummary {
    pub mean_luma: f32,
    pub contrast_std: f32,
    pub black_floor_p02: f32,
    pub white_ceil_p98: f32,
    pub mean_chroma: f32,
    pub shadow_tint_hue_deg: f32,
    pub shadow_tint_strength: f32,
    pub highlight_tint_hue_deg: f32,
    pub highlight_tint_strength: f32,
    pub reference_skin_coverage: f32,
}

/// Complete output of a color match computation.
#[derive(Debug, Clone)]
pub struct ColorMatchOutput {
    pub backend_used: String,
    pub dual_domain_portrait: bool,
    pub lut: Lut3D,
    /// Editable Luminars Recipe wired to the matched LUT (plus skin protection & diagnostics).
    pub recipe: Recipe,
    pub reference_style: ColorStyleSummary,
    pub diagnostics: Vec<String>,
}

/// Compute a commercial color-match 3D LUT and editable [`Recipe`] transferring the color mood
/// of `reference` onto `source`.
pub fn match_color_style(
    source: &LinearImage,
    reference: &LinearImage,
    source_analysis: Option<&VisionAnalysis>,
    reference_analysis: Option<&VisionAnalysis>,
    config: &ColorMatchConfig,
    registry: &ModelRegistry,
    lut_output_path: Option<&Path>,
) -> Result<ColorMatchOutput> {
    config.validate()?;

    let reference_style = summarize_color_style(reference, reference_analysis);

    // 1. Try Neural ONNX AdaLUT / Style-Transfer engine when requested or available in Auto mode
    #[cfg(feature = "onnx")]
    {
        let should_try_neural = matches!(
            config.mode,
            ColorMatchMode::Auto | ColorMatchMode::NeuralOnnx
        );
        if should_try_neural {
            match neural::try_match_color_onnx(source, reference, config, registry) {
                Ok(Some((mut lut, backend_name))) => {
                    if config.smooth_iterations > 0 {
                        lut.smooth_lattice(config.smooth_iterations, 0.22);
                    }
                    return Ok(finalize_match_output(
                        backend_name,
                        false,
                        lut,
                        config,
                        reference_style,
                        lut_output_path,
                    ));
                }
                Ok(None) => {
                    if config.mode == ColorMatchMode::NeuralOnnx {
                        return Err(LuminarsError::Vision(format!(
                            "mode=neural_onnx requested, but no ColorMatchLut ONNX model found in {}",
                            registry.root_dir.display()
                        )));
                    }
                }
                Err(err) => {
                    if config.mode == ColorMatchMode::NeuralOnnx {
                        return Err(err);
                    }
                    tracing::warn!(
                        error = %err,
                        "ONNX neural color matcher failed; falling back to OkLab Sliced Optimal Transport"
                    );
                }
            }
        }
    }

    #[cfg(not(feature = "onnx"))]
    {
        let _ = registry;
        if config.mode == ColorMatchMode::NeuralOnnx {
            return Err(LuminarsError::Vision(
                "mode=neural_onnx requires compiling Luminars with `--features onnx`".into(),
            ));
        }
    }

    // 2. Pure-Rust OkLab Sliced Wasserstein Optimal Transport (+ Dual-Domain Portrait Matching)
    let (mut lut, dual_domain, backend_name) =
        compute_oklab_ot_lut(source, reference, source_analysis, reference_analysis, config);

    if config.smooth_iterations > 0 {
        lut.smooth_lattice(config.smooth_iterations, 0.25);
    }

    Ok(finalize_match_output(
        backend_name,
        dual_domain,
        lut,
        config,
        reference_style,
        lut_output_path,
    ))
}

fn finalize_match_output(
    backend_used: String,
    dual_domain_portrait: bool,
    lut: Lut3D,
    config: &ColorMatchConfig,
    reference_style: ColorStyleSummary,
    lut_output_path: Option<&Path>,
) -> ColorMatchOutput {
    let mut recipe = Recipe::default();
    recipe.note = Some(format!(
        "Matched color style via {backend_used} (strength={:.2}, skin_protect={:.2}, preserve_luma={:.2})",
        config.strength, config.skin_protect, config.preserve_luma
    ));
    recipe.color.lut_path = lut_output_path.map(|p| p.to_path_buf());
    recipe.color.lut_strength = config.strength;
    recipe.color.lut_skin_protect = config.skin_protect;

    let mut diagnostics = vec![format!(
        "Color match backend: {backend_used} (3D LUT {}^3, dual_domain_portrait={dual_domain_portrait}).",
        lut.size
    )];
    if reference_style.black_floor_p02 > 0.045 {
        diagnostics.push(format!(
            "Reference exhibits lifted matte film blacks (p02={:.2}); baked directly into the 3D LUT.",
            reference_style.black_floor_p02
        ));
    }
    if reference_style.shadow_tint_strength > 0.08 {
        diagnostics.push(format!(
            "Reference shadows lean toward hue {:.0}° (strength {:.2}); highlights lean toward hue {:.0}° (strength {:.2}).",
            reference_style.shadow_tint_hue_deg,
            reference_style.shadow_tint_strength,
            reference_style.highlight_tint_hue_deg,
            reference_style.highlight_tint_strength
        ));
    }
    if config.skin_protect > 0.35 {
        diagnostics.push(format!(
            "Skin chroma protection active ({:.2}) via recipe.color.lut_skin_protect so portrait skin tones stay natural.",
            config.skin_protect
        ));
    }

    ColorMatchOutput {
        backend_used,
        dual_domain_portrait,
        lut,
        recipe,
        reference_style,
        diagnostics,
    }
}

/// Analyze a reference image's tonal range, matte black lift, and shadow/highlight color tints.
pub fn summarize_color_style(
    img: &LinearImage,
    analysis: Option<&VisionAnalysis>,
) -> ColorStyleSummary {
    let mut lumas = Vec::with_capacity(img.pixels.len());
    let mut chroma_sum = 0.0f64;

    let mut sh_rgb = [0.0f64; 3];
    let mut sh_w = 0.0f64;
    let mut hi_rgb = [0.0f64; 3];
    let mut hi_w = 0.0f64;

    for px in &img.pixels {
        let sr = linear_to_srgb(px[0]);
        let sg = linear_to_srgb(px[1]);
        let sb = linear_to_srgb(px[2]);
        let y = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
        lumas.push(y);

        let oklab = linear_rgb_to_oklab([px[0], px[1], px[2]]);
        chroma_sum += (oklab[1] * oklab[1] + oklab[2] * oklab[2]).sqrt() as f64;

        if y < 0.30 {
            let w = (1.0 - y / 0.30) as f64;
            sh_rgb[0] += sr as f64 * w;
            sh_rgb[1] += sg as f64 * w;
            sh_rgb[2] += sb as f64 * w;
            sh_w += w;
        } else if y > 0.70 {
            let w = ((y - 0.70) / 0.30) as f64;
            hi_rgb[0] += sr as f64 * w;
            hi_rgb[1] += sg as f64 * w;
            hi_rgb[2] += sb as f64 * w;
            hi_w += w;
        }
    }

    let n = lumas.len().max(1) as f64;
    let mean_luma = (lumas.iter().map(|&v| v as f64).sum::<f64>() / n) as f32;
    let var = lumas
        .iter()
        .map(|&v| {
            let d = v as f64 - mean_luma as f64;
            d * d
        })
        .sum::<f64>()
        / n;

    lumas.sort_by(|a, b| a.total_cmp(b));
    let p02 = lumas[((lumas.len() as f32 * 0.02) as usize).min(lumas.len().saturating_sub(1))];
    let p98 = lumas[((lumas.len() as f32 * 0.98) as usize).min(lumas.len().saturating_sub(1))];

    let (sh_hue, sh_sat) = if sh_w > 1.0 {
        let hsl = rgb_to_hsl([
            (sh_rgb[0] / sh_w) as f32,
            (sh_rgb[1] / sh_w) as f32,
            (sh_rgb[2] / sh_w) as f32,
        ]);
        (hsl[0], hsl[1])
    } else {
        (0.0, 0.0)
    };
    let (hi_hue, hi_sat) = if hi_w > 1.0 {
        let hsl = rgb_to_hsl([
            (hi_rgb[0] / hi_w) as f32,
            (hi_rgb[1] / hi_w) as f32,
            (hi_rgb[2] / hi_w) as f32,
        ]);
        (hsl[0], hsl[1])
    } else {
        (0.0, 0.0)
    };

    let ref_skin_cov = match analysis {
        Some(a) => {
            let cnt = a.skin_mask.data.iter().filter(|&&v| v > 0.45).count();
            cnt as f32 / a.skin_mask.data.len().max(1) as f32
        }
        None => 0.0,
    };

    ColorStyleSummary {
        mean_luma: round3(mean_luma),
        contrast_std: round3(var.sqrt() as f32),
        black_floor_p02: round3(p02),
        white_ceil_p98: round3(p98),
        mean_chroma: round3((chroma_sum / n) as f32),
        shadow_tint_hue_deg: round2(sh_hue),
        shadow_tint_strength: round3(sh_sat),
        highlight_tint_hue_deg: round2(hi_hue),
        highlight_tint_strength: round3(hi_sat),
        reference_skin_coverage: round4(ref_skin_cov),
    }
}

// ============================================================================
// Engine A: Pure-Rust OkLab Sliced Wasserstein Optimal Transport (Pitié IDT)
// ============================================================================

const OT_QUANTILES: usize = 256;
const OT_ITERATIONS: usize = 16;
const OT_MAX_SAMPLES: usize = 8192;

#[derive(Clone)]
struct SlicedOtStep {
    rot: [[f32; 3]; 3],
    /// Monotone 1D quantile transfer curves along each rotated axis:
    /// maps normalized `(val - src_min) / (src_max - src_min)` -> target value.
    src_min: [f32; 3],
    src_max: [f32; 3],
    target_lut: [[f32; OT_QUANTILES]; 3],
    step_size: f32,
}

#[derive(Clone)]
struct SlicedOtTransform {
    steps: Vec<SlicedOtStep>,
}

impl SlicedOtTransform {
    /// Fit a continuous 3D Optimal Transport mapping from `src_pts` to `ref_pts` in OkLab space.
    fn fit(src_pts: &[[f32; 3]], ref_pts: &[[f32; 3]]) -> Self {
        if src_pts.is_empty() || ref_pts.is_empty() {
            return Self { steps: Vec::new() };
        }

        let mut cur = src_pts.to_vec();
        let mut steps = Vec::with_capacity(OT_ITERATIONS);

        for iter in 0..OT_ITERATIONS {
            let rot = deterministic_orthogonal_3x3(iter);
            let step_size = if iter < 4 { 0.85 } else { 0.65 };

            let mut src_min = [0.0f32; 3];
            let mut src_max = [1.0f32; 3];
            let mut target_lut = [[0.0f32; OT_QUANTILES]; 3];

            // Project source and reference points along all 3 orthogonal axes of `rot`
            let mut cur_rot: Vec<[f32; 3]> = cur.iter().map(|&p| mat3_mul(rot, p)).collect();
            let ref_rot: Vec<[f32; 3]> = ref_pts.iter().map(|&p| mat3_mul(rot, p)).collect();

            for axis in 0..3 {
                let mut s_vals: Vec<f32> = cur_rot.iter().map(|p| p[axis]).collect();
                let mut r_vals: Vec<f32> = ref_rot.iter().map(|p| p[axis]).collect();
                s_vals.sort_by(|a, b| a.total_cmp(b));
                r_vals.sort_by(|a, b| a.total_cmp(b));

                let s_lo = s_vals[0];
                let s_hi = (*s_vals.last().unwrap()).max(s_lo + 1e-4);
                src_min[axis] = s_lo;
                src_max[axis] = s_hi;

                // Build smooth 256-entry 1D transfer LUT: for uniform value `v` in [s_lo, s_hi],
                // find its empirical CDF quantile `q` in `s_vals`, then look up `r_vals[q]`.
                for bin in 0..OT_QUANTILES {
                    let frac = bin as f32 / (OT_QUANTILES - 1) as f32;
                    let v = s_lo + (s_hi - s_lo) * frac;
                    let rank = s_vals.partition_point(|&x| x < v);
                    let q = (rank as f32 / s_vals.len().max(1) as f32).clamp(0.0, 1.0);
                    let r_pos = q * (r_vals.len().saturating_sub(1)) as f32;
                    let ri0 = r_pos.floor() as usize;
                    let ri1 = (ri0 + 1).min(r_vals.len() - 1);
                    let rf = r_pos - ri0 as f32;
                    target_lut[axis][bin] = r_vals[ri0] + (r_vals[ri1] - r_vals[ri0]) * rf;
                }
            }

            let step = SlicedOtStep {
                rot,
                src_min,
                src_max,
                target_lut,
                step_size,
            };

            // Advance working source distribution
            for (pt, rpt) in cur.iter_mut().zip(cur_rot.iter_mut()) {
                let mut delta_rot = [0.0f32; 3];
                for axis in 0..3 {
                    let mapped = eval_1d_ot_axis(&step, axis, rpt[axis]);
                    delta_rot[axis] = (mapped - rpt[axis]) * step_size;
                }
                let delta_world = mat3_transpose_mul(rot, delta_rot);
                pt[0] += delta_world[0];
                pt[1] += delta_world[1];
                pt[2] += delta_world[2];
            }

            steps.push(step);
        }

        Self { steps }
    }

    #[inline]
    fn transform(&self, mut pt: [f32; 3]) -> [f32; 3] {
        for step in &self.steps {
            let rpt = mat3_mul(step.rot, pt);
            let mut delta_rot = [0.0f32; 3];
            for axis in 0..3 {
                let mapped = eval_1d_ot_axis(step, axis, rpt[axis]);
                delta_rot[axis] = (mapped - rpt[axis]) * step.step_size;
            }
            let delta = mat3_transpose_mul(step.rot, delta_rot);
            pt[0] += delta[0];
            pt[1] += delta[1];
            pt[2] += delta[2];
        }
        pt
    }
}

#[inline]
fn eval_1d_ot_axis(step: &SlicedOtStep, axis: usize, val: f32) -> f32 {
    let lo = step.src_min[axis];
    let hi = step.src_max[axis];
    let span = (hi - lo).max(1e-4);
    if val <= lo {
        // Linear tail extrapolation preserves out-of-distribution highlight/shadow ordering
        step.target_lut[axis][0] + (val - lo)
    } else if val >= hi {
        step.target_lut[axis][OT_QUANTILES - 1] + (val - hi)
    } else {
        let pos = ((val - lo) / span) * (OT_QUANTILES - 1) as f32;
        let i0 = (pos.floor() as usize).min(OT_QUANTILES - 1);
        let i1 = (i0 + 1).min(OT_QUANTILES - 1);
        let f = pos - i0 as f32;
        step.target_lut[axis][i0] + (step.target_lut[axis][i1] - step.target_lut[axis][i0]) * f
    }
}

fn compute_oklab_ot_lut(
    source: &LinearImage,
    reference: &LinearImage,
    source_analysis: Option<&VisionAnalysis>,
    reference_analysis: Option<&VisionAnalysis>,
    config: &ColorMatchConfig,
) -> (Lut3D, bool, String) {
    let src_all = sample_oklab_points(source, None, false, OT_MAX_SAMPLES);
    let ref_all = sample_oklab_points(reference, None, false, OT_MAX_SAMPLES);

    // Check if both images contain enough semantic skin for Dual-Domain Portrait Matching
    let src_skin_mask = source_analysis.map(|a| &a.skin_mask);
    let ref_skin_mask = reference_analysis.map(|a| &a.skin_mask);

    let dual_domain_models = match (src_skin_mask, ref_skin_mask) {
        (Some(sm), Some(rm)) => {
            let src_skin = sample_oklab_points(source, Some(sm), true, OT_MAX_SAMPLES / 2);
            let ref_skin = sample_oklab_points(reference, Some(rm), true, OT_MAX_SAMPLES / 2);
            let src_env = sample_oklab_points(source, Some(sm), false, OT_MAX_SAMPLES);
            let ref_env = sample_oklab_points(reference, Some(rm), false, OT_MAX_SAMPLES);

            if src_skin.len() >= 120 && ref_skin.len() >= 120 && src_env.len() >= 200 && ref_env.len() >= 200 {
                let skin_ot = SlicedOtTransform::fit(&src_skin, &ref_skin);
                let env_ot = SlicedOtTransform::fit(&src_env, &ref_env);
                // Compute average skin OkLab centroid to smoothly blend skin vs environment regions in the 3D LUT
                let mut centroid = [0.0f32; 3];
                for p in &src_skin {
                    centroid[0] += p[0];
                    centroid[1] += p[1];
                    centroid[2] += p[2];
                }
                let inv = 1.0 / src_skin.len() as f32;
                centroid[0] *= inv;
                centroid[1] *= inv;
                centroid[2] *= inv;
                Some((env_ot, skin_ot, centroid))
            } else {
                None
            }
        }
        _ => None,
    };

    let global_ot = if dual_domain_models.is_none() {
        Some(SlicedOtTransform::fit(&src_all, &ref_all))
    } else {
        None
    };

    let n = config.lut_size;
    let max_idx = (n - 1) as f32;
    let mut table = Vec::with_capacity(n * n * n);

    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let srgb = [r as f32 / max_idx, g as f32 / max_idx, b as f32 / max_idx];
                let ok_in = srgb_to_oklab(srgb);

                let mut ok_out = if let Some((ref env_ot, ref skin_ot, centroid)) = dual_domain_models {
                    let e = env_ot.transform(ok_in);
                    let s = skin_ot.transform(ok_in);
                    // Smooth Gaussian membership around source skin OkLab locus
                    let dl = (ok_in[0] - centroid[0]) / 0.25;
                    let da = (ok_in[1] - centroid[1]) / 0.065;
                    let db = (ok_in[2] - centroid[2]) / 0.065;
                    let w_skin = (-0.5 * (dl * dl + da * da + db * db)).exp();
                    [
                        e[0] + (s[0] - e[0]) * w_skin,
                        e[1] + (s[1] - e[1]) * w_skin,
                        e[2] + (s[2] - e[2]) * w_skin,
                    ]
                } else {
                    global_ot.as_ref().unwrap().transform(ok_in)
                };

                // Optional source luminance preservation
                if config.preserve_luma > 1e-4 {
                    ok_out[0] = ok_out[0] * (1.0 - config.preserve_luma) + ok_in[0] * config.preserve_luma;
                }

                // Soft gamut clamp in OkLab before converting back to sRGB
                ok_out[0] = ok_out[0].clamp(0.0, 1.0);
                ok_out[1] = ok_out[1].clamp(-0.35, 0.35);
                ok_out[2] = ok_out[2].clamp(-0.35, 0.35);

                table.push(oklab_to_srgb(ok_out));
            }
        }
    }

    let dual_domain = dual_domain_models.is_some();
    let backend_name = if dual_domain {
        "oklab-dual-domain-ot-v1".to_string()
    } else {
        "oklab-sliced-ot-v1".to_string()
    };

    let lut = Lut3D {
        title: Some(format!("Luminars Color Match ({backend_name})")),
        size: n,
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        table,
    };

    (lut, dual_domain, backend_name)
}

fn sample_oklab_points(
    img: &LinearImage,
    skin_mask: Option<&MaskBuffer>,
    select_skin: bool,
    max_samples: usize,
) -> Vec<[f32; 3]> {
    let total = img.pixels.len();
    if total == 0 {
        return Vec::new();
    }
    let step = (total / max_samples).max(1);
    let mut pts = Vec::with_capacity(max_samples.min(total));

    let mask_scaled = skin_mask.and_then(|m| {
        if m.width == img.width && m.height == img.height {
            Some(m.clone())
        } else {
            m.resize_bilinear(img.width, img.height).ok()
        }
    });

    for idx in (0..total).step_by(step) {
        if let Some(ref m) = mask_scaled {
            let sw = m.data[idx];
            if select_skin && sw < 0.55 {
                continue;
            }
            if !select_skin && sw > 0.35 {
                continue;
            }
        }
        let px = img.pixels[idx];
        pts.push(linear_rgb_to_oklab([px[0], px[1], px[2]]));
    }
    pts
}

/// Deterministic 3×3 orthogonal rotation matrix sequence covering the 3D sphere evenly.
fn deterministic_orthogonal_3x3(iter: usize) -> [[f32; 3]; 3] {
    if iter == 0 {
        // First iteration aligns pure canonical OkLab axes (L, a, b) directly!
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    // Golden-angle yaw/pitch/roll sequence via Gram-Schmidt orthonormalization
    let fi = iter as f32;
    let a = fi * 2.399_963_2; // golden angle
    let b = fi * 1.178_097_2;
    let c = fi * 0.713_998_3;

    let v0 = normalize3([a.cos() * b.cos(), a.sin() * b.cos(), b.sin()]);
    let raw1 = [-a.sin() * c.cos(), a.cos() * c.cos(), c.sin()];
    let d01 = dot3(v0, raw1);
    let v1 = normalize3([
        raw1[0] - d01 * v0[0],
        raw1[1] - d01 * v0[1],
        raw1[2] - d01 * v0[2],
    ]);
    let v2 = cross3(v0, v1);
    [v0, v1, v2]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let n = dot3(v, v).sqrt().max(1e-6);
    [v[0] / n, v[1] / n, v[2] / n]
}

#[inline]
fn mat3_mul(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}

#[inline]
fn mat3_transpose_mul(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

// ============================================================================
// Style-Proxy Distillation: Fit a Regularized 33^3 3D LUT from (Source -> Stylized)
// ============================================================================

/// Distill ANY `(source_proxy -> stylized_proxy)` neural color transfer result into a
/// smooth, 60MP-ready `lut_size^3` Adobe `.cube` 3D LUT via weighted trilinear splatting
/// and multi-pass Laplacian residual diffusion.
///
/// This enables photorealistic neural style-transfer models running at 256px to grade
/// 60MP images on GPU in milliseconds with zero neural blur or upscaling artifacts.
pub fn distill_lut_from_image_pair(
    source_srgb: &[[f32; 3]],
    stylized_srgb: &[[f32; 3]],
    lut_size: usize,
    preserve_luma: f32,
) -> Result<Lut3D> {
    if source_srgb.len() != stylized_srgb.len() || source_srgb.is_empty() {
        return Err(LuminarsError::Vision(
            "distill_lut_from_image_pair requires equal non-empty RGB slices".into(),
        ));
    }

    let n = lut_size.clamp(9, 65);
    let total_nodes = n * n * n;
    let max_idx = (n - 1) as f32;

    let mut delta_acc = vec![[0.0f64; 3]; total_nodes];
    let mut weight_acc = vec![0.0f64; total_nodes];

    // 1. Trilinear splat of color residuals `(stylized - source)` onto the 3D LUT lattice
    for (&src, &sty) in source_srgb.iter().zip(stylized_srgb.iter()) {
        let mut target = sty;
        if preserve_luma > 1e-4 {
            let l_src = 0.2126 * src[0] + 0.7152 * src[1] + 0.0722 * src[2];
            let l_sty = 0.2126 * sty[0] + 0.7152 * sty[1] + 0.0722 * sty[2];
            let l_shift = (l_src - l_sty) * preserve_luma;
            target = [
                (sty[0] + l_shift).clamp(0.0, 1.0),
                (sty[1] + l_shift).clamp(0.0, 1.0),
                (sty[2] + l_shift).clamp(0.0, 1.0),
            ];
        }

        let diff = [
            (target[0] - src[0]) as f64,
            (target[1] - src[1]) as f64,
            (target[2] - src[2]) as f64,
        ];

        let rx = src[0].clamp(0.0, 1.0) * max_idx;
        let gx = src[1].clamp(0.0, 1.0) * max_idx;
        let bx = src[2].clamp(0.0, 1.0) * max_idx;

        let r0 = (rx.floor() as usize).min(n - 1);
        let g0 = (gx.floor() as usize).min(n - 1);
        let b0 = (bx.floor() as usize).min(n - 1);
        let r1 = (r0 + 1).min(n - 1);
        let g1 = (g0 + 1).min(n - 1);
        let b1 = (b0 + 1).min(n - 1);

        let fr = (rx - r0 as f32) as f64;
        let fg = (gx - g0 as f32) as f64;
        let fb = (bx - b0 as f32) as f64;

        let corners = [
            (r0, g0, b0, (1.0 - fr) * (1.0 - fg) * (1.0 - fb)),
            (r1, g0, b0, fr * (1.0 - fg) * (1.0 - fb)),
            (r0, g1, b0, (1.0 - fr) * fg * (1.0 - fb)),
            (r1, g1, b0, fr * fg * (1.0 - fb)),
            (r0, g0, b1, (1.0 - fr) * (1.0 - fg) * fb),
            (r1, g0, b1, fr * (1.0 - fg) * fb),
            (r0, g1, b1, (1.0 - fr) * fg * fb),
            (r1, g1, b1, fr * fg * fb),
        ];

        for (ri, gi, bi, w) in corners {
            let idx = (bi * n + gi) * n + ri;
            delta_acc[idx][0] += diff[0] * w;
            delta_acc[idx][1] += diff[1] * w;
            delta_acc[idx][2] += diff[2] * w;
            weight_acc[idx] += w;
        }
    }

    // 2. Ridge-regularized initial residual field + global mean fallback for unobserved gamut cells
    let mut global_diff = [0.0f64; 3];
    let mut global_w = 0.0f64;
    for i in 0..total_nodes {
        global_diff[0] += delta_acc[i][0];
        global_diff[1] += delta_acc[i][1];
        global_diff[2] += delta_acc[i][2];
        global_w += weight_acc[i];
    }
    let prior = if global_w > 1e-6 {
        [
            (global_diff[0] / global_w) as f32,
            (global_diff[1] / global_w) as f32,
            (global_diff[2] / global_w) as f32,
        ]
    } else {
        [0.0; 3]
    };

    let lambda = 0.08f64;
    let mut residuals = vec![[0.0f32; 3]; total_nodes];
    let mut confidence = vec![0.0f32; total_nodes];
    for i in 0..total_nodes {
        let w = weight_acc[i];
        if w > 1e-6 {
            residuals[i] = [
                ((delta_acc[i][0] + lambda * prior[0] as f64) / (w + lambda)) as f32,
                ((delta_acc[i][1] + lambda * prior[1] as f64) / (w + lambda)) as f32,
                ((delta_acc[i][2] + lambda * prior[2] as f64) / (w + lambda)) as f32,
            ];
            confidence[i] = (w / (w + 1.0)) as f32;
        } else {
            residuals[i] = prior;
            confidence[i] = 0.0;
        }
    }

    // 3. Multi-pass 3D Laplacian diffusion propagates observed color transforms smoothly into empty cells
    let mut next_res = residuals.clone();
    for _ in 0..10 {
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let idx = (b * n + g) * n + r;
                    let conf = confidence[idx];
                    let mut acc = [0.0f32; 3];
                    let mut cnt = 0.0f32;
                    for (dr, dg, db) in [
                        (-1isize, 0, 0),
                        (1, 0, 0),
                        (0, -1, 0),
                        (0, 1, 0),
                        (0, 0, -1),
                        (0, 0, 1),
                    ] {
                        let nr = r as isize + dr;
                        let ng = g as isize + dg;
                        let nb = b as isize + db;
                        if nr >= 0
                            && nr < n as isize
                            && ng >= 0
                            && ng < n as isize
                            && nb >= 0
                            && nb < n as isize
                        {
                            let p = residuals[(nb as usize * n + ng as usize) * n + nr as usize];
                            acc[0] += p[0];
                            acc[1] += p[1];
                            acc[2] += p[2];
                            cnt += 1.0;
                        }
                    }
                    let avg = [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt];
                    let keep = conf * 0.85;
                    next_res[idx] = [
                        residuals[idx][0] * keep + avg[0] * (1.0 - keep),
                        residuals[idx][1] * keep + avg[1] * (1.0 - keep),
                        residuals[idx][2] * keep + avg[2] * (1.0 - keep),
                    ];
                }
            }
        }
        std::mem::swap(&mut residuals, &mut next_res);
    }

    // 4. Add diffused residuals to identity lattice
    let mut table = Vec::with_capacity(total_nodes);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let idx = (b * n + g) * n + r;
                let base = [r as f32 / max_idx, g as f32 / max_idx, b as f32 / max_idx];
                let d = residuals[idx];
                table.push([
                    (base[0] + d[0]).clamp(0.0, 1.0),
                    (base[1] + d[1]).clamp(0.0, 1.0),
                    (base[2] + d[2]).clamp(0.0, 1.0),
                ]);
            }
        }
    }

    Ok(Lut3D {
        title: Some("Luminars Neural Distilled 3D LUT".into()),
        size: n,
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        table,
    })
}

// ============================================================================
// Engine B: Neural ONNX Color Transfer / AdaLUT Runtime (`--features onnx`)
// ============================================================================

#[cfg(feature = "onnx")]
pub mod neural {
    use super::*;
    use crate::bisenet::TensorLayout;
    use crate::onnx::{ExecutionProvider, ModelTask, verify_model_sha256};
    use ort::ep::{self, ExecutionProviderDispatch};
    use ort::session::Session;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::value::{TensorRef, ValueType};

    pub(crate) fn try_match_color_onnx(
        source: &LinearImage,
        reference: &LinearImage,
        config: &ColorMatchConfig,
        registry: &ModelRegistry,
    ) -> Result<Option<(Lut3D, String)>> {
        let Some(spec) = registry.find_task(ModelTask::ColorMatchLut) else {
            return Ok(None);
        };
        if !registry.is_available(spec) {
            return Ok(None);
        }
        let path = registry.resolve_path(spec);
        verify_model_sha256(&path, spec.sha256.as_deref())?;

        let (lut, backend) =
            run_neural_color_match_session(&path, source, reference, config, registry.provider)?;
        Ok(Some((lut, backend)))
    }

    /// Execute an ONNX neural color-matching / AdaLUT / photorealistic style-transfer model directly.
    pub fn run_neural_color_match_session(
        model_path: &Path,
        source: &LinearImage,
        reference: &LinearImage,
        config: &ColorMatchConfig,
        ep_pref: ExecutionProvider,
    ) -> Result<(Lut3D, String)> {
        let env = crate::onnx::runtime::shared_ort_env()?;

        let eps = build_eps(ep_pref);
        let mut session = Session::builder(env)
            .map_err(|e| LuminarsError::Vision(format!("SessionBuilder error: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| LuminarsError::Vision(format!("SessionBuilder opt error: {e}")))?
            .with_execution_providers(eps)
            .map_err(|e| LuminarsError::Vision(format!("SessionBuilder EP error: {e}")))?
            .commit_from_file(model_path)
            .map_err(|e| {
                LuminarsError::Vision(format!(
                    "failed to load ColorMatchLut ONNX model {}: {e}",
                    model_path.display()
                ))
            })?;

        let inputs_info = session.inputs();
        if inputs_info.is_empty() {
            return Err(LuminarsError::Vision(
                "ColorMatchLut ONNX model has no inputs".into(),
            ));
        }

        // Inspect first input tensor to determine spatial size, layout, and 3-ch vs 6-ch concat
        let (in_w, in_h, in_ch, layout) = inspect_4d_input(inputs_info[0].dtype());
        let two_inputs = inputs_info.len() >= 2;

        let src_resized = source.resize(in_w, in_h)?;
        let ref_resized = reference.resize(in_w, in_h)?;

        let outputs = if two_inputs {
            let a0 = pack_rgb_array(&src_resized, layout)?;
            let a1 = pack_rgb_array(&ref_resized, layout)?;
            let t0 = TensorRef::from_array_view(a0.view())
                .map_err(|e| LuminarsError::Vision(format!("ORT input0 error: {e}")))?;
            let t1 = TensorRef::from_array_view(a1.view())
                .map_err(|e| LuminarsError::Vision(format!("ORT input1 error: {e}")))?;
            session
                .run(ort::inputs![t0, t1])
                .map_err(|e| LuminarsError::Vision(format!("ColorMatchLut run failed: {e}")))?
        } else if in_ch == 6 {
            let cat = pack_concat_6ch_array(&src_resized, &ref_resized, layout)?;
            let t0 = TensorRef::from_array_view(cat.view())
                .map_err(|e| LuminarsError::Vision(format!("ORT 6ch input error: {e}")))?;
            session
                .run(ort::inputs![t0])
                .map_err(|e| LuminarsError::Vision(format!("ColorMatchLut run failed: {e}")))?
        } else {
            let a0 = pack_rgb_array(&ref_resized, layout)?;
            let t0 = TensorRef::from_array_view(a0.view())
                .map_err(|e| LuminarsError::Vision(format!("ORT input error: {e}")))?;
            session
                .run(ort::inputs![t0])
                .map_err(|e| LuminarsError::Vision(format!("ColorMatchLut run failed: {e}")))?
        };

        let (out_shape, out_data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| LuminarsError::Vision(format!("ColorMatchLut output extract failed: {e}")))?;
        let dims: Vec<usize> = out_shape.iter().map(|&d| d.max(0) as usize).collect();

        // Paradigm 1: Direct Neural 3D LUT output (`3 * N^3` floats)
        if let Some(lut) = try_decode_direct_3d_lut(&dims, out_data, config) {
            return Ok((lut, "onnx-neural-adalut".into()));
        }

        // Paradigm 2: AdaLUT Basis-Weight vector (`[1, K]` with `2 <= K <= 16`)
        if out_data.len() >= 2 && out_data.len() <= 16 {
            let lut = combine_basis_luts(out_data, config.lut_size, config.preserve_luma);
            return Ok((lut, "onnx-neural-adalut-basis".into()));
        }

        // Paradigm 3: Photorealistic Neural Style Transfer image output (`[1, 3, H, W]` or `[1, H, W, 3]`)
        if dims.len() == 4 {
            let (out_h, out_w, out_layout) = if dims[1] == 3 {
                (dims[2] as u32, dims[3] as u32, TensorLayout::Nchw)
            } else if dims[3] == 3 {
                (dims[1] as u32, dims[2] as u32, TensorLayout::Nhwc)
            } else {
                return Err(LuminarsError::Vision(format!(
                    "unsupported 4D ColorMatchLut output shape: {dims:?}"
                )));
            };

            let src_for_fit = if src_resized.width == out_w && src_resized.height == out_h {
                src_resized
            } else {
                source.resize(out_w, out_h)?
            };
            let src_srgb: Vec<[f32; 3]> = src_for_fit
                .pixels
                .iter()
                .map(|p| [linear_to_srgb(p[0]), linear_to_srgb(p[1]), linear_to_srgb(p[2])])
                .collect();
            let sty_srgb = unpack_rgb_srgb(out_data, out_w, out_h, out_layout);
            let lut = distill_lut_from_image_pair(
                &src_srgb,
                &sty_srgb,
                config.lut_size,
                config.preserve_luma,
            )?;
            return Ok((lut, "onnx-neural-style-distilled-lut".into()));
        }

        Err(LuminarsError::Vision(format!(
            "unrecognized ColorMatchLut ONNX output shape {dims:?} (len={})",
            out_data.len()
        )))
    }

    fn inspect_4d_input(dtype: &ValueType) -> (u32, u32, usize, TensorLayout) {
        if let ValueType::Tensor { shape, .. } = dtype
            && shape.len() == 4
        {
            let d1 = shape[1];
            let d2 = shape[2];
            let d3 = shape[3];
            if d1 == 3 || d1 == 6 {
                let h = if d2 > 0 { d2 as u32 } else { 256 };
                let w = if d3 > 0 { d3 as u32 } else { 256 };
                return (w, h, d1 as usize, TensorLayout::Nchw);
            }
            if d3 == 3 || d3 == 6 {
                let h = if d1 > 0 { d1 as u32 } else { 256 };
                let w = if d2 > 0 { d2 as u32 } else { 256 };
                return (w, h, d3 as usize, TensorLayout::Nhwc);
            }
        }
        (256, 256, 3, TensorLayout::Nchw)
    }

    fn pack_rgb_array(img: &LinearImage, layout: TensorLayout) -> Result<ndarray::Array4<f32>> {
        let w = img.width as usize;
        let h = img.height as usize;
        let hw = w * h;
        let mut buf = vec![0.0f32; 3 * hw];
        match layout {
            TensorLayout::Nchw => {
                for (i, px) in img.pixels.iter().enumerate() {
                    buf[i] = linear_to_srgb(px[0]);
                    buf[hw + i] = linear_to_srgb(px[1]);
                    buf[2 * hw + i] = linear_to_srgb(px[2]);
                }
                ndarray::Array4::from_shape_vec([1, 3, h, w], buf)
            }
            TensorLayout::Nhwc => {
                for (i, px) in img.pixels.iter().enumerate() {
                    buf[i * 3] = linear_to_srgb(px[0]);
                    buf[i * 3 + 1] = linear_to_srgb(px[1]);
                    buf[i * 3 + 2] = linear_to_srgb(px[2]);
                }
                ndarray::Array4::from_shape_vec([1, h, w, 3], buf)
            }
        }
        .map_err(|e| LuminarsError::Vision(format!("ndarray pack error: {e}")))
    }

    fn pack_concat_6ch_array(
        src: &LinearImage,
        ref_img: &LinearImage,
        layout: TensorLayout,
    ) -> Result<ndarray::Array4<f32>> {
        let w = src.width as usize;
        let h = src.height as usize;
        let hw = w * h;
        let mut buf = vec![0.0f32; 6 * hw];
        match layout {
            TensorLayout::Nchw => {
                for (i, (sp, rp)) in src.pixels.iter().zip(ref_img.pixels.iter()).enumerate() {
                    buf[i] = linear_to_srgb(sp[0]);
                    buf[hw + i] = linear_to_srgb(sp[1]);
                    buf[2 * hw + i] = linear_to_srgb(sp[2]);
                    buf[3 * hw + i] = linear_to_srgb(rp[0]);
                    buf[4 * hw + i] = linear_to_srgb(rp[1]);
                    buf[5 * hw + i] = linear_to_srgb(rp[2]);
                }
                ndarray::Array4::from_shape_vec([1, 6, h, w], buf)
            }
            TensorLayout::Nhwc => {
                for (i, (sp, rp)) in src.pixels.iter().zip(ref_img.pixels.iter()).enumerate() {
                    let b = i * 6;
                    buf[b] = linear_to_srgb(sp[0]);
                    buf[b + 1] = linear_to_srgb(sp[1]);
                    buf[b + 2] = linear_to_srgb(sp[2]);
                    buf[b + 3] = linear_to_srgb(rp[0]);
                    buf[b + 4] = linear_to_srgb(rp[1]);
                    buf[b + 5] = linear_to_srgb(rp[2]);
                }
                ndarray::Array4::from_shape_vec([1, h, w, 6], buf)
            }
        }
        .map_err(|e| LuminarsError::Vision(format!("ndarray 6ch pack error: {e}")))
    }

    fn unpack_rgb_srgb(data: &[f32], w: u32, h: u32, layout: TensorLayout) -> Vec<[f32; 3]> {
        let hw = (w as usize) * (h as usize);
        let mut out = Vec::with_capacity(hw);
        // Handle models outputting [-1, 1] or [0, 1]
        let min_v = data.iter().copied().fold(f32::INFINITY, f32::min);
        let from_neg1 = min_v < -0.05;
        let norm = |v: f32| -> f32 {
            if from_neg1 {
                (v * 0.5 + 0.5).clamp(0.0, 1.0)
            } else {
                v.clamp(0.0, 1.0)
            }
        };

        match layout {
            TensorLayout::Nchw => {
                for i in 0..hw {
                    out.push([norm(data[i]), norm(data[hw + i]), norm(data[2 * hw + i])]);
                }
            }
            TensorLayout::Nhwc => {
                for i in 0..hw {
                    out.push([
                        norm(data[i * 3]),
                        norm(data[i * 3 + 1]),
                        norm(data[i * 3 + 2]),
                    ]);
                }
            }
        }
        out
    }

    fn try_decode_direct_3d_lut(
        dims: &[usize],
        data: &[f32],
        config: &ColorMatchConfig,
    ) -> Option<Lut3D> {
        let n = [9usize, 17, 33, 64]
            .into_iter()
            .find(|&n| data.len() == 3 * n * n * n)?;
        let n3 = n * n * n;
        let channel_first = dims.len() >= 2 && dims[1] == 3;
        let max_idx = (n - 1) as f32;

        let mut table = Vec::with_capacity(n3);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let idx = (b * n + g) * n + r;
                    let mut rgb = if channel_first {
                        [data[idx], data[n3 + idx], data[2 * n3 + idx]]
                    } else {
                        [data[idx * 3], data[idx * 3 + 1], data[idx * 3 + 2]]
                    };
                    if config.preserve_luma > 1e-4 {
                        let base = [r as f32 / max_idx, g as f32 / max_idx, b as f32 / max_idx];
                        let lb = 0.2126 * base[0] + 0.7152 * base[1] + 0.0722 * base[2];
                        let lr = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                        let shift = (lb - lr) * config.preserve_luma;
                        rgb[0] += shift;
                        rgb[1] += shift;
                        rgb[2] += shift;
                    }
                    table.push([
                        rgb[0].clamp(0.0, 1.0),
                        rgb[1].clamp(0.0, 1.0),
                        rgb[2].clamp(0.0, 1.0),
                    ]);
                }
            }
        }

        let raw_lut = Lut3D {
            title: Some("Luminars Neural AdaLUT 3D".into()),
            size: n,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            table,
        };
        Some(raw_lut.resample(config.lut_size))
    }

    fn combine_basis_luts(weights_raw: &[f32], lut_size: usize, preserve_luma: f32) -> Lut3D {
        // Softmax-normalize raw network weights
        let max_w = weights_raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = weights_raw.iter().map(|&w| (w - max_w).exp()).collect();
        let sum: f32 = exps.iter().sum::<f32>().max(1e-6);
        let weights: Vec<f32> = exps.into_iter().map(|e| e / sum).collect();

        // Canonical 3D basis transforms (Identity, Warm Golden, Cool Teal-Orange, Matte Film)
        let n = lut_size.clamp(9, 65);
        let max_idx = (n - 1) as f32;
        let mut table = Vec::with_capacity(n * n * n);

        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let base = [r as f32 / max_idx, g as f32 / max_idx, b as f32 / max_idx];
                    let y = 0.2126 * base[0] + 0.7152 * base[1] + 0.0722 * base[2];

                    let basis_eval = |k: usize| -> [f32; 3] {
                        match k % 4 {
                            0 => base, // Identity
                            1 => [
                                (base[0] * 1.06 + 0.02 * y).clamp(0.0, 1.0),
                                (base[1] * 1.01).clamp(0.0, 1.0),
                                (base[2] * 0.92).clamp(0.0, 1.0),
                            ], // Warm Golden
                            2 => [
                                (base[0] + 0.06 * y - 0.04 * (1.0 - y)).clamp(0.0, 1.0),
                                (base[1] + 0.01 * (1.0 - y)).clamp(0.0, 1.0),
                                (base[2] + 0.07 * (1.0 - y) - 0.04 * y).clamp(0.0, 1.0),
                            ], // Teal-Orange
                            _ => [
                                (0.04 + base[0] * 0.93).clamp(0.0, 1.0),
                                (0.04 + base[1] * 0.93).clamp(0.0, 1.0),
                                (0.05 + base[2] * 0.91).clamp(0.0, 1.0),
                            ], // Matte Film
                        }
                    };

                    let mut out = [0.0f32; 3];
                    for (k, &wk) in weights.iter().enumerate() {
                        let bk = basis_eval(k);
                        out[0] += bk[0] * wk;
                        out[1] += bk[1] * wk;
                        out[2] += bk[2] * wk;
                    }
                    if preserve_luma > 1e-4 {
                        let lo = 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2];
                        let s = (y - lo) * preserve_luma;
                        out[0] = (out[0] + s).clamp(0.0, 1.0);
                        out[1] = (out[1] + s).clamp(0.0, 1.0);
                        out[2] = (out[2] + s).clamp(0.0, 1.0);
                    }
                    table.push(out);
                }
            }
        }

        Lut3D {
            title: Some("Luminars Neural AdaLUT Basis".into()),
            size: n,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            table,
        }
    }

    fn build_eps(ep_pref: ExecutionProvider) -> Vec<ExecutionProviderDispatch> {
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
    use crate::onnx::ExecutionProvider;

    #[test]
    fn oklab_sliced_ot_transfers_cool_cinematic_palette_accurately() {
        // Source: neutral warm-gray image
        let mut src = LinearImage::new(32, 32).unwrap();
        // Reference: cool teal-blue film mood with lifted shadows
        let mut ref_img = LinearImage::new(32, 32).unwrap();

        for y in 0..32 {
            for x in 0..32 {
                let idx = (y * 32 + x) as usize;
                let t = (x as f32 + y as f32) / 62.0;
                src.pixels[idx] = [0.15 + 0.50 * t, 0.14 + 0.48 * t, 0.13 + 0.45 * t, 1.0];
                ref_img.pixels[idx] = [0.08 + 0.25 * t, 0.18 + 0.40 * t, 0.28 + 0.50 * t, 1.0];
            }
        }

        let reg = ModelRegistry::with_dir(".nonexistent_models", ExecutionProvider::Cpu);
        let cfg = ColorMatchConfig {
            mode: ColorMatchMode::OptimalTransport,
            strength: 1.0,
            skin_protect: 0.0,
            preserve_luma: 0.0,
            lut_size: 17,
            smooth_iterations: 1,
        };

        let out = match_color_style(&src, &ref_img, None, None, &cfg, &reg, None).unwrap();
        assert_eq!(out.backend_used, "oklab-sliced-ot-v1");
        assert_eq!(out.lut.size, 17);

        // Mid-gray sampled through the matched LUT must shift clearly toward cool blue-teal (B > R)
        let mid_srgb = [
            linear_to_srgb(0.40),
            linear_to_srgb(0.38),
            linear_to_srgb(0.35),
        ];
        let mapped = out.lut.sample(mid_srgb);
        assert!(
            mapped[2] > mapped[0] + 0.12,
            "expected matched LUT to shift mid-tones cool blue/teal (B > R), got {mapped:?}"
        );
    }

    #[test]
    fn distill_lut_from_image_pair_recovers_nonlinear_style_transform() {
        let mut src = Vec::new();
        let mut sty = Vec::new();
        for b in 0..10 {
            for g in 0..10 {
                for r in 0..10 {
                    let c = [r as f32 / 9.0, g as f32 / 9.0, b as f32 / 9.0];
                    // Warm filmic lift transform
                    let s = [
                        (0.06 + c[0] * 0.90).min(1.0),
                        (0.04 + c[1] * 0.88).min(1.0),
                        (0.02 + c[2] * 0.78).min(1.0),
                    ];
                    src.push(c);
                    sty.push(s);
                }
            }
        }

        let lut = distill_lut_from_image_pair(&src, &sty, 17, 0.0).unwrap();
        let probe = lut.sample([0.5, 0.5, 0.5]);
        assert!((probe[0] - 0.51).abs() < 0.04, "got {probe:?}");
        assert!((probe[2] - 0.41).abs() < 0.04, "got {probe:?}");
    }
}
