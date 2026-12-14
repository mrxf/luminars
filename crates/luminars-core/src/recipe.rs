//! Versioned, AI-friendly declarative retouching recipe schema.
//!
//! Every spatial parameter in a [`Recipe`] is **resolution-independent** (normalized
//! to image short edge or semantic face scale) so preview renders at 1200px match
//! 60MP full-resolution exports.

use crate::error::{LuminarsError, Result};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const RECIPE_SCHEMA_VERSION: u32 = 1;

/// Top-level declarative retouching recipe generated or edited by an AI Agent.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct Recipe {
    /// Schema version for forward compatibility (current: 1).
    pub schema_version: u32,
    /// Optional human/agent note describing the aesthetic intent of this recipe.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Linear-light color grading & tone mapping controls.
    pub color: ColorPipeline,
    /// Semantic skin smoothing, texture retention, and localized enhancement.
    pub retouch: RetouchPipeline,
    /// Semantic facial geometry warping (applied via smooth inverse displacement field).
    pub liquify: LiquifyPipeline,
    /// Export configuration (bit depth, JPEG quality).
    pub output: OutputOptions,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            schema_version: RECIPE_SCHEMA_VERSION,
            note: None,
            color: ColorPipeline::default(),
            retouch: RetouchPipeline::default(),
            liquify: LiquifyPipeline::default(),
            output: OutputOptions::default(),
        }
    }
}

impl Recipe {
    /// Generate the JSON Schema for LLM Structured Outputs and MCP tool definitions.
    pub fn json_schema() -> serde_json::Value {
        serde_json::to_value(schema_for!(Recipe)).expect("Recipe schema serialization cannot fail")
    }

    /// Validate all parameter bounds so hallucinated AI numbers fail fast with clear diagnostics.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != RECIPE_SCHEMA_VERSION {
            return Err(LuminarsError::InvalidRecipe(format!(
                "unsupported schema_version {}, expected {RECIPE_SCHEMA_VERSION}",
                self.schema_version
            )));
        }

        let check = |name: &str, val: f32, min: f32, max: f32| -> Result<()> {
            if !val.is_finite() || val < min || val > max {
                return Err(LuminarsError::InvalidRecipe(format!(
                    "{name} must be within [{min}, {max}], got {val}"
                )));
            }
            Ok(())
        };

        let c = &self.color;
        check("color.exposure", c.exposure, -5.0, 5.0)?;
        check("color.temp_offset", c.temp_offset, -2000.0, 2000.0)?;
        check("color.tint", c.tint, -1.0, 1.0)?;
        check("color.contrast", c.contrast, -1.0, 1.0)?;
        check("color.highlights", c.highlights, -1.0, 1.0)?;
        check("color.shadows", c.shadows, -1.0, 1.0)?;
        check("color.vibrance", c.vibrance, -1.0, 1.0)?;
        check("color.saturation", c.saturation, -1.0, 1.0)?;
        check("color.skin_tone.hue_shift", c.skin_tone.hue_shift, -30.0, 30.0)?;
        check("color.skin_tone.saturation", c.skin_tone.saturation, -1.0, 1.0)?;
        check("color.skin_tone.luminance", c.skin_tone.luminance, -1.0, 1.0)?;
        check("color.lut_strength", c.lut_strength, 0.0, 1.0)?;

        let r = &self.retouch;
        check(
            "retouch.auto_blemish_removal.threshold",
            r.auto_blemish_removal.threshold,
            0.0,
            1.0,
        )?;
        check(
            "retouch.auto_blemish_removal.strength",
            r.auto_blemish_removal.strength,
            0.0,
            1.0,
        )?;
        check(
            "retouch.frequency_separation.skin_evenness",
            r.frequency_separation.skin_evenness,
            0.0,
            1.0,
        )?;
        check(
            "retouch.frequency_separation.texture_preserve",
            r.frequency_separation.texture_preserve,
            0.0,
            1.0,
        )?;
        check(
            "retouch.frequency_separation.radius_ratio",
            r.frequency_separation.radius_ratio,
            0.002,
            0.05,
        )?;
        check("retouch.eye_brighten", r.eye_brighten, 0.0, 1.0)?;
        check("retouch.teeth_whiten", r.teeth_whiten, 0.0, 1.0)?;

        let l = &self.liquify;
        check("liquify.jawline_slim", l.jawline_slim, -1.0, 1.0)?;
        check("liquify.cheekbone_reduce", l.cheekbone_reduce, -1.0, 1.0)?;
        check("liquify.eye_enlarge", l.eye_enlarge, -0.5, 1.0)?;
        check("liquify.nose_slim", l.nose_slim, -0.5, 1.0)?;

        if !(1..=100).contains(&self.output.jpeg_quality) {
            return Err(LuminarsError::InvalidRecipe(format!(
                "output.jpeg_quality must be in [1, 100], got {}",
                self.output.jpeg_quality
            )));
        }

        Ok(())
    }
}

/// Linear-light global and skin-targeted color grading controls.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct ColorPipeline {
    /// Exposure compensation in photographic stops (`[-5.0, +5.0]`, applied as `rgb * 2^exposure` in linear light).
    pub exposure: f32,
    /// White balance temperature shift in Kelvin-like delta (`[-2000, +2000]`; negative = cooler, positive = warmer).
    pub temp_offset: f32,
    /// Green-magenta tint shift (`[-1.0, +1.0]`; negative = greener, positive = magenta).
    pub tint: f32,
    /// Filmic S-curve contrast (`[-1.0, +1.0]`).
    pub contrast: f32,
    /// Highlight recovery / boost (`[-1.0, +1.0]`).
    pub highlights: f32,
    /// Shadow lift / deepen (`[-1.0, +1.0]`).
    pub shadows: f32,
    /// Intelligent saturation favoring less-saturated tones while protecting skin (`[-1.0, +1.0]`).
    pub vibrance: f32,
    /// Uniform saturation shift (`[-1.0, +1.0]`).
    pub saturation: f32,
    /// Targeted HSL controls restricted to skin hues / semantic skin mask.
    pub skin_tone: SkinToneAdjust,
    /// Optional path to an Adobe `.cube` 3D LUT file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lut_path: Option<PathBuf>,
    /// Blending opacity of the 3D LUT (`[0.0, 1.0]`).
    pub lut_strength: f32,
}

impl Default for ColorPipeline {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            temp_offset: 0.0,
            tint: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            skin_tone: SkinToneAdjust::default(),
            lut_path: None,
            lut_strength: 1.0,
        }
    }
}

/// Skin-specific hue, saturation, and luminance adjustments.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct SkinToneAdjust {
    /// Hue shift in degrees (`[-30.0, +30.0]`; negative = rosier, positive = yellower).
    pub hue_shift: f32,
    /// Skin saturation delta (`[-1.0, +1.0]`).
    pub saturation: f32,
    /// Skin brightness lift (`[-1.0, +1.0]`).
    pub luminance: f32,
}

/// Semantic portrait retouching controls.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct RetouchPipeline {
    /// Automatic isolated skin blemish attenuation / inpainting.
    pub auto_blemish_removal: BlemishRemovalConfig,
    /// Edge-preserving Frequency Separation skin smoothing (high-frequency pore preservation).
    pub frequency_separation: FrequencySeparationConfig,
    /// Brighten sclera / catchlights inside semantic eye mask (`[0.0, 1.0]`).
    pub eye_brighten: f32,
    /// Neutralize yellow cast and lift luminance inside teeth mask (`[0.0, 1.0]`).
    pub teeth_whiten: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct BlemishRemovalConfig {
    pub enabled: bool,
    /// Sensitivity threshold (`[0.0, 1.0]`; higher = only remove prominent blemishes).
    pub threshold: f32,
    /// Blending strength of blemish suppression (`[0.0, 1.0]`).
    pub strength: f32,
}

impl Default for BlemishRemovalConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: 0.45,
            strength: 0.75,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct FrequencySeparationConfig {
    /// Low-frequency skin tone & shading smoothing strength (`[0.0, 1.0]`).
    pub skin_evenness: f32,
    /// Fraction of high-frequency skin pores/micro-texture preserved (`[0.0, 1.0]`, commercial default ~0.85).
    pub texture_preserve: f32,
    /// Resolution-independent separation radius as a fraction of image short edge (`[0.002, 0.05]`).
    pub radius_ratio: f32,
}

impl Default for FrequencySeparationConfig {
    fn default() -> Self {
        Self {
            skin_evenness: 0.0,
            texture_preserve: 0.85,
            radius_ratio: 0.012,
        }
    }
}

/// Semantic facial liquify controls (mapped to smooth inverse displacement fields).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct LiquifyPipeline {
    /// Target face index (`None` applies to all detected faces).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_face_index: Option<usize>,
    /// Slim lower jawline (`[-1.0, +1.0]`).
    pub jawline_slim: f32,
    /// Soften prominent cheekbones (`[-1.0, +1.0]`).
    pub cheekbone_reduce: f32,
    /// Subtle eye enlargement (`[-0.5, +1.0]`).
    pub eye_enlarge: f32,
    /// Subtle nasal bridge slimming (`[-0.5, +1.0]`).
    pub nose_slim: f32,
}

impl LiquifyPipeline {
    pub fn is_noop(&self) -> bool {
        self.jawline_slim.abs() < 1e-4
            && self.cheekbone_reduce.abs() < 1e-4
            && self.eye_enlarge.abs() < 1e-4
            && self.nose_slim.abs() < 1e-4
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct OutputOptions {
    /// JPEG compression quality (`1..=100`).
    pub jpeg_quality: u8,
    /// Export 16-bit precision when writing PNG/TIFF.
    pub bit_depth_16: bool,
}

impl Default for OutputOptions {
    fn default() -> Self {
        Self {
            jpeg_quality: 94,
            bit_depth_16: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_recipe_validates_and_generates_schema() {
        let recipe = Recipe::default();
        recipe.validate().unwrap();
        let schema = Recipe::json_schema();
        assert!(schema.get("properties").is_some());
    }

    #[test]
    fn out_of_range_exposure_is_rejected() {
        let mut recipe = Recipe::default();
        recipe.color.exposure = 9.0;
        assert!(recipe.validate().is_err());
    }
}
