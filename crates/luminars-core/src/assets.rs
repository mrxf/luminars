//! Versioned, content-addressed asset manifest and starter 2D makeup catalog.
//!
//! Recipes reference makeup looks by stable `content_id` (e.g., `"makeup.lipstick.velvet_rose"`)
//! rather than raw file paths so assets can be upgraded or audited for licensing independently.

use crate::recipe::{LipFinish, MakeupPipeline};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContentAssetKind {
    Lipstick,
    Blush,
    Eyeshadow,
    Lut,
}

/// Metadata + payload for a single licensed, versioned content asset.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct ContentAssetEntry {
    pub content_id: String,
    pub kind: ContentAssetKind,
    pub version: String,
    pub license: String,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Canonical sRGB color `[r, g, b]` in `[0.0, 1.0]` for procedural 2D makeup assets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_srgb: Option<[f32; 3]>,
    /// Default finish for lipstick assets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lip_finish: Option<LipFinish>,
    /// Default opacity `[0.0, 1.0]` when applied without an explicit override.
    pub default_opacity: f32,
}

/// Registry of verified content assets that can be resolved by `content_id`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ContentCatalog {
    pub schema_version: u32,
    pub assets: Vec<ContentAssetEntry>,
}

impl ContentCatalog {
    /// Built-in Apache-2.0/MIT procedural starter pack for end-to-end 2D makeup verification.
    pub fn builtin_starter() -> Self {
        let mut assets = vec![
            Self::make_procedural(
                "makeup.lipstick.velvet_rose",
                ContentAssetKind::Lipstick,
                [0.74, 0.24, 0.30],
                Some(LipFinish::Satin),
                0.55,
                &["lipstick", "rose", "satin", "starter"],
            ),
            Self::make_procedural(
                "makeup.lipstick.matte_crimson",
                ContentAssetKind::Lipstick,
                [0.68, 0.14, 0.19],
                Some(LipFinish::Matte),
                0.65,
                &["lipstick", "crimson", "matte", "starter"],
            ),
            Self::make_procedural(
                "makeup.lipstick.gloss_berry",
                ContentAssetKind::Lipstick,
                [0.62, 0.18, 0.34],
                Some(LipFinish::Glossy),
                0.50,
                &["lipstick", "berry", "glossy", "starter"],
            ),
            Self::make_procedural(
                "makeup.blush.peach_glow",
                ContentAssetKind::Blush,
                [0.88, 0.48, 0.42],
                None,
                0.35,
                &["blush", "peach", "warm", "starter"],
            ),
            Self::make_procedural(
                "makeup.eyeshadow.warm_taupe",
                ContentAssetKind::Eyeshadow,
                [0.42, 0.29, 0.24],
                None,
                0.40,
                &["eyeshadow", "taupe", "neutral", "starter"],
            ),
        ];
        assets.sort_by(|a, b| a.content_id.cmp(&b.content_id));
        Self {
            schema_version: 1,
            assets,
        }
    }

    fn make_procedural(
        id: &str,
        kind: ContentAssetKind,
        color_srgb: [f32; 3],
        lip_finish: Option<LipFinish>,
        default_opacity: f32,
        tags: &[&str],
    ) -> ContentAssetEntry {
        let mut hasher = Sha256::new();
        hasher.update(id.as_bytes());
        hasher.update(format!("|{color_srgb:?}|{lip_finish:?}|{default_opacity:.3}").as_bytes());
        let digest = hasher.finalize();
        let mut sha256 = String::with_capacity(64);
        for b in digest {
            sha256.push_str(&format!("{b:02x}"));
        }
        ContentAssetEntry {
            content_id: id.to_string(),
            kind,
            version: "1.0.0".to_string(),
            license: "MIT OR Apache-2.0".to_string(),
            sha256,
            tags: tags.iter().map(|s| s.to_string()).collect(),
            color_srgb: Some(color_srgb),
            lip_finish,
            default_opacity,
        }
    }

    pub fn get(&self, content_id: &str) -> Option<&ContentAssetEntry> {
        self.assets.iter().find(|a| a.content_id == content_id)
    }

    /// Resolve any `content_id` references inside a [`MakeupPipeline`] into concrete
    /// color/finish defaults, returning any unresolved `content_id` warnings.
    pub fn resolve_makeup(&self, makeup: &mut MakeupPipeline) -> Vec<String> {
        let mut warnings = Vec::new();
        if let Some(ref cid) = makeup.lipstick.content_id {
            if let Some(entry) = self.get(cid)
                && entry.kind == ContentAssetKind::Lipstick
            {
                if let Some(col) = entry.color_srgb {
                    makeup.lipstick.color_srgb = col;
                }
                if let Some(fin) = entry.lip_finish {
                    makeup.lipstick.finish = fin;
                }
                if makeup.lipstick.opacity <= 1e-4 {
                    makeup.lipstick.opacity = entry.default_opacity;
                }
            } else {
                warnings.push(format!("unresolved_content_id:{cid}"));
            }
        }
        if let Some(ref cid) = makeup.blush.content_id {
            if let Some(entry) = self.get(cid)
                && entry.kind == ContentAssetKind::Blush
            {
                if let Some(col) = entry.color_srgb {
                    makeup.blush.color_srgb = col;
                }
                if makeup.blush.opacity <= 1e-4 {
                    makeup.blush.opacity = entry.default_opacity;
                }
            } else {
                warnings.push(format!("unresolved_content_id:{cid}"));
            }
        }
        if let Some(ref cid) = makeup.eyeshadow.content_id {
            if let Some(entry) = self.get(cid)
                && entry.kind == ContentAssetKind::Eyeshadow
            {
                if let Some(col) = entry.color_srgb {
                    makeup.eyeshadow.color_srgb = col;
                }
                if makeup.eyeshadow.opacity <= 1e-4 {
                    makeup.eyeshadow.opacity = entry.default_opacity;
                }
            } else {
                warnings.push(format!("unresolved_content_id:{cid}"));
            }
        }
        warnings
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_catalog_resolves_lipstick_content_id() {
        let cat = ContentCatalog::builtin_starter();
        assert!(cat.assets.len() >= 5);

        let mut makeup = MakeupPipeline::default();
        makeup.lipstick.enabled = true;
        makeup.lipstick.content_id = Some("makeup.lipstick.gloss_berry".into());
        makeup.lipstick.opacity = 0.0;

        let warnings = cat.resolve_makeup(&mut makeup);
        assert!(warnings.is_empty());
        assert_eq!(makeup.lipstick.finish, LipFinish::Glossy);
        assert!(makeup.lipstick.opacity > 0.4);
    }
}
