use std::path::PathBuf;
use thiserror::Error;

/// Unified error type across the Luminars core domain.
#[derive(Debug, Error)]
pub enum LuminarsError {
    #[error("I/O error on {path:?}: {source}")]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },

    #[error("image decode/encode error: {0}")]
    Image(#[from] image::ImageError),

    #[error("camera RAW decode error: {0}")]
    RawDecode(String),

    #[error("invalid recipe: {0}")]
    InvalidRecipe(String),

    #[error("invalid LUT file: {0}")]
    InvalidLut(String),

    #[error("invalid image dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    #[error("render backend error: {0}")]
    Render(String),

    #[error("vision pipeline error: {0}")]
    Vision(String),

    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, LuminarsError>;
