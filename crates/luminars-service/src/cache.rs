//! Fingerprint-keyed asset cache for sub-50ms iterative AI parameter tuning.
//!
//! AI retouching loops typically call `inspect_image` once and then invoke `apply_recipe`
//! 3-6 times while refining exposure, skin evenness, or color balance. Caching the
//! 1200px linear preview buffer and proxy CV masks keyed by `(path, len, mtime)` avoids
//! redundant 60MP disk decode and neural-network inference on every tweak.

use luminars_core::{ImageInspection, LinearImage, LuminarsError, Result};
use luminars_vision::{PortraitAnalysis, VisionAnalysis};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileFingerprint {
    pub path: PathBuf,
    pub len: u64,
    pub modified_ns: u128,
}

impl FileFingerprint {
    pub fn from_path(path: &Path) -> Result<Self> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let meta = std::fs::metadata(&canonical).map_err(|source| LuminarsError::Io {
            path: Some(path.to_path_buf()),
            source,
        })?;
        let modified_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Ok(Self {
            path: canonical,
            len: meta.len(),
            modified_ns,
        })
    }
}

/// Cached proxy image, semantic vision analysis, portrait analysis, and inspection summary for one source file.
#[derive(Debug, Clone)]
pub struct CachedAsset {
    pub full_width: u32,
    pub full_height: u32,
    pub preview_image: Arc<LinearImage>,
    pub analysis: Arc<VisionAnalysis>,
    pub portrait: Arc<PortraitAnalysis>,
    /// Optional matte at the cached preview dimensions. Never cache a full export matte.
    pub hair_preview: OnceLock<Arc<VisionAnalysis>>,
    pub inspection: ImageInspection,
}

/// Thread-safe bounded FIFO/LRU cache of analyzed portrait assets.
#[derive(Debug)]
pub struct AssetCache {
    capacity: usize,
    inner: RwLock<CacheInner>,
}

#[derive(Debug, Default)]
struct CacheInner {
    map: HashMap<FileFingerprint, Arc<CachedAsset>>,
    order: VecDeque<FileFingerprint>,
}

impl AssetCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            inner: RwLock::new(CacheInner::default()),
        }
    }

    pub fn get(&self, key: &FileFingerprint) -> Option<Arc<CachedAsset>> {
        let guard = self.inner.read().expect("asset cache lock poisoned");
        guard.map.get(key).cloned()
    }

    pub fn insert(&self, key: FileFingerprint, asset: Arc<CachedAsset>) {
        let mut guard = self.inner.write().expect("asset cache lock poisoned");
        if guard.map.contains_key(&key) {
            guard.map.insert(key, asset);
            return;
        }
        while guard.map.len() >= self.capacity {
            if let Some(oldest) = guard.order.pop_front() {
                guard.map.remove(&oldest);
            } else {
                break;
            }
        }
        guard.order.push_back(key.clone());
        guard.map.insert(key, asset);
    }

    pub fn len(&self) -> usize {
        self.inner.read().expect("asset cache lock poisoned").map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
