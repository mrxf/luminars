//! Transactional per-image session history, recipe snapshots, and rollback support.
//!
//! Ensures every agent write operation (`apply_portrait_edit`) records a deterministic
//! snapshot before/after state so edits can be audited and rolled back safely.

use luminars_core::{LuminarsError, Recipe, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub const INITIAL_REVISION_ID: &str = "initial";

/// Full immutable snapshot recorded for every committed portrait edit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevisionSnapshot {
    pub revision_id: String,
    pub parent_revision_id: String,
    pub image_path: PathBuf,
    pub analysis_id: String,
    pub tool_name: String,
    pub recipe_before: Recipe,
    pub recipe_after: Recipe,
    pub changed_subjects: Vec<String>,
    pub changed_paths: Vec<String>,
    pub artifact_path: Option<PathBuf>,
    pub timestamp_ms: u64,
}

/// Concise revision summary returned by `list_portrait_history`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RevisionSummary {
    pub revision_id: String,
    pub parent_revision_id: String,
    pub analysis_id: String,
    pub tool_name: String,
    pub changed_subjects: Vec<String>,
    pub changed_paths: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_path: Option<String>,
    pub timestamp_ms: u64,
}

impl From<&RevisionSnapshot> for RevisionSummary {
    fn from(s: &RevisionSnapshot) -> Self {
        Self {
            revision_id: s.revision_id.clone(),
            parent_revision_id: s.parent_revision_id.clone(),
            analysis_id: s.analysis_id.clone(),
            tool_name: s.tool_name.clone(),
            changed_subjects: s.changed_subjects.clone(),
            changed_paths: s.changed_paths.clone(),
            artifact_path: s.artifact_path.as_ref().map(|p| p.display().to_string()),
            timestamp_ms: s.timestamp_ms,
        }
    }
}

#[derive(Debug, Default)]
struct ImageSession {
    current_recipe: Recipe,
    current_revision_id: String,
    revisions: Vec<RevisionSnapshot>,
    next_seq: u64,
}

impl ImageSession {
    fn new() -> Self {
        Self {
            current_recipe: Recipe::default(),
            current_revision_id: INITIAL_REVISION_ID.to_string(),
            revisions: Vec::new(),
            next_seq: 1,
        }
    }
}

/// Thread-safe session history store keyed by canonical source image path.
#[derive(Debug, Default)]
pub struct SessionHistory {
    sessions: RwLock<HashMap<PathBuf, ImageSession>>,
}

impl SessionHistory {
    pub fn new() -> Self {
        Self::default()
    }

    fn canonical(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    }

    /// Return the current committed `(recipe, revision_id)` for `path`.
    pub fn current_state(&self, path: &Path) -> (Recipe, String) {
        let key = Self::canonical(path);
        let guard = self.sessions.read().expect("session history lock poisoned");
        match guard.get(&key) {
            Some(s) => (s.current_recipe.clone(), s.current_revision_id.clone()),
            None => (Recipe::default(), INITIAL_REVISION_ID.to_string()),
        }
    }

    /// Commit a new revision and return the recorded [`RevisionSnapshot`].
    pub fn commit(
        &self,
        path: &Path,
        analysis_id: String,
        tool_name: String,
        recipe_after: Recipe,
        artifact_path: Option<PathBuf>,
    ) -> RevisionSnapshot {
        let key = Self::canonical(path);
        let mut guard = self.sessions.write().expect("session history lock poisoned");
        let session = guard.entry(key.clone()).or_insert_with(ImageSession::new);

        let recipe_before = session.current_recipe.clone();
        let parent_revision_id = session.current_revision_id.clone();
        let revision_id = format!("rev_{:04}", session.next_seq);
        session.next_seq += 1;

        let (changed_subjects, changed_paths) = compute_recipe_diff(&recipe_before, &recipe_after);
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let snap = RevisionSnapshot {
            revision_id: revision_id.clone(),
            parent_revision_id,
            image_path: key,
            analysis_id,
            tool_name,
            recipe_before,
            recipe_after: recipe_after.clone(),
            changed_subjects,
            changed_paths,
            artifact_path,
            timestamp_ms,
        };

        session.current_recipe = recipe_after;
        session.current_revision_id = revision_id;
        session.revisions.push(snap.clone());
        snap
    }

    /// Roll back `path` to `target_revision_id` (or `"initial"` for the default recipe).
    ///
    /// Returns `(restored_recipe, restored_revision_id, previous_revision_id)`.
    pub fn rollback_to(
        &self,
        path: &Path,
        target_revision_id: &str,
    ) -> Result<(Recipe, String, String)> {
        let key = Self::canonical(path);
        let mut guard = self.sessions.write().expect("session history lock poisoned");
        let session = guard.entry(key).or_insert_with(ImageSession::new);
        let previous = session.current_revision_id.clone();

        if target_revision_id == INITIAL_REVISION_ID {
            let restored = Recipe::default();
            session.current_recipe = restored.clone();
            session.current_revision_id = INITIAL_REVISION_ID.to_string();
            return Ok((restored, INITIAL_REVISION_ID.to_string(), previous));
        }

        let Some(target) = session
            .revisions
            .iter()
            .find(|r| r.revision_id == target_revision_id)
            .cloned()
        else {
            return Err(LuminarsError::InvalidRecipe(format!(
                "unknown revision_id '{target_revision_id}' for {}",
                path.display()
            )));
        };

        session.current_recipe = target.recipe_after.clone();
        session.current_revision_id = target.revision_id.clone();
        Ok((target.recipe_after, target.revision_id, previous))
    }

    /// List all committed revisions for `path` in chronological order.
    pub fn list(&self, path: &Path) -> Vec<RevisionSummary> {
        let key = Self::canonical(path);
        let guard = self.sessions.read().expect("session history lock poisoned");
        guard
            .get(&key)
            .map(|s| s.revisions.iter().map(RevisionSummary::from).collect())
            .unwrap_or_default()
    }
}

/// Compute structured `(changed_subjects, changed_paths)` between two recipes.
pub fn compute_recipe_diff(before: &Recipe, after: &Recipe) -> (Vec<String>, Vec<String>) {
    let mut paths = Vec::new();
    let mut subjects = BTreeSet::new();

    if before.color != after.color {
        paths.push("color".to_string());
    }
    if before.detail != after.detail {
        paths.push("detail".to_string());
    }
    if before.retouch != after.retouch {
        paths.push("retouch".to_string());
    }
    if before.liquify != after.liquify {
        paths.push("liquify".to_string());
    }
    if before.body_reshape != after.body_reshape {
        paths.push("body_reshape".to_string());
    }
    if before.makeup != after.makeup {
        paths.push("makeup".to_string());
    }
    if before.layers != after.layers {
        paths.push("layers".to_string());
    }
    if before.geometry != after.geometry {
        paths.push("geometry".to_string());
    }
    if before.effects != after.effects {
        paths.push("effects".to_string());
    }
    if before.output != after.output {
        paths.push("output".to_string());
    }
    if before.portrait.protect_features != after.portrait.protect_features {
        paths.push("portrait.protect_features".to_string());
    }

    let mut all_ids = BTreeSet::new();
    for s in &before.portrait.subjects {
        all_ids.insert(s.subject_id.clone());
    }
    for s in &after.portrait.subjects {
        all_ids.insert(s.subject_id.clone());
    }
    for sid in all_ids {
        let b = before.portrait.subject(&sid);
        let a = after.portrait.subject(&sid);
        if b != a {
            subjects.insert(sid.clone());
            paths.push(format!("portrait.subjects[{sid}]"));
        }
    }

    (subjects.into_iter().collect(), paths)
}
