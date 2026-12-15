use luminars_core::{
    ImageEncoder, LinearImage, OutputFormat, Recipe, RetouchPipeline, StandardImageIo,
    SubjectPortraitRecipe,
};
use luminars_service::{
    ApplyRequest, BatchExportRequest, INITIAL_REVISION_ID, LuminarsEngine, PortraitEditRequest,
    RollbackRequest,
};
use std::path::PathBuf;

fn create_synthetic_portrait(path: &PathBuf) {
    let w = 240u32;
    let h = 240u32;
    let mut img = LinearImage::new(w, h).unwrap();

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let dx = x as f32 - 120.0;
            let dy = y as f32 - 120.0;
            let dist = (dx * dx + dy * dy).sqrt();

            // Dark background + warm skin-toned oval + one dark blemish dot
            let px = if dist < 70.0 {
                let blemish_dist = ((x as f32 - 105.0).powi(2) + (y as f32 - 115.0).powi(2)).sqrt();
                if blemish_dist < 4.5 {
                    [0.14, 0.06, 0.05, 1.0]
                } else {
                    // Mild blotchiness in skin region
                    let wave = 0.015 * ((x as f32 * 0.12).sin() * (y as f32 * 0.12).cos());
                    [0.36 + wave, 0.19 + wave * 0.6, 0.12 + wave * 0.4, 1.0]
                }
            } else {
                [0.03, 0.04, 0.06, 1.0]
            };
            img.pixels[idx] = px;
        }
    }

    StandardImageIo
        .encode_path(&img, path, OutputFormat::Png8)
        .unwrap();
}

#[test]
fn end_to_end_inspect_apply_cache_and_batch() {
    let tmp = std::env::temp_dir().join(format!("luminars_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    let src = tmp.join("portrait.png");
    create_synthetic_portrait(&src);

    // This fixture is a solid color circle. Its coverage assertion exercises
    // the color-based detector, independent of any installed face models.
    let engine = LuminarsEngine::with_model_registry(luminars_vision::ModelRegistry::with_dir(
        tmp.join("empty-models"),
        luminars_vision::ExecutionProvider::Cpu,
    ));

    // 1. Inspect image & verify skin Lab stats are detected
    let report = engine.inspect_image(&src).unwrap();
    assert_eq!(report.width, 240);
    assert_eq!(report.height, 240);
    assert!(report.skin_coverage_ratio > 0.15, "expected skin coverage, got {}", report.skin_coverage_ratio);
    assert!(report.skin_lab.is_some());
    assert!(!report.diagnostics.is_empty());

    // 2. Apply recipe in preview + side-by-side compare mode (should hit AssetCache!)
    let mut recipe = Recipe::default();
    recipe.color.exposure = 0.45;
    recipe.color.temp_offset = -150.0;
    recipe.retouch.frequency_separation.skin_evenness = 0.5;
    recipe.retouch.auto_blemish_removal.enabled = true;

    let preview_out = tmp.join("preview_compare.jpg");
    let res = engine
        .apply_recipe(&ApplyRequest {
            input_path: src.clone(),
            output_path: preview_out.clone(),
            recipe: recipe.clone(),
            preview_mode: true,
            preview_max_edge: 1200,
            side_by_side_compare: true,
        })
        .unwrap();

    assert!(res.cache_hit, "apply_recipe after inspect_image should hit AssetCache");
    assert_eq!(res.width, 240 * 2 + 4);
    assert_eq!(res.height, 240);
    assert!(preview_out.is_file());

    // 3. Batch export full resolution
    let batch_dir = tmp.join("batch_out");
    let batch = engine
        .batch_export(&BatchExportRequest {
            recipe,
            input_paths: vec![src.clone()],
            output_dir: batch_dir.clone(),
            filename_suffix: "_edited".into(),
            format_override: Some("png".into()),
        })
        .unwrap();

    assert_eq!(batch.total, 1);
    assert_eq!(batch.succeeded, 1);
    assert_eq!(batch.failed, 0);
    assert!(batch_dir.join("portrait_edited.png").is_file());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn end_to_end_portrait_inspect_preview_apply_and_rollback() {
    let tmp = std::env::temp_dir().join(format!("luminars_p0_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    let src = tmp.join("portrait_p0.png");
    create_synthetic_portrait(&src);

    let engine = LuminarsEngine::with_defaults();

    // 1. inspect_portrait populates PortraitAnalysis and reports initial revision
    let inspect = engine.inspect_portrait(&src).unwrap();
    assert!(inspect.analysis_id.starts_with("pa_"));
    assert_eq!(inspect.current_revision_id, INITIAL_REVISION_ID);
    assert!(!inspect.global_capabilities.is_empty());

    // 2. preview_portrait_edit hits cache and does NOT mutate revision history
    let preview_out = tmp.join("p0_preview.jpg");
    let preview = engine
        .preview_portrait_edit(&PortraitEditRequest {
            input_path: src.clone(),
            output_path: preview_out.clone(),
            recipe: None,
            subject_overrides: vec![SubjectPortraitRecipe {
                subject_id: "face_0".into(),
                enabled: true,
                strength_scale: 1.0,
                feature_protect: 1.0,
                retouch: Some(RetouchPipeline {
                    eye_brighten: 0.35,
                    ..Default::default()
                }),
                liquify: None,
                makeup: None,
            }],
            protect_features: Some(true),
            expected_revision: None,
            preview_mode: true,
            preview_max_edge: 1200,
            side_by_side_compare: false,
        })
        .unwrap();
    assert_eq!(preview.status, "previewed");
    assert!(preview.cache_hit);
    assert!(!preview.rollback.available);
    assert_eq!(preview.changed_subjects, vec!["face_0".to_string()]);
    assert!(engine.list_portrait_history(&src).is_empty());
    assert!(preview_out.is_file());

    // 3. apply_portrait_edit commits rev_0001 with rollback snapshot pointing to "initial"
    let apply1_out = tmp.join("p0_apply1.jpg");
    let apply1 = engine
        .apply_portrait_edit(&PortraitEditRequest {
            input_path: src.clone(),
            output_path: apply1_out.clone(),
            recipe: None,
            subject_overrides: vec![SubjectPortraitRecipe {
                subject_id: "face_0".into(),
                enabled: true,
                strength_scale: 1.0,
                feature_protect: 1.0,
                retouch: Some(RetouchPipeline {
                    eye_brighten: 0.4,
                    ..Default::default()
                }),
                liquify: None,
                makeup: None,
            }],
            protect_features: None,
            expected_revision: Some(INITIAL_REVISION_ID.to_string()),
            preview_mode: true,
            preview_max_edge: 1200,
            side_by_side_compare: false,
        })
        .unwrap();
    assert_eq!(apply1.status, "applied");
    assert_eq!(apply1.revision_id, "rev_0001");
    assert!(apply1.rollback.available);
    assert_eq!(apply1.rollback.snapshot_id, INITIAL_REVISION_ID);

    // 4. apply_portrait_edit again commits rev_0002 with rollback snapshot pointing to rev_0001
    let mut r2 = engine.inspect_portrait(&src).unwrap().current_recipe;
    r2.color.exposure = 0.3;
    let apply2 = engine
        .apply_portrait_edit(&PortraitEditRequest {
            input_path: src.clone(),
            output_path: tmp.join("p0_apply2.jpg"),
            recipe: Some(r2),
            subject_overrides: Vec::new(),
            protect_features: None,
            expected_revision: Some("rev_0001".to_string()),
            preview_mode: true,
            preview_max_edge: 1200,
            side_by_side_compare: false,
        })
        .unwrap();
    assert_eq!(apply2.revision_id, "rev_0002");
    assert_eq!(apply2.rollback.snapshot_id, "rev_0001");
    assert_eq!(engine.list_portrait_history(&src).len(), 2);

    // 4b. Stale expected_revision must be rejected with revision_conflict
    let stale_err = engine
        .apply_portrait_edit(&PortraitEditRequest {
            input_path: src.clone(),
            output_path: tmp.join("p0_stale.jpg"),
            recipe: None,
            subject_overrides: Vec::new(),
            protect_features: None,
            expected_revision: Some("rev_0001".to_string()),
            preview_mode: true,
            preview_max_edge: 1200,
            side_by_side_compare: false,
        })
        .unwrap_err();
    assert!(
        stale_err.to_string().contains("revision_conflict"),
        "expected revision_conflict error, got: {stale_err}"
    );

    // 5. Roll back rev_0002 -> rev_0001, then -> initial
    let rb1 = engine
        .rollback_portrait_edit(&RollbackRequest {
            input_path: src.clone(),
            target_revision_id: apply2.rollback.snapshot_id,
            output_path: Some(tmp.join("p0_rb1.jpg")),
            preview_mode: true,
        })
        .unwrap();
    assert_eq!(rb1.restored_revision_id, "rev_0001");
    assert!((rb1.restored_recipe.color.exposure - 0.0).abs() < 1e-6);
    assert_eq!(rb1.restored_recipe.portrait.subjects.len(), 1);
    assert!(tmp.join("p0_rb1.jpg").is_file());

    let rb0 = engine
        .rollback_portrait_edit(&RollbackRequest {
            input_path: src.clone(),
            target_revision_id: INITIAL_REVISION_ID.to_string(),
            output_path: None,
            preview_mode: true,
        })
        .unwrap();
    assert_eq!(rb0.restored_revision_id, INITIAL_REVISION_ID);
    assert!(rb0.restored_recipe.portrait.subjects.is_empty());

    let _ = std::fs::remove_dir_all(&tmp);
}
