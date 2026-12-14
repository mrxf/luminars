use luminars_core::{ImageEncoder, LinearImage, OutputFormat, Recipe, StandardImageIo};
use luminars_service::{ApplyRequest, BatchExportRequest, LuminarsEngine};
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

    let engine = LuminarsEngine::with_defaults();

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
