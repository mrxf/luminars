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
    assert!(
        report.skin_coverage_ratio > 0.15,
        "expected skin coverage, got {}",
        report.skin_coverage_ratio
    );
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

    assert!(
        res.cache_hit,
        "apply_recipe after inspect_image should hit AssetCache"
    );
    assert!(
        res.portrait_quality
            .as_ref()
            .is_some_and(|q| q.skin_samples > 100)
    );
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
fn comparison_applies_matching_crop_and_flip_to_both_sides() {
    use luminars_core::{ImageDecoder, NormalizedRect};
    let tmp = std::env::temp_dir().join(format!("luminars_crop_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let src = tmp.join("portrait.png");
    let output = tmp.join("strip.png");
    create_synthetic_portrait(&src);
    let mut recipe = Recipe::default();
    recipe.geometry.crop = Some(NormalizedRect {
        x: 0.05,
        y: 0.1,
        width: 0.55,
        height: 0.8,
    });
    recipe.geometry.flip_horizontal = true;
    LuminarsEngine::with_defaults()
        .apply_recipe(&ApplyRequest {
            input_path: src,
            output_path: output.clone(),
            recipe,
            preview_mode: false,
            preview_max_edge: 1200,
            side_by_side_compare: true,
        })
        .unwrap();
    let strip = StandardImageIo.decode_path(&output).unwrap();
    assert_eq!((strip.width, strip.height), (268, 192));
    for row in strip.pixels.chunks_exact(268) {
        for (left, right) in row[..132].iter().zip(&row[136..]) {
            assert!((left[1] - right[1]).abs() < 0.01);
        }
    }
    std::fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn end_to_end_color_match_exports_cube_recipe_and_renders() {
    use luminars_core::{ImageDecoder, Lut3D};
    use luminars_service::{ColorMatchConfig, ColorMatchMode, MatchColorRequest};

    let tmp = std::env::temp_dir().join(format!(
        "luminars_color_match_e2e_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp).unwrap();

    // Source portrait: neutral/warm skin + dark neutral background
    let src_path = tmp.join("source_portrait.png");
    create_synthetic_portrait(&src_path);

    // Reference portrait: stylized cool teal environment + glowing golden skin
    let ref_path = tmp.join("reference_style.png");
    {
        let w = 240u32;
        let h = 240u32;
        let mut ref_img = LinearImage::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let dx = x as f32 - 120.0;
                let dy = y as f32 - 120.0;
                let dist = (dx * dx + dy * dy).sqrt();
                ref_img.pixels[idx] = if dist < 70.0 {
                    // Warm luminous portrait skin
                    [0.44, 0.27, 0.16, 1.0]
                } else {
                    // Moody cool teal film shadows
                    [0.03, 0.12, 0.22, 1.0]
                };
            }
        }
        StandardImageIo
            .encode_path(&ref_img, &ref_path, OutputFormat::Png8)
            .unwrap();
    }

    let lut_path = tmp.join("matched_style.cube");
    let recipe_path = tmp.join("matched_recipe.json");
    let out_compare = tmp.join("matched_compare.jpg");

    let engine = LuminarsEngine::with_defaults();
    let res = engine
        .match_color(&MatchColorRequest {
            source_path: src_path.clone(),
            reference_path: ref_path.clone(),
            config: ColorMatchConfig {
                mode: ColorMatchMode::OptimalTransport,
                strength: 0.90,
                skin_protect: 0.65,
                preserve_luma: 0.20,
                lut_size: 17,
                smooth_iterations: 1,
            },
            out_lut_path: Some(lut_path.clone()),
            out_recipe_path: Some(recipe_path.clone()),
            output_image_path: Some(out_compare.clone()),
            preview_mode: true,
            preview_max_edge: 1200,
            side_by_side_compare: true,
        })
        .unwrap();

    assert_eq!(res.backend_used, "oklab-dual-domain-ot-v1");
    assert!(res.dual_domain_portrait);
    assert_eq!(res.lut_size, 17);
    assert!(lut_path.is_file());
    assert!(recipe_path.is_file());
    assert!(out_compare.is_file());
    assert!(res.rendered.is_some());
    assert_eq!(res.rendered.as_ref().unwrap().width, 240 * 2 + 4);
    assert!((res.recipe.color.lut_skin_protect - 0.65).abs() < 1e-5);
    assert!(res.reference_style.reference_skin_coverage > 0.15);

    // Exported .cube LUT parses cleanly and is valid
    let parsed_lut = Lut3D::from_cube_file(&lut_path).unwrap();
    assert_eq!(parsed_lut.size, 17);

    // Exported Recipe JSON deserializes, validates, and renders cleanly via apply_recipe
    let loaded_recipe: Recipe =
        serde_json::from_str(&std::fs::read_to_string(&recipe_path).unwrap()).unwrap();
    loaded_recipe.validate().unwrap();
    let applied_out = tmp.join("applied_from_recipe.png");
    let apply_res = engine
        .apply_recipe(&ApplyRequest {
            input_path: src_path,
            output_path: applied_out.clone(),
            recipe: loaded_recipe,
            preview_mode: true,
            preview_max_edge: 1200,
            side_by_side_compare: false,
        })
        .unwrap();
    assert!(apply_res.cache_hit);

    let decoded = StandardImageIo.decode_path(&applied_out).unwrap();
    assert_eq!((decoded.width, decoded.height), (240, 240));

    // Background corner should shift clearly toward cool teal (B > R)
    let corner = decoded.pixels[5 * 240 + 5];
    assert!(
        corner[2] > corner[0] + 0.03,
        "expected matched background corner to shift cool teal (B > R), got {corner:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
