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

#[test]
fn end_to_end_import_xmp_links_companion_profile_and_renders() {
    use luminars_core::Lut3D;
    use luminars_service::ImportXmpRequest;

    let tmp = std::env::temp_dir().join(format!("luminars_xmp_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("portrait.png");
    create_synthetic_portrait(&src_path);

    // Build a valid Adobe Base85 + Zlib 2x2x2 warm RGBTable in a companion Look .xmp
    // We encode a simple 2x2x2 table directly via raw zlib + Adobe Base85.
    let mut raw = Vec::new();
    raw.extend_from_slice(&1u32.to_le_bytes()); // version
    raw.extend_from_slice(&1u32.to_le_bytes()); // method
    raw.extend_from_slice(&3u32.to_le_bytes()); // dims
    raw.extend_from_slice(&2u32.to_le_bytes()); // divisions = 2
    for r in 0..2u16 {
        let id_r = r * 65535;
        for g in 0..2u16 {
            let id_g = g * 65535;
            for b in 0..2u16 {
                let id_b = b * 65535;
                let tgt_r: u16 = if r == 0 { 4000 } else { 65535 };
                let tgt_g = id_g;
                let tgt_b: u16 = if b == 0 { 0 } else { 52000 };
                raw.extend_from_slice(&tgt_r.wrapping_sub(id_r).to_le_bytes());
                raw.extend_from_slice(&tgt_g.wrapping_sub(id_g).to_le_bytes());
                raw.extend_from_slice(&tgt_b.wrapping_sub(id_b).to_le_bytes());
            }
        }
    }
    raw.extend_from_slice(&0u32.to_le_bytes()); // sRGB primaries
    raw.extend_from_slice(&1u32.to_le_bytes()); // sRGB gamma
    raw.extend_from_slice(&[0u8; 20]);

    // Store uncompressed zlib block (RFC 1950 header 0x78 0x01 + non-compressed deflate block + adler32)
    let mut zbytes = vec![0x78u8, 0x01u8];
    let len = raw.len() as u16;
    zbytes.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    zbytes.extend_from_slice(&len.to_le_bytes());
    zbytes.extend_from_slice(&(!len).to_le_bytes());
    zbytes.extend_from_slice(&raw);
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in &raw {
        s1 = (s1 + byte as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    zbytes.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

    let mut payload = Vec::with_capacity(4 + zbytes.len());
    payload.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    payload.extend_from_slice(&zbytes);

    const B85: &[u8; 85] =
        b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?`'|()[]{}@%$#";
    let mut b85_str = String::new();
    let mut i = 0;
    while i < payload.len() {
        let rem = (payload.len() - i).min(4);
        let mut buf = [0u8; 4];
        buf[..rem].copy_from_slice(&payload[i..i + rem]);
        let mut val = u32::from_le_bytes(buf) as u64;
        for _ in 0..(rem + 1) {
            b85_str.push(B85[(val % 85) as usize] as char);
            val /= 85;
        }
        i += rem;
    }

    let profile_path = tmp.join("film_look_profile.xmp");
    let profile_xml = format!(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:PresetType="Look"
   crs:UUID="AABBCCDD11223344"
   crs:RGBTable="DEAD1234"
   crs:Table_DEAD1234="{b85_str}">
   <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Test Warm Profile</rdf:li></rdf:Alt></crs:Name>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#
    );
    std::fs::write(&profile_path, profile_xml).unwrap();

    let preset_path = tmp.join("film_preset.xmp");
    let preset_xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:PresetType="Normal"
   crs:UUID="9988776655443322"
   crs:Contrast2012="+12"
   crs:Vibrance="+25"
   crs:RedHue="+8"
   crs:GrainAmount="18">
   <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Test Film Preset</rdf:li></rdf:Alt></crs:Name>
   <crs:Look>
    <rdf:Description crs:UUID="AABBCCDD11223344" crs:Amount="0.75"/>
   </crs:Look>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;
    std::fs::write(&preset_path, preset_xml).unwrap();

    let out_lut = tmp.join("exported.cube");
    let out_recipe = tmp.join("exported_recipe.json");
    let out_img = tmp.join("preview_xmp.jpg");

    let engine = LuminarsEngine::with_defaults();
    let res = engine
        .import_xmp(&ImportXmpRequest {
            xmp_path: preset_path,
            profile_xmp_path: None, // should auto-discover film_look_profile.xmp by UUID!
            lut_strength_override: None,
            lut_skin_protect: 0.5,
            out_lut_path: Some(out_lut.clone()),
            out_recipe_path: Some(out_recipe.clone()),
            image_path: Some(src_path.clone()),
            output_image_path: Some(out_img.clone()),
            preview_mode: true,
            preview_max_edge: 1200,
            side_by_side_compare: true,
        })
        .unwrap();

    assert!(res.has_embedded_lut);
    assert_eq!(res.lut_size, Some(2));
    assert!(res.matched_companion_profile.is_some());
    assert!((res.recipe.color.lut_strength - 0.75).abs() < 1e-4);
    assert!((res.recipe.color.lut_skin_protect - 0.5).abs() < 1e-4);
    assert!((res.recipe.color.calibration.red_hue - 0.08).abs() < 1e-4);
    assert!(out_lut.is_file());
    assert!(out_recipe.is_file());
    assert!(out_img.is_file());

    // Also verify Lut3D::from_file / apply_recipe works pointing directly at the .xmp profile!
    let direct_lut = Lut3D::from_file(&profile_path).unwrap();
    assert_eq!(direct_lut.size, 2);
    let mut direct_recipe = res.recipe.clone();
    direct_recipe.color.lut_path = Some(profile_path);
    let direct_out = tmp.join("direct_from_xmp.png");
    engine
        .apply_recipe(&ApplyRequest {
            input_path: src_path,
            output_path: direct_out.clone(),
            recipe: direct_recipe,
            preview_mode: true,
            preview_max_edge: 1200,
            side_by_side_compare: false,
        })
        .unwrap();
    assert!(direct_out.is_file());

    let _ = std::fs::remove_dir_all(&tmp);
}
