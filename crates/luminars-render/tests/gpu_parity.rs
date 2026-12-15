//! Pixel-level regression test suite verifying `WgpuBackend` vs `CpuBackend` parity (`Δ < 1e-3`)
//! across EVERY stage of the Luminars rendering pipeline:
//! - Linear color grading (exposure, white balance, shadows/highlights, contrast, vibrance, skin HSL)
//! - Adobe `.cube` 3D LUT trilinear interpolation
//! - GPU Guided Filter mask refinement & 2-level Frequency Separation + blemish attenuation
//! - Semantic eye brightening & teeth whitening
//! - FaceMesh anchor-driven inverse-warp liquify (jawline, cheekbone, eye, nose)
//! - Halo-aware tiled execution (`max_tile_size = 64`)

#![cfg(feature = "gpu")]

use luminars_core::{
    FaceSummary, LinearImage, Lut3D, MaskBuffer, NamedAnchor, NormalizedPoint, NormalizedRect,
    Recipe,
};
use luminars_render::gpu::WgpuBackend;
use luminars_render::{CpuBackend, RenderBackend, RenderInput, RenderOptions};
use luminars_vision::VisionAnalysis;

fn make_synthetic_scene(w: u32, h: u32) -> (LinearImage, VisionAnalysis, Lut3D) {
    let mut img = LinearImage::new(w, h).unwrap();
    let mut skin = MaskBuffer::filled(w, h, 0.0).unwrap();
    let mut blemish = MaskBuffer::filled(w, h, 0.0).unwrap();
    let mut eye = MaskBuffer::filled(w, h, 0.0).unwrap();
    let mut teeth = MaskBuffer::filled(w, h, 0.0).unwrap();

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let dx = fx - 0.5;
            let dy = fy - 0.5;
            let r = (dx * dx + dy * dy).sqrt();

            if r < 0.30 {
                // Textured portrait skin with gentle frequency variation
                let tex = 0.02 * ((x as f32 * 0.7).sin() * (y as f32 * 0.7).cos());
                img.pixels[idx] = [0.38 + tex, 0.22 + tex * 0.7, 0.14 + tex * 0.5, 1.0];
                skin.data[idx] = 1.0;

                if (fx - 0.42).hypot(fy - 0.44) < 0.05 || (fx - 0.58).hypot(fy - 0.44) < 0.05 {
                    img.pixels[idx] = [0.50, 0.48, 0.46, 1.0];
                    eye.data[idx] = 1.0;
                    skin.data[idx] = 0.0;
                } else if (fx - 0.50).abs() < 0.07 && (fy - 0.62).abs() < 0.03 {
                    img.pixels[idx] = [0.55, 0.50, 0.32, 1.0];
                    teeth.data[idx] = 1.0;
                    skin.data[idx] = 0.0;
                } else if (fx - 0.46).hypot(fy - 0.55) < 0.03 {
                    img.pixels[idx] = [0.18, 0.09, 0.07, 1.0];
                    blemish.data[idx] = 0.9;
                }
            } else {
                // Background gradient
                img.pixels[idx] = [0.05 + 0.15 * fx, 0.08 + 0.12 * fy, 0.14, 1.0];
            }
        }
    }

    let face = FaceSummary {
        index: 0,
        confidence: 0.98,
        bbox: NormalizedRect {
            x: 0.20,
            y: 0.20,
            width: 0.60,
            height: 0.60,
        },
        area_ratio: 0.36,
        pose_deg: Some([0.0, 0.0, 0.0]),
        anchors: vec![
            NamedAnchor { name: "jaw_left".into(), position: NormalizedPoint { x: 0.28, y: 0.66 } },
            NamedAnchor { name: "jaw_right".into(), position: NormalizedPoint { x: 0.72, y: 0.66 } },
            NamedAnchor { name: "cheek_left".into(), position: NormalizedPoint { x: 0.25, y: 0.52 } },
            NamedAnchor { name: "cheek_right".into(), position: NormalizedPoint { x: 0.75, y: 0.52 } },
            NamedAnchor { name: "left_eye_center".into(), position: NormalizedPoint { x: 0.42, y: 0.44 } },
            NamedAnchor { name: "right_eye_center".into(), position: NormalizedPoint { x: 0.58, y: 0.44 } },
            NamedAnchor { name: "nose_left_wing".into(), position: NormalizedPoint { x: 0.45, y: 0.55 } },
            NamedAnchor { name: "nose_right_wing".into(), position: NormalizedPoint { x: 0.55, y: 0.55 } },
        ],
    };

    let mut hair = MaskBuffer::filled(w, h, 0.).unwrap();
    hair.data[..(w * (h / 6)) as usize].fill(1.);
    let analysis = VisionAnalysis {
        hair_mask: Some(hair),
        backend_name: "synthetic-parity".into(),
        skin_mask: skin,
        eye_mask: Some(eye),
        teeth_mask: Some(teeth),
        lip_mask: None,
        blemish_mask: Some(blemish),
        blemish_count: 1,
        faces: vec![face],
        bodies: Vec::new(),
    };

    // Subtle warm filmic 2x2x2 3D LUT
    let cube = r#"
TITLE "Warm Film 2x2x2"
LUT_3D_SIZE 2
0.02 0.01 0.03
0.98 0.03 0.02
0.02 0.96 0.04
0.99 0.97 0.05
0.03 0.02 0.95
0.97 0.04 0.94
0.04 0.95 0.96
0.98 0.98 0.97
"#;
    let lut = Lut3D::parse_cube(cube).unwrap();

    (img, analysis, lut)
}

fn max_and_mean_diff(a: &LinearImage, b: &LinearImage) -> (f32, f32) {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    let mut max_d = 0.0f32;
    let mut sum_d = 0.0f64;
    let mut count = 0usize;
    for (pa, pb) in a.pixels.iter().zip(b.pixels.iter()) {
        for c in 0..4 {
            let d = (pa[c] - pb[c]).abs();
            if d > max_d {
                max_d = d;
            }
            sum_d += d as f64;
            count += 1;
        }
    }
    (max_d, (sum_d / count as f64) as f32)
}

#[test]
fn wgpu_matches_cpu_across_full_pipeline_and_tiling() {
    let gpu = WgpuBackend::try_new()
        .expect("wgpu adapter (hardware or Lavapipe) required for GPU parity test");
    let cpu = CpuBackend;

    let (img, analysis, lut) = make_synthetic_scene(96, 96);

    let mut recipe = Recipe::default();
    // Basic Tone & White Balance
    recipe.color.exposure = 0.45;
    recipe.color.brightness = 0.18;
    recipe.color.temp_offset = -220.0;
    recipe.color.tint = 0.08;
    recipe.color.contrast = 0.15;
    recipe.color.highlights = -0.20;
    recipe.color.shadows = 0.25;
    recipe.color.whites = 0.15;
    recipe.color.blacks = -0.10;
    recipe.color.dehaze = 0.22;
    recipe.color.vibrance = 0.22;
    recipe.color.saturation = 0.06;
    // 8-Band HSL Mixer
    recipe.color.hsl.red.hue = -6.0;
    recipe.color.hsl.orange.luminance = 0.15;
    recipe.color.hsl.blue.saturation = 0.25;
    // Skin-Targeted HSL
    recipe.color.skin_tone.hue_shift = -4.0;
    recipe.color.skin_tone.saturation = -0.08;
    recipe.color.skin_tone.luminance = 0.14;
    // Parametric + Point Tone Curve
    recipe.color.tone_curve.lights = 0.15;
    recipe.color.tone_curve.darks = -0.10;
    recipe.color.tone_curve.rgb = vec![[0.0, 0.02], [0.25, 0.23], [0.75, 0.78], [1.0, 0.99]];
    recipe.color.tone_curve.blue = vec![[0.0, 0.03], [0.5, 0.50], [1.0, 0.96]];
    // 3-Way Color Grading (Split Toning)
    recipe.color.color_grading.shadows.hue = 215.0;
    recipe.color.color_grading.shadows.saturation = 0.20;
    recipe.color.color_grading.highlights.hue = 42.0;
    recipe.color.color_grading.highlights.saturation = 0.15;
    recipe.color.color_grading.balance = 0.10;
    // Camera Primary Calibration
    recipe.color.calibration.shadow_tint = 0.12;
    recipe.color.calibration.red_hue = 0.15;
    recipe.color.calibration.red_saturation = 0.18;
    recipe.color.calibration.green_hue = 0.10;
    recipe.color.calibration.green_saturation = -0.12;
    recipe.color.calibration.blue_hue = -0.08;
    recipe.color.calibration.blue_saturation = 0.20;
    // 3D LUT with portrait skin hue protection
    recipe.color.lut_strength = 0.65;
    recipe.color.lut_skin_protect = 0.65;

    // Presence & Detail Panel
    recipe.detail.denoise.luminance = 0.25;
    recipe.detail.denoise.color = 0.40;
    recipe.detail.clarity = 0.28;
    recipe.detail.texture = 0.22;
    recipe.detail.sharpening.amount = 0.45;
    recipe.detail.sharpening.masking = 0.30;

    // Semantic Portrait Retouching
    recipe.retouch.frequency_separation.skin_evenness = 0.55;
    recipe.retouch.frequency_separation.texture_preserve = 0.82;
    recipe.retouch.skin_finish.mid_tone_smooth = 0.50;
    recipe.retouch.skin_finish.creamy_glow = 0.40;
    recipe.retouch.skin_finish.dewy_luster = 0.35;
    recipe.retouch.auto_blemish_removal.enabled = true;
    recipe.retouch.auto_blemish_removal.threshold = 0.4;
    recipe.retouch.auto_blemish_removal.strength = 0.8;
    recipe.retouch.eye_brighten = 0.45;
    recipe.retouch.teeth_whiten = 0.50;
    recipe.retouch.gray_hair_removal.strength = 0.75;
    recipe.retouch.hair_recolor.strength = 0.6;
    recipe.retouch.hair_texture = 0.2;
    recipe.retouch.hair_shine = 0.3;

    // Semantic Liquify
    recipe.liquify.jawline_slim = 0.35;
    recipe.liquify.cheekbone_reduce = 0.20;
    recipe.liquify.eye_enlarge = 0.18;
    recipe.liquify.nose_slim = 0.25;

    // Geometry & Framing
    recipe.geometry.straighten_deg = 3.5;
    recipe.geometry.auto_crop_straighten = true;
    recipe.geometry.flip_horizontal = true;
    recipe.geometry.crop = Some(NormalizedRect {
        x: 0.05,
        y: 0.05,
        width: 0.90,
        height: 0.90,
    });

    // Post-Crop Effects (Vignette & Deterministic Film Grain)
    recipe.effects.vignette.amount = -0.35;
    recipe.effects.vignette.midpoint = 0.45;
    recipe.effects.vignette.feather = 0.60;
    recipe.effects.vignette.roundness = 0.25;
    recipe.effects.grain.amount = 0.30;
    recipe.effects.grain.size = 1.4;
    recipe.effects.grain.roughness = 0.55;

    // 1. Non-tiled full pipeline parity across all 8 WGSL shaders
    let input = RenderInput {
        image: &img,
        recipe: &recipe,
        analysis: Some(&analysis),
        lut: Some(&lut),
        options: RenderOptions { max_tile_size: 2048 },
    };
    let cpu_out = cpu.render(&input).unwrap();
    let gpu_out = gpu.render(&input).unwrap();

    let (max_d, mean_d) = max_and_mean_diff(&cpu_out, &gpu_out);
    assert!(
        max_d < 1e-3 && mean_d < 1e-4,
        "full-pipeline GPU/CPU mismatch on adapter {}: max_d={max_d:.6}, mean_d={mean_d:.6}",
        gpu.adapter_name()
    );

    // 2. Halo-tiled GPU execution parity (force 64px tiles on 96x96 image)
    let tiled_input = RenderInput {
        image: &img,
        recipe: &recipe,
        analysis: Some(&analysis),
        lut: Some(&lut),
        options: RenderOptions { max_tile_size: 64 },
    };
    let gpu_tiled = gpu.render(&tiled_input).unwrap();
    let (tile_max_d, tile_mean_d) = max_and_mean_diff(&gpu_out, &gpu_tiled);
    assert!(
        tile_max_d < 1e-3 && tile_mean_d < 1e-4,
        "tiled GPU output diverged from single-pass GPU: max_d={tile_max_d:.6}, mean_d={tile_mean_d:.6}"
    );
}
