use luminars_core::{
    ImageDecoder, ImageEncoder, LinearImage, MaskBuffer, OutputFormat, Recipe, Result,
    StandardImageIo,
};
use luminars_render::CpuBackend;
use luminars_service::{ApplyRequest, LuminarsEngine};
use luminars_vision::{VisionAnalysis, VisionProvider};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct FixtureVision {
    calls: Mutex<Vec<(u32, u32)>>,
}

impl VisionProvider for FixtureVision {
    fn name(&self) -> &'static str {
        "fixture"
    }

    fn analyze_proxy(&self, img: &LinearImage) -> Result<VisionAnalysis> {
        let mut hair = MaskBuffer::filled(img.width, img.height, 0.)?;
        hair.data[..(img.height as usize / 2) * img.width as usize].fill(1.);
        Ok(VisionAnalysis {
            backend_name: self.name().into(),
            hair_mask: Some(hair),
            skin_mask: MaskBuffer::filled(img.width, img.height, 0.)?,
            eye_mask: None,
            teeth_mask: None,
            lip_mask: None,
            blemish_mask: None,
            blemish_count: 0,
            faces: vec![],
            bodies: vec![],
        })
    }

    fn refine_hair(
        &self,
        img: &LinearImage,
        analysis: &VisionAnalysis,
    ) -> Result<Option<VisionAnalysis>> {
        self.calls.lock().unwrap().push((img.width, img.height));
        let mut a = analysis.clone();
        a.backend_name.push_str("+matte");
        let mut hair = MaskBuffer::filled(img.width, img.height, 0.)?;
        hair.data[..(img.height as usize / 3) * img.width as usize].fill(1.);
        a.hair_mask = Some(hair);
        Ok(Some(a))
    }
}

#[test]
fn matte_is_lazy_cached_per_preview_size_and_never_reused_at_wrong_scale() {
    let dir = std::env::temp_dir().join(format!("luminars_hair_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("input.png");
    let dst = dir.join("result.png");
    let mut img = LinearImage::new(480, 240).unwrap();
    img.pixels.fill([0.035, 0.035, 0.035, 1.]);
    StandardImageIo
        .encode_path(&img, &src, OutputFormat::Png8)
        .unwrap();
    let vision = Arc::new(FixtureVision::default());
    let engine = LuminarsEngine::with_components(
        Arc::new(StandardImageIo),
        Arc::new(StandardImageIo),
        vision.clone(),
        Arc::new(CpuBackend),
        2,
    );
    let mut req = ApplyRequest {
        input_path: src.clone(),
        output_path: dst.clone(),
        recipe: Recipe::default(),
        preview_mode: true,
        preview_max_edge: 256,
        side_by_side_compare: false,
    };
    engine.apply_recipe(&req).unwrap();
    assert!(vision.calls.lock().unwrap().is_empty());
    req.recipe =
        serde_json::from_str(include_str!("../../../examples/hair_chestnut.json")).unwrap();
    let preview = engine.apply_recipe(&req).unwrap();
    assert_eq!(preview.vision_backend, "fixture+matte");
    assert_eq!(preview.width, 256);
    req.recipe.retouch.hair_recolor.strength = 1.;
    assert!(engine.apply_recipe(&req).unwrap().cache_hit);
    req.preview_max_edge = 384;
    assert_eq!(engine.apply_recipe(&req).unwrap().width, 384);
    req.preview_mode = false;
    let export = engine.apply_recipe(&req).unwrap();
    assert_eq!(export.width, 480);
    assert_eq!(
        *vision.calls.lock().unwrap(),
        [(256, 128), (384, 192), (480, 240)]
    );
    let out = StandardImageIo.decode_path(&dst).unwrap();
    assert!(out.pixels[12][0] > out.pixels[12][1]);
    // The refined mask ends at one third, the initial proxy mask at one half.
    assert_eq!(out.pixels[100 * 480][0], out.pixels[100 * 480][1]);
    assert_eq!(
        engine.inspect_image(&src).unwrap().hair_coverage_ratio,
        Some(0.5)
    );
    req.recipe =
        serde_json::from_str(include_str!("../../../examples/hair_gray_repair.json")).unwrap();
    req.output_path = dir.join("missing.png");
    let fallback = LuminarsEngine::with_components(
        Arc::new(StandardImageIo),
        Arc::new(StandardImageIo),
        Arc::new(luminars_vision::HeuristicVisionProvider),
        Arc::new(CpuBackend),
        1,
    );
    assert!(
        fallback
            .apply_recipe(&req)
            .unwrap_err()
            .to_string()
            .contains("no reliable hair")
    );
    assert!(!req.output_path.exists());
    std::fs::remove_dir_all(dir).unwrap();
}
