//! End-to-end ONNX Runtime (`ort`) integration test.
//!
//! Synthesizes two minimal, spec-valid ONNX protobuf models (opset 13) in pure Rust:
//! 1. `bisenet_face_parsing_512.onnx`: input `[1, 3, 16, 16]` -> output `[1, 19, 8, 8]` logits
//! 2. `face_landmark_468.onnx`: input `[1, 16, 16, 3]` -> outputs `[1, 1404]` landmarks + `[1, 1]` score
//!
//! Exercises the real `ort::session::Session` loader, input shape/layout auto-detection,
//! SHA256 digest verification, 2-stage BiSeNet -> FaceMesh ROI chaining, and `VisionAnalysis` output.

#![cfg(feature = "onnx")]

use luminars_core::LinearImage;
use luminars_vision::{
    BISENET_NUM_CLASSES, CelebAClass, ExecutionProvider, FACEMESH_NUM_LANDMARKS, ModelRegistry,
    compute_file_sha256, create_best_vision_provider, landmark_idx,
};

// ---- Minimal Protobuf Wire Encoder for ONNX ModelProto (IR v7, opset 13) ----

fn push_varint(buf: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn push_tag(buf: &mut Vec<u8>, field: u32, wire_type: u8) {
    push_varint(buf, ((field as u64) << 3) | (wire_type as u64));
}

fn push_len_delim(buf: &mut Vec<u8>, field: u32, payload: &[u8]) {
    push_tag(buf, field, 2);
    push_varint(buf, payload.len() as u64);
    buf.extend_from_slice(payload);
}

fn push_string(buf: &mut Vec<u8>, field: u32, s: &str) {
    push_len_delim(buf, field, s.as_bytes());
}

fn push_int64(buf: &mut Vec<u8>, field: u32, v: i64) {
    push_tag(buf, field, 0);
    push_varint(buf, v as u64);
}

fn encode_value_info(name: &str, dims: &[i64]) -> Vec<u8> {
    // TensorShapeProto { repeated Dimension dim = 1; }
    // Dimension { oneof value { int64 dim_value = 1; } }
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        push_int64(&mut dim, 1, d);
        push_len_delim(&mut shape, 1, &dim);
    }

    // TypeProto.Tensor { int32 elem_type = 1 (FLOAT=1); TensorShapeProto shape = 2; }
    let mut tensor_type = Vec::new();
    push_int64(&mut tensor_type, 1, 1); // TensorProto.FLOAT = 1
    push_len_delim(&mut tensor_type, 2, &shape);

    // TypeProto { Tensor tensor_type = 1; }
    let mut type_proto = Vec::new();
    push_len_delim(&mut type_proto, 1, &tensor_type);

    // ValueInfoProto { string name = 1; TypeProto type = 2; }
    let mut vi = Vec::new();
    push_string(&mut vi, 1, name);
    push_len_delim(&mut vi, 2, &type_proto);
    vi
}

fn encode_float_tensor(name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
    // TensorProto { repeated int64 dims = 1; int32 data_type = 2 (FLOAT=1); string name = 8; bytes raw_data = 9; }
    let mut tp = Vec::new();
    for &d in dims {
        push_int64(&mut tp, 1, d);
    }
    push_int64(&mut tp, 2, 1); // FLOAT
    if !name.is_empty() {
        push_string(&mut tp, 8, name);
    }
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    push_len_delim(&mut tp, 9, &raw);
    tp
}

fn encode_constant_node(out_name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
    // AttributeProto { string name = 1 ("value"); TensorProto t = 5; AttributeType type = 20 (TENSOR=4); }
    let tensor = encode_float_tensor("", dims, data);
    let mut attr = Vec::new();
    push_string(&mut attr, 1, "value");
    push_len_delim(&mut attr, 5, &tensor);
    push_int64(&mut attr, 20, 4); // TENSOR

    // NodeProto { repeated string output = 2; string op_type = 4; repeated AttributeProto attribute = 5; }
    let mut node = Vec::new();
    push_string(&mut node, 2, out_name);
    push_string(&mut node, 4, "Constant");
    push_len_delim(&mut node, 5, &attr);
    node
}

fn build_constant_onnx_model(
    input_name: &str,
    input_dims: &[i64],
    outputs: &[(&str, &[i64], &[f32])],
) -> Vec<u8> {
    let mut graph = Vec::new();
    for (out_name, dims, data) in outputs {
        let node = encode_constant_node(out_name, dims, data);
        push_len_delim(&mut graph, 1, &node); // GraphProto.node = 1
    }
    push_string(&mut graph, 2, "luminars_test_graph"); // GraphProto.name = 2
    let in_vi = encode_value_info(input_name, input_dims);
    push_len_delim(&mut graph, 11, &in_vi); // GraphProto.input = 11
    for (out_name, dims, _) in outputs {
        let out_vi = encode_value_info(out_name, dims);
        push_len_delim(&mut graph, 12, &out_vi); // GraphProto.output = 12
    }

    // OperatorSetIdProto { string domain = 1 (""); int64 version = 2 (13); }
    let mut opset = Vec::new();
    push_string(&mut opset, 1, "");
    push_int64(&mut opset, 2, 13);

    // ModelProto { int64 ir_version = 1 (7); GraphProto graph = 7; repeated OperatorSetIdProto opset_import = 8; }
    let mut model = Vec::new();
    push_int64(&mut model, 1, 7);
    push_len_delim(&mut model, 7, &graph);
    push_len_delim(&mut model, 8, &opset);
    model
}

#[test]
fn real_ort_bisenet_and_facemesh_pipeline() {
    let tmp = std::env::temp_dir().join(format!("luminars_onnx_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Build synthetic BiSeNet ONNX model: [1, 3, 16, 16] (NCHW) -> [1, 19, 8, 8]
    let out_w = 8usize;
    let out_h = 8usize;
    let hw = out_w * out_h;
    let mut logits = vec![-5.0f32; BISENET_NUM_CLASSES * hw];
    for y in 0..out_h {
        for x in 0..out_w {
            let idx = y * out_w + x;
            let cls = if (2..6).contains(&x) && (2..6).contains(&y) {
                if x == 3 && y == 3 {
                    CelebAClass::LeftEye as usize
                } else if x == 4 && y == 5 {
                    CelebAClass::MouthInterior as usize
                } else {
                    CelebAClass::Skin as usize
                }
            } else {
                CelebAClass::Background as usize
            };
            logits[cls * hw + idx] = 5.0;
        }
    }
    let bisenet_bytes = build_constant_onnx_model(
        "input",
        &[1, 3, 16, 16],
        &[("logits", &[1, BISENET_NUM_CLASSES as i64, 8, 8], &logits)],
    );
    let bisenet_path = tmp.join("bisenet_face_parsing_512.onnx");
    std::fs::write(&bisenet_path, &bisenet_bytes).unwrap();

    // 2. Build synthetic FaceMesh ONNX model: [1, 16, 16, 3] (NHWC) -> [1, 1404] + [1, 1]
    let mut landmarks = vec![8.0f32; FACEMESH_NUM_LANDMARKS * 3];
    let mut set_pt = |idx: usize, x: f32, y: f32| {
        landmarks[idx * 3] = x;
        landmarks[idx * 3 + 1] = y;
        landmarks[idx * 3 + 2] = 0.0;
    };
    set_pt(landmark_idx::FOREHEAD, 8.0, 2.0);
    set_pt(landmark_idx::CHIN, 8.0, 14.0);
    set_pt(landmark_idx::LEFT_EYE_OUTER, 4.5, 6.0);
    set_pt(landmark_idx::LEFT_EYE_INNER, 6.5, 6.0);
    set_pt(landmark_idx::RIGHT_EYE_INNER, 9.5, 6.0);
    set_pt(landmark_idx::RIGHT_EYE_OUTER, 11.5, 6.0);
    set_pt(landmark_idx::NOSE_TIP, 8.0, 9.0);
    set_pt(landmark_idx::NOSE_LEFT_WING, 6.8, 9.4);
    set_pt(landmark_idx::NOSE_RIGHT_WING, 9.2, 9.4);
    set_pt(landmark_idx::CHEEK_LEFT, 3.5, 8.0);
    set_pt(landmark_idx::CHEEK_RIGHT, 12.5, 8.0);
    set_pt(landmark_idx::JAW_LEFT, 4.2, 11.5);
    set_pt(landmark_idx::JAW_RIGHT, 11.8, 11.5);

    let score = [4.5f32];
    let facemesh_bytes = build_constant_onnx_model(
        "input_image",
        &[1, 16, 16, 3],
        &[
            ("landmarks", &[1, (FACEMESH_NUM_LANDMARKS * 3) as i64], &landmarks),
            ("face_flag", &[1, 1], &score),
        ],
    );
    let facemesh_path = tmp.join("face_landmark_468.onnx");
    std::fs::write(&facemesh_path, &facemesh_bytes).unwrap();

    // 3. Configure ModelRegistry with SHA256 digests so integrity verification runs too
    let mut registry = ModelRegistry::with_dir(&tmp, ExecutionProvider::Cpu);
    registry.catalog[0].sha256 = Some(compute_file_sha256(&bisenet_path).unwrap());
    registry.catalog[1].sha256 = Some(compute_file_sha256(&facemesh_path).unwrap());

    let provider = create_best_vision_provider(&registry);
    assert_eq!(provider.name(), "onnx-bisenet+facemesh");

    let status = registry.inspect_status(provider.name());
    assert!(status.onnx_feature_enabled);
    assert_eq!(status.models[0].sha256_verified, Some(true));
    assert_eq!(status.models[1].sha256_verified, Some(true));

    // 4. Run full 2-stage BiSeNet -> FaceMesh ROI inference via ort!
    let mut proxy = LinearImage::new(32, 32).unwrap();
    for p in &mut proxy.pixels {
        *p = [0.35, 0.22, 0.16, 1.0];
    }

    let analysis = provider.analyze_proxy(&proxy).unwrap();
    assert_eq!(analysis.backend_name, "onnx-bisenet+facemesh");
    assert!(analysis.eye_mask.is_some());
    assert!(analysis.teeth_mask.is_some());
    assert_eq!(analysis.faces.len(), 1);

    let face = &analysis.faces[0];
    assert!(face.confidence > 0.95);
    assert_eq!(face.anchors.len(), 11);
    assert!(face.pose_deg.is_some());

    let max_skin = analysis.skin_mask.data.iter().copied().fold(0.0f32, f32::max);
    assert!(max_skin > 0.7, "expected strong BiSeNet skin mask, got {max_skin}");

    let _ = std::fs::remove_dir_all(&tmp);
}

fn build_constant_onnx_model_multi_input(
    inputs: &[(&str, &[i64])],
    outputs: &[(&str, &[i64], &[f32])],
) -> Vec<u8> {
    let mut graph = Vec::new();
    for (out_name, dims, data) in outputs {
        let node = encode_constant_node(out_name, dims, data);
        push_len_delim(&mut graph, 1, &node);
    }
    push_string(&mut graph, 2, "luminars_color_match_test_graph");
    for (in_name, dims) in inputs {
        let in_vi = encode_value_info(in_name, dims);
        push_len_delim(&mut graph, 11, &in_vi);
    }
    for (out_name, dims, _) in outputs {
        let out_vi = encode_value_info(out_name, dims);
        push_len_delim(&mut graph, 12, &out_vi);
    }

    let mut opset = Vec::new();
    push_string(&mut opset, 1, "");
    push_int64(&mut opset, 2, 13);

    let mut model = Vec::new();
    push_int64(&mut model, 1, 7);
    push_len_delim(&mut model, 7, &graph);
    push_len_delim(&mut model, 8, &opset);
    model
}

#[test]
fn real_ort_neural_adalut_direct_3d_lut_match() {
    use luminars_vision::{ColorMatchConfig, ColorMatchMode, match_color_style};

    let tmp = std::env::temp_dir().join(format!(
        "luminars_onnx_adalut_e2e_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp).unwrap();

    // Synthesize a 2-input Direct 3D LUT ONNX model:
    // inputs: source [1,3,16,16], reference [1,3,16,16] -> output: [1, 3, 9, 9, 9] warm golden LUT
    let n = 9usize;
    let n3 = n * n * n;
    let mut lut_tensor = vec![0.0f32; 3 * n3];
    let max_idx = (n - 1) as f32;
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let idx = (b * n + g) * n + r;
                let rf = r as f32 / max_idx;
                let gf = g as f32 / max_idx;
                let bf = b as f32 / max_idx;
                lut_tensor[idx] = (rf * 1.12 + 0.04).clamp(0.0, 1.0);
                lut_tensor[n3 + idx] = (gf * 1.02 + 0.01).clamp(0.0, 1.0);
                lut_tensor[2 * n3 + idx] = (bf * 0.80).clamp(0.0, 1.0);
            }
        }
    }

    let model_bytes = build_constant_onnx_model_multi_input(
        &[("source", &[1, 3, 16, 16]), ("reference", &[1, 3, 16, 16])],
        &[("lut_3d", &[1, 3, 9, 9, 9], &lut_tensor)],
    );
    let model_path = tmp.join("adalut_color_match_256.onnx");
    std::fs::write(&model_path, &model_bytes).unwrap();

    let mut registry = ModelRegistry::with_dir(&tmp, ExecutionProvider::Cpu);
    if let Some(spec) = registry
        .catalog
        .iter_mut()
        .find(|m| m.filename == "adalut_color_match_256.onnx")
    {
        spec.sha256 = Some(compute_file_sha256(&model_path).unwrap());
    }

    let mut src = LinearImage::new(32, 32).unwrap();
    let mut ref_img = LinearImage::new(32, 32).unwrap();
    for i in 0..src.pixels.len() {
        let t = (i % 32) as f32 / 31.0;
        src.pixels[i] = [0.2 + 0.4 * t, 0.2 + 0.4 * t, 0.2 + 0.4 * t, 1.0];
        ref_img.pixels[i] = [0.3 + 0.5 * t, 0.2 + 0.3 * t, 0.1 + 0.1 * t, 1.0];
    }

    let cfg = ColorMatchConfig {
        mode: ColorMatchMode::NeuralOnnx,
        strength: 1.0,
        skin_protect: 0.5,
        preserve_luma: 0.0,
        lut_size: 17,
        smooth_iterations: 0,
    };

    let out = match_color_style(&src, &ref_img, None, None, &cfg, &registry, None).unwrap();
    assert_eq!(out.backend_used, "onnx-neural-adalut");
    assert_eq!(out.lut.size, 17);

    let probe = out.lut.sample([0.5, 0.5, 0.5]);
    assert!(
        probe[0] > 0.58 && probe[2] < 0.42,
        "expected warm golden neural 3D LUT output, got {probe:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn real_ort_neural_style_proxy_distills_to_3d_lut() {
    use luminars_core::color::linear_to_srgb;
    use luminars_vision::{ColorMatchConfig, ColorMatchMode, match_color_style};

    let tmp = std::env::temp_dir().join(format!(
        "luminars_onnx_style_distill_e2e_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp).unwrap();

    // Synthesize a 6-channel concat stylized RGB proxy ONNX model:
    // input: concat_src_ref [1, 6, 16, 16] -> output: stylized [1, 3, 16, 16] (cool cinematic shift)
    let w = 16usize;
    let h = 16usize;
    let hw = w * h;
    let mut src = LinearImage::new(w as u32, h as u32).unwrap();
    let mut ref_img = LinearImage::new(w as u32, h as u32).unwrap();
    let mut stylized_nchw = vec![0.0f32; 3 * hw];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let fx = x as f32 / (w - 1) as f32;
            let fy = y as f32 / (h - 1) as f32;
            let lin = [0.05 + 0.55 * fx, 0.05 + 0.55 * fy, 0.05 + 0.55 * (1.0 - fx), 1.0];
            src.pixels[idx] = lin;
            ref_img.pixels[idx] = [0.05, 0.25, 0.45, 1.0];

            let sr = linear_to_srgb(lin[0]);
            let sg = linear_to_srgb(lin[1]);
            let sb = linear_to_srgb(lin[2]);
            // Apply cool cinematic transform in sRGB: attenuate R, boost B
            stylized_nchw[idx] = (sr * 0.78).clamp(0.0, 1.0);
            stylized_nchw[hw + idx] = (sg * 0.98 + 0.02).clamp(0.0, 1.0);
            stylized_nchw[2 * hw + idx] = (sb * 1.12 + 0.08).clamp(0.0, 1.0);
        }
    }

    let model_bytes = build_constant_onnx_model_multi_input(
        &[("concat_input", &[1, 6, 16, 16])],
        &[("stylized_rgb", &[1, 3, 16, 16], &stylized_nchw)],
    );
    let model_path = tmp.join("adalut_color_match_256.onnx");
    std::fs::write(&model_path, &model_bytes).unwrap();

    let registry = ModelRegistry::with_dir(&tmp, ExecutionProvider::Cpu);
    let cfg = ColorMatchConfig {
        mode: ColorMatchMode::Auto,
        strength: 1.0,
        skin_protect: 0.4,
        preserve_luma: 0.0,
        lut_size: 17,
        smooth_iterations: 1,
    };

    let out = match_color_style(&src, &ref_img, None, None, &cfg, &registry, None).unwrap();
    assert_eq!(out.backend_used, "onnx-neural-style-distilled-lut");
    assert_eq!(out.lut.size, 17);

    let probe = out.lut.sample([0.5, 0.5, 0.5]);
    assert!(
        probe[2] > probe[0] + 0.15,
        "expected distilled LUT to capture cool cinematic shift (B >> R), got {probe:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn segformer_takes_priority_and_vitmatte_preserves_known_classes() {
    let dir = std::env::temp_dir().join(format!("luminars_hair_ort_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut logits = vec![-8.; 19 * 32 * 32];
    for i in 0..1024 {
        let class = if i < 512 { 17 } else { 1 };
        logits[class * 1024 + i] = 8.;
    }
    let parser = build_constant_onnx_model(
        "image",
        &[1, 3, 32, 32],
        &[("logits", &[1, 19, 32, 32], &logits)],
    );
    std::fs::write(dir.join("segformer_b2.onnx"), parser).unwrap();
    std::fs::write(dir.join("bisenet_face_parsing_512.onnx"), b"unused").unwrap();
    let matte = build_constant_onnx_model(
        "pixel_values",
        &[1, 4, 32, 32],
        &[("alphas", &[1, 1, 32, 32], &[0.37; 1024])],
    );
    std::fs::write(dir.join("vitmatte_b_512.onnx"), matte).unwrap();
    let reg = ModelRegistry::with_dir(&dir, ExecutionProvider::Cpu);
    let provider = create_best_vision_provider(&reg);
    assert_eq!(provider.name(), "onnx-segformer-b2");
    let proxy = LinearImage::new(32, 32).unwrap();
    let analysis = provider.analyze_proxy(&proxy).unwrap();
    assert!(analysis.hair_mask.as_ref().unwrap().data[0] > 0.99);
    let source = LinearImage::new(64, 64).unwrap();
    let refined = provider.refine_hair(&source, &analysis).unwrap().unwrap();
    assert_eq!(refined.backend_name, "onnx-segformer-b2+vitmatte-b");
    let mask = refined.hair_mask.unwrap();
    assert_eq!(mask.width, 64);
    assert_eq!(mask.data[0], 1.);
    assert!((mask.data[32 * 64 + 27] - 0.37).abs() < 1e-5);
    assert_eq!(mask.data[63 * 64], 0.);
    std::fs::remove_dir_all(dir).unwrap();
}
