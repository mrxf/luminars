// WGSL Compute Shader — Stage 3: Smooth Inverse-Warp Liquify with Catmull-Rom Bicubic Sampling.
//
// Mathematically aligned with `cpu.rs::apply_liquify`.

struct LiquifyUniforms {
    width: u32,
    height: u32,
    face_count: u32,
    background_protect: f32,

    jawline_slim: f32,
    cheekbone_reduce: f32,
    eye_enlarge: f32,
    nose_slim: f32,
};

struct GpuFaceAnchors {
    size_xy: vec4<f32>,      // (fw, fh, cx, cy)
    jaw_lr: vec4<f32>,       // (jaw_left.x, jaw_left.y, jaw_right.x, jaw_right.y)
    cheek_lr: vec4<f32>,     // (cheek_left.x, cheek_left.y, cheek_right.x, cheek_right.y)
    eye_lr: vec4<f32>,       // (eye_left.x, eye_left.y, eye_right.x, eye_right.y)
    nose_lr: vec4<f32>,      // (nose_left.x, nose_left.y, nose_right.x, nose_right.y)
};

@group(0) @binding(0) var<uniform> params: LiquifyUniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> faces: array<GpuFaceAnchors>;
@group(0) @binding(3) var<storage, read_write> dst_pixels: array<vec4<f32>>;

fn get_clamped(x: i32, y: i32) -> vec4<f32> {
    let cx = u32(clamp(x, 0, i32(params.width) - 1));
    let cy = u32(clamp(y, 0, i32(params.height) - 1));
    return src_pixels[cy * params.width + cx];
}

fn catmull_rom(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    );
}

fn sample_bicubic(x: f32, y: f32) -> vec4<f32> {
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let wx = catmull_rom(x - f32(x0));
    let wy = catmull_rom(y - f32(y0));

    var out = vec4<f32>(0.0);
    for (var j = 0; j < 4; j = j + 1) {
        var row = vec4<f32>(0.0);
        row = row + get_clamped(x0 - 1, y0 + j - 1) * wx.x;
        row = row + get_clamped(x0,     y0 + j - 1) * wx.y;
        row = row + get_clamped(x0 + 1, y0 + j - 1) * wx.z;
        row = row + get_clamped(x0 + 2, y0 + j - 1) * wx.w;

        var wj: f32 = wy.w;
        if (j == 0) {
            wj = wy.x;
        } else if (j == 1) {
            wj = wy.y;
        } else if (j == 2) {
            wj = wy.z;
        }
        out = out + row * wj;
    }
    return out;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let w = f32(params.width);
    let h = f32(params.height);
    let u = (f32(gid.x) + 0.5) / w;
    let v = (f32(gid.y) + 0.5) / h;

    var du: f32 = 0.0;
    var dv: f32 = 0.0;

    for (var fi = 0u; fi < params.face_count; fi = fi + 1u) {
        let face = faces[fi];
        let fw = face.size_xy.x;
        let fh = face.size_xy.y;
        let cx = face.size_xy.z;
        let cy = face.size_xy.w;

        let ex = (u - cx) / (fw * 0.78);
        let ey = (v - cy) / (fh * 0.82);
        let env_r = sqrt(ex * ex + ey * ey);
        var bg_gate: f32 = 1.0;
        if (params.background_protect > 1e-4) {
            bg_gate = 1.0 - params.background_protect * smoothstep(0.78, 1.12, env_r);
        }
        if (bg_gate <= 1e-4) {
            continue;
        }

        var f_du: f32 = 0.0;
        var f_dv: f32 = 0.0;

        if (abs(params.jawline_slim) > 1e-4) {
            let rad_x = fw * 0.32;
            let rad_y = fh * 0.26;
            let dlx = (u - face.jaw_lr.x) / rad_x;
            let dly = (v - face.jaw_lr.y) / rad_y;
            f_du = f_du - params.jawline_slim * fw * 0.055 * exp(-0.5 * (dlx * dlx + dly * dly));

            let drx = (u - face.jaw_lr.z) / rad_x;
            let dry = (v - face.jaw_lr.w) / rad_y;
            f_du = f_du + params.jawline_slim * fw * 0.055 * exp(-0.5 * (drx * drx + dry * dry));
        }

        if (abs(params.cheekbone_reduce) > 1e-4) {
            let rad_x = fw * 0.28;
            let rad_y = fh * 0.22;
            let dlx = (u - face.cheek_lr.x) / rad_x;
            let dly = (v - face.cheek_lr.y) / rad_y;
            f_du = f_du - params.cheekbone_reduce * fw * 0.045 * exp(-0.5 * (dlx * dlx + dly * dly));

            let drx = (u - face.cheek_lr.z) / rad_x;
            let dry = (v - face.cheek_lr.w) / rad_y;
            f_du = f_du + params.cheekbone_reduce * fw * 0.045 * exp(-0.5 * (drx * drx + dry * dry));
        }

        if (abs(params.eye_enlarge) > 1e-4) {
            let rad = fw * 0.15;
            let inv_r2 = 1.0 / (rad * rad);

            let elx = u - face.eye_lr.x;
            let ely = v - face.eye_lr.y;
            let r2_l = (elx * elx + ely * ely) * inv_r2;
            if (r2_l < 3.0) {
                let s = params.eye_enlarge * 0.14 * exp(-0.5 * r2_l);
                f_du = f_du - elx * s;
                f_dv = f_dv - ely * s;
            }

            let erx = u - face.eye_lr.z;
            let ery = v - face.eye_lr.w;
            let r2_r = (erx * erx + ery * ery) * inv_r2;
            if (r2_r < 3.0) {
                let s = params.eye_enlarge * 0.14 * exp(-0.5 * r2_r);
                f_du = f_du - erx * s;
                f_dv = f_dv - ery * s;
            }
        }

        if (abs(params.nose_slim) > 1e-4) {
            let rad_x = fw * 0.11;
            let rad_y = fh * 0.12;
            let dlx = (u - face.nose_lr.x) / rad_x;
            let dly = (v - face.nose_lr.y) / rad_y;
            f_du = f_du - params.nose_slim * fw * 0.032 * exp(-0.5 * (dlx * dlx + dly * dly));

            let drx = (u - face.nose_lr.z) / rad_x;
            let dry = (v - face.nose_lr.w) / rad_y;
            f_du = f_du + params.nose_slim * fw * 0.032 * exp(-0.5 * (drx * drx + dry * dry));
        }

        du = du + f_du * bg_gate;
        dv = dv + f_dv * bg_gate;
    }

    let src_x = (u + du) * w - 0.5;
    let src_y = (v + dv) * h - 0.5;
    dst_pixels[gid.y * params.width + gid.x] = sample_bicubic(src_x, src_y);
}
