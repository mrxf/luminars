// WGSL Compute Shaders — GPU Guided Image Filter (He et al.) & Packed Channel I/O.
//
// Entry points:
// - `extract_channel`: extract luma (0), R (1), G (2), or B (3) from `rgba_or_stats` -> `out_f32`
// - `prep_stats`:      pack `vec4(I, p, I*I, I*p)` from `guide_i` & `input_p` -> `out_vec4`
// - `solve_ab`:        compute `vec4(a, b, 0, 0)` from boxed `rgba_or_stats` -> `out_vec4`
// - `apply_q_f32`:     write `q = mean_a * I + mean_b` (clamped `[0,1]` if `mode != 0`) -> `out_f32`
// - `apply_q_lane`:    write `q` directly into lane `mode & 3` of `out_vec4` (clamped if `(mode & 4) != 0`)

struct GuidedUniforms {
    width: u32,
    height: u32,
    eps: f32,
    mode: u32,
};

@group(0) @binding(0) var<uniform> params: GuidedUniforms;
@group(0) @binding(1) var<storage, read> rgba_or_stats: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> guide_i: array<f32>;
@group(0) @binding(3) var<storage, read> input_p: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_vec4: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_f32: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn extract_channel(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let px = rgba_or_stats[idx];
    var v: f32;
    if (params.mode == 0u) {
        v = dot(px.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    } else if (params.mode == 1u) {
        v = px.r;
    } else if (params.mode == 2u) {
        v = px.g;
    } else if (params.mode == 3u) {
        v = px.b;
    } else if (params.mode == 4u) {
        let y = dot(px.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        v = (px.r - y) * 0.5 + 0.5;
    } else {
        let y = dot(px.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        v = (px.b - y) * 0.5 + 0.5;
    }
    out_f32[idx] = v;
}

@compute @workgroup_size(16, 16, 1)
fn prep_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let i_val = guide_i[idx];
    let p_val = input_p[idx];
    out_vec4[idx] = vec4<f32>(i_val, p_val, i_val * i_val, i_val * p_val);
}

@compute @workgroup_size(16, 16, 1)
fn solve_ab(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let m = rgba_or_stats[idx];
    let var_i = max(m.z - m.x * m.x, 0.0);
    let cov_ip = m.w - m.x * m.y;
    let a = cov_ip / (var_i + params.eps);
    let b = m.y - a * m.x;
    out_vec4[idx] = vec4<f32>(a, b, 0.0, 0.0);
}

@compute @workgroup_size(16, 16, 1)
fn apply_q_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let ab = rgba_or_stats[idx];
    var q = ab.x * guide_i[idx] + ab.y;
    if (params.mode != 0u) {
        q = clamp(q, 0.0, 1.0);
    }
    out_f32[idx] = q;
}

@compute @workgroup_size(16, 16, 1)
fn apply_q_lane(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let ab = rgba_or_stats[idx];
    var q = ab.x * guide_i[idx] + ab.y;
    if ((params.mode & 4u) != 0u) {
        q = clamp(q, 0.0, 1.0);
    }
    let lane = params.mode & 3u;
    var cur = out_vec4[idx];
    if (lane == 0u) {
        cur.x = q;
    } else if (lane == 1u) {
        cur.y = q;
    } else if (lane == 2u) {
        cur.z = q;
    } else {
        cur.w = q;
    }
    out_vec4[idx] = cur;
}
