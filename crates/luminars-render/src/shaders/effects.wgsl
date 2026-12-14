// WGSL Compute Shader — Stage 5: Post-Crop Vignette & Deterministic Photographic Film Grain.
//
// Uses bit-exact PCG32 integer hashing matching `luminars-render::curve::pcg_hash`.

struct EffectsUniforms {
    width: u32,
    height: u32,
    vig_active: u32,
    grain_active: u32,

    vig_amount: f32,
    vig_midpoint: f32,
    vig_feather: f32,
    vig_roundness: f32,

    grain_amount: f32,
    grain_size: f32,
    grain_roughness: f32,
    _pad0: f32,
};

@group(0) @binding(0) var<uniform> params: EffectsUniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_pixels: array<vec4<f32>>;

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn soft_shoulder(x: f32) -> f32 {
    if (x <= 0.85) {
        return max(x, 0.0);
    }
    let d = x - 0.85;
    return 0.85 + 0.15 * (d / (d + 0.15));
}

fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let shift = (state >> 28u) + 4u;
    let word = ((state >> shift) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash_to_signed_f32(h: u32) -> f32 {
    return (f32(h & 0x00ffffffu) / 16777215.0) * 2.0 - 1.0;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    var px = src_pixels[idx];
    var rgb = px.rgb;

    if (params.vig_active != 0u) {
        let wf = f32(params.width);
        let hf = f32(params.height);
        let aspect = wf / hf;
        let nx = ((f32(gid.x) + 0.5) / wf) * 2.0 - 1.0;
        let ny = ((f32(gid.y) + 0.5) / hf) * 2.0 - 1.0;

        var circ_scale_x: f32 = 1.0;
        var circ_scale_y: f32 = 1.0;
        if (aspect >= 1.0) {
            circ_scale_x = aspect;
        } else {
            circ_scale_y = 1.0 / aspect;
        }
        let round_t = clamp(params.vig_roundness * 0.5 + 0.5, 0.0, 1.0);
        let sx = 1.0 + (circ_scale_x - 1.0) * round_t;
        let sy = 1.0 + (circ_scale_y - 1.0) * round_t;

        let dist = sqrt((nx * sx) * (nx * sx) + (ny * sy) * (ny * sy)) / 1.4142135;
        let edge0 = clamp(params.vig_midpoint * 0.85, 0.0, 0.95);
        let edge1 = min(edge0 + params.vig_feather * 0.75 + 0.05, 1.5);
        let v_mask = smoothstep(edge0, edge1, dist);
        let gain = exp2(params.vig_amount * 1.8 * v_mask);
        let scaled = rgb * gain;
        rgb = vec3<f32>(soft_shoulder(scaled.r), soft_shoulder(scaled.g), soft_shoulder(scaled.b));
    }

    if (params.grain_active != 0u) {
        let gx = u32(floor(f32(gid.x) / params.grain_size));
        let gy = u32(floor(f32(gid.y) / params.grain_size));
        let coarse = hash_to_signed_f32(pcg_hash(gx ^ pcg_hash(gy + 0x9e3779b9u)));
        let fine = hash_to_signed_f32(pcg_hash(gid.x ^ pcg_hash(gid.y + 0x85ebca6bu)));
        let noise = coarse * (1.0 - 0.5 * params.grain_roughness) + fine * (0.5 * params.grain_roughness);

        let y_srgb = linear_to_srgb_channel(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
        let mid_w = clamp(4.0 * y_srgb * (1.0 - y_srgb), 0.15, 1.0);
        let delta = noise * params.grain_amount * 0.10 * mid_w;

        let sr = clamp(linear_to_srgb_channel(rgb.r) + delta, 0.0, 1.0);
        let sg = clamp(linear_to_srgb_channel(rgb.g) + delta, 0.0, 1.0);
        let sb = clamp(linear_to_srgb_channel(rgb.b) + delta, 0.0, 1.0);
        rgb = vec3<f32>(
            srgb_to_linear_channel(sr),
            srgb_to_linear_channel(sg),
            srgb_to_linear_channel(sb),
        );
    }

    dst_pixels[idx] = vec4<f32>(rgb, px.a);
}
