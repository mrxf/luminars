// WGSL Compute Shader for Luminars Linear-Light Color Grading (Metal / Vulkan / DX12 via wgpu).

struct ColorUniforms {
    exposure_mult: f32,
    contrast: f32,
    highlights: f32,
    shadows: f32,
    wb_r: f32,
    wb_g: f32,
    wb_b: f32,
    saturation: f32,
    vibrance: f32,
    width: u32,
    height: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: ColorUniforms;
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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let px = src_pixels[idx];

    // 1. Exposure + White Balance in linear light
    var rgb = max(px.rgb * params.exposure_mult * vec3<f32>(params.wb_r, params.wb_g, params.wb_b), vec3<f32>(0.0));

    // 2. Smooth highlight / shadow shaping
    let y = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadow_w = pow(1.0 - clamp(y / 0.25, 0.0, 1.0), 2.0);
    let high_w = pow(clamp((y - 0.35) / 0.65, 0.0, 1.0), 2.0);
    let tone_ev = params.shadows * 0.9 * shadow_w + params.highlights * 0.8 * high_w;
    rgb = rgb * exp2(tone_ev);

    // 3. Soft shoulder highlight protection
    rgb = vec3<f32>(soft_shoulder(rgb.r), soft_shoulder(rgb.g), soft_shoulder(rgb.b));

    // 4. Perceptual contrast & saturation
    var srgb = vec3<f32>(
        linear_to_srgb_channel(rgb.r),
        linear_to_srgb_channel(rgb.g),
        linear_to_srgb_channel(rgb.b),
    );
    let k = 1.0 + params.contrast * 0.85;
    srgb = clamp((srgb - vec3<f32>(0.5)) * k + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));

    let l = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let max_c = max(srgb.r, max(srgb.g, srgb.b));
    let min_c = min(srgb.r, min(srgb.g, srgb.b));
    let sat = max_c - min_c;
    let total_sat = clamp(1.0 + params.saturation + params.vibrance * (1.0 - sat), 0.0, 2.2);
    srgb = clamp(vec3<f32>(l) + (srgb - vec3<f32>(l)) * total_sat, vec3<f32>(0.0), vec3<f32>(1.0));

    dst_pixels[idx] = vec4<f32>(
        srgb_to_linear_channel(srgb.r),
        srgb_to_linear_channel(srgb.g),
        srgb_to_linear_channel(srgb.b),
        px.a,
    );
}
