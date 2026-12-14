// WGSL Compute Shader — Stage 1: Linear-Light Color Grading, Skin-Targeted HSL & 3D LUT.
//
// Mathematically aligned with `luminars-render::cpu::apply_color_pipeline`.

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
    skin_hue_shift: f32,
    skin_saturation: f32,
    skin_luminance: f32,

    lut_strength: f32,
    lut_size: u32,
    has_skin_mask: u32,
    width: u32,

    height: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,

    lut_domain_min: vec4<f32>,
    lut_domain_max: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ColorUniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> skin_mask: array<f32>;
@group(0) @binding(3) var<storage, read> lut_table: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst_pixels: array<vec4<f32>>;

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

fn rgb_to_hsl(rgb: vec3<f32>) -> vec3<f32> {
    let mx = max(rgb.r, max(rgb.g, rgb.b));
    let mn = min(rgb.r, min(rgb.g, rgb.b));
    let delta = mx - mn;
    let l = 0.5 * (mx + mn);

    if (delta <= 1e-6) {
        return vec3<f32>(0.0, 0.0, l);
    }

    let s = delta / max(1.0 - abs(2.0 * l - 1.0), 1e-6);
    var h: f32 = 0.0;
    if (abs(mx - rgb.r) <= 1e-6) {
        let m = (rgb.g - rgb.b) / delta;
        h = 60.0 * (m - 6.0 * trunc(m / 6.0));
    } else if (abs(mx - rgb.g) <= 1e-6) {
        h = 60.0 * ((rgb.b - rgb.r) / delta + 2.0);
    } else {
        h = 60.0 * ((rgb.r - rgb.g) / delta + 4.0);
    }
    if (h < 0.0) {
        h = h + 360.0;
    }
    return vec3<f32>(h, clamp(s, 0.0, 1.0), clamp(l, 0.0, 1.0));
}

fn hsl_to_rgb(hsl: vec3<f32>) -> vec3<f32> {
    let h = hsl.x - 360.0 * floor(hsl.x / 360.0);
    let s = clamp(hsl.y, 0.0, 1.0);
    let l = clamp(hsl.z, 0.0, 1.0);

    let c = (1.0 - abs(2.0 * l - 1.0)) * s;
    let h60 = h / 60.0;
    let mod2 = h60 - 2.0 * trunc(h60 / 2.0);
    let x = c * (1.0 - abs(mod2 - 1.0));
    let m = l - 0.5 * c;

    var rgb1: vec3<f32>;
    if (h < 60.0) {
        rgb1 = vec3<f32>(c, x, 0.0);
    } else if (h < 120.0) {
        rgb1 = vec3<f32>(x, c, 0.0);
    } else if (h < 180.0) {
        rgb1 = vec3<f32>(0.0, c, x);
    } else if (h < 240.0) {
        rgb1 = vec3<f32>(0.0, x, c);
    } else if (h < 300.0) {
        rgb1 = vec3<f32>(x, 0.0, c);
    } else {
        rgb1 = vec3<f32>(c, 0.0, x);
    }

    return clamp(rgb1 + vec3<f32>(m), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn lut_at(r: u32, g: u32, b: u32, n: u32) -> vec3<f32> {
    return lut_table[(b * n + g) * n + r].rgb;
}

fn sample_lut_3d(rgb: vec3<f32>) -> vec3<f32> {
    let n = params.lut_size;
    let max_idx = f32(n - 1u);
    let span = max(params.lut_domain_max.rgb - params.lut_domain_min.rgb, vec3<f32>(1e-6));
    let coords = clamp((rgb - params.lut_domain_min.rgb) / span, vec3<f32>(0.0), vec3<f32>(1.0)) * max_idx;

    let r0 = min(u32(floor(coords.r)), n - 1u);
    let g0 = min(u32(floor(coords.g)), n - 1u);
    let b0 = min(u32(floor(coords.b)), n - 1u);
    let r1 = min(r0 + 1u, n - 1u);
    let g1 = min(g0 + 1u, n - 1u);
    let b1 = min(b0 + 1u, n - 1u);

    let fr = coords.r - f32(r0);
    let fg = coords.g - f32(g0);
    let fb = coords.b - f32(b0);

    let c00 = mix(lut_at(r0, g0, b0, n), lut_at(r1, g0, b0, n), fr);
    let c10 = mix(lut_at(r0, g1, b0, n), lut_at(r1, g1, b0, n), fr);
    let c01 = mix(lut_at(r0, g0, b1, n), lut_at(r1, g0, b1, n), fr);
    let c11 = mix(lut_at(r0, g1, b1, n), lut_at(r1, g1, b1, n), fr);

    let c0 = mix(c00, c10, fg);
    let c1 = mix(c01, c11, fg);
    return mix(c0, c1, fb);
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
    if (abs(params.highlights) > 1e-4 || abs(params.shadows) > 1e-4) {
        let shadow_w = pow(1.0 - clamp(y / 0.25, 0.0, 1.0), 2.0);
        let high_w = pow(clamp((y - 0.35) / 0.65, 0.0, 1.0), 2.0);
        let tone_ev = params.shadows * 0.9 * shadow_w + params.highlights * 0.8 * high_w;
        rgb = rgb * exp2(tone_ev);
    }

    // 3. Soft shoulder highlight protection
    rgb = vec3<f32>(soft_shoulder(rgb.r), soft_shoulder(rgb.g), soft_shoulder(rgb.b));

    // 4. Perceptual contrast
    var srgb = vec3<f32>(
        linear_to_srgb_channel(rgb.r),
        linear_to_srgb_channel(rgb.g),
        linear_to_srgb_channel(rgb.b),
    );
    if (abs(params.contrast) > 1e-4) {
        let k = 1.0 + params.contrast * 0.85;
        srgb = clamp((srgb - vec3<f32>(0.5)) * k + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    var sw: f32 = 0.0;
    if (params.has_skin_mask != 0u) {
        sw = skin_mask[idx];
    }

    // 5. Skin-protected Vibrance & Saturation
    if (abs(params.saturation) > 1e-4 || abs(params.vibrance) > 1e-4) {
        let l = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let max_c = max(srgb.r, max(srgb.g, srgb.b));
        let min_c = min(srgb.r, min(srgb.g, srgb.b));
        let sat = max_c - min_c;
        let vib_boost = params.vibrance * (1.0 - sat) * (1.0 - 0.65 * sw);
        let total_sat = clamp(1.0 + params.saturation + vib_boost, 0.0, 2.2);
        srgb = clamp(vec3<f32>(l) + (srgb - vec3<f32>(l)) * total_sat, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 6. Targeted skin-tone HSL
    if (sw > 1e-3 && (abs(params.skin_hue_shift) > 1e-4 || abs(params.skin_saturation) > 1e-4 || abs(params.skin_luminance) > 1e-4)) {
        var hsl = rgb_to_hsl(srgb);
        hsl.x = hsl.x + params.skin_hue_shift * sw;
        hsl.y = clamp(hsl.y * (1.0 + params.skin_saturation * 0.5 * sw), 0.0, 1.0);
        hsl.z = clamp(hsl.z + params.skin_luminance * 0.18 * sw, 0.0, 1.0);
        srgb = hsl_to_rgb(hsl);
    }

    // 7. Optional 3D LUT trilinear interpolation
    if (params.lut_size >= 2u && params.lut_strength > 1e-4) {
        let mapped = sample_lut_3d(srgb);
        srgb = mix(srgb, mapped, params.lut_strength);
    }

    dst_pixels[idx] = vec4<f32>(
        srgb_to_linear_channel(srgb.r),
        srgb_to_linear_channel(srgb.g),
        srgb_to_linear_channel(srgb.b),
        px.a,
    );
}
