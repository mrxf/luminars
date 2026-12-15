// WGSL Compute Shader — Stage 1: Full Lightroom Basic Tone, White Balance, 8-Band HSL,
// Skin-Targeted HSL, 3-Way Color Grading, 256-Entry Tone Curve LUT, and 3D `.cube` LUT.
//
// Mathematically aligned line-for-line with `luminars-render::cpu::apply_color_pipeline`.

struct ColorUniforms {
    exposure_mult: f32,
    brightness: f32,
    contrast: f32,
    highlights: f32,

    shadows: f32,
    whites: f32,
    blacks: f32,
    dehaze: f32,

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
    has_hsl: u32,

    has_grading: u32,
    has_curve: u32,
    width: u32,
    height: u32,

    grading_balance: f32,
    lut_skin_protect: f32,
    calib_shadow_tint: f32,
    has_calibration: u32,

    lut_domain_min: vec4<f32>,
    lut_domain_max: vec4<f32>,

    // 8 Lightroom HSL bands: (hue_deg, saturation, luminance, 0)
    hsl_bands: array<vec4<f32>, 8>,

    // 3-way Color Grading wheels: (hue_deg, saturation, luminance, 0)
    cg_shadows: vec4<f32>,
    cg_midtones: vec4<f32>,
    cg_highlights: vec4<f32>,

    // Camera Primary Calibration 3x3 matrix rows (neutral-preserving)
    calib_row0: vec4<f32>,
    calib_row1: vec4<f32>,
    calib_row2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ColorUniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> skin_mask: array<f32>;
@group(0) @binding(3) var<storage, read> lut_table: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> tone_curve: array<vec4<f32>>; // 256 entries: (master, r, g, b)
@group(0) @binding(5) var<storage, read_write> dst_pixels: array<vec4<f32>>;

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

fn apply_hsl_mixer(srgb: vec3<f32>) -> vec3<f32> {
    var hsl = rgb_to_hsl(srgb);
    let chroma_gate = smoothstep(0.02, 0.12, hsl.y);
    if (chroma_gate <= 1e-4) {
        return srgb;
    }

    let anchors = array<f32, 8>(0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 315.0);
    let h = hsl.x;
    var i0: u32 = 7u;
    var i1: u32 = 0u;
    var t: f32 = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let a = anchors[i];
        var b: f32 = 360.0;
        if (i < 7u) {
            b = anchors[i + 1u];
        }
        if (h >= a && h <= b) {
            i0 = i;
            i1 = (i + 1u) % 8u;
            t = (h - a) / (b - a);
            break;
        }
    }

    let w1 = 0.5 - 0.5 * cos(t * 3.14159265359);
    let w0 = 1.0 - w1;
    let b0 = params.hsl_bands[i0];
    let b1 = params.hsl_bands[i1];
    let dh = (b0.x * w0 + b1.x * w1) * chroma_gate;
    let ds = (b0.y * w0 + b1.y * w1) * chroma_gate;
    let dl = (b0.z * w0 + b1.z * w1) * chroma_gate;

    hsl.x = hsl.x + dh;
    hsl.y = clamp(hsl.y * (1.0 + ds * 0.75), 0.0, 1.0);
    let luma_bell = 1.0 - abs(2.0 * hsl.z - 1.0);
    hsl.z = clamp(hsl.z + dl * 0.22 * luma_bell, 0.0, 1.0);
    return hsl_to_rgb(hsl);
}

fn apply_wheel(rgb: vec3<f32>, wheel: vec4<f32>, w: f32) -> vec3<f32> {
    if (w <= 1e-4 || (abs(wheel.y) < 1e-4 && abs(wheel.z) < 1e-4)) {
        return rgb;
    }
    let tint = hsl_to_rgb(vec3<f32>(wheel.x, 1.0, 0.5)) - vec3<f32>(0.5);
    return clamp(rgb + tint * (wheel.y * 0.35 * w) + vec3<f32>(wheel.z * 0.15 * w), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_color_grading(srgb: vec3<f32>) -> vec3<f32> {
    let y_p = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let pivot = clamp(0.5 - params.grading_balance * 0.25, 0.15, 0.85);
    let w_sh = pow(clamp(1.0 - y_p / pivot, 0.0, 1.0), 1.5);
    let w_hi = pow(clamp((y_p - pivot) / (1.0 - pivot), 0.0, 1.0), 1.5);
    let w_mid = max(1.0 - w_sh - w_hi, 0.0);

    var out = apply_wheel(srgb, params.cg_shadows, w_sh);
    out = apply_wheel(out, params.cg_midtones, w_mid);
    out = apply_wheel(out, params.cg_highlights, w_hi);
    return out;
}

fn sample_curve_lane(x: f32, lane: u32) -> f32 {
    let pos = clamp(x, 0.0, 1.0) * 255.0;
    let i0 = min(u32(floor(pos)), 255u);
    let i1 = min(i0 + 1u, 255u);
    let f = pos - f32(i0);
    let a = tone_curve[i0];
    let b = tone_curve[i1];
    if (lane == 0u) {
        return mix(a.x, b.x, f);
    } else if (lane == 1u) {
        return mix(a.y, b.y, f);
    } else if (lane == 2u) {
        return mix(a.z, b.z, f);
    }
    return mix(a.w, b.w, f);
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

    // 1b. Camera Primary Calibration (3x3 neutral-preserving matrix + shadow tint)
    if (params.has_calibration != 0u) {
        rgb = max(
            vec3<f32>(
                dot(params.calib_row0.rgb, rgb),
                dot(params.calib_row1.rgb, rgb),
                dot(params.calib_row2.rgb, rgb),
            ),
            vec3<f32>(0.0),
        );
        if (abs(params.calib_shadow_tint) > 1e-4) {
            let y_cal = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let sw_t = pow(1.0 - clamp(y_cal / 0.30, 0.0, 1.0), 2.0);
            rgb = max(
                vec3<f32>(
                    rgb.r * (1.0 + params.calib_shadow_tint * 0.07 * sw_t),
                    rgb.g * (1.0 - params.calib_shadow_tint * 0.14 * sw_t),
                    rgb.b * (1.0 + params.calib_shadow_tint * 0.07 * sw_t),
                ),
                vec3<f32>(0.0),
            );
        }
    }

    // 2. Smooth Highlights / Shadows / Whites / Blacks
    if (abs(params.highlights) > 1e-4 || abs(params.shadows) > 1e-4 || abs(params.whites) > 1e-4 || abs(params.blacks) > 1e-4) {
        let y = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let shadow_w = pow(1.0 - clamp(y / 0.28, 0.0, 1.0), 2.0);
        let high_w = smoothstep(0.24, 1.05, y);
        let black_w = pow(1.0 - clamp(y / 0.14, 0.0, 1.0), 2.0);
        let white_w = pow(clamp((y - 0.65) / 0.35, 0.0, 1.0), 2.0);

        let tone_ev = params.shadows * 1.25 * shadow_w
            + params.highlights * 1.45 * high_w
            + params.blacks * 0.7 * black_w
            + params.whites * 0.65 * white_w;
        rgb = rgb * exp2(tone_ev);

        if (abs(params.blacks) > 1e-4) {
            var lift = params.blacks * 0.025 * black_w;
            if (params.blacks > 0.0) {
                lift = params.blacks * 0.03 * black_w;
            }
            rgb = max(rgb + vec3<f32>(lift), vec3<f32>(0.0));
        }
    }

    // 3. Atmospheric Dehaze
    if (abs(params.dehaze) > 1e-4) {
        let min_c = min(rgb.r, min(rgb.g, rgb.b));
        let veil = min(min_c, 0.35) * params.dehaze * 0.45;
        let gain = 1.0 + params.dehaze * 0.28;
        rgb = max((rgb - vec3<f32>(veil)) * gain, vec3<f32>(0.0));
    }

    // 4. Soft shoulder highlight protection
    rgb = vec3<f32>(soft_shoulder(rgb.r), soft_shoulder(rgb.g), soft_shoulder(rgb.b));

    // 5. Perceptual Brightness (midtone gamma) & Contrast
    var srgb = vec3<f32>(
        linear_to_srgb_channel(rgb.r),
        linear_to_srgb_channel(rgb.g),
        linear_to_srgb_channel(rgb.b),
    );

    if (abs(params.brightness) > 1e-4) {
        let gamma = exp2(-params.brightness * 0.85);
        srgb = pow(clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(gamma));
    }

    if (abs(params.contrast) > 1e-4) {
        let k = 1.0 + params.contrast * 0.85;
        srgb = clamp((srgb - vec3<f32>(0.5)) * k + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    var sw: f32 = 0.0;
    if (params.has_skin_mask != 0u) {
        sw = skin_mask[idx];
    }

    // 6. Skin-protected Vibrance & Saturation (+ dehaze chroma restoration)
    let eff_sat = params.saturation + params.dehaze * 0.18;
    if (abs(eff_sat) > 1e-4 || abs(params.vibrance) > 1e-4) {
        let l = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let max_c = max(srgb.r, max(srgb.g, srgb.b));
        let min_c = min(srgb.r, min(srgb.g, srgb.b));
        let sat = max_c - min_c;
        let vib_boost = params.vibrance * (1.0 - sat) * (1.0 - 0.65 * sw);
        let total_sat = clamp(1.0 + eff_sat + vib_boost, 0.0, 2.2);
        srgb = clamp(vec3<f32>(l) + (srgb - vec3<f32>(l)) * total_sat, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 7. 8-Band HSL Color Mixer
    if (params.has_hsl != 0u) {
        srgb = apply_hsl_mixer(srgb);
    }

    // 8. Targeted skin-tone HSL
    if (sw > 1e-3 && (abs(params.skin_hue_shift) > 1e-4 || abs(params.skin_saturation) > 1e-4 || abs(params.skin_luminance) > 1e-4)) {
        var hsl = rgb_to_hsl(srgb);
        hsl.x = hsl.x + params.skin_hue_shift * sw;
        hsl.y = clamp(hsl.y * (1.0 + params.skin_saturation * 0.5 * sw), 0.0, 1.0);
        var lum_gate: f32 = 1.0;
        if (params.skin_luminance > 0.0) {
            lum_gate = smoothstep(0.06, 0.32, hsl.z) * (1.0 - smoothstep(0.64, 0.86, hsl.z));
        }
        hsl.z = clamp(hsl.z + params.skin_luminance * 0.22 * sw * lum_gate, 0.0, 1.0);
        srgb = hsl_to_rgb(hsl);
    }

    // 9. 3-Way Color Grading
    if (params.has_grading != 0u) {
        srgb = apply_color_grading(srgb);
    }

    // 10. 256-Entry Baked Tone Curve
    if (params.has_curve != 0u) {
        let mr = sample_curve_lane(srgb.r, 0u);
        let mg = sample_curve_lane(srgb.g, 0u);
        let mb = sample_curve_lane(srgb.b, 0u);
        srgb = vec3<f32>(
            sample_curve_lane(mr, 1u),
            sample_curve_lane(mg, 2u),
            sample_curve_lane(mb, 3u),
        );
    }

    // 11. Optional 3D LUT trilinear interpolation (with optional skin chroma protection)
    if (params.lut_size >= 2u && params.lut_strength > 1e-4) {
        let mapped = sample_lut_3d(srgb);
        let prot = clamp(sw * params.lut_skin_protect, 0.0, 1.0);
        if (prot > 1e-4) {
            let base_l = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let map_l = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
            let t_luma = params.lut_strength * (1.0 - 0.35 * prot);
            let t_chroma = params.lut_strength * (1.0 - 0.85 * prot);
            let target_l = mix(base_l, map_l, t_luma);
            let base_c = srgb - vec3<f32>(base_l);
            let map_c = mapped - vec3<f32>(map_l);
            srgb = clamp(vec3<f32>(target_l) + mix(base_c, map_c, t_chroma), vec3<f32>(0.0), vec3<f32>(1.0));
        } else {
            srgb = mix(srgb, mapped, params.lut_strength);
        }
    }

    dst_pixels[idx] = vec4<f32>(
        srgb_to_linear_channel(srgb.r),
        srgb_to_linear_channel(srgb.g),
        srgb_to_linear_channel(srgb.b),
        px.a,
    );
}
