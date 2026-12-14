// WGSL Compute Shader — Stage 2 & 2b: Edge-Preserving Frequency Separation, Blemish
// Attenuation, Semantic Eye Brightening & Teeth Whitening.
//
// Uses packed `vec4<f32>` buffers (`low_rgb`, `even_rgb`, `masks = vec4(skin, blemish, eye, teeth)`)
// so the entire stage requires only 5 storage bindings (WebGPU standard-limit friendly).

struct RetouchUniforms {
    width: u32,
    height: u32,
    skin_evenness: f32,
    texture_preserve: f32,

    blemish_enabled: u32,
    blemish_threshold: f32,
    blemish_strength: f32,
    eye_brighten: f32,

    teeth_whiten: f32,
    has_skin_mask: u32,
    has_blemish_mask: u32,
    has_eye_mask: u32,

    has_teeth_mask: u32,
    fs_enabled: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: RetouchUniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> low_rgb: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> even_rgb: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> masks: array<vec4<f32>>; // (skin, blemish, eye, teeth)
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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let orig = src_pixels[idx];
    let m = masks[idx];
    var rgb = orig.rgb;

    // Stage 2: Frequency Separation + Blemish Suppression
    if (params.fs_enabled != 0u && params.has_skin_mask != 0u) {
        let sw = m.x;
        if (sw > 1e-4) {
            let low = low_rgb[idx].rgb;
            let even = even_rgb[idx].rgb;
            let hi = rgb - low;
            let base = mix(low, even, params.skin_evenness);

            var detail_scale = params.texture_preserve;
            if (params.blemish_enabled != 0u && params.has_blemish_mask != 0u) {
                let b_score = m.y;
                if (b_score > params.blemish_threshold) {
                    let norm = clamp(
                        (b_score - params.blemish_threshold) / max(1.0 - params.blemish_threshold, 1e-4),
                        0.0,
                        1.0
                    );
                    detail_scale = detail_scale * (1.0 - norm * params.blemish_strength);
                }
            }

            let ret = max(base + hi * detail_scale, vec3<f32>(0.0));
            rgb = mix(rgb, ret, sw);
        }
    }

    // Stage 2b: Semantic Eye Brightening
    if (params.eye_brighten > 1e-4 && params.has_eye_mask != 0u) {
        let ew = m.z;
        if (ew > 1e-3) {
            let y = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let sclera_gate = smoothstep(0.06, 0.28, y);
            let w = ew * sclera_gate * params.eye_brighten;
            let gain = 1.0 + 0.35 * w;
            let lifted = rgb * gain;
            let neutral = dot(lifted, vec3<f32>(0.2126, 0.7152, 0.0722));
            let desat = 0.25 * w;
            let mixed = mix(lifted, vec3<f32>(neutral), desat);
            rgb = vec3<f32>(soft_shoulder(mixed.r), soft_shoulder(mixed.g), soft_shoulder(mixed.b));
        }
    }

    // Stage 2b: Semantic Teeth Whitening
    if (params.teeth_whiten > 1e-4 && params.has_teeth_mask != 0u) {
        let tw = m.w;
        if (tw > 1e-3) {
            let y = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let tooth_gate = smoothstep(0.08, 0.30, y);
            let w = tw * tooth_gate * params.teeth_whiten;
            var hsl = rgb_to_hsl(vec3<f32>(
                linear_to_srgb_channel(rgb.r),
                linear_to_srgb_channel(rgb.g),
                linear_to_srgb_channel(rgb.b),
            ));
            var yellow_w: f32 = 0.4;
            if (hsl.x >= 15.0 && hsl.x <= 80.0) {
                yellow_w = 1.0;
            }
            hsl.y = clamp(hsl.y * (1.0 - 0.65 * w * yellow_w), 0.0, 1.0);
            hsl.z = clamp(hsl.z + 0.12 * w, 0.0, 1.0);
            let srgb = hsl_to_rgb(hsl);
            rgb = vec3<f32>(
                srgb_to_linear_channel(srgb.r),
                srgb_to_linear_channel(srgb.g),
                srgb_to_linear_channel(srgb.b),
            );
        }
    }

    dst_pixels[idx] = vec4<f32>(rgb, orig.a);
}
