// WGSL Compute Shader — Stage 2 & 2b: Edge-Preserving Frequency Separation, Creamy/Dewy Skin Finish,
// Semantic Eye Brightening & Teeth Whitening.
//
// Uses packed `vec4<f32>` buffers (`low_rgb`, `even_rgb`, `masks = vec4(skin, skin_lit, eye, teeth)`)
// so the entire stage requires only 5 storage bindings (WebGPU standard-limit friendly).

struct RetouchUniforms {
    width: u32,
    height: u32,
    skin_evenness: f32,
    texture_preserve: f32,

    eye_brighten: f32,
    teeth_whiten: f32,
    has_skin_mask: u32,
    has_eye_mask: u32,

    has_teeth_mask: u32,
    fs_enabled: u32,
    mid_tone_smooth: f32,
    creamy_glow: f32,

    dewy_luster: f32,
    skin_finish_enabled: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: RetouchUniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> low_rgb: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> even_rgb: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> masks: array<vec4<f32>>; // (skin, skin_lit, eye, teeth)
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

    // Stage 2: Frequency Separation & Creamy/Dewy Skin Finish
    if ((params.fs_enabled != 0u || params.skin_finish_enabled != 0u) && params.has_skin_mask != 0u) {
        let sw = m.x;
        let sw_lit = m.y;
        if (sw > 1e-4 || sw_lit > 1e-4) {
            let low = low_rgb[idx].rgb;
            let even = even_rgb[idx].rgb;
            let weights = vec3<f32>(0.2126, 0.7152, 0.0722);
            let y0 = dot(rgb, weights);
            let low_y = dot(low, weights);
            let even_y = dot(even, weights);
            let edge = abs(y0 - low_y) / (y0 + low_y + 0.01);
            let edge_protect = 1.0 - smoothstep(0.08, 0.32, edge);

            // 2a: Chroma and bounded fine-detail frequency separation
            if (params.fs_enabled != 0u && sw > 1e-4) {
                let blend = sw * params.skin_evenness * edge_protect;
                let dy = clamp((low_y - y0) * (1.0 - params.texture_preserve), -0.06 * y0, 0.06 * y0);
                let fine = (low - vec3<f32>(low_y)) - (rgb - vec3<f32>(y0));
                let coarse = (even - vec3<f32>(even_y)) - (low - vec3<f32>(low_y));
                let chroma = fine * (1.0 - params.texture_preserve) + coarse;
                rgb = clamp(rgb + blend * (chroma + vec3<f32>(dy)), vec3<f32>(0.0), vec3<f32>(1.0));
            }

            // 2b: Mid-frequency shading softening (dewy/hydrated skin smoothing)
            if (params.mid_tone_smooth > 1e-4 && sw > 1e-4) {
                let mid_edge = abs(low_y - even_y) / (low_y + even_y + 0.02);
                let struct_protect = edge_protect * (1.0 - smoothstep(0.14, 0.42, mid_edge));
                let mid_blend = sw * params.mid_tone_smooth * struct_protect;
                if (mid_blend > 1e-5) {
                    let y_cur = dot(rgb, weights);
                    let mid_dy = clamp(even_y - low_y, -0.18 * y_cur, 0.24 * y_cur);
                    let luma_scale = (y_cur + mid_blend * mid_dy) / max(y_cur, 1e-4);
                    rgb = clamp(rgb * luma_scale, vec3<f32>(0.0), vec3<f32>(1.0));
                    let chroma_blend = mid_blend * 0.45;
                    let sy = dot(rgb, weights);
                    let target_c = even - vec3<f32>(even_y);
                    let cur_c = rgb - vec3<f32>(sy);
                    rgb = clamp(rgb + chroma_blend * (target_c - cur_c), vec3<f32>(0.0), vec3<f32>(1.0));
                }
            }

            // 2c: Creamy subsurface-like velvet glow (skin-confined soft-focus diffusion)
            if (params.creamy_glow > 1e-4 && sw > 1e-4) {
                let glow_w = sw * params.creamy_glow * (0.45 + 0.55 * edge_protect);
                if (glow_w > 1e-5) {
                    let s_cur = vec3<f32>(
                        linear_to_srgb_channel(rgb.r),
                        linear_to_srgb_channel(rgb.g),
                        linear_to_srgb_channel(rgb.b),
                    );
                    let s_even = vec3<f32>(
                        linear_to_srgb_channel(even.r),
                        linear_to_srgb_channel(even.g),
                        linear_to_srgb_channel(even.b),
                    );
                    let screen_c = vec3<f32>(1.0) - (vec3<f32>(1.0) - s_cur) * (vec3<f32>(1.0) - s_even * 0.68);
                    let veil_c = s_cur + 0.28 * (s_even - s_cur);
                    let creamy_srgb = veil_c + 0.55 * (screen_c - veil_c);
                    let mixed_srgb = s_cur + glow_w * (creamy_srgb - s_cur);
                    rgb = vec3<f32>(
                        soft_shoulder(srgb_to_linear_channel(mixed_srgb.r)),
                        soft_shoulder(srgb_to_linear_channel(mixed_srgb.g)),
                        soft_shoulder(srgb_to_linear_channel(mixed_srgb.b)),
                    );
                }
            }

            // 2d: Dewy specular luster (+1) or matte-velvet anti-shine (-1) on lit skin planes
            if (abs(params.dewy_luster) > 1e-4 && sw_lit > 1e-4) {
                let y_cur = dot(rgb, weights);
                let rel_y = y_cur / max(even_y, 0.02);
                if (params.dewy_luster > 0.0) {
                    let spec_gate = smoothstep(0.98, 1.28, rel_y)
                        * smoothstep(0.06, 0.18, y_cur)
                        * (1.0 - smoothstep(0.82, 0.98, y_cur));
                    let broad_sheen = smoothstep(0.20, 0.55, linear_to_srgb_channel(even_y))
                        * smoothstep(0.92, 1.12, rel_y);
                    let dewy_w = sw_lit * params.dewy_luster * (0.65 * spec_gate + 0.35 * broad_sheen);
                    if (dewy_w > 1e-5) {
                        let gain = 1.0 + 0.42 * dewy_w;
                        let lifted = rgb * gain;
                        let neutral = dot(lifted, weights);
                        let desat = 0.18 * dewy_w;
                        let mixed = mix(lifted, vec3<f32>(neutral), desat);
                        rgb = vec3<f32>(
                            soft_shoulder(mixed.r),
                            soft_shoulder(mixed.g),
                            soft_shoulder(mixed.b),
                        );
                    }
                } else {
                    let matte = -params.dewy_luster;
                    let local_peak = smoothstep(1.06, 1.38, rel_y) * smoothstep(0.18, 0.45, y_cur);
                    let broad_glare = smoothstep(0.35, 0.72, y_cur);
                    let peak_w = sw_lit * matte * local_peak;
                    let glare_w = sw_lit * matte * broad_glare;
                    if (peak_w > 1e-5) {
                        let blend = 0.72 * peak_w;
                        let matte_target = min(rgb, even * 1.08);
                        rgb = clamp(rgb + blend * (matte_target - rgb), vec3<f32>(0.0), vec3<f32>(1.0));
                    }
                    if (glare_w > 1e-5) {
                        let atten = 1.0 - 0.26 * glare_w;
                        let y_mid = dot(rgb, weights);
                        let chroma_boost = 1.0 + 0.16 * glare_w;
                        let ch = rgb - vec3<f32>(y_mid);
                        rgb = clamp((vec3<f32>(y_mid) + ch * chroma_boost) * atten, vec3<f32>(0.0), vec3<f32>(1.0));
                    }
                }
            }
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
