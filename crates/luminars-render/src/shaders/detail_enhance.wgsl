// WGSL Compute Shader — Stage 1b: Presence & Detail (Denoise, Clarity, Texture, Sharpening).
//
// Operates on Guided-Filter base layers computed by `guided_filter.wgsl`, selected by `mode`:
// - mode 0: Luminance Denoise blend (`mix(src, base, param0)`)
// - mode 1: Color (Chroma) Denoise recombine from opponent `(R-Y, B-Y)` in `base_rgb.xy`
// - mode 2: Clarity (`param0 = clarity * 0.65`, midtone-weighted local contrast)
// - mode 3: Texture (`param0 = texture * 0.55`, fine-frequency micro-contrast)
// - mode 4: Edge-Masked Luminance Sharpening (`base_rgb.x = blur_y`, `param0 = amount * 1.4`, `param1 = masking`)

struct DetailUniforms {
    width: u32,
    height: u32,
    mode: u32,
    _pad0: u32,

    param0: f32,
    param1: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: DetailUniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> base_rgb: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst_pixels: array<vec4<f32>>;

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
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
    let p = src_pixels[idx];
    let b = base_rgb[idx];
    var out = p.rgb;

    if (params.mode == 0u) {
        // Luminance denoise
        out = mix(p.rgb, b.rgb, params.param0);
    } else if (params.mode == 1u) {
        // Opponent chroma denoise
        let y = dot(p.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let dr = (b.x - 0.5) * 2.0;
        let db = (b.y - 0.5) * 2.0;
        let nr = max(y + dr, 0.0);
        let nb = max(y + db, 0.0);
        let ng = max((y - 0.2126 * nr - 0.0722 * nb) / 0.7152, 0.0);
        out = mix(p.rgb, vec3<f32>(nr, ng, nb), params.param0);
    } else if (params.mode == 2u) {
        // Clarity (midtone-weighted)
        let y = dot(p.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let y_srgb = linear_to_srgb_channel(y);
        let mid_w = clamp(4.0 * y_srgb * (1.0 - y_srgb), 0.0, 1.0);
        let k = params.param0 * mid_w;
        let boosted = max(p.rgb + (p.rgb - b.rgb) * k, vec3<f32>(0.0));
        out = vec3<f32>(soft_shoulder(boosted.r), soft_shoulder(boosted.g), soft_shoulder(boosted.b));
    } else if (params.mode == 3u) {
        // Texture
        let boosted = max(p.rgb + (p.rgb - b.rgb) * params.param0, vec3<f32>(0.0));
        out = vec3<f32>(soft_shoulder(boosted.r), soft_shoulder(boosted.g), soft_shoulder(boosted.b));
    } else {
        // Edge-masked luminance sharpening (blur_y stored in b.x)
        let y = dot(p.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let edge = y - b.x;
        var edge_mask: f32 = 1.0;
        if (params.param1 > 1e-4) {
            edge_mask = smoothstep(params.param1 * 0.02, params.param1 * 0.08 + 0.005, abs(edge));
        }
        let y_sharp = max(y + edge * params.param0 * edge_mask, 0.0);
        var scale: f32 = 1.0;
        if (y > 1e-4) {
            scale = clamp(y_sharp / y, 0.5, 2.0);
        }
        let s = p.rgb * scale;
        out = vec3<f32>(soft_shoulder(s.r), soft_shoulder(s.g), soft_shoulder(s.b));
    }

    dst_pixels[idx] = vec4<f32>(out, p.a);
}
