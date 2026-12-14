// WGSL Compute Shader — Stage 4: Geometry & Framing (Rotate 90, Flip, Straighten w/ Auto-Crop, Crop).
//
// Uses 16-tap Catmull-Rom bicubic interpolation matching `cpu.rs::apply_geometry`.

struct GeometryUniforms {
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,

    crop_x: f32,
    crop_y: f32,
    crop_w: f32,
    crop_h: f32,

    cos_theta: f32,
    sin_theta: f32,
    inv_zoom: f32,
    aspect: f32,

    rot_quadrants: u32,
    flip_h: u32,
    flip_v: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: GeometryUniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_pixels: array<vec4<f32>>;

fn get_clamped(x: i32, y: i32) -> vec4<f32> {
    let cx = u32(clamp(x, 0, i32(params.src_w) - 1));
    let cy = u32(clamp(y, 0, i32(params.src_h) - 1));
    return src_pixels[cy * params.src_w + cx];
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
    if (gid.x >= params.out_w || gid.y >= params.out_h) {
        return;
    }

    let u_out = (f32(gid.x) + 0.5) / f32(params.out_w);
    let v_out = (f32(gid.y) + 0.5) / f32(params.out_h);
    let u_crop = params.crop_x + u_out * params.crop_w;
    let v_crop = params.crop_y + v_out * params.crop_h;

    let dx = (u_crop - 0.5) * params.inv_zoom * params.aspect;
    let dy = (v_crop - 0.5) * params.inv_zoom;
    let rx = dx * params.cos_theta + dy * params.sin_theta;
    let ry = -dx * params.sin_theta + dy * params.cos_theta;
    var u_rot = rx / params.aspect + 0.5;
    var v_rot = ry + 0.5;

    if (params.flip_h != 0u) {
        u_rot = 1.0 - u_rot;
    }
    if (params.flip_v != 0u) {
        v_rot = 1.0 - v_rot;
    }

    var u_src = u_rot;
    var v_src = v_rot;
    if (params.rot_quadrants == 1u) {
        u_src = v_rot;
        v_src = 1.0 - u_rot;
    } else if (params.rot_quadrants == 2u) {
        u_src = 1.0 - u_rot;
        v_src = 1.0 - v_rot;
    } else if (params.rot_quadrants == 3u) {
        u_src = 1.0 - v_rot;
        v_src = u_rot;
    }

    let sx = u_src * f32(params.src_w) - 0.5;
    let sy = v_src * f32(params.src_h) - 0.5;
    let px = sample_bicubic(sx, sy);
    dst_pixels[gid.y * params.out_w + gid.x] = vec4<f32>(max(px.rgb, vec3<f32>(0.0)), px.a);
}
