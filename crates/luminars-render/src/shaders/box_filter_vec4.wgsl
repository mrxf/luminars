// WGSL Compute Shader — Separable 1D Box Filter on packed `vec4<f32>` buffers.
//
// Used by the GPU Guided Image Filter to compute `(mean_I, mean_p, mean_II, mean_Ip)`
// and `(mean_a, mean_b, 0, 0)` in a single separable horizontal + vertical pass pair.

struct BoxUniforms {
    width: u32,
    height: u32,
    radius: u32,
    axis: u32, // 0 = horizontal, 1 = vertical
};

@group(0) @binding(0) var<uniform> params: BoxUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let r = i32(params.radius);
    let w = i32(params.width);
    let h = i32(params.height);
    let inv = 1.0 / f32(2 * r + 1);

    var acc = vec4<f32>(0.0);
    if (params.axis == 0u) {
        let row = gid.y * params.width;
        let cx = i32(gid.x);
        for (var dx = -r; dx <= r; dx = dx + 1) {
            let sx = u32(clamp(cx + dx, 0, w - 1));
            acc = acc + src_buf[row + sx];
        }
    } else {
        let cy = i32(gid.y);
        for (var dy = -r; dy <= r; dy = dy + 1) {
            let sy = u32(clamp(cy + dy, 0, h - 1));
            acc = acc + src_buf[sy * params.width + gid.x];
        }
    }

    dst_buf[gid.y * params.width + gid.x] = acc * inv;
}
