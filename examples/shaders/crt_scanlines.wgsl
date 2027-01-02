// rastr custom WGSL shader — stage: camera
// CRT scanlines + vignette + lateral chroma shift operating on the linear-HDR
// accumulation buffer with depth/velocity G-buffer inputs available.
//
// Uniform params (16 floats):
//   params[0] = [scan_strength, line_density, vignette, chroma_px]
//   params[1] = [roll_speed, 0, 0, 0]

struct CameraUniforms {
    resolution: vec2<f32>,
    frame_index: u32,
    fps: f32,
    cam_pos: vec3<f32>,
    fov_deg: f32,
    near: f32,
    far: f32,
    params: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> uniforms: CameraUniforms;
@group(0) @binding(1) var t_color: texture_2d<f32>;
@group(0) @binding(2) var t_depth: texture_2d<f32>;
@group(0) @binding(3) var t_velocity: texture_2d<f32>;
@group(0) @binding(4) var s_input: sampler;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(uniforms.resolution);
    let px = clamp(vec2<i32>(floor(pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let uv = pos.xy / max(uniforms.resolution, vec2<f32>(1.0, 1.0));
    let scan_strength = uniforms.params[0].x;
    let line_density = uniforms.params[0].y;
    let vignette_strength = uniforms.params[0].z;
    let chroma_px = uniforms.params[0].w;
    let roll_speed = uniforms.params[1].x;

    let r_px = clamp(
        px + vec2<i32>(i32(round(chroma_px)), 0),
        vec2<i32>(0),
        dims - vec2<i32>(1),
    );
    let b_px = clamp(
        px - vec2<i32>(i32(round(chroma_px)), 0),
        vec2<i32>(0),
        dims - vec2<i32>(1),
    );
    let base = textureLoad(t_color, px, 0);
    let r_sample = textureLoad(t_color, r_px, 0);
    let b_sample = textureLoad(t_color, b_px, 0);

    let roll = uv.y * uniforms.resolution.y * line_density;
    let phase = roll + f32(uniforms.frame_index) * roll_speed;
    let scan = 0.5 + 0.5 * cos(phase * 2.0 * 3.141592653589793);
    let scan_mul = 1.0 - scan_strength * (1.0 - scan);
    let d = uv - vec2<f32>(0.5, 0.5);
    let vig = clamp(1.0 - vignette_strength * dot(d, d) * 1.8, 0.0, 1.0);

    var color = vec3<f32>(r_sample.r, base.g, b_sample.b) * scan_mul * vig;
    color = clamp(color, vec3<f32>(0.0), vec3<f32>(65504.0));
    return vec4<f32>(color, base.a);
}
