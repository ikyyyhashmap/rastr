// rastr custom WGSL shader — stage: camera
// Depth-buffer driven exponential fog on the linear-HDR accumulation buffer.
//
// Uniform params (16 floats):
//   params[0] = [fog_start, fog_end, density, falloff_power]
//   params[1] = [fog_r, fog_g, fog_b, 0]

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
    let base = textureLoad(t_color, px, 0);
    let depth_sample = textureLoad(t_depth, px, 0);
    // t_depth stores accumulated linear view-space depth in .r and weight in .g.
    let depth_sum = depth_sample.r;
    let depth_weight = depth_sample.g;
    let fog_start = uniforms.params[0].x;
    let fog_end = uniforms.params[0].y;
    let density = uniforms.params[0].z;
    let falloff = uniforms.params[0].w;
    let fog_color = uniforms.params[1].rgb;

    let linear_depth = select(
        0.0,
        clamp(depth_sum / max(depth_weight, 1.0e-6), 0.0, uniforms.far),
        depth_weight > 0.0,
    );
    let span = max(fog_end - fog_start, 1.0e-4);
    let norm = clamp((linear_depth - fog_start) / span, 0.0, 1.0);
    let shaped = pow(norm, max(falloff, 1.0e-4));
    let fog = clamp(1.0 - exp(-density * shaped), 0.0, 1.0);
    let out_rgb = mix(base.rgb, fog_color, fog);
    return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(65504.0)), base.a);
}
