// rastr custom WGSL shader — stage: scene_3d (Wave C ender particles)
// Depth-tested instanced 3D glowing purple ender particle shading (460 instances). The backend supplies
// the instanced camera-facing billboard vertex stage (deterministic hash of
// instance index + op seed + t = frame_index/fps) and the shared 3D camera
// view_proj, Depth32Float Z-buffer, lighting state, and shadow map.
//
// Fragment inputs:
//   @location(0) uv         billboard local coordinates in [-1, 1]
//   @location(1) world_pos  particle center in world space
//   @location(2) view_z     linear camera-space depth
//   @location(3) seed       deterministic per-particle random in [0, 1]
//
// Uniform params (16 floats):
//   params[0] = [color_a_r, color_a_g, color_a_b, intensity]
//   params[1] = [color_b_r, color_b_g, color_b_b, edge_softness]
//   params[2] = [ring_strength, core_falloff, shadow_dim, 0]

struct Scene3DUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    resolution: vec4<f32>,
    planes: vec4<f32>,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    seed: vec4<u32>,
    ambient: vec4<f32>,
    dir_dir: vec4<f32>,
    dir_color: vec4<f32>,
    basis_right: vec4<f32>,
    basis_up: vec4<f32>,
    basis_fwd: vec4<f32>,
    shadow_bounds: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    params: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> uniforms: Scene3DUniforms;
@group(0) @binding(1) var t_shadow: texture_depth_2d;
@group(0) @binding(2) var s_shadow: sampler_comparison;

fn bokeh_shadow_factor(world_pos: vec3<f32>) -> f32 {
    let lx = dot(world_pos, uniforms.basis_right.xyz);
    let ly = dot(world_pos, uniforms.basis_up.xyz);
    let lz = dot(world_pos, uniforms.basis_fwd.xyz);
    let min_x = uniforms.basis_right.w;
    let max_x = uniforms.basis_up.w;
    let min_y = uniforms.basis_fwd.w;
    let max_y = uniforms.shadow_bounds.x;
    let min_z = uniforms.shadow_bounds.y;
    let max_z = uniforms.shadow_bounds.z;
    let size_f = uniforms.shadow_bounds.w;
    let size = i32(size_f + 0.5);
    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    let span_z = max_z - min_z;
    let valid = span_x > 1.0e-6 && span_y > 1.0e-6 && span_z > 1.0e-6 && size >= 1;
    let uu = (lx - min_x) / select(1.0, span_x, span_x > 1.0e-6);
    let vv = (max_y - ly) / select(1.0, span_y, span_y > 1.0e-6);
    let depth_ref = clamp((lz - min_z) / select(1.0, span_z, span_z > 1.0e-6) - 0.0025, 0.0, 1.0);
    let in_bounds = valid
        && uu >= 0.0
        && uu <= 1.0
        && vv >= 0.0
        && vv <= 1.0
        && depth_ref > 0.0;
    let clamped_u = clamp(uu, 0.0, 1.0);
    let clamped_v = clamp(vv, 0.0, 1.0);
    let base_x = clamp(i32(floor(clamped_u * size_f)), 0, size - 1);
    let base_y = clamp(i32(floor(clamped_v * size_f)), 0, size - 1);
    var lit = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let tx = clamp(base_x + dx, 0, size - 1);
            let ty = clamp(base_y + dy, 0, size - 1);
            let shadow_uv = (vec2<f32>(f32(tx), f32(ty)) + vec2<f32>(0.5, 0.5)) / size_f;
            let tap = textureSampleCompare(t_shadow, s_shadow, shadow_uv, depth_ref);
            lit = lit + tap;
        }
    }
    return select(1.0, lit / 9.0, in_bounds);
}

@fragment
fn fs_main(
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) view_z: f32,
    @location(3) seed: f32,
) -> @location(0) vec4<f32> {
    let radius = length(uv);
    if (radius > 1.0) {
        discard;
    }
    let softness = clamp(uniforms.params[1].w, 0.05, 0.95);
    let core_edge = 1.0 - softness;
    let core = 1.0 - smoothstep(core_edge, 1.0, radius);
    let ring = smoothstep(core_edge, 0.94, radius) * (1.0 - smoothstep(0.94, 1.0, radius));
    let ring_strength = uniforms.params[2].x;
    let core_falloff = max(uniforms.params[2].y, 1.0e-4);
    let bokeh = clamp(
        pow(core, core_falloff) * 0.86 + ring * ring_strength,
        0.0,
        1.0,
    );

    let color_a = uniforms.params[0].rgb;
    let color_b = uniforms.params[1].rgb;
    let intensity = uniforms.params[0].w;
    let tint = mix(color_a, color_b, seed);
    let warm = mix(0.7, 1.3, fract(seed * 7.13 + f32(uniforms.resolution.z) * 0.017));

    var light = select(1.0, 0.45 + 0.55 * uniforms.dir_dir.w * 0.5, uniforms.dir_dir.w > 0.0);
    let shadow_strength = uniforms.params[2].z;
    if (shadow_strength > 0.0) {
        let s = bokeh_shadow_factor(world_pos);
        light = mix(1.0, s, shadow_strength);
    }
    let dim = select(1.0, 0.35 + 0.65 * light, uniforms.dir_dir.w > 0.0);
    let color = tint * intensity * warm * dim;
    let alpha = clamp(bokeh, 0.0, 1.0) * clamp(1.0 - view_z / max(uniforms.planes.w, 1.0), 0.25, 1.0);
    return vec4<f32>(color * alpha, alpha);
}
