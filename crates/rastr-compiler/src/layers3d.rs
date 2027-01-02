//! Unified 3D layer renderer shared by textured 2D layers and `.obj` meshes.
//!
//! Every element in a 3D scene receives a `Mat4` world transform resolved
//! through the full 3D parent hierarchy. 2D layers render into local
//! premultiplied RGBA textures and rasterize as perspective-correct quads with
//! near/far clipping; meshes rasterize as shaded triangles in the same `f64`
//! Z-buffer. Opaque geometry runs first, then translucent quads are sorted
//! back-to-front with painter's-order tie-breaking.

use crate::composite::{BlendMode, RgbaBuffer};
use crate::effects::gaussian_blur_premultiplied;
use crate::eval::SimulatedElement;
use crate::expand::ExpandedElement;
use crate::math::sin_cos_deg;
use crate::scene3d::{
    Mat4, Material3d, NormalizedCamera3d, NormalizedDof, ObjMesh, Shading, Vec3, rgb_to_f64,
    sample_scalar, sample_vec3, shade_pixel, v_cross, v_dot, v_normalize, v_sub,
};
use crate::spec::{AnimScalar, CompileError, NormalizedScene};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A textured 2D layer projected as a perspective-correct quad in 3D.
pub struct Quad3d {
    /// Element id for error messages.
    pub id: String,
    /// Declaration/painter's order index.
    pub order: usize,
    /// World transform mapping local quad coordinates `[0..dim]` into 3D.
    pub world: Mat4,
    /// Local texture dimensions in pixels.
    pub dim: [f64; 2],
    /// Local-space minimum corner of the (possibly padded) texture rectangle.
    pub local_min: [f64; 2],
    /// Local-space maximum corner of the (possibly padded) texture rectangle.
    pub local_max: [f64; 2],
    /// Local premultiplied RGBA texture.
    pub source: RgbaBuffer,
    /// Layer opacity in `[0, 1]`.
    pub opacity: f64,
    /// Blend mode.
    pub blend: BlendMode,
    /// True when the texture/opacity/blend are fully opaque.
    pub opaque: bool,
    /// Whether this quad depth-tests against the shared Z-buffer.
    pub depth_test: bool,
}

/// A shaded `.obj` mesh in the shared 3D world.
pub struct Mesh3d {
    /// Element id for error messages.
    pub id: String,
    /// Declaration/painter's order index.
    pub order: usize,
    /// World transform.
    pub world: Mat4,
    /// Parsed mesh.
    pub mesh: Arc<ObjMesh>,
    /// Material settings.
    pub material: Material3d,
    /// Layer opacity.
    pub opacity: f64,
}

fn sample_anim_scalar(
    anim: &AnimScalar,
    time: f64,
    range: [u64; 2],
    fps: rastr_ir::Rational,
) -> Result<f64, CompileError> {
    sample_scalar(anim, time, range, fps)
}

/// Resolves world `Mat4` transforms for every expanded element, including full
/// 3D parent hierarchies. Model3d elements use `transform3d`; other layers use
/// their evaluated 2D transform plus `z`/`rotate_x`/`rotate_y`/`rotate_z`.
pub fn resolve_world_matrices(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    simulated: &[SimulatedElement],
    time: f64,
) -> Result<BTreeMap<String, Mat4>, CompileError> {
    let meta_by_id: BTreeMap<&str, &ExpandedElement> = expanded
        .iter()
        .map(|element| (element.id.as_str(), element))
        .collect();
    let state_by_id: BTreeMap<&str, &SimulatedElement> = simulated
        .iter()
        .map(|item| (item.element.id.as_str(), item))
        .collect();
    let mut resolved: BTreeMap<String, Mat4> = BTreeMap::new();
    for element in expanded {
        resolve_element_matrix(
            &element.id,
            scene,
            &meta_by_id,
            &state_by_id,
            time,
            &mut resolved,
        )?;
    }
    Ok(resolved)
}

fn resolve_element_matrix(
    id: &str,
    scene: &NormalizedScene,
    meta_by_id: &BTreeMap<&str, &ExpandedElement>,
    state_by_id: &BTreeMap<&str, &SimulatedElement>,
    time: f64,
    resolved: &mut BTreeMap<String, Mat4>,
) -> Result<Mat4, CompileError> {
    if let Some(matrix) = resolved.get(id) {
        return Ok(*matrix);
    }
    let meta = meta_by_id
        .get(id)
        .copied()
        .ok_or_else(|| CompileError::InvalidGeometry {
            id: id.to_string(),
            message: "missing element metadata while resolving 3D matrix".to_string(),
        })?;
    let state = state_by_id
        .get(id)
        .copied()
        .ok_or_else(|| CompileError::InvalidGeometry {
            id: id.to_string(),
            message: "missing evaluated element state while resolving 3D matrix".to_string(),
        })?;
    let local_time = meta.time_remap.local_time_f64(time);
    let range = meta.local_range;
    let parent_matrix = match &meta.parent {
        Some(parent) => Some(resolve_element_matrix(
            parent,
            scene,
            meta_by_id,
            state_by_id,
            time,
            resolved,
        )?),
        None => None,
    };
    let world = if matches!(
        meta.shape,
        crate::composite::ShapeSpec::Model3d { .. } | crate::composite::ShapeSpec::Text3d { .. }
    ) {
        let t3 = &meta.transform3d;
        let pos = sample_vec3(&t3.pos, local_time, range);
        let rx = sample_anim_scalar(&t3.rot_x, local_time, range, scene.fps)?;
        let ry = sample_anim_scalar(&t3.rot_y, local_time, range, scene.fps)?;
        let rz = sample_anim_scalar(&t3.rot_z, local_time, range, scene.fps)?;
        let scale = sample_vec3(&t3.scale, local_time, range);
        let local = Mat4::translation(pos)
            .mul(&Mat4::rotation_z(rz))
            .mul(&Mat4::rotation_y(ry))
            .mul(&Mat4::rotation_x(rx))
            .mul(&Mat4::scale(scale));
        match parent_matrix {
            Some(parent) => parent.mul(&local),
            None => local,
        }
    } else {
        let local = &state.element.local;
        let z = sample_anim_scalar(&meta.z, local_time, range, scene.fps)?;
        let rx = sample_anim_scalar(&meta.rotate_x, local_time, range, scene.fps)?;
        let ry = sample_anim_scalar(&meta.rotate_y, local_time, range, scene.fps)?;
        let rz = sample_anim_scalar(&meta.rotate_z, local_time, range, scene.fps)?;
        // Also fold in explicit transform3d channels when present.
        let t3_pos = sample_vec3(&meta.transform3d.pos, local_time, range);
        let t3_rx = sample_anim_scalar(&meta.transform3d.rot_x, local_time, range, scene.fps)?;
        let t3_ry = sample_anim_scalar(&meta.transform3d.rot_y, local_time, range, scene.fps)?;
        let t3_rz = sample_anim_scalar(&meta.transform3d.rot_z, local_time, range, scene.fps)?;
        let t3_scale = sample_vec3(&meta.transform3d.scale, local_time, range);
        let pos = [
            local.position[0] + t3_pos[0],
            local.position[1] + t3_pos[1],
            z + t3_pos[2],
        ];
        let rot_x = rx + t3_rx;
        let rot_y = ry + t3_ry;
        let rot_z = local.rotation + rz + t3_rz;
        let scale = [
            local.scale[0] * t3_scale[0],
            local.scale[1] * t3_scale[1],
            t3_scale[2],
        ];
        let mut local_canvas = Mat4::translation(pos)
            .mul(&Mat4::rotation_z(rot_z))
            .mul(&Mat4::rotation_y(rot_y))
            .mul(&Mat4::rotation_x(rot_x))
            .mul(&Mat4::scale(scale))
            .mul(&Mat4::translation([
                -local.anchor[0],
                -local.anchor[1],
                0.0,
            ]));
        // Skew approximation: incorporate 2D skew as a z-rotation-like shear
        // in the local XY plane via an X shear matrix.
        if local.skew.abs() > 1e-12 {
            let (sin_s, cos_s) = sin_cos_deg(local.skew);
            let tan = if cos_s.abs() < 1e-15 {
                0.0
            } else {
                sin_s / cos_s
            };
            let mut shear = Mat4::identity();
            shear.m[0][1] = tan;
            local_canvas = local_canvas.mul(&shear);
        }
        match parent_matrix {
            Some(parent) => parent.mul(&local_canvas),
            None => {
                let center = Mat4::translation([
                    -(scene.width as f64) * 0.5,
                    scene.height as f64 * 0.5,
                    0.0,
                ]);
                let flip_y = Mat4::scale([1.0, -1.0, 1.0]);
                center.mul(&flip_y).mul(&local_canvas)
            }
        }
    };
    resolved.insert(id.to_string(), world);
    Ok(world)
}

#[derive(Clone, Copy)]
struct CameraFrame {
    pos: Vec3,
    right: Vec3,
    true_up: Vec3,
    forward: Vec3,
    focal: f64,
    near: f64,
    far: f64,
    aspect: f64,
    width: usize,
    height: usize,
    dof: Option<NormalizedDof>,
}

fn resolve_camera(
    scene: &NormalizedScene,
    quads_empty: bool,
    time: f64,
    width: usize,
    height: usize,
) -> Result<CameraFrame, CompileError> {
    let camera: NormalizedCamera3d = match &scene.camera3d {
        Some(camera) => camera.clone(),
        None => {
            if quads_empty {
                NormalizedCamera3d::default()
            } else {
                // Canvas-fitting default camera: the z=0 canvas plane maps 1:1
                // to pixels for a scene with 3D layers but no explicit camera.
                let fov = 45.0_f64;
                let (sin_half, cos_half) = sin_cos_deg(fov * 0.5);
                let focal = cos_half / sin_half;
                let distance = focal * height as f64 * 0.5;
                NormalizedCamera3d {
                    pos: crate::scene3d::AnimVec3::Static([0.0, 0.0, distance]),
                    target: crate::scene3d::AnimVec3::Static([0.0, 0.0, 0.0]),
                    up: crate::scene3d::AnimVec3::Static([0.0, 1.0, 0.0]),
                    fov_deg: AnimScalar::Static(fov),
                    near: AnimScalar::Static(0.1),
                    far: AnimScalar::Static((distance * 4.0).max(1000.0)),
                    dof: None,
                    exposure_ev: 0.0,
                    tone_map: crate::camera_optics::ToneMap::None,
                    shutter: None,
                    lens: None,
                    bloom: None,
                    hdr_bloom: None,
                }
            }
        }
    };
    let range = [0, scene.frames];
    crate::scene3d::validate_camera(&camera, time, range, scene.fps)?;
    let pos = sample_vec3(&camera.pos, time, range);
    let target = sample_vec3(&camera.target, time, range);
    let up = sample_vec3(&camera.up, time, range);
    let fov = sample_anim_scalar(&camera.fov_deg, time, range, scene.fps)?;
    let near = sample_anim_scalar(&camera.near, time, range, scene.fps)?;
    let far = sample_anim_scalar(&camera.far, time, range, scene.fps)?;
    let forward = v_normalize(v_sub(target, pos));
    let right = v_normalize(v_cross(forward, up));
    if v_dot(forward, forward) <= 1e-12 || v_dot(right, right) <= 1e-12 {
        return Err(CompileError::InvalidGeometry {
            id: "<camera3d>".to_string(),
            message: "camera3d position/target/up are degenerate".to_string(),
        });
    }
    let true_up = v_normalize(v_cross(right, forward));
    let (sin_half, cos_half) = sin_cos_deg(fov * 0.5);
    if sin_half.abs() <= 1e-12 {
        return Err(CompileError::InvalidGeometry {
            id: "<camera3d>".to_string(),
            message: "camera3d fov is degenerate".to_string(),
        });
    }
    let focal = cos_half / sin_half;
    Ok(CameraFrame {
        pos,
        right,
        true_up,
        forward,
        focal,
        near,
        far,
        aspect: width.max(1) as f64 / height.max(1) as f64,
        width,
        height,
        dof: camera.dof,
    })
}

impl CameraFrame {
    fn camera_coords(&self, world: Vec3) -> Vec3 {
        let relative = v_sub(world, self.pos);
        [
            v_dot(relative, self.right),
            v_dot(relative, self.true_up),
            v_dot(relative, self.forward),
        ]
    }

    fn project(&self, cam: Vec3) -> ([f64; 2], f64) {
        let ndc_x = (cam[0] * self.focal / self.aspect) / cam[2];
        let ndc_y = (cam[1] * self.focal) / cam[2];
        (
            [
                (ndc_x * 0.5 + 0.5) * self.width as f64,
                (1.0 - (ndc_y * 0.5 + 0.5)) * self.height as f64,
            ],
            cam[2],
        )
    }
}

/// Estimates the maximum projected screen-space displacement of active
/// elements and the camera between two scene times (in scene frame units).
///
/// This is a pure stateless query used by adaptive shutter sampling: it does
/// not load textures or rasterize pixels, only evaluates transforms, camera
/// matrices, and projects element corner points. Elements that change active
/// state inside the interval, or particle clouds whose baked state changes
/// between the two endpoint frames, return `f64::INFINITY` so the caller uses
/// the full configured shutter sample count instead of under-sampling.
pub(crate) fn max_projected_screen_displacement(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    baked: &crate::sim::BakedSimulation,
    time_a: f64,
    time_b: f64,
    width: usize,
    height: usize,
) -> Result<f64, CompileError> {
    let camera_a = resolve_camera(scene, false, time_a, width, height)?;
    let camera_b = resolve_camera(scene, false, time_b, width, height)?;
    let simulated_a = crate::eval::evaluate_scene_simulated(expanded, time_a, baked)?;
    let simulated_b = crate::eval::evaluate_scene_simulated(expanded, time_b, baked)?;
    let worlds_a = resolve_world_matrices(scene, expanded, &simulated_a, time_a)?;
    let worlds_b = resolve_world_matrices(scene, expanded, &simulated_b, time_b)?;
    let state_a: BTreeMap<&str, &crate::eval::SimulatedElement> = simulated_a
        .iter()
        .map(|item| (item.element.id.as_str(), item))
        .collect();
    let state_b: BTreeMap<&str, &crate::eval::SimulatedElement> = simulated_b
        .iter()
        .map(|item| (item.element.id.as_str(), item))
        .collect();
    let mut max_displacement = 0.0_f64;
    for element in expanded {
        if element.matte_only {
            continue;
        }
        let state_a = state_a.get(element.id.as_str()).copied();
        let state_b = state_b.get(element.id.as_str()).copied();
        let active_a = state_a.is_some_and(|item| {
            item.element.active
                && item.element.local.opacity > 0.0
                && item.element.dim[0] > 0.0
                && item.element.dim[1] > 0.0
        });
        let active_b = state_b.is_some_and(|item| {
            item.element.active
                && item.element.local.opacity > 0.0
                && item.element.dim[0] > 0.0
                && item.element.dim[1] > 0.0
        });
        if !active_a && !active_b {
            continue;
        }
        if matches!(
            element.simulation,
            Some(crate::sim::NormalizedSimulation::ParticleEmitter(_))
        ) {
            if active_a != active_b {
                return Ok(f64::INFINITY);
            }
            let particles_a = state_a
                .and_then(|item| item.particles.as_deref())
                .unwrap_or(&[]);
            let particles_b = state_b
                .and_then(|item| item.particles.as_deref())
                .unwrap_or(&[]);
            if particles_a.len() != particles_b.len() {
                return Ok(f64::INFINITY);
            }
            for (particle_a, particle_b) in particles_a.iter().zip(particles_b.iter()) {
                let center_a = [
                    particle_a.pos[0] + particle_a.dim[0] * 0.5,
                    particle_a.pos[1] + particle_a.dim[1] * 0.5,
                ];
                let center_b = [
                    particle_b.pos[0] + particle_b.dim[0] * 0.5,
                    particle_b.pos[1] + particle_b.dim[1] * 0.5,
                ];
                let dx = center_b[0] - center_a[0];
                let dy = center_b[1] - center_a[1];
                max_displacement = max_displacement.max((dx * dx + dy * dy).sqrt());
            }
            continue;
        }
        if active_a != active_b {
            return Ok(f64::INFINITY);
        }
        let (Some(state_a), Some(state_b)) = (state_a, state_b) else {
            continue;
        };
        let (Some(world_a), Some(world_b)) = (
            worlds_a.get(element.id.as_str()),
            worlds_b.get(element.id.as_str()),
        ) else {
            return Err(CompileError::WorldMatrixMissing {
                id: element.id.clone(),
            });
        };
        let corners_a = quad_bounds_corners(*world_a, state_a.element.dim);
        let corners_b = quad_bounds_corners(*world_b, state_b.element.dim);
        let all_behind_a = corners_a
            .iter()
            .all(|corner| camera_a.camera_coords(*corner)[2] <= camera_a.near);
        let all_behind_b = corners_b
            .iter()
            .all(|corner| camera_b.camera_coords(*corner)[2] <= camera_b.near);
        if all_behind_a && all_behind_b {
            continue;
        }
        for (corner_a, corner_b) in corners_a.iter().zip(corners_b.iter()) {
            let cam_a = camera_a.camera_coords(*corner_a);
            let cam_b = camera_b.camera_coords(*corner_b);
            if cam_a[2] <= camera_a.near || cam_b[2] <= camera_b.near {
                return Ok(f64::INFINITY);
            }
            let (screen_a, _) = camera_a.project(cam_a);
            let (screen_b, _) = camera_b.project(cam_b);
            let dx = screen_b[0] - screen_a[0];
            let dy = screen_b[1] - screen_a[1];
            if !dx.is_finite() || !dy.is_finite() {
                return Ok(f64::INFINITY);
            }
            max_displacement = max_displacement.max((dx * dx + dy * dy).sqrt());
        }
    }
    Ok(max_displacement)
}

fn quad_bounds_corners(world: Mat4, dim: [f64; 2]) -> [Vec3; 4] {
    [
        world.transform_point([0.0, 0.0, 0.0]),
        world.transform_point([dim[0], 0.0, 0.0]),
        world.transform_point([dim[0], dim[1], 0.0]),
        world.transform_point([0.0, dim[1], 0.0]),
    ]
}

#[derive(Clone, Copy)]
struct QuadVert {
    cam: Vec3,
    uv: [f64; 2],
}

fn clip_quad(vertices: &[QuadVert], keep_greater: bool, bound: f64) -> Vec<QuadVert> {
    let mut out = Vec::new();
    let count = vertices.len();
    if count == 0 {
        return out;
    }
    let inside = |v: &QuadVert| -> bool {
        if keep_greater {
            v.cam[2] >= bound
        } else {
            v.cam[2] <= bound
        }
    };
    for i in 0..count {
        let a = vertices[i];
        let b = vertices[(i + 1) % count];
        let a_in = inside(&a);
        let b_in = inside(&b);
        if a_in {
            out.push(a);
        }
        if a_in != b_in {
            let denom = b.cam[2] - a.cam[2];
            let t = if denom.abs() <= 1e-18 {
                0.0
            } else {
                ((bound - a.cam[2]) / denom).clamp(0.0, 1.0)
            };
            out.push(QuadVert {
                cam: [
                    a.cam[0] + (b.cam[0] - a.cam[0]) * t,
                    a.cam[1] + (b.cam[1] - a.cam[1]) * t,
                    bound,
                ],
                uv: [
                    a.uv[0] + (b.uv[0] - a.uv[0]) * t,
                    a.uv[1] + (b.uv[1] - a.uv[1]) * t,
                ],
            });
        }
    }
    out
}

fn edge_function(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn quad_corners(quad: &Quad3d) -> [Vec3; 4] {
    let [x0, y0] = quad.local_min;
    let [x1, y1] = quad.local_max;
    [
        quad.world.transform_point([x0, y0, 0.0]),
        quad.world.transform_point([x1, y0, 0.0]),
        quad.world.transform_point([x1, y1, 0.0]),
        quad.world.transform_point([x0, y1, 0.0]),
    ]
}

struct Frame3d {
    width: usize,
    pixels: Vec<[f64; 4]>,
    z_buffer: Vec<f64>,
    depth_out: Vec<f64>,
    order_out: Vec<usize>,
}

impl Frame3d {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            pixels: vec![[0.0; 4]; width * height],
            z_buffer: vec![f64::INFINITY; width * height],
            depth_out: vec![f64::INFINITY; width * height],
            order_out: vec![0; width * height],
        }
    }

    fn write_opaque(&mut self, index: usize, color: [f64; 4], depth: f64) {
        self.pixels[index] = color;
        self.z_buffer[index] = depth;
        self.depth_out[index] = depth;
    }

    fn blend_transparent(
        &mut self,
        index: usize,
        src_pixel: [f64; 4],
        opacity: f64,
        blend: BlendMode,
        depth: f64,
        order: usize,
    ) {
        let src_alpha_tex = src_pixel[3].clamp(0.0, 1.0);
        if src_alpha_tex <= 1e-12 {
            return;
        }
        let src_a = (src_alpha_tex * opacity).clamp(0.0, 1.0);
        if src_a <= 1e-12 {
            return;
        }
        let src_straight = [
            (src_pixel[0] / src_alpha_tex).clamp(0.0, 1.0),
            (src_pixel[1] / src_alpha_tex).clamp(0.0, 1.0),
            (src_pixel[2] / src_alpha_tex).clamp(0.0, 1.0),
        ];
        let dst = self.pixels[index];
        let dst_a = dst[3].clamp(0.0, 1.0);
        let dst_straight = if dst_a > 1e-12 {
            [dst[0] / dst_a, dst[1] / dst_a, dst[2] / dst_a]
        } else {
            [0.0, 0.0, 0.0]
        };
        let mut out = [0.0; 4];
        for channel in 0..3 {
            let blended = blend.blend_channel(src_straight[channel], dst_straight[channel]);
            out[channel] = src_a * (1.0 - dst_a) * src_straight[channel]
                + src_a * dst_a * blended
                + (1.0 - src_a) * dst[channel];
        }
        out[3] = (src_a + dst_a * (1.0 - src_a)).clamp(0.0, 1.0);
        self.pixels[index] = [
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
            out[3].clamp(0.0, 1.0),
        ];
        if self.depth_out[index].is_infinite()
            || depth < self.depth_out[index] - 1e-6
            || ((depth - self.depth_out[index]).abs() <= 1e-6 && order >= self.order_out[index])
        {
            self.depth_out[index] = depth;
            self.order_out[index] = order;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_quad(
    frame: &mut Frame3d,
    quad: &Quad3d,
    camera: &CameraFrame,
    opaque_pass: bool,
) -> Result<(), CompileError> {
    let opaque_pass = opaque_pass && quad.depth_test;
    let world_corners = quad_corners(quad);
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut polygon: Vec<QuadVert> = Vec::with_capacity(4);
    for i in 0..4 {
        polygon.push(QuadVert {
            cam: camera.camera_coords(world_corners[i]),
            uv: uvs[i],
        });
    }
    let polygon = clip_quad(&polygon, true, camera.near);
    if polygon.len() < 3 {
        return Ok(());
    }
    let polygon = clip_quad(&polygon, false, camera.far);
    if polygon.len() < 3 {
        return Ok(());
    }
    for i in 1..polygon.len() - 1 {
        let a = polygon[0];
        let b = polygon[i];
        let c = polygon[i + 1];
        let (s0, z0) = camera.project(a.cam);
        let (s1, z1) = camera.project(b.cam);
        let (s2, z2) = camera.project(c.cam);
        let area = edge_function(s0, s1, s2);
        if area.abs() <= 1e-12 {
            continue;
        }
        let min_x = s0[0].min(s1[0]).min(s2[0]).floor().max(0.0) as i64;
        let max_x = s0[0]
            .max(s1[0])
            .max(s2[0])
            .ceil()
            .min(camera.width as f64 - 1.0) as i64;
        let min_y = s0[1].min(s1[1]).min(s2[1]).floor().max(0.0) as i64;
        let max_y = s0[1]
            .max(s1[1])
            .max(s2[1])
            .ceil()
            .min(camera.height as f64 - 1.0) as i64;
        if max_x < min_x || max_y < min_y {
            continue;
        }
        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let p = [px as f64 + 0.5, py as f64 + 0.5];
                let w0 = edge_function(s1, s2, p) / area;
                let w1 = edge_function(s2, s0, p) / area;
                let w2 = edge_function(s0, s1, p) / area;
                if w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9 {
                    continue;
                }
                let inv_z = w0 / z0 + w1 / z1 + w2 / z2;
                if inv_z <= 0.0 || !inv_z.is_finite() {
                    continue;
                }
                let depth = 1.0 / inv_z;
                let index = py as usize * frame.width + px as usize;
                if quad.depth_test && depth > frame.z_buffer[index] + 1e-9 {
                    continue;
                }
                let p0 = (w0 / z0) / inv_z;
                let p1 = (w1 / z1) / inv_z;
                let p2 = (w2 / z2) / inv_z;
                let u = a.uv[0] * p0 + b.uv[0] * p1 + c.uv[0] * p2;
                let v = a.uv[1] * p0 + b.uv[1] * p1 + c.uv[1] * p2;
                let sample = quad.source.sample_normalized(u, v);
                if opaque_pass {
                    if sample[3] <= 0.0 {
                        continue;
                    }
                    frame.write_opaque(index, sample, depth);
                } else {
                    frame.blend_transparent(
                        index,
                        sample,
                        quad.opacity,
                        quad.blend,
                        depth,
                        quad.order,
                    );
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TriVert {
    cam: Vec3,
    world: Vec3,
    normal: Vec3,
}

fn clip_tri(vertices: &[TriVert], keep_greater: bool, bound: f64) -> Vec<TriVert> {
    let mut out = Vec::new();
    let count = vertices.len();
    if count == 0 {
        return out;
    }
    let inside = |v: &TriVert| -> bool {
        if keep_greater {
            v.cam[2] >= bound
        } else {
            v.cam[2] <= bound
        }
    };
    for i in 0..count {
        let a = vertices[i];
        let b = vertices[(i + 1) % count];
        let a_in = inside(&a);
        let b_in = inside(&b);
        if a_in {
            out.push(a);
        }
        if a_in != b_in {
            let denom = b.cam[2] - a.cam[2];
            let t = if denom.abs() <= 1e-18 {
                0.0
            } else {
                ((bound - a.cam[2]) / denom).clamp(0.0, 1.0)
            };
            out.push(TriVert {
                cam: [
                    a.cam[0] + (b.cam[0] - a.cam[0]) * t,
                    a.cam[1] + (b.cam[1] - a.cam[1]) * t,
                    bound,
                ],
                world: [
                    a.world[0] + (b.world[0] - a.world[0]) * t,
                    a.world[1] + (b.world[1] - a.world[1]) * t,
                    a.world[2] + (b.world[2] - a.world[2]) * t,
                ],
                normal: [
                    a.normal[0] + (b.normal[0] - a.normal[0]) * t,
                    a.normal[1] + (b.normal[1] - a.normal[1]) * t,
                    a.normal[2] + (b.normal[2] - a.normal[2]) * t,
                ],
            });
        }
    }
    out
}

fn rasterize_mesh(
    frame: &mut Frame3d,
    mesh: &Mesh3d,
    camera: &CameraFrame,
    scene: &NormalizedScene,
) -> Result<(), CompileError> {
    let base = rgb_to_f64(mesh.material.base_color);
    for tri in &mesh.mesh.triangles {
        let world_positions = [
            mesh.world.transform_point(tri.positions[0]),
            mesh.world.transform_point(tri.positions[1]),
            mesh.world.transform_point(tri.positions[2]),
        ];
        let world_normals = [
            mesh.world.transform_direction(tri.normals[0]),
            mesh.world.transform_direction(tri.normals[1]),
            mesh.world.transform_direction(tri.normals[2]),
        ];
        let geometric = v_cross(
            v_sub(world_positions[1], world_positions[0]),
            v_sub(world_positions[2], world_positions[0]),
        );
        if v_dot(geometric, geometric) <= 1e-18 {
            continue;
        }
        let face_normal = v_normalize(geometric);
        let centroid = [
            (world_positions[0][0] + world_positions[1][0] + world_positions[2][0]) / 3.0,
            (world_positions[0][1] + world_positions[1][1] + world_positions[2][1]) / 3.0,
            (world_positions[0][2] + world_positions[1][2] + world_positions[2][2]) / 3.0,
        ];
        let to_camera = v_sub(camera.pos, centroid);
        if v_dot(face_normal, to_camera) <= 0.0 {
            continue;
        }
        let mut polygon = Vec::with_capacity(3);
        for i in 0..3 {
            let cam = camera.camera_coords(world_positions[i]);
            polygon.push(TriVert {
                cam,
                world: world_positions[i],
                normal: if mesh.material.shading == Shading::Flat {
                    face_normal
                } else {
                    v_normalize(world_normals[i])
                },
            });
        }
        let polygon = clip_tri(&polygon, true, camera.near);
        if polygon.len() < 3 {
            continue;
        }
        let polygon = clip_tri(&polygon, false, camera.far);
        if polygon.len() < 3 {
            continue;
        }
        for i in 1..polygon.len() - 1 {
            let a = polygon[0];
            let b = polygon[i];
            let c = polygon[i + 1];
            let (s0, z0) = camera.project(a.cam);
            let (s1, z1) = camera.project(b.cam);
            let (s2, z2) = camera.project(c.cam);
            let area = edge_function(s0, s1, s2);
            if area.abs() <= 1e-12 {
                continue;
            }
            let min_x = s0[0].min(s1[0]).min(s2[0]).floor().max(0.0) as i64;
            let max_x = s0[0]
                .max(s1[0])
                .max(s2[0])
                .ceil()
                .min(camera.width as f64 - 1.0) as i64;
            let min_y = s0[1].min(s1[1]).min(s2[1]).floor().max(0.0) as i64;
            let max_y = s0[1]
                .max(s1[1])
                .max(s2[1])
                .ceil()
                .min(camera.height as f64 - 1.0) as i64;
            if max_x < min_x || max_y < min_y {
                continue;
            }
            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let p = [px as f64 + 0.5, py as f64 + 0.5];
                    let w0 = edge_function(s1, s2, p) / area;
                    let w1 = edge_function(s2, s0, p) / area;
                    let w2 = edge_function(s0, s1, p) / area;
                    if w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9 {
                        continue;
                    }
                    let inv_z = w0 / z0 + w1 / z1 + w2 / z2;
                    if inv_z <= 0.0 || !inv_z.is_finite() {
                        continue;
                    }
                    let depth = 1.0 / inv_z;
                    let index = py as usize * frame.width + px as usize;
                    if depth > frame.z_buffer[index] + 1e-9 {
                        continue;
                    }
                    let p0 = (w0 / z0) / inv_z;
                    let p1 = (w1 / z1) / inv_z;
                    let p2 = (w2 / z2) / inv_z;
                    let world = [
                        a.world[0] * p0 + b.world[0] * p1 + c.world[0] * p2,
                        a.world[1] * p0 + b.world[1] * p1 + c.world[1] * p2,
                        a.world[2] * p0 + b.world[2] * p1 + c.world[2] * p2,
                    ];
                    let normal_interp = [
                        a.normal[0] * p0 + b.normal[0] * p1 + c.normal[0] * p2,
                        a.normal[1] * p0 + b.normal[1] * p1 + c.normal[1] * p2,
                        a.normal[2] * p0 + b.normal[2] * p1 + c.normal[2] * p2,
                    ];
                    let normal = if mesh.material.shading == Shading::Flat {
                        face_normal
                    } else {
                        let n = v_normalize(normal_interp);
                        if v_dot(n, n) <= 1e-12 { face_normal } else { n }
                    };
                    let mut rgb = shade_pixel(
                        &mesh.material,
                        base,
                        normal,
                        face_normal,
                        world,
                        camera.pos,
                        &scene.lights,
                    );
                    if let Some(fog) = &scene.fog {
                        let factor = ((depth - fog.near) / (fog.far - fog.near)).clamp(0.0, 1.0);
                        for ch in 0..3 {
                            rgb[ch] = rgb[ch] * (1.0 - factor) + fog.color[ch] * factor;
                        }
                    }
                    let alpha = mesh.opacity.clamp(0.0, 1.0);
                    if alpha <= 1e-12 {
                        continue;
                    }
                    if (alpha - 1.0).abs() < 1e-9 {
                        frame.write_opaque(index, [rgb[0], rgb[1], rgb[2], 1.0], depth);
                    } else {
                        frame.blend_transparent(
                            index,
                            [rgb[0] * alpha, rgb[1] * alpha, rgb[2] * alpha, alpha],
                            1.0,
                            BlendMode::Normal,
                            depth,
                            mesh.order,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Raw 3D rasterizer output before legacy screen-space DOF.
#[derive(Debug, Clone, PartialEq)]
pub struct Raw3dRender {
    /// Premultiplied RGBA pixels in display space.
    pub pixels: Vec<[f64; 4]>,
    /// Per-pixel linear view-space depth (`f64::INFINITY` for background).
    pub depth: Vec<f64>,
    /// Legacy camera DOF settings, if present.
    pub legacy_dof: Option<NormalizedDof>,
}

/// Rasterizes the unified 3D world into raw premultiplied RGBA + depth.
pub fn render_3d_scene_raw(
    scene: &NormalizedScene,
    quads: &[Quad3d],
    meshes: &[Mesh3d],
    time: f64,
    width: usize,
    height: usize,
) -> Result<Raw3dRender, CompileError> {
    let camera = resolve_camera(scene, quads.is_empty(), time, width, height)?;
    let mut frame = Frame3d::new(width, height);
    // Layers composite in painter's order. Opaque quads write the shared
    // Z-buffer (so opaque 3D geometry still occludes correctly); translucent
    // quads depth-test against opaque geometry but are never reordered ahead of
    // later painter-order opaque layers. Keyflow composites its layer stack in
    // order with 3D transforms, rather than hoisting every opaque quad below
    // all translucent ones.
    let mut objects: Vec<(usize, bool, usize)> = Vec::new();
    for (i, mesh) in meshes.iter().enumerate() {
        objects.push((mesh.order, true, i));
    }
    for (i, quad) in quads.iter().enumerate() {
        objects.push((quad.order, false, i));
    }
    objects.sort_by_key(|(order, _, _)| *order);
    for (_, is_mesh, index) in objects {
        if is_mesh {
            rasterize_mesh(&mut frame, &meshes[index], &camera, scene)?;
        } else {
            let quad = &quads[index];
            rasterize_quad(&mut frame, quad, &camera, quad.opaque)?;
        }
    }
    Ok(Raw3dRender {
        pixels: frame.pixels,
        depth: frame.depth_out,
        legacy_dof: camera.dof,
    })
}

/// Renders the unified 3D world (meshes + perspective-correct textured quads)
/// into a premultiplied RGBA buffer the size of the scene canvas.
pub fn render_3d_scene(
    scene: &NormalizedScene,
    quads: &[Quad3d],
    meshes: &[Mesh3d],
    time: f64,
    width: usize,
    height: usize,
) -> Result<RgbaBuffer, CompileError> {
    let raw = render_3d_scene_raw(scene, quads, meshes, time, width, height)?;
    let mut pixels = raw.pixels;
    // Legacy depth-of-field blur.
    if let Some(dof) = raw.legacy_dof {
        if dof.max_blur > 0.0 {
            let mut blurred = pixels.clone();
            gaussian_blur_premultiplied(&mut blurred, width, height, dof.max_blur)?;
            let near_range = dof.near_range.max(1e-6);
            let far_range = dof.far_range.max(1e-6);
            for index in 0..pixels.len() {
                let depth = raw.depth[index];
                if !depth.is_finite() {
                    continue;
                }
                let coc = if depth < dof.focus_distance {
                    ((dof.focus_distance - depth) / near_range).clamp(0.0, 1.0)
                } else {
                    ((depth - dof.focus_distance) / far_range).clamp(0.0, 1.0)
                };
                if coc > 0.0 {
                    let src = pixels[index];
                    let blur = blurred[index];
                    pixels[index] = [
                        src[0] * (1.0 - coc) + blur[0] * coc,
                        src[1] * (1.0 - coc) + blur[1] * coc,
                        src[2] * (1.0 - coc) + blur[2] * coc,
                        src[3] * (1.0 - coc) + blur[3] * coc,
                    ];
                }
            }
        }
    }
    Ok(RgbaBuffer {
        width,
        height,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::{compile_scene_to_frames, compile_scene_with_base_dir};
    use std::path::PathBuf;

    #[test]
    fn textured_quad_perspective_and_z_occlusion_are_deterministic()
    -> Result<(), Box<dyn std::error::Error>> {
        // Two 3D quads: a red front quad at z=0.2 and a blue back quad at z=-0.2.
        // The back quad is listed after the front one; Z-buffering must keep red
        // visible in the center overlap.
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
elements:
  - id: front
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#ff0000\"
    z: 0.2
  - id: back
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#0000ff\"
    z: -0.2
";
        let scene = compile_scene_with_base_dir(yaml, &PathBuf::from("."))?;
        let frames_a = compile_scene_to_frames(&scene)?;
        let frames_b = compile_scene_to_frames(&scene)?;
        assert_eq!(frames_a, frames_b);
        let pixels = rastr_backend::execute_frame(&frames_a[0])?;
        let center = (32 * 64 + 32) * 3;
        assert_eq!(&pixels[center..center + 3], &[255, 0, 0]);
        Ok(())
    }

    #[test]
    fn depth_test_false_composites_in_painter_order() -> Result<(), Box<dyn std::error::Error>> {
        let render_center = |depth_test_attr: &str| -> Result<[u8; 3], Box<dyn std::error::Error>> {
            let yaml = format!(
                "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
elements:
  - id: near
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: \"#ff0000\"
    z: 0.2
{depth_test_attr}
  - id: far
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: \"#0000ff\"
    z: -0.2
{depth_test_attr}
"
            );
            let scene = compile_scene_with_base_dir(&yaml, &PathBuf::from("."))?;
            let frames = compile_scene_to_frames(&scene)?;
            let pixels = rastr_backend::execute_frame(&frames[0])?;
            let center = (32 * 64 + 32) * 3;
            let mut rgb = [0u8; 3];
            rgb.copy_from_slice(&pixels[center..center + 3]);
            Ok(rgb)
        };

        // Default depth_test=true: the nearer quad wins despite being declared first.
        assert_eq!(render_center("")?, [255, 0, 0]);
        // depth_test=false on both quads: later declared far quad wins in painter order.
        assert_eq!(render_center("    depth_test: false")?, [0, 0, 255]);
        Ok(())
    }

    #[test]
    fn depth_test_false_projects_from_z_in_painter_order() -> Result<(), Box<dyn std::error::Error>>
    {
        // With depth_test disabled, z must still drive perspective projection
        // (near quad larger, far quad smaller) while compositing follows
        // declaration order: the later (far, smaller) blue quad wins only inside
        // its own projected footprint, leaving the near red quad visible around it.
        let yaml = "\
canvas:
  width: 128
  height: 128
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 50]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 200
elements:
  - id: near_red
    range: [0, 1]
    is_3d: true
    depth_test: false
    pos: [64, 64]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#ff0000\"
    z: 10.0
  - id: far_blue
    range: [0, 1]
    is_3d: true
    depth_test: false
    pos: [64, 64]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#0000ff\"
    z: -5.0
";
        let scene = compile_scene_with_base_dir(yaml, &PathBuf::from("."))?;
        let frames = compile_scene_to_frames(&scene)?;
        let pixels = rastr_backend::execute_frame(&frames[0])?;
        let mut red = 0usize;
        let mut blue = 0usize;
        for pixel in pixels.chunks_exact(3) {
            if pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 0 {
                continue;
            }
            if pixel[2] > pixel[0] {
                blue += 1;
            } else {
                red += 1;
            }
        }
        let center = (64 * 128 + 64) * 3;
        assert_eq!(&pixels[center..center + 3], &[0, 0, 255]);
        let total = red + blue;
        assert!(
            red > 0 && blue > 0 && blue * 5 < total * 3,
            "far quad must be perspective-smaller yet composited on top in painter order: red={red} blue={blue}"
        );
        Ok(())
    }

    #[test]
    fn camera_rig_and_dof_render_deterministically() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 4
  background: \"#000000\"
camera3d:
  pos:
    keyframes:
      - {frame: 0, value: [0, 0, 6], ease_out: linear}
      - {frame: 3, value: [0.5, 0, 4], ease_out: linear}
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
  dof: {focus_distance: 4, near_range: 1, far_range: 2, max_blur: 2}
elements:
  - id: card
    range: [0, 4]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: \"#44ff88\"
    rotate_y:
      keyframes:
        - {frame: 0, value: -20, ease_out: linear}
        - {frame: 3, value: 20, ease_out: linear}
";
        let scene = compile_scene_with_base_dir(yaml, &PathBuf::from("."))?;
        let frames_a = compile_scene_to_frames(&scene)?;
        let frames_b = compile_scene_to_frames(&scene)?;
        assert_eq!(frames_a, frames_b);
        let pixels = rastr_backend::execute_frame(&frames_a[1])?;
        assert!(pixels.chunks_exact(3).any(|p| p != [0, 0, 0]));
        Ok(())
    }

    #[test]
    fn textured_quad_sampling_perspective_correct_uv() {
        let mut source = RgbaBuffer::new(2, 1);
        source.set_pixel_straight(0, 0, [1.0, 0.0, 0.0], 1.0);
        source.set_pixel_straight(1, 0, [0.0, 0.0, 1.0], 1.0);
        let left = source.sample_normalized(0.0, 0.5);
        let right = source.sample_normalized(1.0, 0.5);
        assert!(left[0] > left[2], "left texel is red");
        assert!(right[2] > right[0], "right texel is blue");
    }

    #[test]
    fn transparent_equal_depth_quads_use_painter_order_tie_break()
    -> Result<(), Box<dyn std::error::Error>> {
        // Two coplanar translucent/opaque quads at the same depth: painter order
        // (later element) must win on exact depth ties.
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
elements:
  - id: under
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: \"#ff0000\"
    z: 0
    opacity: 0.5
  - id: over
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: \"#0000ff\"
    z: 0
    opacity: 0.5
";
        let scene = compile_scene_with_base_dir(yaml, &PathBuf::from("."))?;
        let frames = compile_scene_to_frames(&scene)?;
        let pixels = rastr_backend::execute_frame(&frames[0])?;
        let center = (32 * 64 + 32) * 3;
        let rgb = &pixels[center..center + 3];
        assert!(
            rgb[2] > rgb[0],
            "later painter-order blue quad must win tie, got {rgb:?}"
        );
        Ok(())
    }

    #[test]
    fn pinhole_fov_zooms_in_when_smaller_and_maps_z0_one_to_one() -> Result<(), CompileError> {
        let render_at_fov = |fov_deg: f64, d: f64| -> Result<Vec<u8>, CompileError> {
            let yaml = format!(
                "\
canvas: {{width: 64, height: 64, fps: 30/1, frames: 1, background: \"#000000\"}}
camera3d:
  pos: [0, 0, {d}]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: {fov_deg}
  near: 1
  far: 1000
elements:
  - id: card
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: \"#ff0000\"
    z: 0
"
            );
            let scene = compile_scene_with_base_dir(&yaml, &PathBuf::from("."))?;
            let frames = compile_scene_to_frames(&scene)?;
            rastr_backend::execute_frame(&frames[0]).map_err(|e| CompileError::InvalidGeometry {
                id: "test".to_string(),
                message: e.to_string(),
            })
        };
        let count_red = |rgb: &[u8]| rgb.chunks_exact(3).filter(|p| p[0] > 200).count();

        // Smaller vertical FOV (30 deg) must zoom IN relative to larger FOV (60 deg).
        let wide = count_red(&render_at_fov(60.0, 64.0)?);
        let narrow = count_red(&render_at_fov(30.0, 64.0)?);
        assert!(
            narrow > wide,
            "narrower FOV (30 deg, {narrow} px) must zoom in past wider FOV (60 deg, {wide} px)"
        );

        // True pinhole 1:1 mapping at z = 0: fov = 2 * atan2(H/2, d).
        let d = 100.0_f64;
        let exact_fov = 2.0 * (32.0_f64 / d).atan().to_degrees();
        let exact = count_red(&render_at_fov(exact_fov, d)?);
        assert!(
            (exact as isize - 32 * 32).abs() <= 64,
            "exact pinhole FOV ({exact_fov:.4} deg) must map 32x32 quad ~1:1 (got {exact} px)"
        );
        Ok(())
    }
}
