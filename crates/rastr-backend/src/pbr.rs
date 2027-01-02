//! Clean-room physically-based GGX microfacet shading and deterministic
//! orthographic directional shadow-map construction.
//!
//! This module is pure safe Rust shared by the CPU golden executor and (via
//! scalar mirrors in `v2_gpu_wgsl.rs`) the optional `wgpu` GPU executor. The
//! math is written from first principles: Cook-Torrance specular with a GGX
//! normal distribution, separable Smith GGX geometry masking/shadowing, and
//! Schlick Fresnel. No external or GPL/proprietary code is used.

use crate::BackendError;
use rastr_ir::post::srgb_to_linear;
use rastr_ir::v2::{
    AmbientLightV2, ColorSpace, EnvironmentV2, LightingV2, MeshV2, OpV2, PbrMaterialV2, ProgramV2,
    ResourcePoolV2, TextureV2,
};

/// Normalized depth bias applied during PCF shadow comparison.
pub const SHADOW_BIAS: f64 = 0.0025;
/// World-space offset along the shading normal applied before shadow lookup
/// to suppress receiver self-shadowing on sloped surfaces.
pub const SHADOW_NORMAL_OFFSET: f64 = 0.02;

/// Minimum squared distance used by inverse-square point light attenuation.
///
/// Guards the `1 / d^2` singularity at the light position with a deterministic
/// floor; `d = 0` yields a finite maximum attenuation of `1e6`.
pub const MIN_POINT_LIGHT_DISTANCE_SQ: f64 = 1.0e-6;

/// Studio environment horizon gain: the environment radiance at `ω.y = 0` is
/// `ENV_HORIZON_GAIN * ambient.color * ambient.intensity`.
pub const ENV_HORIZON_GAIN: f64 = 0.9;
/// Studio environment vertical gradient gain: the environment radiance at
/// `ω.y = +1` is `(ENV_HORIZON_GAIN + ENV_SKY_GRADIENT_GAIN) * base` and at
/// `ω.y = -1` it is `(ENV_HORIZON_GAIN - ENV_SKY_GRADIENT_GAIN) * base`.
pub const ENV_SKY_GRADIENT_GAIN: f64 = 0.5;

/// Point light parameters for local PBR shading.
///
/// `range` is a finite positive cutoff; attenuation is inverse-square with a
/// smooth range window (`clamp(1 - (d/range)^4, 0, 1)^2`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointLightPbr {
    /// World-space light position.
    pub pos: [f64; 3],
    /// Linear RGB light color in `[0, 1]`.
    pub color: [f64; 3],
    /// Non-negative radiance multiplier.
    pub intensity: f64,
    /// Finite positive range cutoff.
    pub range: f64,
}

/// Spot light parameters for local PBR shading.
///
/// The cone axis points from `pos` toward `target`. `inner_angle_deg` is the
/// full-intensity half-angle and `outer_angle_deg` is the zero-intensity
/// half-angle, both in degrees with `0 < inner <= outer <= 180`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotLightPbr {
    /// World-space light position.
    pub pos: [f64; 3],
    /// World-space look-at target (must differ from `pos`).
    pub target: [f64; 3],
    /// Linear RGB light color in `[0, 1]`.
    pub color: [f64; 3],
    /// Non-negative radiance multiplier.
    pub intensity: f64,
    /// Finite positive range cutoff.
    pub range: f64,
    /// Inner cone half-angle in degrees.
    pub inner_angle_deg: f64,
    /// Outer cone half-angle in degrees.
    pub outer_angle_deg: f64,
}

/// Deterministic point-light attenuation: `window(d, range) / max(d^2, ε)`.
///
/// The smooth range window is `clamp(1 - (d/range)^4, 0, 1)^2`; it is `1` at
/// the light (`d = 0`), decreases monotonically, and reaches exactly `0` at
/// and beyond `range`. Distances or ranges that are non-finite, negative, or
/// non-positive return `0.0`. The squared distance is floored at
/// [`MIN_POINT_LIGHT_DISTANCE_SQ`] so `d = 0` remains finite.
#[must_use]
pub fn point_light_attenuation(distance: f64, range: f64) -> f64 {
    if !distance.is_finite() || distance < 0.0 || !range.is_finite() || range <= 0.0 {
        return 0.0;
    }
    let ratio = distance / range;
    if ratio >= 1.0 {
        return 0.0;
    }
    let ratio2 = ratio * ratio;
    let ratio4 = ratio2 * ratio2;
    let window_base = (1.0 - ratio4).clamp(0.0, 1.0);
    let window = window_base * window_base;
    let distance_sq = (distance * distance).max(MIN_POINT_LIGHT_DISTANCE_SQ);
    window / distance_sq
}

/// Deterministic smoothstep cone falloff for a spot light.
///
/// `cos_angle` is the cosine of the angle between the spot axis and the
/// direction from the light toward the shaded point. The result is `1` inside
/// `inner_deg`, `0` outside `outer_deg`, and a smoothstep
/// (`t^2 * (3 - 2t)`) on `t = clamp((cos_angle - cos(outer)) /
/// (cos(inner) - cos(outer)), 0, 1)` between them. Invalid angle ordering or
/// non-finite inputs return `0.0`; `inner == outer` is a hard cutoff.
#[must_use]
pub fn spot_cone_falloff(cos_angle: f64, inner_deg: f64, outer_deg: f64) -> f64 {
    if !cos_angle.is_finite() || !inner_deg.is_finite() || !outer_deg.is_finite() {
        return 0.0;
    }
    if inner_deg < 0.0 || outer_deg <= 0.0 || outer_deg > 180.0 || inner_deg > outer_deg {
        return 0.0;
    }
    let (_, cos_inner) = rastr_ir::post::sin_cos_deg(inner_deg);
    let (_, cos_outer) = rastr_ir::post::sin_cos_deg(outer_deg);
    let span = cos_inner - cos_outer;
    if span.abs() <= 1.0e-12 {
        return if cos_angle >= cos_outer { 1.0 } else { 0.0 };
    }
    let t = ((cos_angle - cos_outer) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Analytic hemispheric studio environment.
///
/// The environment radiance field is the deterministic linear-in-`ω.y`
/// gradient `L(ω) = horizon + gradient * ω.y` where
/// `horizon = ENV_HORIZON_GAIN * base` and
/// `gradient = ENV_SKY_GRADIENT_GAIN * base` for
/// `base = ambient.color * ambient.intensity`. That yields sky radiance
/// `1.4 * base` straight up, `0.9 * base` at the horizon and `0.4 * base`
/// straight down. The gradient shape is closed-form integrable, so both the
/// diffuse irradiance and the roughness-weighted GGX specular reflection stay
/// analytic (no cubemap, no sampling noise, bit-identical CPU/GPU).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudioEnvironment {
    /// Radiance at the horizon (`ω.y = 0`) per linear RGB channel.
    pub horizon: [f64; 3],
    /// Vertical radiance gradient per linear RGB channel.
    pub gradient: [f64; 3],
}

impl StudioEnvironment {
    /// Builds the studio environment for an ambient light declaration.
    #[must_use]
    pub fn from_ambient(ambient: &AmbientLightV2) -> Self {
        let base = environment_radiance(ambient);
        Self {
            horizon: [
                base[0] * ENV_HORIZON_GAIN,
                base[1] * ENV_HORIZON_GAIN,
                base[2] * ENV_HORIZON_GAIN,
            ],
            gradient: [
                base[0] * ENV_SKY_GRADIENT_GAIN,
                base[1] * ENV_SKY_GRADIENT_GAIN,
                base[2] * ENV_SKY_GRADIENT_GAIN,
            ],
        }
    }

    /// Exact diffuse irradiance for a surface normal `n`:
    /// `E(n) = horizon + gradient * (2/3) * n.y`.
    ///
    /// This is the closed-form solution of
    /// `(1/pi) * integral(L(ω) * max(n.ω, 0) dω)` over the hemisphere for a
    /// linear-in-`ω.y` environment.
    #[must_use]
    pub fn diffuse_irradiance(&self, normal: [f64; 3]) -> [f64; 3] {
        let y = (2.0 / 3.0) * normal[1];
        [
            self.horizon[0] + self.gradient[0] * y,
            self.horizon[1] + self.gradient[1] * y,
            self.horizon[2] + self.gradient[2] * y,
        ]
    }

    /// Roughness-weighted environment reflection along the up axis.
    ///
    /// `blur = roughness^2` blends the mirror reflection `reflect_y` toward
    /// the cosine-weighted hemisphere average `(2/3) * n.y`, so a mirror
    /// (`roughness -> 0`) reflects the environment sharply while a fully rough
    /// surface converges to the diffuse irradiance.
    #[must_use]
    pub fn specular_reflection(&self, reflect_y: f64, n_dot_up: f64, roughness: f64) -> [f64; 3] {
        let blur = roughness.clamp(0.0, 1.0).powi(2);
        let y = reflect_y * (1.0 - blur) + (2.0 / 3.0) * n_dot_up * blur;
        [
            self.horizon[0] + self.gradient[0] * y,
            self.horizon[1] + self.gradient[1] * y,
            self.horizon[2] + self.gradient[2] * y,
        ]
    }
}

/// Decomposed GGX BRDF terms for a single light sample.
///
/// Both `diffuse` and `specular` are BRDF values (not yet multiplied by
/// `N·L` or light radiance). When `n_dot_l <= 0` both terms are zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PbrBrdfTerms {
    /// Energy-conserving Lambert diffuse BRDF (`kD * base / pi`).
    pub diffuse: [f64; 3],
    /// Cook-Torrance GGX specular BRDF (`D * G * F / (4 N·V N·L)`).
    pub specular: [f64; 3],
}

/// Evaluates the GGX normal distribution function `D(N·H)`.
#[must_use]
pub fn ggx_ndf(n_dot_h: f64, roughness: f64) -> f64 {
    let alpha = roughness.clamp(0.02, 1.0).powi(2);
    let alpha2 = alpha * alpha;
    let nh = n_dot_h.clamp(0.0, 1.0);
    let denom = nh * nh * (alpha2 - 1.0) + 1.0;
    if denom.abs() <= 1.0e-15 {
        return 0.0;
    }
    alpha2 / (std::f64::consts::PI * denom * denom)
}

/// Evaluates the separable Smith GGX masking function `G1(x)`.
#[must_use]
pub fn smith_ggx_g1(n_dot_x: f64, roughness: f64) -> f64 {
    let alpha = roughness.clamp(0.02, 1.0).powi(2);
    let x = n_dot_x.clamp(0.0, 1.0);
    let denom = x + (alpha * alpha + (1.0 - alpha * alpha) * x * x).sqrt();
    if denom <= 1.0e-15 {
        return 0.0;
    }
    (2.0 * x) / denom
}

/// Evaluates the Smith GGX geometry term `G(N·V, N·L)`.
#[must_use]
pub fn smith_ggx_g(n_dot_v: f64, n_dot_l: f64, roughness: f64) -> f64 {
    smith_ggx_g1(n_dot_v, roughness) * smith_ggx_g1(n_dot_l, roughness)
}

/// Evaluates scalar Schlick Fresnel `F(V·H)` for a channel.
#[must_use]
pub fn fresnel_schlick(v_dot_h: f64, f0: f64) -> f64 {
    let m = (1.0 - v_dot_h.clamp(0.0, 1.0)).powi(5);
    f0 + (1.0 - f0) * m
}

/// Evaluates the clean-room Cook-Torrance GGX BRDF terms.
///
/// * `base_color`: linear albedo.
/// * `metallic`: metalness in `[0, 1]`.
/// * `roughness`: perceptual roughness in `[0.02, 1]`.
#[must_use]
pub fn ggx_brdf(
    n_dot_v: f64,
    n_dot_l: f64,
    n_dot_h: f64,
    v_dot_h: f64,
    base_color: [f64; 3],
    metallic: f64,
    roughness: f64,
) -> PbrBrdfTerms {
    let mut diffuse = [0.0_f64; 3];
    let mut specular = [0.0_f64; 3];
    if n_dot_l <= 0.0 || n_dot_v <= 0.0 {
        return PbrBrdfTerms { diffuse, specular };
    }
    let metallic = metallic.clamp(0.0, 1.0);
    let roughness = roughness.clamp(0.02, 1.0);
    let d = ggx_ndf(n_dot_h, roughness);
    let g = smith_ggx_g(n_dot_v, n_dot_l, roughness);
    let denom = 4.0 * n_dot_v * n_dot_l;
    for channel in 0..3 {
        let f0 = 0.04 * (1.0 - metallic) + base_color[channel] * metallic;
        let f = fresnel_schlick(v_dot_h, f0);
        let kd = (1.0 - f) * (1.0 - metallic);
        diffuse[channel] = kd * base_color[channel] / std::f64::consts::PI;
        specular[channel] = d * g * f / denom;
    }
    PbrBrdfTerms { diffuse, specular }
}

/// Deterministic bilinear texture sample (clamped) matching the WGSL sampler.
#[must_use]
pub fn sample_texture(texture: &TextureV2, uv: [f64; 2]) -> [f64; 4] {
    let width = texture.width as usize;
    let height = texture.height as usize;
    if width == 0 || height == 0 {
        return [0.0; 4];
    }
    let x = uv[0] * width as f64 - 0.5;
    let y = uv[1] * height as f64 - 0.5;
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let x0_i = x0 as i64;
    let y0_i = y0 as i64;
    let max_x = i64::from(texture.width) - 1;
    let max_y = i64::from(texture.height) - 1;
    let fetch = |ix: i64, iy: i64| -> [f64; 4] {
        let cx = ix.clamp(0, max_x) as usize;
        let cy = iy.clamp(0, max_y) as usize;
        let base = (cy * width + cx) * 4;
        match texture.pixels.get(base..base + 4) {
            Some(pixel) => [
                f64::from(pixel[0]) / 255.0,
                f64::from(pixel[1]) / 255.0,
                f64::from(pixel[2]) / 255.0,
                f64::from(pixel[3]) / 255.0,
            ],
            None => [0.0; 4],
        }
    };
    let c00 = fetch(x0_i, y0_i);
    let c10 = fetch(x0_i + 1, y0_i);
    let c01 = fetch(x0_i, y0_i + 1);
    let c11 = fetch(x0_i + 1, y0_i + 1);
    let mut out = [0.0; 4];
    for channel in 0..4 {
        let top = c00[channel] + (c10[channel] - c00[channel]) * fx;
        let bottom = c01[channel] + (c11[channel] - c01[channel]) * fx;
        out[channel] = top + (bottom - top) * fy;
    }
    out
}

/// Computes deterministic per-vertex tangent frames `[x, y, z, sign]` from
/// positions, texcoords, normals, and triangle indices.
#[must_use]
pub fn compute_mesh_tangents(mesh: &MeshV2) -> Vec<[f64; 4]> {
    let count = mesh.vertices.len();
    if count == 0 {
        return Vec::new();
    }
    if !mesh.tangents.is_empty() && mesh.tangents.len() == count {
        return mesh.tangents.clone();
    }
    let mut accum_t = vec![[0.0_f64; 3]; count];
    let mut accum_b = vec![[0.0_f64; 3]; count];
    if !mesh.texcoords.is_empty() && mesh.texcoords.len() == count {
        for triangle in mesh.indices.chunks_exact(3) {
            let i0 = triangle[0] as usize;
            let i1 = triangle[1] as usize;
            let i2 = triangle[2] as usize;
            if i0 >= count || i1 >= count || i2 >= count {
                continue;
            }
            let p0 = mesh.vertices[i0];
            let p1 = mesh.vertices[i1];
            let p2 = mesh.vertices[i2];
            let uv0 = mesh.texcoords[i0];
            let uv1 = mesh.texcoords[i1];
            let uv2 = mesh.texcoords[i2];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let du1 = uv1[0] - uv0[0];
            let dv1 = uv1[1] - uv0[1];
            let du2 = uv2[0] - uv0[0];
            let dv2 = uv2[1] - uv0[1];
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() <= 1.0e-18 {
                continue;
            }
            let inv = 1.0 / det;
            let t = [
                (e1[0] * dv2 - e2[0] * dv1) * inv,
                (e1[1] * dv2 - e2[1] * dv1) * inv,
                (e1[2] * dv2 - e2[2] * dv1) * inv,
            ];
            let b = [
                (e2[0] * du1 - e1[0] * du2) * inv,
                (e2[1] * du1 - e1[1] * du2) * inv,
                (e2[2] * du1 - e1[2] * du2) * inv,
            ];
            for index in [i0, i1, i2] {
                for axis in 0..3 {
                    accum_t[index][axis] += t[axis];
                    accum_b[index][axis] += b[axis];
                }
            }
        }
    }
    let mut out = Vec::with_capacity(count);
    for index in 0..count {
        let n = if !mesh.normals.is_empty() && mesh.normals.len() == count {
            normalize(mesh.normals[index]).unwrap_or([0.0, 0.0, 1.0])
        } else {
            [0.0, 0.0, 1.0]
        };
        let mut t = accum_t[index];
        t = [
            t[0] - n[0] * dot(n, t),
            t[1] - n[1] * dot(n, t),
            t[2] - n[2] * dot(n, t),
        ];
        let t = match normalize(t) {
            Some(value) => value,
            None => {
                let helper = if n[1].abs() > 0.999 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                normalize(cross(helper, n)).unwrap_or([1.0, 0.0, 0.0])
            }
        };
        let b = accum_b[index];
        let sign = if dot(cross(n, t), b) < 0.0 { -1.0 } else { 1.0 };
        out.push([t[0], t[1], t[2], sign]);
    }
    out
}

/// Transforms a direction by the upper-left 3x3 block of an affine transform.
#[must_use]
pub fn transform_direction(m: &[[f64; 4]; 4], v: [f64; 3]) -> Option<[f64; 3]> {
    normalize([
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ])
}

/// Evaluates the full PBR radiance for one surface point (linear RGB).
///
/// `world_normal` need not be normalized and is flipped toward the viewer for
/// two-sided rasterization determinism. `shadow_factor` is in `[0, 1]` and is
/// applied only to the directional light when `cast_shadow` is enabled.
///
/// The returned radiance is **unclamped linear HDR**: specular highlights may
/// exceed `1.0` so a downstream tone mapper (ACES / Reinhard / AgX) can roll
/// them off smoothly instead of clipping at display white.
///
/// Ambient lighting without an HDR environment uses the deterministic
/// hemispheric studio gradient (see [`StudioEnvironment`]). When
/// `lighting.environment` references an HDR environment resource, the analytic
/// studio gradient is replaced by the precomputed irradiance, GGX prefiltered
/// specular cube map, and split-sum BRDF LUT.
#[must_use]
pub fn shade_pbr(
    world_pos: [f64; 3],
    world_normal: [f64; 3],
    camera_pos: [f64; 3],
    material: &PbrMaterialV2,
    lighting: &LightingV2,
    shadow_factor: f64,
) -> [f64; 3] {
    shade_pbr_resolved(
        world_pos,
        world_normal,
        camera_pos,
        None,
        material,
        lighting,
        shadow_factor,
        None,
        None,
        None,
        &[],
        &[],
    )
}

/// Evaluates PBR radiance for one surface point including point and spot
/// lights in addition to the directional light and ambient/IBL terms.
///
/// Local light contributions use the same GGX BRDF path as the directional
/// light and are added in deterministic slice order: directional light, point
/// lights, spot lights, then environment/IBL. `shadow_factor` still applies
/// only to the directional light (the only light with a shadow map).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn shade_pbr_with_local_lights(
    world_pos: [f64; 3],
    world_normal: [f64; 3],
    camera_pos: [f64; 3],
    material: &PbrMaterialV2,
    lighting: &LightingV2,
    shadow_factor: f64,
    points: &[PointLightPbr],
    spots: &[SpotLightPbr],
) -> [f64; 3] {
    shade_pbr_resolved(
        world_pos,
        world_normal,
        camera_pos,
        None,
        material,
        lighting,
        shadow_factor,
        None,
        None,
        None,
        points,
        spots,
    )
}

/// Evaluates textured PBR radiance for one fragment, sampling base-color,
/// metallic-roughness, and tangent-space normal maps from `pool` and using the
/// HDR environment resource when present in `lighting.environment`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn shade_pbr_textured(
    world_pos: [f64; 3],
    world_normal: [f64; 3],
    tangent_world: Option<[f64; 4]>,
    texcoord: Option<[f64; 2]>,
    camera_pos: [f64; 3],
    material: &PbrMaterialV2,
    lighting: &LightingV2,
    pool: &ResourcePoolV2,
    shadow_factor: f64,
) -> [f64; 3] {
    shade_pbr_textured_with_local_lights(
        world_pos,
        world_normal,
        tangent_world,
        texcoord,
        camera_pos,
        material,
        lighting,
        pool,
        shadow_factor,
        &[],
        &[],
    )
}

/// Evaluates textured PBR radiance for one fragment including point and spot
/// lights. Local lights are added with the same GGX BRDF path as
/// [`shade_pbr_with_local_lights`] after texture/material resolution.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn shade_pbr_textured_with_local_lights(
    world_pos: [f64; 3],
    world_normal: [f64; 3],
    tangent_world: Option<[f64; 4]>,
    texcoord: Option<[f64; 2]>,
    camera_pos: [f64; 3],
    material: &PbrMaterialV2,
    lighting: &LightingV2,
    pool: &ResourcePoolV2,
    shadow_factor: f64,
    points: &[PointLightPbr],
    spots: &[SpotLightPbr],
) -> [f64; 3] {
    let environment = lighting.environment.as_ref().and_then(|reference| {
        pool.environment(reference.map)
            .map(|environment| (environment, reference.intensity))
    });
    shade_pbr_resolved(
        world_pos,
        world_normal,
        camera_pos,
        tangent_world,
        material,
        lighting,
        shadow_factor,
        Some(pool),
        texcoord,
        environment,
        points,
        spots,
    )
}

#[allow(clippy::too_many_arguments)]
fn shade_pbr_resolved(
    world_pos: [f64; 3],
    world_normal: [f64; 3],
    camera_pos: [f64; 3],
    tangent_world: Option<[f64; 4]>,
    material: &PbrMaterialV2,
    lighting: &LightingV2,
    shadow_factor: f64,
    pool: Option<&ResourcePoolV2>,
    texcoord: Option<[f64; 2]>,
    environment: Option<(&EnvironmentV2, f64)>,
    points: &[PointLightPbr],
    spots: &[SpotLightPbr],
) -> [f64; 3] {
    let Some(v) = normalize([
        camera_pos[0] - world_pos[0],
        camera_pos[1] - world_pos[1],
        camera_pos[2] - world_pos[2],
    ]) else {
        return material.emissive;
    };
    let Some(mut n) = normalize(world_normal) else {
        return material.emissive;
    };
    if dot(n, v) < 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }

    // Resolve material textures per glTF semantics.
    let mut base_color = material.base_color;
    let mut metallic = material.metallic.clamp(0.0, 1.0);
    let mut roughness = material.roughness.clamp(0.02, 1.0);
    if let (Some(pool), Some(uv)) = (pool, texcoord) {
        if let Some(texture_id) = material.base_color_texture {
            if let Some(texture) = pool.texture(texture_id) {
                let texel = sample_texture(texture, uv);
                let rgb = if texture.color_space == ColorSpace::Srgb {
                    [
                        srgb_to_linear(texel[0]),
                        srgb_to_linear(texel[1]),
                        srgb_to_linear(texel[2]),
                    ]
                } else {
                    [texel[0], texel[1], texel[2]]
                };
                for channel in 0..3 {
                    base_color[channel] *= rgb[channel];
                }
            }
        }
        if let Some(texture_id) = material.metallic_roughness_texture {
            if let Some(texture) = pool.texture(texture_id) {
                let texel = sample_texture(texture, uv);
                metallic = (metallic * texel[2]).clamp(0.0, 1.0);
                roughness = (roughness * texel[1]).clamp(0.02, 1.0);
            }
        }
        if let Some(texture_id) = material.normal_map {
            if let (Some(texture), Some(tangent)) = (pool.texture(texture_id), tangent_world) {
                let texel = sample_texture(texture, uv);
                let scale = material.normal_scale;
                let local = [
                    (texel[0] * 2.0 - 1.0) * scale,
                    (texel[1] * 2.0 - 1.0) * scale,
                    texel[2] * 2.0 - 1.0,
                ];
                let raw_t = [tangent[0], tangent[1], tangent[2]];
                let t_dot_n = dot(raw_t, n);
                let t_ortho = [
                    raw_t[0] - n[0] * t_dot_n,
                    raw_t[1] - n[1] * t_dot_n,
                    raw_t[2] - n[2] * t_dot_n,
                ];
                if let Some(t) = normalize(t_ortho) {
                    let b_raw = cross(n, t);
                    let b = [
                        b_raw[0] * tangent[3],
                        b_raw[1] * tangent[3],
                        b_raw[2] * tangent[3],
                    ];
                    let perturbed = [
                        t[0] * local[0] + b[0] * local[1] + n[0] * local[2],
                        t[1] * local[0] + b[1] * local[1] + n[1] * local[2],
                        t[2] * local[0] + b[2] * local[1] + n[2] * local[2],
                    ];
                    if let Some(mapped) = normalize(perturbed) {
                        n = if dot(mapped, v) < 0.0 {
                            [-mapped[0], -mapped[1], -mapped[2]]
                        } else {
                            mapped
                        };
                    }
                }
            }
        }
    }

    let n_dot_v = dot(n, v).max(1.0e-6);
    let mut out = material.emissive;

    if let Some(dir) = &lighting.directional {
        if let Some(l) = normalize(dir.dir) {
            let n_dot_l = dot(n, l);
            if n_dot_l > 0.0 {
                let h = match normalize([v[0] + l[0], v[1] + l[1], v[2] + l[2]]) {
                    Some(value) => value,
                    None => n,
                };
                let terms = ggx_brdf(
                    n_dot_v,
                    n_dot_l,
                    dot(n, h),
                    dot(v, h),
                    base_color,
                    metallic,
                    roughness,
                );
                let shadow = if dir.cast_shadow {
                    shadow_factor.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let scale = n_dot_l * dir.intensity * shadow;
                for channel in 0..3 {
                    out[channel] += (terms.diffuse[channel] + terms.specular[channel])
                        * dir.color[channel]
                        * scale;
                }
            }
        }
    }

    for light in points {
        let to_light = [
            light.pos[0] - world_pos[0],
            light.pos[1] - world_pos[1],
            light.pos[2] - world_pos[2],
        ];
        let distance_sq = dot(to_light, to_light);
        let distance = distance_sq.sqrt();
        let Some(l) = normalize(to_light) else {
            continue;
        };
        let attenuation = point_light_attenuation(distance, light.range);
        if attenuation <= 0.0 {
            continue;
        }
        add_ggx_local_light(
            &mut out,
            n,
            v,
            n_dot_v,
            base_color,
            metallic,
            roughness,
            l,
            light.color,
            light.intensity * attenuation,
        );
    }

    for light in spots {
        let axis = [
            light.target[0] - light.pos[0],
            light.target[1] - light.pos[1],
            light.target[2] - light.pos[2],
        ];
        let Some(spot_dir) = normalize(axis) else {
            continue;
        };
        let to_light = [
            light.pos[0] - world_pos[0],
            light.pos[1] - world_pos[1],
            light.pos[2] - world_pos[2],
        ];
        let distance_sq = dot(to_light, to_light);
        let distance = distance_sq.sqrt();
        let Some(l) = normalize(to_light) else {
            continue;
        };
        // Angle between the spot axis (light -> target) and the direction from
        // the light toward the shaded surface point (`-l`).
        let cos_angle = dot(spot_dir, [-l[0], -l[1], -l[2]]);
        let cone = spot_cone_falloff(cos_angle, light.inner_angle_deg, light.outer_angle_deg);
        let attenuation = point_light_attenuation(distance, light.range);
        if attenuation <= 0.0 || cone <= 0.0 {
            continue;
        }
        add_ggx_local_light(
            &mut out,
            n,
            v,
            n_dot_v,
            base_color,
            metallic,
            roughness,
            l,
            light.color,
            light.intensity * attenuation * cone,
        );
    }

    if let Some((environment, intensity)) = environment {
        let irradiance = rastr_ir::ibl::sample_irradiance_map(&environment.irradiance, n);
        let reflect = [
            2.0 * n_dot_v * n[0] - v[0],
            2.0 * n_dot_v * n[1] - v[1],
            2.0 * n_dot_v * n[2] - v[2],
        ];
        let prefiltered = rastr_ir::ibl::sample_prefilter(
            &environment.prefilter,
            rastr_ir::v2::ENV_PREFILTER_SIZE,
            rastr_ir::v2::ENV_PREFILTER_LEVELS,
            reflect,
            roughness,
        );
        let brdf = rastr_ir::ibl::sample_brdf_lut(&environment.brdf_lut, n_dot_v, roughness);
        for channel in 0..3 {
            let f0 = 0.04 * (1.0 - metallic) + base_color[channel] * metallic;
            let specular = prefiltered[channel] * (f0 * brdf[0] + brdf[1]);
            let diffuse = base_color[channel] * (1.0 - metallic) * irradiance[channel];
            out[channel] += (diffuse + specular) * intensity;
        }
    } else {
        // Hemispheric studio-gradient IBL (diffuse irradiance + GGX roughness-
        // weighted specular environment reflection).
        let studio = StudioEnvironment::from_ambient(&lighting.ambient);
        let irradiance = studio.diffuse_irradiance(n);
        let reflect_y = 2.0 * n_dot_v * n[1] - v[1];
        let reflected = studio.specular_reflection(reflect_y, n[1], roughness);
        let grazing = (1.0 - n_dot_v).powi(5);
        for channel in 0..3 {
            let f0 = 0.04 * (1.0 - metallic) + base_color[channel] * metallic;
            let fresnel = f0 + ((1.0 - roughness).max(f0) - f0) * grazing;
            let diffuse_ambient =
                base_color[channel] * (1.0 - metallic) * (1.0 - fresnel) * irradiance[channel];
            let specular_ambient = fresnel * reflected[channel];
            out[channel] += diffuse_ambient + specular_ambient;
        }
    }
    out
}

/// Adds one local GGX diffuse+specular contribution to `out`.
///
/// `l` is the unit direction from the surface toward the light and
/// `scaled_intensity` already includes attenuation/cone factor times light
/// intensity.
#[allow(clippy::too_many_arguments)]
fn add_ggx_local_light(
    out: &mut [f64; 3],
    n: [f64; 3],
    v: [f64; 3],
    n_dot_v: f64,
    base_color: [f64; 3],
    metallic: f64,
    roughness: f64,
    l: [f64; 3],
    color: [f64; 3],
    scaled_intensity: f64,
) {
    let n_dot_l = dot(n, l);
    if n_dot_l <= 0.0 {
        return;
    }
    let h = match normalize([v[0] + l[0], v[1] + l[1], v[2] + l[2]]) {
        Some(value) => value,
        None => n,
    };
    let terms = ggx_brdf(
        n_dot_v,
        n_dot_l,
        dot(n, h),
        dot(v, h),
        base_color,
        metallic,
        roughness,
    );
    let scale = n_dot_l * scaled_intensity;
    for channel in 0..3 {
        out[channel] += (terms.diffuse[channel] + terms.specular[channel]) * color[channel] * scale;
    }
}

/// Evaluates the screen-space velocity in pixels per frame between two world
/// positions under a pinhole camera.
///
/// `right`, `true_up`, and `forward` are the orthonormal camera basis vectors,
/// `focal = cos(fov/2) / sin(fov/2)`, and projection matches the v0.2 rasterizer:
/// `ndc_x = (cam_x * focal / aspect) / cam_z`,
/// `ndc_y = (cam_y * focal) / cam_z`, with the screen origin at top-left.
/// Returns `None` when either endpoint is behind the camera (`cam_z <= 0`),
/// has a non-finite projection, or when camera parameters are degenerate.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn screen_velocity_px(
    camera_pos: [f64; 3],
    right: [f64; 3],
    true_up: [f64; 3],
    forward: [f64; 3],
    focal: f64,
    aspect: f64,
    width: usize,
    height: usize,
    world_prev: [f64; 3],
    world_next: [f64; 3],
) -> Option<[f64; 2]> {
    let prev = project_world_to_screen(
        camera_pos, right, true_up, forward, focal, aspect, width, height, world_prev,
    )?;
    let next = project_world_to_screen(
        camera_pos, right, true_up, forward, focal, aspect, width, height, world_next,
    )?;
    Some([next[0] - prev[0], next[1] - prev[1]])
}

/// Computes per-vertex screen velocities (pixels per frame) for two equally
/// sized world-space point arrays. Length mismatches fail loudly; vertices
/// behind the camera yield `None` in their slot.
#[allow(clippy::too_many_arguments)]
pub fn screen_velocities_px(
    camera_pos: [f64; 3],
    right: [f64; 3],
    true_up: [f64; 3],
    forward: [f64; 3],
    focal: f64,
    aspect: f64,
    width: usize,
    height: usize,
    world_prev: &[[f64; 3]],
    world_next: &[[f64; 3]],
) -> Result<Vec<Option<[f64; 2]>>, String> {
    if world_prev.len() != world_next.len() {
        return Err(format!(
            "screen_velocities_px requires matching point array lengths, got {} and {}",
            world_prev.len(),
            world_next.len()
        ));
    }
    Ok(world_prev
        .iter()
        .zip(world_next.iter())
        .map(|(prev, next)| {
            screen_velocity_px(
                camera_pos, right, true_up, forward, focal, aspect, width, height, *prev, *next,
            )
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn project_world_to_screen(
    camera_pos: [f64; 3],
    right: [f64; 3],
    true_up: [f64; 3],
    forward: [f64; 3],
    focal: f64,
    aspect: f64,
    width: usize,
    height: usize,
    world: [f64; 3],
) -> Option<[f64; 2]> {
    if !focal.is_finite()
        || focal <= 0.0
        || !aspect.is_finite()
        || aspect <= 0.0
        || width == 0
        || height == 0
        || !world.iter().all(|value| value.is_finite())
    {
        return None;
    }
    let relative = [
        world[0] - camera_pos[0],
        world[1] - camera_pos[1],
        world[2] - camera_pos[2],
    ];
    let cam_x = dot(relative, right);
    let cam_y = dot(relative, true_up);
    let cam_z = dot(relative, forward);
    if !cam_z.is_finite() || cam_z <= 0.0 {
        return None;
    }
    let ndc_x = (cam_x * focal / aspect) / cam_z;
    let ndc_y = (cam_y * focal) / cam_z;
    if !ndc_x.is_finite() || !ndc_y.is_finite() {
        return None;
    }
    let screen_x = (ndc_x * 0.5 + 0.5) * width as f64;
    let screen_y = (1.0 - (ndc_y * 0.5 + 0.5)) * height as f64;
    if !screen_x.is_finite() || !screen_y.is_finite() {
        return None;
    }
    Some([screen_x, screen_y])
}

/// Returns the ambient base radiance `color * intensity`.
#[must_use]
pub fn environment_radiance(ambient: &AmbientLightV2) -> [f64; 3] {
    [
        ambient.color[0] * ambient.intensity,
        ambient.color[1] * ambient.intensity,
        ambient.color[2] * ambient.intensity,
    ]
}

/// Transform of a point by a row-major affine 4x4 matrix.
#[must_use]
pub fn transform_point(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Computes the inverse-transpose of the upper-left 3x3 block of a validated
/// affine transform so normals stay perpendicular under non-uniform scale.
#[must_use]
pub fn normal_matrix(m: &[[f64; 4]; 4]) -> Option<[[f64; 3]; 3]> {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][0];
    let e = m[1][1];
    let f = m[1][2];
    let g = m[2][0];
    let h = m[2][1];
    let i = m[2][2];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() <= 1.0e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let cofactor = [
        [e * i - f * h, -(d * i - f * g), d * h - e * g],
        [-(b * i - c * h), a * i - c * g, -(a * h - b * g)],
        [b * f - c * e, -(a * f - c * d), a * e - b * d],
    ];
    // Inverse = adjugate / det = cofactor^T / det; transpose(inverse) = cofactor / det.
    Some([
        [
            cofactor[0][0] * inv,
            cofactor[0][1] * inv,
            cofactor[0][2] * inv,
        ],
        [
            cofactor[1][0] * inv,
            cofactor[1][1] * inv,
            cofactor[1][2] * inv,
        ],
        [
            cofactor[2][0] * inv,
            cofactor[2][1] * inv,
            cofactor[2][2] * inv,
        ],
    ])
}

/// Transforms a normal by the inverse-transpose 3x3 matrix and normalizes it.
#[must_use]
pub fn transform_normal(normal_matrix: &[[f64; 3]; 3], n: [f64; 3]) -> Option<[f64; 3]> {
    let out = [
        normal_matrix[0][0] * n[0] + normal_matrix[0][1] * n[1] + normal_matrix[0][2] * n[2],
        normal_matrix[1][0] * n[0] + normal_matrix[1][1] * n[1] + normal_matrix[1][2] * n[2],
        normal_matrix[2][0] * n[0] + normal_matrix[2][1] * n[1] + normal_matrix[2][2] * n[2],
    ];
    normalize(out)
}

/// Orthonormal light-space basis for directional shadow mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightBasis {
    /// Light-space right axis.
    pub right: [f64; 3],
    /// Light-space up axis.
    pub up: [f64; 3],
    /// Light travel direction (`-dir`).
    pub forward: [f64; 3],
}

/// Builds a deterministic orthonormal light basis from a direction pointing
/// toward the light.
#[must_use]
pub fn light_basis(dir_toward_light: [f64; 3]) -> Option<LightBasis> {
    let l = normalize(dir_toward_light)?;
    let forward = [-l[0], -l[1], -l[2]];
    let up_hint = if forward[1].abs() > 0.999 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let right = normalize(cross(forward, up_hint))?;
    let up = normalize(cross(right, forward))?;
    Some(LightBasis { right, up, forward })
}

/// Deterministic orthographic shadow map plus its light-space bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowFrame {
    /// Light basis used for projection and sampling.
    pub basis: LightBasis,
    /// Shadow-map edge length in texels.
    pub size: u32,
    /// Minimum light-space x.
    pub min_x: f64,
    /// Maximum light-space x.
    pub max_x: f64,
    /// Minimum light-space y.
    pub min_y: f64,
    /// Maximum light-space y.
    pub max_y: f64,
    /// Minimum light-space depth along `basis.forward`.
    pub min_z: f64,
    /// Maximum light-space depth along `basis.forward`.
    pub max_z: f64,
    /// Row-major depth buffer normalized to `[0, 1]`, `1.0` = no occluder.
    pub depths: Vec<f64>,
}

/// Orthographic shadow volume bounds without the rasterized depth buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowVolume {
    /// Light basis used for projection and sampling.
    pub basis: LightBasis,
    /// Shadow-map edge length in texels.
    pub size: u32,
    /// Minimum light-space x.
    pub min_x: f64,
    /// Maximum light-space x.
    pub max_x: f64,
    /// Minimum light-space y.
    pub min_y: f64,
    /// Maximum light-space y.
    pub max_y: f64,
    /// Minimum light-space depth along `basis.forward`.
    pub min_z: f64,
    /// Maximum light-space depth along `basis.forward`.
    pub max_z: f64,
}

impl ShadowVolume {
    /// Converts a world position into normalized light-space `(u, v, depth)`
    /// shadow-map coordinates. Returns `None` outside the orthographic volume.
    #[must_use]
    pub fn project(&self, world_pos: [f64; 3]) -> Option<[f64; 3]> {
        let lx = dot(world_pos, self.basis.right);
        let ly = dot(world_pos, self.basis.up);
        let lz = dot(world_pos, self.basis.forward);
        let span_x = self.max_x - self.min_x;
        let span_y = self.max_y - self.min_y;
        let span_z = self.max_z - self.min_z;
        if span_x <= 1.0e-12 || span_y <= 1.0e-12 || span_z <= 1.0e-12 {
            return None;
        }
        let u = (lx - self.min_x) / span_x;
        let v = (self.max_y - ly) / span_y;
        let depth = (lz - self.min_z) / span_z;
        if !u.is_finite() || !v.is_finite() || !depth.is_finite() {
            return None;
        }
        Some([u, v, depth])
    }

    /// Projects a world position into clip space for the shadow depth pass.
    #[must_use]
    pub fn clip_position(&self, world_pos: [f64; 3]) -> [f32; 4] {
        let lx = dot(world_pos, self.basis.right);
        let ly = dot(world_pos, self.basis.up);
        let lz = dot(world_pos, self.basis.forward);
        let span_x = self.max_x - self.min_x;
        let span_y = self.max_y - self.min_y;
        let span_z = self.max_z - self.min_z;
        let ndc_x = if span_x > 1.0e-12 {
            2.0 * (lx - self.min_x) / span_x - 1.0
        } else {
            0.0
        };
        let ndc_y = if span_y > 1.0e-12 {
            2.0 * (ly - self.min_y) / span_y - 1.0
        } else {
            0.0
        };
        let depth = if span_z > 1.0e-12 {
            (lz - self.min_z) / span_z
        } else {
            1.0
        };
        [ndc_x as f32, ndc_y as f32, depth as f32, 1.0]
    }

    /// Builds a full shadow frame from pre-rasterized CPU depth values.
    #[must_use]
    pub fn with_depths(self, depths: Vec<f64>) -> ShadowFrame {
        ShadowFrame {
            basis: self.basis,
            size: self.size,
            min_x: self.min_x,
            max_x: self.max_x,
            min_y: self.min_y,
            max_y: self.max_y,
            min_z: self.min_z,
            max_z: self.max_z,
            depths,
        }
    }
}

impl ShadowFrame {
    /// Samples the shadow map with a deterministic 3x3 PCF kernel.
    ///
    /// Returns `1.0` (fully lit) outside the light frustum or in front of the
    /// shadow map depth range. `bias` is subtracted from the receiver depth
    /// before comparing against the stored occluder depth.
    #[must_use]
    pub fn sample_pcf(&self, world_pos: [f64; 3], bias: f64) -> f64 {
        let Some([u, v, depth]) = self.volume().project(world_pos) else {
            return 1.0;
        };
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return 1.0;
        }
        let depth = depth - bias;
        if depth <= 0.0 {
            return 1.0;
        }
        let size = self.size as i32;
        let base_x = ((u * f64::from(self.size)).floor() as i32).clamp(0, size - 1);
        let base_y = ((v * f64::from(self.size)).floor() as i32).clamp(0, size - 1);
        let mut lit = 0.0_f64;
        for dy in -1..=1_i32 {
            for dx in -1..=1_i32 {
                let tx = (base_x + dx).clamp(0, size - 1);
                let ty = (base_y + dy).clamp(0, size - 1);
                let stored = self.depths[(ty as usize) * (self.size as usize) + (tx as usize)];
                if depth <= stored {
                    lit += 1.0;
                }
            }
        }
        lit / 9.0
    }

    /// Returns the orthographic volume of this shadow frame.
    #[must_use]
    pub fn volume(&self) -> ShadowVolume {
        ShadowVolume {
            basis: self.basis,
            size: self.size,
            min_x: self.min_x,
            max_x: self.max_x,
            min_y: self.min_y,
            max_y: self.max_y,
            min_z: self.min_z,
            max_z: self.max_z,
        }
    }
}

/// Computes deterministic light-space orthographic bounds covering every
/// [`OpV2::DrawMesh3D`] mesh in `program`.
///
/// Returns `Ok(None)` when the directional light is absent, `cast_shadow` is
/// disabled, or the program contains no mesh geometry.
fn accumulate_shadow_bounds(
    mesh: &MeshV2,
    transform: &[[f64; 4]; 4],
    basis: &LightBasis,
    min: &mut [f64; 3],
    max: &mut [f64; 3],
) -> bool {
    let mut any = false;
    for vertex in &mesh.vertices {
        let world = transform_point(transform, *vertex);
        let x = dot(world, basis.right);
        let y = dot(world, basis.up);
        let z = dot(world, basis.forward);
        min[0] = min[0].min(x);
        min[1] = min[1].min(y);
        min[2] = min[2].min(z);
        max[0] = max[0].max(x);
        max[1] = max[1].max(y);
        max[2] = max[2].max(z);
        any = true;
    }
    any
}

/// Computes the tight orthographic light-space shadow volume covering every
/// [`OpV2::DrawMesh3D`] and [`OpV2::DrawMesh3DInstanced`] mesh vertex in the
/// program. Returns `Ok(None)` when shadow casting is disabled or empty.
pub fn compute_shadow_volume(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
    lighting: &LightingV2,
) -> Result<Option<ShadowVolume>, BackendError> {
    let Some(dir) = &lighting.directional else {
        return Ok(None);
    };
    if !dir.cast_shadow {
        return Ok(None);
    }
    let Some(basis) = light_basis(dir.dir) else {
        return Ok(None);
    };
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for op in &program.ops {
        match op {
            OpV2::DrawMesh3D(draw) => {
                let Some(mesh) = pool.mesh(draw.mesh) else {
                    continue;
                };
                any |= accumulate_shadow_bounds(mesh, &draw.transform, &basis, &mut min, &mut max);
            }
            OpV2::DrawMesh3DInstanced(draw) => {
                let (Some(mesh), Some(buffer)) =
                    (pool.mesh(draw.mesh), pool.instance_buffer(draw.instances))
                else {
                    continue;
                };
                for instance in &buffer.instances {
                    any |= accumulate_shadow_bounds(
                        mesh,
                        &instance.transform,
                        &basis,
                        &mut min,
                        &mut max,
                    );
                }
            }
            _ => {}
        }
    }
    if !any {
        return Ok(None);
    }
    let extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]);
    let pad = (extent * 0.02).max(1.0e-3);
    Ok(Some(ShadowVolume {
        basis,
        size: lighting.shadow_map_size,
        min_x: min[0] - pad,
        max_x: max[0] + pad,
        min_y: min[1] - pad,
        max_y: max[1] + pad,
        min_z: min[2] - pad,
        max_z: max[2] + pad,
    }))
}

fn rasterize_shadow_mesh(
    mesh: &MeshV2,
    transform: &[[f64; 4]; 4],
    volume: &ShadowVolume,
    depths: &mut [f64],
) -> Result<(), BackendError> {
    let size = volume.size;
    let size_usize = size as usize;
    let span_x = volume.max_x - volume.min_x;
    let span_y = volume.max_y - volume.min_y;
    let span_z = volume.max_z - volume.min_z;
    if span_x <= 1.0e-12 || span_y <= 1.0e-12 || span_z <= 1.0e-12 {
        return Ok(());
    }
    if mesh.indices.is_empty() || mesh.indices.len() % 3 != 0 {
        return Err(BackendError::V2State {
            op_index: 0,
            message: format!(
                "mesh {} indices length {} must be a non-empty multiple of 3",
                mesh.id,
                mesh.indices.len()
            ),
        });
    }
    for triangle in mesh.indices.chunks_exact(3) {
        let mut points = [[0.0_f64; 3]; 3];
        for (corner, index) in triangle.iter().enumerate() {
            let vertex = mesh.vertices.get(*index as usize).copied().ok_or_else(|| {
                BackendError::V2State {
                    op_index: 0,
                    message: format!("mesh {} index {index} out of range", mesh.id),
                }
            })?;
            let world = transform_point(transform, vertex);
            points[corner] = [
                dot(world, volume.basis.right),
                dot(world, volume.basis.up),
                dot(world, volume.basis.forward),
            ];
        }
        let p0 = [
            (points[0][0] - volume.min_x) / span_x * f64::from(size),
            (volume.max_y - points[0][1]) / span_y * f64::from(size),
        ];
        let p1 = [
            (points[1][0] - volume.min_x) / span_x * f64::from(size),
            (volume.max_y - points[1][1]) / span_y * f64::from(size),
        ];
        let p2 = [
            (points[2][0] - volume.min_x) / span_x * f64::from(size),
            (volume.max_y - points[2][1]) / span_y * f64::from(size),
        ];
        let min_x_i = (p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize).min(size_usize);
        let max_x_i = (p0[0].max(p1[0]).max(p2[0]).ceil().max(0.0) as usize).min(size_usize);
        let min_y_i = (p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize).min(size_usize);
        let max_y_i = (p0[1].max(p1[1]).max(p2[1]).ceil().max(0.0) as usize).min(size_usize);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area.abs() <= 1.0e-12 || !area.is_finite() {
            continue;
        }
        let (a, b, c, za, zb, zc) = if area > 0.0 {
            (p0, p1, p2, points[0][2], points[1][2], points[2][2])
        } else {
            (p0, p2, p1, points[0][2], points[2][2], points[1][2])
        };
        let area = area.abs();
        for py in min_y_i..max_y_i {
            for px in min_x_i..max_x_i {
                let sample = [px as f64 + 0.5, py as f64 + 0.5];
                let e0 = (c[0] - b[0]) * (sample[1] - b[1]) - (c[1] - b[1]) * (sample[0] - b[0]);
                let e1 = (a[0] - c[0]) * (sample[1] - c[1]) - (a[1] - c[1]) * (sample[0] - c[0]);
                let e2 = (b[0] - a[0]) * (sample[1] - a[1]) - (b[1] - a[1]) * (sample[0] - a[0]);
                if e0 < 0.0 || e1 < 0.0 || e2 < 0.0 {
                    continue;
                }
                let w0 = e0 / area;
                let w1 = e1 / area;
                let w2 = e2 / area;
                let z = w0 * za + w1 * zb + w2 * zc;
                let depth = ((z - volume.min_z) / span_z).clamp(0.0, 1.0);
                let slot = py * size_usize + px;
                if let Some(existing) = depths.get_mut(slot) {
                    if depth < *existing {
                        *existing = depth;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Rasterizes all [`OpV2::DrawMesh3D`] and [`OpV2::DrawMesh3DInstanced`]
/// triangles into normalized shadow depth at `volume.size` texel resolution
/// (closest occluder wins per texel).
pub fn rasterize_shadow_depths(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
    volume: &ShadowVolume,
) -> Result<Vec<f64>, BackendError> {
    let size_usize = volume.size as usize;
    let mut depths = vec![1.0_f64; size_usize * size_usize];
    for op in &program.ops {
        match op {
            OpV2::DrawMesh3D(draw) => {
                let Some(mesh) = pool.mesh(draw.mesh) else {
                    return Err(BackendError::V2State {
                        op_index: 0,
                        message: format!("draw_mesh3d references missing mesh slot {}", draw.mesh),
                    });
                };
                rasterize_shadow_mesh(mesh, &draw.transform, volume, &mut depths)?;
            }
            OpV2::DrawMesh3DInstanced(draw) => {
                let mesh = pool.mesh(draw.mesh).ok_or_else(|| BackendError::V2State {
                    op_index: 0,
                    message: format!(
                        "draw_mesh3d_instanced references missing mesh slot {}",
                        draw.mesh
                    ),
                })?;
                let buffer =
                    pool.instance_buffer(draw.instances)
                        .ok_or_else(|| BackendError::V2State {
                            op_index: 0,
                            message: format!(
                                "draw_mesh3d_instanced references missing instance buffer slot {}",
                                draw.instances
                            ),
                        })?;
                for instance in &buffer.instances {
                    rasterize_shadow_mesh(mesh, &instance.transform, volume, &mut depths)?;
                }
            }
            _ => {}
        }
    }
    Ok(depths)
}

/// Builds the deterministic directional shadow map for `lighting` from every
/// [`OpV2::DrawMesh3D`] mesh in `program`.
///
/// Returns `Ok(None)` when the directional light is absent, `cast_shadow` is
/// disabled, or the program contains no mesh geometry.
pub fn build_shadow_map(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
    lighting: &LightingV2,
) -> Result<Option<ShadowFrame>, BackendError> {
    let Some(volume) = compute_shadow_volume(program, pool, lighting)? else {
        return Ok(None);
    };
    let depths = rasterize_shadow_depths(program, pool, &volume)?;
    Ok(Some(volume.with_depths(depths)))
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: [f64; 3]) -> Option<[f64; 3]> {
    let len_sq = dot(v, v);
    if !len_sq.is_finite() || len_sq <= 1.0e-24 {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn integrate_hemisphere(
        base_color: [f64; 3],
        metallic: f64,
        roughness: f64,
        n_dot_l: f64,
    ) -> [f64; 3] {
        let mut total = [0.0_f64; 3];
        let n = [0.0, 0.0, 1.0];
        let l = [n_dot_l.max(0.0).sqrt(), 0.0, n_dot_l.max(0.0)];
        let v = [0.0, 0.0, 1.0];
        let h = normalize([v[0] + l[0], v[1] + l[1], v[2] + l[2]]).unwrap_or(n);
        let steps = 128;
        let d_theta = (std::f64::consts::FRAC_PI_2) / steps as f64;
        let d_phi = (2.0 * std::f64::consts::PI) / (2 * steps) as f64;
        for ti in 0..steps {
            let theta = (ti as f64 + 0.5) * d_theta;
            let st = theta.sin();
            let ct = theta.cos();
            for pi in 0..(2 * steps) {
                let phi = (pi as f64 + 0.5) * d_phi;
                let omega = [st * phi.cos(), st * phi.sin(), ct];
                let n_dot_w = dot(n, omega).max(0.0);
                if n_dot_w <= 0.0 {
                    continue;
                }
                let v_dot_h = dot(v, h);
                let terms = ggx_brdf(
                    dot(n, v).max(1.0e-6),
                    dot(n, l).max(0.0),
                    dot(n, h),
                    v_dot_h,
                    base_color,
                    metallic,
                    roughness,
                );
                let weight = n_dot_w * st * d_theta * d_phi;
                let _ = omega;
                let _ = n_dot_l;
                for channel in 0..3 {
                    total[channel] += (terms.diffuse[channel] + terms.specular[channel]) * weight;
                }
            }
        }
        total
    }

    #[test]
    fn ggx_brdf_energy_is_bounded_for_dielectric_and_metal() {
        for &(base, metallic, roughness) in &[
            ([0.8, 0.8, 0.8], 0.0, 0.05),
            ([0.8, 0.8, 0.8], 0.0, 0.5),
            ([0.9, 0.2, 0.1], 1.0, 0.05),
            ([0.9, 0.2, 0.1], 1.0, 0.6),
        ] {
            let reflectance = integrate_hemisphere(base, metallic, roughness, 0.9);
            for (channel, value) in reflectance.iter().enumerate() {
                assert!(
                    *value <= 1.05,
                    "reflectance[{channel}]={value} must stay bounded for metallic={metallic} roughness={roughness}"
                );
            }
        }
    }

    #[test]
    fn increasing_roughness_widens_and_softens_ndf_highlight() {
        let peak_low = ggx_ndf(1.0, 0.1);
        let peak_mid = ggx_ndf(1.0, 0.4);
        let peak_high = ggx_ndf(1.0, 0.8);
        assert!(peak_low > peak_mid && peak_mid > peak_high);
        let off_low = ggx_ndf(0.9, 0.1);
        let off_mid = ggx_ndf(0.9, 0.4);
        let off_high = ggx_ndf(0.9, 0.8);
        assert!(
            off_low / peak_low < off_high / peak_high,
            "higher roughness must widen the highlight"
        );
        let _ = off_mid;
    }

    #[test]
    fn metallic_tints_specular_with_base_color() {
        let red = ggx_brdf(0.9, 0.9, 0.95, 0.9, [0.9, 0.05, 0.05], 1.0, 0.2);
        assert!(
            red.specular[0] > red.specular[1] * 5.0,
            "metal specular must be tinted by base_color: {:?}",
            red.specular
        );
        let dielectric = ggx_brdf(0.9, 0.9, 0.95, 0.9, [0.9, 0.05, 0.05], 0.0, 0.2);
        assert!(
            (dielectric.specular[0] - dielectric.specular[1]).abs() < 1.0e-9,
            "dielectric specular must stay neutral"
        );
    }

    #[test]
    fn studio_ibl_is_a_hemispheric_gradient_with_sky_horizon_and_ground() {
        let ambient = AmbientLightV2 {
            color: [0.2, 0.25, 0.3],
            intensity: 1.5,
        };
        let studio = StudioEnvironment::from_ambient(&ambient);
        let up = studio.diffuse_irradiance([0.0, 1.0, 0.0]);
        let side = studio.diffuse_irradiance([1.0, 0.0, 0.0]);
        let down = studio.diffuse_irradiance([0.0, -1.0, 0.0]);
        for channel in 0..3 {
            assert!(
                up[channel] > side[channel],
                "sky must be brighter than horizon"
            );
            assert!(
                side[channel] > down[channel],
                "horizon must be brighter than ground"
            );
            // Exact hemispheric integral: horizon + gradient * (2/3) * y.
            let expected_side = ambient.color[channel] * ambient.intensity * ENV_HORIZON_GAIN;
            assert!((side[channel] - expected_side).abs() < 1.0e-12);
        }
        // Zero ambient intensity produces zero irradiance.
        let dark = StudioEnvironment::from_ambient(&AmbientLightV2 {
            color: [0.5, 0.5, 0.5],
            intensity: 0.0,
        });
        assert_eq!(dark.diffuse_irradiance([0.0, 1.0, 0.0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn studio_ibl_specular_is_roughness_weighted_toward_diffuse_irradiance() {
        let ambient = AmbientLightV2 {
            color: [0.3, 0.3, 0.3],
            intensity: 1.0,
        };
        let studio = StudioEnvironment::from_ambient(&ambient);
        // A reflection pointing at the sky (reflect_y = 1) with an upward normal.
        let sharp = studio.specular_reflection(1.0, 1.0, 0.02);
        let blurred = studio.specular_reflection(1.0, 1.0, 1.0);
        let diffuse = studio.diffuse_irradiance([0.0, 1.0, 0.0]);
        assert!(
            sharp[0] > blurred[0],
            "shadowed sharp reflection must be brighter than the rough blur"
        );
        // At roughness 1 the specular converges exactly to the diffuse
        // hemisphere average (2/3 * n.y).
        assert!((blurred[0] - diffuse[0]).abs() < 1.0e-12);
        // Reflection pointing at the ground is darker than the sky reflection.
        let ground_reflection = studio.specular_reflection(-1.0, 1.0, 0.02);
        assert!(
            ground_reflection[0] < sharp[0],
            "ground reflection must be darker than the sky reflection"
        );
    }

    #[test]
    fn shade_pbr_preserves_unclamped_hdr_radiance_headroom() {
        let material = PbrMaterialV2 {
            base_color: [0.9, 0.8, 0.5],
            metallic: 1.0,
            roughness: 0.05,
            emissive: [0.0; 3],
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_map: None,
            normal_scale: 1.0,
        };
        let lighting = LightingV2 {
            directional: Some(rastr_ir::v2::DirectionalLightV2 {
                dir: [0.0, 0.0, 1.0],
                color: [1.0, 1.0, 1.0],
                intensity: 12.0,
                cast_shadow: false,
            }),
            ambient: AmbientLightV2 {
                color: [0.0; 3],
                intensity: 0.0,
            },
            shadow_map_size: 256,
            environment: None,
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
        };
        let radiance = shade_pbr(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
        );
        assert!(
            radiance.iter().any(|value| *value > 1.0),
            "mirror metal under a strong light must exceed display white, got {radiance:?}"
        );
    }

    fn local_shading_material() -> PbrMaterialV2 {
        PbrMaterialV2 {
            base_color: [0.8, 0.8, 0.8],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_map: None,
            normal_scale: 1.0,
        }
    }

    fn local_shading_lighting() -> LightingV2 {
        LightingV2 {
            directional: None,
            ambient: AmbientLightV2 {
                color: [0.0; 3],
                intensity: 0.0,
            },
            shadow_map_size: 256,
            environment: None,
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
        }
    }

    #[test]
    fn point_light_attenuation_is_monotonic_and_cut_off_smoothly() {
        let range = 4.0;
        let mut previous = f64::INFINITY;
        for &distance in &[0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 3.9, 3.999] {
            let value = point_light_attenuation(distance, range);
            assert!(
                value.is_finite() && value > 0.0,
                "d={distance} value={value}"
            );
            assert!(
                value < previous,
                "attenuation must decrease monotonically at d={distance}: {value} vs {previous}"
            );
            previous = value;
            assert_eq!(value, point_light_attenuation(distance, range));
        }
        assert_eq!(point_light_attenuation(range, range), 0.0);
        assert_eq!(point_light_attenuation(5.0, range), 0.0);
        // Window factor squared at d = range / 2: (1 - 1/16)^2.
        let half = point_light_attenuation(range * 0.5, range);
        let window = (1.0_f64 - 0.5_f64.powi(4)).powi(2);
        assert!((half - window / (range * 0.5).powi(2)).abs() < 1.0e-12);
        // Invalid inputs fail closed.
        assert_eq!(point_light_attenuation(-1.0, range), 0.0);
        assert_eq!(point_light_attenuation(1.0, 0.0), 0.0);
        assert_eq!(point_light_attenuation(1.0, -range), 0.0);
        assert_eq!(point_light_attenuation(f64::NAN, range), 0.0);
    }

    #[test]
    fn spot_cone_falloff_is_monotonic_smoothstep_with_hard_edges() {
        let cosine = |degrees: f64| rastr_ir::post::sin_cos_deg(degrees).1;
        assert_eq!(spot_cone_falloff(1.0, 20.0, 40.0), 1.0);
        assert_eq!(spot_cone_falloff(cosine(20.0), 20.0, 40.0), 1.0);
        assert_eq!(spot_cone_falloff(cosine(40.0), 20.0, 40.0), 0.0);
        assert_eq!(spot_cone_falloff(cosine(60.0), 20.0, 40.0), 0.0);
        let mut previous = f64::INFINITY;
        for &angle in &[0.0, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0] {
            let value = spot_cone_falloff(cosine(angle), 20.0, 40.0);
            assert!((0.0..=1.0).contains(&value), "angle={angle} value={value}");
            assert!(
                value <= previous + 1.0e-12,
                "falloff must be non-increasing at angle={angle}: {value} vs {previous}"
            );
            previous = value;
        }
        // Smoothstep midpoint exactly 0.5 at the angular midpoint in cosine space.
        let mid_cos = (cosine(20.0) + cosine(40.0)) * 0.5;
        assert!((spot_cone_falloff(mid_cos, 20.0, 40.0) - 0.5).abs() < 1.0e-12);
        // inner == outer is a hard cutoff.
        assert_eq!(spot_cone_falloff(cosine(29.0), 30.0, 30.0), 1.0);
        assert_eq!(spot_cone_falloff(cosine(31.0), 30.0, 30.0), 0.0);
        // Invalid geometry fails closed.
        assert_eq!(spot_cone_falloff(1.0, 50.0, 40.0), 0.0);
        assert_eq!(spot_cone_falloff(1.0, 0.0, 0.0), 0.0);
        assert_eq!(spot_cone_falloff(f64::NAN, 20.0, 40.0), 0.0);
    }

    #[test]
    fn point_and_spot_lights_add_ggx_radiance_by_direction_and_distance() {
        let material = local_shading_material();
        let lighting = local_shading_lighting();
        let point = |pos: [f64; 3], intensity: f64| PointLightPbr {
            pos,
            color: [1.0, 1.0, 1.0],
            intensity,
            range: 10.0,
        };
        let front = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[point([0.0, 0.0, 5.0], 1.0)],
            &[],
        );
        assert!(front.iter().all(|value| *value > 0.0), "got {front:?}");
        let behind = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[point([0.0, 0.0, -5.0], 1.0)],
            &[],
        );
        assert_eq!(behind, [0.0, 0.0, 0.0], "back-facing light must be dark");
        let brighter = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[point([0.0, 0.0, 5.0], 2.0)],
            &[],
        );
        assert!(brighter[0] > front[0], "2x intensity must be brighter");
        let closer = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[point([0.0, 0.0, 4.0], 1.0)],
            &[],
        );
        assert!(closer[0] > front[0], "closer point light must be brighter");
        let out_of_range = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[PointLightPbr {
                pos: [0.0, 0.0, 5.0],
                color: [1.0, 1.0, 1.0],
                intensity: 1.0,
                range: 2.0,
            }],
            &[],
        );
        assert_eq!(out_of_range, [0.0, 0.0, 0.0]);
        // Tinted point light tints the result.
        let red = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[PointLightPbr {
                pos: [0.0, 0.0, 5.0],
                color: [1.0, 0.0, 0.0],
                intensity: 1.0,
                range: 10.0,
            }],
            &[],
        );
        assert!(
            red[0] > 0.0 && red[1] == 0.0 && red[2] == 0.0,
            "got {red:?}"
        );

        let spot = |target: [f64; 3]| SpotLightPbr {
            pos: [0.0, 0.0, 5.0],
            target,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 10.0,
            inner_angle_deg: 10.0,
            outer_angle_deg: 20.0,
        };
        let lit = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[],
            &[spot([0.0, 0.0, 0.0])],
        );
        assert!(lit.iter().all(|value| *value > 0.0), "got {lit:?}");
        let off_axis = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[],
            &[spot([10.0, 0.0, 0.0])],
        );
        assert_eq!(off_axis, [0.0, 0.0, 0.0], "outside cone must be dark");
        // Empty local slices preserve the legacy directional+IBL result exactly.
        let legacy = shade_pbr(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
        );
        let delegated = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[],
            &[],
        );
        assert_eq!(legacy, delegated);
        // Textured entry point with an empty pool matches the untextured path.
        let pool = ResourcePoolV2::new();
        let textured = shade_pbr_textured_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            None,
            None,
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            &pool,
            1.0,
            &[point([0.0, 0.0, 5.0], 1.0)],
            &[spot([0.0, 0.0, 0.0])],
        );
        let combined = shade_pbr_with_local_lights(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 5.0],
            &material,
            &lighting,
            1.0,
            &[point([0.0, 0.0, 5.0], 1.0)],
            &[spot([0.0, 0.0, 0.0])],
        );
        assert_eq!(textured, combined);
    }

    #[test]
    fn screen_velocity_matches_pinhole_projection_and_rejects_behind_camera() {
        let camera_pos = [0.0, 0.0, 5.0];
        let right = [1.0, 0.0, 0.0];
        let true_up = [0.0, 1.0, 0.0];
        let forward = [0.0, 0.0, -1.0];
        let velocity = screen_velocity_px(
            camera_pos,
            right,
            true_up,
            forward,
            1.0,
            1.0,
            100,
            100,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        );
        assert_eq!(velocity, Some([10.0, 0.0]));
        let vertical = screen_velocity_px(
            camera_pos,
            right,
            true_up,
            forward,
            1.0,
            1.0,
            100,
            100,
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        );
        assert_eq!(vertical, Some([0.0, -10.0]));
        // Moving behind the camera or through it yields None.
        assert_eq!(
            screen_velocity_px(
                camera_pos,
                right,
                true_up,
                forward,
                1.0,
                1.0,
                100,
                100,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 5.0],
            ),
            None
        );
        assert_eq!(
            screen_velocity_px(
                camera_pos,
                right,
                true_up,
                forward,
                1.0,
                1.0,
                100,
                100,
                [0.0, 0.0, 6.0],
                [0.0, 0.0, 0.0],
            ),
            None
        );
        // Aspect ratio scales horizontal NDC.
        let aspect_velocity = screen_velocity_px(
            camera_pos,
            right,
            true_up,
            forward,
            1.0,
            2.0,
            100,
            100,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        );
        assert!(
            matches!(aspect_velocity, Some(v) if (v[0] - 5.0).abs() < 1.0e-9 && v[1].abs() < 1.0e-12),
            "got {aspect_velocity:?}"
        );
        let velocities = screen_velocities_px(
            camera_pos,
            right,
            true_up,
            forward,
            1.0,
            1.0,
            100,
            100,
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 6.0]],
            &[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        );
        assert_eq!(velocities, Ok(vec![Some([10.0, 0.0]), None]));
        assert!(
            screen_velocities_px(
                camera_pos,
                right,
                true_up,
                forward,
                1.0,
                1.0,
                100,
                100,
                &[[0.0, 0.0, 0.0]],
                &[],
            )
            .is_err()
        );
    }
}
