//! WGSL shader sources for the optional `wgpu` IR v0.2 executor.

pub(crate) const FS_HEADER: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(pts[idx], 0.0, 1.0);
    return out;
}

fn srgb_to_linear_scalar(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.04045) {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb_scalar(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.0031308) {
        return v * 12.92;
    }
    return clamp(1.055 * pow(v, 1.0 / 2.4) - 0.055, 0.0, 1.0);
}

fn load_px(t: texture_2d<f32>, c: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t));
    let cc = clamp(c, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(t, cc, 0);
}

fn pixel_coord(pos: vec4<f32>, dims: vec2<i32>) -> vec2<i32> {
    return clamp(vec2<i32>(floor(pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
}
"#;

pub(crate) const QUAD_SHADER: &str = r#"
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) params: vec4<f32>,
    @location(3) view_z: f32,
    @location(4) @interpolate(linear) velocity: vec2<f32>,
};

@vertex
fn vs_main(
    @location(0) clip: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) params: vec4<f32>,
    @location(4) velocity: vec2<f32>,
) -> VsOut {
    var out: VsOut;
    out.position = clip;
    out.uv = uv;
    out.tint = tint;
    out.params = params;
    out.view_z = clip.w;
    out.velocity = velocity;
    return out;
}

@group(0) @binding(0) var t_tex: texture_2d<f32>;
@group(0) @binding(1) var t_mask: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) depth_z: vec4<f32>,
    @location(2) velocity: vec4<f32>,
    @location(3) linear_hdr: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let tex = textureSample(t_tex, tex_sampler, in.uv);
    let mask_sample = textureSample(t_mask, tex_sampler, in.uv);
    let opacity = in.params.x;
    let mask_mode = in.params.y;
    let has_mask = in.params.z;
    let luma = 0.2126 * mask_sample.r + 0.7152 * mask_sample.g + 0.0722 * mask_sample.b;
    var factor = 1.0;
    if (has_mask > 0.5) {
        if (mask_mode < 0.5) {
            factor = mask_sample.a;
        } else if (mask_mode < 1.5) {
            factor = luma;
        } else if (mask_mode < 2.5) {
            factor = 1.0 - mask_sample.a;
        } else {
            factor = 1.0 - luma;
        }
    }
    let alpha = tex.a * in.tint.a * opacity * factor;
    if (alpha <= 1.0e-12) {
        discard;
    }
    let straight = tex.rgb * in.tint.rgb;
    var out: FsOut;
    out.color = vec4<f32>(straight * alpha, alpha);
    let z = clamp(in.view_z, 0.0, 65504.0);
    out.depth_z = vec4<f32>(z, z, z, 1.0);
    out.velocity = vec4<f32>(in.velocity, 0.0, 1.0);
    out.linear_hdr = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
}
"#;

pub(crate) const QUAD_BLEND_SHADER: &str = r#"
fn pixel_coord(pos: vec4<f32>, dims: vec2<i32>) -> vec2<i32> {
    return clamp(vec2<i32>(floor(pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
}

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) params: vec4<f32>,
    @location(3) view_z: f32,
    @location(4) @interpolate(linear) velocity: vec2<f32>,
};

@vertex
fn vs_main(
    @location(0) clip: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) params: vec4<f32>,
    @location(4) velocity: vec2<f32>,
) -> VsOut {
    var out: VsOut;
    out.position = clip;
    out.uv = uv;
    out.tint = tint;
    out.params = params;
    out.view_z = clip.w;
    out.velocity = velocity;
    return out;
}

@group(0) @binding(0) var t_tex: texture_2d<f32>;
@group(0) @binding(1) var t_mask: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;
@group(0) @binding(3) var t_dst: texture_2d<f32>;

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) depth_z: vec4<f32>,
    @location(2) velocity: vec4<f32>,
    @location(3) linear_hdr: vec4<f32>,
};

fn blend_channel(mode: i32, src: f32, dst: f32) -> f32 {
    if (mode == 1) {
        return src * dst;
    }
    if (mode == 2) {
        return 1.0 - (1.0 - src) * (1.0 - dst);
    }
    if (mode == 3) {
        if (dst < 0.5) {
            return 2.0 * src * dst;
        }
        return 1.0 - 2.0 * (1.0 - src) * (1.0 - dst);
    }
    if (mode == 7) {
        return abs(src - dst);
    }
    if (mode == 8) {
        return min(src + dst, 1.0);
    }
    return src;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let tex = textureSample(t_tex, tex_sampler, in.uv);
    let mask_sample = textureSample(t_mask, tex_sampler, in.uv);
    let dst_dims = vec2<i32>(textureDimensions(t_dst));
    let coord = pixel_coord(in.position, dst_dims);
    let dst = textureLoad(t_dst, coord, 0);
    let opacity = in.params.x;
    let mask_mode = in.params.y;
    let has_mask = in.params.z;
    let blend_mode = i32(in.params.w + 0.5);
    let luma = 0.2126 * mask_sample.r + 0.7152 * mask_sample.g + 0.0722 * mask_sample.b;
    var factor = 1.0;
    if (has_mask > 0.5) {
        if (mask_mode < 0.5) {
            factor = mask_sample.a;
        } else if (mask_mode < 1.5) {
            factor = luma;
        } else if (mask_mode < 2.5) {
            factor = 1.0 - mask_sample.a;
        } else {
            factor = 1.0 - luma;
        }
    }
    let src_a = clamp(tex.a * in.tint.a * opacity * factor, 0.0, 1.0);
    if (src_a <= 1.0e-12) {
        discard;
    }
    let src_straight = clamp(tex.rgb * in.tint.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let dst_a = clamp(dst.a, 0.0, 1.0);
    var dst_straight = vec3<f32>(0.0);
    if (dst_a > 1.0e-12) {
        dst_straight = dst.rgb / dst_a;
    }
    var out_premul = vec3<f32>(0.0);
    var out_a = 0.0;
    if (blend_mode == 4) {
        out_premul = src_straight * src_a * dst_a;
        out_a = src_a * dst_a;
    } else if (blend_mode == 5) {
        out_premul = src_straight * src_a * (1.0 - dst_a);
        out_a = src_a * (1.0 - dst_a);
    } else if (blend_mode == 6) {
        out_premul = dst.rgb * src_a;
        out_a = dst_a * src_a;
    } else {
        for (var ch = 0; ch < 3; ch = ch + 1) {
            let blended = blend_channel(blend_mode, src_straight[ch], dst_straight[ch]);
            out_premul[ch] = src_a * (1.0 - dst_a) * src_straight[ch]
                + src_a * dst_a * blended
                + (1.0 - src_a) * dst.rgb[ch];
        }
        out_a = clamp(src_a + dst_a * (1.0 - src_a), 0.0, 1.0);
    }
    var out: FsOut;
    out.color = vec4<f32>(
        clamp(out_premul.r, 0.0, 1.0),
        clamp(out_premul.g, 0.0, 1.0),
        clamp(out_premul.b, 0.0, 1.0),
        clamp(out_a, 0.0, 1.0),
    );
    let z = clamp(in.view_z, 0.0, 65504.0);
    out.depth_z = vec4<f32>(z, z, z, 1.0);
    out.velocity = vec4<f32>(in.velocity, 0.0, 1.0);
    out.linear_hdr = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
}
"#;

pub(crate) const COMPOSITE_TARGET_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // opacity, matte_mode, blend_mode, 0
@group(0) @binding(1) var t_src: texture_2d<f32>;
@group(0) @binding(2) var t_dst: texture_2d<f32>;

fn composite_blend_channel(mode: i32, src: f32, dst: f32) -> f32 {
    if (mode == 1) {
        return src * dst;
    }
    if (mode == 2) {
        return 1.0 - (1.0 - src) * (1.0 - dst);
    }
    if (mode == 3) {
        if (dst < 0.5) {
            return 2.0 * src * dst;
        }
        return 1.0 - 2.0 * (1.0 - src) * (1.0 - dst);
    }
    if (mode == 7) {
        return abs(src - dst);
    }
    if (mode == 8) {
        return min(src + dst, 1.0);
    }
    return src;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_dst));
    let c = pixel_coord(pos, dims);
    let src = textureLoad(t_src, c, 0);
    let dst = textureLoad(t_dst, c, 0);
    let opacity = p.x;
    let matte_mode = i32(p.y + 0.5);
    let blend_mode = i32(p.z + 0.5);
    let src_alpha = clamp(src.a, 0.0, 1.0);
    var src_straight = vec3<f32>(0.0);
    if (src_alpha > 1.0e-12) {
        src_straight = clamp(src.rgb / src_alpha, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let luma = 0.2126 * src_straight.r + 0.7152 * src_straight.g + 0.0722 * src_straight.b;
    var matte_factor = src_alpha;
    if (matte_mode == 1) {
        matte_factor = luma * src_alpha;
    } else if (matte_mode == 2) {
        matte_factor = 1.0 - src_alpha;
    } else if (matte_mode == 3) {
        matte_factor = (1.0 - luma) * src_alpha;
    }
    let src_eff_a = clamp(opacity * matte_factor, 0.0, 1.0);
    if (src_eff_a <= 0.0) {
        discard;
    }
    let dst_a = clamp(dst.a, 0.0, 1.0);
    var dst_straight = vec3<f32>(0.0);
    if (dst_a > 1.0e-12) {
        dst_straight = dst.rgb / dst_a;
    }
    var out_premul = vec3<f32>(0.0);
    var out_a = 0.0;
    if (blend_mode == 4) {
        out_premul = src_straight * src_eff_a * dst_a;
        out_a = src_eff_a * dst_a;
    } else if (blend_mode == 5) {
        out_premul = src_straight * src_eff_a * (1.0 - dst_a);
        out_a = src_eff_a * (1.0 - dst_a);
    } else if (blend_mode == 6) {
        out_premul = dst.rgb * src_eff_a;
        out_a = dst_a * src_eff_a;
    } else {
        for (var ch = 0; ch < 3; ch = ch + 1) {
            let blended = composite_blend_channel(blend_mode, src_straight[ch], dst_straight[ch]);
            out_premul[ch] = src_eff_a * (1.0 - dst_a) * src_straight[ch]
                + src_eff_a * dst_a * blended
                + (1.0 - src_eff_a) * dst.rgb[ch];
        }
        out_a = clamp(src_eff_a + dst_a * (1.0 - src_eff_a), 0.0, 1.0);
    }
    return vec4<f32>(
        clamp(out_premul.r, 0.0, 1.0),
        clamp(out_premul.g, 0.0, 1.0),
        clamp(out_premul.b, 0.0, 1.0),
        clamp(out_a, 0.0, 1.0),
    );
}
"#;

pub(crate) const COPY_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    return textureLoad(t0, c, 0);
}
"#;

pub(crate) const ACCUM_HDR_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t_prev: texture_2d<f32>;
@group(0) @binding(2) var t_sample: texture_2d<f32>;
@group(0) @binding(3) var t_linear: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_prev));
    let c = pixel_coord(pos, dims);
    let prev = textureLoad(t_prev, c, 0);
    let s = textureLoad(t_sample, c, 0);
    let lin = textureLoad(t_linear, c, 0);
    let bg = p.rgb;
    let w = p.a;
    var lin_out = bg;
    let coverage = clamp(lin.a, 0.0, 1.0);
    if (coverage > 1.0e-12) {
        lin_out = lin.rgb + bg * (1.0 - coverage);
    } else {
        let a = clamp(s.a, 0.0, 1.0);
        if (a > 1.0e-12) {
            let straight = clamp(s.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
            let lin_rgb = vec3<f32>(
                srgb_to_linear_scalar(straight.r),
                srgb_to_linear_scalar(straight.g),
                srgb_to_linear_scalar(straight.b),
            );
            lin_out = lin_rgb * a + bg * (1.0 - a);
        }
    }
    return vec4<f32>(prev.rgb + lin_out * w, prev.a + w);
}
"#;

pub(crate) const ACCUM_DEPTH_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t_prev: texture_2d<f32>;
@group(0) @binding(2) var t_depth: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_prev));
    let c = pixel_coord(pos, dims);
    let prev = textureLoad(t_prev, c, 0);
    let z = textureLoad(t_depth, c, 0).r;
    let w = p.x;
    if (z > 0.0 && z < 65000.0) {
        return vec4<f32>(prev.r + z * w, prev.g + w, 0.0, 1.0);
    }
    return vec4<f32>(prev.r, prev.g, 0.0, 1.0);
}
"#;

pub(crate) const AUTOFOCUS_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t_depth: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_depth));
    let w = u32(dims.x);
    let h = u32(dims.y);
    let win_w = min(w, max(1u, (w + 4u) / 5u));
    let win_h = min(h, max(1u, (h + 4u) / 5u));
    let x0 = (w - win_w) / 2u;
    let y0 = (h - win_h) / 2u;
    var best = 65504.0;
    for (var y = y0; y < y0 + win_h; y = y + 1u) {
        for (var x = x0; x < x0 + win_w; x = x + 1u) {
            let d = textureLoad(t_depth, vec2<i32>(i32(x), i32(y)), 0);
            if (d.g > 0.0) {
                let z = d.r / d.g;
                if (z > 0.0 && z < best) {
                    best = z;
                }
            }
        }
    }
    if (best >= 65504.0) {
        best = 0.0;
    }
    return vec4<f32>(best, best, best, 1.0);
}
"#;

pub(crate) const ACCUM_VELOCITY_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t_prev: texture_2d<f32>;
@group(0) @binding(2) var t_sample: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_prev));
    let c = pixel_coord(pos, dims);
    let prev = textureLoad(t_prev, c, 0);
    let s = textureLoad(t_sample, c, 0);
    let w = p.x;
    return vec4<f32>(prev.r + s.r * w, prev.g + s.g * w, 0.0, 1.0);
}
"#;

pub(crate) const COMPOSITE_VELOCITY_SHADER: &str = r#"
struct Params { a: vec4<f32> };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_src_color: texture_2d<f32>;
@group(0) @binding(2) var t_src_vel: texture_2d<f32>;
@group(0) @binding(3) var t_dst_vel: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_dst_vel));
    let c = pixel_coord(pos, dims);
    let src = textureLoad(t_src_color, c, 0);
    let sv = textureLoad(t_src_vel, c, 0);
    let dv = textureLoad(t_dst_vel, c, 0);
    let opacity = p.a.x;
    let matte_mode = i32(p.a.y + 0.5);
    let src_alpha = clamp(src.a, 0.0, 1.0);
    var src_straight = vec3<f32>(0.0);
    if (src_alpha > 1.0e-12) {
        src_straight = clamp(src.rgb / src_alpha, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let luma = 0.2126 * src_straight.r + 0.7152 * src_straight.g + 0.0722 * src_straight.b;
    var matte_factor = src_alpha;
    if (matte_mode == 1) {
        matte_factor = luma * src_alpha;
    } else if (matte_mode == 2) {
        matte_factor = 1.0 - src_alpha;
    } else if (matte_mode == 3) {
        matte_factor = (1.0 - luma) * src_alpha;
    }
    let src_eff_a = clamp(opacity * matte_factor, 0.0, 1.0);
    if (src_eff_a <= 0.0) {
        return dv;
    }
    return vec4<f32>(
        dv.r * (1.0 - src_eff_a) + sv.r * src_eff_a,
        dv.g * (1.0 - src_eff_a) + sv.g * src_eff_a,
        0.0,
        1.0,
    );
}
"#;

pub(crate) const VELOCITY_MOTION_BLUR_SHADER: &str = r#"
struct Params { a: vec4<f32> };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_vel: texture_2d<f32>;
@group(0) @binding(3) var hdr_sampler: sampler;

fn sample_hdr(sx: f32, sy: f32, dims_f: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(t_hdr, hdr_sampler, vec2<f32>(sx, sy) / dims_f, 0.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let dims_f = vec2<f32>(dims);
    let c = pixel_coord(pos, dims);
    let base = textureLoad(t_hdr, c, 0);
    let vel = textureLoad(t_vel, c, 0);
    let angle = p.a.x / 360.0;
    let phase = p.a.y / 360.0;
    let vx = vel.r;
    let vy = vel.g;
    let blur_len = length(vec2<f32>(vx * angle, vy * angle));
    if (blur_len <= 1.0e-6) {
        return base;
    }
    var taps = 32u;
    if (blur_len < 2.0) {
        taps = 8u;
    } else if (blur_len < 8.0) {
        taps = 16u;
    }
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < taps; k = k + 1u) {
        let s = phase + (f32(k) + 0.5) / f32(taps) * angle;
        let sx = f32(c.x) + 0.5 - vx * s;
        let sy = f32(c.y) + 0.5 - vy * s;
        acc = acc + sample_hdr(sx, sy, dims_f);
    }
    return acc / f32(taps);
}
"#;

pub(crate) const DOF_COC_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // focal_length_mm, sensor_width_mm, f_stop, max_coc_px
    b: vec4<f32>, // manual_focus_flag, focus_distance, 0, 0
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_depth: texture_2d<f32>;
@group(0) @binding(2) var t_focus: texture_2d<f32>;

fn coc_px(z: f32, focus: f32, width: f32) -> f32 {
    let f = p.a.x;
    let sensor = p.a.y;
    let fstop = p.a.z;
    let max_coc = p.a.w;
    if (fstop <= 0.0 || focus <= f || sensor <= 0.0 || width <= 0.0) {
        return 0.0;
    }
    let lens_term = abs((f * f) / (fstop * (focus - f)));
    var depth_term = 1.0;
    if (z < 1.0e29) {
        depth_term = abs((z - focus) / z);
    }
    return min(depth_term * lens_term * width / sensor, max_coc);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_depth));
    let c = pixel_coord(pos, dims);
    let d = textureLoad(t_depth, c, 0);
    var focus = p.b.y;
    if (p.b.x < 0.5) {
        focus = textureLoad(t_focus, vec2<i32>(0, 0), 0).r;
    }
    var radius = 0.0;
    if (focus > 0.0) {
        var z = 1.0e30;
        if (d.g > 0.0) {
            z = d.r / d.g;
        }
        radius = coc_px(z, focus, f32(dims.x));
    }
    // Pack CoC radius with the raw accumulated depth so the gather pass
    // performs a single neighbor load per tap.
    return vec4<f32>(radius, d.r, d.g, 1.0);
}
"#;

pub(crate) const DOF_MAX_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // half, horizontal(1)/vertical(0), 0, 0
@group(0) @binding(1) var t_coc: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_coc));
    let c = pixel_coord(pos, dims);
    let half = i32(p.x + 0.5);
    let horizontal = p.y > 0.5;
    var best = 0.0;
    for (var i = -half; i <= half; i = i + 1) {
        var idx = c;
        if (horizontal) {
            idx.x = clamp(c.x + i, 0, dims.x - 1);
        } else {
            idx.y = clamp(c.y + i, 0, dims.y - 1);
        }
        best = max(best, textureLoad(t_coc, idx, 0).r);
    }
    return vec4<f32>(best, 0.0, 0.0, 1.0);
}
"#;

pub(crate) const DOF_GATHER_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_packed: texture_2d<f32>;
@group(0) @binding(3) var t_reach: texture_2d<f32>;
@group(0) @binding(4) var hdr_sampler: sampler;

const GOLDEN_ANGLE: f32 = 2.39996323;

fn neighbor_at(c: vec2<i32>, dims: vec2<i32>) -> vec2<f32> {
    let cc = clamp(c, vec2<i32>(0), dims - vec2<i32>(1));
    let d = textureLoad(t_packed, cc, 0);
    let depth = select(1.0e30, d.g / d.b, d.b > 0.0);
    return vec2<f32>(d.r, depth);
}

fn sample_hdr(sx: f32, sy: f32, dims_f: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(t_hdr, hdr_sampler, vec2<f32>(sx, sy) / dims_f, 0.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let dims_f = vec2<f32>(dims);
    let c = pixel_coord(pos, dims);
    let center = textureLoad(t_hdr, c, 0);
    let center_packed = textureLoad(t_packed, c, 0);
    let center_radius = center_packed.r;
    let center_depth = select(1.0e30, center_packed.g / center_packed.b, center_packed.b > 0.0);
    let reach = textureLoad(t_reach, c, 0).r;
    let gather_radius = max(center_radius, reach);
    if (gather_radius < 0.5) {
        return center;
    }
    let center_sharp = center_radius < 0.5;
    var taps = 32u;
    if (gather_radius < 2.0) {
        taps = 8u;
    } else if (gather_radius < 6.0) {
        taps = 16u;
    }
    var acc = center;
    var weight_sum = 1.0;
    for (var k = 0u; k < taps; k = k + 1u) {
        let fraction = (f32(k) + 0.5) / f32(taps);
        let tap_radius = gather_radius * sqrt(fraction);
        let angle = f32(k) * GOLDEN_ANGLE;
        let sx = f32(c.x) + tap_radius * cos(angle);
        let sy = f32(c.y) + tap_radius * sin(angle);
        let nc = vec2<i32>(i32(floor(sx)), i32(floor(sy)));
        let neighbor = neighbor_at(nc, dims);
        let neighbor_radius = neighbor.x;
        let neighbor_depth = neighbor.y;
        var depth_rel = 0;
        if (neighbor_depth < 1.0e29 && center_depth < 1.0e29) {
            if (neighbor_depth > center_depth + 1.0e-3) {
                depth_rel = 1;
            } else if (neighbor_depth < center_depth - 1.0e-3) {
                depth_rel = -1;
            }
        } else if (neighbor_depth >= 1.0e29 && center_depth < 1.0e29) {
            depth_rel = 1;
        } else if (neighbor_depth < 1.0e29 && center_depth >= 1.0e29) {
            depth_rel = -1;
        }
        var weight = 0.0;
        if (center_sharp) {
            if (depth_rel < 0 && neighbor_radius > 0.0) {
                weight = clamp(1.0 - tap_radius / max(neighbor_radius, 1.0e-6), 0.0, 1.0);
            }
        } else if (depth_rel < 0) {
            if (neighbor_radius > 0.0) {
                weight = clamp(1.0 - tap_radius / max(neighbor_radius, 1.0e-6), 0.0, 1.0);
            }
        } else if (depth_rel > 0) {
            weight = clamp(neighbor_radius / max(tap_radius, 1.0e-6), 0.0, 1.0);
        } else {
            weight = clamp(neighbor_radius / max(tap_radius, 1.0e-6), 0.05, 1.0);
        }
        if (weight > 0.0) {
            acc = acc + sample_hdr(sx, sy, dims_f) * weight;
            weight_sum = weight_sum + weight;
        }
    }
    return acc / weight_sum;
}
"#;

pub(crate) const EXPOSURE_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let v = textureLoad(t0, pixel_coord(pos, dims), 0);
    let scale = pow(2.0, p.x);
    return vec4<f32>(v.rgb * scale, v.a);
}
"#;

pub(crate) const LENS_DISTORTION_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // k1, k2, cos4_vignette, fov_deg
@group(0) @binding(1) var t0: texture_2d<f32>;

fn lens_sample_bilinear(t: texture_2d<f32>, px: f32, py: f32, dims: vec2<i32>) -> vec4<f32> {
    let ix = px - 0.5;
    let iy = py - 0.5;
    let x0 = floor(ix);
    let y0 = floor(iy);
    let fx = ix - x0;
    let fy = iy - y0;
    let max_x = max(dims.x - 1, 0);
    let max_y = max(dims.y - 1, 0);
    let x0i = i32(x0);
    let y0i = i32(y0);
    let c00 = textureLoad(t, vec2<i32>(clamp(x0i, 0, max_x), clamp(y0i, 0, max_y)), 0);
    let c10 = textureLoad(t, vec2<i32>(clamp(x0i + 1, 0, max_x), clamp(y0i, 0, max_y)), 0);
    let c01 = textureLoad(t, vec2<i32>(clamp(x0i, 0, max_x), clamp(y0i + 1, 0, max_y)), 0);
    let c11 = textureLoad(t, vec2<i32>(clamp(x0i + 1, 0, max_x), clamp(y0i + 1, 0, max_y)), 0);
    let top = c00 + (c10 - c00) * fx;
    let bottom = c01 + (c11 - c01) * fx;
    return top + (bottom - top) * fy;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let center_px = textureLoad(t0, c, 0);
    let cx = f32(dims.x) * 0.5;
    let cy = f32(dims.y) * 0.5;
    let max_r = max(sqrt(cx * cx + cy * cy), 1.0e-9);
    let dx = pos.x - cx;
    let dy = pos.y - cy;
    let radius = sqrt(dx * dx + dy * dy);
    let r_norm = clamp(radius / max_r, 0.0, 1.0);
    let r2 = r_norm * r_norm;
    let k1 = p.x;
    let k2 = p.y;
    let cos4_vignette = p.z;
    var sample = center_px;
    if (k1 != 0.0 || k2 != 0.0) {
        let scale = 1.0 + k1 * r2 + k2 * r2 * r2;
        sample = lens_sample_bilinear(t0, cx + dx * scale, cy + dy * scale, dims);
    }
    if (cos4_vignette > 0.0) {
        let tan_half = tan(p.w * 0.5 * 0.017453292519943295);
        let denom = 1.0 + r2 * tan_half * tan_half;
        let cos4 = 1.0 / (denom * denom);
        let factor = 1.0 + cos4_vignette * (cos4 - 1.0);
        sample = vec4<f32>(sample.rgb * factor, sample.a);
    }
    return sample;
}
"#;

pub(crate) const BLOOM_BRIGHT_SHADER: &str = r#"
struct Params { a: vec4<f32> };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let v = textureLoad(t0, pixel_coord(pos, dims), 0);
    let threshold = p.a.x;
    let knee = p.a.y;
    let rgb = v.rgb;
    let luma = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
    var factor = 0.0;
    if (knee > 1.0e-12) {
        if (luma <= threshold - knee) {
            factor = 0.0;
        } else if (luma < threshold + knee) {
            let soft = luma - threshold + knee;
            let contribution = soft * soft / (4.0 * knee);
            factor = contribution / max(luma, 1.0e-12);
        } else {
            factor = (luma - threshold) / max(luma, 1.0e-12);
        }
    } else if (luma > threshold) {
        factor = (luma - threshold) / max(luma, 1.0e-12);
    }
    return vec4<f32>(rgb * factor, 1.0);
}
"#;

pub(crate) const SCALE_TEX_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    return textureLoad(t0, pixel_coord(pos, dims), 0) * p.x;
}
"#;

pub(crate) const GAUSSIAN_1D_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // radius, axis(0 horiz/1 vert), 0, 0
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let radius = p.x;
    let sigma = radius * 0.5;
    if (sigma <= 1.0e-9) {
        return textureLoad(t0, c, 0);
    }
    let half_f = min(ceil(3.0 * sigma), 192.0);
    let half = i32(half_f);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    var sum = 0.0;
    for (var i = -half; i <= half; i = i + 1) {
        let x = f32(i);
        sum = sum + exp(-(x * x) * inv2s2);
    }
    var acc = vec4<f32>(0.0);
    let horizontal = p.y < 0.5;
    for (var i = -half; i <= half; i = i + 1) {
        let x = f32(i);
        let w = exp(-(x * x) * inv2s2) / sum;
        var idx = c;
        if (horizontal) {
            idx.x = clamp(c.x + i, 0, dims.x - 1);
        } else {
            idx.y = clamp(c.y + i, 0, dims.y - 1);
        }
        acc = acc + textureLoad(t0, idx, 0) * w;
    }
    return acc;
}
"#;

pub(crate) const BOX_SCAN_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // offset, axis, 0, 0
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let offset = i32(p.x + 0.5);
    var acc = textureLoad(t0, c, 0);
    if (p.y < 0.5) {
        if (c.x >= offset) {
            acc = acc + textureLoad(t0, vec2<i32>(c.x - offset, c.y), 0);
        }
    } else {
        if (c.y >= offset) {
            acc = acc + textureLoad(t0, vec2<i32>(c.x, c.y - offset), 0);
        }
    }
    return acc;
}
"#;

pub(crate) const BOX_FINISH_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // half, axis, 0, 0
@group(0) @binding(1) var t_prefix: texture_2d<f32>;
@group(0) @binding(2) var t_orig: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_prefix));
    let c = pixel_coord(pos, dims);
    let half = i32(p.x + 0.5);
    let horizontal = p.y < 0.5;
    let len = select(dims.y, dims.x, horizontal);
    let center = select(c.y, c.x, horizontal);
    let left = center - half;
    let right = center + half;
    let l = max(left, 0);
    let r = min(right, len - 1);
    let coord_r = select(vec2<i32>(c.x, r), vec2<i32>(r, c.y), horizontal);
    var sum = textureLoad(t_prefix, coord_r, 0);
    if (l > 0) {
        let coord_l = select(vec2<i32>(c.x, l - 1), vec2<i32>(l - 1, c.y), horizontal);
        sum = sum - textureLoad(t_prefix, coord_l, 0);
    }
    if (left < 0) {
        let count = f32(-left);
        let coord_first = select(vec2<i32>(c.x, 0), vec2<i32>(0, c.y), horizontal);
        sum = sum + textureLoad(t_orig, coord_first, 0) * count;
    }
    if (right >= len) {
        let count = f32(right - (len - 1));
        let coord_last = select(vec2<i32>(c.x, len - 1), vec2<i32>(len - 1, c.y), horizontal);
        sum = sum + textureLoad(t_orig, coord_last, 0) * count;
    }
    return sum / f32(2 * half + 1);
}
"#;

pub(crate) const GLOW_BRIGHT_SHADER: &str = r#"
struct Params { a: vec4<f32>, b: vec4<f32> };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let pixel = textureLoad(t0, pixel_coord(pos, dims), 0);
    let alpha = clamp(pixel.a, 0.0, 1.0);
    if (alpha <= 1.0e-12) {
        return vec4<f32>(0.0);
    }
    let color = clamp(pixel.rgb / alpha, vec3<f32>(0.0), vec3<f32>(1.0));
    let luma = 0.2126 * color.r + 0.7152 * color.g + 0.0722 * color.b;
    let threshold = p.a.x;
    let softness = p.a.y;
    let lo = clamp(threshold * (1.0 - softness), 0.0, 1.0);
    let denom = max(threshold - lo, 1.0e-9);
    let t = clamp((luma - lo) / denom, 0.0, 1.0);
    let bright = t * t * (3.0 - 2.0 * t);
    if (bright <= 0.0) {
        return vec4<f32>(0.0);
    }
    let has_tint = p.b.a > 0.5;
    let source = select(color, p.b.rgb, has_tint);
    let weight = bright * alpha;
    return vec4<f32>(source * weight, weight);
}
"#;

pub(crate) const GLOW_COMBINE_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t_orig: texture_2d<f32>;
@group(0) @binding(2) var t_halo: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_orig));
    let c = pixel_coord(pos, dims);
    let pixel = textureLoad(t_orig, c, 0);
    let halo = textureLoad(t_halo, c, 0);
    let intensity = p.x;
    let added_alpha = clamp(halo.a * intensity, 0.0, 1.0);
    let alpha = clamp(pixel.a, 0.0, 1.0);
    return vec4<f32>(
        clamp(pixel.rgb + halo.rgb * intensity, vec3<f32>(0.0), vec3<f32>(1.0)),
        clamp(alpha + added_alpha * (1.0 - alpha), 0.0, 1.0),
    );
}
"#;

pub(crate) const HAZE_EMISSION_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // spillage, 0, 0, 0
@group(0) @binding(1) var t0: texture_2d<f32>;

fn smoothstep01(edge0: f32, edge1: f32, value: f32) -> f32 {
    let denom = edge1 - edge0;
    if (abs(denom) <= 1.0e-15) {
        if (value >= edge1) {
            return 1.0;
        }
        return 0.0;
    }
    let t = clamp((value - edge0) / denom, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims_i = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims_i);
    let dims = vec2<f32>(dims_i);
    let px = (f32(c.x) + 0.5) / dims.x;
    let py = (f32(c.y) + 0.5) / dims.y;
    let pixel = textureLoad(t0, c, 0);
    let alpha = clamp(pixel.a, 0.0, 1.0);
    if (alpha <= 1.0e-12) {
        return vec4<f32>(0.0);
    }
    let straight = clamp(pixel.rgb / alpha, vec3<f32>(0.0), vec3<f32>(1.0));
    let brightness = 0.2126 * straight.r + 0.7152 * straight.g + 0.0722 * straight.b;
    let spill = clamp(p.x, 0.0, 1.0);
    let band = 0.015 + 0.65 * spill;
    let spill4 = spill * spill * spill * spill;
    let edge_distance = max(min(min(px, 1.0 - px), min(py, 1.0 - py)), 0.0);
    let edge_light = 1.0 - smoothstep01(0.0, band, edge_distance);
    let admission = edge_light + (1.0 - edge_light) * spill4;
    let weight = brightness * admission;
    return vec4<f32>(pixel.rgb * weight, 0.0);
}
"#;

pub(crate) const HAZE_APPLY_SHADER: &str = r#"
struct Params { a: vec4<f32>, b: vec4<f32> };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_orig: texture_2d<f32>;
@group(0) @binding(2) var t_emission: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_orig));
    let c = pixel_coord(pos, dims);
    let base = textureLoad(t_orig, c, 0);
    let alpha = clamp(base.a, 0.0, 1.0);
    if (alpha <= 1.0e-12) {
        return base;
    }
    let emission = textureLoad(t_emission, c, 0);
    let direct = emission.rgb * p.a.z;
    var reflected = vec3<f32>(0.0);
    if (p.a.y > 0.5) {
        let mirror_y = dims.y - 1 - c.y;
        let mirrored = textureLoad(t_emission, vec2<i32>(c.x, mirror_y), 0);
        reflected = mirrored.rgb * p.a.w * p.b.rgb;
    }
    let strength = p.a.x;
    let straight_base = clamp(base.rgb / alpha, vec3<f32>(0.0), vec3<f32>(1.0));
    var out_straight = vec3<f32>(0.0);
    for (var ch = 0; ch < 3; ch = ch + 1) {
        let energy = max((direct[ch] + reflected[ch]) * strength, 0.0);
        let light = 1.0 - exp(-energy);
        let value = straight_base[ch] + (1.0 - straight_base[ch]) * light;
        out_straight[ch] = clamp(value, 0.0, 1.0);
    }
    return vec4<f32>(out_straight * alpha, alpha);
}
"#;

pub(crate) const HUE_SAT_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // hue, saturation, lightness, 0
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let pixel = textureLoad(t0, pixel_coord(pos, dims), 0);
    let alpha = pixel.a;
    if (alpha <= 0.0) {
        return pixel;
    }
    let color = pixel.rgb / alpha;
    let hue_rad = p.x * 0.017453292519943295;
    let sin_h = sin(hue_rad);
    let cos_h = cos(hue_rad);
    let m00 = 0.299 + 0.701 * cos_h + 0.168 * sin_h;
    let m01 = 0.587 - 0.587 * cos_h + 0.330 * sin_h;
    let m02 = 0.114 - 0.114 * cos_h - 0.497 * sin_h;
    let m10 = 0.299 - 0.299 * cos_h - 0.328 * sin_h;
    let m11 = 0.587 + 0.413 * cos_h + 0.035 * sin_h;
    let m12 = 0.114 - 0.114 * cos_h + 0.292 * sin_h;
    let m20 = 0.299 - 0.300 * cos_h + 1.250 * sin_h;
    let m21 = 0.587 - 0.588 * cos_h - 1.050 * sin_h;
    let m22 = 0.114 + 0.886 * cos_h - 0.203 * sin_h;
    let rotated = vec3<f32>(
        m00 * color.r + m01 * color.g + m02 * color.b,
        m10 * color.r + m11 * color.g + m12 * color.b,
        m20 * color.r + m21 * color.g + m22 * color.b,
    );
    let luma = 0.2126 * rotated.r + 0.7152 * rotated.g + 0.0722 * rotated.b;
    let saturation = p.y;
    let lightness = p.z;
    var out_rgb = vec3<f32>(0.0);
    for (var ch = 0; ch < 3; ch = ch + 1) {
        let saturated = luma + (rotated[ch] - luma) * saturation;
        var value = saturated;
        if (lightness >= 0.0) {
            value = saturated + (1.0 - saturated) * lightness;
        } else {
            value = saturated * (1.0 + lightness);
        }
        out_rgb[ch] = clamp(value, 0.0, 1.0) * alpha;
    }
    return vec4<f32>(out_rgb, alpha);
}
"#;

pub(crate) const INVERT_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let pixel = textureLoad(t0, pixel_coord(pos, dims), 0);
    let alpha = pixel.a;
    if (alpha <= 0.0) {
        return pixel;
    }
    let color = pixel.rgb / alpha;
    let amount = p.x;
    var out_rgb = vec3<f32>(0.0);
    for (var ch = 0; ch < 3; ch = ch + 1) {
        let inverted = color[ch] + amount * (1.0 - 2.0 * color[ch]);
        out_rgb[ch] = clamp(inverted, 0.0, 1.0) * alpha;
    }
    return vec4<f32>(out_rgb, alpha);
}
"#;

pub(crate) const FILM_GRAIN_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // amount, bitcast frame seed, 0, 0
@group(0) @binding(1) var t0: texture_2d<f32>;

fn grain_mix32(value: u32) -> u32 {
    var v = value;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

fn grain_unit(seed: u32, x: u32, y: u32) -> f32 {
    var h = grain_mix32(x ^ 0x9e3779b9u);
    h = grain_mix32(h ^ y);
    h = grain_mix32(h ^ seed);
    return f32(h & 0x00ffffffu) / 16777215.0;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let pixel = textureLoad(t0, c, 0);
    let alpha = pixel.a;
    if (alpha <= 0.0) {
        return pixel;
    }
    let amount = p.x;
    let seed = bitcast<u32>(p.y);
    let color = pixel.rgb / alpha;
    let unit = grain_unit(seed, u32(c.x), u32(c.y));
    let delta = (unit * 2.0 - 1.0) * amount;
    var out_rgb = vec3<f32>(0.0);
    for (var ch = 0; ch < 3; ch = ch + 1) {
        out_rgb[ch] = clamp(color[ch] + delta, 0.0, 1.0) * alpha;
    }
    return vec4<f32>(out_rgb, alpha);
}
"#;

pub(crate) const CHROMATIC_ABERRATION_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // strength, 0, 0, 0
@group(0) @binding(1) var t0: texture_2d<f32>;

fn sample_bilinear(t: texture_2d<f32>, px: f32, py: f32, dims: vec2<i32>) -> vec4<f32> {
    let ix = px - 0.5;
    let iy = py - 0.5;
    let x0 = floor(ix);
    let y0 = floor(iy);
    let fx = ix - x0;
    let fy = iy - y0;
    let max_x = max(dims.x - 1, 0);
    let max_y = max(dims.y - 1, 0);
    let x0i = i32(x0);
    let y0i = i32(y0);
    let c00 = textureLoad(t0, vec2<i32>(clamp(x0i, 0, max_x), clamp(y0i, 0, max_y)), 0);
    let c10 = textureLoad(t0, vec2<i32>(clamp(x0i + 1, 0, max_x), clamp(y0i, 0, max_y)), 0);
    let c01 = textureLoad(t0, vec2<i32>(clamp(x0i, 0, max_x), clamp(y0i + 1, 0, max_y)), 0);
    let c11 = textureLoad(t0, vec2<i32>(clamp(x0i + 1, 0, max_x), clamp(y0i + 1, 0, max_y)), 0);
    let top = c00 + (c10 - c00) * fx;
    let bottom = c01 + (c11 - c01) * fx;
    return top + (bottom - top) * fy;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let center = textureLoad(t0, c, 0);
    let alpha = clamp(center.a, 0.0, 1.0);
    let strength = p.x;
    let cx = f32(dims.x) * 0.5;
    let cy = f32(dims.y) * 0.5;
    let max_r = max(sqrt(cx * cx + cy * cy), 1.0e-9);
    let dx = pos.x - cx;
    let dy = pos.y - cy;
    let radius = sqrt(dx * dx + dy * dy);
    let shift = strength * clamp(radius / max_r, 0.0, 1.0);
    let red = sample_bilinear(t0, cx + dx * (1.0 + shift), cy + dy * (1.0 + shift), dims);
    let blue = sample_bilinear(t0, cx + dx * (1.0 - shift), cy + dy * (1.0 - shift), dims);
    var red_straight = 0.0;
    if (red.a > 1.0e-12) {
        red_straight = clamp(red.r / red.a, 0.0, 1.0);
    }
    var blue_straight = 0.0;
    if (blue.a > 1.0e-12) {
        blue_straight = clamp(blue.b / blue.a, 0.0, 1.0);
    }
    return vec4<f32>(red_straight * alpha, center.g, blue_straight * alpha, alpha);
}
"#;

pub(crate) const TURBULENT_DISPLACE_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // frequency, octaves, persistence, amplitude_px
    b: vec4<f32>, // cycles, bitcast seed_x, bitcast seed_y, 0
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

fn turb_mix32(value: u32) -> u32 {
    var v = value;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

fn turb_unit(x: u32, y: u32, seed: u32) -> f32 {
    var h = turb_mix32(x ^ 0x9e3779b9u);
    h = turb_mix32(h ^ y);
    h = turb_mix32(h ^ seed);
    return f32(h & 0x00ffffffu) / 16777215.0;
}

fn turb_value_noise(x: f32, y: f32, seed: u32) -> f32 {
    let x0f = floor(x);
    let y0f = floor(y);
    let fx = x - x0f;
    let fy = y - y0f;
    let x0 = bitcast<u32>(i32(x0f));
    let y0 = bitcast<u32>(i32(y0f));
    let x1 = x0 + 1u;
    let y1 = y0 + 1u;
    let n00 = turb_unit(x0, y0, seed);
    let n10 = turb_unit(x1, y0, seed);
    let n01 = turb_unit(x0, y1, seed);
    let n11 = turb_unit(x1, y1, seed);
    let u = fx * fx * (3.0 - 2.0 * fx);
    let v = fy * fy * (3.0 - 2.0 * fy);
    let top = n00 + (n10 - n00) * u;
    let bottom = n01 + (n11 - n01) * u;
    return top + (bottom - top) * v;
}

fn turb_fbm(x: f32, y: f32, seed: u32, frequency: f32, octaves: u32, persistence: f32) -> f32 {
    var sum = 0.0;
    var norm = 0.0;
    var amp = 1.0;
    var freq = frequency;
    for (var i: u32 = 0u; i < octaves; i = i + 1u) {
        sum = sum + amp * turb_value_noise(x * freq, y * freq, seed);
        norm = norm + amp;
        amp = amp * persistence;
        freq = freq * 2.0;
    }
    if (norm > 0.0) {
        return sum / norm;
    }
    return 0.0;
}

fn turb_sample_bilinear(t: texture_2d<f32>, px: f32, py: f32, dims: vec2<i32>) -> vec4<f32> {
    let ix = px - 0.5;
    let iy = py - 0.5;
    let x0 = floor(ix);
    let y0 = floor(iy);
    let fx = ix - x0;
    let fy = iy - y0;
    let max_x = max(dims.x - 1, 0);
    let max_y = max(dims.y - 1, 0);
    let x0i = i32(x0);
    let y0i = i32(y0);
    let c00 = textureLoad(t, vec2<i32>(clamp(x0i, 0, max_x), clamp(y0i, 0, max_y)), 0);
    let c10 = textureLoad(t, vec2<i32>(clamp(x0i + 1, 0, max_x), clamp(y0i, 0, max_y)), 0);
    let c01 = textureLoad(t, vec2<i32>(clamp(x0i, 0, max_x), clamp(y0i + 1, 0, max_y)), 0);
    let c11 = textureLoad(t, vec2<i32>(clamp(x0i + 1, 0, max_x), clamp(y0i + 1, 0, max_y)), 0);
    let top = c00 + (c10 - c00) * fx;
    let bottom = c01 + (c11 - c01) * fx;
    return top + (bottom - top) * fy;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let dims_f = vec2<f32>(f32(dims.x), f32(dims.y));
    let frequency = p.a.x;
    let octaves = u32(p.a.y);
    let persistence = p.a.z;
    let amplitude_px = p.a.w;
    let cycles = p.b.x;
    let seed_x = bitcast<u32>(p.b.y);
    let seed_y = bitcast<u32>(p.b.z);
    let u = pos.x / dims_f.x;
    let v = pos.y / dims_f.y;
    let nx = turb_fbm(u, v + cycles, seed_x, frequency, octaves, persistence);
    let ny = turb_fbm(u + cycles, v, seed_y, frequency, octaves, persistence);
    let dx = (nx * 2.0 - 1.0) * amplitude_px;
    let dy = (ny * 2.0 - 1.0) * amplitude_px;
    return turb_sample_bilinear(t0, pos.x + dx, pos.y + dy, dims);
}
"#;

pub(crate) const SHARPEN_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // amount, 0, 0, 0
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let center = textureLoad(t0, c, 0);
    let left = textureLoad(t0, vec2<i32>(max(c.x - 1, 0), c.y), 0);
    let right = textureLoad(t0, vec2<i32>(min(c.x + 1, dims.x - 1), c.y), 0);
    let up = textureLoad(t0, vec2<i32>(c.x, max(c.y - 1, 0)), 0);
    let down = textureLoad(t0, vec2<i32>(c.x, min(c.y + 1, dims.y - 1)), 0);
    let factor = p.x / 100.0;
    let neighbor_avg = 0.25 * (left + right + up + down);
    return clamp(center + factor * (center - neighbor_avg), vec4<f32>(0.0), vec4<f32>(1.0));
}
"#;

pub(crate) const UNSHARP_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // amount, threshold, 0, 0
@group(0) @binding(1) var t_orig: texture_2d<f32>;
@group(0) @binding(2) var t_blur: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_orig));
    let c = pixel_coord(pos, dims);
    let pixel = textureLoad(t_orig, c, 0);
    let blur = textureLoad(t_blur, c, 0);
    let factor = p.x / 100.0;
    let threshold = p.y;
    let diff = pixel - blur;
    let adjusted = clamp(pixel + factor * diff, vec4<f32>(0.0), vec4<f32>(1.0));
    return select(pixel, adjusted, abs(diff) >= vec4<f32>(threshold));
}
"#;

pub(crate) const COLOR_GRADE_HDR_SHADER: &str = r#"
struct Params {
    lift: vec4<f32>,
    gamma: vec4<f32>,
    gain: vec4<f32>,
    offset: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;

fn grade_channel(x: f32, lift: f32, gamma: f32, gain: f32, offset: f32) -> f32 {
    let lifted = x * (1.0 - lift) + lift;
    let nonneg = max(lifted, 0.0);
    var shaped = nonneg;
    if (abs(gamma - 1.0) > 1.0e-6) {
        shaped = pow(nonneg, 1.0 / gamma);
    }
    return shaped * gain + offset;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let px = textureLoad(t_hdr, pixel_coord(pos, dims), 0);
    let rgb = vec3<f32>(
        grade_channel(px.r, p.lift.x, p.gamma.x, p.gain.x, p.offset.x),
        grade_channel(px.g, p.lift.y, p.gamma.y, p.gain.y, p.offset.y),
        grade_channel(px.b, p.lift.z, p.gamma.z, p.gain.z, p.offset.z),
    );
    return vec4<f32>(rgb, px.a);
}
"#;

pub(crate) const LUT3D_HDR_SHADER: &str = r#"
struct Params {
    lo: vec4<f32>,
    hi: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_lut: texture_3d<f32>;

fn lut_fetch(coord: vec3<i32>) -> vec3<f32> {
    return textureLoad(t_lut, coord, 0).rgb;
}

fn lerp3(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    return vec3<f32>(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
    );
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let px = textureLoad(t_hdr, pixel_coord(pos, dims), 0);
    let lo = p.lo.xyz;
    let hi = p.hi.xyz;
    let range = hi - lo;
    let norm = clamp((px.rgb - lo) / range, vec3<f32>(0.0), vec3<f32>(1.0));
    let lut_dims = vec3<i32>(textureDimensions(t_lut));
    let last = f32(lut_dims.x - 1);
    let coords = norm * last;
    let lo_i = vec3<i32>(floor(coords));
    let hi_i = min(lo_i + vec3<i32>(1), lut_dims - vec3<i32>(1));
    let frac = coords - vec3<f32>(lo_i);
    let c000 = lut_fetch(vec3<i32>(lo_i.x, lo_i.y, lo_i.z));
    let c100 = lut_fetch(vec3<i32>(hi_i.x, lo_i.y, lo_i.z));
    let c010 = lut_fetch(vec3<i32>(lo_i.x, hi_i.y, lo_i.z));
    let c110 = lut_fetch(vec3<i32>(hi_i.x, hi_i.y, lo_i.z));
    let c001 = lut_fetch(vec3<i32>(lo_i.x, lo_i.y, hi_i.z));
    let c101 = lut_fetch(vec3<i32>(hi_i.x, lo_i.y, hi_i.z));
    let c011 = lut_fetch(vec3<i32>(lo_i.x, hi_i.y, hi_i.z));
    let c111 = lut_fetch(vec3<i32>(hi_i.x, hi_i.y, hi_i.z));
    let c00 = lerp3(c000, c100, frac.x);
    let c10 = lerp3(c010, c110, frac.x);
    let c01 = lerp3(c001, c101, frac.x);
    let c11 = lerp3(c011, c111, frac.x);
    var mapped = vec3<f32>(0.0);
    if (p.hi.w > 0.5) {
        var c1v = c100;
        var c2v = c110;
        var f1 = frac.x;
        var f2 = frac.y;
        var f3 = frac.z;
        if (frac.x >= frac.y) {
            if (frac.y >= frac.z) {
                c1v = c100; c2v = c110; f1 = frac.x; f2 = frac.y; f3 = frac.z;
            } else if (frac.x >= frac.z) {
                c1v = c100; c2v = c101; f1 = frac.x; f2 = frac.z; f3 = frac.y;
            } else {
                c1v = c001; c2v = c101; f1 = frac.z; f2 = frac.x; f3 = frac.y;
            }
        } else if (frac.z >= frac.y) {
            c1v = c001; c2v = c011; f1 = frac.z; f2 = frac.y; f3 = frac.x;
        } else if (frac.z >= frac.x) {
            c1v = c010; c2v = c011; f1 = frac.y; f2 = frac.z; f3 = frac.x;
        } else {
            c1v = c010; c2v = c110; f1 = frac.y; f2 = frac.x; f3 = frac.z;
        }
        mapped = c000 + (c1v - c000) * f1 + (c2v - c1v) * f2 + (c111 - c2v) * f3;
    } else {
        let c0 = lerp3(c00, c10, frac.y);
        let c1 = lerp3(c01, c11, frac.y);
        mapped = lerp3(c0, c1, frac.z);
    }
    let mixed = px.rgb + (mapped - px.rgb) * p.lo.w;
    return vec4<f32>(mixed, px.a);
}
"#;

pub(crate) const CURVES_HDR_SHADER: &str = r#"
struct Params {
    mode: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_curve: texture_2d<f32>;

fn lookup_curve(x: f32) -> vec4<f32> {
    let dims = textureDimensions(t_curve);
    let n = i32(dims.x);
    let clamped = clamp(x, 0.0, 1.0);
    let pos = clamped * f32(n - 1);
    let base = min(i32(floor(pos)), n - 2);
    let frac = pos - f32(base);
    let a = textureLoad(t_curve, vec2<i32>(base, 0), 0);
    let b = textureLoad(t_curve, vec2<i32>(base + 1, 0), 0);
    return a + (b - a) * frac;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let px = textureLoad(t_hdr, pixel_coord(pos, dims), 0);
    let rgb = vec3<f32>(
        lookup_curve(px.r).x,
        lookup_curve(px.g).y,
        lookup_curve(px.b).z,
    );
    var out_rgb = rgb;
    if (p.mode.x > 0.5) {
        let luma = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
        let mapped_luma = lookup_curve(luma).w;
        if (luma > 1.0e-12) {
            let scale = mapped_luma / luma;
            out_rgb = rgb * scale;
        } else {
            out_rgb = vec3<f32>(mapped_luma, mapped_luma, mapped_luma);
        }
    }
    return vec4<f32>(out_rgb, px.a);
}
"#;

pub(crate) const TONEMAP_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // mode
@group(0) @binding(1) var t0: texture_2d<f32>;

fn tone_reinhard(x: f32) -> f32 {
    let v = max(x, 0.0);
    return v / (1.0 + v);
}

fn tone_aces(x: f32) -> f32 {
    let v = max(x, 0.0);
    let num = v * (2.51 * v + 0.03);
    let den = v * (2.43 * v + 0.59) + 0.14;
    return clamp(num / den, 0.0, 1.0);
}

fn tone_agx_channel(x: f32) -> f32 {
    return clamp(x, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let px = textureLoad(t0, pixel_coord(pos, dims), 0);
    let mode = i32(p.x + 0.5);
    var mapped = vec3<f32>(0.0);
    if (mode == 0) {
        mapped = clamp(px.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mode == 1) {
        mapped = vec3<f32>(tone_reinhard(px.r), tone_reinhard(px.g), tone_reinhard(px.b));
    } else if (mode == 2) {
        mapped = vec3<f32>(tone_aces(px.r), tone_aces(px.g), tone_aces(px.b));
    } else {
        // AgX log-encoded inset/sigmoid/outset (approximate but deterministic).
        let inset = vec3<f32>(
            0.842479 * px.r + 0.0784336 * px.g + 0.0792237 * px.b,
            0.0423282 * px.r + 0.8784686 * px.g + 0.0791661 * px.b,
            0.0423757 * px.r + 0.0784336 * px.g + 0.8791430 * px.b,
        );
        let min_ev = -12.47393;
        let max_ev = 4.026069;
        let l = vec3<f32>(
            log2(max(inset.r, 1.0e-10)),
            log2(max(inset.g, 1.0e-10)),
            log2(max(inset.b, 1.0e-10)),
        );
        let n = clamp((l - vec3<f32>(min_ev)) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
        let e = n * n * (3.0 - 2.0 * n);
        mapped = vec3<f32>(
            1.196879 * e.r - 0.0980209 * e.g - 0.0990297 * e.b,
            -0.0528969 * e.r + 1.151903 * e.g - 0.0989612 * e.b,
            -0.0529716 * e.r - 0.0980435 * e.g + 1.151074 * e.b,
        );
        mapped = clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let out_rgb = vec3<f32>(
        linear_to_srgb_scalar(mapped.r),
        linear_to_srgb_scalar(mapped.g),
        linear_to_srgb_scalar(mapped.b),
    );
    return vec4<f32>(out_rgb, 1.0);
}
"#;

pub(crate) const BLOOM_DOWNSAMPLE_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // src_len, dst_len, axis(0 horiz/1 vert)
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let horizontal = p.z < 0.5;
    let src_len = p.x;
    let dst_len = p.y;
    let scale = src_len / max(dst_len, 1.0);
    let dst_coord = select(c.y, c.x, horizontal);
    let start = f32(dst_coord) * scale;
    let end = (f32(dst_coord) + 1.0) * scale;
    let first = i32(floor(start));
    let last = min(i32(ceil(end)), i32(src_len));
    var acc = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var s = first; s < last; s = s + 1) {
        let fs = f32(s);
        let overlap = max(0.0, min(end, fs + 1.0) - max(start, fs));
        if (overlap > 0.0) {
            var idx = c;
            if (horizontal) {
                idx.x = s;
            } else {
                idx.y = s;
            }
            acc = acc + textureLoad(t0, clamp(idx, vec2<i32>(0), dims - vec2<i32>(1)), 0) * overlap;
            weight_sum = weight_sum + overlap;
        }
    }
    if (weight_sum > 0.0) {
        acc = acc / weight_sum;
    }
    return acc;
}
"#;

pub(crate) const BLOOM_UPSAMPLE_ADD_SHADER: &str = r#"
struct Params { a: vec4<f32>, b: vec4<f32> };
@group(0) @binding(0) var<uniform> p: Params; // a: src_w, src_h, weight, 0; b: out_w, out_h, 0,0
@group(0) @binding(1) var t_sum: texture_2d<f32>;
@group(0) @binding(2) var t_level: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let sum_dims = vec2<i32>(textureDimensions(t_sum));
    let c = pixel_coord(pos, sum_dims);
    let prev = textureLoad(t_sum, c, 0);
    let src_w = p.a.x;
    let src_h = p.a.y;
    let out_w = p.b.x;
    let out_h = p.b.y;
    let src_x = (f32(c.x) + 0.5) * src_w / out_w - 0.5;
    let src_y = (f32(c.y) + 0.5) * src_h / out_h - 0.5;
    let fx = clamp(src_x, 0.0, src_w - 1.0);
    let fy = clamp(src_y, 0.0, src_h - 1.0);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, i32(src_w) - 1);
    let y1 = min(y0 + 1, i32(src_h) - 1);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let p00 = textureLoad(t_level, vec2<i32>(x0, y0), 0);
    let p10 = textureLoad(t_level, vec2<i32>(x1, y0), 0);
    let p01 = textureLoad(t_level, vec2<i32>(x0, y1), 0);
    let p11 = textureLoad(t_level, vec2<i32>(x1, y1), 0);
    let top = p00 * (1.0 - tx) + p10 * tx;
    let bottom = p01 * (1.0 - tx) + p11 * tx;
    let sample = top * (1.0 - ty) + bottom * ty;
    return prev + sample * p.a.z;
}
"#;

pub(crate) const BLOOM_COMBINE_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // intensity
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_bloom: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let c = pixel_coord(pos, dims);
    let hdr = textureLoad(t_hdr, c, 0);
    let bloom = textureLoad(t_bloom, c, 0);
    return vec4<f32>(hdr.rgb + bloom.rgb * p.x, hdr.a);
}
"#;

pub(crate) const SHADOW_SHADER: &str = r#"
struct ShadowOut {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs_shadow(@location(0) clip: vec4<f32>) -> ShadowOut {
    var out: ShadowOut;
    out.position = clip;
    return out;
}
"#;

pub(crate) const MESH_SHADER: &str = r#"
const PBR_PI: f32 = 3.141592653589793;
const PBR_SHADOW_BIAS: f32 = 0.0025;
const PBR_SHADOW_NORMAL_OFFSET: f32 = 0.02;
const ENV_IRRADIANCE_SIZE: u32 = 16u;
const ENV_PREFILTER_SIZE: u32 = 16u;
const ENV_PREFILTER_LEVELS: u32 = 5u;
const ENV_BRDF_SIZE: u32 = 16u;

struct MeshUniforms {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    camera_pos: vec4<f32>,
    ambient: vec4<f32>,
    dir_dir: vec4<f32>,
    dir_color: vec4<f32>,
    basis_right: vec4<f32>,
    basis_up: vec4<f32>,
    basis_fwd: vec4<f32>,
    bounds: vec4<f32>,
    tex_flags: vec4<f32>,
    env_params: vec4<f32>,
    light_counts: vec4<f32>,
    mesh_velocity: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
    cam_params: vec4<f32>,
    point_lights: array<vec4<f32>, 64>,
    spot_lights: array<vec4<f32>, 128>,
};

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) view_z: f32,
    @location(3) uv: vec2<f32>,
    @location(4) tangent: vec4<f32>,
    @location(5) tint: vec4<f32>,
};

@vertex
fn vs_mesh(
    @location(0) clip: vec4<f32>,
    @location(1) world: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) tangent: vec4<f32>,
) -> VsOut {
    var out: VsOut;
    out.position = clip;
    out.world = world;
    out.normal = normal;
    out.view_z = clip.w;
    out.uv = uv;
    out.tangent = tangent;
    out.tint = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    return out;
}

@vertex
fn vs_mesh_inst(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) m0: vec4<f32>,
    @location(5) m1: vec4<f32>,
    @location(6) m2: vec4<f32>,
    @location(7) m3: vec4<f32>,
    @location(8) n0: vec4<f32>,
    @location(9) n1: vec4<f32>,
    @location(10) n2: vec4<f32>,
    @location(11) tint: vec4<f32>,
) -> VsOut {
    var out: VsOut;
    let world4 = m0 * pos.x + m1 * pos.y + m2 * pos.z + m3;
    let world = world4.xyz;
    let rel = world - u.camera_pos.xyz;
    let cam = vec3<f32>(
        dot(rel, u.cam_right.xyz),
        dot(rel, u.cam_up.xyz),
        dot(rel, u.cam_fwd.xyz),
    );
    let focal = u.cam_params.x;
    let aspect = u.cam_params.y;
    let near = u.cam_params.z;
    let far = u.cam_params.w;
    let safe_z = max(cam.z, 1.0e-6);
    let ndc_x = (cam.x * focal / aspect) / safe_z;
    let ndc_y = (cam.y * focal) / safe_z;
    let clip_z = far * (cam.z - near) / (far - near);
    out.position = vec4<f32>(ndc_x * cam.z, ndc_y * cam.z, clip_z, cam.z);
    out.world = world;
    out.normal = vec3<f32>(
        dot(n0.xyz, normal),
        dot(n1.xyz, normal),
        dot(n2.xyz, normal),
    );
    out.view_z = cam.z;
    out.uv = uv;
    let t_dir = m0.xyz * tangent.x + m1.xyz * tangent.y + m2.xyz * tangent.z;
    out.tangent = vec4<f32>(t_dir, tangent.w);
    out.tint = tint;
    return out;
}

@group(0) @binding(0) var<uniform> u: MeshUniforms;
@group(0) @binding(1) var t_shadow: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var t_base_color: texture_2d<f32>;
@group(0) @binding(4) var t_metallic_roughness: texture_2d<f32>;
@group(0) @binding(5) var t_normal_map: texture_2d<f32>;
@group(0) @binding(6) var tex_sampler: sampler;
@group(0) @binding(7) var t_env_irradiance: texture_2d<f32>;
@group(0) @binding(8) var t_env_prefilter: texture_2d<f32>;
@group(0) @binding(9) var t_env_brdf: texture_2d<f32>;

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) depth_z: vec4<f32>,
    @location(2) velocity: vec4<f32>,
    @location(3) linear_hdr: vec4<f32>,
};

fn pbr_ggx_ndf(n_dot_h: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.02, 1.0);
    let alpha = r * r;
    let alpha2 = alpha * alpha;
    let nh = clamp(n_dot_h, 0.0, 1.0);
    let denom = nh * nh * (alpha2 - 1.0) + 1.0;
    if (abs(denom) <= 1.0e-7) {
        return 0.0;
    }
    return alpha2 / (PBR_PI * denom * denom);
}

fn pbr_smith_g1(n_dot_x: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.02, 1.0);
    let alpha = r * r;
    let x = clamp(n_dot_x, 0.0, 1.0);
    let denom = x + sqrt(alpha * alpha + (1.0 - alpha * alpha) * x * x);
    if (denom <= 1.0e-7) {
        return 0.0;
    }
    return 2.0 * x / denom;
}

fn pbr_fresnel(v_dot_h: f32, f0: f32) -> f32 {
    let m = pow(1.0 - clamp(v_dot_h, 0.0, 1.0), 5.0);
    return f0 + (1.0 - f0) * m;
}

fn pbr_linear_to_srgb(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.0031308) {
        return v * 12.92;
    }
    return clamp(1.055 * pow(v, 1.0 / 2.4) - 0.055, 0.0, 1.0);
}

fn pbr_srgb_to_linear(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.04045) {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn pbr_shadow_factor(world: vec3<f32>) -> f32 {
    let lx = dot(world, u.basis_right.xyz);
    let ly = dot(world, u.basis_up.xyz);
    let lz = dot(world, u.basis_fwd.xyz);
    let min_x = u.basis_right.w;
    let max_x = u.basis_up.w;
    let min_y = u.basis_fwd.w;
    let max_y = u.bounds.x;
    let min_z = u.bounds.y;
    let max_z = u.bounds.z;
    let size_f = u.bounds.w;
    let size = i32(size_f + 0.5);
    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    let span_z = max_z - min_z;
    let valid_span = span_x > 1.0e-6 && span_y > 1.0e-6 && span_z > 1.0e-6 && u.ambient.w > 0.5;
    let safe_span_x = select(1.0, span_x, span_x > 1.0e-6);
    let safe_span_y = select(1.0, span_y, span_y > 1.0e-6);
    let safe_span_z = select(1.0, span_z, span_z > 1.0e-6);
    let uu = (lx - min_x) / safe_span_x;
    let vv = (max_y - ly) / safe_span_y;
    let raw_depth = (lz - min_z) / safe_span_z - PBR_SHADOW_BIAS;
    let in_bounds = valid_span && uu >= 0.0 && uu <= 1.0 && vv >= 0.0 && vv <= 1.0 && raw_depth > 0.0;
    let clamped_u = clamp(uu, 0.0, 1.0);
    let clamped_v = clamp(vv, 0.0, 1.0);
    let depth_ref = clamp(raw_depth, 0.0, 1.0);
    let base_x = clamp(i32(floor(clamped_u * size_f)), 0, size - 1);
    let base_y = clamp(i32(floor(clamped_v * size_f)), 0, size - 1);
    var lit = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let tx = clamp(base_x + dx, 0, size - 1);
            let ty = clamp(base_y + dy, 0, size - 1);
            let uv = (vec2<f32>(f32(tx), f32(ty)) + vec2<f32>(0.5, 0.5)) / size_f;
            let tap = textureSampleCompare(t_shadow, shadow_sampler, uv, depth_ref);
            lit = lit + tap;
        }
    }
    return select(1.0, lit / 9.0, in_bounds);
}

struct FaceUv {
    face: u32,
    u: f32,
    v: f32,
};

fn cube_face_uv(dir: vec3<f32>) -> FaceUv {
    let ax = abs(dir.x);
    let ay = abs(dir.y);
    let az = abs(dir.z);
    var face = 0u;
    var sc = 0.0;
    var tc = 0.0;
    var ma = 1.0;
    if (ax >= ay && ax >= az) {
        ma = max(ax, 1.0e-20);
        if (dir.x >= 0.0) {
            face = 0u;
            sc = -dir.z;
            tc = -dir.y;
        } else {
            face = 1u;
            sc = dir.z;
            tc = -dir.y;
        }
    } else if (ay >= ax && ay >= az) {
        ma = max(ay, 1.0e-20);
        if (dir.y >= 0.0) {
            face = 2u;
            sc = dir.x;
            tc = dir.z;
        } else {
            face = 3u;
            sc = dir.x;
            tc = -dir.z;
        }
    } else {
        ma = max(az, 1.0e-20);
        if (dir.z >= 0.0) {
            face = 4u;
            sc = dir.x;
            tc = -dir.y;
        } else {
            face = 5u;
            sc = -dir.x;
            tc = -dir.y;
        }
    }
    var out: FaceUv;
    out.face = face;
    out.u = (sc / ma) * 0.5 + 0.5;
    out.v = (tc / ma) * 0.5 + 0.5;
    return out;
}

fn cube_fetch(
    map: texture_2d<f32>,
    max_i: i32,
    base_y: i32,
    ix: i32,
    iy: i32,
) -> vec3<f32> {
    let cx = clamp(ix, 0, max_i);
    let cy = clamp(iy, 0, max_i);
    return textureLoad(map, vec2<i32>(cx, base_y + cy), 0).rgb;
}

fn sample_cube(
    map: texture_2d<f32>,
    size: u32,
    layer: u32,
    dir: vec3<f32>,
) -> vec3<f32> {
    let fuv = cube_face_uv(dir);
    let size_f = f32(size);
    let x = fuv.u * size_f - 0.5;
    let y = fuv.v * size_f - 0.5;
    let x0 = floor(x);
    let y0 = floor(y);
    let fx = x - x0;
    let fy = y - y0;
    let x0i = i32(x0);
    let y0i = i32(y0);
    let max_i = i32(size) - 1;
    let base_y = i32((layer * 6u + fuv.face) * size);
    let c00 = cube_fetch(map, max_i, base_y, x0i, y0i);
    let c10 = cube_fetch(map, max_i, base_y, x0i + 1, y0i);
    let c01 = cube_fetch(map, max_i, base_y, x0i, y0i + 1);
    let c11 = cube_fetch(map, max_i, base_y, x0i + 1, y0i + 1);
    let top = c00 + (c10 - c00) * fx;
    let bottom = c01 + (c11 - c01) * fx;
    return top + (bottom - top) * fy;
}

fn sample_prefilter(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let scaled = clamp(roughness, 0.0, 1.0) * f32(ENV_PREFILTER_LEVELS - 1u);
    let level0 = floor(scaled);
    let frac = scaled - level0;
    let l0 = min(u32(level0), ENV_PREFILTER_LEVELS - 1u);
    let l1 = min(l0 + 1u, ENV_PREFILTER_LEVELS - 1u);
    let a = sample_cube(t_env_prefilter, ENV_PREFILTER_SIZE, l0, dir);
    if (l1 == l0 || frac <= 0.0) {
        return a;
    }
    let b = sample_cube(t_env_prefilter, ENV_PREFILTER_SIZE, l1, dir);
    return a + (b - a) * frac;
}

fn brdf_fetch(map: texture_2d<f32>, max_i: i32, ix: i32, iy: i32) -> vec2<f32> {
    let cx = clamp(ix, 0, max_i);
    let cy = clamp(iy, 0, max_i);
    return textureLoad(map, vec2<i32>(cx, cy), 0).rg;
}

fn sample_brdf(n_dot_v: f32, roughness: f32) -> vec2<f32> {
    let size_f = f32(ENV_BRDF_SIZE);
    let fx = clamp(n_dot_v, 0.0, 1.0) * size_f - 0.5;
    let fy = clamp(roughness, 0.0, 1.0) * size_f - 0.5;
    let x0 = floor(fx);
    let y0 = floor(fy);
    let tx = fx - x0;
    let ty = fy - y0;
    let x0i = i32(x0);
    let y0i = i32(y0);
    let max_i = i32(ENV_BRDF_SIZE) - 1;
    let c00 = brdf_fetch(t_env_brdf, max_i, x0i, y0i);
    let c10 = brdf_fetch(t_env_brdf, max_i, x0i + 1, y0i);
    let c01 = brdf_fetch(t_env_brdf, max_i, x0i, y0i + 1);
    let c11 = brdf_fetch(t_env_brdf, max_i, x0i + 1, y0i + 1);
    let top = c00 + (c10 - c00) * tx;
    let bottom = c01 + (c11 - c01) * tx;
    return top + (bottom - top) * ty;
}

const PBR_MIN_POINT_LIGHT_DISTANCE_SQ: f32 = 1.0e-6;

fn pbr_point_attenuation(distance: f32, range: f32) -> f32 {
    if (distance < 0.0 || range <= 0.0) {
        return 0.0;
    }
    let ratio = distance / range;
    if (ratio >= 1.0) {
        return 0.0;
    }
    let ratio2 = ratio * ratio;
    let ratio4 = ratio2 * ratio2;
    let window = clamp(1.0 - ratio4, 0.0, 1.0);
    let d2 = max(distance * distance, PBR_MIN_POINT_LIGHT_DISTANCE_SQ);
    return (window * window) / d2;
}

fn pbr_spot_falloff(cos_angle: f32, inner_deg: f32, outer_deg: f32) -> f32 {
    if (inner_deg < 0.0 || outer_deg <= 0.0 || outer_deg > 180.0 || inner_deg > outer_deg) {
        return 0.0;
    }
    let cos_inner = cos(inner_deg * PBR_PI / 180.0);
    let cos_outer = cos(outer_deg * PBR_PI / 180.0);
    let span = cos_inner - cos_outer;
    if (abs(span) <= 1.0e-6) {
        return select(0.0, 1.0, cos_angle >= cos_outer);
    }
    let t = clamp((cos_angle - cos_outer) / span, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let v = normalize(u.camera_pos.xyz - in.world);
    var n = normalize(in.normal);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let shadow_n = n;
    let tint = in.tint.rgb;
    var base = u.base_color.rgb * tint;
    var metallic = clamp(u.base_color.w, 0.0, 1.0);
    var roughness = clamp(u.emissive.w, 0.02, 1.0);
    var out_rgb = u.emissive.rgb * tint;

    if (u.tex_flags.x > 0.5) {
        let texel = textureSample(t_base_color, tex_sampler, in.uv);
        var rgb = texel.rgb;
        if (u.env_params.z > 0.5) {
            rgb = vec3<f32>(
                pbr_srgb_to_linear(rgb.r),
                pbr_srgb_to_linear(rgb.g),
                pbr_srgb_to_linear(rgb.b),
            );
        }
        base = base * rgb;
    }
    if (u.tex_flags.y > 0.5) {
        let texel = textureSample(t_metallic_roughness, tex_sampler, in.uv);
        metallic = clamp(metallic * texel.b, 0.0, 1.0);
        roughness = clamp(roughness * texel.g, 0.02, 1.0);
    }
    if (u.tex_flags.z > 0.5) {
        let texel = textureSample(t_normal_map, tex_sampler, in.uv);
        let scale = u.env_params.y;
        let local = vec3<f32>(
            (texel.r * 2.0 - 1.0) * scale,
            (texel.g * 2.0 - 1.0) * scale,
            texel.b * 2.0 - 1.0,
        );
        let raw_t = in.tangent.xyz;
        let t_ortho = raw_t - n * dot(raw_t, n);
        let t_len = length(t_ortho);
        if (t_len > 1.0e-8) {
            let t = t_ortho / t_len;
            let b = cross(n, t) * in.tangent.w;
            let mapped = normalize(t * local.x + b * local.y + n * local.z);
            if (dot(mapped, v) < 0.0) {
                n = -mapped;
            } else {
                n = mapped;
            }
        }
    }
    let n_dot_v = max(dot(n, v), 1.0e-6);

    let dir_len_sq = dot(u.dir_dir.xyz, u.dir_dir.xyz);
    if (dir_len_sq > 1.0e-12 && u.dir_dir.w > 0.0) {
        let l = normalize(u.dir_dir.xyz);
        let n_dot_l = dot(n, l);
        if (n_dot_l > 0.0) {
            var h_vec = v + l;
            if (dot(h_vec, h_vec) <= 1.0e-12) {
                h_vec = n;
            }
            let h = normalize(h_vec);
            let n_dot_h = dot(n, h);
            let v_dot_h = dot(v, h);
            let d = pbr_ggx_ndf(n_dot_h, roughness);
            let g = pbr_smith_g1(n_dot_v, roughness) * pbr_smith_g1(n_dot_l, roughness);
            let denom = 4.0 * n_dot_v * n_dot_l;
            let shadow_pos = in.world + shadow_n * PBR_SHADOW_NORMAL_OFFSET;
            let shadow = select(1.0, pbr_shadow_factor(shadow_pos), u.dir_color.w > 0.5);
            for (var ch = 0; ch < 3; ch = ch + 1) {
                let f0 = 0.04 * (1.0 - metallic) + base[ch] * metallic;
                let f = pbr_fresnel(v_dot_h, f0);
                let kd = (1.0 - f) * (1.0 - metallic);
                let diffuse = kd * base[ch] / PBR_PI;
                let specular = d * g * f / denom;
                out_rgb[ch] = out_rgb[ch]
                    + (diffuse + specular) * u.dir_color[ch] * u.dir_dir.w * n_dot_l * shadow;
            }
        }
    }

    if (u.light_counts.x > 0.5) {
        let count = u32(u.light_counts.x);
        for (var i = 0u; i < count; i = i + 1u) {
            let lp = u.point_lights[i * 2u];
            let lc = u.point_lights[i * 2u + 1u];
            if (lc.w > 0.0 && lp.w > 0.0) {
                let to_light = lp.xyz - in.world;
                let dist = length(to_light);
                if (dist > 1.0e-6) {
                    let l = to_light / dist;
                    let n_dot_l = dot(n, l);
                    let attenuation = pbr_point_attenuation(dist, lp.w);
                    if (n_dot_l > 0.0 && attenuation > 0.0) {
                        var hv = v + l;
                        if (dot(hv, hv) <= 1.0e-12) {
                            hv = n;
                        }
                        let h = normalize(hv);
                        let n_dot_h = dot(n, h);
                        let v_dot_h = dot(v, h);
                        let d = pbr_ggx_ndf(n_dot_h, roughness);
                        let g = pbr_smith_g1(n_dot_v, roughness) * pbr_smith_g1(n_dot_l, roughness);
                        let denom = 4.0 * n_dot_v * n_dot_l;
                        for (var ch = 0; ch < 3; ch = ch + 1) {
                            let f0 = 0.04 * (1.0 - metallic) + base[ch] * metallic;
                            let f = pbr_fresnel(v_dot_h, f0);
                            let kd = (1.0 - f) * (1.0 - metallic);
                            let diffuse = kd * base[ch] / PBR_PI;
                            let specular = d * g * f / denom;
                            var light_ch = lc.x;
                            if (ch == 1) { light_ch = lc.y; }
                            if (ch == 2) { light_ch = lc.z; }
                            out_rgb[ch] = out_rgb[ch]
                                + (diffuse + specular) * light_ch * lc.w * n_dot_l * attenuation;
                        }
                    }
                }
            }
        }
    }
    if (u.light_counts.y > 0.5) {
        let count = u32(u.light_counts.y);
        for (var i = 0u; i < count; i = i + 1u) {
            let ls0 = u.spot_lights[i * 4u];
            let ls1 = u.spot_lights[i * 4u + 1u];
            let ls2 = u.spot_lights[i * 4u + 2u];
            let ls3 = u.spot_lights[i * 4u + 3u];
            if (ls2.w > 0.0 && ls0.w > 0.0) {
                let axis = ls1.xyz - ls0.xyz;
                let axis_len_sq = dot(axis, axis);
                let to_light = ls0.xyz - in.world;
                let dist = length(to_light);
                if (axis_len_sq > 1.0e-12 && dist > 1.0e-6) {
                    let l = to_light / dist;
                    let n_dot_l = dot(n, l);
                    let cone = pbr_spot_falloff(dot(axis / sqrt(axis_len_sq), -l), ls1.w, ls3.x);
                    let attenuation = pbr_point_attenuation(dist, ls0.w) * cone;
                    if (n_dot_l > 0.0 && attenuation > 0.0) {
                        var hv = v + l;
                        if (dot(hv, hv) <= 1.0e-12) {
                            hv = n;
                        }
                        let h = normalize(hv);
                        let n_dot_h = dot(n, h);
                        let v_dot_h = dot(v, h);
                        let d = pbr_ggx_ndf(n_dot_h, roughness);
                        let g = pbr_smith_g1(n_dot_v, roughness) * pbr_smith_g1(n_dot_l, roughness);
                        let denom = 4.0 * n_dot_v * n_dot_l;
                        for (var ch = 0; ch < 3; ch = ch + 1) {
                            let f0 = 0.04 * (1.0 - metallic) + base[ch] * metallic;
                            let f = pbr_fresnel(v_dot_h, f0);
                            let kd = (1.0 - f) * (1.0 - metallic);
                            let diffuse = kd * base[ch] / PBR_PI;
                            let specular = d * g * f / denom;
                            var light_ch = ls2.x;
                            if (ch == 1) { light_ch = ls2.y; }
                            if (ch == 2) { light_ch = ls2.z; }
                            out_rgb[ch] = out_rgb[ch]
                                + (diffuse + specular) * light_ch * ls2.w * n_dot_l * attenuation;
                        }
                    }
                }
            }
        }
    }
    if (u.tex_flags.w > 0.5) {
        let intensity = u.env_params.x;
        let irradiance = sample_cube(t_env_irradiance, ENV_IRRADIANCE_SIZE, 0u, n);
        let reflect = 2.0 * n_dot_v * n - v;
        let prefiltered = sample_prefilter(reflect, roughness);
        let brdf = sample_brdf(clamp(n_dot_v, 0.0, 1.0), roughness);
        for (var ch = 0; ch < 3; ch = ch + 1) {
            let f0 = 0.04 * (1.0 - metallic) + base[ch] * metallic;
            let specular = prefiltered[ch] * (f0 * brdf.x + brdf.y);
            let diffuse = base[ch] * (1.0 - metallic) * irradiance[ch];
            out_rgb[ch] = out_rgb[ch] + (diffuse + specular) * intensity;
        }
    } else {
        let ambient = u.ambient.rgb;
        let horizon = ambient * 0.9;
        let gradient = ambient * 0.5;
        let irradiance = horizon + gradient * (2.0 / 3.0) * n.y;
        let reflect_y = 2.0 * n_dot_v * n.y - v.y;
        let blur = roughness * roughness;
        let specular_y = reflect_y * (1.0 - blur) + (2.0 / 3.0) * n.y * blur;
        let reflected = horizon + gradient * specular_y;
        let grazing = pow(1.0 - n_dot_v, 5.0);
        for (var ch = 0; ch < 3; ch = ch + 1) {
            let f0 = 0.04 * (1.0 - metallic) + base[ch] * metallic;
            let fresnel = f0 + (max(1.0 - roughness, f0) - f0) * grazing;
            let diffuse_ambient = base[ch] * (1.0 - metallic) * (1.0 - fresnel) * irradiance[ch];
            let specular_ambient = fresnel * reflected[ch];
            out_rgb[ch] = out_rgb[ch] + diffuse_ambient + specular_ambient;
        }
    }

    let alpha = clamp(u.camera_pos.w, 0.0, 1.0) * in.tint.a;
    let srgb = vec3<f32>(
        pbr_linear_to_srgb(out_rgb[0]),
        pbr_linear_to_srgb(out_rgb[1]),
        pbr_linear_to_srgb(out_rgb[2]),
    );
    var out: FsOut;
    out.color = vec4<f32>(srgb * alpha, alpha);
    let z = clamp(in.view_z, 0.0, 65504.0);
    out.depth_z = vec4<f32>(z, z, z, 1.0);
    out.velocity = vec4<f32>(u.mesh_velocity.xy, 0.0, 1.0);
    out.linear_hdr = vec4<f32>(out_rgb * alpha, alpha);
    return out;
}
"#;

/// Built-in instanced 3D billboard vertex stage used by `OpV2::DrawCustom3D`.
///
/// Particle positions are closed-form and stateless: each instance hashes
/// `(seed, instance_index)` into the op bounds and drifts with
/// `t = frame_index / fps` (already resolved into `resolution.z / resolution.w`).
pub(crate) const PARTICLE_VERTEX_SHADER: &str = r#"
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

struct ParticleOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) view_z: f32,
    @location(3) seed: f32,
};

fn particle_hash_u32(x: u32) -> u32 {
    var h = x;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return h;
}

fn particle_unit(instance_index: u32, channel: u32) -> f32 {
    let base = instance_index * 0x9e3779b9u + channel * 0x85ebca6bu;
    let mixed = particle_hash_u32(base ^ uniforms.seed.x)
        ^ particle_hash_u32(uniforms.seed.y + channel * 0x27d4eb2du);
    return f32(mixed & 0x00ffffffu) / 16777215.0;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> ParticleOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
    );
    let t = uniforms.resolution.z / max(uniforms.resolution.w, 1.0e-3);
    let min_p = uniforms.bounds_min.xyz;
    let max_p = uniforms.bounds_max.xyz;
    let speed = uniforms.bounds_max.w;
    let size_world = uniforms.planes.z;
    let phase = vec3<f32>(
        particle_unit(instance_index, 0u),
        particle_unit(instance_index, 1u),
        particle_unit(instance_index, 2u),
    );
    let drift = vec3<f32>(
        particle_unit(instance_index, 3u) * 2.0 - 1.0,
        particle_unit(instance_index, 4u) * 0.6 - 0.3,
        particle_unit(instance_index, 5u) * 2.0 - 1.0,
    );
    let span = max(max_p - min_p, vec3<f32>(1.0e-3, 1.0e-3, 1.0e-3));
    let wrapped = fract(phase + drift * (t * speed) / span);
    let center = min_p + wrapped * span;
    let size_variation = 0.55 + 0.9 * particle_unit(instance_index, 6u);
    let radius = size_world * size_variation;
    let corner = corners[vertex_index];
    let world = center
        + uniforms.cam_right.xyz * (corner.x * radius)
        + uniforms.cam_up.xyz * (corner.y * radius);
    let clip = uniforms.view_proj * vec4<f32>(world, 1.0);
    var out: ParticleOut;
    out.position = clip;
    out.uv = corner;
    out.world_pos = center;
    out.view_z = clip.w;
    out.seed = particle_unit(instance_index, 7u);
    return out;
}
"#;

pub(crate) const HUE_CURVES_HDR_SHADER: &str = r#"
struct Params {
    mode: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_curve: texture_2d<f32>;

fn hue_curve_lookup(x: f32) -> vec2<f32> {
    let dims = textureDimensions(t_curve);
    let n = i32(dims.x);
    let clamped = clamp(x, 0.0, 1.0);
    let pos = clamped * f32(n - 1);
    let base = min(i32(floor(pos)), n - 2);
    let frac = pos - f32(base);
    let a = textureLoad(t_curve, vec2<i32>(base, 0), 0).rg;
    let b = textureLoad(t_curve, vec2<i32>(base + 1, 0), 0).rg;
    return a + (b - a) * frac;
}

fn hue_sat_from_rgb(c: vec3<f32>) -> vec2<f32> {
    let mx = max(c.x, max(c.y, c.z));
    let mn = min(c.x, min(c.y, c.z));
    let delta = mx - mn;
    if (delta <= 1.0e-12) {
        return vec2<f32>(0.0, 0.0);
    }
    let l = 0.5 * (mx + mn);
    var hue = 0.0;
    if (mx == c.x) {
        hue = 60.0 * ((c.y - c.z) / delta);
    } else if (mx == c.y) {
        hue = 60.0 * ((c.z - c.x) / delta + 2.0);
    } else {
        hue = 60.0 * ((c.x - c.y) / delta + 4.0);
    }
    hue = hue - 360.0 * floor(hue / 360.0);
    let denom = 1.0 - abs(2.0 * l - 1.0);
    let sat = select(clamp(delta / max(denom, 1.0e-12), 0.0, 1.0), 1.0, denom <= 1.0e-12);
    return vec2<f32>(hue, sat);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let px = textureLoad(t_hdr, pixel_coord(pos, dims), 0);
    let alpha = clamp(px.a, 0.0, 1.0);
    if (alpha <= 1.0e-12) {
        return px;
    }
    let rgb = max(px.rgb / alpha, vec3<f32>(0.0));
    let hs = hue_sat_from_rgb(rgb);
    let h_frac = hs.x / 360.0;
    let curve = hue_curve_lookup(h_frac);
    let sat_mul = curve.x;
    let hue_shift_deg = curve.y * 360.0;
    let rad = hue_shift_deg * 3.141592653589793 / 180.0;
    let s = sin(rad);
    let c = cos(rad);
    let rot = vec3<f32>(
        (0.299 + 0.701 * c + 0.168 * s) * rgb.x
            + (0.587 - 0.587 * c + 0.330 * s) * rgb.y
            + (0.114 - 0.114 * c - 0.497 * s) * rgb.z,
        (0.299 - 0.299 * c - 0.328 * s) * rgb.x
            + (0.587 + 0.413 * c + 0.035 * s) * rgb.y
            + (0.114 - 0.114 * c + 0.292 * s) * rgb.z,
        (0.299 - 0.300 * c + 1.250 * s) * rgb.x
            + (0.587 - 0.588 * c - 1.050 * s) * rgb.y
            + (0.114 + 0.886 * c - 0.203 * s) * rgb.z,
    );
    let luma = 0.2126 * rot.x + 0.7152 * rot.y + 0.0722 * rot.z;
    let out_rgb = clamp(
        vec3<f32>(luma, luma, luma) + (rot - vec3<f32>(luma, luma, luma)) * sat_mul,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return vec4<f32>(out_rgb * alpha, alpha);
}
"#;

pub(crate) const WORKING_SPACE_HDR_SHADER: &str = r#"
struct Params {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let px = textureLoad(t_hdr, pixel_coord(pos, dims), 0);
    let c = vec4<f32>(px.rgb, 0.0);
    return vec4<f32>(dot(p.m0, c), dot(p.m1, c), dot(p.m2, c), px.a);
}
"#;

pub(crate) const HSL_QUALIFIER_SHADER: &str = r#"
struct Params {
    a: vec4<f32>,
    b: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;

fn hsl_sat(c: vec3<f32>) -> vec2<f32> {
    let mx = max(c.x, max(c.y, c.z));
    let mn = min(c.x, min(c.y, c.z));
    let delta = mx - mn;
    if (delta <= 1.0e-12) {
        return vec2<f32>(0.0, 0.0);
    }
    let l = 0.5 * (mx + mn);
    var hue = 0.0;
    if (mx == c.x) {
        hue = 60.0 * ((c.y - c.z) / delta);
    } else if (mx == c.y) {
        hue = 60.0 * ((c.z - c.x) / delta + 2.0);
    } else {
        hue = 60.0 * ((c.x - c.y) / delta + 4.0);
    }
    hue = hue - 360.0 * floor(hue / 360.0);
    let denom = 1.0 - abs(2.0 * l - 1.0);
    let sat = select(clamp(delta / max(denom, 1.0e-12), 0.0, 1.0), 1.0, denom <= 1.0e-12);
    return vec2<f32>(hue, sat);
}

fn smooth01(e0: f32, e1: f32, v: f32) -> f32 {
    let d = e1 - e0;
    if (abs(d) <= 1.0e-7) {
        return select(0.0, 1.0, v >= e1);
    }
    let t = clamp((v - e0) / d, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn soft_range(v: f32, lo: f32, hi: f32, softness: f32) -> f32 {
    if (!(hi > lo)) {
        return 0.0;
    }
    let soft = clamp(softness, 0.0, 1.0);
    if (soft <= 0.0) {
        return select(0.0, 1.0, v >= lo && v <= hi);
    }
    let band = soft * 0.5 * (hi - lo);
    return smooth01(lo - band, lo + band, v) * (1.0 - smooth01(hi - band, hi + band, v));
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let px = textureLoad(t_hdr, pixel_coord(pos, dims), 0);
    let alpha = clamp(px.a, 0.0, 1.0);
    if (alpha <= 1.0e-12) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let straight = clamp(px.rgb / alpha, vec3<f32>(0.0), vec3<f32>(1.0));
    let hs = hsl_sat(straight);
    let luma = 0.2126 * straight.x + 0.7152 * straight.y + 0.0722 * straight.z;
    let wrapped = (hs.x - p.a.x) - 360.0 * floor((hs.x - p.a.x) / 360.0);
    var delta = wrapped;
    if (wrapped >= 180.0) {
        delta = wrapped - 360.0;
    }
    let hue_w = soft_range(delta, -p.a.y, p.a.y, p.b.z);
    let sat_w = soft_range(hs.y, p.a.z, p.a.w, p.b.z);
    let luma_w = soft_range(luma, p.b.x, p.b.y, p.b.z);
    let key = clamp(hue_w * sat_w * luma_w, 0.0, 1.0);
    let mode = i32(p.b.w + 0.5);
    var matte = 0.0;
    if (mode == 0) {
        matte = key * alpha;
    } else if (mode == 1) {
        matte = (1.0 - key) * alpha;
    } else if (mode == 2) {
        matte = key * luma * alpha;
    } else {
        matte = (1.0 - key) * (1.0 - luma) * alpha;
    }
    matte = clamp(matte, 0.0, 1.0);
    return vec4<f32>(straight * matte, matte);
}
"#;

pub(crate) const PATH_SHADER: &str = r#"
struct PathUniforms {
    canvas: vec4<f32>,
    bounds: vec4<f32>,
    fill_color: vec4<f32>,
    stroke_color: vec4<f32>,
    params0: vec4<u32>,
    params1: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> fill_segments: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> stroke_segments: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: PathUniforms;
@group(0) @binding(3) var t_dst: texture_2d<f32>;

fn edge_cross(a: vec2<f32>, b: vec2<f32>, p: vec2<f32>) -> f32 {
    return (b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y);
}

fn winding_fill(p: vec2<f32>) -> i32 {
    var w: i32 = 0i;
    let count = u.params0.x;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let s = fill_segments[i];
        let a = s.xy;
        let b = s.zw;
        if (a.y <= p.y) {
            if (b.y > p.y && edge_cross(a, b, p) > 0.0) {
                w = w + 1i;
            }
        } else if (b.y <= p.y && edge_cross(a, b, p) < 0.0) {
            w = w - 1i;
        }
    }
    return w;
}

fn winding_stroke(p: vec2<f32>) -> i32 {
    var w: i32 = 0i;
    let count = u.params0.y;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let s = stroke_segments[i];
        let a = s.xy;
        let b = s.zw;
        if (a.y <= p.y) {
            if (b.y > p.y && edge_cross(a, b, p) > 0.0) {
                w = w + 1i;
            }
        } else if (b.y <= p.y && edge_cross(a, b, p) < 0.0) {
            w = w - 1i;
        }
    }
    return w;
}

fn blend_straight_over(dst_rgb: vec3<f32>, dst_a: f32, rgb: vec3<f32>, sa: f32) -> vec4<f32> {
    let da = clamp(dst_a, 0.0, 1.0);
    let out_a = sa + da * (1.0 - sa);
    if (out_a <= 1.0e-7) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let out_rgb = (rgb * sa + dst_rgb * da * (1.0 - sa)) / out_a;
    return vec4<f32>(out_rgb, out_a);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let dims_i = vec2<i32>(textureDimensions(t_dst));
    let pixel = vec2<i32>(floor(frag.xy));
    if (pixel.x < 0 || pixel.y < 0 || pixel.x >= dims_i.x || pixel.y >= dims_i.y) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let dst = textureLoad(t_dst, pixel, 0);
    let origin = vec2<f32>(f32(pixel.x), f32(pixel.y));
    let inside_bounds = origin.x >= floor(u.bounds.x) && origin.y >= floor(u.bounds.y)
        && origin.x < ceil(u.bounds.z) && origin.y < ceil(u.bounds.w);
    if (!inside_bounds) {
        return dst;
    }
    let dst_a = dst.a;
    var straight = vec3<f32>(0.0);
    if (dst_a > 1.0e-6) {
        straight = dst.rgb / dst_a;
    }
    var current = vec4<f32>(straight, dst_a);
    var fill_hits: u32 = 0u;
    var stroke_hits: u32 = 0u;
    for (var sy: u32 = 0u; sy < 4u; sy = sy + 1u) {
        for (var sx: u32 = 0u; sx < 4u; sx = sx + 1u) {
            let p = origin + vec2<f32>((f32(sx) + 0.5) * 0.25, (f32(sy) + 0.5) * 0.25);
            if (u.params0.z != 0u && winding_fill(p) != 0) {
                fill_hits = fill_hits + 1u;
            }
            if (u.params0.w != 0u && winding_stroke(p) != 0) {
                stroke_hits = stroke_hits + 1u;
            }
        }
    }
    if (fill_hits > 0u) {
        let coverage = f32(fill_hits) / 16.0;
        let sa = clamp(coverage * u.fill_color.a * u.params1.x, 0.0, 1.0);
        let blended = blend_straight_over(current.rgb, current.a, u.fill_color.rgb, sa);
        current = vec4<f32>(blended.rgb, blended.a);
    }
    if (stroke_hits > 0u) {
        let coverage = f32(stroke_hits) / 16.0;
        let sa = clamp(coverage * u.stroke_color.a * u.params1.x, 0.0, 1.0);
        let blended = blend_straight_over(current.rgb, current.a, u.stroke_color.rgb, sa);
        current = vec4<f32>(blended.rgb, blended.a);
    }
    return vec4<f32>(current.rgb * current.a, current.a);
}
"#;

pub(crate) const HDR_BLOOM_BRIGHT_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // threshold, 0, 0, 0
@group(0) @binding(1) var t_hdr: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hdr));
    let v = textureLoad(t_hdr, pixel_coord(pos, dims), 0);
    let threshold = p.x;
    let luma = max(max(v.r, v.g), max(v.b, 0.0));
    if (luma > threshold) {
        let scale = (luma - threshold) / max(luma, 1.0e-12);
        return vec4<f32>(v.rgb * scale, 0.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
"#;

pub(crate) const HDR_BLOOM_BLUR_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // radius, axis (0 horizontal, 1 vertical), 0, 0
@group(0) @binding(1) var t_src: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_src));
    let c = pixel_coord(pos, dims);
    let radius = p.x;
    let sigma = max(radius * 0.5, 0.5);
    let half = i32(min(ceil(3.0 * sigma), 192.0));
    var acc = vec3<f32>(0.0);
    var total = 0.0;
    for (var k = -half; k <= half; k = k + 1) {
        var sample = c;
        if (p.y < 0.5) {
            sample.x = clamp(c.x + k, 0, dims.x - 1);
        } else {
            sample.y = clamp(c.y + k, 0, dims.y - 1);
        }
        let offset = f32(k) / sigma;
        let weight = exp(-0.5 * offset * offset);
        let px = textureLoad(t_src, sample, 0);
        acc = acc + px.rgb * weight;
        total = total + weight;
    }
    if (total > 0.0) {
        acc = acc / total;
    }
    return vec4<f32>(acc, 0.0);
}
"#;

pub(crate) const HDR_BLOOM_COMBINE_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> p: vec4<f32>; // intensity, 0, 0, 0
@group(0) @binding(1) var t_base: texture_2d<f32>;
@group(0) @binding(2) var t_bloom: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_base));
    let c = pixel_coord(pos, dims);
    let base = textureLoad(t_base, c, 0);
    let bloom = textureLoad(t_bloom, c, 0);
    return vec4<f32>(base.rgb + bloom.rgb * p.x, base.a);
}
"#;

pub(crate) const AOV_SHADER: &str = r#"
struct AovUniforms {
    albedo: vec4<f32>, // rgb linear albedo, w opacity
    emissive: vec4<f32>, // rgb linear emissive, w unused
    velocity: vec4<f32>, // xy screen-space velocity px/frame
    camera_pos: vec4<f32>, // xyz camera position
    cam_right: vec4<f32>, // xyz camera right
    cam_up: vec4<f32>, // xyz camera up
    cam_fwd: vec4<f32>, // xyz camera forward
    cam_params: vec4<f32>, // focal, aspect, near, far
    flags: vec4<f32>, // x base texture present, y base texture is sRGB
};

@group(0) @binding(0) var<uniform> u: AovUniforms;
@group(0) @binding(1) var t_base_color: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;

fn aov_srgb_to_linear(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.04045) {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

struct AovVsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) view_z: f32,
    @location(3) uv: vec2<f32>,
    @location(4) tint: vec4<f32>,
};

@vertex
fn vs_aov(
    @location(0) clip: vec4<f32>,
    @location(1) world: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
) -> AovVsOut {
    var out: AovVsOut;
    out.position = clip;
    out.world = world;
    out.normal = normal;
    out.view_z = clip.w;
    out.uv = uv;
    out.tint = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    return out;
}

@vertex
fn vs_aov_inst(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) n0: vec4<f32>,
    @location(8) n1: vec4<f32>,
    @location(9) n2: vec4<f32>,
    @location(10) tint: vec4<f32>,
) -> AovVsOut {
    var out: AovVsOut;
    let world4 = m0 * pos.x + m1 * pos.y + m2 * pos.z + m3;
    let world = world4.xyz;
    let rel = world - u.camera_pos.xyz;
    let cam = vec3<f32>(
        dot(rel, u.cam_right.xyz),
        dot(rel, u.cam_up.xyz),
        dot(rel, u.cam_fwd.xyz),
    );
    let focal = u.cam_params.x;
    let aspect = u.cam_params.y;
    let near = u.cam_params.z;
    let far = u.cam_params.w;
    let safe_z = max(cam.z, 1.0e-6);
    let ndc_x = (cam.x * focal / aspect) / safe_z;
    let ndc_y = (cam.y * focal) / safe_z;
    let clip_z = far * (cam.z - near) / (far - near);
    out.position = vec4<f32>(ndc_x * cam.z, ndc_y * cam.z, clip_z, cam.z);
    out.world = world;
    out.normal = vec3<f32>(
        dot(n0.xyz, normal),
        dot(n1.xyz, normal),
        dot(n2.xyz, normal),
    );
    out.view_z = cam.z;
    out.uv = uv;
    out.tint = tint;
    return out;
}

struct AovFsOutA {
    @location(0) depth: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) albedo: vec4<f32>,
};

struct AovFsOutB {
    @location(0) emission: vec4<f32>,
    @location(1) velocity: vec4<f32>,
};

struct AovShaded {
    albedo: vec4<f32>,
    normal: vec4<f32>,
    emission: vec4<f32>,
};

fn aov_shade(in: AovVsOut) -> AovShaded {
    var n = normalize(in.normal);
    let to_camera = u.camera_pos.xyz - in.world;
    if (dot(n, to_camera) < 0.0) {
        n = -n;
    }
    var albedo = u.albedo.rgb * in.tint.rgb;
    if (u.flags.x > 0.5) {
        let texel = textureSample(t_base_color, tex_sampler, in.uv);
        var rgb = texel.rgb;
        if (u.flags.y > 0.5) {
            rgb = vec3<f32>(
                aov_srgb_to_linear(rgb.r),
                aov_srgb_to_linear(rgb.g),
                aov_srgb_to_linear(rgb.b),
            );
        }
        albedo = albedo * rgb;
    }
    let alpha = clamp(u.albedo.w, 0.0, 1.0) * in.tint.a;
    var out: AovShaded;
    out.albedo = vec4<f32>(albedo, alpha);
    out.normal = vec4<f32>(n, 1.0);
    out.emission = vec4<f32>(u.emissive.rgb * in.tint.rgb, 1.0);
    return out;
}

@fragment
fn fs_aov_a(in: AovVsOut) -> AovFsOutA {
    let shaded = aov_shade(in);
    var out: AovFsOutA;
    out.depth = vec4<f32>(in.view_z, 0.0, 0.0, 1.0);
    out.normal = shaded.normal;
    out.albedo = shaded.albedo;
    return out;
}

@fragment
fn fs_aov_b(in: AovVsOut) -> AovFsOutB {
    let shaded = aov_shade(in);
    var out: AovFsOutB;
    out.emission = shaded.emission;
    out.velocity = vec4<f32>(u.velocity.x, u.velocity.y, 0.0, 1.0);
    return out;
}
"#;

// ---------------------------------------------------------------------------
// Wave D display-space VFX post-effect shaders (CPU golden parity)
// ---------------------------------------------------------------------------

pub(crate) const VFX_BILINEAR_FN: &str = r#"
fn vfx_sample_bilinear(t: texture_2d<f32>, px: f32, py: f32, dims: vec2<i32>) -> vec4<f32> {
    let ix = px - 0.5;
    let iy = py - 0.5;
    let x0 = floor(ix);
    let y0 = floor(iy);
    let fx = ix - x0;
    let fy = iy - y0;
    let max_x = max(dims.x - 1, 0);
    let max_y = max(dims.y - 1, 0);
    let x0i = i32(x0);
    let y0i = i32(y0);
    let c00 = textureLoad(t, vec2<i32>(clamp(x0i, 0, max_x), clamp(y0i, 0, max_y)), 0);
    let c10 = textureLoad(t, vec2<i32>(clamp(x0i + 1, 0, max_x), clamp(y0i, 0, max_y)), 0);
    let c01 = textureLoad(t, vec2<i32>(clamp(x0i, 0, max_x), clamp(y0i + 1, 0, max_y)), 0);
    let c11 = textureLoad(t, vec2<i32>(clamp(x0i + 1, 0, max_x), clamp(y0i + 1, 0, max_y)), 0);
    let top = c00 + (c10 - c00) * fx;
    let bottom = c01 + (c11 - c01) * fx;
    return top + (bottom - top) * fy;
}

fn vfx_straight(pixel: vec4<f32>) -> vec3<f32> {
    let alpha = clamp(pixel.a, 0.0, 1.0);
    if (alpha <= 1.0e-12) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return clamp(pixel.rgb / alpha, vec3<f32>(0.0), vec3<f32>(1.0));
}
"#;

pub(crate) const ZOOM_BLUR_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // center.x, center.y, strength, samples
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let strength = p.a.z;
    let n = u32(p.a.w);
    if (strength == 0.0 || n < 2u) {
        return textureLoad(t0, c, 0);
    }
    let dims_f = vec2<f32>(f32(dims.x), f32(dims.y));
    let cx = p.a.x * dims_f.x;
    let cy = p.a.y * dims_f.y;
    var acc = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let t = f32(i) / f32(n - 1u);
        let scale = 1.0 + strength * (t - 0.5);
        let sx = cx + (pos.x - cx) * scale;
        let sy = cy + (pos.y - cy) * scale;
        acc = acc + vfx_sample_bilinear(t0, sx, sy, dims);
    }
    return acc / f32(n);
}
"#;

pub(crate) const SWIRL_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // center.x, center.y, radius, strength
    b: vec4<f32>, // angle_deg, 0, 0, 0
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let radius = p.a.z;
    let strength = p.a.w;
    let angle_deg = p.b.x;
    if (radius <= 0.0 || strength == 0.0 || angle_deg == 0.0) {
        return textureLoad(t0, c, 0);
    }
    let dims_f = vec2<f32>(f32(dims.x), f32(dims.y));
    let cx = p.a.x * dims_f.x;
    let cy = p.a.y * dims_f.y;
    let dx = pos.x - cx;
    let dy = pos.y - cy;
    let r = sqrt(dx * dx + dy * dy);
    if (r >= radius) {
        return textureLoad(t0, c, 0);
    }
    let t = r / radius;
    let falloff = 1.0 - t * t;
    let theta = radians(angle_deg * strength * falloff);
    let sin_t = sin(theta);
    let cos_t = cos(theta);
    let sx = cx + dx * cos_t - dy * sin_t;
    let sy = cy + dx * sin_t + dy * cos_t;
    return vfx_sample_bilinear(t0, sx, sy, dims);
}
"#;

pub(crate) const CIRCULAR_RIPPLE_SHADER: &str = r#"
const RIPPLE_PI: f32 = 3.141592653589793;

struct Params {
    a: vec4<f32>, // center.x, center.y, frequency, amplitude
    b: vec4<f32>, // phase_deg, radius, falloff, 0
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let amplitude = p.a.w;
    let radius = p.b.y;
    if (amplitude == 0.0 || radius <= 0.0) {
        return textureLoad(t0, c, 0);
    }
    let dims_f = vec2<f32>(f32(dims.x), f32(dims.y));
    let cx = p.a.x * dims_f.x;
    let cy = p.a.y * dims_f.y;
    let dx = pos.x - cx;
    let dy = pos.y - cy;
    let r = sqrt(dx * dx + dy * dy);
    if (r <= 1.0e-12 || r > radius) {
        return textureLoad(t0, c, 0);
    }
    let falloff = clamp(p.b.z, 0.0, 1.0);
    let inner = radius * (1.0 - falloff);
    var weight = 1.0;
    if (falloff > 0.0 && r > inner) {
        let span = radius - inner;
        if (span <= 1.0e-12) {
            weight = 0.0;
        } else {
            weight = clamp((radius - r) / span, 0.0, 1.0);
        }
    }
    if (weight <= 0.0) {
        return textureLoad(t0, c, 0);
    }
    let wave = sin(2.0 * RIPPLE_PI * p.a.z * (r / radius) + radians(p.b.x));
    let offset = amplitude * weight * wave;
    let scale = (r + offset) / r;
    let sx = cx + dx * scale;
    let sy = cy + dy * scale;
    return vfx_sample_bilinear(t0, sx, sy, dims);
}
"#;

pub(crate) const EDGE_GLOW_MASK_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // threshold, 0, 0, 0
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

fn edge_glow_luma(t: texture_2d<f32>, x: i32, y: i32) -> f32 {
    let straight = vfx_straight(textureLoad(t, vec2<i32>(x, y), 0));
    return 0.2126 * straight.r + 0.7152 * straight.g + 0.0722 * straight.b;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let x0 = max(c.x - 1, 0);
    let x1 = min(c.x + 1, dims.x - 1);
    let y0 = max(c.y - 1, 0);
    let y1 = min(c.y + 1, dims.y - 1);
    let l00 = edge_glow_luma(t0, x0, y0);
    let l10 = edge_glow_luma(t0, c.x, y0);
    let l20 = edge_glow_luma(t0, x1, y0);
    let l01 = edge_glow_luma(t0, x0, c.y);
    let l21 = edge_glow_luma(t0, x1, c.y);
    let l02 = edge_glow_luma(t0, x0, y1);
    let l12 = edge_glow_luma(t0, c.x, y1);
    let l22 = edge_glow_luma(t0, x1, y1);
    let gx = (l20 + 2.0 * l21 + l22) - (l00 + 2.0 * l01 + l02);
    let gy = (l02 + 2.0 * l12 + l22) - (l00 + 2.0 * l10 + l20);
    let magnitude = sqrt(gx * gx + gy * gy) / 4.0;
    let threshold = p.a.x;
    let denom = max(1.0 - threshold, 1.0e-6);
    let edge = clamp((magnitude - threshold) / denom, 0.0, 1.0);
    return vec4<f32>(edge, 0.0, 0.0, 1.0);
}
"#;

pub(crate) const EDGE_GLOW_COMBINE_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // color.r, color.g, color.b, intensity
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;
@group(0) @binding(2) var t1: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let base = textureLoad(t0, c, 0);
    let mask = textureLoad(t1, c, 0).r;
    let coverage = clamp(mask * p.a.w, 0.0, 1.0);
    let alpha = clamp(base.a, 0.0, 1.0);
    let rgb = clamp(base.rgb * (1.0 - coverage) + p.a.rgb * coverage, vec3<f32>(0.0), vec3<f32>(1.0));
    let out_alpha = clamp(alpha * (1.0 - coverage) + coverage, 0.0, 1.0);
    return vec4<f32>(rgb, out_alpha);
}
"#;

pub(crate) const REPLACE_COLOR_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // target.r, target.g, target.b, tolerance
    b: vec4<f32>, // new.r, new.g, new.b, softness
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let base = textureLoad(t0, c, 0);
    let alpha = clamp(base.a, 0.0, 1.0);
    if (alpha <= 1.0e-12) {
        return base;
    }
    let straight = vfx_straight(base);
    let diff = straight - p.a.rgb;
    let distance = sqrt((diff.r * diff.r + diff.g * diff.g + diff.b * diff.b) / 3.0);
    let tolerance = p.a.w;
    let softness = p.b.w;
    var weight = 0.0;
    if (distance <= tolerance) {
        weight = 1.0;
    } else if (softness > 0.0 && distance < tolerance + softness) {
        weight = clamp((tolerance + softness - distance) / softness, 0.0, 1.0);
    }
    if (weight <= 0.0) {
        return base;
    }
    let out_rgb = clamp(straight + (p.b.rgb - straight) * weight, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha;
    return vec4<f32>(out_rgb, alpha);
}
"#;

pub(crate) const PIXELATE_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // block_size, 0, 0, 0
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let block = u32(max(p.a.x, 1.0));
    if (block <= 1u) {
        return textureLoad(t0, c, 0);
    }
    let bx = (u32(c.x) / block) * block;
    let by = (u32(c.y) / block) * block;
    let sx = min(bx + block / 2u, u32(max(dims.x - 1, 0)));
    let sy = min(by + block / 2u, u32(max(dims.y - 1, 0)));
    return textureLoad(t0, vec2<i32>(i32(sx), i32(sy)), 0);
}
"#;

pub(crate) const SPECTRAL_MAP_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // phase, spread, mix, 0
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

fn spectral_wheel(hue: f32) -> vec3<f32> {
    let wrapped = hue - floor(hue);
    let scaled = wrapped * 6.0;
    let fl = floor(scaled);
    let sector = i32(fl) % 6;
    let frac = scaled - fl;
    if (sector == 0) {
        return vec3<f32>(1.0, frac, 0.0);
    }
    if (sector == 1) {
        return vec3<f32>(1.0 - frac, 1.0, 0.0);
    }
    if (sector == 2) {
        return vec3<f32>(0.0, 1.0, frac);
    }
    if (sector == 3) {
        return vec3<f32>(0.0, 1.0 - frac, 1.0);
    }
    if (sector == 4) {
        return vec3<f32>(frac, 0.0, 1.0);
    }
    return vec3<f32>(1.0, 0.0, 1.0 - frac);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let base = textureLoad(t0, c, 0);
    let mix = p.a.z;
    if (mix <= 0.0) {
        return base;
    }
    let alpha = clamp(base.a, 0.0, 1.0);
    if (alpha <= 1.0e-12) {
        return base;
    }
    let straight = vfx_straight(base);
    let luma = 0.2126 * straight.r + 0.7152 * straight.g + 0.0722 * straight.b;
    let spectral = spectral_wheel(p.a.x + luma * p.a.y) * luma;
    let out_rgb = clamp(straight * (1.0 - mix) + spectral * mix, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha;
    return vec4<f32>(out_rgb, alpha);
}
"#;

pub(crate) const RADIAL_RAYS_SHADER: &str = r#"
struct Params {
    a: vec4<f32>, // center.x, center.y, intensity, decay
    b: vec4<f32>, // samples, threshold, 0, 0
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var t0: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let c = pixel_coord(pos, dims);
    let intensity = p.a.z;
    let n = u32(p.b.x);
    if (intensity <= 0.0 || n < 2u) {
        return textureLoad(t0, c, 0);
    }
    let dims_f = vec2<f32>(f32(dims.x), f32(dims.y));
    let cx = p.a.x * dims_f.x;
    let cy = p.a.y * dims_f.y;
    let decay = p.a.w;
    let threshold = p.b.y;
    let denom = max(1.0 - threshold, 1.0e-6);
    var acc_rgb = vec3<f32>(0.0);
    var acc_alpha = 0.0;
    var weight_sum = 0.0;
    var weight = 1.0;
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let t = f32(i) / f32(n - 1u);
        let sx = pos.x + (cx - pos.x) * t;
        let sy = pos.y + (cy - pos.y) * t;
        let sample = vfx_sample_bilinear(t0, sx, sy, dims);
        let straight = vfx_straight(sample);
        let luma = 0.2126 * straight.r + 0.7152 * straight.g + 0.0722 * straight.b;
        let bright = clamp((luma - threshold) / denom, 0.0, 1.0);
        acc_rgb = acc_rgb + sample.rgb * bright * weight;
        acc_alpha = acc_alpha + sample.a * bright * weight;
        weight_sum = weight_sum + weight;
        weight = weight * decay;
    }
    if (weight_sum <= 0.0) {
        return textureLoad(t0, c, 0);
    }
    let base = textureLoad(t0, c, 0);
    let alpha = clamp(base.a, 0.0, 1.0);
    let scale = intensity / weight_sum;
    let rgb = clamp(base.rgb + acc_rgb * scale, vec3<f32>(0.0), vec3<f32>(1.0));
    let added_alpha = clamp(acc_alpha * scale, 0.0, 1.0);
    let out_alpha = clamp(alpha + added_alpha * (1.0 - alpha), 0.0, 1.0);
    return vec4<f32>(rgb, out_alpha);
}
"#;
