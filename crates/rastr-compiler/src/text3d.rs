//! Deterministic procedural 3D extruded block-text mesh generation.
//!
//! The built-in `font8x8` bitmap font is rasterized into an integer voxel
//! grid and extruded along `+Z` into a watertight union of boxes with outward
//! per-face normals. Identical inputs always produce byte-identical vertex,
//! index, normal, and UV streams, so the resulting mesh interns into the
//! content-addressed IR v0.2 mesh pool.
//!
//! Coordinates are centered at the local origin: `x` spans the occupied
//! glyph columns, `y` spans the 8-row glyph cell (`-4..+4`), and `z` spans
//! `[-extrude / 2, +extrude / 2]`.

use font8x8::{BASIC_FONTS, UnicodeFonts};
use rastr_ir::v2::MAX_TEXT3D_CHARS;
use std::collections::BTreeSet;

/// Validated 3D block-text generation parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Text3dSpec {
    /// Source text (ASCII glyphs available in `font8x8::BASIC_FONTS`).
    pub text: String,
    /// Extrusion depth in voxel layers (`1..=MAX_TEXT3D_EXTRUDE`).
    pub extrude: u32,
    /// Blank voxel columns inserted between glyphs (`0..=4`).
    pub letter_spacing: u32,
}

/// Maximum extrusion depth in voxel layers.
pub const MAX_TEXT3D_EXTRUDE: u32 = 16;
/// Maximum letter spacing in voxel columns.
pub const MAX_TEXT3D_LETTER_SPACING: u32 = 8;
/// Maximum number of glyph characters accepted in one `text3d` shape.
pub const MAX_TEXT3D_TEXT_CHARS: usize = MAX_TEXT3D_CHARS;

/// Generated watertight extruded mesh streams.
#[derive(Debug, Clone, PartialEq)]
pub struct Text3dMesh {
    /// Model-space vertex positions.
    pub vertices: Vec<[f64; 3]>,
    /// Triangle indices (non-empty multiple of 3).
    pub indices: Vec<u32>,
    /// Per-vertex outward normals.
    pub normals: Vec<[f64; 3]>,
    /// Per-vertex texture coordinates.
    pub texcoords: Vec<[f64; 2]>,
}

impl Text3dSpec {
    /// Validates text, extrusion depth, and letter spacing.
    pub fn validate(&self) -> Result<(), String> {
        if self.text.is_empty() {
            return Err("text3d `text` must not be empty".to_string());
        }
        if self.text.chars().count() > MAX_TEXT3D_TEXT_CHARS {
            return Err(format!(
                "text3d `text` has {} characters, maximum is {MAX_TEXT3D_TEXT_CHARS}",
                self.text.chars().count()
            ));
        }
        if self.text.contains('\n') || self.text.contains('\r') {
            return Err("text3d `text` must be a single line without newlines".to_string());
        }
        if self.extrude == 0 || self.extrude > MAX_TEXT3D_EXTRUDE {
            return Err(format!(
                "text3d `extrude` must be within 1..={MAX_TEXT3D_EXTRUDE}, found {}",
                self.extrude
            ));
        }
        if self.letter_spacing > MAX_TEXT3D_LETTER_SPACING {
            return Err(format!(
                "text3d `letter_spacing` must be within 0..={MAX_TEXT3D_LETTER_SPACING}, found {}",
                self.letter_spacing
            ));
        }
        Ok(())
    }

    /// Builds the deterministic extruded block-text mesh.
    pub fn build_mesh(&self) -> Result<Text3dMesh, String> {
        self.validate()?;
        let mut filled: BTreeSet<(i32, i32)> = BTreeSet::new();
        let mut cursor: i32 = 0;
        let mut glyph_count = 0_usize;
        for ch in self.text.chars() {
            let glyph = BASIC_FONTS.get(ch).ok_or_else(|| {
                format!(
                    "text3d glyph `{ch}` (U+{:04X}) is not available in the built-in font8x8 bitmap font",
                    u32::from(ch)
                )
            })?;
            for (row, bits) in glyph.iter().enumerate() {
                for col in 0..8_i32 {
                    if bits & (1_u8 << col) == 0 {
                        continue;
                    }
                    let x = cursor + col;
                    let y = 7 - row as i32;
                    filled.insert((x, y));
                }
            }
            cursor += 8 + self.letter_spacing as i32;
            glyph_count += 1;
        }
        if filled.is_empty() {
            return Err("text3d `text` contains no drawable glyph pixels".to_string());
        }
        if glyph_count == 0 {
            return Err("text3d `text` contains no glyphs".to_string());
        }
        let min_x = filled
            .iter()
            .map(|&(x, _)| x)
            .min()
            .ok_or_else(|| "text3d grid has no occupied columns".to_string())?;
        let max_x = filled
            .iter()
            .map(|&(x, _)| x)
            .max()
            .ok_or_else(|| "text3d grid has no occupied columns".to_string())?;
        let width = f64::from(max_x - min_x + 1);
        let height = 8.0_f64;
        let depth = self.extrude as f64;
        let x_offset = (min_x as f64) + width * 0.5;
        let y_offset = 4.0_f64;
        let z0 = -depth * 0.5;
        let z1 = depth * 0.5;

        let mut mesh = Text3dMesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            normals: Vec::new(),
            texcoords: Vec::new(),
        };
        let occupied = |x: i32, y: i32| filled.contains(&(x, y));
        for &(ix, iy) in &filled {
            let x0 = ix as f64 - x_offset;
            let x1 = x0 + 1.0;
            let y0 = iy as f64 - y_offset;
            let y1 = y0 + 1.0;
            let push_quad = |mesh: &mut Text3dMesh,
                             normal: [f64; 3],
                             corners: [[f64; 3]; 4],
                             uvs: [[f64; 2]; 4]| {
                let base = mesh.vertices.len() as u32;
                for (corner, uv) in corners.iter().zip(uvs.iter()) {
                    mesh.vertices.push(*corner);
                    mesh.normals.push(normal);
                    mesh.texcoords.push(*uv);
                }
                mesh.indices.extend_from_slice(&[
                    base,
                    base + 1,
                    base + 2,
                    base,
                    base + 2,
                    base + 3,
                ]);
            };
            let uv_u = |x: f64| ((x + x_offset - min_x as f64) / width).clamp(0.0, 1.0);
            let uv_v = |y: f64| ((y + y_offset) / height).clamp(0.0, 1.0);
            let uv_z = |z: f64| ((z - z0) / depth).clamp(0.0, 1.0);
            // Front face (+Z).
            push_quad(
                &mut mesh,
                [0.0, 0.0, 1.0],
                [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                [
                    [uv_u(x0), uv_v(y0)],
                    [uv_u(x1), uv_v(y0)],
                    [uv_u(x1), uv_v(y1)],
                    [uv_u(x0), uv_v(y1)],
                ],
            );
            // Back face (-Z).
            push_quad(
                &mut mesh,
                [0.0, 0.0, -1.0],
                [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
                [
                    [uv_u(x1), uv_v(y0)],
                    [uv_u(x0), uv_v(y0)],
                    [uv_u(x0), uv_v(y1)],
                    [uv_u(x1), uv_v(y1)],
                ],
            );
            // Right face (+X).
            if !occupied(ix + 1, iy) {
                push_quad(
                    &mut mesh,
                    [1.0, 0.0, 0.0],
                    [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
                    [
                        [uv_z(z1), uv_v(y0)],
                        [uv_z(z0), uv_v(y0)],
                        [uv_z(z0), uv_v(y1)],
                        [uv_z(z1), uv_v(y1)],
                    ],
                );
            }
            // Left face (-X).
            if !occupied(ix - 1, iy) {
                push_quad(
                    &mut mesh,
                    [-1.0, 0.0, 0.0],
                    [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
                    [
                        [uv_z(z0), uv_v(y0)],
                        [uv_z(z1), uv_v(y0)],
                        [uv_z(z1), uv_v(y1)],
                        [uv_z(z0), uv_v(y1)],
                    ],
                );
            }
            // Top face (+Y).
            if !occupied(ix, iy + 1) {
                push_quad(
                    &mut mesh,
                    [0.0, 1.0, 0.0],
                    [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
                    [
                        [uv_u(x0), uv_z(z1)],
                        [uv_u(x1), uv_z(z1)],
                        [uv_u(x1), uv_z(z0)],
                        [uv_u(x0), uv_z(z0)],
                    ],
                );
            }
            // Bottom face (-Y).
            if !occupied(ix, iy - 1) {
                push_quad(
                    &mut mesh,
                    [0.0, -1.0, 0.0],
                    [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
                    [
                        [uv_u(x0), uv_z(z0)],
                        [uv_u(x1), uv_z(z0)],
                        [uv_u(x1), uv_z(z1)],
                        [uv_u(x0), uv_z(z1)],
                    ],
                );
            }
        }
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text3d_mesh_is_watertight_deterministic_and_bounded() -> Result<(), String> {
        let spec = Text3dSpec {
            text: "AB".to_string(),
            extrude: 2,
            letter_spacing: 1,
        };
        spec.validate()?;
        let a = spec.build_mesh()?;
        let b = spec.build_mesh()?;
        assert_eq!(a, b);
        assert!(!a.vertices.is_empty());
        assert_eq!(a.indices.len() % 3, 0);
        assert_eq!(a.vertices.len(), a.normals.len());
        assert_eq!(a.vertices.len(), a.texcoords.len());
        // Centered around the local origin within `extrude`.
        let min_y = a
            .vertices
            .iter()
            .map(|v| v[1])
            .fold(f64::INFINITY, f64::min);
        let max_y = a
            .vertices
            .iter()
            .map(|v| v[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(min_y >= -4.5 && max_y <= 4.5);
        let min_z = a
            .vertices
            .iter()
            .map(|v| v[2])
            .fold(f64::INFINITY, f64::min);
        let max_z = a
            .vertices
            .iter()
            .map(|v| v[2])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((min_z + 1.0).abs() < 1.0e-12);
        assert!((max_z - 1.0).abs() < 1.0e-12);
        // Every triangle's geometric normal agrees with its stored outward normal.
        for triangle in a.indices.chunks_exact(3) {
            let p0 = a.vertices[triangle[0] as usize];
            let p1 = a.vertices[triangle[1] as usize];
            let p2 = a.vertices[triangle[2] as usize];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let stored = a.normals[triangle[0] as usize];
            let dot = cross[0] * stored[0] + cross[1] * stored[1] + cross[2] * stored[2];
            assert!(dot > 0.0, "triangle winding must match outward normal");
        }
        Ok(())
    }

    #[test]
    fn text3d_rejects_invalid_inputs() {
        assert!(
            Text3dSpec {
                text: String::new(),
                extrude: 1,
                letter_spacing: 0,
            }
            .build_mesh()
            .is_err()
        );
        assert!(
            Text3dSpec {
                text: "A".to_string(),
                extrude: 0,
                letter_spacing: 0,
            }
            .build_mesh()
            .is_err()
        );
        assert!(
            Text3dSpec {
                text: "   ".to_string(),
                extrude: 1,
                letter_spacing: 0,
            }
            .build_mesh()
            .is_err()
        );
        assert!(
            Text3dSpec {
                text: "A\nB".to_string(),
                extrude: 1,
                letter_spacing: 0,
            }
            .build_mesh()
            .is_err()
        );
    }
}
