//! 2D affine transforms, parenting validation, and world-matrix resolution.
//!
//! Local transforms combine into world-space 3x3 homogeneous matrices in
//! topological (parent-before-child) order. Parent graphs must be acyclic;
//! cycles are rejected with the full cycle path.

use crate::math::sin_cos_deg;
use crate::spec::CompileError;
use std::collections::BTreeMap;

/// 3x3 homogeneous 2D affine matrix in row-major order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine2D {
    /// Row-major 3x3 matrix; points are column vectors `[x, y, 1]^T`.
    pub m: [[f64; 3]; 3],
}

impl Affine2D {
    /// Identity transform.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// Translation matrix.
    #[must_use]
    pub fn translation(tx: f64, ty: f64) -> Self {
        Self {
            m: [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]],
        }
    }

    /// Rotation matrix for `degrees` counter-clockwise (y-down coordinate
    /// system means positive angles rotate clockwise on screen).
    #[must_use]
    pub fn rotation_deg(degrees: f64) -> Self {
        let (sin, cos) = sin_cos_deg(degrees);
        Self {
            m: [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// Non-uniform scale matrix.
    #[must_use]
    pub fn scale(sx: f64, sy: f64) -> Self {
        Self {
            m: [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// X-axis shear matrix by `degrees`.
    #[must_use]
    pub fn skew_x_deg(degrees: f64) -> Self {
        let (sin, cos) = sin_cos_deg(degrees);
        let tangent = if cos.abs() < 1e-15 { 0.0 } else { sin / cos };
        Self {
            m: [[1.0, tangent, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// Matrix composition `self * rhs` (apply `rhs` first, then `self`).
    #[must_use]
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [[0.0_f64; 3]; 3];
        for row in 0..3 {
            for col in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += self.m[row][k] * rhs.m[k][col];
                }
                out[row][col] = sum;
            }
        }
        Self { m: out }
    }

    /// Transforms a 2D point.
    #[must_use]
    pub fn apply_point(&self, point: [f64; 2]) -> [f64; 2] {
        [
            self.m[0][0] * point[0] + self.m[0][1] * point[1] + self.m[0][2],
            self.m[1][0] * point[0] + self.m[1][1] * point[1] + self.m[1][2],
        ]
    }

    /// Transforms a 2D direction (ignores translation).
    #[must_use]
    pub fn apply_vector(&self, vector: [f64; 2]) -> [f64; 2] {
        [
            self.m[0][0] * vector[0] + self.m[0][1] * vector[1],
            self.m[1][0] * vector[0] + self.m[1][1] * vector[1],
        ]
    }

    /// Returns the inverse transform, or `None` when the linear part is
    /// singular (zero area after scaling).
    #[must_use]
    pub fn inverse(&self) -> Option<Self> {
        let a = self.m[0][0];
        let b = self.m[0][1];
        let c = self.m[1][0];
        let d = self.m[1][1];
        let tx = self.m[0][2];
        let ty = self.m[1][2];
        let det = a * d - b * c;
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        let ia = d * inv_det;
        let ib = -b * inv_det;
        let ic = -c * inv_det;
        let id = a * inv_det;
        let itx = -(ia * tx + ib * ty);
        let ity = -(ic * tx + id * ty);
        Some(Self {
            m: [[ia, ib, itx], [ic, id, ity], [0.0, 0.0, 1.0]],
        })
    }

    /// Returns the translation column.
    #[must_use]
    pub fn translation_component(&self) -> [f64; 2] {
        [self.m[0][2], self.m[1][2]]
    }

    /// True if the linear part is (within tolerance) the identity, i.e. the
    /// transform is a pure translation.
    #[must_use]
    pub fn is_pure_translation(&self) -> bool {
        (self.m[0][0] - 1.0).abs() < 1e-12
            && self.m[0][1].abs() < 1e-12
            && self.m[1][0].abs() < 1e-12
            && (self.m[1][1] - 1.0).abs() < 1e-12
    }
}

/// Full local transform channels for one element at one instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform2D {
    /// Translation applied after rotation/scale around the anchor.
    pub position: [f64; 2],
    /// Pivot/origin in local shape coordinates.
    pub anchor: [f64; 2],
    /// Scale factors `[sx, sy]`.
    pub scale: [f64; 2],
    /// Rotation in degrees.
    pub rotation: f64,
    /// X shear in degrees.
    pub skew: f64,
    /// Opacity in `[0, 1]`.
    pub opacity: f64,
}

impl Default for Transform2D {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0],
            anchor: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation: 0.0,
            skew: 0.0,
            opacity: 1.0,
        }
    }
}

impl Transform2D {
    /// Composes the local transform:
    /// `T(position) * R(rotation) * Skew(skew) * S(scale) * T(-anchor)`.
    #[must_use]
    pub fn matrix(&self) -> Affine2D {
        let translate_pos = Affine2D::translation(self.position[0], self.position[1]);
        let rotate = Affine2D::rotation_deg(self.rotation);
        let skew = Affine2D::skew_x_deg(self.skew);
        let scale = Affine2D::scale(self.scale[0], self.scale[1]);
        let translate_anchor = Affine2D::translation(-self.anchor[0], -self.anchor[1]);
        translate_pos
            .mul(&rotate)
            .mul(&skew)
            .mul(&scale)
            .mul(&translate_anchor)
    }
}

/// One scene-graph node with its resolved local transform.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneNode {
    /// Unique node id.
    pub id: String,
    /// Optional parent node id.
    pub parent: Option<String>,
    /// Local transform at the evaluated instant.
    pub transform: Transform2D,
}

/// Validates that every parent exists and the parent graph is acyclic.
///
/// Cycles are reported as `a -> b -> ... -> a`.
pub fn validate_parent_graph(
    parents: &BTreeMap<String, Option<String>>,
) -> Result<(), CompileError> {
    for id in parents.keys() {
        let mut path: Vec<String> = Vec::new();
        let mut index_of: BTreeMap<String, usize> = BTreeMap::new();
        let mut current = Some(id.clone());
        while let Some(node) = current {
            if let Some(&start) = index_of.get(&node) {
                let mut cycle: Vec<String> = path[start..].to_vec();
                cycle.push(node.clone());
                return Err(CompileError::ParentCycle { path: cycle });
            }
            index_of.insert(node.clone(), path.len());
            path.push(node.clone());
            let Some(parent_ref) = parents.get(&node) else {
                return Err(CompileError::UnknownParent {
                    id: node,
                    parent: "<missing>".to_string(),
                });
            };
            match parent_ref {
                None => break,
                Some(parent) => {
                    if !parents.contains_key(parent) {
                        return Err(CompileError::UnknownParent {
                            id: node,
                            parent: parent.clone(),
                        });
                    }
                    current = Some(parent.clone());
                }
            }
        }
    }
    Ok(())
}

/// Resolves world-space matrices in topological order (parents before
/// children) for the supplied nodes.
pub fn resolve_world_matrices(
    nodes: &[SceneNode],
) -> Result<BTreeMap<String, Affine2D>, CompileError> {
    let mut parents: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut by_id: BTreeMap<String, &SceneNode> = BTreeMap::new();
    for node in nodes {
        if by_id.insert(node.id.clone(), node).is_some() {
            return Err(CompileError::DuplicateExpandedId {
                expanded_id: node.id.clone(),
            });
        }
        parents.insert(node.id.clone(), node.parent.clone());
    }
    validate_parent_graph(&parents)?;

    let mut resolved: BTreeMap<String, Affine2D> = BTreeMap::new();
    for node in nodes {
        resolve_node(&node.id, &by_id, &mut resolved)?;
    }
    Ok(resolved)
}

fn resolve_node(
    id: &str,
    by_id: &BTreeMap<String, &SceneNode>,
    resolved: &mut BTreeMap<String, Affine2D>,
) -> Result<Affine2D, CompileError> {
    if let Some(matrix) = resolved.get(id) {
        return Ok(*matrix);
    }
    let node = by_id.get(id).ok_or_else(|| CompileError::UnknownParent {
        id: id.to_string(),
        parent: "<missing>".to_string(),
    })?;
    let local = node.transform.matrix();
    let world = match &node.parent {
        Some(parent_id) => {
            let parent_world = resolve_node(parent_id, by_id, resolved)?;
            parent_world.mul(&local)
        }
        None => local,
    };
    resolved.insert(id.to_string(), world);
    Ok(world)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_point_close(actual: [f64; 2], expected: [f64; 2]) {
        assert!(
            (actual[0] - expected[0]).abs() < 1e-9 && (actual[1] - expected[1]).abs() < 1e-9,
            "actual {actual:?} != expected {expected:?}"
        );
    }

    #[test]
    fn three_level_parent_child_grandchild_composition() -> Result<(), Box<dyn std::error::Error>> {
        // Parent translates by (10, 0) and rotates 90 degrees around its origin.
        // Child translates by (5, 0) relative to parent.
        // Grandchild translates by (2, 0) relative to child.
        let parent = SceneNode {
            id: "parent".to_string(),
            parent: None,
            transform: Transform2D {
                position: [10.0, 0.0],
                rotation: 90.0,
                ..Transform2D::default()
            },
        };
        let child = SceneNode {
            id: "child".to_string(),
            parent: Some("parent".to_string()),
            transform: Transform2D {
                position: [5.0, 0.0],
                ..Transform2D::default()
            },
        };
        let grandchild = SceneNode {
            id: "grandchild".to_string(),
            parent: Some("child".to_string()),
            transform: Transform2D {
                position: [2.0, 0.0],
                ..Transform2D::default()
            },
        };
        let resolved = resolve_world_matrices(&[grandchild, child, parent])?;

        // Parent local origin -> (10, 0).
        assert_point_close(resolved["parent"].apply_point([0.0, 0.0]), [10.0, 0.0]);
        // Child origin: parent maps (5, 0) -> rotate 90 => (0, 5) + (10, 0) = (10, 5).
        assert_point_close(resolved["child"].apply_point([0.0, 0.0]), [10.0, 5.0]);
        // Grandchild origin: child origin + (2,0) rotated by parent = (10, 7).
        assert_point_close(resolved["grandchild"].apply_point([0.0, 0.0]), [10.0, 7.0]);
        Ok(())
    }

    #[test]
    fn grandchild_translation_is_rotated_by_all_ancestors() -> Result<(), Box<dyn std::error::Error>>
    {
        let nodes = vec![
            SceneNode {
                id: "a".to_string(),
                parent: None,
                transform: Transform2D {
                    position: [1.0, 2.0],
                    ..Transform2D::default()
                },
            },
            SceneNode {
                id: "b".to_string(),
                parent: Some("a".to_string()),
                transform: Transform2D {
                    scale: [2.0, 2.0],
                    ..Transform2D::default()
                },
            },
            SceneNode {
                id: "c".to_string(),
                parent: Some("b".to_string()),
                transform: Transform2D {
                    position: [3.0, 4.0],
                    ..Transform2D::default()
                },
            },
        ];
        let resolved = resolve_world_matrices(&nodes)?;
        // a: translate (1,2), b: scale 2 inside a, c: translate (3,4) inside b.
        // c local point (0,0) -> b scale => (6,8) -> a translate => (7,10).
        assert_point_close(resolved["c"].apply_point([0.0, 0.0]), [7.0, 10.0]);
        Ok(())
    }

    #[test]
    fn cycle_is_rejected_with_path() -> Result<(), Box<dyn std::error::Error>> {
        let mut parents = BTreeMap::new();
        parents.insert("a".to_string(), Some("b".to_string()));
        parents.insert("b".to_string(), Some("c".to_string()));
        parents.insert("c".to_string(), Some("a".to_string()));
        let error = match validate_parent_graph(&parents) {
            Ok(()) => return Err("cycle must fail".into()),
            Err(error) => error,
        };
        match error {
            CompileError::ParentCycle { path } => {
                assert_eq!(path.first().map(String::as_str), Some("a"));
                assert_eq!(path.last().map(String::as_str), Some("a"));
                assert!(path.contains(&"b".to_string()));
                assert!(path.contains(&"c".to_string()));
            }
            other => return Err(format!("expected ParentCycle, got {other}").into()),
        }
        Ok(())
    }

    #[test]
    fn self_parent_is_rejected_as_cycle() {
        let mut parents = BTreeMap::new();
        parents.insert("a".to_string(), Some("a".to_string()));
        assert!(matches!(
            validate_parent_graph(&parents),
            Err(CompileError::ParentCycle { .. })
        ));
    }

    #[test]
    fn unknown_parent_is_rejected() {
        let mut parents = BTreeMap::new();
        parents.insert("child".to_string(), Some("missing".to_string()));
        assert!(matches!(
            validate_parent_graph(&parents),
            Err(CompileError::UnknownParent { .. })
        ));
    }

    #[test]
    fn inverse_round_trips_points() -> Result<(), Box<dyn std::error::Error>> {
        let transform = Transform2D {
            position: [30.0, -12.0],
            anchor: [4.0, 4.0],
            scale: [1.5, 0.5],
            rotation: 37.0,
            skew: 5.0,
            opacity: 0.8,
        }
        .matrix();
        let inv = match transform.inverse() {
            Some(inv) => inv,
            None => return Err("transform must be invertible".into()),
        };
        let point = [11.0, 7.5];
        let back = inv.apply_point(transform.apply_point(point));
        assert_point_close(back, point);
        Ok(())
    }

    #[test]
    fn pure_translation_detection() {
        assert!(Affine2D::translation(5.0, -3.0).is_pure_translation());
        assert!(!Affine2D::rotation_deg(10.0).is_pure_translation());
        assert!(!Affine2D::scale(1.0, 2.0).is_pure_translation());
    }
}
