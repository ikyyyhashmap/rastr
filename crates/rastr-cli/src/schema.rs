//! Deterministic JSON Schema documents for the `rastr` ecosystem.
//!
//! The documents are hand-authored with [`serde_json::json!`] against the
//! strict YAML frontend (`SceneSpec`), the deterministic `--plan` output
//! grammar, and the color scope report (`ColorScopes`). All documents use JSON
//! Schema draft 2020-12, declare `additionalProperties: false` on objects, and
//! serialize through `serde_json`'s sorted map backend so repeated runs are
//! byte-identical.

use serde_json::{Map, Value, json};

/// Draft 2020-12 meta-schema URI.
const DRAFT_2020_12: &str = "https://json-schema.org/draft/2020-12/schema";
/// Base URI for all `rastr` schema identifiers.
const SCHEMA_BASE: &str = "https://rastr.dev/schema/";

/// Builds a reference to a local JSON Schema definition.
fn reference(name: &str) -> Value {
    json!({ "$ref": format!("#/$defs/{name}") })
}

/// Builds a draft 2020-12 schema document envelope.
fn document(id: &str, title: &str, description: &str, body: Value) -> Value {
    let mut properties = match body {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    properties.insert(
        "$schema".to_string(),
        Value::String(DRAFT_2020_12.to_string()),
    );
    properties.insert(
        "$id".to_string(),
        Value::String(format!("{SCHEMA_BASE}{id}")),
    );
    properties.insert("title".to_string(), Value::String(title.to_string()));
    properties.insert(
        "description".to_string(),
        Value::String(description.to_string()),
    );
    Value::Object(properties)
}

/// Builds an object schema with `additionalProperties: false` and optional
/// `required` field.
fn object(properties: Value, required: &[&str]) -> Value {
    if required.is_empty() {
        json!({
            "type": "object",
            "properties": properties,
            "additionalProperties": false
        })
    } else {
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false
        })
    }
}

/// Builds the tagged (`type:` key) and single-key compact mapping variants of
/// an effect-like YAML mapping (`{type: <name>, ...}` or `{<name>: {...}}`).
fn tagged_or_compact(names: &[&str], fields: Value, required: &[&str]) -> Value {
    let field_map = match &fields {
        Value::Object(map) => map.clone(),
        _ => Map::new(),
    };
    let mut tagged_properties = field_map;
    tagged_properties.insert("type".to_string(), json!({ "enum": names }));
    let mut tagged_required = vec![json!("type")];
    for field in required {
        tagged_required.push(json!(field));
    }
    let tagged = json!({
        "type": "object",
        "properties": Value::Object(tagged_properties),
        "required": Value::Array(tagged_required),
        "additionalProperties": false
    });
    let mut branches = vec![tagged];
    for name in names {
        let alias = *name;
        let compact_fields = json!({
            "type": "object",
            "properties": fields.clone(),
            "required": required,
            "additionalProperties": false
        });
        let mut properties = Map::new();
        properties.insert(alias.to_string(), compact_fields);
        branches.push(json!({
            "type": "object",
            "properties": Value::Object(properties),
            "required": [alias],
            "additionalProperties": false
        }));
    }
    json!({ "oneOf": Value::Array(branches) })
}

/// Builds a plan line grammar definition for one parsed plan line record.
fn plan_line(kind: &str, indent: u32, pattern: &str, fields: Value, required: &[&str]) -> Value {
    let mut properties = match fields {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    properties.insert("kind".to_string(), json!({ "const": kind }));
    properties.insert(
        "line".to_string(),
        json!({ "type": "string", "pattern": pattern }),
    );
    properties.insert("indent".to_string(), json!({ "const": indent }));
    let mut all_required = vec![json!("kind"), json!("line"), json!("indent")];
    for field in required {
        all_required.push(json!(field));
    }
    json!({
        "type": "object",
        "properties": Value::Object(properties),
        "required": Value::Array(all_required),
        "additionalProperties": false
    })
}

/// Returns the deterministic JSON Schema document for scene YAML.
pub(crate) fn scene_schema() -> Value {
    let color = json!({
        "type": "string",
        "pattern": "^#[0-9a-fA-F]{6}$",
        "description": "sRGB color in #rrggbb hex form."
    });
    let rational = json!({
        "type": "string",
        "pattern": "^[0-9]+/[0-9]+$",
        "description": "Rational number formatted as <num>/<den> with non-zero u32 components."
    });
    let u32_schema = json!({ "type": "integer", "minimum": 0, "maximum": 4294967295u64 });
    let u64_schema = json!({ "type": "integer", "minimum": 0 });
    let vec2 = json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 2,
        "maxItems": 2
    });
    let vec3 = json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 3,
        "maxItems": 3
    });
    let vec4 = json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 4,
        "maxItems": 4
    });
    let number_or_vec3 = json!({
        "oneOf": [
            { "type": "number" },
            { "$ref": "#/$defs/vec3" }
        ]
    });
    let unit = json!({ "type": "number", "minimum": 0, "maximum": 1 });
    let non_negative = json!({ "type": "number", "minimum": 0 });

    let curve = json!({
        "description": "Easing curve: a named curve, a 4-number cubic Bezier, or a tagged/untagged curve mapping.",
        "oneOf": [
            { "type": "string", "enum": ["hold", "step", "linear", "ease_in", "ease_out", "ease_in_out", "bounce", "elastic"] },
            { "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4 },
            object(json!({ "cubic_bezier": { "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4 } }), &["cubic_bezier"]),
            object(json!({
                "type": { "const": "cubic_bezier" },
                "x1": { "type": "number", "minimum": 0, "maximum": 1 },
                "y1": { "type": "number" },
                "x2": { "type": "number", "minimum": 0, "maximum": 1 },
                "y2": { "type": "number" }
            }), &["type", "x1", "y1", "x2", "y2"]),
            object(json!({
                "spring": object(json!({
                    "stiffness": { "type": "number", "exclusiveMinimum": 0 },
                    "damping": { "type": "number", "minimum": 0 },
                    "mass": { "type": "number", "exclusiveMinimum": 0 }
                }), &["stiffness", "damping", "mass"])
            }), &["spring"]),
            object(json!({
                "type": { "const": "spring" },
                "stiffness": { "type": "number", "exclusiveMinimum": 0 },
                "damping": { "type": "number", "minimum": 0 },
                "mass": { "type": "number", "exclusiveMinimum": 0 }
            }), &["type", "stiffness", "damping", "mass"]),
            object(json!({
                "cyclic": object(json!({
                    "period": { "type": "integer", "minimum": 1 }
                }), &["period"])
            }), &["cyclic"]),
            object(json!({
                "type": { "const": "cyclic" },
                "period": { "type": "integer", "minimum": 1 }
            }), &["type", "period"])
        ]
    });

    let physics = json!({
        "type": "object",
        "properties": {
            "gravity": { "type": "number" },
            "velocity": { "$ref": "#/$defs/vec2" }
        },
        "minProperties": 1,
        "maxProperties": 1,
        "additionalProperties": false
    });

    let keyframe_scalar = object(
        json!({
            "frame": { "$ref": "#/$defs/u64" },
            "value": { "type": "number" },
            "ease_out": { "$ref": "#/$defs/curve" }
        }),
        &["frame", "value", "ease_out"],
    );
    let keyframe_vec2 = object(
        json!({
            "frame": { "$ref": "#/$defs/u64" },
            "value": { "$ref": "#/$defs/vec2" },
            "ease_out": { "$ref": "#/$defs/curve" }
        }),
        &["frame", "value", "ease_out"],
    );
    let keyframe_vec3 = object(
        json!({
            "frame": { "$ref": "#/$defs/u64" },
            "value": { "$ref": "#/$defs/vec3" },
            "ease_out": { "$ref": "#/$defs/curve" }
        }),
        &["frame", "value", "ease_out"],
    );

    let track_scalar = json!({
        "oneOf": [
            { "type": "array", "items": { "$ref": "#/$defs/keyframeScalar" }, "minItems": 1 },
            object(json!({
                "keyframes": { "type": "array", "items": { "$ref": "#/$defs/keyframeScalar" }, "minItems": 1 }
            }), &["keyframes"])
        ]
    });
    let track_vec2 = json!({
        "oneOf": [
            { "type": "array", "items": { "$ref": "#/$defs/keyframeVec2" }, "minItems": 1 },
            object(json!({
                "keyframes": { "type": "array", "items": { "$ref": "#/$defs/keyframeVec2" }, "minItems": 1 }
            }), &["keyframes"])
        ]
    });
    let track_vec3 = json!({
        "oneOf": [
            { "type": "array", "items": { "$ref": "#/$defs/keyframeVec3" }, "minItems": 1 },
            object(json!({
                "keyframes": { "type": "array", "items": { "$ref": "#/$defs/keyframeVec3" }, "minItems": 1 }
            }), &["keyframes"])
        ]
    });

    let anim_scalar = json!({
        "oneOf": [
            { "type": "number" },
            object(json!({
                "from": { "type": "number" },
                "to": { "type": "number" },
                "ease": { "$ref": "#/$defs/curve" },
                "curve": { "$ref": "#/$defs/curve" }
            }), &["from", "to"]),
            object(json!({ "expr": { "type": "string" } }), &["expr"]),
            object(json!({ "expression": { "type": "string" } }), &["expression"]),
            object(json!({
                "keyframes": { "type": "array", "items": { "$ref": "#/$defs/keyframeScalar" }, "minItems": 1 }
            }), &["keyframes"])
        ]
    });
    let anim_vec2 = json!({
        "oneOf": [
            { "$ref": "#/$defs/vec2" },
            object(json!({
                "from": { "$ref": "#/$defs/vec2" },
                "to": { "$ref": "#/$defs/vec2" },
                "ease": { "$ref": "#/$defs/curve" },
                "curve": { "$ref": "#/$defs/curve" },
                "physics": { "$ref": "#/$defs/physics" }
            }), &["from", "to"]),
            object(json!({
                "keyframes": { "type": "array", "items": { "$ref": "#/$defs/keyframeVec2" }, "minItems": 1 }
            }), &["keyframes"])
        ]
    });
    let anim_vec3 = json!({
        "oneOf": [
            { "$ref": "#/$defs/vec3" },
            { "type": "number" },
            object(json!({
                "from": { "$ref": "#/$defs/vec3" },
                "to": { "$ref": "#/$defs/vec3" },
                "curve": { "$ref": "#/$defs/curve" },
                "ease": { "$ref": "#/$defs/curve" }
            }), &["from", "to"]),
            object(json!({
                "keyframes": { "type": "array", "items": { "$ref": "#/$defs/keyframeVec3" }, "minItems": 1 }
            }), &["keyframes"])
        ]
    });

    let element_track = object(
        json!({
            "pos": { "$ref": "#/$defs/trackVec2" },
            "dim": { "$ref": "#/$defs/trackVec2" },
            "anchor": { "$ref": "#/$defs/trackVec2" },
            "scale": { "$ref": "#/$defs/trackVec2" },
            "rotation": { "$ref": "#/$defs/trackScalar" },
            "skew": { "$ref": "#/$defs/trackScalar" },
            "opacity": { "$ref": "#/$defs/trackScalar" },
            "z": { "$ref": "#/$defs/trackScalar" },
            "rotate_x": { "$ref": "#/$defs/trackScalar" },
            "rotateX": { "$ref": "#/$defs/trackScalar" },
            "rotate_y": { "$ref": "#/$defs/trackScalar" },
            "rotateY": { "$ref": "#/$defs/trackScalar" },
            "rotate_z": { "$ref": "#/$defs/trackScalar" },
            "rotateZ": { "$ref": "#/$defs/trackScalar" }
        }),
        &[],
    );
    let transform = object(
        json!({
            "position": { "$ref": "#/$defs/animVec2" },
            "anchor": { "$ref": "#/$defs/animVec2" },
            "scale": { "$ref": "#/$defs/animVec2" },
            "rotation": { "$ref": "#/$defs/animScalar" },
            "skew": { "$ref": "#/$defs/animScalar" },
            "opacity": { "$ref": "#/$defs/animScalar" }
        }),
        &[],
    );
    let transform3d_track = object(
        json!({
            "pos": { "$ref": "#/$defs/trackVec3" },
            "rot_x": { "$ref": "#/$defs/trackScalar" },
            "rot_y": { "$ref": "#/$defs/trackScalar" },
            "rot_z": { "$ref": "#/$defs/trackScalar" },
            "scale": { "$ref": "#/$defs/trackVec3" }
        }),
        &[],
    );
    let transform3d = object(
        json!({
            "pos": { "$ref": "#/$defs/animVec3" },
            "rot_x": { "$ref": "#/$defs/animScalar" },
            "rot_y": { "$ref": "#/$defs/animScalar" },
            "rot_z": { "$ref": "#/$defs/animScalar" },
            "scale": { "$ref": "#/$defs/animVec3" },
            "track": { "$ref": "#/$defs/transform3dTrack" }
        }),
        &[],
    );

    let repeat_mode = json!({
        "description": "Repeat layout mode: `linear` or `{radial|grid: {...}}` / `{type: radial|grid, ...}`.",
        "oneOf": [
            { "const": "linear" },
            object(json!({
                "radius": { "type": "number" },
                "start_deg": { "type": "number" },
                "sweep_deg": { "type": "number" }
            }), &[]),
            object(json!({
                "type": { "const": "radial" },
                "radius": { "type": "number" },
                "start_deg": { "type": "number" },
                "sweep_deg": { "type": "number" }
            }), &["type"]),
            object(json!({
                "radial": object(json!({
                    "radius": { "type": "number" },
                    "start_deg": { "type": "number" },
                    "sweep_deg": { "type": "number" }
                }), &[])
            }), &["radial"]),
            object(json!({
                "type": { "const": "grid" },
                "cols": { "type": "integer", "minimum": 1 },
                "spacing": { "$ref": "#/$defs/vec2" }
            }), &["type", "cols"]),
            object(json!({
                "grid": object(json!({
                    "cols": { "type": "integer", "minimum": 1 },
                    "spacing": { "$ref": "#/$defs/vec2" }
                }), &["cols"])
            }), &["grid"])
        ]
    });
    let repeat = object(
        json!({
            "count": { "type": "integer", "minimum": 1 },
            "step_pos": { "$ref": "#/$defs/vec2" },
            "step_delay": { "$ref": "#/$defs/u64" },
            "mode": { "$ref": "#/$defs/repeatMode" }
        }),
        &["count"],
    );

    let svg_path_keyframe = object(
        json!({
            "frame": { "$ref": "#/$defs/u64" },
            "data": { "type": "string", "minLength": 1 }
        }),
        &["frame", "data"],
    );
    let svg_stroke = object(
        json!({
            "color": { "$ref": "#/$defs/color" },
            "width": { "type": "number", "minimum": 0 },
            "join": { "type": "string", "enum": ["miter", "round", "bevel"] },
            "cap": { "type": "string", "enum": ["butt", "round", "square"] }
        }),
        &["color"],
    );

    let text_animator = object(
        json!({
            "unit": { "type": "string", "enum": ["char", "character", "word"] },
            "progress": { "$ref": "#/$defs/animScalar" },
            "stagger": { "type": "number" },
            "opacity": { "$ref": "#/$defs/vec2" },
            "scale": { "$ref": "#/$defs/vec2" },
            "y_offset": { "$ref": "#/$defs/vec2" },
            "color": { "$ref": "#/$defs/color" },
            "selector_start": { "$ref": "#/$defs/animScalar" }
        }),
        &[],
    );

    let material3d = object(
        json!({
            "base_color": { "$ref": "#/$defs/color" },
            "shading": { "type": "string", "enum": ["flat", "lambert", "blinn_phong", "blinnphong", "Flat", "Lambert", "BlinnPhong"] },
            "shininess": { "type": "number", "exclusiveMinimum": 0 },
            "metallic": { "type": "number", "minimum": 0, "maximum": 1 },
            "roughness": { "type": "number", "minimum": 0.02, "maximum": 1 },
            "emissive": { "$ref": "#/$defs/color" },
            "base_color_texture": { "type": "string", "minLength": 1 },
            "metallic_roughness_texture": { "type": "string", "minLength": 1 },
            "normal_map": { "type": "string", "minLength": 1 },
            "normal_scale": { "type": "number", "minimum": 0 }
        }),
        &["base_color"],
    );

    let rect_shape = object(
        json!({
            "type": { "const": "rect" },
            "corner_radius": { "type": "number", "minimum": 0 }
        }),
        &["type"],
    );
    let ellipse_shape = object(json!({ "type": { "const": "ellipse" } }), &["type"]);
    let circle_shape = object(json!({ "type": { "const": "circle" } }), &["type"]);
    let polygon_shape = object(
        json!({
            "type": { "const": "polygon" },
            "points": {
                "type": "array",
                "items": { "$ref": "#/$defs/vec2" },
                "minItems": 3
            }
        }),
        &["type", "points"],
    );
    let linear_gradient_shape = object(
        json!({
            "type": { "const": "linear_gradient" },
            "start_color": { "$ref": "#/$defs/color" },
            "end_color": { "$ref": "#/$defs/color" },
            "angle": { "type": "number" }
        }),
        &["type", "start_color", "end_color"],
    );
    let gradient_ellipse_shape = object(
        json!({
            "type": { "const": "gradient_ellipse" },
            "start_color": { "$ref": "#/$defs/color" },
            "end_color": { "$ref": "#/$defs/color" },
            "angle": { "type": "number" }
        }),
        &["type", "start_color", "end_color"],
    );
    let text_shape = object(
        json!({
            "type": { "const": "text" },
            "content": { "type": "string" },
            "font_path": { "type": "string" },
            "fallback_fonts": { "type": "array", "items": { "type": "string" } },
            "font_size": { "type": "number", "exclusiveMinimum": 0 },
            "color": { "$ref": "#/$defs/color" },
            "letter_spacing": { "type": "number" },
            "line_height": { "type": "number", "exclusiveMinimum": 0 },
            "align": { "type": "string", "enum": ["left", "center", "right"] },
            "typewriter": { "$ref": "#/$defs/trackScalar" },
            "overflow": { "type": "string", "enum": ["visible", "clip", "hidden"] },
            "animator": { "$ref": "#/$defs/textAnimator" },
            "animators": { "type": "array", "items": { "$ref": "#/$defs/textAnimator" } }
        }),
        &["type", "content"],
    );
    let image_shape = object(
        json!({
            "type": { "const": "image" },
            "path": { "type": "string", "minLength": 1 },
            "fit": { "type": "string", "enum": ["contain", "cover", "stretch"] }
        }),
        &["type", "path"],
    );
    let video_shape = object(
        json!({
            "type": { "const": "video" },
            "path": { "type": "string", "minLength": 1 },
            "start_frame": { "$ref": "#/$defs/u64" },
            "speed": { "$ref": "#/$defs/rational" },
            "loop_clip": { "type": "boolean" }
        }),
        &["type", "path"],
    );
    let svg_path_shape = object(
        json!({
            "type": { "const": "svg_path" },
            "data": {
                "description": "SVG path command string or a list of `{frame, data}` morph keyframes.",
                "oneOf": [
                    { "type": "string", "minLength": 1 },
                    { "type": "array", "items": { "$ref": "#/$defs/svgPathKeyframe" }, "minItems": 1 }
                ]
            },
            "fill": { "$ref": "#/$defs/color" },
            "stroke": { "$ref": "#/$defs/svgStroke" },
            "dash": {
                "type": "array",
                "items": { "type": "number", "exclusiveMinimum": 0 },
                "minItems": 2
            },
            "dash_offset": { "type": "number" },
            "trim_start": { "$ref": "#/$defs/animScalar" },
            "trim_end": { "$ref": "#/$defs/animScalar" },
            "trim_offset": { "$ref": "#/$defs/animScalar" }
        }),
        &["type", "data"],
    );
    let instance_tint = json!({
        "description": "Linear RGBA tint multiplier: `#rrggbb` (sRGB decoded to linear RGB, alpha 1) or `[r, g, b]` / `[r, g, b, a]` linear floats (RGB >= 0, alpha in [0, 1]).",
        "oneOf": [
            { "$ref": "#/$defs/color" },
            { "type": "array", "items": { "type": "number", "minimum": 0 }, "minItems": 3, "maxItems": 3 },
            { "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4 }
        ]
    });
    let instance_scale = json!({
        "oneOf": [
            { "type": "number" },
            { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
        ]
    });
    let instance_item = object(
        json!({
            "pos": { "$ref": "#/$defs/vec3" },
            "scale": instance_scale,
            "rot_x": { "type": "number" },
            "rot_y": { "type": "number" },
            "rot_z": { "type": "number" },
            "tint": instance_tint
        }),
        &["pos"],
    );
    let model_instances = json!({
        "description": "Per-instance placements for `model3d`: exactly one of an explicit `list` or a deterministic procedural `grid` (with optional seeded jitter).",
        "oneOf": [
            object(
                json!({
                    "list": { "type": "array", "items": { "$ref": "#/$defs/instanceItem" }, "minItems": 1, "maxItems": 100000 }
                }),
                &["list"],
            ),
            object(
                json!({
                    "grid": object(
                        json!({
                            "count": { "type": "array", "items": { "$ref": "#/$defs/u64" }, "minItems": 3, "maxItems": 3 },
                            "spacing": { "$ref": "#/$defs/vec3" },
                            "origin": { "$ref": "#/$defs/vec3" },
                            "seed": { "$ref": "#/$defs/u64" },
                            "jitter": { "type": "number", "minimum": 0 },
                            "scale": instance_scale,
                            "tint": instance_tint
                        }),
                        &["count", "spacing"],
                    )
                }),
                &["grid"],
            )
        ]
    });
    let model3d_shape = object(
        json!({
            "type": { "const": "model3d" },
            "path": { "type": "string", "minLength": 1 },
            "material": { "$ref": "#/$defs/material3d" },
            "instances": { "$ref": "#/$defs/modelInstances" }
        }),
        &["type", "path"],
    );
    let text3d_shape = object(
        json!({
            "type": { "const": "text3d" },
            "text": { "type": "string", "minLength": 1, "maxLength": 64 },
            "extrude": { "type": "integer", "minimum": 1, "maximum": 16 },
            "letter_spacing": { "type": "integer", "minimum": 0, "maximum": 8 },
            "material": { "$ref": "#/$defs/material3d" }
        }),
        &["type", "text", "material"],
    );
    let custom_shader_3d_shape = object(
        json!({
            "type": { "enum": ["custom_shader_3d", "custom_shader3d", "particles3d"] },
            "stage": { "const": "scene_3d" },
            "path": { "type": "string", "minLength": 1 },
            "instances": { "type": "integer", "minimum": 1, "maximum": 4096 },
            "seed": { "$ref": "#/$defs/u64" },
            "bounds_min": { "$ref": "#/$defs/vec3" },
            "bounds_max": { "$ref": "#/$defs/vec3" },
            "size_world": { "type": "number", "exclusiveMinimum": 0 },
            "speed": { "type": "number" },
            "params": {
                "type": "array",
                "items": { "$ref": "#/$defs/vec4" },
                "maxItems": 4
            },
            "depth_test": { "type": "boolean" }
        }),
        &["type", "stage", "path"],
    );

    let shape = json!({
        "description": "Shape shorthand string or typed mapping (rect, ellipse, circle, polygon, text, image, svg_path with dash/join/cap/morph, video, model3d with optional instances, text3d, custom_shader_3d, gradients).",
        "oneOf": [
            { "type": "string", "enum": ["rect", "ellipse", "circle"] },
            { "$ref": "#/$defs/rectShape" },
            object(json!({ "corner_radius": { "type": "number", "minimum": 0 } }), &[]),
            { "$ref": "#/$defs/ellipseShape" },
            { "$ref": "#/$defs/circleShape" },
            { "$ref": "#/$defs/polygonShape" },
            { "$ref": "#/$defs/linearGradientShape" },
            { "$ref": "#/$defs/gradientEllipseShape" },
            { "$ref": "#/$defs/textShape" },
            { "$ref": "#/$defs/imageShape" },
            { "$ref": "#/$defs/videoShape" },
            { "$ref": "#/$defs/svgPathShape" },
            { "$ref": "#/$defs/model3dShape" },
            { "$ref": "#/$defs/text3dShape" },
            { "$ref": "#/$defs/customShader3dShape" }
        ]
    });

    let blend_mode = json!({
        "type": "string",
        "enum": ["normal", "multiply", "screen", "add", "overlay", "difference"]
    });
    let mask = object(
        json!({
            "target": { "type": "string", "minLength": 1 },
            "mode": { "type": "string", "enum": ["alpha", "inverted_alpha", "alpha_inverted", "luma", "luma_inverted"] }
        }),
        &["target", "mode"],
    );
    let sampling = json!({ "type": "string", "enum": ["bilinear", "nearest"] });

    let effect = json!({
        "description": "Effect mapping with tagged `type` or single-key compact form.",
        "oneOf": [
            tagged_or_compact(&["box_blur", "boxblur"], json!({
                "radius": { "type": "integer", "minimum": 0, "maximum": 512 }
            }), &["radius"]),
            tagged_or_compact(&["gaussian_blur", "gaussianblur", "blur"], json!({
                "radius": { "type": "number", "minimum": 0, "maximum": 128 }
            }), &[]),
            tagged_or_compact(&["color_grade", "colorgrade"], json!({
                "brightness": { "type": "number", "minimum": -1, "maximum": 1 },
                "contrast": { "type": "number", "minimum": 0 },
                "saturation": { "type": "number", "minimum": 0 },
                "gamma": { "$ref": "#/$defs/numberOrVec3" },
                "lift": { "$ref": "#/$defs/numberOrVec3" },
                "gain": { "$ref": "#/$defs/numberOrVec3" },
                "offset": { "$ref": "#/$defs/numberOrVec3" }
            }), &[]),
            tagged_or_compact(&["primary_grade", "primary_color_grade", "lift_gamma_gain", "color_wheels"], json!({
                "lift": { "$ref": "#/$defs/numberOrVec3" },
                "gamma": { "$ref": "#/$defs/numberOrVec3" },
                "gain": { "$ref": "#/$defs/numberOrVec3" },
                "offset": { "$ref": "#/$defs/numberOrVec3" }
            }), &[]),
            tagged_or_compact(&["lut3d", "cube_lut", "lut"], json!({
                "path": { "type": "string", "minLength": 1 },
                "strength": { "type": "number", "minimum": 0, "maximum": 1 },
                "interpolation": { "type": "string", "enum": ["trilinear", "tetrahedral"] }
            }), &["path"]),
            tagged_or_compact(&["curves", "color_curves"], json!({
                "rgb": { "type": "array", "items": { "$ref": "#/$defs/vec2" } },
                "luma": { "type": "array", "items": { "$ref": "#/$defs/vec2" } },
                "hue_vs_sat": { "type": "array", "items": { "$ref": "#/$defs/vec2" } },
                "hue_vs_hue": { "type": "array", "items": { "$ref": "#/$defs/vec2" } }
            }), &[]),
            tagged_or_compact(&["hsl_qualifier", "hsl_key", "chroma_key"], json!({
                "hue_center_deg": { "type": "number", "minimum": 0, "maximum": 360 },
                "hue_range_deg": { "type": "number", "exclusiveMinimum": 0, "maximum": 180 },
                "sat_min": { "type": "number", "minimum": 0, "maximum": 1 },
                "sat_max": { "type": "number", "minimum": 0, "maximum": 1 },
                "luma_min": { "type": "number", "minimum": 0, "maximum": 1 },
                "luma_max": { "type": "number", "minimum": 0, "maximum": 1 },
                "softness": { "type": "number", "minimum": 0, "maximum": 1 },
                "matte_mode": { "type": "string", "enum": ["alpha", "alpha_inverted", "luma", "luma_inverted"] }
            }), &["hue_center_deg", "hue_range_deg", "sat_min", "sat_max", "luma_min", "luma_max"]),
            tagged_or_compact(&["custom_shader", "wgsl_shader"], json!({
                "stage": { "type": "string", "enum": ["camera", "scene_3d"] },
                "path": { "type": "string", "minLength": 1 },
                "params": { "type": "array", "items": { "$ref": "#/$defs/vec4" }, "maxItems": 4 }
            }), &["stage", "path"]),
            tagged_or_compact(&["motion_blur", "motionblur"], json!({
                "samples": { "type": "integer", "minimum": 1, "maximum": 64 },
                "shutter_angle": { "type": "number", "exclusiveMinimum": 0, "maximum": 360 }
            }), &["samples"]),
            tagged_or_compact(&["glow", "bloom"], json!({
                "threshold": { "type": "number", "minimum": 0, "maximum": 1 },
                "radius": { "type": "number", "minimum": 0, "maximum": 128 },
                "intensity": { "type": "number", "minimum": 0 },
                "color": { "$ref": "#/$defs/color" },
                "exposure": { "type": "number" },
                "softness": { "type": "number", "minimum": 0, "maximum": 1 },
                "falloff": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["haze_flare"], json!({
                "strength": { "type": "number", "minimum": 0, "maximum": 4 },
                "reflection": { "type": "boolean" },
                "tint_r": { "type": "number" },
                "tint_g": { "type": "number" },
                "tint_b": { "type": "number" },
                "spillage": { "type": "number", "minimum": 0, "maximum": 1 },
                "softness": { "type": "number", "minimum": 0, "maximum": 1 },
                "reach": { "type": "number", "minimum": 0, "maximum": 2 },
                "exposure": { "type": "number", "minimum": -8, "maximum": 5 },
                "reflection_exposure": { "type": "number", "minimum": -8, "maximum": 5 }
            }), &[]),
            tagged_or_compact(&["hue_saturation", "huesaturation"], json!({
                "hue": { "type": "number" },
                "saturation": { "type": "number", "minimum": 0 },
                "lightness": { "type": "number", "minimum": -1, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["invert"], json!({
                "amount": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["film_grain", "grain"], json!({
                "amount": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["chromatic_aberration", "chromatic"], json!({
                "strength": { "type": "number", "minimum": 0, "maximum": 1 },
                "amount": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["turbulent_displace"], json!({
                "seed": { "$ref": "#/$defs/u64" },
                "frequency": { "type": "number", "exclusiveMinimum": 0, "maximum": 1024 },
                "octaves": { "type": "integer", "minimum": 1, "maximum": 8 },
                "persistence": { "type": "number", "minimum": 0, "maximum": 1 },
                "amplitude_px": { "type": "number", "minimum": 0 },
                "speed": { "type": "number" }
            }), &["seed", "frequency", "octaves"]),
            tagged_or_compact(&["zoom_blur", "zoomblur"], json!({
                "center": { "$ref": "#/$defs/vec2" },
                "strength": { "type": "number", "minimum": 0, "maximum": 2 },
                "samples": { "type": "integer", "minimum": 2, "maximum": 64 }
            }), &[]),
            tagged_or_compact(&["swirl"], json!({
                "center": { "$ref": "#/$defs/vec2" },
                "radius": { "type": "number", "minimum": 0 },
                "strength": { "type": "number", "minimum": -4, "maximum": 4 },
                "angle_deg": { "type": "number", "minimum": -360, "maximum": 360 }
            }), &[]),
            tagged_or_compact(&["circular_ripple", "circularripple"], json!({
                "center": { "$ref": "#/$defs/vec2" },
                "frequency": { "type": "number", "exclusiveMinimum": 0, "maximum": 1024 },
                "amplitude": { "type": "number", "minimum": 0 },
                "phase": { "type": "number" },
                "radius": { "type": "number", "minimum": 0 },
                "falloff": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["edge_glow", "edgeglow"], json!({
                "color": { "$ref": "#/$defs/color" },
                "threshold": { "type": "number", "minimum": 0, "maximum": 1 },
                "intensity": { "type": "number", "minimum": 0, "maximum": 16 },
                "radius": { "type": "number", "minimum": 0, "maximum": 64 }
            }), &[]),
            tagged_or_compact(&["replace_color", "replacecolor"], json!({
                "target_color": { "$ref": "#/$defs/color" },
                "new_color": { "$ref": "#/$defs/color" },
                "tolerance": { "type": "number", "minimum": 0, "maximum": 1 },
                "softness": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["pixelate"], json!({
                "block_size": { "type": "integer", "minimum": 1, "maximum": 1024 }
            }), &["block_size"]),
            tagged_or_compact(&["spectral_map", "spectralmap"], json!({
                "phase": { "type": "number", "minimum": 0, "maximum": 1 },
                "spread": { "type": "number", "minimum": 0, "maximum": 4 },
                "mix": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["radial_rays", "radialrays"], json!({
                "center": { "$ref": "#/$defs/vec2" },
                "intensity": { "type": "number", "minimum": 0, "maximum": 16 },
                "decay": { "type": "number", "minimum": 0, "maximum": 1 },
                "samples": { "type": "integer", "minimum": 2, "maximum": 64 },
                "threshold": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["sharpen"], json!({
                "amount": { "type": "number", "minimum": 0, "maximum": 100 }
            }), &[]),
            tagged_or_compact(&["unsharp_mask", "unsharp"], json!({
                "amount": { "type": "number", "minimum": 0 },
                "radius": { "type": "number", "minimum": 0 },
                "threshold": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["drop_shadow", "dropshadow"], json!({
                "offset": { "$ref": "#/$defs/vec2" },
                "radius": { "type": "number", "minimum": 0 },
                "color": { "$ref": "#/$defs/color" },
                "opacity": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[]),
            tagged_or_compact(&["stroke"], json!({
                "width": { "type": "number", "minimum": 0, "maximum": 32 },
                "color": { "$ref": "#/$defs/color" },
                "opacity": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[])
        ]
    });

    let move_effect = json!({
        "description": "Procedural motion effect with tagged `type` or single-key compact form.",
        "oneOf": [
            tagged_or_compact(&["oscillate"], json!({
                "amp": { "$ref": "#/$defs/vec2" },
                "freq_hz": { "type": "number", "minimum": 0 },
                "phase": { "type": "number" }
            }), &["amp", "freq_hz"]),
            tagged_or_compact(&["swing"], json!({
                "angle_deg": { "type": "number" },
                "freq_hz": { "type": "number", "minimum": 0 },
                "phase": { "type": "number" }
            }), &["angle_deg", "freq_hz"]),
            tagged_or_compact(&["auto_shake", "autoshake"], json!({
                "seed": { "$ref": "#/$defs/u64" },
                "amp": { "$ref": "#/$defs/vec2" },
                "freq_hz": { "type": "number", "minimum": 0 }
            }), &["seed", "amp", "freq_hz"]),
            tagged_or_compact(&["pulse"], json!({
                "min_scale": { "type": "number", "minimum": 0 },
                "max_scale": { "type": "number", "minimum": 0 },
                "freq_hz": { "type": "number", "minimum": 0 }
            }), &["min_scale", "max_scale", "freq_hz"]),
            tagged_or_compact(&["echo"], json!({
                "copies": { "type": "integer", "minimum": 0, "maximum": 64 },
                "frame_step": { "$ref": "#/$defs/u64" },
                "opacity_decay": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &["copies", "frame_step", "opacity_decay"])
        ]
    });

    let simulation = json!({
        "oneOf": [
            object(json!({
                "type": { "const": "gravity" },
                "g": { "$ref": "#/$defs/vec2" },
                "velocity": { "$ref": "#/$defs/vec2" },
                "restitution": { "type": "number", "minimum": 0, "maximum": 1 },
                "drag": { "type": "number", "minimum": 0 }
            }), &["type", "g"]),
            object(json!({
                "type": { "const": "particle_emitter" },
                "seed": { "$ref": "#/$defs/u64" },
                "spawn_rate": { "type": "number", "minimum": 0 },
                "lifetime": { "type": "integer", "minimum": 1 },
                "pos": { "$ref": "#/$defs/vec2" },
                "spread": { "type": "number", "minimum": 0 },
                "speed": { "type": "number", "minimum": 0 },
                "gravity": { "$ref": "#/$defs/vec2" },
                "dim": { "$ref": "#/$defs/vec2" },
                "fill_over_life": {
                    "oneOf": [
                        { "$ref": "#/$defs/color" },
                        { "type": "array", "items": { "$ref": "#/$defs/color" }, "minItems": 1 }
                    ]
                },
                "restitution": { "type": "number", "minimum": 0, "maximum": 1 },
                "pre_roll": { "$ref": "#/$defs/u64" },
                "soft": { "type": "boolean" }
            }), &["type", "seed", "spawn_rate", "lifetime", "spread", "speed", "gravity"])
        ]
    });

    let light = json!({
        "description": "3D light declaration (`type: directional|point|spot|ambient|environment`).",
        "oneOf": [
            object(json!({
                "type": { "const": "directional" },
                "dir": { "$ref": "#/$defs/vec3" },
                "color": { "$ref": "#/$defs/color" },
                "intensity": { "type": "number", "minimum": 0 },
                "cast_shadow": { "type": "boolean" },
                "shadow_map_size": { "type": "integer", "minimum": 32, "maximum": 2048 }
            }), &["type", "dir"]),
            object(json!({
                "type": { "const": "point" },
                "pos": { "$ref": "#/$defs/vec3" },
                "color": { "$ref": "#/$defs/color" },
                "intensity": { "type": "number", "minimum": 0 },
                "range": { "type": "number", "exclusiveMinimum": 0 }
            }), &["type", "pos"]),
            object(json!({
                "type": { "const": "spot" },
                "pos": { "$ref": "#/$defs/vec3" },
                "target": { "$ref": "#/$defs/vec3" },
                "color": { "$ref": "#/$defs/color" },
                "intensity": { "type": "number", "minimum": 0 },
                "range": { "type": "number", "exclusiveMinimum": 0 },
                "inner_angle_deg": { "type": "number", "minimum": 0 },
                "outer_angle_deg": { "type": "number", "minimum": 0 }
            }), &["type", "pos", "target"]),
            object(json!({
                "type": { "const": "ambient" },
                "color": { "$ref": "#/$defs/color" },
                "intensity": { "type": "number", "minimum": 0 }
            }), &["type"]),
            object(json!({
                "type": { "const": "environment" },
                "path": { "type": "string", "minLength": 1 },
                "intensity": { "type": "number", "minimum": 0 }
            }), &["type", "path"])
        ]
    });

    let environment = json!({
        "description": "HDR environment path string or `{path, intensity}` mapping.",
        "oneOf": [
            { "type": "string", "minLength": 1 },
            object(json!({
                "path": { "type": "string", "minLength": 1 },
                "intensity": { "type": "number", "minimum": 0 }
            }), &["path"])
        ]
    });
    let dof = object(
        json!({
            "focus_distance": { "type": "number", "exclusiveMinimum": 0 },
            "near_range": { "type": "number", "minimum": 0 },
            "far_range": { "type": "number", "minimum": 0 },
            "max_blur": { "type": "number", "minimum": 0, "maximum": 64 }
        }),
        &[],
    );
    let shutter = object(
        json!({
            "angle_deg": { "type": "number", "exclusiveMinimum": 0, "maximum": 360 },
            "phase_deg": { "type": "number" },
            "samples": { "type": "integer", "minimum": 1, "maximum": 32 },
            "mode": { "type": "string", "enum": ["velocity", "samples"] }
        }),
        &[],
    );
    let lens_distortion = object(
        json!({
            "k1": { "type": "number", "minimum": -1, "maximum": 1 },
            "k2": { "type": "number", "minimum": -1, "maximum": 1 }
        }),
        &[],
    );
    let lens = object(
        json!({
            "focal_length_mm": { "type": "number", "exclusiveMinimum": 0 },
            "sensor_width_mm": { "type": "number", "exclusiveMinimum": 0 },
            "f_stop": { "type": "number", "exclusiveMinimum": 0 },
            "focus_distance": { "$ref": "#/$defs/animScalar" },
            "max_coc_px": { "type": "number", "minimum": 0 },
            "focus_mode": { "type": "string", "enum": ["manual", "autofocus_center", "autofocus_target"] },
            "focus_target_id": { "type": "string" },
            "af_smoothing": { "type": "number", "minimum": 0, "maximum": 1 },
            "lens_distortion": { "$ref": "#/$defs/lens_distortion" },
            "cos4_vignette": {
                "oneOf": [
                    { "type": "boolean" },
                    { "type": "number", "minimum": 0, "maximum": 1 }
                ]
            }
        }),
        &["focal_length_mm", "f_stop"],
    );
    let bloom = object(
        json!({
            "threshold": { "type": "number", "minimum": 0 },
            "soft_knee": { "type": "number", "minimum": 0, "maximum": 1 },
            "intensity": { "type": "number", "minimum": 0 },
            "octaves": { "type": "integer", "minimum": 1, "maximum": 8 }
        }),
        &[],
    );
    let hdr_bloom = object(
        json!({
            "threshold": { "type": "number", "exclusiveMinimum": 1.0, "maximum": 64.0 },
            "intensity": { "type": "number", "minimum": 0.0, "maximum": 16.0 },
            "radius": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 64.0 }
        }),
        &[],
    );
    let camera3d = object(
        json!({
            "pos": { "$ref": "#/$defs/animVec3" },
            "target": { "$ref": "#/$defs/animVec3" },
            "up": { "$ref": "#/$defs/animVec3" },
            "fov_deg": { "$ref": "#/$defs/animScalar" },
            "near": { "$ref": "#/$defs/animScalar" },
            "far": { "$ref": "#/$defs/animScalar" },
            "dof": { "$ref": "#/$defs/dof" },
            "exposure_ev": { "type": "number" },
            "tone_map": { "type": "string", "enum": ["none", "reinhard", "aces_filmic", "agx"] },
            "shutter": { "$ref": "#/$defs/shutter" },
            "lens": { "$ref": "#/$defs/lens" },
            "bloom": { "$ref": "#/$defs/bloom" },
            "hdr_bloom": { "$ref": "#/$defs/hdr_bloom" },
            "environment": { "$ref": "#/$defs/environment" }
        }),
        &[],
    );
    let fog = object(
        json!({
            "color": { "$ref": "#/$defs/color" },
            "near": { "type": "number", "minimum": 0 },
            "far": { "type": "number" }
        }),
        &["color", "near", "far"],
    );

    let audio_source = json!({
        "oneOf": [
            object(json!({
                "type": { "const": "sine" },
                "freq_hz": { "type": "number", "minimum": 0 }
            }), &["type", "freq_hz"]),
            object(json!({
                "type": { "const": "noise" },
                "seed": { "$ref": "#/$defs/u64" }
            }), &["type", "seed"]),
            object(json!({
                "type": { "const": "wav_file" },
                "path": { "type": "string", "minLength": 1 }
            }), &["type", "path"])
        ]
    });

    let audio_fx = json!({
        "description": "Deterministic audio effect mapping (`type:` or single-key compact form).",
        "oneOf": [
            tagged_or_compact(&["low_pass", "lowpass"], json!({
                "cutoff_hz": { "type": "number", "exclusiveMinimum": 0 },
                "q": { "type": "number", "exclusiveMinimum": 0 }
            }), &["cutoff_hz"]),
            tagged_or_compact(&["high_pass", "highpass"], json!({
                "cutoff_hz": { "type": "number", "exclusiveMinimum": 0 },
                "q": { "type": "number", "exclusiveMinimum": 0 }
            }), &["cutoff_hz"]),
            tagged_or_compact(&["soft_limiter", "softlimiter"], json!({
                "threshold": { "type": "number", "minimum": 0 },
                "ceiling": { "type": "number", "exclusiveMinimum": 0 }
            }), &[]),
            tagged_or_compact(&["echo"], json!({
                "delay_frames": { "type": "integer", "minimum": 1 },
                "feedback": { "type": "number", "minimum": 0, "maximum": 1 },
                "mix": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &["delay_frames"]),
            tagged_or_compact(&["eq", "biquad_eq", "parametric_eq"], json!({
                "kind": { "type": "string", "enum": ["peaking", "peak", "bell", "low_shelf", "lowshelf", "high_shelf", "highshelf"] },
                "freq_hz": { "type": "number", "exclusiveMinimum": 0 },
                "gain_db": { "type": "number", "minimum": -24, "maximum": 24 },
                "q": { "type": "number", "exclusiveMinimum": 0 }
            }), &["freq_hz"]),
            tagged_or_compact(&["compressor", "dynamics_compressor"], json!({
                "threshold_db": { "type": "number", "minimum": -120, "maximum": 24 },
                "ratio": { "type": "number", "minimum": 1 },
                "attack_ms": { "type": "number", "exclusiveMinimum": 0 },
                "release_ms": { "type": "number", "exclusiveMinimum": 0 },
                "knee_db": { "type": "number", "minimum": 0 },
                "makeup_db": { "type": "number", "minimum": -24, "maximum": 24 }
            }), &["threshold_db", "ratio"]),
            tagged_or_compact(&["limiter", "brickwall_limiter", "brickwall"], json!({
                "threshold_db": { "type": "number", "minimum": -120, "maximum": 24 },
                "release_ms": { "type": "number", "exclusiveMinimum": 0 }
            }), &["threshold_db"]),
            tagged_or_compact(&["reverb", "schroeder_reverb"], json!({
                "room_size": { "type": "number", "minimum": 0, "maximum": 1 },
                "damping": { "type": "number", "minimum": 0, "maximum": 1 },
                "wet_mix": { "type": "number", "minimum": 0, "maximum": 1 }
            }), &[])
        ]
    });

    let audio_clip = object(
        json!({
            "range": {
                "type": "array",
                "items": { "$ref": "#/$defs/u64" },
                "minItems": 2,
                "maxItems": 2
            },
            "source": { "$ref": "#/$defs/audioSource" },
            "gain": { "type": "number", "minimum": 0 },
            "pan": { "type": "number", "minimum": -1, "maximum": 1 },
            "fade_in_frames": { "$ref": "#/$defs/u64" },
            "fade_out_frames": { "$ref": "#/$defs/u64" },
            "fx": { "type": "array", "items": { "$ref": "#/$defs/audioFx" } },
            "effects": { "type": "array", "items": { "$ref": "#/$defs/audioFx" } }
        }),
        &["range", "source"],
    );

    let override_fields = object(
        json!({
            "pos": { "$ref": "#/$defs/animVec2" },
            "dim": { "$ref": "#/$defs/animVec2" },
            "anchor": { "$ref": "#/$defs/animVec2" },
            "scale": { "$ref": "#/$defs/animVec2" },
            "rotation": { "$ref": "#/$defs/animScalar" },
            "skew": { "$ref": "#/$defs/animScalar" },
            "opacity": { "$ref": "#/$defs/animScalar" },
            "fill": { "$ref": "#/$defs/color" },
            "blend": { "$ref": "#/$defs/blendMode" },
            "shape": { "$ref": "#/$defs/shape" },
            "corner_radius": { "type": "number", "minimum": 0 },
            "sampling": { "$ref": "#/$defs/sampling" },
            "effects": { "type": "array", "items": { "$ref": "#/$defs/effect" } }
        }),
        &[],
    );
    let param_overrides = json!({
        "oneOf": [
            { "$ref": "#/$defs/overrideFields" },
            {
                "type": "object",
                "additionalProperties": { "$ref": "#/$defs/overrideFields" },
                "minProperties": 1
            }
        ]
    });

    let element = {
        let mut element = object(
            json!({
                "id": { "type": "string", "minLength": 1 },
                "parent": { "type": "string" },
                "range": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/u64" },
                    "minItems": 2,
                    "maxItems": 2
                },
                "use_comp": { "type": "string" },
                "time_offset": { "type": "integer" },
                "speed": { "$ref": "#/$defs/rational" },
                "param_overrides": { "$ref": "#/$defs/paramOverrides" },
                "pos": { "$ref": "#/$defs/animVec2" },
                "dim": { "$ref": "#/$defs/animVec2" },
                "track": { "$ref": "#/$defs/elementTrack" },
                "transform": { "$ref": "#/$defs/transform" },
                "transform3d": { "$ref": "#/$defs/transform3d" },
                "is_3d": { "type": "boolean" },
                "is3D": { "type": "boolean" },
                "z": { "$ref": "#/$defs/animScalar" },
                "rotate_x": { "$ref": "#/$defs/animScalar" },
                "rotateX": { "$ref": "#/$defs/animScalar" },
                "rotate_y": { "$ref": "#/$defs/animScalar" },
                "rotateY": { "$ref": "#/$defs/animScalar" },
                "rotate_z": { "$ref": "#/$defs/animScalar" },
                "rotateZ": { "$ref": "#/$defs/animScalar" },
                "depth_test": { "type": "boolean" },
                "anchor": { "$ref": "#/$defs/animVec2" },
                "scale": { "$ref": "#/$defs/animVec2" },
                "rotation": { "$ref": "#/$defs/animScalar" },
                "skew": { "$ref": "#/$defs/animScalar" },
                "opacity": { "$ref": "#/$defs/animScalar" },
                "fill": { "$ref": "#/$defs/color" },
                "move_effects": { "type": "array", "items": { "$ref": "#/$defs/moveEffect" } },
                "simulation": { "$ref": "#/$defs/simulation" },
                "shape": { "$ref": "#/$defs/shape" },
                "corner_radius": { "type": "number", "minimum": 0 },
                "blend": { "$ref": "#/$defs/blendMode" },
                "mask": { "$ref": "#/$defs/mask" },
                "matte_only": { "type": "boolean" },
                "is_matte": { "type": "boolean" },
                "effects": { "type": "array", "items": { "$ref": "#/$defs/effect" } },
                "post_effects": { "type": "array", "items": { "$ref": "#/$defs/effect" } },
                "sampling": { "$ref": "#/$defs/sampling" },
                "repeat": { "$ref": "#/$defs/repeat" }
            }),
            &["id"],
        );
        if let Value::Object(map) = &mut element {
            map.insert(
                "anyOf".to_string(),
                json!([
                    { "required": ["range"] },
                    { "required": ["use_comp"] }
                ]),
            );
        }
        element
    };

    let composition = object(
        json!({
            "elements": { "type": "array", "items": { "$ref": "#/$defs/element" } }
        }),
        &["elements"],
    );

    let canvas = object(
        json!({
            "width": { "type": "integer", "minimum": 1 },
            "height": { "type": "integer", "minimum": 1 },
            "fps": { "$ref": "#/$defs/rational" },
            "frames": { "type": "integer", "minimum": 1 },
            "background": { "$ref": "#/$defs/color" }
        }),
        &["width", "height", "fps", "frames", "background"],
    );

    let mut defs = Map::new();
    let definitions = vec![
        ("color", color),
        ("rational", rational),
        ("u32", u32_schema),
        ("u64", u64_schema),
        ("vec2", vec2),
        ("vec3", vec3),
        ("vec4", vec4),
        ("numberOrVec3", number_or_vec3),
        ("unit", unit),
        ("nonNegative", non_negative),
        ("curve", curve),
        ("physics", physics),
        ("keyframeScalar", keyframe_scalar),
        ("keyframeVec2", keyframe_vec2),
        ("keyframeVec3", keyframe_vec3),
        ("trackScalar", track_scalar),
        ("trackVec2", track_vec2),
        ("trackVec3", track_vec3),
        ("animScalar", anim_scalar),
        ("animVec2", anim_vec2),
        ("animVec3", anim_vec3),
        ("elementTrack", element_track),
        ("transform", transform),
        ("transform3dTrack", transform3d_track),
        ("transform3d", transform3d),
        ("repeatMode", repeat_mode),
        ("repeat", repeat),
        ("svgPathKeyframe", svg_path_keyframe),
        ("svgStroke", svg_stroke),
        ("textAnimator", text_animator),
        ("material3d", material3d),
        ("rectShape", rect_shape),
        ("ellipseShape", ellipse_shape),
        ("circleShape", circle_shape),
        ("polygonShape", polygon_shape),
        ("linearGradientShape", linear_gradient_shape),
        ("gradientEllipseShape", gradient_ellipse_shape),
        ("textShape", text_shape),
        ("imageShape", image_shape),
        ("videoShape", video_shape),
        ("svgPathShape", svg_path_shape),
        ("model3dShape", model3d_shape),
        ("text3dShape", text3d_shape),
        ("modelInstances", model_instances),
        ("instanceItem", instance_item),
        ("customShader3dShape", custom_shader_3d_shape),
        ("shape", shape),
        ("blendMode", blend_mode),
        ("mask", mask),
        ("sampling", sampling),
        ("effect", effect),
        ("moveEffect", move_effect),
        ("simulation", simulation),
        ("light", light),
        ("environment", environment),
        ("dof", dof),
        ("shutter", shutter),
        ("lens_distortion", lens_distortion),
        ("lens", lens),
        ("bloom", bloom),
        ("hdr_bloom", hdr_bloom),
        ("camera3d", camera3d),
        ("fog", fog),
        ("audioSource", audio_source),
        ("audioFx", audio_fx),
        ("audioClip", audio_clip),
        ("overrideFields", override_fields),
        ("paramOverrides", param_overrides),
        ("element", element),
        ("composition", composition),
        ("canvas", canvas),
    ];
    for (name, value) in definitions {
        defs.insert(name.to_string(), value);
    }

    document(
        "scene.json",
        "rastr scene YAML",
        "Strict scene YAML accepted by `rastr compile`: canvas, elements, shapes (including svg_path dash/join/cap/morph), effects, lights (directional/point with optional range/spot/ambient/environment), camera3d, post_effects, compositions, and audio.",
        json!({
            "type": "object",
            "properties": {
                "canvas": { "$ref": "#/$defs/canvas" },
                "elements": { "type": "array", "items": { "$ref": "#/$defs/element" } },
                "post_effects": { "type": "array", "items": { "$ref": "#/$defs/effect" } },
                "compositions": {
                    "type": "object",
                    "additionalProperties": { "$ref": "#/$defs/composition" }
                },
                "camera3d": { "$ref": "#/$defs/camera3d" },
                "lights": { "type": "array", "items": { "$ref": "#/$defs/light" } },
                "fog": { "$ref": "#/$defs/fog" },
                "audio": { "type": "array", "items": { "$ref": "#/$defs/audioClip" } },
                "fx": { "type": "array", "items": { "$ref": "#/$defs/audioFx" } },
                "audio_fx": { "type": "array", "items": { "$ref": "#/$defs/audioFx" } },
                "master_fx": { "type": "array", "items": { "$ref": "#/$defs/audioFx" } },
                "working_space": { "type": "string", "enum": ["linear_rec709", "acescg"] }
            },
            "required": ["canvas", "elements"],
            "additionalProperties": false,
            "$defs": Value::Object(defs)
        }),
    )
}

/// Returns the deterministic JSON Schema document for `--plan` line records.
pub(crate) fn plan_schema() -> Value {
    let mut defs = Map::new();
    defs.insert(
        "vec3".to_string(),
        json!({
            "type": "array",
            "items": { "type": "number" },
            "minItems": 3,
            "maxItems": 3
        }),
    );

    let canvas = plan_line(
        "canvas",
        0,
        "^canvas [1-9][0-9]*x[1-9][0-9]*$",
        json!({
            "width": { "type": "integer", "minimum": 1 },
            "height": { "type": "integer", "minimum": 1 }
        }),
        &["width", "height"],
    );
    let fps = plan_line(
        "fps",
        0,
        "^fps [1-9][0-9]*/[1-9][0-9]*$",
        json!({
            "num": { "type": "integer", "minimum": 1 },
            "den": { "type": "integer", "minimum": 1 }
        }),
        &["num", "den"],
    );
    let frames = plan_line(
        "frames",
        0,
        "^frames [1-9][0-9]*$",
        json!({ "count": { "type": "integer", "minimum": 1 } }),
        &["count"],
    );
    let background = plan_line(
        "background",
        0,
        "^background #[0-9a-f]{6}$",
        json!({ "color": { "type": "string", "pattern": "^#[0-9a-f]{6}$" } }),
        &["color"],
    );
    let working_space = plan_line(
        "working_space",
        0,
        "^working_space (linear_rec709|acescg) .+$",
        json!({
            "space": { "type": "string", "enum": ["linear_rec709", "acescg"] },
            "matrix_source": { "type": "string" }
        }),
        &["space"],
    );
    let svg_path = plan_line(
        "svg_path",
        2,
        "^  svg_path .+$",
        json!({
            "id": { "type": "string", "minLength": 1 },
            "data": { "type": "string", "enum": ["static", "morph"] },
            "fill": { "type": "string" },
            "stroke": { "type": "string" },
            "join": { "type": "string", "enum": ["miter", "round", "bevel"] },
            "cap": { "type": "string", "enum": ["butt", "round", "square"] }
        }),
        &["id"],
    );
    let lights = plan_line(
        "lights",
        0,
        "^lights [0-9]+$",
        json!({ "count": { "type": "integer", "minimum": 0 } }),
        &["count"],
    );
    let light = plan_line(
        "light",
        2,
        "^  light (directional|ambient|point|spot|environment) .+$",
        json!({
            "light": { "type": "string", "enum": ["directional", "ambient", "point", "spot", "environment"] },
            "color": { "$ref": "#/$defs/vec3" },
            "intensity": { "type": "number" },
            "range": { "type": "number" },
            "dir": { "$ref": "#/$defs/vec3" },
            "pos": { "$ref": "#/$defs/vec3" },
            "target": { "$ref": "#/$defs/vec3" },
            "inner_angle_deg": { "type": "number" },
            "outer_angle_deg": { "type": "number" },
            "cast_shadow": { "type": "boolean" },
            "shadow_map_size": { "type": "integer", "minimum": 0 },
            "path": { "type": "string" }
        }),
        &["light"],
    );
    let pbr = plan_line(
        "pbr",
        0,
        "^pbr shading=ggx_metallic_roughness normals=per_vertex_interpolated_renormalized shadows=3x3_pcf hdr=linear_unclamped_before_grade_and_tonemap$",
        json!({}),
        &[],
    );
    let camera_optics = plan_line(
        "camera_optics",
        0,
        "^camera_optics exposure_ev -?[0-9]+(\\.[0-9]+)? tone_map (none|reinhard|aces_filmic|agx)$",
        json!({
            "exposure_ev": { "type": "number" },
            "tone_map": { "type": "string", "enum": ["none", "reinhard", "aces_filmic", "agx"] }
        }),
        &["exposure_ev", "tone_map"],
    );
    let shutter = plan_line(
        "shutter",
        2,
        "^  shutter angle_deg [0-9]+(\\.[0-9]+)? phase_deg -?[0-9]+(\\.[0-9]+)? samples [0-9]+ mode (velocity|samples)$",
        json!({
            "angle_deg": { "type": "number" },
            "phase_deg": { "type": "number" },
            "samples": { "type": "integer", "minimum": 1 },
            "mode": { "type": "string", "enum": ["velocity", "samples"] }
        }),
        &["angle_deg", "phase_deg", "samples", "mode"],
    );
    let shutter_adaptive = plan_line(
        "shutter_adaptive",
        2,
        "^  shutter_adaptive static_px [0-9]+(\\.[0-9]+)? step_px [0-9]+(\\.[0-9]+)?$",
        json!({
            "static_px": { "type": "number", "minimum": 0 },
            "step_px": { "type": "number", "minimum": 0 }
        }),
        &["static_px", "step_px"],
    );
    let lens = plan_line(
        "lens",
        2,
        "^  lens focal_length_mm [0-9]+(\\.[0-9]+)? sensor_width_mm [0-9]+(\\.[0-9]+)? f_stop [0-9]+(\\.[0-9]+)? max_coc_px [0-9]+(\\.[0-9]+)? focus_mode (manual|autofocus_center|autofocus_target) focus_target .+$",
        json!({
            "focal_length_mm": { "type": "number" },
            "sensor_width_mm": { "type": "number" },
            "f_stop": { "type": "number" },
            "max_coc_px": { "type": "number" },
            "focus_mode": { "type": "string", "enum": ["manual", "autofocus_center", "autofocus_target"] },
            "focus_target": { "type": "string" }
        }),
        &[
            "focal_length_mm",
            "sensor_width_mm",
            "f_stop",
            "max_coc_px",
            "focus_mode",
            "focus_target",
        ],
    );
    let lens_distortion = plan_line(
        "lens_distortion",
        2,
        "^  lens_distortion k1 -?[0-9]+(\\.[0-9]+)? k2 -?[0-9]+(\\.[0-9]+)? cos4_vignette [0-9]+(\\.[0-9]+)? fov_deg camera .+$",
        json!({
            "k1": { "type": "number" },
            "k2": { "type": "number" },
            "cos4_vignette": { "type": "number" },
            "fov_deg": { "const": "camera" }
        }),
        &["k1", "k2", "cos4_vignette", "fov_deg"],
    );
    let bloom = plan_line(
        "bloom",
        2,
        "^  bloom threshold [0-9]+(\\.[0-9]+)? soft_knee [0-9]+(\\.[0-9]+)? intensity [0-9]+(\\.[0-9]+)? octaves [0-9]+$",
        json!({
            "threshold": { "type": "number" },
            "soft_knee": { "type": "number" },
            "intensity": { "type": "number" },
            "octaves": { "type": "integer", "minimum": 1 }
        }),
        &["threshold", "soft_knee", "intensity", "octaves"],
    );
    let expanded = plan_line(
        "expanded",
        0,
        "^expanded [0-9]+$",
        json!({ "count": { "type": "integer", "minimum": 0 } }),
        &["count"],
    );
    let element = plan_line(
        "element",
        2,
        "^  .+ range \\[[0-9]+, [0-9]+\\) fill #[0-9a-f]{6} path (blit_rect|blit_pixels)( sim (gravity|particle_emitter))?$",
        json!({
            "id": { "type": "string", "minLength": 1 },
            "start": { "type": "integer", "minimum": 0 },
            "end": { "type": "integer", "minimum": 1 },
            "fill": { "type": "string", "pattern": "^#[0-9a-f]{6}$" },
            "path": { "type": "string", "enum": ["blit_rect", "blit_pixels"] },
            "sim": { "type": "string", "enum": ["gravity", "particle_emitter"] }
        }),
        &["id", "start", "end", "fill", "path"],
    );
    let sims = plan_line(
        "sims",
        0,
        "^sims [0-9]+$",
        json!({ "count": { "type": "integer", "minimum": 0 } }),
        &["count"],
    );
    let post_effects = plan_line(
        "post_effects",
        0,
        "^post_effects [0-9]+$",
        json!({ "count": { "type": "integer", "minimum": 0 } }),
        &["count"],
    );
    let emitted_frame_path = plan_line(
        "emitted_frame_path",
        0,
        "^emitted_frame_path full_canvas_blit_pixels \\(post_effects active\\)$",
        json!({ "path": { "const": "full_canvas_blit_pixels" } }),
        &["path"],
    );
    let post_effect = plan_line(
        "post_effect",
        2,
        "^  post_effect .+$",
        json!({ "effect": { "type": "string", "minLength": 1 } }),
        &["effect"],
    );
    let audio_clips = plan_line(
        "audio_clips",
        0,
        "^audio_clips [0-9]+$",
        json!({ "count": { "type": "integer", "minimum": 0 } }),
        &["count"],
    );
    let audio_fx = plan_line(
        "audio_fx",
        0,
        "^audio_fx [0-9]+$",
        json!({ "count": { "type": "integer", "minimum": 0 } }),
        &["count"],
    );
    let expansion_error = plan_line(
        "expansion_error",
        0,
        "^expansion error: .+$",
        json!({ "message": { "type": "string", "minLength": 1 } }),
        &["message"],
    );
    let ir = plan_line(
        "ir",
        0,
        "^ir v0\\.2$",
        json!({ "version": { "const": "v0.2" } }),
        &["version"],
    );
    let frame0_count = |kind: &str| {
        plan_line(
            kind,
            0,
            &format!("^{kind} [0-9]+$"),
            json!({ "count": { "type": "integer", "minimum": 0 } }),
            &["count"],
        )
    };
    let frame0_ops = frame0_count("frame0_ops");
    let frame0_textures = frame0_count("frame0_textures");
    let frame0_environment = frame0_count("frame0_environment");
    let frame0_meshes = frame0_count("frame0_meshes");
    let frame0_instances = frame0_count("frame0_instances");
    let frame0_luts = frame0_count("frame0_luts");
    let frame0_curves = frame0_count("frame0_curves");
    let frame0_shaders = frame0_count("frame0_shaders");
    let lighting = plan_line(
        "lighting",
        0,
        "^lighting directional=\\(.+\\) ambient_color=\\[[^\\]]+\\] ambient_intensity=-?[0-9]+(\\.[0-9]+)? environment=\\(.+\\) shadow_map_size=[0-9]+$",
        json!({
            "directional": { "type": "string" },
            "ambient_color": { "$ref": "#/$defs/vec3" },
            "ambient_intensity": { "type": "number" },
            "environment": { "type": "string" },
            "shadow_map_size": { "type": "integer", "minimum": 0 }
        }),
        &[
            "directional",
            "ambient_color",
            "ambient_intensity",
            "environment",
            "shadow_map_size",
        ],
    );
    let pbr_mesh = plan_line(
        "pbr_mesh",
        0,
        "^pbr_mesh slot=[0-9]+ .+$",
        json!({ "slot": { "type": "integer", "minimum": 0 } }),
        &["slot"],
    );
    let pbr_mesh_instanced = plan_line(
        "pbr_mesh_instanced",
        0,
        "^pbr_mesh_instanced slot=[0-9]+ .+$",
        json!({
            "slot": { "type": "integer", "minimum": 0 },
            "instance_buffer": { "type": "integer", "minimum": 0 },
            "instances": { "type": "integer", "minimum": 1 }
        }),
        &["slot", "instance_buffer", "instances"],
    );
    let hdr_bloom_plan = plan_line(
        "hdr_bloom",
        0,
        "^hdr_bloom threshold=.+ intensity=.+ radius=.+ bright_pass=.+$",
        json!({
            "threshold": { "type": "number" },
            "intensity": { "type": "number" },
            "radius": { "type": "number" }
        }),
        &["threshold", "intensity", "radius"],
    );
    let custom_shader_3d = plan_line(
        "custom_shader_3d",
        0,
        "^custom_shader_3d slot=[0-9]+ .+$",
        json!({ "slot": { "type": "integer", "minimum": 0 } }),
        &["slot"],
    );
    let custom_shader_post = plan_line(
        "custom_shader_post",
        0,
        "^custom_shader_post slot=[0-9]+ .+$",
        json!({ "slot": { "type": "integer", "minimum": 0 } }),
        &["slot"],
    );
    let pbr_ibl = plan_line(
        "pbr_ibl",
        2,
        "^  pbr ibl=.+$",
        json!({ "ibl": { "type": "string", "minLength": 1 } }),
        &["ibl"],
    );

    let line_refs = vec![
        "canvas",
        "fps",
        "frames",
        "background",
        "working_space",
        "lights",
        "light",
        "pbr",
        "camera_optics",
        "shutter",
        "shutter_adaptive",
        "lens",
        "lens_distortion",
        "bloom",
        "expanded",
        "element",
        "svg_path",
        "sims",
        "post_effects",
        "emitted_frame_path",
        "post_effect",
        "audio_clips",
        "audio_fx",
        "expansion_error",
        "ir",
        "frame0_ops",
        "frame0_textures",
        "frame0_environment",
        "frame0_meshes",
        "frame0_instances",
        "frame0_luts",
        "frame0_curves",
        "frame0_shaders",
        "lighting",
        "pbr_mesh",
        "pbr_mesh_instanced",
        "hdr_bloom",
        "custom_shader_3d",
        "custom_shader_post",
        "pbr_ibl",
    ];
    let mut line_one_of = Vec::new();
    for name in &line_refs {
        line_one_of.push(reference(name));
    }
    defs.insert(
        "line".to_string(),
        json!({
            "description": "One parsed deterministic plan line; sections appear in the fixed order documented in docs/cli.md.",
            "oneOf": Value::Array(line_one_of)
        }),
    );
    defs.insert("canvas".to_string(), canvas);
    defs.insert("fps".to_string(), fps);
    defs.insert("frames".to_string(), frames);
    defs.insert("background".to_string(), background);
    defs.insert("working_space".to_string(), working_space);
    defs.insert("svg_path".to_string(), svg_path);
    defs.insert("lights".to_string(), lights);
    defs.insert("light".to_string(), light);
    defs.insert("pbr".to_string(), pbr);
    defs.insert("camera_optics".to_string(), camera_optics);
    defs.insert("shutter".to_string(), shutter);
    defs.insert("shutter_adaptive".to_string(), shutter_adaptive);
    defs.insert("lens".to_string(), lens);
    defs.insert("lens_distortion".to_string(), lens_distortion);
    defs.insert("bloom".to_string(), bloom);
    defs.insert("expanded".to_string(), expanded);
    defs.insert("element".to_string(), element);
    defs.insert("sims".to_string(), sims);
    defs.insert("post_effects".to_string(), post_effects);
    defs.insert("emitted_frame_path".to_string(), emitted_frame_path);
    defs.insert("post_effect".to_string(), post_effect);
    defs.insert("audio_clips".to_string(), audio_clips);
    defs.insert("audio_fx".to_string(), audio_fx);
    defs.insert("expansion_error".to_string(), expansion_error);
    defs.insert("ir".to_string(), ir);
    defs.insert("frame0_ops".to_string(), frame0_ops);
    defs.insert("frame0_textures".to_string(), frame0_textures);
    defs.insert("frame0_environment".to_string(), frame0_environment);
    defs.insert("frame0_meshes".to_string(), frame0_meshes);
    defs.insert("frame0_instances".to_string(), frame0_instances);
    defs.insert("frame0_luts".to_string(), frame0_luts);
    defs.insert("frame0_curves".to_string(), frame0_curves);
    defs.insert("frame0_shaders".to_string(), frame0_shaders);
    defs.insert("lighting".to_string(), lighting);
    defs.insert("pbr_mesh".to_string(), pbr_mesh);
    defs.insert("pbr_mesh_instanced".to_string(), pbr_mesh_instanced);
    defs.insert("hdr_bloom".to_string(), hdr_bloom_plan);
    defs.insert("custom_shader_3d".to_string(), custom_shader_3d);
    defs.insert("custom_shader_post".to_string(), custom_shader_post);
    defs.insert("pbr_ibl".to_string(), pbr_ibl);

    document(
        "plan.json",
        "rastr --plan line grammar",
        "Structured deterministic line grammar for `rastr compile <scene.yaml> --plan` (Layer 0 v0.1) and `rastr compile --emit-v2 --plan` (IR v0.2).",
        json!({
            "type": "object",
            "properties": {
                "format": { "const": "text/lines" },
                "schema_version": { "const": 1 },
                "lines": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/line" }
                }
            },
            "required": ["format", "schema_version", "lines"],
            "additionalProperties": false,
            "$defs": Value::Object(defs)
        }),
    )
}

/// Returns the deterministic JSON Schema document for the color scopes report.
pub(crate) fn scopes_schema() -> Value {
    let u8_value = json!({ "type": "integer", "minimum": 0, "maximum": 255 });
    let u64_value = json!({
        "type": "integer",
        "minimum": 0,
        "maximum": 18446744073709551615u64
    });
    let u64_vector = json!({
        "type": "array",
        "items": { "$ref": "#/$defs/u64" }
    });
    let u8_vector = json!({
        "type": "array",
        "items": { "$ref": "#/$defs/u8" }
    });
    let number_vector = json!({
        "type": "array",
        "items": { "type": "number" }
    });
    let channel_stats = object(
        json!({
            "min": { "$ref": "#/$defs/u8" },
            "max": { "$ref": "#/$defs/u8" },
            "avg": { "type": "number", "minimum": 0, "maximum": 255 }
        }),
        &["min", "max", "avg"],
    );
    let histogram = object(
        json!({
            "luma": {
                "type": "array",
                "items": { "$ref": "#/$defs/u64" },
                "minItems": 256,
                "maxItems": 256
            },
            "r": {
                "type": "array",
                "items": { "$ref": "#/$defs/u64" },
                "minItems": 256,
                "maxItems": 256
            },
            "g": {
                "type": "array",
                "items": { "$ref": "#/$defs/u64" },
                "minItems": 256,
                "maxItems": 256
            },
            "b": {
                "type": "array",
                "items": { "$ref": "#/$defs/u64" },
                "minItems": 256,
                "maxItems": 256
            }
        }),
        &["luma", "r", "g", "b"],
    );
    let waveform = object(
        json!({
            "columns": { "type": "integer", "minimum": 1, "maximum": 64 },
            "luma_min": { "$ref": "#/$defs/u8Vector" },
            "luma_max": { "$ref": "#/$defs/u8Vector" },
            "luma_avg": { "$ref": "#/$defs/numberVector" }
        }),
        &["columns", "luma_min", "luma_max", "luma_avg"],
    );
    let rgb_parade = object(
        json!({
            "columns": { "type": "integer", "minimum": 1, "maximum": 64 },
            "r_min": { "$ref": "#/$defs/u8Vector" },
            "r_max": { "$ref": "#/$defs/u8Vector" },
            "r_avg": { "$ref": "#/$defs/numberVector" },
            "g_min": { "$ref": "#/$defs/u8Vector" },
            "g_max": { "$ref": "#/$defs/u8Vector" },
            "g_avg": { "$ref": "#/$defs/numberVector" },
            "b_min": { "$ref": "#/$defs/u8Vector" },
            "b_max": { "$ref": "#/$defs/u8Vector" },
            "b_avg": { "$ref": "#/$defs/numberVector" }
        }),
        &[
            "columns", "r_min", "r_max", "r_avg", "g_min", "g_max", "g_avg", "b_min", "b_max",
            "b_avg",
        ],
    );
    let vectorscope = object(
        json!({
            "bins": { "type": "integer", "minimum": 1, "maximum": 32 },
            "counts": {
                "type": "array",
                "items": { "$ref": "#/$defs/u64" },
                "minItems": 1024,
                "maxItems": 1024
            }
        }),
        &["bins", "counts"],
    );

    document(
        "scopes.json",
        "rastr color scopes report",
        "Deterministic JSON report emitted by `rastr scopes` and `rastr_backend::ColorScopes`, matching the exact fields in crates/rastr-backend/src/scopes.rs.",
        json!({
            "type": "object",
            "properties": {
                "width": { "type": "integer", "minimum": 1, "maximum": 4294967295u64 },
                "height": { "type": "integer", "minimum": 1, "maximum": 4294967295u64 },
                "pixel_count": { "$ref": "#/$defs/u64" },
                "luma": { "$ref": "#/$defs/channelStats" },
                "rgb": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/channelStats" },
                    "minItems": 3,
                    "maxItems": 3
                },
                "histogram": { "$ref": "#/$defs/histogram" },
                "waveform": { "$ref": "#/$defs/waveform" },
                "rgb_parade": { "$ref": "#/$defs/rgbParade" },
                "vectorscope": { "$ref": "#/$defs/vectorscope" }
            },
            "required": [
                "width",
                "height",
                "pixel_count",
                "luma",
                "rgb",
                "histogram",
                "waveform",
                "rgb_parade",
                "vectorscope"
            ],
            "additionalProperties": false,
            "$defs": {
                "u8": u8_value,
                "u64": u64_value,
                "u64Vector": u64_vector,
                "u8Vector": u8_vector,
                "numberVector": number_vector,
                "channelStats": channel_stats,
                "histogram": histogram,
                "waveform": waveform,
                "rgbParade": rgb_parade,
                "vectorscope": vectorscope
            }
        }),
    )
}

/// Returns the combined `{scene, plan, scopes}` schema object for `--kind all`.
pub(crate) fn all_schemas() -> Value {
    json!({
        "scene": scene_schema(),
        "plan": plan_schema(),
        "scopes": scopes_schema()
    })
}
