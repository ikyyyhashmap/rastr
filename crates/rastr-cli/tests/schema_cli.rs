//! Contract tests for the deterministic `rastr schema` subcommand.

use serde_json::Value;
use std::process::{Command, Output};

fn run_rastr(args: &[&str]) -> Result<Output, Box<dyn std::error::Error>> {
    Ok(Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args(args)
        .output()?)
}

fn run_schema(args: &[&str]) -> Result<Value, Box<dyn std::error::Error>> {
    let output = run_rastr(args)?;
    assert!(
        output.status.success(),
        "`rastr {}` failed: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn assert_envelope(doc: &Value, id_suffix: &str) -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(
        doc.get("$schema").and_then(Value::as_str),
        Some("https://json-schema.org/draft/2020-12/schema"),
        "schema must declare draft 2020-12"
    );
    let id = doc
        .get("$id")
        .and_then(Value::as_str)
        .ok_or("schema is missing $id")?;
    assert!(
        id.ends_with(id_suffix),
        "expected $id ending with `{id_suffix}`, got `{id}`"
    );
    assert!(
        doc.get("title")
            .and_then(Value::as_str)
            .is_some_and(|title| !title.is_empty()),
        "schema must have a non-empty title"
    );
    assert_eq!(doc.get("type").and_then(Value::as_str), Some("object"));
    assert!(
        doc.get("properties").and_then(Value::as_object).is_some(),
        "schema must declare properties"
    );
    assert!(
        doc.get("required").and_then(Value::as_array).is_some(),
        "schema must declare required fields"
    );
    assert_eq!(
        doc.get("additionalProperties").and_then(Value::as_bool),
        Some(false),
        "root object must set additionalProperties:false"
    );
    assert!(
        doc.get("$defs").and_then(Value::as_object).is_some(),
        "schema must declare $defs"
    );
    Ok(())
}

fn defs(doc: &Value) -> Result<&serde_json::Map<String, Value>, Box<dyn std::error::Error>> {
    doc.get("$defs")
        .and_then(Value::as_object)
        .ok_or_else(|| "missing $defs".into())
}

fn object_keys(value: &Value) -> Result<Vec<&str>, Box<dyn std::error::Error>> {
    let map = value.as_object().ok_or("expected JSON object")?;
    let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
    keys.sort_unstable();
    Ok(keys)
}

#[test]
fn schema_all_prints_three_valid_documents() -> Result<(), Box<dyn std::error::Error>> {
    let doc = run_schema(&["schema"])?;
    assert_eq!(object_keys(&doc)?, vec!["plan", "scene", "scopes"]);
    assert_envelope(&doc["scene"], "scene.json")?;
    assert_envelope(&doc["plan"], "plan.json")?;
    assert_envelope(&doc["scopes"], "scopes.json")?;
    Ok(())
}

#[test]
fn schema_single_kind_prints_schema_directly() -> Result<(), Box<dyn std::error::Error>> {
    for (kind, suffix) in [
        ("scene", "scene.json"),
        ("plan", "plan.json"),
        ("scopes", "scopes.json"),
    ] {
        let doc = run_schema(&["schema", "--kind", kind])?;
        assert!(
            doc.get("$id").is_some(),
            "`--kind {kind}` must print the schema document directly"
        );
        assert!(
            doc.get(kind).is_none(),
            "`--kind {kind}` must not be wrapped in a kind-keyed object"
        );
        assert_envelope(&doc, suffix)?;
    }
    let all_default = run_schema(&["schema"])?;
    let all_explicit = run_schema(&["schema", "--kind", "all"])?;
    assert_eq!(all_default, all_explicit);
    Ok(())
}

#[test]
fn schema_output_is_byte_identical_across_runs() -> Result<(), Box<dyn std::error::Error>> {
    for args in [
        vec!["schema"],
        vec!["schema", "--kind", "scene"],
        vec!["schema", "--kind", "plan"],
        vec!["schema", "--kind", "scopes"],
    ] {
        let first = run_rastr(&args)?;
        let second = run_rastr(&args)?;
        assert!(first.status.success());
        assert!(second.status.success());
        assert_eq!(
            first.stdout,
            second.stdout,
            "`rastr {}` must be byte-identical across runs",
            args.join(" ")
        );
        let text = String::from_utf8(first.stdout)?;
        assert!(text.ends_with('\n'), "schema output must end with newline");
    }
    Ok(())
}

#[test]
fn schema_scene_covers_required_contract_features() -> Result<(), Box<dyn std::error::Error>> {
    let doc = run_schema(&["schema", "--kind", "scene"])?;
    let defs = defs(&doc)?;
    for required in [
        "canvas",
        "element",
        "shape",
        "svgPathShape",
        "svgStroke",
        "svgPathKeyframe",
        "effect",
        "light",
        "camera3d",
        "composition",
        "audioClip",
        "audioSource",
        "audioFx",
        "post_effects",
    ] {
        if required == "post_effects" {
            assert!(
                doc["properties"].get("post_effects").is_some(),
                "scene schema must declare post_effects"
            );
        } else {
            assert!(
                defs.contains_key(required),
                "scene $defs missing `{required}`"
            );
        }
    }
    let root_props = object_keys(&doc["properties"])?;
    for key in [
        "canvas",
        "elements",
        "post_effects",
        "compositions",
        "audio",
    ] {
        assert!(
            root_props.contains(&key),
            "scene root properties missing `{key}`"
        );
    }

    let svg = &defs["svgPathShape"]["properties"];
    for key in ["data", "stroke", "dash", "dash_offset", "fill"] {
        assert!(svg.get(key).is_some(), "svg_path schema missing `{key}`");
    }
    let stroke = &defs["svgStroke"]["properties"];
    for key in ["color", "width", "join", "cap"] {
        assert!(
            stroke.get(key).is_some(),
            "svg_path stroke schema missing `{key}`"
        );
    }
    let data_branches = defs["svgPathShape"]["properties"]["data"]["oneOf"]
        .as_array()
        .ok_or("svg_path data must be a oneOf")?;
    assert!(
        data_branches.iter().any(
            |branch| branch.get("items").and_then(|items| items.get("$ref"))
                == Some(&Value::String("#/$defs/svgPathKeyframe".to_string()))
        ),
        "svg_path data must support morph keyframes"
    );

    let light_branches = defs["light"]["oneOf"]
        .as_array()
        .ok_or("light must be a oneOf")?;
    let mut light_types = Vec::new();
    let mut point_has_range = false;
    for branch in light_branches {
        if let Some(kind) = branch["properties"]["type"]["const"].as_str() {
            light_types.push(kind);
            if kind == "point" && branch["properties"].get("range").is_some() {
                point_has_range = true;
            }
        }
    }
    light_types.sort_unstable();
    assert_eq!(
        light_types,
        vec!["ambient", "directional", "environment", "point", "spot"]
    );
    assert!(point_has_range, "point light schema must include `range`");
    let spot = light_branches
        .iter()
        .find(|branch| branch["properties"]["type"]["const"].as_str() == Some("spot"))
        .ok_or("spot light schema missing")?;
    for key in [
        "pos",
        "target",
        "color",
        "intensity",
        "range",
        "inner_angle_deg",
        "outer_angle_deg",
    ] {
        assert!(
            spot["properties"].get(key).is_some(),
            "spot light schema missing `{key}`"
        );
    }

    let camera_props = object_keys(&defs["camera3d"]["properties"])?;
    for key in ["pos", "target", "up", "fov_deg", "near", "far"] {
        assert!(
            camera_props.contains(&key),
            "camera3d schema missing `{key}`"
        );
    }
    Ok(())
}

#[test]
fn schema_plan_covers_line_grammar() -> Result<(), Box<dyn std::error::Error>> {
    let doc = run_schema(&["schema", "--kind", "plan"])?;
    let defs = defs(&doc)?;
    for required in [
        "line",
        "canvas",
        "fps",
        "frames",
        "background",
        "lights",
        "light",
        "pbr",
        "camera_optics",
        "shutter",
        "shutter_adaptive",
        "lens",
        "bloom",
        "expanded",
        "element",
        "sims",
        "post_effects",
        "emitted_frame_path",
        "post_effect",
        "audio_clips",
        "audio_fx",
        "expansion_error",
        "ir",
        "frame0_ops",
        "lighting",
        "pbr_mesh",
        "custom_shader_3d",
        "custom_shader_post",
        "pbr_ibl",
    ] {
        assert!(
            defs.contains_key(required),
            "plan $defs missing `{required}`"
        );
    }
    let line_branches = defs["line"]["oneOf"]
        .as_array()
        .ok_or("plan line must be a oneOf")?;
    assert!(
        line_branches.len() >= 30,
        "plan line grammar should cover v0.1 and v0.2 lines"
    );
    for branch in line_branches {
        let reference = branch
            .get("$ref")
            .and_then(Value::as_str)
            .ok_or("plan line branch must be a $ref")?;
        let name = reference
            .strip_prefix("#/$defs/")
            .ok_or("plan line ref must target #/$defs")?;
        assert!(defs.contains_key(name), "unresolved plan def `{name}`");
    }
    let canvas_line = defs["canvas"]["properties"]["line"]["pattern"]
        .as_str()
        .ok_or("canvas line pattern missing")?;
    assert_eq!(canvas_line, "^canvas [1-9][0-9]*x[1-9][0-9]*$");
    Ok(())
}

#[test]
fn schema_scopes_matches_color_scopes_fields() -> Result<(), Box<dyn std::error::Error>> {
    let doc = run_schema(&["schema", "--kind", "scopes"])?;
    assert_eq!(
        object_keys(&doc["properties"])?,
        vec![
            "height",
            "histogram",
            "luma",
            "pixel_count",
            "rgb",
            "rgb_parade",
            "vectorscope",
            "waveform",
            "width"
        ]
    );
    let required: Vec<&str> = doc["required"]
        .as_array()
        .ok_or("scopes required missing")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(required.len(), 9);
    let defs = defs(&doc)?;
    for name in [
        "channelStats",
        "histogram",
        "waveform",
        "rgbParade",
        "vectorscope",
    ] {
        assert!(defs.contains_key(name), "scopes $defs missing `{name}`");
    }
    assert_eq!(
        object_keys(&defs["channelStats"]["properties"])?,
        vec!["avg", "max", "min"]
    );
    assert_eq!(
        object_keys(&defs["histogram"]["properties"])?,
        vec!["b", "g", "luma", "r"]
    );
    assert_eq!(
        object_keys(&defs["waveform"]["properties"])?,
        vec!["columns", "luma_avg", "luma_max", "luma_min"]
    );
    assert_eq!(
        object_keys(&defs["rgbParade"]["properties"])?,
        vec![
            "b_avg", "b_max", "b_min", "columns", "g_avg", "g_max", "g_min", "r_avg", "r_max",
            "r_min"
        ]
    );
    assert_eq!(
        object_keys(&defs["vectorscope"]["properties"])?,
        vec!["bins", "counts"]
    );
    Ok(())
}

#[test]
fn schema_rejects_unknown_kind() -> Result<(), Box<dyn std::error::Error>> {
    let output = run_rastr(&["schema", "--kind", "bogus"])?;
    assert!(
        !output.status.success(),
        "unknown schema kind must fail loudly"
    );
    Ok(())
}
