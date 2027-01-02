//! Wave A compiler/emitter integration tests: animated glTF skinning/morph,
//! point/spot lights, mesh velocity, DrawPath vector morph/dash/stroke, and
//! color pipeline features.

use rastr_compiler::emit_v2::compile_scene_to_v2;
use rastr_ir::Rational;
use rastr_ir::v2::{
    LightingV2, OpV2, PostOpV2, ProgramV2, ResourcePoolV2, asm_v2, decode_rbc_v2, disasm_v2,
    encode_rbc_v2,
};
use std::path::PathBuf;

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("examples")
}

fn compile_example(
    name: &str,
    frame: u64,
) -> Result<(ProgramV2, ResourcePoolV2), Box<dyn std::error::Error>> {
    let dir = examples_dir();
    let path = dir.join(name);
    let yaml = std::fs::read_to_string(&path)?;
    let scene = rastr_compiler::compile_scene_with_base_dir(&yaml, &dir)?;
    let mut compiler = rastr_compiler::emit_v2::V2SceneCompiler::new(&scene)?;
    let program = compiler.compile_frame(frame)?;
    let pool = compiler.into_pool();
    Ok((program, pool))
}

#[test]
fn wave_a_pbr_showcase_lowers_animated_gltf_lights_velocity_and_grade()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = examples_dir();
    let path = dir.join("wave_a_pbr_showcase.yaml");
    let yaml = std::fs::read_to_string(&path)?;
    let scene = rastr_compiler::compile_scene_with_base_dir(&yaml, &dir)?;
    let mut compiler = rastr_compiler::emit_v2::V2SceneCompiler::new(&scene)?;
    let frame0 = compiler.compile_frame(0)?;
    let frame6 = compiler.compile_frame(6)?;
    let frame12 = compiler.compile_frame(12)?;
    let pool = compiler.into_pool();

    // The glTF fixture evaluates deterministically to the exact frame-6 posed
    // quad geometry consumed by the backend CPU-vs-GPU parity test.
    let gltf_path = dir.join("assets/wave_a_rig.gltf");
    let gltf_bytes = std::fs::read(&gltf_path)?;
    let model = rastr_compiler::gltf::parse_gltf(&gltf_bytes, &dir)?;
    let posed = model.evaluate_mesh(6, Rational { num: 12, den: 1 })?;
    assert_eq!(posed.triangles.len(), 2);
    let corners = [
        posed.triangles[0].positions[0],
        posed.triangles[0].positions[1],
        posed.triangles[0].positions[2],
        posed.triangles[1].positions[2],
    ];
    let expected = [
        [0.5, 0.0, 0.25],
        [2.5, 0.0, 0.0],
        [2.5, 2.0, 0.1],
        [0.5, 2.0, 0.0],
    ];
    for (actual, expected) in corners.iter().zip(expected.iter()) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() < 1e-6,
                "posed corner {corners:?} must match backend parity fixture {expected:?}"
            );
        }
    }

    // Animated poses produce distinct content-addressed meshes across frames.
    assert!(
        pool.meshes.len() >= 3,
        "skinned/morphed frames must intern distinct posed meshes, got {}",
        pool.meshes.len()
    );

    // Point + spot + ambient lights are lowered into IR v0.2 lighting.
    let lighting = frame6
        .ops
        .iter()
        .find_map(|op| match op {
            OpV2::SetLighting(lighting) => Some(lighting),
            _ => None,
        })
        .ok_or("missing set_lighting")?;
    assert_eq!(lighting.point_lights.len(), 1);
    assert_eq!(lighting.spot_lights.len(), 1);
    let point = &lighting.point_lights[0];
    assert!(point.range > 0.0 && point.intensity > 0.0);
    let spot = &lighting.spot_lights[0];
    assert!(spot.inner_angle_deg > 0.0 && spot.outer_angle_deg >= spot.inner_angle_deg);

    // Mesh velocity is emitted for the moving animated glTF mesh.
    let draw = frame6
        .ops
        .iter()
        .find_map(|op| match op {
            OpV2::DrawMesh3D(draw) => Some(draw),
            _ => None,
        })
        .ok_or("missing draw_mesh3d")?;
    let velocity = draw.velocity.ok_or("missing mesh velocity")?;
    assert!(
        velocity[0] != 0.0 || velocity[1] != 0.0,
        "moving mesh must emit nonzero velocity, got {velocity:?}"
    );

    // Working space conversion wraps the linear-HDR grade chain.
    let working_spaces: Vec<_> = frame6
        .ops
        .iter()
        .filter_map(|op| match op {
            OpV2::SetWorkingSpace { space } => Some(*space),
            _ => None,
        })
        .collect();
    assert_eq!(working_spaces.len(), 2);
    assert_eq!(working_spaces[0], rastr_ir::color::WorkingSpace::AcesCg);
    assert_eq!(
        working_spaces[1],
        rastr_ir::color::WorkingSpace::LinearRec709
    );
    let has_tetra_lut = frame6.ops.iter().any(|op| {
        matches!(
            op,
            OpV2::PostOp(PostOpV2::Lut3D {
                interpolation: rastr_ir::lut::LutInterpolation::Tetrahedral,
                ..
            })
        )
    });
    assert!(has_tetra_lut, "tetrahedral lut3d must be emitted");
    assert!(
        frame6
            .ops
            .iter()
            .any(|op| matches!(op, OpV2::PostOp(PostOpV2::HueCurves { .. }))),
        "hue curves must be emitted"
    );

    // Binary and canonical text round-trip deterministically.
    let bytes = encode_rbc_v2(&frame6)?;
    assert_eq!(decode_rbc_v2(&bytes)?, frame6);
    let text = disasm_v2(&frame6);
    assert_eq!(asm_v2(&text)?, frame6);

    // Frame 0 and frame 12 render deterministically and differ (animation).
    let first = rastr_backend::execute_frame_v2(&frame0, &pool)?;
    let again = rastr_backend::execute_frame_v2(&frame0, &pool)?;
    assert_eq!(first, again);
    let mid = rastr_backend::execute_frame_v2(&frame6, &pool)?;
    let late = rastr_backend::execute_frame_v2(&frame12, &pool)?;
    assert_ne!(first, mid);
    assert_ne!(mid, late);
    Ok(())
}

#[test]
fn wave_a_vector_showcase_emits_draw_path_with_morph_dash_and_trim()
-> Result<(), Box<dyn std::error::Error>> {
    let (frame0, pool0) = compile_example("wave_a_vector_showcase.yaml", 0)?;
    let (frame12, pool12) = compile_example("wave_a_vector_showcase.yaml", 12)?;
    // Qualified paths emit DrawPath directly instead of baking textures.
    assert!(
        pool0.paths.len() >= 2,
        "both svg_path elements intern paths"
    );
    assert!(
        pool0.textures.is_empty(),
        "DrawPath showcase uses no textures"
    );
    let draw_paths: Vec<_> = frame0
        .ops
        .iter()
        .filter_map(|op| match op {
            OpV2::DrawPath(draw) => Some(draw),
            _ => None,
        })
        .collect();
    assert_eq!(draw_paths.len(), 2, "one DrawPath per svg_path element");
    assert!(
        draw_paths
            .iter()
            .any(|draw| !draw.dash.is_empty() && draw.stroke_width > 0.0),
        "dashed stroked path must carry dash array and stroke width"
    );
    let mid_paths: Vec<_> = frame12
        .ops
        .iter()
        .filter_map(|op| match op {
            OpV2::DrawPath(draw) => Some(draw),
            _ => None,
        })
        .collect();
    assert_eq!(mid_paths.len(), 2);
    assert_ne!(
        pool0.paths, pool12.paths,
        "morph keyframes change path geometry"
    );
    // HSL qualifier is emitted as a display post op.
    assert!(
        frame0
            .ops
            .iter()
            .any(|op| matches!(op, OpV2::PostOp(PostOpV2::HslQualifier { .. }))),
        "hsl qualifier post op must be emitted"
    );
    // Deterministic compile + execution.
    let scene_yaml = std::fs::read_to_string(examples_dir().join("wave_a_vector_showcase.yaml"))?;
    let scene = rastr_compiler::compile_scene_with_base_dir(&scene_yaml, &examples_dir())?;
    let mut second_compiler = rastr_compiler::emit_v2::V2SceneCompiler::new(&scene)?;
    let again = second_compiler.compile_frame(0)?;
    assert_eq!(again, frame0);
    let pixels = rastr_backend::execute_frame_v2(&frame0, &pool0)?;
    assert_eq!(pixels.len(), 320 * 180 * 4);
    Ok(())
}

#[test]
fn wave_a_showcases_compile_all_frames_deterministically() -> Result<(), Box<dyn std::error::Error>>
{
    for name in ["wave_a_pbr_showcase.yaml", "wave_a_vector_showcase.yaml"] {
        let dir = examples_dir();
        let yaml = std::fs::read_to_string(dir.join(name))?;
        let scene = rastr_compiler::compile_scene_with_base_dir(&yaml, &dir)?;
        let (a, pool_a) = compile_scene_to_v2(&scene)?;
        let (b, pool_b) = compile_scene_to_v2(&scene)?;
        assert_eq!(a, b);
        assert_eq!(pool_a, pool_b);
        assert_eq!(a.len(), 25);
    }
    let _ = LightingV2 {
        directional: None,
        ambient: rastr_ir::v2::AmbientLightV2 {
            color: [0.0; 3],
            intensity: 0.0,
        },
        environment: None,
        shadow_map_size: 64,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
    };
    Ok(())
}
