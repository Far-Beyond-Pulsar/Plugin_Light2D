//! The 2D lighting node is placed by the 2D pipeline's Canvas slot, after the
//! sprites' world, and by no 3D pipeline.

use light2d_plugin as _;

use engine_backend::subsystems::render::helio_renderer::render_features;

fn ids(preset: helio_presets::Preset) -> Vec<String> {
    let registry = helio_presets::graphs::registry_with(&render_features::plugin_features());
    preset
        .nodes(&registry)
        .into_iter()
        .map(|node| node.id)
        .collect()
}

#[test]
fn the_lighting_is_in_the_2d_pipeline_and_in_no_3d_one() {
    let world = ids(helio_presets::Preset::Canvas2D);
    assert!(world.iter().any(|id| id == "light2d_world"), "{world:?}");
    for preset in helio_presets::Preset::ALL {
        let nodes = ids(preset);
        assert!(
            !nodes.iter().any(|id| id == "light2d_world"),
            "{preset:?}: {nodes:?}"
        );
    }
}
