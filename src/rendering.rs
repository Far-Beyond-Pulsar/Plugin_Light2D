//! What the plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::helio_bridge::SceneRowsRegistration;
use engine_backend::subsystems::render::RenderFeatureRegistration;

use crate::{LIGHT2D, Light2DFeature, Light2DSettings, components, rows};

/// The placed emitters the cascades read.
pub const EMITTER_ROWS: helio_core::BufferContract<[u32; 8]> =
    helio_core::BufferContract::new(rows::EMITTERS);
/// The placed occluder shapes the cascades read.
pub const OCCLUDER_ROWS: helio_core::BufferContract<[u32; 8]> =
    helio_core::BufferContract::new(rows::OCCLUDERS);
/// One row while some light leaves a light layer dark ([`rows::EXCLUDERS`]).
pub const EXCLUDER_ROWS: [helio_core::BufferContract<u32>; 3] = [
    helio_core::BufferContract::new(rows::EXCLUDERS[0]),
    helio_core::BufferContract::new(rows::EXCLUDERS[1]),
    helio_core::BufferContract::new(rows::EXCLUDERS[2]),
];
/// The placed lighting environments the composite reads.
pub const ENVIRONMENT_ROWS: helio_core::BufferContract<[u32; 8]> =
    helio_core::BufferContract::new(rows::ENVIRONMENTS);

fn derivation(
    device: &wgpu::Device,
    keys: helio_scene_join::RowJoinKeys,
) -> Box<dyn helio_scene_join::SceneDerivation> {
    Box::new(rows::scene_rows(device, keys))
}

/// The lighting feature set.
pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new().with(Light2DFeature)
}

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "light2d.rows",
        register_columns: components::register_columns,
        derivation: Some(derivation),
    });
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: render_features,
        configure: |config| {
            use engine_backend::subsystems::render::helio_renderer::project_settings;
            config.with_feature(Light2DSettings::from_settings(&project_settings::resolved(
                &LIGHT2D,
            )))
        },
    });
    // The project's `light2d` settings group.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &LIGHT2D,
        },
    );
}
