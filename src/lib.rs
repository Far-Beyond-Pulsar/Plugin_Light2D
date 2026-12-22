//! Lighting 2D (`pulsar.light2d`): 2D lights and shadow-casting occluders for
//! sprite worlds. The plugin owns the components, their scene rows and the
//! radiance cascades node of the Canvas slot (`feature`), which lights what
//! the sprites plugin drew there. It depends on no other plugin: the two meet
//! in the frame's slot order.
//!
//! Design and what is unverified: `.agents/2D_PLAN.md`.

pulsar_plugins::installed!("pulsar-plugin.toml", build);

mod components;
mod feature;
pub mod rows;
mod settings;

pub use components::*;
pub use feature::Light2DFeature;
pub use settings::{Light2DSettings, LIGHT2D};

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

/// Everything the plugin registers.
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    use engine_backend::scene::helio_bridge::SceneRowsRegistration;
    use engine_backend::scene::{ClassSpec, ComponentsBuilder};
    use engine_backend::subsystems::render::RenderFeatureRegistration;

    p.components()
        .class::<Light2DComponent>(ClassSpec::default());
    // A light an author adds starts with a small glowing disc, so it shows.
    p.add(helio_component::asset_component::NewComponentRegistration {
        origin: p.origin(),
        class_name: LIGHT_2D_CLASS_NAME,
        seed: seed_new_light2d,
    });
    p.components()
        .class::<Occluder2DComponent>(ClassSpec::default());
    p.components()
        .class::<Light2DEnvironmentComponent>(ClassSpec::default());
    // Picking and framing: a light by a small box, an occluder by its shape.
    p.add(
        engine_backend::subsystems::render::helio_renderer::PickRegistration {
            origin: p.origin(),
            name: "light2d.lights",
            shape: |world, object| {
                light2d_local_bounds(world, object).map(|(min, max)| {
                    engine_backend::subsystems::render::helio_renderer::PickShape::Box { min, max }
                })
            },
            hit: None,
            triangles: None,
            sub_objects: None,
        },
    );
    p.add(
        engine_backend::subsystems::render::helio_renderer::PickRegistration {
            origin: p.origin(),
            name: "light2d.occluders",
            shape: |world, object| {
                occluder2d_local_bounds(world, object).map(|(min, max)| {
                    engine_backend::subsystems::render::helio_renderer::PickShape::Box { min, max }
                })
            },
            hit: None,
            triangles: None,
            sub_objects: None,
        },
    );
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

#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();

#[cfg(test)]
mod tests {
    #[test]
    fn registers_its_feature() {
        let features =
            engine_backend::subsystems::render::helio_renderer::render_features::plugin_features();
        assert!(
            features.ids().contains(&"helio.light2d"),
            "{:?}",
            features.ids()
        );
    }

    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|s| s.origin == pulsar_plugins::origin!())
            .collect();
        assert!(ours.iter().any(|s| s.category == "component.class"));
        for s in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(s.origin).map(|p| p.id.as_str()),
                Some("pulsar.light2d"),
                "{s:?}"
            );
        }
    }
}
