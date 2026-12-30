//! Lighting 2D (`pulsar.light2d`): 2D lights and shadow-casting occluders for
//! sprite worlds. The plugin owns the components, their scene rows and the
//! radiance cascades node of the Canvas slot (`feature`), which lights what
//! the sprites plugin drew there. It depends on no other plugin: the two meet
//! in the frame's slot order.
//!
//! Design and what is unverified: `.agents/2D_PLAN.md`.

pulsar_plugins::installed!("pulsar-plugin.toml", build);

// This root's text (`locales/`).
#[cfg(feature = "editor")]
rust_i18n::i18n!("locales", fallback = "en");

mod components;
#[cfg(feature = "gpu")]
mod feature;
#[cfg(feature = "gpu")]
mod rendering;
#[cfg(feature = "gpu")]
pub mod rows;
mod script;
mod settings;

pub use components::*;
pub use script::{FADE_ENVIRONMENTS, FADE_LIGHTS};
#[cfg(feature = "gpu")]
pub use feature::Light2DFeature;
#[cfg(feature = "gpu")]
pub use rendering::{
    EMITTER_ROWS, ENVIRONMENT_ROWS, EXCLUDER_ROWS, OCCLUDER_ROWS, render_features,
};
pub use settings::{LIGHT2D, Light2DSettings};

/// Everything the plugin registers.
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The property categories, translated where shown (`locales/`).
    #[cfg(feature = "editor")]
    pulsar_plugins::translations!(p);
    use engine_backend::scene::pick::{PickRegistration, PickShape};
    use engine_backend::scene::{ClassSpec, ComponentsBuilder};

    p.components()
        .class::<Light2DComponent>(ClassSpec {
            systems: &[FADE_LIGHTS],
            ..ClassSpec::default()
        });
    // A light an author adds starts with a small glowing disc, so it shows.
    p.add(helio_component::asset_component::NewComponentRegistration {
        origin: p.origin(),
        class_name: LIGHT_2D_CLASS_NAME,
        seed: seed_new_light2d,
    });
    p.components()
        .class::<Occluder2DComponent>(ClassSpec::default());
    p.components()
        .class::<Light2DEnvironmentComponent>(ClassSpec {
            systems: &[FADE_ENVIRONMENTS],
            ..ClassSpec::default()
        });
    // Picking and framing: a light by a small box, an occluder by its shape.
    p.add(PickRegistration {
        origin: p.origin(),
        name: "light2d.lights",
        shape: |world, object| {
            light2d_local_bounds(world, object).map(|(min, max)| PickShape::Box { min, max })
        },
        hit: None,
        triangles: None,
        sub_objects: None,
    });
    p.add(PickRegistration {
        origin: p.origin(),
        name: "light2d.occluders",
        shape: |world, object| {
            occluder2d_local_bounds(world, object).map(|(min, max)| PickShape::Box { min, max })
        },
        hit: None,
        triangles: None,
        sub_objects: None,
    });
    #[cfg(feature = "gpu")]
    rendering::build(p);
}

#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();

#[cfg(all(test, feature = "gpu"))]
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
