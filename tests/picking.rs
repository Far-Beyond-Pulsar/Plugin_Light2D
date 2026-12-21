//! A 2D light is picked by a small box at its object and an occluder by the
//! box around its shape (the light2d `PickRegistration`s): the box is the
//! answer, as it was on the registration these replaced (neither had a ray
//! test), and hidden objects are never picked.

// The plugin as a game links it: its root, with every registration.
use light2d_plugin as _;

use engine_backend::scene::{SceneWorldExt, SpawnObject, TransformValue, Visibility};
use engine_backend::subsystems::render::helio_renderer::SceneInteraction;
use glam::{DVec3, Vec3};
use light2d_plugin::{Light2DComponent, Occluder2DComponent};
use pulsar_scenedb::World;

fn spawn_with<T: pulsar_reflection::EngineClass>(
    world: &mut World,
    id: &str,
    position: [f64; 3],
    component: T,
) {
    let owner = world
        .spawn_object(
            SpawnObject::new(id)
                .with_id(id)
                .with_transform(TransformValue {
                    position,
                    ..Default::default()
                }),
        )
        .unwrap();
    pulsar_world_registry::attach_value(world, owner, component).unwrap();
}

#[test]
fn a_light_is_picked_by_its_small_box_and_a_ray_beside_it_misses() {
    let mut world = World::new();
    spawn_with(
        &mut world,
        "light",
        [0.0, 0.0, -10.0],
        Light2DComponent::default(),
    );
    let interaction = SceneInteraction::default();
    // The light's box is 0.6 wide about the object at (0, 0, -10): a ray
    // toward a point 0.2 from its centre is picked, one 0.4 out is not.
    assert_eq!(
        interaction.pick(&world, DVec3::ZERO, Vec3::new(0.2, 0.0, -10.0)),
        Some("light".into())
    );
    assert_eq!(
        interaction.pick(&world, DVec3::ZERO, Vec3::new(0.4, 0.0, -10.0)),
        None
    );
}

#[test]
fn an_occluder_is_picked_by_the_box_around_its_shape() {
    let mut world = World::new();
    spawn_with(
        &mut world,
        "occluder",
        [0.0, 0.0, -10.0],
        Occluder2DComponent::default(),
    );
    let interaction = SceneInteraction::default();
    // The default occluder is a 1 x 1 box: a ray toward a point 0.4 from its
    // centre is picked, one 0.6 out is not.
    assert_eq!(
        interaction.pick(&world, DVec3::ZERO, Vec3::new(0.4, 0.0, -10.0)),
        Some("occluder".into())
    );
    assert_eq!(
        interaction.pick(&world, DVec3::ZERO, Vec3::new(0.6, 0.0, -10.0)),
        None
    );
}

#[test]
fn a_hidden_light_is_not_picked() {
    let mut world = World::new();
    spawn_with(
        &mut world,
        "light",
        [0.0, 0.0, -10.0],
        Light2DComponent::default(),
    );
    let entity = world.entity_for("light").unwrap();
    world.insert(
        entity,
        Visibility {
            visible: false,
            locked: false,
        },
    );
    assert_eq!(
        SceneInteraction::default().pick(&world, DVec3::ZERO, Vec3::new(0.0, 0.0, -10.0)),
        None
    );
}
