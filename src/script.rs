//! The 2D lights as scripts see them, beside their properties: fading over a
//! time, and what a light reaches.

use glam::Vec3;
use pulsar_scenedb::{Entity, World, component_methods};
use pulsar_world_registry::pulsar_scene_model::attachments::owner_of;
use pulsar_world_registry::pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_world_registry::{System, SystemContext, systems::COMPONENTS};

use crate::{Light2DComponent, Light2DEnvironmentComponent};

/// How far a fade has come.
#[derive(Clone, Copy, Debug)]
struct Time {
    seconds: f32,
    passed: f32,
}

impl Time {
    fn of(seconds: f32) -> Self {
        Self {
            seconds,
            passed: 0.0,
        }
    }

    /// The share of the way `seconds` later, and whether that is all of it.
    fn go_on(&mut self, seconds: f32) -> (f32, bool) {
        self.passed += seconds.max(0.0);
        let share = if self.seconds > 0.0 {
            (self.passed / self.seconds).clamp(0.0, 1.0)
        } else {
            1.0
        };
        (share, share >= 1.0)
    }
}

fn between(from: f32, to: f32, share: f32) -> f32 {
    from + (to - from) * share
}

/// A light's fade under way, on its instance. Never saved.
#[derive(Clone, Copy, Debug)]
struct LightFade {
    from: f32,
    to: f32,
    time: Time,
}

/// An environment's fade under way, on its instance: ambient RGB and exposure.
/// Never saved.
#[derive(Clone, Copy, Debug)]
struct EnvironmentFade {
    from: [f32; 4],
    to: [f32; 4],
    time: Time,
}

/// Carries the lights' fades on, in a game.
pub const FADE_LIGHTS: System =
    System::new("pulsar.light2d.fade", fade_lights).after(&[COMPONENTS]);
/// Carries the environments' fades on, in a game.
pub const FADE_ENVIRONMENTS: System =
    System::new("pulsar.light2d.environment_fade", fade_environments).after(&[COMPONENTS]);

fn fade_lights(ctx: &mut SystemContext<'_>) {
    let seconds = ctx.delta_seconds;
    let world = &mut *ctx.world;
    let fading: Vec<(Entity, LightFade)> = world
        .query::<&LightFade>()
        .map(|(instance, fade)| (instance, *fade))
        .collect();
    for (instance, mut fade) in fading {
        let (share, ended) = fade.time.go_on(seconds);
        if let Some(mut light) = world.get_mut::<Light2DComponent>(instance) {
            light.intensity = between(fade.from, fade.to, share);
        }
        if ended {
            world.remove::<LightFade>(instance);
        } else {
            world.insert(instance, fade);
        }
    }
}

fn fade_environments(ctx: &mut SystemContext<'_>) {
    let seconds = ctx.delta_seconds;
    let world = &mut *ctx.world;
    let fading: Vec<(Entity, EnvironmentFade)> = world
        .query::<&EnvironmentFade>()
        .map(|(instance, fade)| (instance, *fade))
        .collect();
    for (instance, mut fade) in fading {
        let (share, ended) = fade.time.go_on(seconds);
        let now: [f32; 4] = std::array::from_fn(|i| between(fade.from[i], fade.to[i], share));
        if let Some(mut environment) = world.get_mut::<Light2DEnvironmentComponent>(instance) {
            environment.ambient = [now[0], now[1], now[2]];
            environment.exposure = now[3];
        }
        if ended {
            world.remove::<EnvironmentFade>(instance);
        } else {
            world.insert(instance, fade);
        }
    }
}

#[component_methods]
impl Light2DComponent {
    /// Brings the intensity to `intensity` over `seconds`, in place of any
    /// fade under way.
    #[world_method(category = "Light 2D")]
    fn fade_to(
        world: &mut World,
        entity: Entity,
        intensity: f32,
        seconds: f32,
    ) -> Result<(), String> {
        let from = world
            .get::<Light2DComponent>(entity)
            .ok_or("Light2DComponent is missing")?
            .intensity;
        let to = intensity.max(0.0);
        if seconds > 0.0 {
            let time = Time::of(seconds);
            world.insert(entity, LightFade { from, to, time });
        } else {
            world.remove::<LightFade>(entity);
            if let Some(mut light) = world.get_mut::<Light2DComponent>(entity) {
                light.intensity = to;
            }
        }
        Ok(())
    }

    /// Whether `point` is within an enabled light's radius. Occluders are not
    /// looked at.
    #[world_method(pure, category = "Light 2D")]
    fn reaches(world: &World, entity: Entity, point: Vec3) -> Result<bool, String> {
        let light = world
            .get::<Light2DComponent>(entity)
            .ok_or("Light2DComponent is missing")?;
        let object = owner_of(world, entity).unwrap_or(entity);
        let at = world_matrix_of(world, object).ok_or("the light has no Transform")?;
        let away = (point.as_dvec3() - at.w_axis.truncate()).truncate();
        Ok(light.enabled && away.length() <= f64::from(light.radius))
    }
}

#[component_methods]
impl Light2DEnvironmentComponent {
    /// Brings the ambient light and the exposure to these over `seconds`, as a
    /// day turns to night.
    #[world_method(category = "Light 2D")]
    fn fade_to(
        world: &mut World,
        entity: Entity,
        ambient: Vec3,
        exposure: f32,
        seconds: f32,
    ) -> Result<(), String> {
        let from = world
            .get::<Light2DEnvironmentComponent>(entity)
            .map(|e| [e.ambient[0], e.ambient[1], e.ambient[2], e.exposure])
            .ok_or("Light2DEnvironmentComponent is missing")?;
        let to = [ambient.x, ambient.y, ambient.z, exposure].map(|v| v.max(0.0));
        if seconds > 0.0 {
            let time = Time::of(seconds);
            world.insert(entity, EnvironmentFade { from, to, time });
        } else {
            world.remove::<EnvironmentFade>(entity);
            if let Some(mut environment) = world.get_mut::<Light2DEnvironmentComponent>(entity) {
                environment.ambient = [to[0], to[1], to[2]];
                environment.exposure = to[3];
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fade_arrives_and_ends() {
        let mut time = Time::of(4.0);
        assert_eq!(time.go_on(1.0), (0.25, false));
        assert_eq!(between(2.0, 0.0, 0.25), 1.5);
        assert_eq!(time.go_on(9.0), (1.0, true));
    }
}
