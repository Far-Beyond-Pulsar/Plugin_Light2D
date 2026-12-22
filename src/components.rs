//! The 2D lighting classes and their source rows.
//!
//! Each component mirrors to one 32-byte source row in its own buffer; the
//! join (`crate::rows`) places the row at the owner and the radiance cascades
//! read the placed rows as their emitters and occluder shapes. A disabled
//! component's row is zero, which the join skips.

use engine_class_derive::{engine_class, world_component};
use pulsar_reflection::Reflectable;
use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;
use serde::{Deserialize, Serialize};

pub const LIGHT_2D_CLASS_NAME: &str = "Light2DComponent";
pub const OCCLUDER_2D_CLASS_NAME: &str = "Occluder2DComponent";
pub const LIGHT_2D_ENVIRONMENT_CLASS_NAME: &str = "Light2DEnvironmentComponent";

/// Where the lights' source rows live.
pub const LIGHT_SOURCES_BUFFER: &str = "light2d_sources";
/// Where the occluders' source rows live.
pub const OCCLUDER_SOURCES_BUFFER: &str = "occluder2d_sources";
/// Where the environments' source rows live.
pub const ENVIRONMENT_SOURCES_BUFFER: &str = "light2d_environment_sources";

/// A point light of a 2D world: it lights the sprites around its object and
/// bounces off nothing but the occluders it meets.
#[engine_class(category = "Lighting 2D", clone, debug, serialize, deserialize)]
#[category("Light", category_color = "#F4C542")]
#[category("Light Layers", category_color = "#F4A742")]
#[serde(default)]
pub struct Light2DComponent {
    #[property(category = "Light")]
    pub enabled: bool,
    /// Linear RGB.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Light")]
    pub color: [f32; 3],
    #[property(min = 0.0, max = 100.0, step = 0.05, category = "Light")]
    pub intensity: f32,
    /// Where the light fades to nothing, world units.
    #[property(min = 0.01, max = 100000.0, step = 0.1, category = "Light")]
    pub radius: f32,
    /// Radius of the glowing disc the light shines from, world units: the
    /// disc casts shadows, softer the larger it is, and grows brighter with
    /// its size. 0 (the default) has no disc: the light reaches the world only
    /// through the occluders it falls on.
    #[property(min = 0.0, max = 1000.0, step = 0.05, category = "Light")]
    pub source_radius: f32,
    /// Light the sprites of light layer 0 (every sprite, unless it says
    /// otherwise, and the background).
    #[property(category = "Light Layers")]
    pub lights_layer_0: bool,
    /// Light the sprites of light layer 1.
    #[property(category = "Light Layers")]
    pub lights_layer_1: bool,
    /// Light the sprites of light layer 2. Every occluder shadows every
    /// layer, whatever a light lights.
    #[property(category = "Light Layers")]
    pub lights_layer_2: bool,
}

/// The source radius a light added in the editor starts with, world units:
/// small, but enough that a light with nothing near it to block it still shows.
pub const NEW_LIGHT_SOURCE_RADIUS: f32 = 0.25;

/// Gives a light added by an author its [`NEW_LIGHT_SOURCE_RADIUS`]. Loaded,
/// copied and rebuilt lights keep what they have; [`Default`] stays 0, so a
/// level without the field is unchanged.
pub fn seed_new_light2d(value: &mut dyn std::any::Any) {
    if let Some(light) = value.downcast_mut::<Light2DComponent>() {
        light.source_radius = NEW_LIGHT_SOURCE_RADIUS;
    }
}

impl Default for Light2DComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            color: [1.0, 0.85, 0.6],
            intensity: 1.0,
            radius: 8.0,
            source_radius: 0.0,
            lights_layer_0: true,
            lights_layer_1: true,
            lights_layer_2: true,
        }
    }
}

impl Light2DComponent {
    /// The row the cascades read as an emitter: the centre (the join moves it
    /// to the owner), the radius and the colour scaled by the intensity. All
    /// zero while disabled or sizeless.
    pub fn to_row(&self) -> Light2DSourceRow {
        if !self.enabled || !(self.radius > 0.0) || !self.radius.is_finite() {
            return Light2DSourceRow::default();
        }
        let scale = self.intensity.max(0.0);
        let source = if self.source_radius.is_finite() {
            self.source_radius.max(0.0)
        } else {
            0.0
        };
        let mut emitter = [
            0.0,
            0.0,
            self.radius,
            self.color[0] * scale,
            self.color[1] * scale,
            self.color[2] * scale,
            source,
            0.0,
        ]
        .map(f32::to_bits);
        emitter[7] = self.excluded_layers();
        Light2DSourceRow { emitter }
    }

    /// The bits of the light layers this light leaves dark (word 7 of its
    /// row): inverted, so that a zero word lights every layer.
    pub fn excluded_layers(&self) -> u32 {
        [
            self.lights_layer_0,
            self.lights_layer_1,
            self.lights_layer_2,
        ]
        .iter()
        .enumerate()
        .filter(|(_, lit)| !**lit)
        .fold(0, |bits, (layer, _)| bits | 1 << layer)
    }
}

/// What shape an occluder has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Reflectable, Default)]
pub enum OccluderShape {
    /// A rectangle of `half_extents`.
    #[default]
    Box,
    /// A disc of `radius`.
    Circle,
}

/// A shape that blocks 2D light and so casts its shadow.
#[engine_class(category = "Lighting 2D", clone, debug, serialize, deserialize)]
#[category("Shape", category_color = "#4ECDC4")]
#[serde(default)]
pub struct Occluder2DComponent {
    #[property(category = "Shape")]
    pub enabled: bool,
    #[property(category = "Shape")]
    pub shape: OccluderShape,
    /// Half width and half height, world units (box).
    #[property(category = "Shape")]
    pub half_extents: [f32; 2],
    /// Radius, world units (circle).
    #[property(min = 0.001, max = 100000.0, step = 0.01, category = "Shape")]
    pub radius: f32,
    /// Turn on top of the object's roll, degrees.
    #[property(min = -360.0, max = 360.0, step = 1.0, category = "Shape")]
    pub rotation_deg: f32,
}

impl Default for Occluder2DComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            shape: OccluderShape::Box,
            half_extents: [0.5, 0.5],
            radius: 0.5,
            rotation_deg: 0.0,
        }
    }
}

impl Occluder2DComponent {
    /// The row the cascades read as an occluder: centre (moved to the owner by
    /// the join), half size, turn in radians and kind. Zero while disabled or
    /// sizeless.
    pub fn to_row(&self) -> Occluder2DSourceRow {
        let (half, kind) = match self.shape {
            OccluderShape::Box => (self.half_extents, 0u32),
            OccluderShape::Circle => ([self.radius, self.radius], 1u32),
        };
        if !self.enabled || !(half[0] > 0.0 && half[1] > 0.0) || !half[0].is_finite() || !half[1].is_finite() {
            return Occluder2DSourceRow::default();
        }
        Occluder2DSourceRow {
            shape: [
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                half[0].to_bits(),
                half[1].to_bits(),
                self.rotation_deg.to_radians().to_bits(),
                kind,
                0,
                0,
            ],
        }
    }
}

#[world_component]
impl Light2DComponent {}

/// A level's own lighting mood: the light an unlit corner keeps and how
/// strongly the lights add to it. While none is in a level, the project's
/// `2D Lighting` settings apply. Of several, the highest `priority` wins (a tie
/// keeps the one in the earliest row).
///
/// An environment also lights a level that has no light: the ambient darkens
/// (or tints) it.
#[engine_class(category = "Lighting 2D", clone, debug, serialize, deserialize)]
#[category("Environment", category_color = "#8B9CF4")]
#[serde(default)]
pub struct Light2DEnvironmentComponent {
    #[property(category = "Environment")]
    pub enabled: bool,
    /// Linear RGB of the light an unlit corner keeps.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Environment")]
    pub ambient: [f32; 3],
    /// How strongly the lights add to the ambient light.
    #[property(min = 0.0, max = 32.0, step = 0.1, category = "Environment")]
    pub exposure: f32,
    /// Which environment applies when a level holds several.
    #[property(min = -1000, max = 1000, category = "Environment")]
    pub priority: i32,
}

impl Default for Light2DEnvironmentComponent {
    fn default() -> Self {
        let project = crate::Light2DSettings::default();
        Self {
            enabled: true,
            ambient: project.ambient,
            exposure: project.exposure,
            priority: 0,
        }
    }
}

impl Light2DEnvironmentComponent {
    /// The row the composite reads. All zero (unused) while disabled.
    pub fn to_row(&self) -> Light2DEnvironmentSourceRow {
        if !self.enabled {
            return Light2DEnvironmentSourceRow::default();
        }
        let finite = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        Light2DEnvironmentSourceRow {
            environment: [
                1,
                self.priority as u32,
                finite(self.ambient[0]).to_bits(),
                finite(self.ambient[1]).to_bits(),
                finite(self.ambient[2]).to_bits(),
                finite(self.exposure).to_bits(),
                0,
                0,
            ],
        }
    }
}

#[world_component]
impl Light2DEnvironmentComponent {}

/// An environment's source row: the composite's `Environment` (in use,
/// priority, ambient, exposure).
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "light2d_environment_sources")]
pub struct Light2DEnvironmentSourceRow {
    /// In use (1), priority (i32), ambient RGB, exposure and padding.
    #[gpu]
    pub environment: [u32; 8],
}

fn environment_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
    // SAFETY: as `light_dispatch`, for `Light2DEnvironmentComponent`.
    let environment = unsafe { &*(data as *const Light2DEnvironmentComponent) };
    pulsar_scenedb::gpu::write_derived_row(mirror, row, &environment.to_row(), is_new_insert);
}

fn environment_clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<Light2DEnvironmentSourceRow>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<Light2DEnvironmentComponent>,
        dispatch: environment_dispatch,
    }
}
pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<Light2DEnvironmentComponent>,
        clear: environment_clear,
    }
}

/// Half the thickness of a 2D object's pick box in Z, world units.
const SLAB: f32 = 0.05;

/// A light is picked by a small box at its object (it has no extent of its own;
/// its radius is how far it reaches, not what one clicks).
pub fn light2d_local_bounds(
    world: &pulsar_scenedb::World,
    object: pulsar_scenedb::Entity,
) -> Option<(glam::Vec3, glam::Vec3)> {
    use pulsar_world_registry::pulsar_scene_model::attachments::enabled_components_of;
    if enabled_components_of::<Light2DComponent>(world, object).is_empty() {
        return None;
    }
    Some((glam::Vec3::new(-0.3, -0.3, -SLAB), glam::Vec3::new(0.3, 0.3, SLAB)))
}

/// An occluder is picked by its shape.
pub fn occluder2d_local_bounds(
    world: &pulsar_scenedb::World,
    object: pulsar_scenedb::Entity,
) -> Option<(glam::Vec3, glam::Vec3)> {
    use pulsar_world_registry::pulsar_scene_model::attachments::enabled_components_of;
    let mut local: Option<(glam::Vec3, glam::Vec3)> = None;
    for (_, occluder) in enabled_components_of::<Occluder2DComponent>(world, object) {
        let half = match occluder.shape {
            OccluderShape::Box => occluder.half_extents,
            OccluderShape::Circle => [occluder.radius, occluder.radius],
        };
        if !(half[0] > 0.0 && half[1] > 0.0) {
            continue;
        }
        let turn = occluder.rotation_deg.to_radians();
        // The box around the turned shape.
        let (s, c) = turn.sin_cos();
        let (hx, hy) = (
            half[0] * c.abs() + half[1] * s.abs(),
            half[0] * s.abs() + half[1] * c.abs(),
        );
        let (min, max) = (glam::Vec3::new(-hx, -hy, -SLAB), glam::Vec3::new(hx, hy, SLAB));
        local = Some(match local {
            Some((lo, hi)) => (lo.min(min), hi.max(max)),
            None => (min, max),
        });
    }
    local
}

#[world_component]
impl Occluder2DComponent {}

/// A light's source row: the cascades' `Emitter` at the 2D origin.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "light2d_sources")]
pub struct Light2DSourceRow {
    /// Centre, radius, colour, source radius (floats, as bits) and the
    /// excluded light layers.
    #[gpu]
    pub emitter: [u32; 8],
}

/// An occluder's source row: the cascades' `Occluder` at the 2D origin (the
/// words are floats except the kind).
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "occluder2d_sources")]
pub struct Occluder2DSourceRow {
    /// Centre, half size, turn, kind and padding.
    #[gpu]
    pub shape: [u32; 8],
}

fn light_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
    // SAFETY: SceneDB reaches this only through `Light2DComponent`'s own
    // `ComponentId`, with a pointer to a live value.
    let light = unsafe { &*(data as *const Light2DComponent) };
    pulsar_scenedb::gpu::write_derived_row(mirror, row, &light.to_row(), is_new_insert);
}

fn light_clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<Light2DSourceRow>(mirror, row);
}

fn occluder_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
    // SAFETY: as `light_dispatch`, for `Occluder2DComponent`.
    let occluder = unsafe { &*(data as *const Occluder2DComponent) };
    pulsar_scenedb::gpu::write_derived_row(mirror, row, &occluder.to_row(), is_new_insert);
}

fn occluder_clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<Occluder2DSourceRow>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<Light2DComponent>,
        dispatch: light_dispatch,
    }
}
pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<Light2DComponent>,
        clear: light_clear,
    }
}
pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<Occluder2DComponent>,
        dispatch: occluder_dispatch,
    }
}
pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<Occluder2DComponent>,
        clear: occluder_clear,
    }
}

/// Registers the lighting classes' source-row columns.
pub fn register_columns(store: &mut SceneGpuStore, device: &std::sync::Arc<wgpu::Device>) {
    Light2DSourceRow::register_gpu_columns_growable(store, 64, device);
    Occluder2DSourceRow::register_gpu_columns_growable(store, 64, device);
    Light2DEnvironmentSourceRow::register_gpu_columns_growable(store, 16, device);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_the_cascades_records() {
        assert_eq!(std::mem::size_of::<Light2DSourceRow>(), 32);
        assert_eq!(std::mem::size_of::<Occluder2DSourceRow>(), 32);
        assert_eq!(std::mem::size_of::<Light2DEnvironmentSourceRow>(), 32);
    }

    #[test]
    fn a_light_row_is_radius_and_scaled_colour() {
        let row = Light2DComponent {
            color: [1.0, 0.5, 0.0],
            intensity: 2.0,
            radius: 4.0,
            ..Default::default()
        }
        .to_row();
        let floats = row.emitter.map(f32::from_bits);
        assert_eq!(floats[2], 4.0);
        assert_eq!(&floats[3..6], &[2.0, 1.0, 0.0]);
        assert_eq!(floats[6], 0.0);
    }

    #[test]
    fn a_light_row_carries_its_source_radius() {
        let row = Light2DComponent { source_radius: 0.75, ..Default::default() }.to_row();
        assert_eq!(f32::from_bits(row.emitter[6]), 0.75);
        let bad = Light2DComponent { source_radius: -1.0, ..Default::default() }.to_row();
        assert_eq!(f32::from_bits(bad.emitter[6]), 0.0);
    }

    #[test]
    fn the_row_carries_the_excluded_layers() {
        assert_eq!(Light2DComponent::default().to_row().emitter[7], 0);
        let light = Light2DComponent {
            lights_layer_0: false,
            lights_layer_2: false,
            ..Default::default()
        };
        assert_eq!(light.to_row().emitter[7], 0b101);
    }

    /// Only authoring a new light gives it a source disc: the class default,
    /// which a level without the field loads with, stays 0.
    #[test]
    fn a_new_light_gets_a_source_radius_and_the_default_does_not() {
        assert_eq!(Light2DComponent::default().source_radius, 0.0);
        let mut light = Light2DComponent::default();
        seed_new_light2d(&mut light);
        assert_eq!(light.source_radius, NEW_LIGHT_SOURCE_RADIUS);
        assert!(NEW_LIGHT_SOURCE_RADIUS > 0.0);
        let loaded: Light2DComponent = serde_json::from_str(r#"{"radius": 3.0}"#).unwrap();
        assert_eq!(loaded.source_radius, 0.0);
        assert!(loaded.lights_layer_0 && loaded.lights_layer_1 && loaded.lights_layer_2);
    }

    #[test]
    fn disabled_or_sizeless_rows_are_zero() {
        let off = Light2DComponent { enabled: false, ..Default::default() };
        assert_eq!(off.to_row(), Light2DSourceRow::default());
        let flat = Occluder2DComponent { half_extents: [1.0, 0.0], ..Default::default() };
        assert_eq!(flat.to_row(), Occluder2DSourceRow::default());
        let gone = Occluder2DComponent { enabled: false, ..Default::default() };
        assert_eq!(gone.to_row(), Occluder2DSourceRow::default());
    }

    #[test]
    fn an_environment_row_holds_the_level_values_and_a_disabled_one_is_zero() {
        let environment = Light2DEnvironmentComponent {
            ambient: [0.1, 0.2, 0.3],
            exposure: 2.0,
            priority: -3,
            ..Default::default()
        };
        let row = environment.to_row().environment;
        assert_eq!(row[0], 1);
        assert_eq!(row[1] as i32, -3);
        assert_eq!([row[2], row[3], row[4]].map(f32::from_bits), [0.1, 0.2, 0.3]);
        assert_eq!(f32::from_bits(row[5]), 2.0);
        let off = Light2DEnvironmentComponent { enabled: false, ..environment };
        assert_eq!(off.to_row(), Light2DEnvironmentSourceRow::default());
    }

    #[test]
    fn a_new_environment_looks_like_the_project_default() {
        let environment = Light2DEnvironmentComponent::default();
        let project = crate::Light2DSettings::default();
        assert_eq!(environment.ambient, project.ambient);
        assert_eq!(environment.exposure, project.exposure);
    }

    #[test]
    fn a_disc_is_kind_one_with_its_radius_both_ways() {
        let row = Occluder2DComponent {
            shape: OccluderShape::Circle,
            radius: 3.0,
            ..Default::default()
        }
        .to_row();
        assert_eq!(f32::from_bits(row.shape[2]), 3.0);
        assert_eq!(f32::from_bits(row.shape[3]), 3.0);
        assert_eq!(row.shape[5], 1);
    }
}
