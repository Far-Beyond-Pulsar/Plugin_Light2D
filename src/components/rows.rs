//! The source rows' upload.

use super::*;

use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};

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
