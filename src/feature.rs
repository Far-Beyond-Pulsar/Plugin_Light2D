//! The 2D world's lighting as a feature: radiance cascades over the lights
//! and occluders, multiplied onto the canvas the sprites drew.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Slot};
use helio_pass_radiance_cascades_2d::{
    RadianceCascades2DPass, RadianceCascadesCompositePass, RadianceCascadesConfig, SceneRows,
};

use crate::rows::{EMITTERS, OCCLUDERS};

/// The light an unlit corner of a lit 2D world keeps (linear RGB): dim, so
/// lights read, and not black, so the world stays legible.
pub const AMBIENT: [f32; 3] = [0.10, 0.11, 0.14];
/// How strongly the cascades' radiance is added to the ambient.
pub const EXPOSURE: f32 = 1.0;

/// 2D lighting: the cascades and their composite, in the Canvas slot after the
/// sprites (order 0), only while a light is in the scene.
pub struct Light2DFeature;

impl Feature for Light2DFeature {
    fn id(&self) -> &'static str {
        "helio.light2d"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(crate::EMITTER_ROWS);
        registrar.consumes(crate::OCCLUDER_ROWS);
        registrar.node(
            pass_node(
                "light2d_world",
                "Canvas: 2D Lighting",
                "Passes: Output",
                "Global illumination of a 2D world by radiance cascades: a jump-flood distance field of the occluders, probe cascades merged from coarse to fine, multiplied onto the sprites. A level with no light is left unlit.",
                |build| {
                    let device = build.env.device;
                    let queue = build.env.queue;
                    let frame = build.env.frame;
                    // The occupancy grid and emitter list the pass takes when
                    // a host owns them: one empty cell and one zero record;
                    // the scene's rows replace both.
                    let storage = |label| {
                        std::sync::Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some(label),
                            size: 64,
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        }))
                    };
                    let cascades = RadianceCascades2DPass::new(
                        device,
                        queue,
                        RadianceCascadesConfig::default(),
                        storage("Light2D no occupancy"),
                        (1, 1),
                        1.0,
                        [0.0, 0.0],
                        storage("Light2D no emitters"),
                    )
                    .with_rows(SceneRows {
                        emitters: EMITTERS,
                        occluders: OCCLUDERS,
                    })
                    .follow_frame_view();
                    let composite = RadianceCascadesCompositePass::new(
                        device,
                        queue,
                        frame.surface_format,
                        cascades.radiance_view(),
                        AMBIENT,
                        EXPOSURE,
                    )
                    .with_rows_membership(EMITTERS);
                    build.graph.add_pass(Box::new(cascades));
                    build.graph.add_pass(Box::new(composite));
                    Ok(())
                },
            )
            .with_marker_after()
            .in_slot(Slot::Canvas, 50),
        );
    }
}
