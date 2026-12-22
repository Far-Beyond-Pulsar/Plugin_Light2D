//! The 2D world's lighting as a feature: radiance cascades over the lights
//! and occluders, multiplied onto the canvas the sprites drew.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::canvas::LAYER_USERS;
use helio_frame_api::{FrameNode, Slot};
use helio_pass_radiance_cascades_2d::{
    scene_size_for, LayerRows, RadianceCascades2DPass, RadianceCascadesCompositePass,
    RadianceCascadesConfig, SceneRows,
};

use crate::rows::{EMITTERS, ENVIRONMENTS, EXCLUDERS, MAX_LIGHTS, MAX_OCCLUDERS, OCCLUDERS};

/// 2D lighting: the cascades and their composite, in the Canvas slot after the
/// sprites (order 0), only while a light or an environment is in the scene.
pub struct Light2DFeature;

impl Feature for Light2DFeature {
    fn id(&self) -> &'static str {
        "helio.light2d"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(crate::EMITTER_ROWS);
        registrar.consumes(crate::OCCLUDER_ROWS);
        registrar.consumes(crate::ENVIRONMENT_ROWS);
        for excluders in crate::EXCLUDER_ROWS {
            registrar.consumes(excluders);
        }
        registrar.consumes(helio_frame_api::canvas::LAYER_USERS[0]);
        registrar.consumes(helio_frame_api::canvas::LAYER_USERS[1]);
        registrar.node(
            pass_node(
                "light2d_world",
                "Canvas: 2D Lighting",
                "Passes: Output",
                "Global illumination of a 2D world by radiance cascades: a jump-flood distance field of the occluders, probe cascades merged from coarse to fine, multiplied onto the sprites. A level with no light and no 2D lighting environment is left unlit. Sprites marked unlit are left as drawn, and a light layer is solved on its own only while its lights differ.",
                |build| {
                    let settings = build
                        .env
                        .setting::<crate::Light2DSettings>()
                        .copied()
                        .unwrap_or_default();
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
                    let (scene_width, scene_height) =
                        scene_size_for([frame.width, frame.height], settings.resolution);
                    let cascades = RadianceCascades2DPass::new(
                        device,
                        queue,
                        RadianceCascadesConfig {
                            scene_width,
                            scene_height,
                            output_share: Some(settings.resolution),
                            max_emitters: MAX_LIGHTS,
                            max_occluders: MAX_OCCLUDERS,
                            ..Default::default()
                        },
                        storage("Light2D no occupancy"),
                        (1, 1),
                        1.0,
                        [0.0, 0.0],
                        storage("Light2D no emitters"),
                    )
                    .with_rows(SceneRows {
                        emitters: EMITTERS,
                        occluders: OCCLUDERS,
                        environment: ENVIRONMENTS,
                    })
                    .with_light_layers(LayerRows {
                        users: [LAYER_USERS[0].name(), LAYER_USERS[1].name()],
                        excluders: EXCLUDERS,
                    })
                    .follow_frame_view();
                    let composite = RadianceCascadesCompositePass::new(
                        device,
                        queue,
                        frame.surface_format,
                        cascades.radiance_view(),
                        settings.ambient,
                        settings.exposure,
                    )
                    .following(&cascades)
                    .with_rows_membership(EMITTERS)
                    .with_environment_rows(ENVIRONMENTS);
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
