//! Light layers and unlit pixels through the real passes: two lights, one of
//! which leaves layer 1 dark, the cascades solving each layer, and the
//! composite reading a canvas lit mask a test pass writes.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, RenderFrameStorage, RenderGraph,
    RenderPass, ResourceKey, ResourceRegistry, SceneBufferProjection, SceneInput,
};
use helio_frame_api::canvas::{LIT_MASK, LIT_MASK_FORMAT};
use helio_pass_radiance_cascades_2d::{
    LayerRows, RadianceCascades2DPass, RadianceCascadesCompositePass, RadianceCascadesConfig,
    SceneRows,
};
use wgpu::util::DeviceExt;

const SIZE: u32 = 64;
const AMBIENT: f32 = 0.25;
const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// The pass's `Emitter` record.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Emitter {
    pos: [f32; 2],
    radius: f32,
    rgb: [f32; 3],
    source: f32,
    excluded: u32,
}

/// Clears the target to white and, when it has one, the lit mask to `mask`.
struct Canvas {
    mask: Option<wgpu::Color>,
}

impl RenderPass for Canvas {
    fn name(&self) -> &'static str {
        "TestCanvas"
    }

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        if self.mask.is_some() {
            builder.write_color_raw(
                LIT_MASK,
                LIT_MASK_FORMAT,
                helio_core::graph::ResourceSize::Output,
            );
        }
    }

    fn render_pass_descriptor_with_storage<'a>(
        &'a self,
        target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        resources: &'a ResourceRegistry<'a>,
        storage: &'a mut RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let clear = |view, color| wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(color),
                store: wgpu::StoreOp::Store,
            },
        };
        let mut attachments = vec![Some(clear(target, wgpu::Color::WHITE))];
        if let Some(color) = self.mask {
            let view = resources.read_texture_view(ResourceKey::new(LIT_MASK), "TestCanvas")?;
            attachments.push(Some(clear(view, color)));
        }
        Some(wgpu::RenderPassDescriptor {
            label: Some("Test Canvas"),
            color_attachments: storage.retain_boxed_slice(attachments.into_boxed_slice()),
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        // Opening the pass is what clears.
        let _ = ctx.render_cmds();
        Ok(())
    }
}

struct Input {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    camera_data: GpuCameraUniforms,
    rows: SceneBufferProjection,
}

impl SceneInput for Input {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn frame_count(&self) -> u64 {
        0
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.camera_data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.rows
    }
}

/// The target's pixels after the lighting: a red light on the left that lights
/// every layer and a green one on the right that leaves layer 1 dark.
fn render(mask: Option<wgpu::Color>) -> Option<Vec<[u8; 4]>> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: canvas lit mask");
        return None;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
        .expect("adapter must create a device");
    device.on_uncaptured_error(Arc::new(|error| {
        panic!("canvas lit mask GPU validation error: {error:?}");
    }));
    let device = Arc::new(device);
    let queue = Arc::new(queue);

    let mut rows = SceneBufferProjection::empty();
    let mut publish = |key: &'static str, bytes: &[u8], row_bytes: u64| {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(key),
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        rows.insert(
            BufferKey::of(key),
            BufferHandle {
                buffer,
                epoch: 1,
                row_bytes,
                content_generation: 1,
            },
        );
    };
    let light = |x, rgb, excluded| Emitter {
        pos: [x, 32.0],
        radius: 16.0,
        rgb,
        source: 6.0,
        excluded,
    };
    let lights = [
        light(12.0, [1.0, 0.0, 0.0], 0),
        light(52.0, [0.0, 1.0, 0.0], 0b010),
    ];
    publish("emitters", bytemuck::cast_slice(&lights), 32);
    // Something is on layer 1, and a light leaves it dark.
    publish("layer1_users", bytemuck::bytes_of(&2u32), 4);
    publish("layer1_excluders", bytemuck::bytes_of(&2u32), 4);

    let storage = |bytes: u64| {
        Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Test none"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }))
    };
    let mut cascades = RadianceCascades2DPass::new(
        &device,
        &queue,
        RadianceCascadesConfig {
            scene_width: SIZE,
            scene_height: SIZE,
            ..Default::default()
        },
        storage(64),
        (1, 1),
        1.0,
        [0.0, 0.0],
        storage(32),
    )
    .with_rows(SceneRows {
        emitters: "emitters",
        occluders: "occluders",
        environment: "environment",
    })
    .with_light_layers(LayerRows {
        users: ["layer1_users", "layer2_users"],
        excluders: ["layer0_excluders", "layer1_excluders", "layer2_excluders"],
    });
    cascades.set_view([32.0, 32.0], [32.0, 32.0]);
    let composite = RadianceCascadesCompositePass::new(
        &device,
        &queue,
        TARGET,
        cascades.radiance_view(),
        [AMBIENT; 3],
        1.0,
    )
    .following(&cascades)
    .with_rows_membership("emitters");

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Test Target"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TARGET,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target = texture.create_view(&Default::default());
    let mut graph = RenderGraph::new(&device, &queue);
    graph.add_pass(Box::new(Canvas { mask }));
    graph.add_pass(Box::new(cascades));
    graph.add_pass(Box::new(composite));
    graph.lock(SIZE, SIZE);
    let input = Input {
        device: device.clone(),
        queue: queue.clone(),
        camera: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Test Camera"),
            size: std::mem::size_of::<GpuCameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        camera_data: GpuCameraUniforms::zeroed(),
        rows,
    };
    // The passes join once the rows' liveness has been read back.
    for _ in 0..16 {
        graph.execute(&input, &target, &target).unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    // 64 * 4 = 256, the copy row alignment.
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Test Readback"),
        size: u64::from(SIZE * SIZE * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 4),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let pixels = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
    Some(pixels)
}

/// A pixel in open space near the green light.
fn near_green(pixels: &[[u8; 4]]) -> [u8; 4] {
    pixels[(32 * SIZE + 42) as usize]
}

fn mask(unlit: f64, layer1: f64) -> Option<wgpu::Color> {
    Some(wgpu::Color {
        r: unlit,
        g: layer1,
        b: 0.0,
        a: 1.0,
    })
}

#[test]
fn a_layer_is_lit_only_by_its_lights_and_unlit_pixels_are_left() {
    let Some(plain) = render(None) else {
        return;
    };
    let layer0 = render(mask(0.0, 0.0)).unwrap();
    let layer1 = render(mask(0.0, 1.0)).unwrap();
    let unlit = render(mask(1.0, 0.0)).unwrap();
    let half = render(mask(0.5, 0.0)).unwrap();

    let ambient = (AMBIENT * 255.0).round() as i32;
    let green = |p: &[[u8; 4]]| i32::from(near_green(p)[1]);
    assert!(
        green(&plain) > ambient + 8,
        "the green light shows: {plain:?}",
        plain = near_green(&plain)
    );
    assert_eq!(
        near_green(&layer0),
        near_green(&plain),
        "a mask of layer 0 is the picture without a mask"
    );
    assert!(
        (green(&layer1) - ambient).abs() <= 1,
        "layer 1 keeps only the ambient of the light that leaves it dark: {:?}",
        near_green(&layer1)
    );
    assert_eq!(
        near_green(&unlit)[..3],
        [255, 255, 255],
        "unlit is left as drawn"
    );
    let expected = (255 + green(&layer0)) / 2;
    assert!(
        (green(&half) - expected).abs() <= 2,
        "half covered by an unlit draw is half lit: {} against {expected}",
        green(&half)
    );
}

#[test]
fn layers_are_solved_only_while_their_lights_differ() {
    use helio_pass_radiance_cascades_2d::solved_layers;
    let none = [false; 3];
    assert_eq!(solved_layers([false; 2], none), 1);
    assert_eq!(
        solved_layers([true; 2], none),
        1,
        "every light lights every layer"
    );
    assert_eq!(
        solved_layers([false; 2], [true; 3]),
        1,
        "nothing is on layers 1 and 2"
    );
    assert_eq!(solved_layers([true, false], [false, true, false]), 0b011);
    assert_eq!(solved_layers([false, true], [false, true, false]), 1);
    assert_eq!(solved_layers([true, true], [true, false, false]), 0b111);
}
