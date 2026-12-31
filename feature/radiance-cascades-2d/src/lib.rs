//! 2D radiance cascades — real-time global illumination for the 2D sprite
//! passes, ported from
//! <https://raw.githubusercontent.com/radiance-cascades/radiance-cascades.com/refs/heads/main/public/js/rc.js>
//! (the reference WebGL2 implementation behind radiance-cascades.com) to a
//! GPU-compute pipeline: jump-flood distance field → hierarchical
//! probe/interval cascades → a multiply-blended composite over whatever the
//! sprite passes already drew.
//!
//! Two passes, wired together like `helio-pass-shadow-cull`/
//! `helio-pass-shadow` or `helio-pass-sprite-cull`/`helio-pass-sprite-batch`
//! — no Cargo dependency between them, just a texture view handed from one
//! to the other at graph-construction time:
//!
//! Light layers and unlit draws (`helio_frame_api::canvas`): a layer whose
//! lights differ from layer 0's gets its own solve ([`LayerRows`]; the
//! distance field is shared), and the composite reads the canvas lit mask when
//! the frame has one, multiplying each pixel by its share of each layer's
//! light. Without either it is one solve and the plain multiply. Occluders
//! shadow every layer.
//!
//! The scene texture is a share of the output (`RadianceCascadesConfig::output_share`):
//! a resize replaces it and the other scene-sized textures.
//!
//! - [`RadianceCascades2DPass`] (compute-only, add to the graph first): each
//!   frame, rebuilds a small "scene" texture (RGB = emissive light sources,
//!   A = occluder mask) from a caller-owned occupancy grid + emitter list,
//!   derives a jump-flood-accelerated distance field from it, then computes
//!   `cascade_count` levels of radiance (coarsest first, each merging in
//!   the next-coarser level's result), leaving the final cascade-0 result
//!   in [`RadianceCascades2DPass::radiance_view`].
//! - [`RadianceCascadesCompositePass`] (add second): draws a fullscreen
//!   triangle sampling that texture, blended over the existing render
//!   target via a multiply blend (`ambient + radiance`, `Dst * Zero` — no
//!   framebuffer read needed).
//!
//! # Algorithm notes (see `shaders/rc_cascade.wgsl` for the merge/raymarch)
//!
//! Cascade *N* has `spacing_base^N` probes per axis (`spacing_base =
//! sqrt(base_ray_count)`) each casting `base_ray_count^(N+1)` rays over an
//! interval that starts where cascade *N-1*'s interval ends (so consecutive
//! cascades tile the ray-length axis without gaps or overlaps). Every level
//! is stored at the *same* fixed texture resolution (`scene_size`)
//! regardless of its actual probe count, by tiling angularly-different "ray
//! buckets" across the texel budget a coarser level's sparser probe grid
//! frees up — this is what keeps a single fixed-size compute dispatch valid
//! for every cascade level. Merging (mixing in the next-coarser cascade's radiance wherever a
//! level's own raymarch found nothing) is what turns N independent
//! ray-interval samples into full-length rays. Each ray merges the four
//! surrounding coarser probes separately, along a ray that ends at that
//! probe's interval start, then weights them bilinearly (the "bilinear
//! fix"), so a coarser probe behind an occluder contributes nothing.
//!
//! An occluder also re-emits the direct light it receives (`cs_light_surfaces`
//! in `shaders/rc_scene.wgsl`), which is how a light without a disc lights the
//! world. A ray reads that light in front of the surface it hits, so an
//! occluder never glows on the side it shadows.
//!
//! The distance field raymarch (`raymarch()` in `rc_cascade.wgsl`) sphere-
//! traces: at each step it jumps by the distance-to-nearest-occluder rather
//! than a fixed small increment, so empty space is crossed in a handful of
//! iterations instead of hundreds.

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Contract, Io, Opt, Port, PortDecl, Texture, Value};
use helio_core::graph::DescriptorContext;
use helio_core::{BufferContract, PassContext, PortReads, PrepareContext, RenderPass, Result};
use helio_frame_api::canvas::{LIGHT_LAYERS as CANVAS_LIGHT_LAYERS, LIT_MASK};
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

const WG_SIZE: u32 = 8;

pub const LIGHT_LAYERS: usize = CANVAS_LIGHT_LAYERS as usize;

/// Each light layer's finished radiance.
pub type Radiance = [wgpu::TextureView; LIGHT_LAYERS];
/// The cascades' radiance, what the composite multiplies the canvas by.
pub const RADIANCE: Contract<Value<Radiance>> =
    Contract::value("cascade_radiance", "helio.light2d.radiance");

/// Bytes of one `Emitter` or `Occluder` record.
const OCCLUDER_BYTES: u64 = 32;

fn dispatch_count(n: u32) -> u32 {
    n.div_ceil(WG_SIZE)
}

/// `ceil(log(sqrt(w²+h²)) / log(base_ray_count)) + 1` — the reference's
/// `radianceCascades` formula: enough cascade levels that the coarsest
/// level's ray length can reach corner-to-corner across the scene texture.
fn cascade_count_for(w: u32, h: u32, base_ray_count: f32) -> u32 {
    let angular_size = ((w * w + h * h) as f32).sqrt();
    (angular_size.ln() / base_ray_count.ln()).ceil() as u32 + 1
}

/// `ceil(log2(max(w,h))) + 1` — the reference's jump-flood pass count
/// (enough halving-offset passes for a seed to propagate corner-to-corner).
fn jfa_passes_for(w: u32, h: u32) -> u32 {
    (w.max(h) as f32).log2().ceil() as u32 + 1
}

/// The scene texture of an `output` of this size at `share` of it on each side:
/// at least one texel and never larger than the output.
pub fn scene_size_for(output: [u32; 2], share: f32) -> (u32, u32) {
    let share = if share.is_finite() {
        share.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let side = |size: u32| ((size as f32 * share).round() as u32).clamp(1, size.max(1));
    (side(output[0]), side(output[1]))
}

/// Tunables for [`RadianceCascades2DPass::new`]. The scene/cascade
/// resolution is deliberately much lower than the game's render
/// resolution — global illumination reads as soft, low-frequency light
/// even at a fraction of native res, and it keeps `cascade_count` (and so
/// total compute dispatches per frame) small.
pub struct RadianceCascadesConfig {
    pub scene_width: u32,
    pub scene_height: u32,
    /// Size the scene texture as this share of the output on each side
    /// ([`scene_size_for`]) when the graph is resized; `None` keeps
    /// `scene_width` x `scene_height`.
    pub output_share: Option<f32>,
    /// Rays-per-probe growth factor between cascade levels (`4.0` matches
    /// the reference's default and is what the merge math is tuned for —
    /// changing it changes `spacing_base = sqrt(base_ray_count)` too).
    pub base_ray_count: f32,
    /// Texel spacing between cascade-0 probes. `1.0` (a probe per texel)
    /// matches the reference's default.
    pub base_pixels_between_probes: f32,
    pub max_emitters: u32,
    /// Most occluder shapes read from scene rows (`SceneRows`).
    pub max_occluders: u32,
}

impl Default for RadianceCascadesConfig {
    fn default() -> Self {
        Self {
            scene_width: 320,
            scene_height: 180,
            output_share: None,
            base_ray_count: 4.0,
            base_pixels_between_probes: 1.0,
            max_emitters: 64,
            max_occluders: 64,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SceneUniforms {
    view_center: [f32; 2],
    view_half_extent: [f32; 2],
    occupancy_dims: [u32; 2],
    occupancy_cell_size: f32,
    emitter_count: u32,
    occupancy_origin: [f32; 2],
    scene_size: [f32; 2],
    occluder_count: u32,
    /// The light layer this solve is for, as its bit.
    layer_bit: u32,
    _pad: [u32; 2],
}

/// Scene rows a host publishes for the passes to read instead of caller-owned
/// buffers: emitters (`Emitter` records) and occluder shapes (`Occluder`
/// records), both 32 bytes a row, an unused row all zero.
#[derive(Clone, Copy)]
pub struct SceneRows {
    pub emitters: BufferContract<[u32; 8]>,
    pub occluders: BufferContract<[u32; 8]>,
    /// The level's lighting environments, which also keep the pass running in
    /// a scene with no light (`RadianceCascadesCompositePass`).
    pub environment: BufferContract<[u32; 8]>,
}

/// The view a host sets on cascades a graph owns.
#[derive(Clone, Default)]
pub struct CascadeViewControl(Arc<Mutex<Option<([f32; 2], [f32; 2])>>>);

impl CascadeViewControl {
    /// [`RadianceCascades2DPass::set_view`], from outside the graph.
    pub fn set_view(&self, center: [f32; 2], half_extent: [f32; 2]) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some((center, half_extent));
    }

    fn take(&self) -> Option<([f32; 2], [f32; 2])> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

/// The cascades' ports.
#[derive(Clone, Copy)]
pub struct CascadePorts {
    emitters: Option<Port<Buffer>>,
    occluders: Option<Port<Buffer>>,
    radiance: Port<Value<Radiance>>,
}

impl CascadePorts {
    /// With `rows`, the emitters and occluder shapes are read from them.
    pub fn declare(io: &mut Io, rows: Option<SceneRows>) -> Self {
        Self {
            emitters: rows.map(|rows| io.scene(rows.emitters)),
            occluders: rows.map(|rows| io.scene(rows.occluders)),
            radiance: io.publish("cascade_radiance", RADIANCE),
        }
    }
}

/// The composite's ports.
#[derive(Clone, Copy)]
pub struct CompositePorts {
    radiance: Opt<Value<Radiance>>,
    /// Only a frame with unlit or layered draws has it.
    mask: Opt<Texture>,
    environment: Option<Port<Buffer>>,
}

impl CompositePorts {
    pub fn declare(io: &mut Io, environment: Option<BufferContract<[u32; 8]>>) -> Self {
        Self {
            radiance: io.maybe("cascade_radiance", RADIANCE),
            mask: io.maybe("lit_mask", LIT_MASK),
            environment: environment.map(|rows| io.scene(rows)),
        }
    }
}

fn declare<P>(build: impl FnOnce(&mut Io) -> P) -> (Vec<PortDecl>, P) {
    let mut io = Io::default();
    let ports = build(&mut io);
    (io.into_ports(), ports)
}

/// Scene rows that say which light layers need a solve of their own
/// (`helio_frame_api::canvas`): while something on the canvas is on layer 1 or
/// 2 (`users`), and some light leaves that layer or layer 0 dark
/// (`excluders`). Any other layer has layer 0's lights and shares its solve.
#[derive(Clone, Copy)]
pub struct LayerRows {
    pub users: [BufferContract<u32>; 2],
    pub excluders: [BufferContract<u32>; 3],
}

/// The layers to solve (bit per layer, bit 0 always): see [`LayerRows`].
pub fn solved_layers(used: [bool; 2], excluders: [bool; 3]) -> u32 {
    let mut layers = 1;
    for layer in 1..LIGHT_LAYERS {
        if used[layer - 1] && (excluders[layer] || excluders[0]) {
            layers |= 1 << layer;
        }
    }
    layers
}

/// The scene rows' buffers this pass has bound, by handle epoch.
#[derive(Default)]
struct BoundRows {
    emitters: Option<u64>,
    occluders: Option<u64>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DimsUniform {
    dims: [f32; 2],
    _pad0: f32,
    _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct JfaUniform {
    offset: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CascadeUniforms {
    cascade_index: f32,
    cascade_count: f32,
    base_ray_count: f32,
    base_pixels_between_probes: f32,
    cascade_interval: f32,
    ray_interval: f32,
    _pad2: f32,
    is_top_cascade: f32,
    scene_size: [f32; 2],
    _pad0: f32,
    _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeUniforms {
    ambient: [f32; 3],
    exposure: f32,
}

fn create_storage_texture(device: &wgpu::Device, label: &str, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry_vis(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_read_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_tex_write_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampled_tex_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// Compute-only: scene build → jump-flood distance field → cascade levels.
/// See the module doc comment for the full pipeline and how it pairs with
/// [`RadianceCascadesCompositePass`].
pub struct RadianceCascades2DPass {
    decls: Vec<PortDecl>,
    io: CascadePorts,
    control: CascadeViewControl,
    base_ray_count: f32,
    base_pixels_between_probes: f32,
    output_share: Option<f32>,
    layouts: Layouts,
    /// The size-dependent textures and the bind groups over them.
    targets: Targets,
    occupancy_dims: (u32, u32),
    occupancy_cell_size: f32,
    occupancy_origin: [f32; 2],

    view_center: [f32; 2],
    view_half_extent: [f32; 2],
    emitter_count: u32,
    dirty: bool,

    /// One per light layer: the same uniforms, each naming its layer.
    scene_uniform_bufs: [wgpu::Buffer; LIGHT_LAYERS],
    scene_pipeline: wgpu::ComputePipeline,
    /// One per solve of `targets`, in order.
    scene_bind_groups: Vec<wgpu::BindGroup>,
    surface_pipeline: wgpu::ComputePipeline,
    /// One per solve of `targets`, in order.
    surface_bind_groups: Vec<wgpu::BindGroup>,
    /// The scene rows' buffers, once published.
    row_emitters: Option<wgpu::Buffer>,
    row_occluders: Option<wgpu::Buffer>,
    layer_rows: Option<LayerRows>,
    /// The layers the scene wants solved (`is_member`).
    wanted_layers: u32,
    occupancy_buf: Arc<wgpu::Buffer>,
    emitters_buf: Arc<wgpu::Buffer>,
    occluders_buf: Arc<wgpu::Buffer>,
    max_emitters: u32,
    max_occluders: u32,
    occluder_count: u32,
    /// Read the scene's rows instead of the buffers above (`with_rows`).
    rows: Option<SceneRows>,
    bound: BoundRows,
    /// Follow the frame's orthographic camera (`follow_frame_view`).
    follows_view: bool,

    seed_pipeline: wgpu::ComputePipeline,
    step_pipeline: wgpu::ComputePipeline,
    dist_pipeline: wgpu::ComputePipeline,
    cascade_pipeline: wgpu::ComputePipeline,
}

/// The bind layouts the targets are bound with.
struct Layouts {
    scene: wgpu::BindGroupLayout,
    surface: wgpu::BindGroupLayout,
    seed: wgpu::BindGroupLayout,
    step: wgpu::BindGroupLayout,
    dist: wgpu::BindGroupLayout,
    cascade: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

/// The scene-sized textures and bind groups over them: replaced as one on a
/// resize, which frees the old ones.
struct Targets {
    scene_w: u32,
    scene_h: u32,
    cascade_count: u32,
    /// The light layers solved (bit per layer; bit 0 always).
    layers: u32,
    seed_bind_group: wgpu::BindGroup,
    jfa_step_bind_groups: Vec<wgpu::BindGroup>,
    dist_bind_group: wgpu::BindGroup,
    /// The distance field, which every layer shares.
    dist_view: wgpu::TextureView,
    /// One per solved layer, lowest first: layer 0's always.
    solves: Vec<Solve>,
}

/// The textures of one light layer's solve. The distance field is shared:
/// occluders are the same for every layer.
struct Solve {
    layer: u32,
    scene_view: wgpu::TextureView,
    /// The direct light in front of the occluder surfaces.
    surface_view: wgpu::TextureView,
    /// Indexed by cascade level (0 = finest); dispatched in reverse order.
    cascade_bind_groups: Vec<wgpu::BindGroup>,
    radiance_view: wgpu::TextureView,
}

impl Targets {
    /// Each layer's finished radiance: a layer without a solve of its own has
    /// layer 0's lights.
    fn radiance(&self) -> [wgpu::TextureView; LIGHT_LAYERS] {
        std::array::from_fn(|layer| {
            self.solves
                .iter()
                .find(|solve| solve.layer == layer as u32)
                .unwrap_or(&self.solves[0])
                .radiance_view
                .clone()
        })
    }
}

impl Targets {
    fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        scene_w: u32,
        scene_h: u32,
        base_ray_count: f32,
        base_pixels_between_probes: f32,
        layers: u32,
    ) -> Self {
        let cascade_count = cascade_count_for(scene_w, scene_h, base_ray_count);
        let jfa_passes = jfa_passes_for(scene_w, scene_h);
        log::info!(
            "[helio-pass-radiance-cascades-2d] {scene_w}x{scene_h} scene, {cascade_count} cascades, {jfa_passes} JFA passes, light layers {layers:#05b}"
        );
        let view = |label| {
            create_storage_texture(device, label, scene_w, scene_h)
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        // Layer 0 is always solved; its scene seeds the distance field.
        let solved: Vec<u32> = (0..LIGHT_LAYERS as u32)
            .filter(|layer| *layer == 0 || layers & (1 << layer) != 0)
            .collect();
        let scene_views: Vec<_> = solved.iter().map(|_| view("RC Scene")).collect();
        let jfa_a_view = view("RC JFA A");
        let jfa_b_view = view("RC JFA B");
        let dist_view = view("RC Distance");
        // The merge ping-pongs between a solve's own result texture and one
        // scratch texture the solves share (they run one after another).
        let scratch_view = view("RC Cascade Scratch");
        let dummy_last_view = create_storage_texture(device, "RC Cascade Dummy (top level)", 1, 1)
            .create_view(&wgpu::TextureViewDescriptor::default());
        let uniform = |label, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let dims = uniform(
            "RC Dims Uniform",
            bytemuck::bytes_of(&DimsUniform {
                dims: [scene_w as f32, scene_h as f32],
                _pad0: 0.0,
                _pad1: 0.0,
            }),
        );
        // Seed always writes into JFA texture A.
        let seed_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RC JFA Seed BG"),
            layout: &layouts.seed,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dims.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&jfa_a_view),
                },
            ],
        });

        // Seed wrote A; step 0 reads A writes B, step 1 reads B writes A, ...
        let jfa_step_bind_groups = (0..jfa_passes)
            .map(|i| {
                let offset = 2f32.powi(jfa_passes as i32 - i as i32 - 1);
                let pass = uniform(
                    "RC JFA Pass Uniform",
                    bytemuck::bytes_of(&JfaUniform {
                        offset,
                        _pad0: 0.0,
                        _pad1: 0.0,
                        _pad2: 0.0,
                    }),
                );
                let (input_view, output_view) = if i % 2 == 0 {
                    (&jfa_a_view, &jfa_b_view)
                } else {
                    (&jfa_b_view, &jfa_a_view)
                };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("RC JFA Step BG"),
                    layout: &layouts.step,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: dims.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: pass.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(input_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(output_view),
                        },
                    ],
                })
            })
            .collect();
        // After `jfa_passes` alternating writes starting from "seed wrote A,
        // pass 0 writes B", the final write lands in B if `jfa_passes` is
        // odd, A if even.
        let jfa_final_view = if jfa_passes.is_multiple_of(2) {
            &jfa_a_view
        } else {
            &jfa_b_view
        };
        let dist_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RC Distance BG"),
            layout: &layouts.dist,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dims.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(jfa_final_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&dist_view),
                },
            ],
        });

        // Dispatched i = cascade_count-1 downto 0; k = that loop's 0-based
        // iteration count. Output ping-pongs A/B by k's parity; `last_tex`
        // (the next-coarser level, i.e. the PREVIOUS iteration's output) is
        // therefore always the *other* texture from this iteration's own
        // output, except the very first iteration (the top cascade), which
        // has no coarser level to merge and reads an unused 1x1 dummy.
        let level_uniforms: Vec<_> = (0..cascade_count)
            .map(|i| {
                uniform(
                    "RC Cascade Pass Uniform",
                    bytemuck::bytes_of(&CascadeUniforms {
                        cascade_index: i as f32,
                        cascade_count: cascade_count as f32,
                        base_ray_count,
                        base_pixels_between_probes,
                        cascade_interval: 1.0,
                        ray_interval: 1.0,
                        _pad2: 0.0,
                        is_top_cascade: if i == cascade_count - 1 { 1.0 } else { 0.0 },
                        scene_size: [scene_w as f32, scene_h as f32],
                        _pad0: 0.0,
                        _pad1: 0.0,
                    }),
                )
            })
            .collect();
        // The final iteration is k = cascade_count-1 (i = 0); its parity says
        // which of the two textures holds the finished cascade-0 result, which
        // is the one the solve owns.
        let ends_in_a = (cascade_count - 1).is_multiple_of(2);

        let solves = solved
            .into_iter()
            .zip(scene_views)
            .map(|(layer, scene_view)| {
                let result_view = view("RC Cascade Result");
                let surface_view = view("RC Surface Light");
                let (a_view, b_view) = if ends_in_a {
                    (&result_view, &scratch_view)
                } else {
                    (&scratch_view, &result_view)
                };
                let cascade_bind_groups = (0..cascade_count)
                    .map(|i| {
                        let k = cascade_count - 1 - i;
                        let out_is_a = k.is_multiple_of(2);
                        let out_view = if out_is_a { a_view } else { b_view };
                        let last_view = if i == cascade_count - 1 {
                            &dummy_last_view
                        } else if out_is_a {
                            b_view
                        } else {
                            a_view
                        };
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("RC Cascade BG"),
                            layout: &layouts.cascade,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: level_uniforms[i as usize].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(&scene_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::TextureView(&dist_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::TextureView(last_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: wgpu::BindingResource::Sampler(&layouts.sampler),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: wgpu::BindingResource::TextureView(out_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: wgpu::BindingResource::TextureView(&surface_view),
                                },
                            ],
                        })
                    })
                    .collect();
                Solve {
                    layer,
                    scene_view,
                    surface_view,
                    cascade_bind_groups,
                    radiance_view: result_view,
                }
            })
            .collect();

        Self {
            scene_w,
            scene_h,
            cascade_count,
            layers,
            seed_bind_group,
            jfa_step_bind_groups,
            dist_bind_group,
            dist_view,
            solves,
        }
    }
}

fn scene_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms: &wgpu::Buffer,
    occupancy: &wgpu::Buffer,
    emitters: &wgpu::Buffer,
    scene_view: &wgpu::TextureView,
    occluders: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("RC Scene BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: occupancy.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: emitters.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: occluders.as_entire_binding(),
            },
        ],
    })
}

fn surface_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms: &wgpu::Buffer,
    emitters: &wgpu::Buffer,
    scene_view: &wgpu::TextureView,
    dist_view: &wgpu::TextureView,
    surface_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    let texture = |binding, view| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    };
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("RC Surface BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: emitters.as_entire_binding(),
            },
            texture(5, scene_view),
            texture(6, dist_view),
            texture(7, surface_view),
        ],
    })
}

impl RadianceCascades2DPass {
    /// `occupancy_buf` is a packed bitset (one bit per grid cell, LSB-first
    /// within each `u32`) — bit set means "opaque, blocks light". Caller
    /// owns and updates it (e.g. `queue.write_buffer` when a tile is mined
    /// or placed); this pass only reads it. `emitters_buf` is an array of
    /// `{pos: vec2<f32>, radius: f32, r,g,b: f32, source: f32, excluded:
    /// u32}` records (`excluded`: the light layers left dark; 32 bytes each), sized for at least `config.max_emitters` — set the live
    /// count via [`Self::set_emitter_count`].
    pub fn new(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        config: RadianceCascadesConfig,
        occupancy_buf: Arc<wgpu::Buffer>,
        occupancy_dims: (u32, u32),
        occupancy_cell_size: f32,
        occupancy_origin: [f32; 2],
        emitters_buf: Arc<wgpu::Buffer>,
    ) -> Self {
        let scene_w = config.scene_width.max(1);
        let scene_h = config.scene_height.max(1);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("RC Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // ── Scene build ───────────────────────────────────────────────────
        let scene_shader = helio_core::shader::module(
            device,
            "RC Scene Shader",
            helio_core::include_wgsl!("../shaders/rc_scene.wgsl"),
        );
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RC Scene BGL"),
            entries: &[
                uniform_entry(0),
                storage_read_entry(1),
                storage_read_entry(2),
                storage_tex_write_entry(3),
                storage_read_entry(4),
            ],
        });
        let surface_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RC Surface BGL"),
            entries: &[
                uniform_entry(0),
                storage_read_entry(2),
                sampled_tex_entry(5, wgpu::ShaderStages::COMPUTE),
                sampled_tex_entry(6, wgpu::ShaderStages::COMPUTE),
                storage_tex_write_entry(7),
            ],
        });
        let surface_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("RC Surface PL"),
            bind_group_layouts: &[Some(&surface_bgl)],
            immediate_size: 0,
        });
        let surface_pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("RC Surface Pipeline"),
                layout: Some(&surface_pl),
                module: &scene_shader,
                entry_point: Some("cs_light_surfaces"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        // No occluder shapes until a host publishes rows: one zero record.
        let occluders_buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RC Occluders (none)"),
            size: OCCLUDER_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let scene_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("RC Scene PL"),
            bind_group_layouts: &[Some(&scene_bgl)],
            immediate_size: 0,
        });
        let scene_pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("RC Scene Pipeline"),
                layout: Some(&scene_pl),
                module: &scene_shader,
                entry_point: Some("cs_build_scene"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let scene_uniform_bufs = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RC Scene Uniforms"),
                size: std::mem::size_of::<SceneUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        // ── Jump-flood seed + step ──────────────────────────────────────
        let jfa_shader = helio_core::shader::module(
            device,
            "RC JFA Shader",
            helio_core::include_wgsl!("../shaders/rc_jfa.wgsl"),
        );
        let seed_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RC JFA Seed BGL"),
            entries: &[
                uniform_entry(0),
                sampled_tex_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_tex_write_entry(2),
            ],
        });
        let seed_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("RC JFA Seed PL"),
            bind_group_layouts: &[Some(&seed_bgl)],
            immediate_size: 0,
        });
        let seed_pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("RC JFA Seed Pipeline"),
                layout: Some(&seed_pl),
                module: &jfa_shader,
                entry_point: Some("cs_jfa_seed"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let step_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RC JFA Step BGL"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                sampled_tex_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_tex_write_entry(3),
            ],
        });
        let step_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("RC JFA Step PL"),
            bind_group_layouts: &[Some(&step_bgl)],
            immediate_size: 0,
        });
        let step_pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("RC JFA Step Pipeline"),
                layout: Some(&step_pl),
                module: &jfa_shader,
                entry_point: Some("cs_jfa_step"),
                compilation_options: Default::default(),
                cache: None,
            },
        );

        // ── Distance field ──────────────────────────────────────────────
        let dist_shader = helio_core::shader::module(
            device,
            "RC Distance Shader",
            helio_core::include_wgsl!("../shaders/rc_distance.wgsl"),
        );
        let dist_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RC Distance BGL"),
            entries: &[
                uniform_entry(0),
                sampled_tex_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_tex_write_entry(2),
            ],
        });
        let dist_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("RC Distance PL"),
            bind_group_layouts: &[Some(&dist_bgl)],
            immediate_size: 0,
        });
        let dist_pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("RC Distance Pipeline"),
                layout: Some(&dist_pl),
                module: &dist_shader,
                entry_point: Some("cs_distance_field"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        // ── Cascades ────────────────────────────────────────────────────
        let cascade_shader = helio_core::shader::module(
            device,
            "RC Cascade Shader",
            helio_core::include_wgsl!("../shaders/rc_cascade.wgsl"),
        );
        let cascade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RC Cascade BGL"),
            entries: &[
                uniform_entry(0),
                sampled_tex_entry(1, wgpu::ShaderStages::COMPUTE),
                sampled_tex_entry(2, wgpu::ShaderStages::COMPUTE),
                sampled_tex_entry(3, wgpu::ShaderStages::COMPUTE),
                sampler_entry(4, wgpu::ShaderStages::COMPUTE),
                storage_tex_write_entry(5),
                sampled_tex_entry(6, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let cascade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("RC Cascade PL"),
            bind_group_layouts: &[Some(&cascade_bgl)],
            immediate_size: 0,
        });
        let cascade_pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("RC Cascade Pipeline"),
                layout: Some(&cascade_pl),
                module: &cascade_shader,
                entry_point: Some("cs_cascade"),
                compilation_options: Default::default(),
                cache: None,
            },
        );

        let layouts = Layouts {
            scene: scene_bgl,
            surface: surface_bgl,
            seed: seed_bgl,
            step: step_bgl,
            dist: dist_bgl,
            cascade: cascade_bgl,
            sampler,
        };
        let targets = Targets::new(
            device,
            &layouts,
            scene_w,
            scene_h,
            config.base_ray_count,
            config.base_pixels_between_probes,
            1,
        );
        let (decls, io) = declare(|io| CascadePorts::declare(io, None));
        let mut pass = Self {
            decls,
            io,
            control: CascadeViewControl::default(),
            base_ray_count: config.base_ray_count,
            base_pixels_between_probes: config.base_pixels_between_probes,
            output_share: config.output_share,
            layouts,
            targets,
            occupancy_dims,
            occupancy_cell_size,
            occupancy_origin,
            view_center: [0.0, 0.0],
            view_half_extent: [scene_w as f32 * 0.5, scene_h as f32 * 0.5],
            emitter_count: 0,
            dirty: true,
            scene_uniform_bufs,
            scene_pipeline,
            scene_bind_groups: Vec::new(),
            surface_pipeline,
            surface_bind_groups: Vec::new(),
            row_emitters: None,
            row_occluders: None,
            layer_rows: None,
            wanted_layers: 1,
            occupancy_buf,
            emitters_buf,
            occluders_buf,
            max_emitters: config.max_emitters,
            max_occluders: config.max_occluders,
            occluder_count: 0,
            rows: None,
            bound: BoundRows::default(),
            follows_view: false,
            seed_pipeline,
            step_pipeline,
            dist_pipeline,
            cascade_pipeline,
        };
        pass.bind_scenes(device);
        pass
    }

    /// Bind each solve's scene build and surface lighting over the scene rows' buffers, or the
    /// caller's while no rows are published.
    fn bind_scenes(&mut self, device: &wgpu::Device) {
        self.scene_bind_groups = self
            .targets
            .solves
            .iter()
            .map(|solve| {
                scene_bind_group(
                    device,
                    &self.layouts.scene,
                    &self.scene_uniform_bufs[solve.layer as usize],
                    &self.occupancy_buf,
                    self.row_emitters.as_ref().unwrap_or(&self.emitters_buf),
                    &solve.scene_view,
                    self.row_occluders.as_ref().unwrap_or(&self.occluders_buf),
                )
            })
            .collect();
        self.surface_bind_groups = self
            .targets
            .solves
            .iter()
            .map(|solve| {
                surface_bind_group(
                    device,
                    &self.layouts.surface,
                    &self.scene_uniform_bufs[solve.layer as usize],
                    self.row_emitters.as_ref().unwrap_or(&self.emitters_buf),
                    &solve.scene_view,
                    &self.targets.dist_view,
                    &solve.surface_view,
                )
            })
            .collect();
    }

    /// Replace the scene-sized textures and everything bound over them.
    fn rebuild(&mut self, device: &wgpu::Device, scene_w: u32, scene_h: u32, layers: u32) {
        self.targets = Targets::new(
            device,
            &self.layouts,
            scene_w,
            scene_h,
            self.base_ray_count,
            self.base_pixels_between_probes,
            layers,
        );
        // Back to the caller's buffers: `prepare` binds the scene rows again.
        self.row_emitters = None;
        self.row_occluders = None;
        self.bound = BoundRows::default();
        self.bind_scenes(device);
        self.dirty = true;
    }

    /// World-space region the scene texture covers this frame — pass the
    /// same view the paired sprite/cull passes use, so lighting and what's
    /// on screen agree.
    pub fn set_view(&mut self, center: [f32; 2], half_extent: [f32; 2]) {
        self.view_center = center;
        self.view_half_extent = half_extent;
        self.dirty = true;
    }

    /// The handle that moves the view once a graph owns this pass.
    pub fn view_control(&self) -> CascadeViewControl {
        self.control.clone()
    }

    /// Read emitters and occluder shapes from the scene's rows (a host's
    /// SceneDB mirror) instead of caller-owned buffers: the buffers are looked
    /// up each frame, so a growing table is followed. A row with no radius or
    /// no size is unused. The pass is a member of a frame only while the
    /// emitter rows are live (`is_member`).
    pub fn with_rows(mut self, rows: SceneRows) -> Self {
        self.rows = Some(rows);
        (self.decls, self.io) = declare(|io| CascadePorts::declare(io, Some(rows)));
        self
    }

    /// Solve a light layer on its own while its lights can differ from layer
    /// 0's ([`LayerRows`]). Without it every sprite is lit by layer 0's lights.
    pub fn with_light_layers(mut self, rows: LayerRows) -> Self {
        self.layer_rows = Some(rows);
        self
    }

    /// Cover the region the frame's orthographic camera shows, every frame.
    pub fn follow_frame_view(mut self) -> Self {
        self.follows_view = true;
        self
    }

    /// How many of the caller's `emitters_buf` records are live this frame.
    pub fn set_emitter_count(&mut self, count: u32) {
        self.emitter_count = count;
        self.dirty = true;
    }

    /// The finished cascade-0 radiance texture, for
    /// [`RadianceCascadesCompositePass::new`]: layer 0's.
    pub fn radiance_view(&self) -> &wgpu::TextureView {
        &self.targets.solves[0].radiance_view
    }

    /// The scene texture's size.
    pub fn scene_size(&self) -> (u32, u32) {
        (self.targets.scene_w, self.targets.scene_h)
    }
}

impl RenderPass for RadianceCascades2DPass {
    fn name(&self) -> &'static str {
        "RadianceCascades2D"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    /// With scene rows, a member while some emitter or environment row is
    /// live: a level with neither is not darkened.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        if let Some(rows) = self.layer_rows {
            // All read every frame, so the liveness answers stay current.
            let used = rows.users.map(|rows| scene.holds_rows(rows.name()));
            let excluders = rows.excluders.map(|rows| scene.holds_rows(rows.name()));
            self.wanted_layers = solved_layers(used, excluders);
        }
        match self.rows {
            Some(rows) => {
                // Both are read every frame, so both liveness answers stay
                // current.
                let lit = scene.holds_rows(rows.emitters.name());
                let moody = scene.holds_rows(rows.environment.name());
                lit || moody
            }
            None => true,
        }
    }

    fn on_resize(&mut self, device: &wgpu::Device, size: helio_core::RenderSize) {
        let Some(share) = self.output_share else {
            return;
        };
        let (scene_w, scene_h) = scene_size_for(size.output, share);
        if (scene_w, scene_h) == (self.targets.scene_w, self.targets.scene_h) {
            return;
        }
        self.rebuild(device, scene_w, scene_h, self.targets.layers);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<()> {
        if let Some((center, half)) = self.control.take() {
            self.set_view(center, half);
        }
        if self.wanted_layers != self.targets.layers {
            let (w, h) = (self.targets.scene_w, self.targets.scene_h);
            self.rebuild(ctx.device, w, h, self.wanted_layers);
        }
        if self.follows_view {
            let (center, half) = ctx.camera_data.orthographic_xy_rect();
            if self.view_center != center || self.view_half_extent != half {
                self.view_center = center;
                self.view_half_extent = half;
                self.dirty = true;
            }
        }
        if let (Some(emitter_port), Some(occluder_port)) = (self.io.emitters, self.io.occluders) {
            let emitters = ctx.rows(emitter_port);
            let occluders = ctx.rows(occluder_port);
            let (emitters, occluders) = (emitters.as_ref(), occluders.as_ref());
            let epochs = (emitters.map(|h| h.epoch), occluders.map(|h| h.epoch));
            if epochs != (self.bound.emitters, self.bound.occluders) {
                self.bound = BoundRows {
                    emitters: epochs.0,
                    occluders: epochs.1,
                };
                let count = |handle: Option<&_>, cap: u32| {
                    handle.map_or(0, |h: &helio_core::BufferHandle| {
                        ((h.buffer.size() / OCCLUDER_BYTES) as u32).min(cap)
                    })
                };
                self.emitter_count = count(emitters, self.max_emitters);
                self.occluder_count = count(occluders, self.max_occluders);
                self.row_emitters = emitters.map(|h| h.buffer.clone());
                self.row_occluders = occluders.map(|h| h.buffer.clone());
                self.bind_scenes(ctx.device);
                self.dirty = true;
            }
        }
        if self.dirty {
            self.dirty = false;
            let u = SceneUniforms {
                view_center: self.view_center,
                view_half_extent: self.view_half_extent,
                occupancy_dims: [self.occupancy_dims.0, self.occupancy_dims.1],
                occupancy_cell_size: self.occupancy_cell_size,
                emitter_count: self.emitter_count,
                occupancy_origin: self.occupancy_origin,
                scene_size: [self.targets.scene_w as f32, self.targets.scene_h as f32],
                occluder_count: self.occluder_count,
                layer_bit: 1,
                _pad: [0; 2],
            };
            for (layer, buffer) in self.scene_uniform_bufs.iter().enumerate() {
                let u = SceneUniforms {
                    layer_bit: 1 << layer,
                    ..u
                };
                ctx.write_buffer(buffer, 0, bytemuck::bytes_of(&u));
            }
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let mut encoder = ctx.graphics_cmds();
        let wg_x = dispatch_count(self.targets.scene_w);
        let wg_y = dispatch_count(self.targets.scene_h);

        for bind_group in &self.scene_bind_groups {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("RC Scene Build"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.scene_pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("RC JFA Seed"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.seed_pipeline);
            pass.set_bind_group(0, &self.targets.seed_bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        for bg in &self.targets.jfa_step_bind_groups {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("RC JFA Step"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.step_pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("RC Distance Field"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dist_pipeline);
            pass.set_bind_group(0, &self.targets.dist_bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        for bind_group in &self.surface_bind_groups {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("RC Surface Light"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.surface_pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        for solve in &self.targets.solves {
            for i in (0..self.targets.cascade_count).rev() {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("RC Cascade"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.cascade_pipeline);
                pass.set_bind_group(0, &solve.cascade_bind_groups[i as usize], &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }

        Ok(())
    }

    fn publish(&self, ports: &mut helio_core::graph::PassIo<'_>) {
        ports.publish(self.io.radiance, self.targets.radiance());
    }
}

/// Bytes of one `Environment` record (`rc_composite.wgsl`).
const ENVIRONMENT_BYTES: u64 = 32;

/// Render pass: composites [`RadianceCascades2DPass`]'s finished radiance
/// texture over whatever's already in the target via a multiply blend.
pub struct RadianceCascadesCompositePass {
    decls: Vec<PortDecl>,
    io: CompositePorts,
    pipeline: wgpu::RenderPipeline,
    bind_layout: wgpu::BindGroupLayout,
    /// Built over `radiance`, which the cascades publish.
    bind_group: Option<wgpu::BindGroup>,
    /// The same composite through the canvas lit mask, while a frame has one.
    masked_pipeline: wgpu::RenderPipeline,
    masked_layout: wgpu::BindGroupLayout,
    /// Built over the mask view it names.
    masked_bind_group: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    uniforms: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// Each light layer's radiance, as last published.
    radiance: Option<Radiance>,
    /// One zero record: no environment, the constants apply.
    no_environment: wgpu::Buffer,
    /// The environment rows bound, by handle epoch.
    bound_environment: Option<u64>,
    environment: Option<wgpu::Buffer>,
    environment_rows: Option<BufferContract<[u32; 8]>>,
    /// Draw only while these scene rows (or the environment's) are live.
    member_rows: Option<BufferContract<[u32; 8]>>,
}

impl RadianceCascadesCompositePass {
    /// Multiplies the canvas by the [`RADIANCE`] the cascades publish.
    /// `ambient` is the light floor applied everywhere (so unlit areas
    /// aren't pure black); `exposure` scales the computed radiance before
    /// it's added on top.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        ambient: [f32; 3],
        exposure: f32,
    ) -> Self {
        let shader = helio_core::shader::module(
            device,
            "RC Composite Shader",
            helio_core::include_wgsl!("../shaders/rc_composite.wgsl"),
        );
        let base_entries = [
            uniform_entry_vis(0, wgpu::ShaderStages::VERTEX),
            sampled_tex_entry(1, wgpu::ShaderStages::FRAGMENT),
            sampler_entry(2, wgpu::ShaderStages::FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RC Composite BGL"),
            entries: &base_entries,
        });
        let mut masked_entries = base_entries.to_vec();
        masked_entries.extend(
            [4, 5, 6].map(|binding| sampled_tex_entry(binding, wgpu::ShaderStages::FRAGMENT)),
        );
        let masked_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RC Composite Masked BGL"),
            entries: &masked_entries,
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RC Composite Uniforms"),
            size: std::mem::size_of::<CompositeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &uniform_buf,
            0,
            bytemuck::bytes_of(&CompositeUniforms { ambient, exposure }),
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("RC Composite Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let no_environment = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RC No Environment"),
            size: ENVIRONMENT_BYTES,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let make_pipeline = |label: &str, layout: &wgpu::BindGroupLayout, entry: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("RC Composite PL"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: surface_format,
                            // Multiply blend against the existing target contents —
                            // no framebuffer texture read needed.
                            blend: Some(wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::Dst,
                                    dst_factor: wgpu::BlendFactor::Zero,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::Zero,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let pipeline = make_pipeline("RC Composite Pipeline", &bgl, "fs_main");
        let masked_pipeline =
            make_pipeline("RC Composite Masked Pipeline", &masked_layout, "fs_masked");

        let (decls, io) = declare(|io| CompositePorts::declare(io, None));
        Self {
            decls,
            io,
            pipeline,
            bind_layout: bgl,
            bind_group: None,
            masked_pipeline,
            masked_layout,
            masked_bind_group: None,
            uniforms: uniform_buf,
            sampler,
            radiance: None,
            no_environment,
            bound_environment: None,
            environment: None,
            environment_rows: None,
            member_rows: None,
        }
    }

    /// Draw only while the scene rows named `emitters` are live, so a scene
    /// with no light is not darkened by the ambient.
    pub fn with_rows_membership(mut self, emitters: BufferContract<[u32; 8]>) -> Self {
        self.member_rows = Some(emitters);
        self
    }

    /// Take the ambient and exposure from the scene's environment rows
    /// (`rc_composite.wgsl`'s `Environment`): the highest priority in use
    /// wins, else the values given to [`Self::new`]. A live environment also
    /// keeps the pass drawing in a scene with no light.
    pub fn with_environment_rows(mut self, rows: BufferContract<[u32; 8]>) -> Self {
        self.environment_rows = Some(rows);
        (self.decls, self.io) = declare(|io| CompositePorts::declare(io, Some(rows)));
        self
    }

    fn rebind(&mut self, device: &wgpu::Device) {
        self.bind_group = self.radiance.as_ref().map(|radiance| {
            composite_bind_group(
                device,
                &self.bind_layout,
                &self.uniforms,
                &radiance[0],
                &self.sampler,
                self.environment.as_ref().unwrap_or(&self.no_environment),
            )
        });
        self.masked_bind_group = None;
    }

    /// The masked bind group over `mask`, the frame's lit mask.
    fn bind_masked(&mut self, device: &wgpu::Device, mask: &wgpu::TextureView) {
        if self
            .masked_bind_group
            .as_ref()
            .is_some_and(|(bound, _)| bound == mask)
        {
            return;
        }
        let Some(radiance) = &self.radiance else {
            return;
        };
        let textures = [(4, &radiance[1]), (5, &radiance[2]), (6, mask)];
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: self.uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&radiance[0]),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&self.sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: self
                    .environment
                    .as_ref()
                    .unwrap_or(&self.no_environment)
                    .as_entire_binding(),
            },
        ];
        entries.extend(textures.map(|(binding, view)| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        }));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RC Composite Masked BG"),
            layout: &self.masked_layout,
            entries: &entries,
        });
        self.masked_bind_group = Some((mask.clone(), group));
    }
}

fn composite_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms: &wgpu::Buffer,
    radiance: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    environment: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("RC Composite BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(radiance),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: environment.as_entire_binding(),
            },
        ],
    })
}

impl RenderPass for RadianceCascadesCompositePass {
    fn name(&self) -> &'static str {
        "RadianceCascadesComposite"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        let Some(rows) = self.member_rows else {
            return true;
        };
        let lit = scene.holds_rows(rows.name());
        let moody = self
            .environment_rows
            .is_some_and(|rows| scene.holds_rows(rows.name()));
        let member = lit || moody;
        // Logged on a change only: why a 2D world is lit or not.
        static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
        if LAST.swap(member as u8, std::sync::atomic::Ordering::Relaxed) != member as u8 {
            let present = scene
                .scene_buffers()
                .is_some_and(|buffers| buffers.get(rows.key()).is_some());
            log::info!(
                "2D lighting: emitter rows `{}` buffer present: {present}, live: {lit}, environment: {moody}",
                rows.name()
            );
        }
        member
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: ctx.target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("RC Composite Pass"),
            color_attachments: attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<()> {
        if let Some(port) = self.io.environment {
            let handle = ctx.rows(port);
            let epoch = handle.as_ref().map(|h| h.epoch);
            if epoch != self.bound_environment {
                self.bound_environment = epoch;
                self.environment = handle.map(|h| h.buffer);
                self.rebind(ctx.device);
            }
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let radiance = ctx.try_value(self.io.radiance);
        if let Some(radiance) = radiance.as_deref() {
            if self.radiance.as_ref() != Some(radiance) {
                self.radiance = Some(radiance.clone());
                self.rebind(ctx.device);
            }
        }
        if radiance.is_none() {
            return Ok(());
        }
        let mask = ctx.try_view(self.io.mask);
        if let Some(mask) = &mask {
            self.bind_masked(ctx.device, mask);
        }
        let masked = mask.as_ref().and(self.masked_bind_group.as_ref());
        let Some(mut rp) = ctx.render_cmds() else {
            return Ok(());
        };
        match masked {
            Some((_, group)) => {
                rp.set_pipeline(&self.masked_pipeline);
                rp.set_bind_group(0, group, &[]);
            }
            None => {
                let Some(group) = &self.bind_group else {
                    return Ok(());
                };
                rp.set_pipeline(&self.pipeline);
                rp.set_bind_group(0, group, &[]);
            }
        }
        rp.draw(0..3, 0..1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scene_texture_is_a_share_of_the_output_and_never_larger() {
        assert_eq!(scene_size_for([1920, 1080], 0.25), (480, 270));
        assert_eq!(scene_size_for([1920, 1080], 0.5), (960, 540));
        assert_eq!(scene_size_for([1920, 1080], 1.0), (1920, 1080));
        assert_eq!(scene_size_for([1920, 1080], 4.0), (1920, 1080));
        assert_eq!(scene_size_for([3, 1], 0.125), (1, 1));
        assert_eq!(scene_size_for([0, 0], 0.25), (1, 1));
    }
}
