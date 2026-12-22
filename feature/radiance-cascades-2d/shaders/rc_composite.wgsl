// Composites the final (cascade-0) radiance texture over whatever the
// preceding passes already drew, via a multiply blend (`src * dst`, no
// framebuffer read needed — `BlendFactor::Dst, BlendFactor::Zero`): an
// `ambient` floor plus the computed radiance darkens unlit areas and warms
// up anything near an emitter, without touching alpha or needing a second
// scene-color copy.

struct CompositeUniforms {
    ambient: vec3<f32>,
    exposure: f32,
}

// A level's own lighting, from the scene's environment rows (32 bytes). A row
// with `on` 0 is unused.
struct Environment {
    on: u32,
    priority: i32,
    ambient_r: f32,
    ambient_g: f32,
    ambient_b: f32,
    exposure: f32,
    _pad0: f32,
    _pad1: f32,
}

@group(0) @binding(0) var<uniform> cu: CompositeUniforms;
@group(0) @binding(1) var radiance_tex: texture_2d<f32>;
@group(0) @binding(2) var radiance_sampler: sampler;
@group(0) @binding(3) var<storage, read> environments: array<Environment>;
// Bound by `fs_masked` only: the radiance of light layers 1 and 2 (layer 0's
// is `radiance_tex`) and the canvas lit mask (`helio_frame_api::canvas`: R
// the unlit share of the pixel, G layer 1's, B layer 2's, the rest layer 0's).
@group(0) @binding(4) var radiance_layer1: texture_2d<f32>;
@group(0) @binding(5) var radiance_layer2: texture_2d<f32>;
@group(0) @binding(6) var lit_mask: texture_2d<f32>;

// The ambient (`xyz`) and exposure (`w`) that apply: the environment in use
// with the highest priority (the first on a tie), else the constants.
fn lighting() -> vec4<f32> {
    var chosen = vec4<f32>(cu.ambient, cu.exposure);
    var found = false;
    var best = 0;
    for (var i = 0u; i < arrayLength(&environments); i = i + 1u) {
        let e = environments[i];
        if (e.on != 0u && (!found || e.priority > best)) {
            found = true;
            best = e.priority;
            chosen = vec4<f32>(e.ambient_r, e.ambient_g, e.ambient_b, e.exposure);
        }
    }
    return chosen;
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) lighting: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    // Oversized fullscreen triangle from the vertex index alone (no vertex
    // buffer) — one vertex on each far side of clip space so the triangle's
    // hull covers the *entire* viewport after clipping, not just the unit
    // square inscribed between three on-screen corners.
    let u = f32((idx << 1u) & 2u);
    let v = f32(idx & 2u);
    var out: VsOut;
    out.uv = vec2<f32>(u, v);
    out.lighting = lighting();
    out.clip_pos = vec4<f32>(u * 2.0 - 1.0, 1.0 - v * 2.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let radiance = textureSample(radiance_tex, radiance_sampler, in.uv).rgb;
    let lit = in.lighting.xyz + radiance * in.lighting.w;
    return vec4<f32>(lit, 1.0);
}

// With a lit mask: each share of the pixel is multiplied by its own layer's
// light, the unlit share by 1.
@fragment
fn fs_masked(in: VsOut) -> @location(0) vec4<f32> {
    let mask = textureSample(lit_mask, radiance_sampler, in.uv);
    let unlit = mask.r;
    let layer1 = mask.g;
    let layer2 = mask.b;
    let layer0 = max(1.0 - unlit - layer1 - layer2, 0.0);
    let radiance = textureSample(radiance_tex, radiance_sampler, in.uv).rgb * layer0
        + textureSample(radiance_layer1, radiance_sampler, in.uv).rgb * layer1
        + textureSample(radiance_layer2, radiance_sampler, in.uv).rgb * layer2;
    let lit = in.lighting.xyz * (layer0 + layer1 + layer2) + radiance * in.lighting.w;
    return vec4<f32>(vec3<f32>(unlit) + lit, 1.0);
}
