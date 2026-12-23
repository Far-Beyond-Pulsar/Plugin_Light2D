// Builds the two textures radiance cascades reads everything else from.
//
// `cs_build_scene` writes the "scene" texture: RGB = emissive radiance (the
// glowing discs of the lights), A = occluder mask (1 = opaque, blocks/absorbs
// light; 0 = empty space light passes through). Mirrors the reference's
// `drawPassTexture` (straight-alpha scene canvas), except this one is
// synthesized from a caller-owned occupancy grid + emitter list instead of
// being painted by hand.
//
// `cs_light_surfaces` runs once the distance field exists and writes the
// "surface" texture: the direct light (`radius` falloff) an occluder's surface
// receives and so re-emits. A ray that hits an occluder reads it just in front
// of the surface, so only the side a light reaches shines: an occluder never
// glows on the side it shadows.

struct SceneUniforms {
    view_center: vec2<f32>,
    view_half_extent: vec2<f32>,
    occupancy_dims: vec2<u32>,
    occupancy_cell_size: f32,
    emitter_count: u32,
    occupancy_origin: vec2<f32>,
    scene_size: vec2<f32>,
    occluder_count: u32,
    // The light layer this solve is for, as its bit.
    layer_bit: u32,
}

// A shape that blocks light, from the scene's occluder rows (32 bytes): the
// centre, the half size (a disc's radius in x), the turn in radians and the
// kind (0 box, 1 disc). A row with no size is unused.
struct Occluder {
    pos: vec2<f32>,
    half: vec2<f32>,
    angle: f32,
    kind: u32,
    _pad0: f32,
    _pad1: f32,
}

struct Emitter {
    pos: vec2<f32>,
    radius: f32,
    r: f32,
    g: f32,
    b: f32,
    // Radius of the glowing disc; 0 for none.
    source: f32,
    // The bits of the light layers this light leaves dark.
    excluded: u32,
}

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var<storage, read> occupancy: array<u32>;
@group(0) @binding(2) var<storage, read> emitters: array<Emitter>;
@group(0) @binding(3) var scene_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read> occluders: array<Occluder>;

@compute @workgroup_size(8, 8)
fn cs_build_scene(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (f32(gid.x) >= u.scene_size.x || f32(gid.y) >= u.scene_size.y) {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + 0.5) / u.scene_size;
    // Y-up world space, V-down texture space.
    let world = u.view_center + (uv * 2.0 - 1.0) * u.view_half_extent * vec2<f32>(1.0, -1.0);

    var occluded = 0.0;
    let cellf = floor((world - u.occupancy_origin) / u.occupancy_cell_size);
    if (cellf.x >= 0.0 && cellf.y >= 0.0) {
        let cell = vec2<u32>(cellf);
        if (cell.x < u.occupancy_dims.x && cell.y < u.occupancy_dims.y) {
            let idx = cell.y * u.occupancy_dims.x + cell.x;
            let word = occupancy[idx / 32u];
            occluded = f32((word >> (idx % 32u)) & 1u);
        }
    }

    for (var i = 0u; i < u.occluder_count; i = i + 1u) {
        let o = occluders[i];
        if (o.half.x <= 0.0) {
            continue;
        }
        let c = cos(o.angle);
        let s = sin(o.angle);
        let d = world - o.pos;
        // Into the shape's own axes.
        let local = vec2<f32>(d.x * c + d.y * s, -d.x * s + d.y * c);
        var inside = false;
        if (o.kind == 1u) {
            inside = dot(local, local) <= o.half.x * o.half.x;
        } else {
            inside = abs(local.x) <= o.half.x && abs(local.y) <= o.half.y;
        }
        if (inside) {
            occluded = 1.0;
        }
    }

    // A disc smaller than a texel would flicker in and out of the field.
    let texel = 2.0 * u.view_half_extent.x / u.scene_size.x;
    var rgb = vec3<f32>(0.0);
    for (var i = 0u; i < u.emitter_count; i = i + 1u) {
        let e = emitters[i];
        let d = distance(world, e.pos);
        // A light that leaves this solve's layer dark still has its disc in the
        // scene, so the shadows of the other lights are the same on every
        // layer; it just gives no light.
        let shines = (e.excluded & u.layer_bit) == 0u;
        // Inside a light's disc the texel is the source itself: it emits the
        // light's colour and occludes, so rays hit it and see it, and it
        // casts shadows of other light's glow like any shape.
        if (e.source > 0.0 && d <= max(e.source, texel * 0.75)) {
            occluded = 1.0;
            if (shines) {
                rgb += vec3<f32>(e.r, e.g, e.b);
            }
            continue;
        }
    }

    textureStore(scene_tex, vec2<i32>(gid.xy), vec4<f32>(rgb, occluded));
}

// Occupancy of the finished scene, the distance field (UV units) and the
// surface light: RGB as above, A = 1 for empty texels, 0 inside an occluder.
@group(0) @binding(5) var scene_in: texture_2d<f32>;
@group(0) @binding(6) var dist_in: texture_2d<f32>;
@group(0) @binding(7) var surface_tex: texture_storage_2d<rgba16float, write>;

// Empty texels farther than this from every occluder are never read.
const SURFACE_SHELL_TEXELS: f32 = 5.0;

// Whether light from `light` reaches `from` (both in scene texels): the line
// between them may run into an occluder, but not out of one again. A light
// inside an occluder (a torch block, its own disc) thereby lights from it,
// while any occluder in between casts its shadow.
fn reaches(from_texel: vec2<f32>, light: vec2<f32>) -> bool {
    let to_light = light - from_texel;
    let length_texels = length(to_light);
    if (length_texels <= 0.0) {
        return true;
    }
    let dir = to_light / length_texels;
    // The field's UV distance times the smaller side never exceeds the
    // distance in texels, so it is a safe step.
    let scale = min(u.scene_size.x, u.scene_size.y);
    var inside = false;
    var t = 0.0;
    for (var i = 0; i < 512; i = i + 1) {
        if (t >= length_texels) {
            break;
        }
        let p = from_texel + dir * t;
        if (p.x < 0.0 || p.y < 0.0 || p.x >= u.scene_size.x || p.y >= u.scene_size.y) {
            break;
        }
        let texel = vec2<i32>(p);
        if (textureLoad(scene_in, texel, 0).a > 0.0) {
            inside = true;
            t += 0.5;
        } else {
            if (inside) {
                return false;
            }
            t += max(textureLoad(dist_in, texel, 0).r * scale - 1.5, 0.5);
        }
    }
    return true;
}

@compute @workgroup_size(8, 8)
fn cs_light_surfaces(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (f32(gid.x) >= u.scene_size.x || f32(gid.y) >= u.scene_size.y) {
        return;
    }
    let coord = vec2<i32>(gid.xy);
    let occupied = textureLoad(scene_in, coord, 0).a > 0.0;
    let close_by = textureLoad(dist_in, coord, 0).r * min(u.scene_size.x, u.scene_size.y) <= SURFACE_SHELL_TEXELS;

    var rgb = vec3<f32>(0.0);
    if (occupied || close_by) {
        let centre = vec2<f32>(gid.xy) + 0.5;
        let uv = centre / u.scene_size;
        let world = u.view_center + (uv * 2.0 - 1.0) * u.view_half_extent * vec2<f32>(1.0, -1.0);
        for (var i = 0u; i < u.emitter_count; i = i + 1u) {
            let e = emitters[i];
            if ((e.excluded & u.layer_bit) != 0u) {
                continue;
            }
            let falloff = clamp(1.0 - distance(world, e.pos) / max(e.radius, 1.0), 0.0, 1.0);
            if (falloff <= 0.0) {
                continue;
            }
            // Inside an occluder there is no surface to shadow: the texel is
            // the occluder's own look, lit by whatever is in range.
            if (!occupied) {
                let at_uv = (e.pos - u.view_center) / u.view_half_extent * vec2<f32>(1.0, -1.0);
                if (!reaches(centre, (at_uv * 0.5 + 0.5) * u.scene_size)) {
                    continue;
                }
            }
            rgb += vec3<f32>(e.r, e.g, e.b) * falloff * falloff;
        }
    }

    textureStore(surface_tex, coord, vec4<f32>(rgb, select(1.0, 0.0, occupied)));
}
