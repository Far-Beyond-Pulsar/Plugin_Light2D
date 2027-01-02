//! The lighting rows (a row join, `helio_scene_join::RowJoin`): each light and
//! occluder is placed at its owner's X and Y, as the 32-byte `Emitter` and
//! `Occluder` records of the radiance cascades.

use helio_scene_join::{
    BufferKey, Placement, RowJoin, RowJoinKeys, RowTable, placement::GATE_HIDDEN,
};

use crate::components::{
    ENVIRONMENT_SOURCES_BUFFER, LIGHT_SOURCES_BUFFER, Light2DEnvironmentSourceRow,
    Light2DSourceRow, OCCLUDER_SOURCES_BUFFER, Occluder2DSourceRow,
};

/// The placed emitters (the cascades' `Emitter`, 8 words).
pub const EMITTERS: &str = "light2d_emitters";
/// The placed occluder shapes (the cascades' `Occluder`, 8 words).
pub const OCCLUDERS: &str = "occluder2d_shapes";
/// The levels' lighting environments (the composite's `Environment`, 8 words),
/// packed into the leading rows.
pub const ENVIRONMENTS: &str = "light2d_environment";
/// Environments read at once; a level holds one, or a few chosen by priority.
pub const MAX_ENVIRONMENTS: u32 = 16;
/// Lights and occluder shapes the cascades read, packed into the leading rows.
pub const MAX_LIGHTS: u32 = 64;
pub const MAX_OCCLUDERS: u32 = 64;

/// Bytes of a source row and of the record it becomes (the contracts'); the
/// tables below copy rows of this size.
const ROW_BYTES: u64 = size_of::<Light2DSourceRow>() as u64;
const ROW_WORDS: u32 = (ROW_BYTES / 4) as u32;
const _: () = assert!(
    size_of::<Occluder2DSourceRow>() as u64 == ROW_BYTES
        && size_of::<Light2DEnvironmentSourceRow>() as u64 == ROW_BYTES
);
const _: () = {
    crate::rendering::EMITTER_ROWS.assert_producer::<Light2DSourceRow>(EMITTERS);
    crate::rendering::OCCLUDER_ROWS.assert_producer::<Occluder2DSourceRow>(OCCLUDERS);
    crate::rendering::ENVIRONMENT_ROWS.assert_producer::<Light2DEnvironmentSourceRow>(ENVIRONMENTS);
};
/// The radius word of an emitter and the half width of a shape: zero turns the
/// row off.
const SIZE_WORD: u32 = 2;

const LIGHT_PLACEMENT: Placement =
    Placement::new("light2d", include_str!("rows_light2d.wgsl")).from_owner();
const OCCLUDER_PLACEMENT: Placement =
    Placement::new("occluder2d", include_str!("rows_occluder2d.wgsl")).from_owner();

/// The word of an environment row saying it is in use.
const ON_WORD: u32 = 0;
/// The word of an emitter row holding the layers it leaves dark.
const EXCLUDED_WORD: u32 = 7;

/// One row while some light leaves light layer `n` (0, 1 or 2) dark: the
/// cascades solve a layer on its own only while its lights can differ from
/// layer 0's.
pub const EXCLUDERS: [&str; 3] = [
    "light2d_layer0_excluders",
    "light2d_layer1_excluders",
    "light2d_layer2_excluders",
];

/// The lights', occluders' and environments' row join.
pub fn scene_rows(device: &wgpu::Device, keys: RowJoinKeys) -> RowJoin {
    // Packed: a source row is keyed by its component instance's entity, so a
    // light on any later entity would sit past the rows the cascades read.
    let table = |label, key, source, placement, capacity| {
        RowTable::new(label, key, source, ROW_BYTES, ROW_WORDS, GATE_HIDDEN)
            .placed_by(placement)
            .gated_on(SIZE_WORD)
            .packed(capacity)
    };
    let excluders = |layer: usize| {
        RowTable::new(
            "Light 2D Layer Excluders",
            BufferKey::of(EXCLUDERS[layer]),
            BufferKey::of(LIGHT_SOURCES_BUFFER),
            ROW_BYTES,
            1,
            GATE_HIDDEN,
        )
        .slice(EXCLUDED_WORD, 1)
        .gated_on_bits(EXCLUDED_WORD, 1 << layer)
        .packed(1)
    };
    RowJoin::new(
        device,
        "Light2DRows",
        keys,
        vec![
            excluders(0),
            excluders(1),
            excluders(2),
            table(
                "Light 2D Rows",
                BufferKey::of(EMITTERS),
                BufferKey::of(LIGHT_SOURCES_BUFFER),
                LIGHT_PLACEMENT,
                MAX_LIGHTS,
            ),
            table(
                "Occluder 2D Rows",
                BufferKey::of(OCCLUDERS),
                BufferKey::of(OCCLUDER_SOURCES_BUFFER),
                OCCLUDER_PLACEMENT,
                MAX_OCCLUDERS,
            ),
            RowTable::new(
                "Light 2D Environment Rows",
                BufferKey::of(ENVIRONMENTS),
                BufferKey::of(ENVIRONMENT_SOURCES_BUFFER),
                ROW_BYTES,
                ROW_WORDS,
                GATE_HIDDEN,
            )
            .gated_on(ON_WORD)
            .packed(MAX_ENVIRONMENTS),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The placement hooks compile and validate with the join they are
    /// appended to (no GPU needed).
    #[test]
    fn the_placement_shaders_validate_with_the_join() {
        for placement in [None, Some(&LIGHT_PLACEMENT), Some(&OCCLUDER_PLACEMENT)] {
            let source = helio_scene_join::placement_source(placement);
            let module = naga::front::wgsl::parse_str(&source).expect("parse");
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("validate");
        }
    }

    /// The lighting is framed by the frame camera, which is relative to the
    /// frame origin, so the lights and occluders are too.
    #[test]
    fn lights_and_occluders_are_placed_relative_to_the_frame_origin() {
        const { assert!(LIGHT_PLACEMENT.follows_origin) };
        const { assert!(OCCLUDER_PLACEMENT.follows_origin) };
    }
}
