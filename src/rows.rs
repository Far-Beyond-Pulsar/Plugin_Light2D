//! The lighting rows (a row join, `helio_scene_join::RowJoin`): each light and
//! occluder is placed at its owner's X and Y, as the 32-byte `Emitter` and
//! `Occluder` records of the radiance cascades.

use helio_scene_join::{placement::GATE_HIDDEN, BufferKey, Placement, RowJoin, RowJoinKeys, RowTable};

use crate::components::{LIGHT_SOURCES_BUFFER, OCCLUDER_SOURCES_BUFFER};

/// The placed emitters (the cascades' `Emitter`, 8 words).
pub const EMITTERS: &str = "light2d_emitters";
/// The placed occluder shapes (the cascades' `Occluder`, 8 words).
pub const OCCLUDERS: &str = "occluder2d_shapes";

const ROW_BYTES: u64 = 32;
/// The radius word of an emitter and the half width of a shape: zero turns the
/// row off.
const SIZE_WORD: u32 = 2;

const LIGHT_PLACEMENT: Placement =
    Placement::new("light2d", include_str!("rows_light2d.wgsl")).reads_owner();
const OCCLUDER_PLACEMENT: Placement =
    Placement::new("occluder2d", include_str!("rows_occluder2d.wgsl")).reads_owner();

/// The lights' and occluders' row join.
pub fn scene_rows(device: &wgpu::Device, keys: RowJoinKeys) -> RowJoin {
    let table = |label, key, source, placement| {
        RowTable::new(label, key, source, ROW_BYTES, 8, GATE_HIDDEN)
            .placed_by(placement)
            .gated_on(SIZE_WORD)
    };
    RowJoin::new(
        device,
        "Light2DRows",
        keys,
        vec![
            table(
                "Light 2D Rows",
                BufferKey::of(EMITTERS),
                BufferKey::of(LIGHT_SOURCES_BUFFER),
                LIGHT_PLACEMENT,
            ),
            table(
                "Occluder 2D Rows",
                BufferKey::of(OCCLUDERS),
                BufferKey::of(OCCLUDER_SOURCES_BUFFER),
                OCCLUDER_PLACEMENT,
            ),
        ],
    )
}
