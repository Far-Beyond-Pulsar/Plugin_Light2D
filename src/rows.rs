//! The lighting rows (a row join, `helio_scene_join::RowJoin`): each light and
//! occluder is placed at its owner's X and Y, as the 32-byte `Emitter` and
//! `Occluder` records of the radiance cascades.

use helio_scene_join::{placement::GATE_HIDDEN, BufferKey, Placement, RowJoin, RowJoinKeys, RowTable};

use crate::components::{ENVIRONMENT_SOURCES_BUFFER, LIGHT_SOURCES_BUFFER, OCCLUDER_SOURCES_BUFFER};

/// The placed emitters (the cascades' `Emitter`, 8 words).
pub const EMITTERS: &str = "light2d_emitters";
/// The placed occluder shapes (the cascades' `Occluder`, 8 words).
pub const OCCLUDERS: &str = "occluder2d_shapes";
/// The levels' lighting environments (the composite's `Environment`, 8 words),
/// packed into the leading rows.
pub const ENVIRONMENTS: &str = "light2d_environment";
/// Environments read at once; a level holds one, or a few chosen by priority.
pub const MAX_ENVIRONMENTS: u32 = 16;

const ROW_BYTES: u64 = 32;
/// The radius word of an emitter and the half width of a shape: zero turns the
/// row off.
const SIZE_WORD: u32 = 2;

const LIGHT_PLACEMENT: Placement =
    Placement::new("light2d", include_str!("rows_light2d.wgsl")).reads_owner();
const OCCLUDER_PLACEMENT: Placement =
    Placement::new("occluder2d", include_str!("rows_occluder2d.wgsl")).reads_owner();

/// The word of an environment row saying it is in use.
const ON_WORD: u32 = 0;

/// The lights', occluders' and environments' row join.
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
            RowTable::new(
                "Light 2D Environment Rows",
                BufferKey::of(ENVIRONMENTS),
                BufferKey::of(ENVIRONMENT_SOURCES_BUFFER),
                ROW_BYTES,
                8,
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
}
