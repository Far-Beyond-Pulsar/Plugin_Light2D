// A 2D light's placement (`helio_scene_join::Placement`): at its owner's X and
// Y, its radius and source radius scaled by the owner's larger X or Y scale.
// The row is the radiance cascades' `Emitter` (centre, radius, colour already
// scaled by its intensity, source radius); the owner's Z and rotation do not apply.
// The position is relative to the frame's origin, as the frame camera the
// lighting is framed by is (`Placement::from_owner`).
fn placement_write(row: u32, output: u32) {
    let t = transforms[owners[row].owner_index];
    let scale = abs(object_scale(t));
    let position = placed_position(t);
    rows_out[output] = bitcast<u32>(bitcast<f32>(rows_out[output]) + position.x);
    rows_out[output + 1u] = bitcast<u32>(bitcast<f32>(rows_out[output + 1u]) + position.y);
    rows_out[output + 2u] = bitcast<u32>(bitcast<f32>(rows_out[output + 2u]) * max(scale.x, scale.y));
    rows_out[output + 6u] = bitcast<u32>(bitcast<f32>(rows_out[output + 6u]) * max(scale.x, scale.y));
}
