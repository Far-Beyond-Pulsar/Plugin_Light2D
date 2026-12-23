// A 2D occluder's placement: at its owner's X and Y, its half size scaled by
// the owner's X and Y scale (a disc by the larger), turned by the owner's roll
// on top of its own. The row is the radiance cascades' `Occluder`. The position
// is relative to the frame's origin, as a light's is.
fn placement_write(row: u32, output: u32) {
    let t = transforms[owners[row].owner_index];
    let scale = abs(object_scale(t));
    let position = placed_position(t);
    let roll = t.rotation[2] * 0.017453292519943295;
    rows_out[output] = bitcast<u32>(bitcast<f32>(rows_out[output]) + position.x);
    rows_out[output + 1u] = bitcast<u32>(bitcast<f32>(rows_out[output + 1u]) + position.y);
    let disc = rows_out[output + 5u] == 1u;
    let half_x = bitcast<f32>(rows_out[output + 2u]) * select(scale.x, max(scale.x, scale.y), disc);
    rows_out[output + 2u] = bitcast<u32>(half_x);
    rows_out[output + 3u] = bitcast<u32>(bitcast<f32>(rows_out[output + 3u]) * scale.y);
    rows_out[output + 4u] = bitcast<u32>(bitcast<f32>(rows_out[output + 4u]) + roll);
}
