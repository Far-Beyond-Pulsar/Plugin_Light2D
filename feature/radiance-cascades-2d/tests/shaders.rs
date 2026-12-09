//! The cascades' shaders parse and validate (no GPU needed).

fn validate(source: &str) {
    let module = naga::front::wgsl::parse_str(source).expect("parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("validate");
}

#[test]
fn the_scene_shader_with_occluder_shapes_validates() {
    validate(include_str!("../shaders/rc_scene.wgsl"));
}

#[test]
fn the_other_shaders_still_validate() {
    for source in [
        include_str!("../shaders/rc_jfa.wgsl"),
        include_str!("../shaders/rc_distance.wgsl"),
        include_str!("../shaders/rc_cascade.wgsl"),
        include_str!("../shaders/rc_composite.wgsl"),
    ] {
        validate(source);
    }
}
