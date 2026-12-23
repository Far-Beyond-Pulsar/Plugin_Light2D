# Plugin_Light2D

2D lights and shadow-casting occluders for sprite worlds: their components, rows and the radiance cascades renderer feature.

`pulsar.light2d` ("Lighting 2D") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/light2d`; it builds only inside a Pulsar-Native checkout.

## What it owns

| Crate | Path | What |
|---|---|---|
| `light2d_plugin` | `./` (`src/`) | The plugin's root crate: `Light2DComponent`, `Occluder2DComponent` and `Light2DEnvironmentComponent` (`components.rs`), their rows and the join that places them at their owners (`rows.rs`, `rows_*.wgsl`), and the `light2d_world` render graph node (`feature.rs`); `build` in `lib.rs` registers them |
| `helio-pass-radiance-cascades-2d` | `feature/radiance-cascades-2d/` | Helio 2D passes: radiance cascades global illumination (jump-flood distance field, probe cascades, multiply composite) |

- The node runs in the frame's Canvas slot after the sprites plugin's 2D world and only in the 2D pipeline. It is a member of a frame only while a light or a lighting environment exists, so a level with neither stays unlit.
- **Per level**: a `Light2DEnvironmentComponent` sets the ambient light and exposure of its level (highest priority wins); without one the project's `light2d` settings apply.
- **Requires**: nothing. It meets the sprites plugin only in the Canvas slot order.
- - **Shadows**: a light with a `source_radius` above 0 is itself a glowing disc; the larger it is, the softer its shadows (and the brighter it shines). An occluder re-emits the light it receives, on the side that receives it only.
- **Light texture**: a share of the view (`light2d` setting `resolution`, a quarter of each side by default, never above the view), resized with it.

Not yet built: editor registrations. See `.agents/2D_PLAN.md` in Pulsar-Native.

## Building and testing

From a Pulsar-Native checkout: `cargo check -p light2d_plugin -p helio-pass-radiance-cascades-2d --tests`.

## License

[MPL-2.0](LICENSE).
