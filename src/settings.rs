//! The 2D lighting's project settings, described once (as `helio_settings`
//! describes the renderer's).

use helio_settings::{Group, Resolved, choice, number, pick};
use helio_settings::{following, quality_preset};

/// The lighting's look (the light a corner no light reaches keeps, and how
/// strongly the lights add to it) and the size of its texture.
pub static LIGHT2D: Group = Group {
    key: "light2d",
    title: "2D Lighting",
    description: "How lit a 2D world is: its ambient light, how strongly its lights shine and how finely they are computed",
    settings: &[
        number(
            "ambient_red",
            "Ambient Red",
            "Ambient",
            (0.0, 1.0, 0.01),
            0.50,
            "Red of the light an unlit corner keeps (linear). Lower it for a darker, moodier world",
        ),
        number(
            "ambient_green",
            "Ambient Green",
            "Ambient",
            (0.0, 1.0, 0.01),
            0.46,
            "Green of the light an unlit corner keeps (linear)",
        ),
        number(
            "ambient_blue",
            "Ambient Blue",
            "Ambient",
            (0.0, 1.0, 0.01),
            0.58,
            "Blue of the light an unlit corner keeps (linear)",
        ),
        following(
            quality_preset!(Text: "eighth", "quarter", "half", "full"),
            pick(
                "resolution",
                "Light Texture Resolution",
                "Quality",
                &[
                    choice("eighth", "Eighth (each side /8)"),
                    choice("quarter", "Quarter (each side /4)"),
                    choice("half", "Half (each side /2)"),
                    choice("full", "Full"),
                ],
                "quarter",
                "Size of the lighting's texture as a share of the view. Higher gives sharper shadow \
             edges and costs more GPU time and video memory",
            ),
        ),
        number(
            "exposure",
            "Light Strength",
            "Lights",
            (0.0, 32.0, 0.1),
            4.0,
            "How strongly the lights add to the ambient light",
        ),
    ],
};

/// The lighting node's settings in a graph build ([`LIGHT2D`] describes them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light2DSettings {
    /// Linear RGB of the light everywhere.
    pub ambient: [f32; 3],
    /// Multiplier of the lights' radiance.
    pub exposure: f32,
    /// Share of the view the light texture has on each side.
    pub resolution: f32,
}

impl Default for Light2DSettings {
    fn default() -> Self {
        Self::from_settings(&LIGHT2D.defaults())
    }
}

impl Light2DSettings {
    /// The settings `settings` (of [`LIGHT2D`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &LIGHT2D));
        Self {
            ambient: [
                settings.number("ambient_red") as f32,
                settings.number("ambient_green") as f32,
                settings.number("ambient_blue") as f32,
            ],
            exposure: settings.number("exposure") as f32,
            resolution: match settings.text("resolution") {
                "eighth" => 0.125,
                "half" => 0.5,
                "full" => 1.0,
                _ => 0.25,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_a_cool_ambient() {
        let defaults = Light2DSettings::default();
        assert!(defaults.ambient.iter().all(|c| (0.0..=1.0).contains(c)));
        assert!(defaults.ambient[2] > defaults.ambient[0]);
        assert!(defaults.exposure > 0.0);
        assert_eq!(defaults.resolution, 0.25);
    }
}
