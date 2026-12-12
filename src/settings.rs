//! The 2D lighting's project settings, described once (as `helio_settings`
//! describes the renderer's).

use helio_settings::{number, Group, Resolved};

/// The lighting's look: the light a corner no light reaches keeps, and how
/// strongly the lights add to it.
pub static LIGHT2D: Group = Group {
    key: "light2d",
    title: "2D Lighting",
    description: "How lit a 2D world is: its ambient light and how strongly its lights shine",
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
    }
}
