//! Crosshair options (lightweight-charts' `CrosshairOptions` and the
//! series crosshair marker) and the magnet that snaps the crosshair to data.

use egui::Color32;
use luxel_core::Rgba;
use luxel_finance::LineDash;

/// How the crosshair follows the pointer (lightweight-charts'
/// `CrosshairMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum CrosshairMode {
    /// The horizontal line follows the pointer.
    #[default]
    Normal,
    /// The horizontal line snaps to the nearest close (value) of a series
    /// in the hovered pane.
    Magnet,
    /// Nothing is drawn; hits are still reported (and snapped like
    /// `Magnet`, as in lightweight-charts).
    Hidden,
    /// Like `Magnet`, snapping to the nearest open, high, low or close.
    MagnetOhlc,
}

/// One crosshair line and its axis label.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrosshairLine {
    pub visible: bool,
    /// The value / time under the line on its axis.
    pub label_visible: bool,
    pub dash: LineDash,
    /// Width in points.
    pub width: f32,
    /// `None`: [`crate::ChartStyle::crosshair`].
    pub color: Option<Color32>,
    /// `None`: the label is plain text in [`crate::ChartStyle::text`];
    /// `Some`: a box of this colour with black or white text, whichever
    /// reads better (lightweight-charts' `labelBackgroundColor`).
    pub label_background: Option<Color32>,
}

impl Default for CrosshairLine {
    fn default() -> Self {
        Self {
            visible: true,
            label_visible: true,
            dash: LineDash::Solid,
            width: 1.0,
            color: None,
            label_background: None,
        }
    }
}

impl CrosshairLine {
    pub fn visible(mut self, on: bool) -> Self {
        self.visible = on;
        self
    }
    pub fn label_visible(mut self, on: bool) -> Self {
        self.label_visible = on;
        self
    }
    pub fn dash(mut self, dash: LineDash) -> Self {
        self.dash = dash;
        self
    }
    pub fn width(mut self, width: f32) -> Self {
        self.width = width;
        self
    }
    pub fn color(mut self, color: Color32) -> Self {
        self.color = Some(color);
        self
    }
    pub fn label_background(mut self, color: Color32) -> Self {
        self.label_background = Some(color);
        self
    }
}

/// Crosshair behaviour and look (lightweight-charts' `crosshair` options).
/// The default is luxel's plain crosshair (pointer-following solid lines,
/// the price as text on the axis); [`CrosshairOptions::lightweight`] is
/// lightweight-charts' look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrosshairOptions {
    pub mode: CrosshairMode,
    /// Put the vertical line on the centre of the bar under the pointer
    /// (lightweight-charts always does). Implied by `series_markers`.
    pub snap_to_bars: bool,
    pub vert_line: CrosshairLine,
    pub horz_line: CrosshairLine,
    /// Draw the series' crosshair markers (dots where the vertical line
    /// crosses line, area and baseline series; see
    /// [`crate::SeriesOptions::crosshair_marker`]). The vertical line then
    /// sits on the bar centre too, where the dots are.
    pub series_markers: bool,
}

impl Default for CrosshairOptions {
    fn default() -> Self {
        Self {
            mode: CrosshairMode::Normal,
            snap_to_bars: false,
            vert_line: CrosshairLine {
                label_visible: false,
                ..CrosshairLine::default()
            },
            horz_line: CrosshairLine::default(),
            series_markers: false,
        }
    }
}

impl CrosshairOptions {
    /// lightweight-charts' defaults: magnet mode, bar-centred, large-dashed
    /// grey lines with dark label boxes on both axes, series markers on.
    pub fn lightweight() -> Self {
        let line = CrosshairLine {
            visible: true,
            label_visible: true,
            dash: LineDash::LargeDashed,
            width: 1.0,
            color: Some(Color32::from_rgb(0x95, 0x98, 0xa1)),
            label_background: Some(Color32::from_rgb(0x13, 0x17, 0x22)),
        };
        Self {
            mode: CrosshairMode::Magnet,
            snap_to_bars: true,
            vert_line: line,
            horz_line: line,
            series_markers: true,
        }
    }
    pub fn mode(mut self, mode: CrosshairMode) -> Self {
        self.mode = mode;
        self
    }
    pub fn snap_to_bars(mut self, on: bool) -> Self {
        self.snap_to_bars = on;
        self
    }
    pub fn vert_line(mut self, line: CrosshairLine) -> Self {
        self.vert_line = line;
        self
    }
    pub fn horz_line(mut self, line: CrosshairLine) -> Self {
        self.horz_line = line;
        self
    }
    pub fn series_markers(mut self, on: bool) -> Self {
        self.series_markers = on;
        self
    }
}

/// The dot drawn where the crosshair's vertical line crosses a line, area
/// or baseline series (lightweight-charts' `crosshairMarker*` options).
/// Shown when [`CrosshairOptions::series_markers`] is on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrosshairMarker {
    pub visible: bool,
    /// Radius in points.
    pub radius: f32,
    /// Ring around the dot, in points.
    pub border_width: f32,
    /// `None`: the chart background.
    pub border_color: Option<Rgba>,
    /// `None`: the series' colour at that bar.
    pub background_color: Option<Rgba>,
}

impl Default for CrosshairMarker {
    fn default() -> Self {
        Self {
            visible: true,
            radius: 4.0,
            border_width: 2.0,
            border_color: None,
            background_color: None,
        }
    }
}

/// The screen y the crosshair snaps to: the candidate nearest the pointer,
/// or the pointer itself if there is none (lightweight-charts' `Magnet`).
pub(crate) fn magnet(pointer_y: f32, candidates: impl IntoIterator<Item = f32>) -> f32 {
    candidates
        .into_iter()
        .filter(|y| y.is_finite())
        .min_by(|a, b| (a - pointer_y).abs().total_cmp(&(b - pointer_y).abs()))
        .unwrap_or(pointer_y)
}

/// Text colour on a label box: black on light colours, else `light_text`
/// (lightweight-charts' `generateContrastColors`: black when the grey
/// value 0.199 R + 0.687 G + 0.114 B is over 160).
pub(crate) fn contrast_text(bg: Color32, light_text: Color32) -> Color32 {
    let g = 0.199 * bg.r() as f32 + 0.687 * bg.g() as f32 + 0.114 * bg.b() as f32;
    if g > 160.0 {
        Color32::BLACK
    } else {
        light_text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magnet_picks_the_nearest_value() {
        assert_eq!(magnet(100.0, [80.0, 104.0, 130.0]), 104.0);
        assert_eq!(magnet(100.0, [f32::NAN, 70.0]), 70.0);
        assert_eq!(magnet(100.0, []), 100.0);
    }

    #[test]
    fn contrast_matches_lightweight_charts() {
        let w = Color32::WHITE;
        // teal, red, orange, blue keep white text; yellow and white get black
        for (c, black) in [
            (Color32::from_rgb(38, 166, 154), false),
            (Color32::from_rgb(239, 83, 80), false),
            (Color32::from_rgb(255, 152, 0), false),
            (Color32::from_rgb(41, 98, 255), false),
            (Color32::from_rgb(255, 193, 7), true),
            (Color32::WHITE, true),
        ] {
            assert_eq!(contrast_text(c, w) == Color32::BLACK, black, "{c:?}");
        }
    }

    #[test]
    fn default_options_are_the_plain_crosshair() {
        let d = CrosshairOptions::default();
        assert_eq!(d.mode, CrosshairMode::Normal);
        assert!(!d.snap_to_bars && !d.series_markers && !d.vert_line.label_visible);
        assert_eq!(d.horz_line.dash, LineDash::Solid);
        let l = CrosshairOptions::lightweight();
        assert_eq!(l.mode, CrosshairMode::Magnet);
        assert_eq!(l.vert_line.dash, LineDash::LargeDashed);
    }
}
