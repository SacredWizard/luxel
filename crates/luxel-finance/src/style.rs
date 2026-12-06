//! Series styles, modelled on the series types of TradingView's
//! lightweight-charts (candlestick, bar, line, area, baseline, histogram).

use luxel_core::Rgba;

/// Dash pattern of a line. Pixel lengths scale with the line width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum LineDash {
    #[default]
    Solid,
    Dotted,
    Dashed,
    LargeDashed,
    SparseDotted,
}

impl LineDash {
    /// `[on, off]` in pixels for a line of `width` px; `[0, 0]` = solid.
    pub fn pattern(self, width: f32) -> [f32; 2] {
        let w = width.max(1.0);
        match self {
            LineDash::Solid => [0.0, 0.0],
            LineDash::Dotted => [w, w],
            LineDash::Dashed => [2.0 * w, 2.0 * w],
            LineDash::LargeDashed => [6.0 * w, 6.0 * w],
            LineDash::SparseDotted => [w, 4.0 * w],
        }
    }
}

/// How consecutive points are joined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum LineType {
    /// Straight segments between points.
    #[default]
    Simple,
    /// Horizontal then vertical (step chart).
    WithSteps,
    /// A smooth curve through every point, as lightweight-charts'
    /// `LineType.Curved`: a monotone cubic (Steffen's slope limiter, the
    /// same control points as lightweight-charts), so the curve never
    /// overshoots a point (peaks and troughs get horizontal tangents) and the
    /// first and last segments leave their points straight along the chord.
    ///
    /// Curves are tessellated when one point is drawn per bar, into
    /// [`Lod::curve_steps`](crate::Lod::curve_steps) pieces per bar gap
    /// (see [`curve_steps_for`](crate::curve_steps_for)); when zoomed out
    /// further (coarser LOD levels) points are a few pixels apart and the
    /// line is drawn straight. A line breaks at `NaN` gaps, and each piece
    /// starts and ends along its chord. Dashed curved lines are drawn
    /// straight for now (dash phase is per segment on the GPU).
    Curved,
}

/// What a line shows when several bars share one screen slot (zoomed out).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum LineLod {
    /// The last value of each slot: a clean line, like a lower-resolution
    /// version of the data (the usual look for price/indicator lines).
    #[default]
    Last,
    /// Min and max of each slot: every spike stays visible (M4-style), at
    /// the cost of a thicker band when zoomed far out.
    Envelope,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineStyle {
    pub color: Rgba,
    pub width_px: f32,
    pub dash: LineDash,
    pub line_type: LineType,
    pub lod: LineLod,
    /// Draw a dot of this radius (px) at every point when zoomed in enough
    /// that points are at least 6 px apart.
    pub point_markers: Option<f32>,
}

impl LineStyle {
    pub fn new(color: Rgba) -> Self {
        Self {
            color,
            width_px: 2.0,
            dash: LineDash::Solid,
            line_type: LineType::Simple,
            lod: LineLod::Last,
            point_markers: None,
        }
    }
    pub fn width(mut self, px: f32) -> Self {
        self.width_px = px;
        self
    }
    pub fn dash(mut self, dash: LineDash) -> Self {
        self.dash = dash;
        self
    }
    pub fn steps(mut self) -> Self {
        self.line_type = LineType::WithSteps;
        self
    }
    /// A smooth monotone curve through the points ([`LineType::Curved`]).
    pub fn curved(mut self) -> Self {
        self.line_type = LineType::Curved;
        self
    }
    pub fn line_type(mut self, line_type: LineType) -> Self {
        self.line_type = line_type;
        self
    }
    pub fn lod(mut self, lod: LineLod) -> Self {
        self.lod = lod;
        self
    }
    pub fn point_markers(mut self, radius_px: f32) -> Self {
        self.point_markers = Some(radius_px);
        self
    }
}

impl Default for LineStyle {
    fn default() -> Self {
        Self::new(Rgba::rgb(41, 98, 255))
    }
}

/// A line with a gradient fill down to the bottom of the pane. As in
/// lightweight-charts, the gradient spans the pane (top colour at the top
/// edge, bottom colour at the bottom edge), so the fill's shade depends
/// only on height and the fill has no column streaks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaStyle {
    pub line: LineStyle,
    /// Fill colour at the top of the pane.
    pub top: Rgba,
    /// Fill colour at the bottom of the pane.
    pub bottom: Rgba,
}

impl AreaStyle {
    pub fn new(color: Rgba) -> Self {
        Self {
            line: LineStyle::new(color),
            top: color.with_alpha(110),
            bottom: color.with_alpha(0),
        }
    }
}

impl Default for AreaStyle {
    fn default() -> Self {
        Self::new(Rgba::rgb(41, 98, 255))
    }
}

/// A line split at `base_value`: above it uses the top colours, below it
/// the bottom colours, each filled towards the base.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaselineStyle {
    pub base_value: f64,
    pub top_line: Rgba,
    /// Fill above the base: colour at the top of the pane, and at the base.
    pub top_fill: [Rgba; 2],
    pub bottom_line: Rgba,
    /// Fill below the base: colour at the base, and at the bottom of the pane.
    pub bottom_fill: [Rgba; 2],
    pub width_px: f32,
    pub dash: LineDash,
    pub line_type: LineType,
    /// Dot radius at every point when zoomed in (like [`LineStyle::point_markers`]).
    pub point_markers: Option<f32>,
}

impl BaselineStyle {
    pub fn new(base_value: f64) -> Self {
        let (up, down) = (Rgba::rgb(38, 166, 154), Rgba::rgb(239, 83, 80));
        Self {
            base_value,
            top_line: up,
            top_fill: [up.with_alpha(70), up.with_alpha(8)],
            bottom_line: down,
            bottom_fill: [down.with_alpha(8), down.with_alpha(70)],
            width_px: 2.0,
            dash: LineDash::Solid,
            line_type: LineType::Simple,
            point_markers: None,
        }
    }
}

/// Vertical columns from `base` to each value (volume, MACD histogram, ...).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistogramStyle {
    /// Colour of points without their own colour.
    pub color: Rgba,
    pub base: f64,
    /// Column width as a fraction of the bar slot (0..1).
    pub width: f32,
}

impl Default for HistogramStyle {
    fn default() -> Self {
        Self {
            color: Rgba::rgb(38, 166, 154),
            base: 0.0,
            width: 0.7,
        }
    }
}

/// OHLC bars: a vertical high-low line with open (left) and close (right) ticks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarStyle {
    pub up: Rgba,
    pub down: Rgba,
    pub open_visible: bool,
    /// Always 1 px wide instead of scaling with the zoom.
    pub thin_bars: bool,
}

impl Default for BarStyle {
    fn default() -> Self {
        Self {
            up: Rgba::rgb(38, 166, 154),
            down: Rgba::rgb(239, 83, 80),
            open_visible: true,
            thin_bars: false,
        }
    }
}

/// Candlesticks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandleStyle {
    pub up: Rgba,
    pub down: Rgba,
    /// Body width as a fraction of the bar slot (0..1).
    pub body: f32,
    pub wick_visible: bool,
    /// Wick colours; `None` uses the body colour.
    pub wick_up: Option<Rgba>,
    pub wick_down: Option<Rgba>,
    /// Body outline colours; `None` draws no outline.
    pub border_up: Option<Rgba>,
    pub border_down: Option<Rgba>,
}

impl Default for CandleStyle {
    fn default() -> Self {
        Self {
            up: Rgba::rgb(38, 166, 154),
            down: Rgba::rgb(239, 83, 80),
            body: 0.7,
            wick_visible: true,
            wick_up: None,
            wick_down: None,
            border_up: None,
            border_down: None,
        }
    }
}
