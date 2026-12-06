//! Price scales: modes, placement, the mapping from a series' prices into
//! its scale's units, autoscale with margins, axis ticks and label text.
//! Modelled on lightweight-charts' price scales.

use luxel_core::{nice_step, nice_ticks};
use luxel_finance::PriceMap;

/// How a price scale maps prices to height (lightweight-charts'
/// `PriceScaleMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PriceScaleMode {
    /// Prices as they are.
    #[default]
    Normal,
    /// Equal ratios take equal height (non-positive values are not drawn).
    Logarithmic,
    /// Each series as the percentage change from its first visible value.
    Percentage,
    /// Each series rebased so its first visible value is 100.
    IndexedTo100,
}

/// Which price scale of a pane a series uses. Overlay scales have no axis:
/// they autoscale on their own (e.g. a volume histogram under the price),
/// like lightweight-charts' `priceScaleId: ''`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PriceScaleId {
    #[default]
    Right,
    Left,
    Overlay(u32),
}

/// Options of one price scale (per pane and [`PriceScaleId`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriceScaleOptions {
    pub mode: PriceScaleMode,
    /// Space kept free above and below the data, as fractions of the pane
    /// height (`top`, `bottom`), like lightweight-charts' `scaleMargins`.
    /// The default, 2/29 each, keeps 8% of the data range on either side.
    pub margins: (f32, f32),
    /// Draw this scale's axis (left/right scales only).
    pub visible: bool,
    /// Mirror the scale: high prices at the bottom (lightweight-charts'
    /// `invertScale`). `margins.0` stays the margin at the top of the pane.
    pub invert_scale: bool,
    /// Fit the scale to the data in view (lightweight-charts'
    /// `autoScale`). Dragging the price axis turns it off for that scale
    /// (see [`crate::ChartState::auto_scale`]) and double-clicking the axis
    /// turns it back on; a change of this option applies when it changes.
    /// Overlay scales always autoscale, and percentage / indexed scales
    /// turn it back on when switched to (as in lightweight-charts).
    pub auto_scale: bool,
}

/// Default top and bottom margin: 8% of the data range on each side.
pub const DEFAULT_MARGIN: f32 = 2.0 / 29.0;

impl Default for PriceScaleOptions {
    fn default() -> Self {
        Self {
            mode: PriceScaleMode::Normal,
            margins: (DEFAULT_MARGIN, DEFAULT_MARGIN),
            visible: true,
            invert_scale: false,
            auto_scale: true,
        }
    }
}

impl PriceScaleOptions {
    pub fn mode(mut self, mode: PriceScaleMode) -> Self {
        self.mode = mode;
        self
    }
    /// Top and bottom margins as fractions of the pane height.
    pub fn margins(mut self, top: f32, bottom: f32) -> Self {
        self.margins = (top, bottom);
        self
    }
    pub fn visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }
    /// High prices at the bottom (lightweight-charts' `invertScale`).
    pub fn invert_scale(mut self, on: bool) -> Self {
        self.invert_scale = on;
        self
    }
    /// Fit the data in view automatically (lightweight-charts' `autoScale`).
    pub fn auto_scale(mut self, on: bool) -> Self {
        self.auto_scale = on;
        self
    }

    /// Margins as (above the high end, below the low end) of the range:
    /// `margins` are screen-anchored, so an inverted scale swaps them.
    pub(crate) fn range_margins(&self) -> (f32, f32) {
        if self.invert_scale {
            (self.margins.1, self.margins.0)
        } else {
            self.margins
        }
    }
}

/// How one series' prices map into its scale's units ("scale space"):
/// prices (Normal), natural-log prices (Logarithmic), percent change from
/// `base` (Percentage) or `base` rebased to 100 (IndexedTo100). Changes are
/// relative to `|base|`, so a negative base still maps rising values up
/// (lightweight-charts flips the sign for negative bases the same way).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SeriesMap {
    pub mode: PriceScaleMode,
    /// The series' first visible value (Percentage / IndexedTo100 only).
    pub base: f64,
}

impl SeriesMap {
    pub fn new(mode: PriceScaleMode, base: f64) -> Self {
        Self { mode, base }
    }

    /// Price -> scale units (`NaN` if not representable).
    pub fn scale_of(self, p: f64) -> f64 {
        match self.mode {
            PriceScaleMode::Normal => p,
            PriceScaleMode::Logarithmic => PriceMap::Log.map(p),
            PriceScaleMode::Percentage => (p - self.base) / self.base.abs() * 100.0,
            PriceScaleMode::IndexedTo100 => (p - self.base) / self.base.abs() * 100.0 + 100.0,
        }
    }

    /// Scale units -> price.
    pub fn price_of(self, y: f64) -> f64 {
        match self.mode {
            PriceScaleMode::Normal => y,
            PriceScaleMode::Logarithmic => y.exp(),
            PriceScaleMode::Percentage => y / 100.0 * self.base.abs() + self.base,
            PriceScaleMode::IndexedTo100 => (y - 100.0) / 100.0 * self.base.abs() + self.base,
        }
    }

    /// The mapping instances are lowered with. Percentage and IndexedTo100
    /// are affine in price, so their instances stay in price units and the
    /// GPU transform applies the per-series rescale; panning (which changes
    /// the base) then never re-lowers anything.
    pub fn lowering(self) -> PriceMap {
        match self.mode {
            PriceScaleMode::Logarithmic => PriceMap::Log,
            _ => PriceMap::Linear,
        }
    }

    /// Scale units -> lowering units.
    pub fn scale_to_lowering(self, y: f64) -> f64 {
        match self.mode {
            PriceScaleMode::Normal | PriceScaleMode::Logarithmic => y,
            _ => self.price_of(y),
        }
    }
}

/// Visible scale range for data spanning `[lo, hi]` (scale units) with
/// `margins` (top, bottom) as fractions of the pane height. A flat range
/// is widened so it still gets a sensible axis.
pub(crate) fn fit_with_margins(lo: f64, hi: f64, margins: (f32, f32)) -> (f64, f64) {
    let (top, bottom) = (
        (margins.0 as f64).clamp(0.0, 0.45),
        (margins.1 as f64).clamp(0.0, 0.45),
    );
    let r = (hi - lo).max(hi.abs() * 1e-6).max(1e-9);
    // the data takes the middle 1 - top - bottom of the height
    let span = r / (1.0 - top - bottom);
    let mid_lo = lo - (r - (hi - lo)) * 0.5;
    (mid_lo - bottom * span, mid_lo + r + top * span)
}

/// The range after dragging the price axis (lightweight-charts'
/// `PriceScale.scaleTo`): `snap` is the range when the drag started,
/// `start` / `cur` the pointer's distance from the bottom of a pane `h`
/// points high when it started and now. Dragging up shrinks the range
/// (zooms in), down grows it, by at most 10x per drag; the fixed point is
/// the centre of the area inside the margins (`margins` as
/// [`PriceScaleOptions::range_margins`]). In scale units, so a log scale
/// scales multiplicatively in price.
pub(crate) fn drag_scale(
    snap: (f64, f64),
    margins: (f32, f32),
    h: f32,
    start: f32,
    cur: f32,
) -> (f64, f64) {
    let (top, bottom) = (
        (margins.0 as f64).clamp(0.0, 0.45),
        (margins.1 as f64).clamp(0.0, 0.45),
    );
    let span = snap.1 - snap.0;
    let c = snap.0 + span * (bottom + (1.0 - top - bottom) * 0.5);
    let lever = (h as f64 - 1.0).max(0.0) * 0.2;
    let k = ((start.max(0.0) as f64 + lever) / (cur.max(0.0) as f64 + lever)).max(0.1);
    if !k.is_finite() {
        return snap;
    }
    (c + (snap.0 - c) * k, c + (snap.1 - c) * k)
}

/// The range after dragging the pane's content `dy` points down in a pane
/// `h` points high (lightweight-charts' `PriceScale.scrollTo`): the data
/// follows the pointer. `inverted`: the scale is mirrored.
pub(crate) fn pan_scale(y: (f64, f64), dy: f32, h: f32, inverted: bool) -> (f64, f64) {
    let d = dy as f64 * (y.1 - y.0) / (h as f64).max(1.0);
    let d = if inverted { -d } else { d };
    (y.0 + d, y.1 + d)
}

/// Axis ticks for a visible range `[y0, y1]` in scale units: their
/// positions (scale units) and how many decimals their labels need.
pub(crate) fn ticks(mode: PriceScaleMode, y0: f64, y1: f64, count: usize) -> Vec<(f64, usize)> {
    if !(y0.is_finite() && y1.is_finite()) || y1 <= y0 {
        return Vec::new();
    }
    match mode {
        PriceScaleMode::Logarithmic => log_ticks(y0.exp(), y1.exp(), count)
            .into_iter()
            .map(|(p, d)| (p.ln(), d))
            .collect(),
        _ => {
            let dec = decimals(nice_step(y1 - y0, count));
            nice_ticks(y0, y1, count)
                .into_iter()
                .map(|y| (y, dec))
                .collect()
        }
    }
}

/// Decimals needed to show multiples of `step`.
pub(crate) fn decimals(step: f64) -> usize {
    (-step.log10().floor()).clamp(0.0, 10.0) as usize
}

/// Price ticks between `lo` and `hi` (> 0) for a log axis: plain nice
/// ticks within about a decade, otherwise 1-2-5 (or 1, or every few)
/// decades, thinned to roughly `count`.
fn log_ticks(lo: f64, hi: f64, count: usize) -> Vec<(f64, usize)> {
    if !(lo > 0.0) || !(hi > lo) {
        return Vec::new();
    }
    let count = count.max(2);
    if hi / lo < 8.0 {
        // close to linear over less than a decade: plain nice ticks on the
        // price (the widget drops any that end up too close on screen)
        let dec = decimals(nice_step(hi - lo, count));
        return nice_ticks(lo, hi, count)
            .into_iter()
            .filter(|p| *p > 0.0)
            .map(|p| (p, dec))
            .collect();
    }
    let decades = (hi / lo).log10();
    let per = count as f64 / decades;
    let mantissas: &[f64] = if per >= 3.0 {
        &[1.0, 2.0, 5.0]
    } else if per >= 1.5 {
        &[1.0, 3.0]
    } else {
        &[1.0]
    };
    let every = if per >= 1.0 {
        1
    } else {
        (1.0 / per).ceil() as i32
    };
    let (e0, e1) = (lo.log10().floor() as i32, hi.log10().ceil() as i32);
    let mut out = Vec::new();
    for e in e0..=e1 {
        if e.rem_euclid(every) != 0 {
            continue;
        }
        for m in mantissas {
            let p = m * 10f64.powi(e);
            if p >= lo && p <= hi {
                out.push((p, (-e).max(0) as usize));
            }
        }
    }
    out
}

/// Text of a scale value: a price (Normal / Logarithmic, through the
/// chart's price formatter), a percentage, or an indexed value.
pub(crate) fn label(
    mode: PriceScaleMode,
    y: f64,
    dec: usize,
    fmt_price: &dyn Fn(f64, usize) -> String,
) -> String {
    match mode {
        PriceScaleMode::Normal => fmt_price(y, dec),
        PriceScaleMode::Logarithmic => fmt_price(y.exp(), dec),
        PriceScaleMode::Percentage => format!("{y:.dec$}%"),
        PriceScaleMode::IndexedTo100 => format!("{y:.dec$}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_maps_round_trip() {
        for mode in [
            PriceScaleMode::Normal,
            PriceScaleMode::Logarithmic,
            PriceScaleMode::Percentage,
            PriceScaleMode::IndexedTo100,
        ] {
            for base in [80.0, -2.0] {
                let m = SeriesMap::new(mode, base);
                for p in [0.5, 80.0, 123.456] {
                    let back = m.price_of(m.scale_of(p));
                    assert!((back - p).abs() < 1e-9, "{mode:?} {p}");
                }
            }
        }
        let pct = SeriesMap::new(PriceScaleMode::Percentage, 80.0);
        assert_eq!(pct.scale_of(80.0), 0.0);
        assert!((pct.scale_of(88.0) - 10.0).abs() < 1e-9);
        let idx = SeriesMap::new(PriceScaleMode::IndexedTo100, 80.0);
        assert!((idx.scale_of(40.0) - 50.0).abs() < 1e-9);
        // negative base: still increasing, relative to |base|
        let neg = SeriesMap::new(PriceScaleMode::Percentage, -0.5);
        assert!((neg.scale_of(-0.25) - 50.0).abs() < 1e-9);
        assert!((neg.price_of(neg.scale_of(0.3)) - 0.3).abs() < 1e-12);
        assert!(
            SeriesMap::new(PriceScaleMode::Logarithmic, 1.0)
                .scale_of(0.0)
                .is_nan()
        );
    }

    #[test]
    fn default_margins_match_the_old_eight_percent_pad() {
        // the old fit padded 8% of the range on both sides
        let (lo, hi) = (100.0, 110.0);
        let (a, b) = fit_with_margins(lo, hi, (DEFAULT_MARGIN, DEFAULT_MARGIN));
        assert!(
            (a - 99.2).abs() < 1e-5 && (b - 110.8).abs() < 1e-5,
            "{a} {b}"
        );
        // margins are fractions of the height: 20% top, 10% bottom
        let (a, b) = fit_with_margins(0.0, 70.0, (0.2, 0.1));
        assert!(
            (a + 10.0).abs() < 1e-5 && (b - 90.0).abs() < 1e-5,
            "{a} {b}"
        );
        // a flat series still gets a range
        let (a, b) = fit_with_margins(5.0, 5.0, (0.1, 0.1));
        assert!(b > a && a < 5.0 && b > 5.0);
    }

    #[test]
    fn log_ticks_cover_decades_and_stay_in_range() {
        let t = log_ticks(1.0, 10_000.0, 8);
        let ps: Vec<f64> = t.iter().map(|t| t.0).collect();
        assert_eq!(
            ps,
            vec![1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
        );
        let t = log_ticks(0.02, 0.9, 8);
        assert!(t.iter().all(|(p, _)| (0.02..=0.9).contains(p)));
        assert!(t.iter().any(|(p, d)| (*p - 0.1).abs() < 1e-12 && *d == 1));
        // under a decade: ordinary nice ticks
        let t = log_ticks(80.0, 90.0, 8);
        assert!(t.len() >= 2 && t.iter().all(|(p, _)| (80.0..=90.0).contains(p)));
        // many decades: thinned
        assert!(log_ticks(1e-3, 1e9, 6).len() <= 7);
    }

    #[test]
    fn labels_by_mode() {
        let f = |p: f64, d: usize| format!("{p:.d$}");
        assert_eq!(label(PriceScaleMode::Normal, 12.5, 2, &f), "12.50");
        assert_eq!(label(PriceScaleMode::Percentage, -3.25, 2, &f), "-3.25%");
        assert_eq!(label(PriceScaleMode::IndexedTo100, 103.0, 1, &f), "103.0");
        assert_eq!(
            label(PriceScaleMode::Logarithmic, 100f64.ln(), 0, &f),
            "100"
        );
    }

    #[test]
    fn inverted_margins_stay_at_the_screen_edges() {
        let o = PriceScaleOptions::default().margins(0.2, 0.1);
        assert_eq!(o.range_margins(), (0.2, 0.1));
        let inv = o.invert_scale(true);
        assert_eq!(inv.range_margins(), (0.1, 0.2));
        // the 20% gap at the top of the pane is below the low end now
        let (lo, hi) = fit_with_margins(0.0, 70.0, inv.range_margins());
        assert!((lo + 20.0).abs() < 1e-5 && (hi - 80.0).abs() < 1e-5);
    }

    #[test]
    fn dragging_the_axis_scales_about_the_inner_centre() {
        let h = 401.0;
        // no margins: centre 150, k = (200 + 80) / (100 + 80)
        let r = drag_scale((100.0, 200.0), (0.0, 0.0), h, 200.0, 100.0);
        let k = 280.0 / 180.0;
        assert!(((r.0 + r.1) * 0.5 - 150.0).abs() < 1e-9);
        assert!((r.1 - r.0 - 100.0 * k).abs() < 1e-9);
        // a click (no movement) changes nothing
        assert_eq!(
            drag_scale((100.0, 200.0), (0.2, 0.1), h, 50.0, 50.0),
            (100.0, 200.0)
        );
        // asymmetric margins: the value at the middle of the inner area stays put
        let (top, bottom) = (0.2, 0.1);
        let fixed = 100.0 + 100.0 * (bottom + (1.0 - top - bottom) * 0.5);
        let r = drag_scale((100.0, 200.0), (top as f32, bottom as f32), h, 100.0, 300.0);
        let frac = (fixed - r.0) / (r.1 - r.0);
        assert!((frac - (bottom + (1.0 - top - bottom) * 0.5)).abs() < 1e-9);
        // far up: at most 10x per drag; below the pane counts as 0
        let r = drag_scale((100.0, 200.0), (0.0, 0.0), h, 0.0, 1e9);
        assert!((r.1 - r.0 - 10.0).abs() < 1e-6);
        let a = drag_scale((100.0, 200.0), (0.0, 0.0), h, 50.0, -30.0);
        let b = drag_scale((100.0, 200.0), (0.0, 0.0), h, 50.0, 0.0);
        assert_eq!(a, b);
    }

    #[test]
    fn dragging_a_log_axis_scales_ratios() {
        let (lo, hi) = (10f64.ln(), 1000f64.ln());
        let r = drag_scale((lo, hi), (0.0, 0.0), 301.0, 100.0, 200.0);
        let k = (100.0 + 60.0) / (200.0 + 60.0);
        // geometric centre 100 kept, the hi/lo ratio becomes 100^k
        assert!(((r.0 + r.1) * 0.5 - 100f64.ln()).abs() < 1e-9);
        assert!(((r.1 - r.0).exp() - 100f64.powf(k)).abs() < 1e-6);
    }

    #[test]
    fn panning_follows_the_pointer() {
        let y = (100.0, 200.0);
        // dragging down by the pane height moves the range up by its span
        assert_eq!(pan_scale(y, 400.0, 400.0, false), (200.0, 300.0));
        assert_eq!(pan_scale(y, 400.0, 400.0, true), (0.0, 100.0));
        assert_eq!(pan_scale(y, 0.0, 400.0, false), y);
    }
}
