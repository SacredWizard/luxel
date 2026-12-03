//! Lowering: turn the visible part of a series into GPU primitives.
//!
//! Every function takes a [`Lod`] (zoom level, visible window, precision
//! origin, price mapping) and appends instances to caller-owned buffers, so a
//! renderer can build each series' instances once and keep them on the GPU.

use luxel_core::{Band, BandGradient, Point, Rect, Segment, Shape};

use crate::style::{
    AreaStyle, BarStyle, BaselineStyle, CandleStyle, HistogramStyle, LineLod, LineStyle, LineType,
};
use crate::{HistogramSeries, LineSeries, OhlcSeries};

/// How prices map to the vertical axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PriceMap {
    #[default]
    Linear,
    /// Natural log; non-positive prices are not drawn.
    Log,
}

impl PriceMap {
    /// Price -> axis value (`NaN` if not representable).
    pub fn map(self, p: f64) -> f64 {
        match self {
            PriceMap::Linear => p,
            PriceMap::Log if p > 0.0 => p.ln(),
            PriceMap::Log => f64::NAN,
        }
    }
    /// Axis value -> price.
    pub fn unmap(self, y: f64) -> f64 {
        match self {
            PriceMap::Linear => y,
            PriceMap::Log => y.exp(),
        }
    }
}

/// The lowering context shared by every series of a pane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lod {
    /// Pyramid level: each drawn item covers `2^level` bars.
    pub level: usize,
    /// Base bar indices `[start, end)` to lower.
    pub window: (usize, usize),
    /// Subtracted before converting to `f32`: `(bar index, mapped price)`.
    pub origin: (f64, f64),
    pub map: PriceMap,
    /// Mapped y that area fills extend down to (below the visible pane).
    pub floor: f64,
}

impl Lod {
    pub fn new(level: usize, window: (usize, usize), origin: (f64, f64)) -> Self {
        Self {
            level,
            window,
            origin,
            map: PriceMap::Linear,
            floor: f64::NAN,
        }
    }
    /// Price -> `f32` GPU y, or `None` if the mapping can't represent it.
    #[inline]
    pub fn y(&self, price: f64) -> Option<f32> {
        let m = self.map.map(price);
        m.is_finite().then_some((m - self.origin.1) as f32)
    }
    /// GPU y of a fill/column base. A base the mapping can't represent
    /// (e.g. 0 on a log scale) falls back to `floor`, below the pane.
    #[inline]
    pub fn base_y(&self, price: f64) -> Option<f32> {
        self.y(price).or_else(|| {
            self.floor
                .is_finite()
                .then_some((self.floor - self.origin.1) as f32)
        })
    }
    /// Bar position (fractional index) -> `f32` GPU x.
    #[inline]
    pub fn x(&self, index: f64) -> f32 {
        (index - self.origin.0) as f32
    }
}

/// Level actually available for a pyramid, and its slot width.
fn level_slot(level: usize, max_level: usize) -> (usize, f64) {
    let k = level.min(max_level);
    (k, (1usize << k) as f64)
}

/// Lower visible candlesticks. Returns the number of candles.
pub fn candles(series: &OhlcSeries, style: &CandleStyle, ctx: &Lod, out: &mut Vec<Rect>) -> usize {
    let (k, slot) = level_slot(ctx.level, series.pyramid().max_level());
    let (first, items) = series.pyramid().visible(k, ctx.window.0, ctx.window.1);
    out.reserve(items.len() * 3);
    let half = (slot * style.body as f64 * 0.5) as f32;
    for (i, b) in items.iter().enumerate() {
        let (Some(o), Some(c), Some(lo), Some(hi)) =
            (ctx.y(b.open), ctx.y(b.close), ctx.y(b.low), ctx.y(b.high))
        else {
            continue;
        };
        let cx = ctx.x(first as f64 + i as f64 * slot + slot * 0.5);
        let up = b.close >= b.open;
        let body = if up { style.up } else { style.down };
        if style.wick_visible {
            let wick = if up { style.wick_up } else { style.wick_down }.unwrap_or(body);
            out.push(Rect::new([cx, lo], [cx, hi], wick).with_min_px(1.0, 1.0));
        }
        let (y0, y1) = (o.min(c), o.max(c));
        let rect = Rect::new([cx - half, y0], [cx + half, y1], body).with_min_px(1.0, 1.0);
        match if up {
            style.border_up
        } else {
            style.border_down
        } {
            // outline: the full rect in the border colour, the body inset 1px
            Some(border) => {
                out.push(Rect {
                    color: border,
                    ..rect
                });
                out.push(rect.inset(1.0));
            }
            None => out.push(rect),
        }
    }
    items.len()
}

/// Lower visible OHLC bars. Returns the number of bars.
pub fn ohlc_bars(series: &OhlcSeries, style: &BarStyle, ctx: &Lod, out: &mut Vec<Rect>) -> usize {
    let (k, slot) = level_slot(ctx.level, series.pyramid().max_level());
    let (first, items) = series.pyramid().visible(k, ctx.window.0, ctx.window.1);
    let tick = (slot * 0.35) as f32;
    for (i, b) in items.iter().enumerate() {
        let (Some(o), Some(c), Some(lo), Some(hi)) =
            (ctx.y(b.open), ctx.y(b.close), ctx.y(b.low), ctx.y(b.high))
        else {
            continue;
        };
        let cx = ctx.x(first as f64 + i as f64 * slot + slot * 0.5);
        let color = if b.close >= b.open {
            style.up
        } else {
            style.down
        };
        let w = if style.thin_bars { 1.0 } else { 2.0 };
        out.push(Rect::new([cx, lo], [cx, hi], color).with_min_px(w, 1.0));
        if style.open_visible {
            out.push(Rect::new([cx - tick, o], [cx, o], color).with_min_px(1.0, w));
        }
        out.push(Rect::new([cx, c], [cx + tick, c], color).with_min_px(1.0, w));
    }
    items.len()
}

/// Visible points of a value series at the context's level: `(x, value)`
/// with `NaN` values kept as gaps. `Last` takes the slot's last value,
/// `Envelope` emits the slot's min and max.
fn points(series: &LineSeries, lod: LineLod, ctx: &Lod) -> Vec<(f64, f64)> {
    let p = series.pyramid();
    let (k, slot) = level_slot(ctx.level, p.max_level());
    let (first, items) = p.visible(k, ctx.window.0, ctx.window.1);
    let base = p.base();
    let mut out = Vec::with_capacity(items.len() * 2);
    for (i, mm) in items.iter().enumerate() {
        let start = first + i * slot as usize;
        let x = start as f64 + slot * 0.5;
        if k == 0 {
            out.push((x, mm.min));
            continue;
        }
        match lod {
            LineLod::Last => {
                // last finite value in the slot
                let end = (start + slot as usize).min(base.len());
                let v = base[start..end]
                    .iter()
                    .rev()
                    .map(|m| m.min)
                    .find(|v| v.is_finite())
                    .unwrap_or(f64::NAN);
                out.push((x, v));
            }
            LineLod::Envelope => {
                out.push((x, mm.min));
                if mm.max != mm.min {
                    out.push((x, mm.max));
                }
            }
        }
    }
    out
}

/// Split points into runs of mapped, finite `[x, y]` (NaN breaks the line),
/// inserting step corners for [`LineType::WithSteps`].
fn runs(pts: &[(f64, f64)], line_type: LineType, ctx: &Lod) -> Vec<Vec<[f32; 2]>> {
    let mut all = Vec::new();
    let mut run: Vec<[f32; 2]> = Vec::new();
    for &(x, v) in pts {
        match ctx.y(v) {
            Some(y) => {
                let x = ctx.x(x);
                if line_type == LineType::WithSteps
                    && let Some(prev) = run.last().copied()
                {
                    run.push([x, prev[1]]);
                }
                run.push([x, y]);
            }
            None => {
                if run.len() > 1 {
                    all.push(std::mem::take(&mut run));
                } else {
                    run.clear();
                }
            }
        }
    }
    if run.len() > 1 {
        all.push(run);
    }
    all
}

/// Lower a line series. Point markers are added only when `zoomed_in` (the
/// caller knows the pixel spacing of points).
pub fn line(
    series: &LineSeries,
    style: &LineStyle,
    ctx: &Lod,
    zoomed_in: bool,
    segs: &mut Vec<Segment>,
    dots: &mut Vec<Point>,
) {
    let pts = points(series, style.lod, ctx);
    let dash = style.dash.pattern(style.width_px);
    for run in runs(&pts, style.line_type, ctx) {
        for w in run.windows(2) {
            let mut s = Segment::new(w[0], w[1], style.color, style.width_px);
            s.dash_px = dash;
            segs.push(s);
        }
        if let (Some(r), true) = (style.point_markers, zoomed_in) {
            let step = if style.line_type == LineType::WithSteps {
                2
            } else {
                1
            };
            dots.extend(
                run.iter()
                    .step_by(step)
                    .map(|p| Point::new(*p, style.color, r)),
            );
        }
    }
}

/// Lower an area series: the line plus a gradient fill down to `ctx.floor`.
pub fn area(
    series: &LineSeries,
    style: &AreaStyle,
    ctx: &Lod,
    zoomed_in: bool,
    bands: &mut Vec<Band>,
    segs: &mut Vec<Segment>,
    dots: &mut Vec<Point>,
) {
    // fills use one value per slot (never the envelope zigzag)
    let pts = points(series, LineLod::Last, ctx);
    let floor = (ctx.floor - ctx.origin.1) as f32;
    for run in runs(&pts, style.line.line_type, ctx) {
        let first = bands.len();
        luxel_core::prims::area(&run, floor, style.top, style.bottom, bands);
        for b in &mut bands[first..] {
            *b = b.gradient(BandGradient::Viewport);
        }
    }
    line(series, &style.line, ctx, zoomed_in, segs, dots);
}

/// Lower a baseline series: line and fills split exactly where the values
/// cross `base_value`.
pub fn baseline(
    series: &LineSeries,
    style: &BaselineStyle,
    ctx: &Lod,
    zoomed_in: bool,
    bands: &mut Vec<Band>,
    segs: &mut Vec<Segment>,
    dots: &mut Vec<Point>,
) {
    let Some(base) = ctx.base_y(style.base_value) else {
        return;
    };
    let pts = points(series, LineLod::Last, ctx);
    let dash = style.dash.pattern(style.width_px);
    for run in runs(&pts, style.line_type, ctx) {
        if let (Some(r), true) = (style.point_markers, zoomed_in) {
            let step = if style.line_type == LineType::WithSteps {
                2
            } else {
                1
            };
            dots.extend(run.iter().step_by(step).map(|p| {
                let c = if p[1] >= base {
                    style.top_line
                } else {
                    style.bottom_line
                };
                Point::new(*p, c, r)
            }));
        }
        for w in run.windows(2) {
            let (a, b) = (w[0], w[1]);
            let (da, db) = (a[1] - base, b[1] - base);
            // split the edge at the crossing so each part is on one side
            let parts: Vec<([f32; 2], [f32; 2])> = if da * db < 0.0 {
                let t = da / (da - db);
                let m = [a[0] + (b[0] - a[0]) * t, base];
                vec![(a, m), (m, b)]
            } else {
                vec![(a, b)]
            };
            for (p, q) in parts {
                let above = p[1] + q[1] >= 2.0 * base;
                let (line_c, fill) = if above {
                    (style.top_line, style.top_fill)
                } else {
                    (
                        style.bottom_line,
                        [style.bottom_fill[1], style.bottom_fill[0]],
                    )
                };
                bands.push(
                    Band::new([p[0], q[0]], [p[1], q[1]], base, fill[0], fill[1])
                        .gradient(BandGradient::Viewport),
                );
                let mut s = Segment::new(p, q, line_c, style.width_px);
                s.dash_px = dash;
                segs.push(s);
            }
        }
    }
}

/// Lower a histogram: one column per slot from `style.base` to the slot's
/// value with the largest magnitude (so peaks survive zooming out), coloured
/// like the bar that produced that value.
pub fn histogram(series: &HistogramSeries, style: &HistogramStyle, ctx: &Lod, out: &mut Vec<Rect>) {
    let p = series.pyramid();
    let (k, slot) = level_slot(ctx.level, p.max_level());
    let (first, items) = p.visible(k, ctx.window.0, ctx.window.1);
    let Some(base) = ctx.base_y(style.base) else {
        return;
    };
    let half = (slot * style.width as f64 * 0.5) as f32;
    for (i, pk) in items.iter().enumerate() {
        let (v, at) = if (pk.max - style.base).abs() >= (pk.min - style.base).abs() {
            (pk.max, pk.max_at)
        } else {
            (pk.min, pk.min_at)
        };
        let Some(y) = ctx.y(v) else { continue };
        let start = first + i * slot as usize;
        let color = series.color_at(at).unwrap_or(style.color);
        let cx = ctx.x(start as f64 + slot * 0.5);
        out.push(
            Rect::new([cx - half, base.min(y)], [cx + half, base.max(y)], color)
                .with_min_px(1.0, 0.0),
        );
    }
}

/// Average volume per base bar of an LOD item: `volume / bars covered`.
/// Plotting this (instead of the summed volume) keeps bar heights stable when
/// the zoom crosses an LOD level, so a volume pane never "bounces".
pub fn avg_volume(
    series: &OhlcSeries,
    level: usize,
    first: usize,
    i: usize,
    b: &crate::Bar,
) -> f64 {
    let slot = 1usize << level.min(series.pyramid().max_level());
    let start = first + i * slot;
    let count = slot.min(series.len().saturating_sub(start)).max(1);
    b.volume / count as f64
}

/// Lower visible volume columns (`y = 0..avg volume`), coloured by candle
/// direction with `alpha`. Linear y regardless of `ctx.map` (volume has its
/// own scale). Returns the largest visible height, for fitting the pane.
pub fn volume(
    series: &OhlcSeries,
    style: &CandleStyle,
    alpha: u8,
    ctx: &Lod,
    out: &mut Vec<Rect>,
) -> f64 {
    let (k, slot) = level_slot(ctx.level, series.pyramid().max_level());
    let (first, items) = series.pyramid().visible(k, ctx.window.0, ctx.window.1);
    let half = (slot * style.body as f64 * 0.5) as f32;
    let mut max = 0.0f64;
    for (i, b) in items.iter().enumerate() {
        let cx = ctx.x(first as f64 + i as f64 * slot + slot * 0.5);
        let c = if b.close >= b.open {
            style.up
        } else {
            style.down
        };
        let v = avg_volume(series, k, first, i, b);
        out.push(
            Rect::new([cx - half, 0.0], [cx + half, v as f32], c.with_alpha(alpha))
                .with_min_px(1.0, 0.0),
        );
        max = max.max(v);
    }
    max
}

/// Lower a solid horizontal line at `price` across the window (price lines,
/// last-value lines).
pub fn hline(
    price: f64,
    color: luxel_core::Rgba,
    width_px: f32,
    dash: [f32; 2],
    ctx: &Lod,
    out: &mut Vec<Segment>,
) {
    if let Some(y) = ctx.y(price) {
        let mut s = Segment::new(
            [ctx.x(ctx.window.0 as f64), y],
            [ctx.x(ctx.window.1 as f64), y],
            color,
            width_px,
        );
        s.dash_px = dash;
        out.push(s);
    }
}

/// Point markers' default radius by shape, so arrows read as large as circles.
pub fn marker_radius(shape: Shape, size: f32) -> f32 {
    let base = match shape {
        Shape::ArrowUp | Shape::ArrowDown => 6.0,
        _ => 5.0,
    };
    base * size.max(0.1)
}

#[cfg(test)]
mod log_base_tests {
    use super::*;
    use crate::{HistogramSeries, LineSeries};

    #[test]
    fn zero_bases_fall_back_to_the_floor_on_log_scales() {
        let ctx = Lod {
            map: PriceMap::Log,
            floor: 0.0,
            ..Lod::new(0, (0, 3), (0.0, 1.0))
        };
        let mut rects = Vec::new();
        let h = HistogramSeries::new(&[1.0, 10.0, 100.0]);
        histogram(&h, &HistogramStyle::default(), &ctx, &mut rects);
        assert_eq!(rects.len(), 3, "columns drawn from the floor");
        assert!(rects.iter().all(|r| r.min[1] == -1.0));
        let (mut bands, mut segs) = (Vec::new(), Vec::new());
        let l = LineSeries::new(&[1.0, 2.0, 3.0]);
        baseline(
            &l,
            &BaselineStyle::new(0.0),
            &ctx,
            false,
            &mut bands,
            &mut segs,
            &mut Vec::new(),
        );
        assert!(!segs.is_empty() && !bands.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bar, random_walk};
    use luxel_core::Rgba;

    fn ctx(level: usize, window: (usize, usize)) -> Lod {
        let mut c = Lod::new(level, window, (window.0 as f64, 0.0));
        c.floor = -10.0;
        c
    }

    #[test]
    fn candles_emit_wick_and_body() {
        let s = OhlcSeries::new(random_walk(1000, 2));
        let mut out = Vec::new();
        let n = candles(&s, &CandleStyle::default(), &ctx(2, (100, 200)), &mut out);
        assert_eq!(out.len(), n * 2);
        assert!((25..=26).contains(&n));
        let style = CandleStyle {
            border_up: Some(Rgba::rgb(0, 0, 0)),
            border_down: Some(Rgba::rgb(0, 0, 0)),
            wick_visible: false,
            ..Default::default()
        };
        out.clear();
        let n = candles(&s, &style, &ctx(0, (0, 10)), &mut out);
        assert_eq!(out.len(), n * 2, "border + body, no wick");
    }

    #[test]
    fn ohlc_bars_emit_three_rects() {
        let s = OhlcSeries::new(random_walk(100, 2));
        let mut out = Vec::new();
        let n = ohlc_bars(&s, &BarStyle::default(), &ctx(0, (0, 50)), &mut out);
        assert_eq!(out.len(), n * 3);
    }

    #[test]
    fn line_lod_last_vs_envelope() {
        let mut v = vec![1.0; 1024];
        v[517] = 50.0;
        let ls = LineSeries::new(&v);
        let (mut segs, mut dots) = (Vec::new(), Vec::new());
        let env = LineStyle::default().lod(LineLod::Envelope);
        line(&ls, &env, &ctx(6, (0, 1024)), false, &mut segs, &mut dots);
        assert!(
            segs.iter().any(|s| s.a[1] == 50.0 || s.b[1] == 50.0),
            "envelope keeps the spike"
        );
        segs.clear();
        line(
            &ls,
            &LineStyle::default(),
            &ctx(6, (0, 1024)),
            false,
            &mut segs,
            &mut dots,
        );
        assert_eq!(
            segs.len(),
            15,
            "16 slots -> 15 segments, one value per slot"
        );
    }

    #[test]
    fn line_breaks_at_nan_and_steps_add_corners() {
        let ls = LineSeries::new(&[1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0]);
        let (mut segs, mut dots) = (Vec::new(), Vec::new());
        line(
            &ls,
            &LineStyle::default(),
            &ctx(0, (0, 6)),
            true,
            &mut segs,
            &mut dots,
        );
        assert_eq!(segs.len(), 1 + 2);
        assert!(dots.is_empty(), "no point markers unless requested");
        segs.clear();
        let st = LineStyle::default().steps().point_markers(3.0);
        line(&ls, &st, &ctx(0, (0, 6)), true, &mut segs, &mut dots);
        assert_eq!(segs.len(), 2 + 4, "each step adds a corner");
        assert_eq!(dots.len(), 2 + 3);
    }

    #[test]
    fn baseline_splits_at_crossing() {
        let ls = LineSeries::new(&[1.0, 3.0]);
        let (mut bands, mut segs) = (Vec::new(), Vec::new());
        baseline(
            &ls,
            &BaselineStyle::new(2.0),
            &ctx(0, (0, 2)),
            true,
            &mut bands,
            &mut segs,
            &mut Vec::new(),
        );
        assert_eq!(bands.len(), 2);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].b, [1.0, 2.0], "crossing at the midpoint");
        assert_ne!(segs[0].color, segs[1].color);
    }

    #[test]
    fn area_fills_to_floor() {
        let ls = LineSeries::new(&[1.0, 2.0, 3.0]);
        let (mut bands, mut segs) = (Vec::new(), Vec::new());
        let mut dots = Vec::new();
        let st = AreaStyle {
            line: LineStyle::default().point_markers(2.0),
            ..AreaStyle::default()
        };
        area(
            &ls,
            &st,
            &ctx(0, (0, 3)),
            true,
            &mut bands,
            &mut segs,
            &mut dots,
        );
        assert_eq!(dots.len(), 3, "area honours point markers");
        assert_eq!(bands.len(), 2);
        assert!(bands.iter().all(|b| b.base == -10.0));
    }

    #[test]
    fn histogram_keeps_largest_magnitude_and_colors() {
        let mut h = HistogramSeries::new(&[1.0, -9.0, 2.0, 3.0]);
        h.set_color(1, Rgba::rgb(1, 1, 1));
        h.set_color(3, Rgba::rgb(2, 2, 2));
        let mut out = Vec::new();
        histogram(&h, &HistogramStyle::default(), &ctx(2, (0, 4)), &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].min[1], -9.0);
        assert_eq!(
            out[0].color,
            Rgba::rgb(1, 1, 1),
            "colour of the bar that made the peak"
        );
    }

    #[test]
    fn log_map_skips_non_positive() {
        let s = OhlcSeries::new(vec![
            Bar::new(0, 1.0, 2.0, -1.0, 1.5, 0.0),
            Bar::new(1, 1.0, 2.0, 0.5, 1.5, 0.0),
        ]);
        let mut c = ctx(0, (0, 2));
        c.map = PriceMap::Log;
        let mut out = Vec::new();
        assert_eq!(candles(&s, &CandleStyle::default(), &c, &mut out), 2);
        assert_eq!(out.len(), 2, "bar with a negative low is skipped");
        assert!((PriceMap::Log.unmap(PriceMap::Log.map(42.0)) - 42.0).abs() < 1e-9);
    }
}
