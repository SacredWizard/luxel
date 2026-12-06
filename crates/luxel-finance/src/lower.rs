//! Lowering: turn the visible part of a series into GPU primitives.
//!
//! Every function takes a [`Lod`] (zoom level, visible window, precision
//! origin, price mapping) and appends instances to caller-owned buffers, so a
//! renderer can build each series' instances once and keep them on the GPU.

use luxel_core::{Band, BandGradient, Point, Rect, Segment, Shape};

use crate::style::{
    AreaStyle, BarStyle, BaselineStyle, CandleStyle, HistogramStyle, LineDash, LineLod, LineStyle,
    LineType,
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
    /// Mapped y below the low-price end of the visible pane: area fills
    /// extend down to it, and bases a mapping can't show (0 on a log
    /// scale) fall back to it.
    pub floor: f64,
    /// Mapped y beyond the high-price end of the visible pane (where area
    /// fills go on an inverted scale).
    pub ceil: f64,
    /// The scale is inverted (high prices at the bottom of the pane): area
    /// fills go to [`Lod::ceil`], baseline colours follow the screen (the
    /// top colours above the base line on screen) and markers above / below
    /// the bar anchor on its low / high, like lightweight-charts.
    pub inverted: bool,
    /// Pieces each bar gap of a [`LineType::Curved`] line is drawn with,
    /// when one point is drawn per bar (level 0). 1 (the default) draws
    /// straight segments; set it from the bar spacing with
    /// [`curve_steps_for`]. Other line types ignore it.
    pub curve_steps: u32,
}

impl Lod {
    pub fn new(level: usize, window: (usize, usize), origin: (f64, f64)) -> Self {
        Self {
            level,
            window,
            origin,
            map: PriceMap::Linear,
            floor: f64::NAN,
            ceil: f64::NAN,
            inverted: false,
            curve_steps: 1,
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
    /// Mapped y area fills extend to: the bottom of the pane on screen
    /// ([`Lod::floor`], or [`Lod::ceil`] when inverted).
    #[inline]
    pub fn fill_to(&self) -> f64 {
        if self.inverted { self.ceil } else { self.floor }
    }
    /// Bar position (fractional index) -> `f32` GPU x.
    #[inline]
    pub fn x(&self, index: f64) -> f32 {
        (index - self.origin.0) as f32
    }
}

/// Most pieces per bar gap a curved line is drawn with.
pub const MAX_CURVE_STEPS: u32 = 64;

/// [`Lod::curve_steps`] for a bar spacing of `bar_spacing_px` pixels: the
/// largest power of two that keeps each piece at least 2 px wide (so pieces
/// are 2-4 px wide, up to [`MAX_CURVE_STEPS`]), and 1 below 4 px.
///
/// Curves then stay within a pixel of the exact curve (about half a pixel
/// over most of each bucket) for data moving up to about 3 px per px, and a
/// window `W` px wide costs at most `W / 2` segments per curved line at any
/// zoom. It depends only on the x zoom, in power-of-two buckets, so it stays
/// the same while panning and while the y axis rescales and can be part of
/// a renderer's cache key. Spacing is in whatever pixel unit the caller
/// measures in (logical pixels give pieces twice as wide on a 2x display).
pub fn curve_steps_for(bar_spacing_px: f64) -> u32 {
    if bar_spacing_px.is_nan() || bar_spacing_px < 4.0 {
        return 1;
    }
    let n = (bar_spacing_px * 0.5).min(MAX_CURVE_STEPS as f64) as u32;
    1 << n.ilog2()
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

/// How the runs of one curved line are tessellated. Built only for a solid
/// [`LineType::Curved`] line at level 0 with `curve_steps > 1`; everything
/// else draws its runs as they are. (Dashes are phased per segment on the
/// GPU, which breaks them into fragments on a curve's short pieces, so
/// dashed curves are drawn straight for now.)
struct Curve {
    steps: u32,
    /// The point just before the window, and the x of the window's first
    /// point: it sets the start tangent of the run that starts there.
    before: Option<([f32; 2], f32)>,
    /// The point just after the window, and the x of the window's last point.
    after: Option<([f32; 2], f32)>,
}

impl Curve {
    fn new(series: &LineSeries, line_type: LineType, dash: LineDash, ctx: &Lod) -> Option<Self> {
        let p = series.pyramid();
        if line_type != LineType::Curved
            || dash != LineDash::Solid
            || ctx.curve_steps <= 1
            || level_slot(ctx.level, p.max_level()).0 != 0
        {
            return None;
        }
        let (first, items) = p.visible(0, ctx.window.0, ctx.window.1);
        let end = first + items.len();
        if items.is_empty() {
            return None;
        }
        // neighbours outside the window keep the edge tangents the same
        // whatever window the line is lowered for (panning, re-lowering)
        let base = p.base();
        let at = |i: usize| Some([ctx.x(i as f64 + 0.5), ctx.y(base.get(i)?.min)?]);
        let x_of = |i: usize| ctx.x(i as f64 + 0.5);
        Some(Self {
            steps: ctx.curve_steps.min(MAX_CURVE_STEPS),
            before: first.checked_sub(1).and_then(at).map(|n| (n, x_of(first))),
            after: at(end).map(|n| (n, x_of(end - 1))),
        })
    }
}

/// The polyline drawn for `run`: the run itself, or its curve (built in
/// `scratch`, reused across runs so there is no allocation per run).
fn drawn<'a>(
    curve: &Option<Curve>,
    run: &'a [[f32; 2]],
    scratch: &'a mut Vec<[f32; 2]>,
) -> &'a [[f32; 2]] {
    let Some(c) = curve else {
        return run;
    };
    // the window-edge neighbours only belong to the runs that reach the edge
    let before = c.before.filter(|b| run[0][0] == b.1).map(|b| b.0);
    let after = c
        .after
        .filter(|a| run[run.len() - 1][0] == a.1)
        .map(|a| a.0);
    scratch.clear();
    crate::curve::tessellate(run, before, after, c.steps, scratch);
    scratch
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
    let (curve, mut scratch) = (
        Curve::new(series, style.line_type, style.dash, ctx),
        Vec::new(),
    );
    for run in runs(&pts, style.line_type, ctx) {
        // point markers (below) stay on the data points of `run`
        for w in drawn(&curve, &run, &mut scratch).windows(2) {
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

/// Lower an area series: the line plus a gradient fill down to the bottom
/// of the pane ([`Lod::fill_to`]).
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
    let floor = (ctx.fill_to() - ctx.origin.1) as f32;
    let (curve, mut scratch) = (
        Curve::new(series, style.line.line_type, style.line.dash, ctx),
        Vec::new(),
    );
    for run in runs(&pts, style.line.line_type, ctx) {
        let first = bands.len();
        let top = drawn(&curve, &run, &mut scratch);
        luxel_core::prims::area(top, floor, style.top, style.bottom, bands);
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
    // one part of an edge, all on one side of the base
    // colours follow the screen: on an inverted scale values under the base
    // are drawn above it and take the top colours (as in lightweight-charts)
    let mut part = |p: [f32; 2], q: [f32; 2]| {
        let above = (p[1] + q[1] >= 2.0 * base) != ctx.inverted;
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
    };
    let (curve, mut scratch) = (
        Curve::new(series, style.line_type, style.dash, ctx),
        Vec::new(),
    );
    for run in runs(&pts, style.line_type, ctx) {
        if let (Some(r), true) = (style.point_markers, zoomed_in) {
            let step = if style.line_type == LineType::WithSteps {
                2
            } else {
                1
            };
            dots.extend(run.iter().step_by(step).map(|p| {
                let c = if (p[1] >= base) != ctx.inverted {
                    style.top_line
                } else {
                    style.bottom_line
                };
                Point::new(*p, c, r)
            }));
        }
        // a curve is monotone in each gap, so its pieces cross the base once,
        // in the gaps where the straight line does
        for w in drawn(&curve, &run, &mut scratch).windows(2) {
            let (a, b) = (w[0], w[1]);
            let (da, db) = (a[1] - base, b[1] - base);
            // split the edge at the crossing so each part is on one side
            if da * db < 0.0 {
                let t = da / (da - db);
                let m = [a[0] + (b[0] - a[0]) * t, base];
                part(a, m);
                part(m, b);
            } else {
                part(a, b);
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
    fn inverted_scales_fill_to_the_screen_bottom_and_flip_baseline_colours() {
        let ls = LineSeries::new(&[1.0, 3.0]);
        let mut inv = ctx(0, (0, 2));
        inv.ceil = 10.0;
        inv.inverted = true;
        let (mut bands, mut segs) = (Vec::new(), Vec::new());
        area(
            &ls,
            &AreaStyle::default(),
            &inv,
            false,
            &mut bands,
            &mut segs,
            &mut Vec::new(),
        );
        assert!(bands.iter().all(|b| b.base == 10.0), "fills toward ceil");
        // baseline: the part under the base takes the top colour when inverted
        let st = BaselineStyle {
            point_markers: Some(2.0),
            ..BaselineStyle::new(2.0)
        };
        let run = |c: &Lod| {
            let (mut bands, mut segs, mut dots) = (Vec::new(), Vec::new(), Vec::new());
            baseline(&ls, &st, c, true, &mut bands, &mut segs, &mut dots);
            (segs, dots)
        };
        let (plain, plain_dots) = run(&ctx(0, (0, 2)));
        let (flipped, flipped_dots) = run(&inv);
        assert_eq!(plain[0].color, st.bottom_line);
        assert_eq!(flipped[0].color, st.top_line);
        assert_eq!(flipped[1].color, st.bottom_line);
        assert_eq!(plain_dots[0].color, st.bottom_line);
        assert_eq!(flipped_dots[0].color, st.top_line);
        // a base the log scale can't show still falls back to the low side
        let mut log = inv;
        log.map = PriceMap::Log;
        assert_eq!(log.base_y(0.0), Some(-10.0));
    }

    #[test]
    fn dashed_curves_are_drawn_straight() {
        let ls = LineSeries::new(&[1.0, 3.0, 2.0, 5.0]);
        let mut c = ctx(0, (0, 4));
        c.curve_steps = 8;
        let count = |st: LineStyle| {
            let mut segs = Vec::new();
            line(&ls, &st, &c, false, &mut segs, &mut Vec::new());
            segs.len()
        };
        assert_eq!(count(LineStyle::default().curved()), 24);
        assert_eq!(
            count(LineStyle::default().curved().dash(LineDash::Dashed)),
            3
        );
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

/// The line, area and baseline lowering as they were before curved lines,
/// kept verbatim to check that Simple and WithSteps output is unchanged.
#[cfg(test)]
mod reference {
    use super::*;

    /// Lower a line series. Point markers are added only when `zoomed_in` (the
    /// caller knows the pixel spacing of points).
    pub(super) fn line(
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
    pub(super) fn area(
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
    pub(super) fn baseline(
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
}

#[cfg(test)]
mod curve_tests {
    use super::*;
    use crate::random_walk;

    /// Everything line, area and baseline lower, compared via `Debug`
    /// (which round-trips every `f32`, so equal text is equal bits).
    #[derive(Default)]
    struct Out {
        bands: Vec<Band>,
        segs: Vec<Segment>,
        dots: Vec<Point>,
    }

    impl Out {
        fn text(&self) -> String {
            format!("{:?}|{:?}|{:?}", self.bands, self.segs, self.dots)
        }
    }

    /// A random walk with NaN gaps (single and longer) and flat stretches.
    fn data(n: usize) -> LineSeries {
        let mut v: Vec<f64> = random_walk(n, 11).iter().map(|b| b.close).collect();
        for i in (0..n).step_by(97) {
            v[i] = f64::NAN;
        }
        for x in v.iter_mut().take(503).skip(500) {
            *x = f64::NAN;
        }
        for i in 300..310.min(n) {
            v[i] = v[299];
        }
        LineSeries::new(&v)
    }

    fn ctx(level: usize, window: (usize, usize), steps: u32) -> Lod {
        Lod {
            floor: 90.0,
            curve_steps: steps,
            ..Lod::new(level, window, (window.0 as f64, 100.0))
        }
    }

    fn lower_all(
        s: &LineSeries,
        st: &LineStyle,
        base: f64,
        ctx: &Lod,
        reference: bool,
    ) -> [Out; 3] {
        let (mut l, mut a, mut b) = (Out::default(), Out::default(), Out::default());
        let area_st = AreaStyle {
            line: *st,
            ..AreaStyle::default()
        };
        let base_st = BaselineStyle {
            line_type: st.line_type,
            dash: st.dash,
            point_markers: st.point_markers,
            ..BaselineStyle::new(base)
        };
        if reference {
            reference::line(s, st, ctx, true, &mut l.segs, &mut l.dots);
            let (bands, segs, dots) = (&mut a.bands, &mut a.segs, &mut a.dots);
            reference::area(s, &area_st, ctx, true, bands, segs, dots);
            let (bands, segs, dots) = (&mut b.bands, &mut b.segs, &mut b.dots);
            reference::baseline(s, &base_st, ctx, true, bands, segs, dots);
        } else {
            line(s, st, ctx, true, &mut l.segs, &mut l.dots);
            let (bands, segs, dots) = (&mut a.bands, &mut a.segs, &mut a.dots);
            area(s, &area_st, ctx, true, bands, segs, dots);
            let (bands, segs, dots) = (&mut b.bands, &mut b.segs, &mut b.dots);
            baseline(s, &base_st, ctx, true, bands, segs, dots);
        }
        [l, a, b]
    }

    fn assert_same(x: &[Out; 3], y: &[Out; 3], what: &str) {
        for (k, (p, q)) in x.iter().zip(y).enumerate() {
            assert!(p.text() == q.text(), "{what}: output {k} differs");
        }
    }

    fn styles(line_type: LineType) -> [LineStyle; 3] {
        let st = LineStyle::default().line_type(line_type);
        [
            st,
            st.point_markers(3.0).dash(crate::LineDash::Dashed),
            st.lod(LineLod::Envelope),
        ]
    }

    #[test]
    fn simple_and_steps_are_unchanged() {
        let s = data(2000);
        for lt in [LineType::Simple, LineType::WithSteps] {
            for st in styles(lt) {
                for level in [0, 1, 3] {
                    for steps in [1, 8] {
                        for window in [(0, 2000), (250, 777)] {
                            let c = ctx(level, window, steps);
                            assert_same(
                                &lower_all(&s, &st, 100.0, &c, false),
                                &lower_all(&s, &st, 100.0, &c, true),
                                &format!("{lt:?} level {level} steps {steps}"),
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn curved_is_straight_with_one_step_or_when_zoomed_out() {
        let s = data(2000);
        for (simple, curved) in styles(LineType::Simple)
            .into_iter()
            .zip(styles(LineType::Curved))
        {
            for (level, steps) in [(0, 1), (1, 8), (4, 16)] {
                let c = ctx(level, (100, 1500), steps);
                assert_same(
                    &lower_all(&s, &curved, 100.0, &c, false),
                    &lower_all(&s, &simple, 100.0, &c, true),
                    &format!("level {level} steps {steps}"),
                );
            }
        }
    }

    #[test]
    fn curved_counts_and_markers_on_data_points() {
        let v: Vec<f64> = random_walk(50, 3).iter().map(|b| b.close).collect();
        let s = LineSeries::new(&v);
        let c = ctx(0, (0, 50), 8);
        let curved = LineStyle::default().curved().point_markers(2.0);
        let simple = LineStyle::default().point_markers(2.0);
        let [l, a, b] = lower_all(&s, &curved, 1e9, &c, false);
        let [sl, sa, _] = lower_all(&s, &simple, 1e9, &c, true);
        assert_eq!(l.segs.len(), 49 * 8);
        assert_eq!(a.bands.len(), 49 * 8);
        assert_eq!(b.segs.len(), 49 * 8, "all below the base: no splits");
        assert_eq!(l.dots.len(), 50);
        assert_eq!(format!("{:?}", l.dots), format!("{:?}", sl.dots));
        assert_eq!(format!("{:?}", a.dots), format!("{:?}", sa.dots));
        // the curve passes through every data point exactly
        for (i, d) in l.dots.iter().enumerate() {
            let p = if i == 0 {
                l.segs[0].a
            } else {
                l.segs[i * 8 - 1].b
            };
            assert_eq!(p.map(f32::to_bits), d.pos.map(f32::to_bits));
        }
        for w in l.segs.windows(2) {
            assert_eq!(w[0].b, w[1].a, "a connected polyline");
        }
        // the fill's top edge is the stroke
        for (band, seg) in a.bands.iter().zip(&a.segs) {
            let edge = ([band.x[0], band.y[0]], [band.x[1], band.y[1]]);
            assert_eq!(edge, (seg.a, seg.b));
            assert!(band.x[0] < band.x[1]);
        }
    }

    #[test]
    fn curved_breaks_at_nan_with_straight_ends() {
        let s = LineSeries::new(&[1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0]);
        let st = LineStyle::default().curved().point_markers(3.0);
        let (mut segs, mut dots) = (Vec::new(), Vec::new());
        let c = Lod {
            curve_steps: 4,
            ..Lod::new(0, (0, 6), (0.0, 0.0))
        };
        line(&s, &st, &c, true, &mut segs, &mut dots);
        assert_eq!(segs.len(), 4 + 2 * 4);
        assert_eq!(dots.len(), 2 + 3);
        assert!(
            segs.iter().all(|s| s.b[0] <= 1.5 || s.a[0] >= 3.5),
            "nothing drawn across the gap"
        );
        // the two-point run is straight, and so is the ramp 3, 4, 5
        let on = |p: [f32; 2]| if p[0] <= 1.5 { p[0] + 0.5 } else { p[0] - 0.5 };
        for s in &segs {
            assert!((s.a[1] - on(s.a)).abs() < 1e-6 && (s.b[1] - on(s.b)).abs() < 1e-6);
        }
    }

    #[test]
    fn curved_window_edges_do_not_depend_on_the_window() {
        let s = data(1000);
        let st = LineStyle::default().curved();
        let lower = |window| {
            let c = Lod {
                curve_steps: 8,
                ..Lod::new(0, window, (0.0, 100.0))
            };
            let (mut segs, mut dots) = (Vec::new(), Vec::new());
            line(&s, &st, &c, false, &mut segs, &mut dots);
            segs.retain(|g| g.a[0] >= 100.5 && g.b[0] <= 199.5);
            assert!(segs.len() > 90 * 8);
            format!("{segs:?}")
        };
        let inner = lower((100, 200));
        assert_eq!(inner, lower((90, 210)));
        assert_eq!(inner, lower((0, 1000)));
    }

    #[test]
    fn curved_baseline_splits_where_the_curve_crosses() {
        // a curve crossing the base 1 several times, with a flat top
        let v = [2.0, 3.0, 0.5, 2.5, 4.0, 4.0, 1.5, 0.0, 0.25];
        let s = LineSeries::new(&v);
        let st = BaselineStyle {
            line_type: LineType::Curved,
            ..BaselineStyle::new(1.0)
        };
        let c = Lod {
            curve_steps: 16,
            ..Lod::new(0, (0, v.len()), (0.0, 0.0))
        };
        let lower = |st: &BaselineStyle| {
            let (mut bands, mut segs) = (Vec::new(), Vec::new());
            baseline(&s, st, &c, false, &mut bands, &mut segs, &mut Vec::new());
            (bands, segs)
        };
        let (bands, segs) = lower(&st);
        assert_eq!(bands.len(), segs.len());
        assert!(segs.len() > 8 * 16, "curved pieces, plus splits");
        for (b, g) in bands.iter().zip(&segs) {
            let top = g.color == st.top_line;
            for y in [g.a[1], g.b[1]] {
                assert!(if top { y >= 1.0 } else { y <= 1.0 }, "{g:?}");
            }
            assert_eq!(b.base, 1.0);
            let fill = if top {
                st.top_fill[0]
            } else {
                st.bottom_fill[1]
            };
            assert_eq!(b.color_top, fill);
        }
        for w in segs.windows(2) {
            assert_eq!(w[0].b, w[1].a, "split pieces stay connected");
        }
        // the colour changes in the same gaps as the straight line, on the base
        let switches = |segs: &[Segment]| -> Vec<usize> {
            let mut out = Vec::new();
            for w in segs.windows(2) {
                if w[0].color != w[1].color {
                    assert_eq!(w[0].b[1], 1.0, "colour changes on the base");
                    out.push((w[0].b[0] - 0.5).floor() as usize);
                }
            }
            out
        };
        assert_eq!(
            switches(&segs),
            switches(&lower(&BaselineStyle::new(1.0)).1)
        );
        assert_eq!(switches(&segs), vec![1, 2, 6]);
    }

    #[test]
    fn curve_steps_buckets() {
        assert_eq!(curve_steps_for(f64::NAN), 1);
        assert_eq!(curve_steps_for(3.99), 1);
        for (px, n) in [
            (4.0, 2),
            (7.9, 2),
            (8.0, 4),
            (16.0, 8),
            (32.0, 16),
            (64.0, 32),
        ] {
            assert_eq!(curve_steps_for(px), n, "{px}");
        }
        assert_eq!(curve_steps_for(1e9), MAX_CURVE_STEPS);
        let mut last = 1;
        for i in 0..2000 {
            let px = i as f64 * 0.25;
            let n = curve_steps_for(px);
            assert!(n >= last && n.is_power_of_two());
            assert!(n == 1 || n as f64 <= px / 2.0, "pieces at least 2 px wide");
            last = n;
        }
    }

    /// Distance from `p` to the segment `a`-`b`.
    fn dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
        let (d, v) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
        let l = d[0] * d[0] + d[1] * d[1];
        let t = if l > 0.0 {
            ((v[0] * d[0] + v[1] * d[1]) / l).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (v[0] - t * d[0]).hypot(v[1] - t * d[1])
    }

    #[test]
    fn curve_error_is_sub_pixel_at_realistic_slopes() {
        // In pixels (the tessellation commutes with per-axis scaling): bar
        // spacings just below each bucket's upper edge, the worst case of a
        // bucket, and data moving up to 3 px per px. Steeper data, e.g.
        // under an extreme vertical zoom, errs by up to a quarter of a piece.
        let shapes: [&dyn Fn(usize) -> f32; 4] = [
            &|i| if i % 2 == 0 { 1.0 } else { -1.0 },
            &|i| if i % 7 == 3 { 1.0 } else { 0.0 },
            &|i| [0.0, 0.3, 1.0, 1.0, 0.2, -1.0][i % 6],
            &|i| (i as f32 * 0.9).sin(),
        ];
        for w in [5.99, 7.99, 15.99, 31.99, 63.99, 127.9, 300.0] {
            let n = curve_steps_for(w);
            for (k, shape) in shapes.iter().enumerate() {
                for scale in [0.25, 1.0, 3.0] {
                    let amp = (scale * w) as f32;
                    let run: Vec<[f32; 2]> = (0..12)
                        .map(|i| [i as f32 * w as f32, shape(i) * amp])
                        .collect();
                    let mut poly = Vec::new();
                    crate::curve::tessellate(&run, None, None, n, &mut poly);
                    let mut worst = 0.0f32;
                    for i in 1..run.len() {
                        let (m0, m1) = crate::curve::gap_slopes(&run, i, None, None);
                        let (p0, p1) = (run[i - 1], run[i]);
                        let (gw, dy) = (p1[0] - p0[0], p1[1] - p0[1]);
                        let pieces = &poly[(i - 1) * n as usize..=i * n as usize];
                        for j in 0..=256 {
                            let t = j as f32 / 256.0;
                            let (t2, t3) = (t * t, t * t * t);
                            let y = p0[1]
                                + dy * (3.0 * t2 - 2.0 * t3)
                                + gw * (m0 * (t3 - 2.0 * t2 + t) + m1 * (t3 - t2));
                            let p = [p0[0] + gw * t, y];
                            let d = pieces
                                .windows(2)
                                .map(|q| dist(p, q[0], q[1]))
                                .fold(f32::INFINITY, f32::min);
                            worst = worst.max(d);
                        }
                    }
                    assert!(worst < 1.0, "spacing {w}, shape {k}, x{scale}: {worst} px");
                }
            }
        }
    }
}
