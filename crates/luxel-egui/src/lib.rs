//! # luxel-egui
//!
//! A ready-made financial chart widget for [egui] on top of luxel's GPU
//! renderer, with the series types of TradingView's lightweight-charts:
//! candlesticks, OHLC bars, line, area, baseline and histogram series, series
//! markers, price lines, a last-value line, an order-book heatmap layer and a
//! volume pane. Series can go in stacked panes, each with right, left and
//! overlay price scales in normal, logarithmic, percentage or indexed-to-100
//! mode. Pan/zoom, smoothly auto-fitting price axes, crosshair, hover/click
//! events and time-scale helpers are built in.
//!
//! ```ignore
//! // once, at startup (eframe with the wgpu renderer):
//! luxel_egui::install(cc.wgpu_render_state.as_ref().unwrap());
//!
//! // every frame:
//! let resp = Chart::new("btc", &series)            // candlesticks
//!     .line(&sma50, LineStyle::new(Rgba::rgb(255, 193, 7)))
//!     .markers(&trades)
//!     .price_line(PriceLine::new(entry, Rgba::rgb(255, 152, 0)).title("entry"))
//!     .volume(true)
//!     .pane(1).histogram(&macd, HistogramStyle::default())   // a pane below
//!     .show(ui, &mut self.chart_state);
//! if let Some(hit) = resp.clicked { /* hit.index, hit.time, hit.price */ }
//! ```

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Stamps for GPU uploads are unique per process, so a new `ChartState`
/// (or a second chart) can never reuse a stamp an old one left on the GPU.
static NEXT_STAMP: AtomicU64 = AtomicU64::new(1);

use egui::{Align2, Color32, FontId, Pos2, Rect as ERect, Sense, Ui};
use egui_wgpu::wgpu;
use luxel_core::{
    Band, Camera2D, GpuTransform, Heatmap, Point, Rect, Rgba, Segment, format_utc, heat,
    heat_light, lod_level_for, nice_step,
};
use luxel_finance::{
    AreaStyle, Bar, BarStyle, BaselineStyle, CandleStyle, HistogramSeries, HistogramStyle,
    LineDash, LineSeries, LineStyle, Lod, MarkerLabel, Markers, OhlcSeries, PriceLine, PriceMap,
    area, avg_volume, baseline, candles, histogram, hline, line, markers, ohlc_bars, price_lines,
    volume,
};
use luxel_gpu::{Layer, Renderer};

mod scale;
pub use scale::{DEFAULT_MARGIN, PriceScaleId, PriceScaleMode, PriceScaleOptions};
use scale::{SeriesMap, decimals, fit_with_margins};

// ---------------------------------------------------------------------------
// GPU plumbing
// ---------------------------------------------------------------------------

/// Shared GPU state stored in egui-wgpu's callback resources.
struct Resources {
    renderer: Renderer,
    /// Layer per (chart, layer slot) plus the stamp of the instances it holds.
    layers: HashMap<(egui::Id, u16), (Layer, u64)>,
}

/// Register luxel's GPU pipelines with egui-wgpu. Call once at startup.
pub fn install(rs: &egui_wgpu::RenderState) {
    let renderer = Renderer::new(&rs.device, rs.target_format, 1);
    rs.renderer.write().callback_resources.insert(Resources {
        renderer,
        layers: HashMap::new(),
    });
}

#[derive(Default)]
struct Instances {
    bands: Vec<Band>,
    rects: Vec<Rect>,
    segs: Vec<Segment>,
    pts: Vec<Point>,
}

impl Instances {
    fn count(&self) -> usize {
        self.bands.len() + self.rects.len() + self.segs.len() + self.pts.len()
    }
}

/// One pane drawn with one GPU callback: its layers in draw order, each with
/// the transform of the price scale it belongs to. Each layer carries its
/// latest instances and their stamp; `prepare` uploads only when the GPU
/// copy is older, so an upload can never be lost.
struct PaneCallback {
    id: egui::Id,
    layers: Vec<(u16, Arc<Instances>, GpuTransform)>,
    stamp: u64,
    /// Pane rectangle in points; the GPU viewport is the same rect rounded
    /// to whole pixels the way egui-wgpu rounds it.
    rect: ERect,
}

impl egui_wgpu::CallbackTrait for PaneCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        _enc: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(r) = res.get_mut::<Resources>() else {
            return Vec::new();
        };
        let Resources { renderer, layers } = r;
        let ppp = screen.pixels_per_point;
        let size = [
            (self.rect.max.x * ppp).round() - (self.rect.min.x * ppp).round(),
            (self.rect.max.y * ppp).round() - (self.rect.min.y * ppp).round(),
        ];
        for (slot, inst, transform) in &self.layers {
            let (layer, stamp) = layers
                .entry((self.id, *slot))
                .or_insert_with(|| (Layer::new(device, renderer), u64::MAX));
            if *stamp != self.stamp {
                layer.set_bands(device, queue, &inst.bands);
                layer.set_rects(device, queue, &inst.rects);
                layer.set_segments(device, queue, &inst.segs);
                layer.set_points(device, queue, &inst.pts);
                *stamp = self.stamp;
            }
            layer.set_view(queue, *transform, size);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        res: &egui_wgpu::CallbackResources,
    ) {
        let Some(r) = res.get::<Resources>() else {
            return;
        };
        for (slot, ..) in &self.layers {
            if let Some((layer, _)) = r.layers.get(&(self.id, *slot)) {
                r.renderer.draw(pass, layer);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Style
// ---------------------------------------------------------------------------

/// Visual options. Start from [`ChartStyle::dark`] or [`ChartStyle::light`].
#[derive(Clone, Debug)]
pub struct ChartStyle {
    pub background: Color32,
    pub grid: Color32,
    pub text: Color32,
    pub crosshair: Color32,
    /// Text on top of coloured axis labels.
    pub label_text: Color32,
    /// Response time (seconds) of the auto-fitting price/volume axes: a
    /// critically damped spring that follows the visible range smoothly
    /// without overshoot. 0 snaps instantly.
    pub y_smooth_secs: f32,
    /// Fraction of the plot height given to the volume pane.
    pub volume_fraction: f32,
    /// Heatmap cells below this normalised intensity are not drawn.
    pub heatmap_threshold: f32,
    /// Colour of a heatmap cell from its normalised intensity (0..1). The
    /// dark theme uses [`heat`], the light theme [`heat_light`].
    pub heatmap_colormap: fn(f32) -> Rgba,
    /// Candles per pixel before switching to a coarser LOD level.
    pub candles_per_px: f64,
    /// Empty bars kept to the right of the last bar by `scroll_to_real_time`
    /// and `fit_content`.
    pub right_offset: f64,
    /// When new bars arrive while the latest bar is in view, scroll so it
    /// stays in view (lightweight-charts' `shiftVisibleRangeOnNewBar`).
    pub follow_new_bars: bool,
}

impl ChartStyle {
    pub fn dark() -> Self {
        Self {
            background: Color32::from_rgb(18, 20, 26),
            grid: Color32::from_gray(38),
            text: Color32::from_gray(150),
            crosshair: Color32::from_gray(110),
            label_text: Color32::WHITE,
            y_smooth_secs: 0.12,
            volume_fraction: 0.2,
            heatmap_threshold: 0.12,
            heatmap_colormap: heat,
            candles_per_px: 0.25,
            right_offset: 5.0,
            follow_new_bars: true,
        }
    }
    pub fn light() -> Self {
        Self {
            background: Color32::from_rgb(252, 252, 251),
            grid: Color32::from_gray(232),
            text: Color32::from_gray(100),
            crosshair: Color32::from_gray(150),
            heatmap_colormap: heat_light,
            ..Self::dark()
        }
    }
}

impl Default for ChartStyle {
    fn default() -> Self {
        Self::dark()
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
struct CacheKey {
    level: usize,
    window: (usize, usize),
    content: u64,
    row_step: usize,
    /// Point markers are only built when zoomed in.
    zoomed_in: bool,
}

/// What a GPU layer draws.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Who {
    Heatmap,
    /// Index into [`Chart::placed`].
    Series(usize),
    /// Price lines, last-value line, markers.
    Overlay,
}

/// One built GPU layer: what it draws, where, and the lowering it used.
#[derive(Clone)]
struct CachedLayer {
    who: Who,
    pane: usize,
    slot: u16,
    /// `(bar index, lowering y)` subtracted before the `f32` conversion.
    origin: (f64, f64),
    /// Lowering-space y range fills and heatmap cells were cut to; the
    /// layers are rebuilt when the view leaves it. `None`: the layer was
    /// built empty (its scale had nothing in view).
    y_window: Option<(f64, f64)>,
    inst: Arc<Instances>,
}

/// Auto-fitting state of one price scale.
#[derive(Clone, Copy, Debug)]
struct ScaleState {
    lo: Spring,
    hi: Spring,
    /// The mapping of the scale's reference series (the main series for
    /// pane 0's right scale, else the first series on it) the springs'
    /// values are in.
    map: SeriesMap,
    /// Visible range in scale units.
    y: (f64, f64),
}

impl ScaleState {
    fn snapped(target: (f64, f64), map: SeriesMap) -> Self {
        Self {
            lo: Spring {
                x: target.0,
                v: 0.0,
            },
            hi: Spring {
                x: target.1,
                v: 0.0,
            },
            map,
            y: target,
        }
    }

    /// Move the springs into the units of `to`, so a percentage / indexed
    /// scale whose base changed (panning moved the first visible bar)
    /// keeps the reference series exactly where it was on screen.
    fn rebase(&mut self, to: SeriesMap) {
        let from = self.map;
        let slope = from.base.abs() / to.base.abs();
        for s in [&mut self.lo, &mut self.hi] {
            s.x = to.scale_of(from.price_of(s.x));
            s.v *= slope;
        }
        self.map = to;
    }
}

/// A coloured price-axis label and, for price lines, its title box.
struct AxisLabel {
    /// The box on the price axis (its vertical extent is used even when
    /// only a title is shown).
    rect: ERect,
    color: Rgba,
    text: Option<Arc<egui::Galley>>,
    title: Option<Arc<egui::Galley>>,
}

/// A critically damped spring (value + velocity) for smooth axis fitting.
#[derive(Clone, Copy, Debug, Default)]
struct Spring {
    x: f64,
    v: f64,
}

impl Spring {
    /// Advance toward `target` by `dt` seconds with response time `t`.
    /// Returns true while still moving. Exact for a constant target, so it
    /// is stable at any frame rate and never overshoots.
    fn step(&mut self, target: f64, dt: f64, t: f64, eps: f64) -> bool {
        if t <= 0.0 {
            *self = Spring { x: target, v: 0.0 };
            return false;
        }
        let w = 2.0 / t;
        let e = self.x - target;
        let decay = (-w * dt).exp();
        let tmp = (self.v + w * e) * dt;
        let e2 = (e + tmp) * decay;
        self.v = (self.v - w * tmp) * decay;
        self.x = target + e2;
        if e2.abs() < eps && self.v.abs() * 0.016 < eps {
            *self = Spring { x: target, v: 0.0 };
            false
        } else {
            true
        }
    }
}

/// Geometry of the last frame, for coordinate conversions.
#[derive(Clone, Copy, Debug)]
struct Geometry {
    /// The main pane (pane 0).
    price: ERect,
    ppp: f64,
    /// How the main series maps into its scale (pane 0, right).
    main_map: SeriesMap,
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            price: ERect::NOTHING,
            ppp: 0.0,
            main_map: SeriesMap::new(PriceScaleMode::Normal, 1.0),
        }
    }
}

/// Per-chart state that persists across frames.
#[derive(Clone)]
pub struct ChartState {
    /// Time range (`x`, shared by every pane) and the main price scale's
    /// visible range (`y`, pane 0's right scale, in its scale's units).
    pub cam: Camera2D,
    scales: HashMap<(usize, PriceScaleId), ScaleState>,
    vol: Option<Spring>,
    cache: Option<CacheKey>,
    layers: Vec<CachedLayer>,
    vol_layer: Arc<Instances>,
    stamp: u64,
    /// Bump (via [`ChartState::data_changed`]) to force rebuilding instances.
    pub generation: u64,
    /// Stats of the last frame.
    pub stats: FrameStats,
    placed: bool,
    pending: Option<Pending>,
    geom: Geometry,
    last_x: (f64, f64),
    /// Series length at the previous frame (to follow new bars).
    prev_n: usize,
    /// Pane heights set by dragging the separators (empty = the chart's).
    pane_stretch: Vec<f32>,
}

/// A camera request that needs the series length (applied on next show).
#[derive(Clone, Copy)]
enum Pending {
    FitContent,
    RealTime,
}

impl Default for ChartState {
    fn default() -> Self {
        Self {
            cam: Camera2D::new((0.0, 1.0), (0.0, 1.0), (1.0, 1.0)),
            scales: HashMap::new(),
            vol: None,
            cache: None,
            layers: Vec::new(),
            vol_layer: Arc::default(),
            stamp: 0,
            generation: 0,
            stats: FrameStats::default(),
            placed: false,
            pending: None,
            geom: Geometry::default(),
            last_x: (0.0, 0.0),
            prev_n: 0,
            pane_stretch: Vec::new(),
        }
    }
}

impl ChartState {
    /// Show the last `n` bars (plus a little right margin).
    pub fn show_last(&mut self, total: usize, n: usize) {
        self.cam.x = (
            total.saturating_sub(n) as f64,
            total as f64 + (n as f64 * 0.05).max(2.0),
        );
        self.snap_axes();
    }

    /// Show the whole series.
    pub fn show_all(&mut self, total: usize) {
        self.cam.x = (0.0, total.max(1) as f64);
        self.snap_axes();
    }

    /// Fit all bars on screen (with the style's right offset). Like
    /// lightweight-charts' `timeScale().fitContent()`.
    pub fn fit_content(&mut self) {
        self.placed = true;
        self.pending = Some(Pending::FitContent);
    }

    /// Scroll so the latest bar is visible, keeping the zoom. Like
    /// `timeScale().scrollToRealTime()`.
    pub fn scroll_to_real_time(&mut self) {
        self.pending = Some(Pending::RealTime);
        self.placed = true;
    }

    /// Visible range in bar positions (fractional indices), like
    /// `timeScale().getVisibleLogicalRange()`.
    pub fn visible_logical_range(&self) -> (f64, f64) {
        (self.cam.x.0 - 0.5, self.cam.x.1 - 0.5)
    }

    /// Set the visible range in bar positions.
    pub fn set_visible_logical_range(&mut self, from: f64, to: f64) {
        if to > from {
            self.cam.x = (from + 0.5, to + 0.5);
            self.placed = true;
            self.pending = None;
        }
    }

    /// Screen x (egui points) of a bar position, or `None` before the first frame.
    pub fn logical_to_x(&self, logical: f64) -> Option<f32> {
        (self.geom.ppp > 0.0).then(|| {
            self.geom.price.min.x + (self.cam.to_px(logical + 0.5, 0.0).0 / self.geom.ppp) as f32
        })
    }

    /// Bar position under a screen x (egui points).
    pub fn x_to_logical(&self, x: f32) -> Option<f64> {
        (self.geom.ppp > 0.0).then(|| {
            self.cam
                .from_px((x - self.geom.price.min.x) as f64 * self.geom.ppp, 0.0)
                .0
                - 0.5
        })
    }

    /// Screen y (egui points) of a price of the main series (pane 0's
    /// right price scale, in whatever mode it is in).
    pub fn price_to_y(&self, price: f64) -> Option<f32> {
        let y = self.geom.main_map.scale_of(price);
        (self.geom.ppp > 0.0 && y.is_finite())
            .then(|| self.geom.price.min.y + (self.cam.to_px(0.0, y).1 / self.geom.ppp) as f32)
    }

    /// Main-series price under a screen y (egui points).
    pub fn y_to_price(&self, y: f32) -> Option<f64> {
        (self.geom.ppp > 0.0).then(|| {
            let s = self
                .cam
                .from_px(0.0, (y - self.geom.price.min.y) as f64 * self.geom.ppp)
                .1;
            self.geom.main_map.price_of(s)
        })
    }

    fn snap_axes(&mut self) {
        self.pending = None; // the latest explicit camera call wins
        self.scales.clear(); // fit instantly on the next frame
        self.vol = None;
        self.placed = true;
    }

    /// Force rebuilding instances. Not needed after `push`/`update_last`
    /// (revisions are tracked); use it after replacing data wholesale.
    pub fn data_changed(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub lod_level: usize,
    pub instances: usize,
    pub rebuilt: bool,
    pub build_ms: f64,
    pub rebuilds: u64,
}

/// A point on the chart under the pointer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// Bar index of the (possibly aggregated) bar under the pointer.
    pub index: usize,
    /// Time of that bar (ms).
    pub time: i64,
    /// The bar (aggregated over the slot when zoomed out).
    pub bar: Bar,
    /// Pane under the pointer (0 = the main pane; `None` over the volume
    /// pane or the gaps between panes).
    pub pane: Option<usize>,
    /// Price at the pointer's height, in the hovered pane's main price scale
    /// (its right scale, or the left one if it has no right scale).
    pub price: Option<f64>,
    /// Bars aggregated into one candle at the current zoom.
    pub bars_per_candle: usize,
}

/// What happened this frame (the immediate-mode version of
/// lightweight-charts' click / crosshair-move / range-change subscriptions).
pub struct ChartResponse {
    pub response: egui::Response,
    /// Under the pointer (crosshair).
    pub hovered: Option<Hit>,
    /// Clicked this frame.
    pub clicked: Option<Hit>,
    /// The visible time range changed this frame (pan, zoom, scroll).
    pub visible_range_changed: bool,
}

// ---------------------------------------------------------------------------
// Chart builder
// ---------------------------------------------------------------------------

/// A series added to the chart. Drawn in the order added.
pub enum Series<'a> {
    Candles(&'a OhlcSeries, CandleStyle),
    Bars(&'a OhlcSeries, BarStyle),
    Line(&'a LineSeries, LineStyle),
    Area(&'a LineSeries, AreaStyle),
    Baseline(&'a LineSeries, BaselineStyle),
    Histogram(&'a HistogramSeries, HistogramStyle),
}

impl Series<'_> {
    fn revision(&self) -> (usize, u64) {
        match self {
            Series::Candles(s, _) | Series::Bars(s, _) => (s.len(), s.revision()),
            Series::Line(s, _) | Series::Area(s, _) | Series::Baseline(s, _) => {
                (s.len(), s.revision())
            }
            Series::Histogram(s, _) => (s.len(), s.revision()),
        }
    }

    fn style_debug(&self) -> String {
        match self {
            Series::Candles(_, s) => format!("{s:?}"),
            Series::Bars(_, s) => format!("{s:?}"),
            Series::Line(_, s) => format!("{s:?}"),
            Series::Area(_, s) => format!("{s:?}"),
            Series::Baseline(_, s) => format!("{s:?}"),
            Series::Histogram(_, s) => format!("{s:?}"),
        }
    }

    fn addr(&self) -> usize {
        match self {
            Series::Candles(s, _) | Series::Bars(s, _) => std::ptr::from_ref(*s) as usize,
            Series::Line(s, _) | Series::Area(s, _) | Series::Baseline(s, _) => {
                std::ptr::from_ref(*s) as usize
            }
            Series::Histogram(s, _) => std::ptr::from_ref(*s) as usize,
        }
    }

    fn len(&self) -> usize {
        self.revision().0
    }

    /// The value at bar `i` (close for OHLC series).
    fn value_at(&self, i: usize) -> Option<f64> {
        match self {
            Series::Candles(x, _) | Series::Bars(x, _) => x.bars().get(i).map(|b| b.close),
            Series::Line(x, _) | Series::Area(x, _) | Series::Baseline(x, _) => x.value(i),
            Series::Histogram(x, _) => x.value(i),
        }
    }

    /// (min, max) of the series' own values over `[s, e)`.
    fn data_range(&self, s: usize, e: usize) -> Option<(f64, f64)> {
        let e = e.min(self.len());
        match self {
            Series::Candles(x, _) | Series::Bars(x, _) => x.price_range(s, e),
            Series::Line(x, _) | Series::Area(x, _) | Series::Baseline(x, _) => x.range(s, e),
            Series::Histogram(x, _) => x.range(s, e),
        }
    }

    /// First finite value at or after bar `s` (searching to the end of the
    /// data): the base of percentage and indexed scales, like
    /// lightweight-charts' `firstValue`. A short scan covers the usual
    /// case; long NaN runs (late-starting series) take a binary search
    /// over the range pyramid, `O(log² n)`.
    fn first_value(&self, s: usize) -> Option<f64> {
        let n = self.len();
        let finite = |i: usize| self.value_at(i).filter(|v| v.is_finite());
        if let Some(v) = (s..n.min(s.saturating_add(64))).find_map(finite) {
            return Some(v);
        }
        // smallest k with a finite value in [s, k]
        let has = |k: usize| self.data_range(s, k + 1).is_some();
        if s >= n || !has(n - 1) {
            return None;
        }
        let (mut lo, mut hi) = (s, n - 1);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if has(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        (lo..n).find_map(finite)
    }

    /// Value range over `[s, e)` for autoscaling, including the base of
    /// baseline and histogram series, unless it can't be shown (a
    /// non-positive base on a log scale).
    fn range(&self, s: usize, e: usize, log: bool) -> Option<(f64, f64)> {
        let base = match self {
            Series::Baseline(_, st) => Some(st.base_value),
            Series::Histogram(_, st) => Some(st.base),
            _ => None,
        }
        .filter(|b| !log || *b > 0.0);
        let r = self.data_range(s, e)?;
        Some(base.map_or(r, |b| (r.0.min(b), r.1.max(b))))
    }
}

/// A series with the pane and price scale it is drawn in.
struct Placed<'a> {
    series: Series<'a>,
    pane: usize,
    scale: PriceScaleId,
}

/// The chart widget (builder).
///
/// A chart is a stack of panes sharing one time axis (pane 0 on top holds
/// the main series). Each pane has a right and a left price scale plus any
/// number of overlay scales, each autoscaling on its own; series go to the
/// pane and scale chosen with [`Chart::pane`] and [`Chart::scale`].
pub struct Chart<'a> {
    id: egui::Id,
    main: &'a OhlcSeries,
    /// How the main series is drawn (`None` = hidden). Pane 0, right scale.
    main_draw: Option<Series<'a>>,
    /// Additional series, in draw order after the main one.
    series: Vec<Placed<'a>>,
    /// Pane and scale that series added next go to.
    target: (usize, PriceScaleId),
    scales: Vec<((usize, PriceScaleId), PriceScaleOptions)>,
    stretch: Vec<(usize, f32)>,
    heatmap: Option<&'a Heatmap>,
    volume: bool,
    markers: Option<&'a Markers>,
    price_lines: Vec<PriceLine>,
    last_value: bool,
    style: ChartStyle,
    price_fmt: Option<&'a dyn Fn(f64) -> String>,
    time_fmt: Option<&'a dyn Fn(i64) -> String>,
}

impl<'a> Chart<'a> {
    /// A chart whose time axis (bar index -> time) comes from `main`, drawn
    /// as candlesticks unless changed with [`Chart::main`].
    pub fn new(id_salt: impl egui::AsId, main: &'a OhlcSeries) -> Self {
        Self {
            id: egui::Id::new(id_salt),
            main,
            main_draw: Some(Series::Candles(main, CandleStyle::default())),
            series: Vec::new(),
            target: (0, PriceScaleId::Right),
            scales: Vec::new(),
            stretch: Vec::new(),
            heatmap: None,
            volume: false,
            markers: None,
            price_lines: Vec::new(),
            last_value: true,
            style: ChartStyle::default(),
            price_fmt: None,
            time_fmt: None,
        }
    }

    /// Replace how the main series is drawn (`None` = hidden, e.g. to draw
    /// it yourself as a line or area of [`OhlcSeries::closes`]).
    pub fn main(mut self, how: Option<Series<'a>>) -> Self {
        self.main_draw = how;
        self
    }

    /// Every series with its pane and scale, in draw order: the main series
    /// (if drawn) first.
    fn placed(&self) -> impl Iterator<Item = (usize, PriceScaleId, &Series<'a>)> {
        let main = self.main_draw.iter().map(|s| (0, PriceScaleId::Right, s));
        main.chain(self.series.iter().map(|p| (p.pane, p.scale, &p.series)))
    }

    /// Draw the main series as OHLC bars.
    pub fn bars(self, style: BarStyle) -> Self {
        let main = self.main;
        self.main(Some(Series::Bars(main, style)))
    }

    /// Series added after this go to pane `index` (0 = the main pane; a new
    /// index adds panes below), on its right price scale.
    pub fn pane(mut self, index: usize) -> Self {
        self.target = (index, PriceScaleId::Right);
        self
    }

    /// Series added after this use price scale `id` of the current pane
    /// (until the next [`Chart::pane`] or `scale` call).
    pub fn scale(mut self, id: PriceScaleId) -> Self {
        self.target.1 = id;
        self
    }

    /// Options (mode, margins, visibility) of a price scale.
    pub fn price_scale(
        mut self,
        pane: usize,
        id: PriceScaleId,
        options: PriceScaleOptions,
    ) -> Self {
        self.scales.retain(|(k, _)| *k != (pane, id));
        self.scales.push(((pane, id), options));
        self
    }

    /// Relative height of a pane (default: 3 for pane 0, 1 for the others),
    /// like lightweight-charts' pane `stretchFactor`. Users can also drag
    /// the separators between panes.
    pub fn pane_stretch(mut self, pane: usize, factor: f32) -> Self {
        self.stretch.retain(|(p, _)| *p != pane);
        self.stretch.push((pane, factor.max(0.01)));
        self
    }

    /// Add any series to the current pane and price scale (drawn after
    /// those added before it).
    pub fn series(mut self, s: Series<'a>) -> Self {
        let (pane, scale) = self.target;
        self.series.push(Placed {
            series: s,
            pane,
            scale,
        });
        self
    }

    pub fn line(self, s: &'a LineSeries, style: LineStyle) -> Self {
        self.series(Series::Line(s, style))
    }

    pub fn area(self, s: &'a LineSeries, style: AreaStyle) -> Self {
        self.series(Series::Area(s, style))
    }

    pub fn baseline(self, s: &'a LineSeries, style: BaselineStyle) -> Self {
        self.series(Series::Baseline(s, style))
    }

    pub fn histogram(self, s: &'a HistogramSeries, style: HistogramStyle) -> Self {
        self.series(Series::Histogram(s, style))
    }

    /// Order-book / liquidity heatmap, drawn behind every series.
    pub fn heatmap(mut self, heatmap: &'a Heatmap) -> Self {
        self.heatmap = Some(heatmap);
        self
    }

    /// Volume pane under the price pane.
    pub fn volume(mut self, on: bool) -> Self {
        self.volume = on;
        self
    }

    /// Series markers (buy/sell arrows, events), drawn on top.
    pub fn markers(mut self, markers: &'a Markers) -> Self {
        self.markers = Some(markers);
        self
    }

    /// A horizontal price line with optional title and axis label.
    pub fn price_line(mut self, line: PriceLine) -> Self {
        self.price_lines.push(line);
        self
    }

    /// Dashed line + axis label at the last close of the main series (on by default).
    pub fn last_value(mut self, on: bool) -> Self {
        self.last_value = on;
        self
    }

    pub fn style(mut self, style: ChartStyle) -> Self {
        self.style = style;
        self
    }

    fn scale_options(&self, pane: usize, id: PriceScaleId) -> PriceScaleOptions {
        self.scales
            .iter()
            .find(|(k, _)| *k == (pane, id))
            .map_or_else(PriceScaleOptions::default, |(_, o)| *o)
    }

    fn pane_count(&self) -> usize {
        self.series
            .iter()
            .map(|p| p.pane + 1)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Price scales in use: pane 0's right scale, then every scale a series
    /// is on, each once.
    fn scales_in_use(&self) -> Vec<(usize, PriceScaleId)> {
        let mut keys = vec![(0, PriceScaleId::Right)];
        for (p, id, _) in self.placed() {
            if !keys.contains(&(p, id)) {
                keys.push((p, id));
            }
        }
        keys
    }

    /// Relative pane heights: dragged sizes if the pane count still matches,
    /// else the chart's (3 for pane 0, 1 for the others by default).
    fn stretches(&self, dragged: &[f32], panes: usize) -> Vec<f32> {
        if dragged.len() == panes {
            return dragged.to_vec();
        }
        (0..panes)
            .map(|i| {
                self.stretch
                    .iter()
                    .find(|(p, _)| *p == i)
                    .map_or(if i == 0 { 3.0 } else { 1.0 }, |(_, f)| *f)
            })
            .collect()
    }

    /// Custom price formatting for the axis, crosshair and labels.
    pub fn price_formatter(mut self, f: &'a dyn Fn(f64) -> String) -> Self {
        self.price_fmt = Some(f);
        self
    }

    /// Custom time formatting (Unix ms) for the time axis.
    pub fn time_formatter(mut self, f: &'a dyn Fn(i64) -> String) -> Self {
        self.time_fmt = Some(f);
        self
    }

    /// Hash of everything that goes into the instances besides the view.
    fn content_hash(&self, generation: u64) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (generation, self.volume, self.last_value).hash(&mut h);
        (
            std::ptr::from_ref(self.main) as usize,
            self.main.len(),
            self.main.revision(),
        )
            .hash(&mut h);
        for (pane, scale, s) in self.placed() {
            (s.addr(), s.revision(), s.style_debug(), pane, scale).hash(&mut h);
        }
        // log scales lower in log space
        for key in self.scales_in_use() {
            (key, self.scale_options(key.0, key.1).mode).hash(&mut h);
        }
        if let Some(hm) = self.heatmap {
            let id = (
                std::ptr::from_ref(hm) as usize,
                hm.rows(),
                hm.cols(),
                hm.x0(),
            );
            (
                id,
                hm.y0.to_bits(),
                hm.dy.to_bits(),
                hm.max_value().to_bits(),
            )
                .hash(&mut h);
            self.style.heatmap_threshold.to_bits().hash(&mut h);
            // colours are baked into the cached cells, so a theme switch
            // must rebuild them
            (self.style.heatmap_colormap as usize).hash(&mut h);
        }
        if let Some(m) = self.markers {
            (std::ptr::from_ref(m) as usize, m.len(), m.revision()).hash(&mut h);
        }
        format!("{:?}", self.price_lines).hash(&mut h);
        h.finish()
    }

    fn fmt_price(&self, p: f64, dec: usize) -> String {
        match self.price_fmt {
            Some(f) => f(p),
            None => format!("{p:.dec$}"),
        }
    }

    fn fmt_time(&self, t: i64) -> String {
        match self.time_fmt {
            Some(f) => f(t),
            None => format_utc(t),
        }
    }

    pub fn show(self, ui: &mut Ui, state: &mut ChartState) -> ChartResponse {
        let n = self.main.len();
        let style = &self.style;
        // scope the id to this ui so two charts with the same salt in
        // different places don't share GPU layers
        let id = ui.make_persistent_id(self.id);
        let full = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(full, Sense::click_and_drag());
        if n == 0 || full.width() < 80.0 || full.height() < 60.0 {
            return ChartResponse {
                response,
                hovered: None,
                clicked: None,
                visible_range_changed: false,
            };
        }
        if !state.placed {
            state.show_last(n, 300);
        }
        if let Some(p) = state.pending.take() {
            let w = state.cam.width();
            match p {
                Pending::FitContent => state.cam.x = (0.0, n as f64 + style.right_offset),
                Pending::RealTime => {
                    // before the first real frame the width is meaningless
                    let w = if state.geom.ppp > 0.0 && w >= 2.0 {
                        w
                    } else {
                        300.0
                    };
                    let end = n as f64 + style.right_offset;
                    state.cam.x = (end - w, end);
                }
            }
            state.snap_axes();
        }

        // --- layout: panes stacked over one time axis, volume at the bottom ---
        let (axis_w, axis_h, gap) = (70.0, 22.0, 4.0);
        let panes = self.pane_count();
        let placed: Vec<(usize, PriceScaleId, &Series<'a>)> = self.placed().collect();
        let scale_keys = self.scales_in_use();
        let axis_visible = |key: (usize, PriceScaleId)| {
            !matches!(key.1, PriceScaleId::Overlay(_))
                && scale_keys.contains(&key)
                && self.scale_options(key.0, key.1).visible
        };
        let left_axis = scale_keys
            .iter()
            .any(|k| k.1 == PriceScaleId::Left && axis_visible(*k));
        let body = ERect::from_min_max(
            Pos2::new(
                full.min.x + if left_axis { axis_w } else { 0.0 },
                full.min.y,
            ),
            Pos2::new(full.max.x - axis_w, full.max.y - axis_h),
        );
        let vol_h = if self.volume {
            (body.height() * style.volume_fraction).round()
        } else {
            0.0
        };
        let vol = ERect::from_min_max(Pos2::new(body.min.x, body.max.y - vol_h), body.max);
        let stack = ERect::from_min_max(
            body.min,
            Pos2::new(
                body.max.x,
                body.max.y - if self.volume { vol_h + gap } else { 0.0 },
            ),
        );
        let stretch = self.stretches(&state.pane_stretch, panes);
        let pane_rects = stack_panes(stack, &stretch, gap);
        let price = pane_rects[0];
        let ctx = ui.ctx().clone();
        let ppp = ctx.pixels_per_point() as f64;
        let size_px = |r: ERect| (r.width() as f64 * ppp, r.height() as f64 * ppp);
        state.cam.size_px = size_px(price);

        // --- pane separators: drag to resize the panes on either side ---
        let mut resizing = false;
        for i in 0..panes.saturating_sub(1) {
            let y = (pane_rects[i].max.y + pane_rects[i + 1].min.y) * 0.5;
            let r = ERect::from_min_max(
                Pos2::new(body.min.x, y - 3.0),
                Pos2::new(body.max.x, y + 3.0),
            );
            let sep = ui.interact(r, id.with(("pane-separator", i)), Sense::drag());
            if sep.hovered() || sep.dragged() {
                ctx.set_cursor_icon(egui::CursorIcon::ResizeRow);
            }
            if sep.dragged() {
                resizing = true;
                let total: f32 = stretch.iter().sum();
                let usable = (stack.height() - gap * (panes - 1) as f32).max(1.0);
                // a pane keeps at least 5% (or half the pair, if smaller)
                let min = (total * 0.05).min((stretch[i] + stretch[i + 1]) * 0.5);
                let (a, b) = (stretch[i], stretch[i + 1]);
                let d = (sep.drag_delta().y / usable * total).clamp(min - a, b - min);
                state.pane_stretch = stretch.clone();
                state.pane_stretch[i] = a + d;
                state.pane_stretch[i + 1] = b - d;
                ctx.request_repaint();
            }
        }

        // --- input: drag = pan, wheel/pinch = zoom at cursor, double-click = reset ---
        if response.dragged() && !resizing {
            state.cam.pan_px(response.drag_delta().x as f64 * ppp, 0.0);
        }
        if response.double_clicked() {
            state.show_last(n, 300);
        }
        if response.hovered() {
            let (scroll, zoom) = ctx.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            if scroll.x != 0.0 {
                state.cam.pan_px(scroll.x as f64 * ppp, 0.0);
            }
            let factor = (-(scroll.y as f64) * 0.003).exp() / zoom as f64;
            if (factor - 1.0).abs() > 1e-6 {
                // clamp the resulting width (never turn a zoom-out into a zoom-in)
                let w = state.cam.width();
                let min_w = 10.0f64.min(w);
                let max_w = (n as f64 * 1.2).max(10.0).max(w);
                let factor = (w * factor).clamp(min_w, max_w) / w;
                let anchor = response
                    .hover_pos()
                    .map(|p| (p.x - price.min.x) as f64 * ppp)
                    .unwrap_or(state.cam.size_px.0);
                state.cam.zoom_x_at(factor, anchor);
            }
        }
        // keep some data on screen
        let w = state.cam.width();
        if state.cam.x.1 < 1.0 {
            state.cam.x = (1.0 - w, 1.0);
        } else if state.cam.x.0 > n as f64 - 1.0 {
            state.cam.x = (n as f64 - 1.0, n as f64 - 1.0 + w);
        }
        if style.follow_new_bars
            && state.prev_n > 0
            && n > state.prev_n
            && state.cam.x.1 >= state.prev_n as f64 - 0.5
        {
            let d = (n - state.prev_n) as f64;
            state.cam.x = (state.cam.x.0 + d, state.cam.x.1 + d);
        }
        state.prev_n = n;
        let visible_range_changed = state.cam.x != state.last_x;
        state.last_x = state.cam.x;

        // --- visible range, LOD level ---
        let last = n - 1;
        let vis = (
            (state.cam.x.0.max(0.0) as usize).min(last),
            (state.cam.x.1.max(0.0).ceil() as usize).min(n),
        );
        let vis = (vis.0, vis.1.max(vis.0 + 1));
        // bars whose centre is on screen (for fitting; partly visible bars at
        // the edges would make the axis jump as they slide in and out)
        let fit = {
            let s = ((state.cam.x.0 - 0.5).ceil().max(0.0) as usize).min(last);
            let e = (((state.cam.x.1 - 0.5).floor() + 1.0).max(0.0) as usize).min(n);
            (s, e.max(s + 1))
        };
        let level = lod_level_for(
            state.cam.x_per_px(),
            style.candles_per_px,
            self.main.pyramid().max_level(),
        );
        let slot = 1usize << level;

        // --- how each series maps into its scale (percentage / indexed
        // scales rebase every series on its first visible value) ---
        // the base is the first value at or after the first (partly) visible
        // bar; a series without one (or with a zero base) is not shown on a
        // percentage / indexed scale
        let map_for = |key: (usize, PriceScaleId), base: &dyn Fn() -> Option<f64>| {
            let mode = self.scale_options(key.0, key.1).mode;
            match mode {
                PriceScaleMode::Percentage | PriceScaleMode::IndexedTo100 => base()
                    .filter(|b| *b != 0.0)
                    .map(|b| SeriesMap::new(mode, b)),
                _ => Some(SeriesMap::new(mode, 1.0)),
            }
        };
        let main_key = (0, PriceScaleId::Right);
        let main_map = map_for(main_key, &|| {
            self.main.bars()[vis.0..]
                .iter()
                .map(|b| b.close)
                .find(|c| c.is_finite())
        })
        .unwrap_or(SeriesMap::new(
            self.scale_options(0, PriceScaleId::Right).mode,
            1.0,
        ));
        let maps: Vec<Option<SeriesMap>> = placed
            .iter()
            .map(|(p, id, s)| map_for((*p, *id), &|| s.first_value(vis.0)))
            .collect();

        // --- smooth price scales: each springs toward the range of its series ---
        let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.1) as f64;
        let t = style.y_smooth_secs as f64;
        let mut animating = false;
        for &key in &scale_keys {
            let opts = self.scale_options(key.0, key.1);
            let log = opts.mode == PriceScaleMode::Logarithmic;
            let on_key = || {
                placed
                    .iter()
                    .zip(&maps)
                    .filter(move |((p, id, _), _)| (*p, *id) == key)
                    .filter_map(|((.., s), m)| m.map(|m| (*s, m)))
            };
            let mut range = on_key()
                .filter_map(|(s, m)| s.range(fit.0, fit.1, log).and_then(|r| scale_range(m, r)))
                .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
            if range.is_none() && key == main_key {
                range = self
                    .main
                    .price_range(fit.0, fit.1)
                    .and_then(|r| scale_range(main_map, r));
            }
            // the series whose units the springs are kept in
            let reference = if key == main_key {
                Some(main_map)
            } else {
                on_key().map(|(_, m)| m).next()
            };
            let (Some((lo, hi)), Some(reference)) = (range, reference) else {
                state.scales.remove(&key); // nothing to show: no axis
                continue;
            };
            let target = fit_with_margins(lo, hi, opts.margins);
            let eps = (target.1 - target.0) * 1e-4;
            let st = state
                .scales
                .entry(key)
                .or_insert_with(|| ScaleState::snapped(target, reference));
            if st.map.mode != reference.mode {
                // the springs hold values in the old units: snap
                *st = ScaleState::snapped(target, reference);
            } else if st.map != reference {
                st.rebase(reference);
            }
            animating |= st.lo.step(target.0, dt, t, eps);
            animating |= st.hi.step(target.1, dt, t, eps);
            st.y = if st.hi.x > st.lo.x {
                (st.lo.x, st.hi.x)
            } else {
                target
            };
        }
        if let Some(st) = state.scales.get(&main_key) {
            state.cam.y = st.y;
        }
        let main_y = state.cam.y;
        // visible range of a scale (`None`: nothing of it in view)
        let scale_y = |key: (usize, PriceScaleId)| {
            if key == main_key {
                Some(main_y)
            } else {
                state.scales.get(&key).map(|s| s.y)
            }
        };
        state.geom = Geometry {
            price,
            ppp,
            main_map,
        };

        // --- GPU layers: what each draws, on which pane and scale ---
        let mut specs: Vec<(Who, usize, PriceScaleId, Option<SeriesMap>)> = Vec::new();
        if self.heatmap.is_some() {
            specs.push((Who::Heatmap, 0, main_key.1, Some(main_map)));
        }
        for (i, ((p, id, _), m)) in placed.iter().zip(&maps).enumerate() {
            specs.push((Who::Series(i), *p, *id, *m));
        }
        specs.push((Who::Overlay, 0, main_key.1, Some(main_map)));
        // a layer's visible y range in the units it is lowered in (`None`:
        // not shown, e.g. no base on a percentage scale)
        let low_window = |m: Option<SeriesMap>, key: (usize, PriceScaleId)| {
            let (m, y) = (m?, scale_y(key)?);
            Some((m.scale_to_lowering(y.0), m.scale_to_lowering(y.1)))
        };

        // --- instance cache: rebuild only when level/window/content changes ---
        let content = self.content_hash(state.generation);
        let main_low = low_window(Some(main_map), main_key).unwrap_or(main_y);
        let row_step = self.heatmap.map_or(1, |hm| {
            let h = match main_map.lowering() {
                PriceMap::Log => main_low.1.exp() - main_low.0.exp(),
                PriceMap::Linear => main_low.1 - main_low.0,
            };
            let rows_per_px = (h / hm.dy) / state.cam.size_px.1.max(1.0);
            (rows_per_px / 0.5).ceil().max(1.0) as usize
        });
        let zoomed_in = state.cam.x_per_px() < 1.0 / 6.0;
        let fits = |k: &CacheKey| {
            k.level == level
                && k.zoomed_in == zoomed_in
                && k.content == content
                && k.row_step == row_step
                && vis.0 >= k.window.0
                && vis.1 <= k.window.1
                && state.layers.len() == specs.len()
                && state.layers.iter().zip(&specs).all(|(l, (who, p, id, m))| {
                    let inside = match (low_window(*m, (*p, *id)), l.y_window) {
                        (Some(w), Some(yw)) => w.0 >= yw.0 && w.1 <= yw.1,
                        (None, None) => true,
                        _ => false,
                    };
                    l.who == *who && inside
                })
        };
        let rebuilt = !state.cache.as_ref().is_some_and(fits);
        let mut marker_labels: Vec<MarkerLabel<'_>> = Vec::new();
        if rebuilt {
            let t0 = now_ms();
            let span = vis.1 - vis.0;
            let window = (
                vis.0.saturating_sub(span) / slot * slot,
                (vis.1 + span).min(n),
            );
            let mut layers: Vec<CachedLayer> = Vec::with_capacity(specs.len());
            for &(who, pane, scale, map) in &specs {
                let slot = match who {
                    Who::Heatmap => 0,
                    Who::Series(k) => 1 + k as u16,
                    Who::Overlay => u16::MAX,
                };
                let (Some(w), Some(map)) = (low_window(map, (pane, scale)), map) else {
                    layers.push(CachedLayer {
                        who,
                        pane,
                        slot,
                        origin: (window.0 as f64, 0.0),
                        y_window: None,
                        inst: Arc::default(),
                    });
                    continue;
                };
                // fills and heatmap cells are cut to 3x the visible height
                let h = w.1 - w.0;
                let y_window = (w.0 - h, w.1 + h);
                let origin = (window.0 as f64, (w.0 + w.1) * 0.5);
                let lod = Lod {
                    floor: y_window.0,
                    map: map.lowering(),
                    ..Lod::new(level, window, origin)
                };
                let mut inst = Instances::default();
                match who {
                    Who::Heatmap => {
                        let hm = self.heatmap.expect("heatmap spec");
                        let xr = (window.0 as f64, window.1 as f64);
                        // the colormap is a fn pointer: sample it once into a
                        // table so the per-cell loop does an inlined lookup
                        let lut: [Rgba; 256] =
                            std::array::from_fn(|i| (style.heatmap_colormap)(i as f32 / 255.0));
                        let color = |t: f32| lut[(t.clamp(0.0, 1.0) * 255.0 + 0.5) as usize];
                        let thr = style.heatmap_threshold;
                        match lod.map {
                            PriceMap::Linear => {
                                hm.cells(
                                    level,
                                    xr,
                                    y_window,
                                    row_step,
                                    origin,
                                    thr,
                                    color,
                                    &mut inst.rects,
                                );
                            }
                            PriceMap::Log => {
                                // cells come in prices; move their edges to log
                                let yw = (y_window.0.exp(), y_window.1.exp());
                                let o = (origin.0, 0.0);
                                hm.cells(level, xr, yw, row_step, o, thr, color, &mut inst.rects);
                                let to_log = |v: f32| (f64::from(v).ln() - origin.1) as f32;
                                inst.rects.retain(|r| r.min[1] > 0.0 && r.max[1] > 0.0);
                                for r in &mut inst.rects {
                                    r.min[1] = to_log(r.min[1]);
                                    r.max[1] = to_log(r.max[1]);
                                }
                            }
                        }
                    }
                    Who::Series(k) => match placed[k].2 {
                        Series::Candles(x, st) => {
                            candles(x, st, &lod, &mut inst.rects);
                        }
                        Series::Bars(x, st) => {
                            ohlc_bars(x, st, &lod, &mut inst.rects);
                        }
                        Series::Line(x, st) => {
                            line(x, st, &lod, zoomed_in, &mut inst.segs, &mut inst.pts)
                        }
                        Series::Area(x, st) => area(
                            x,
                            st,
                            &lod,
                            zoomed_in,
                            &mut inst.bands,
                            &mut inst.segs,
                            &mut inst.pts,
                        ),
                        Series::Baseline(x, st) => baseline(
                            x,
                            st,
                            &lod,
                            zoomed_in,
                            &mut inst.bands,
                            &mut inst.segs,
                            &mut inst.pts,
                        ),
                        Series::Histogram(x, st) => histogram(x, st, &lod, &mut inst.rects),
                    },
                    Who::Overlay => {
                        price_lines(&self.price_lines, &lod, &mut inst.segs);
                        if self.last_value
                            && let Some((v, c)) = self.last_point()
                        {
                            hline(
                                v,
                                c,
                                1.0,
                                LineDash::Dotted.pattern(1.0),
                                &lod,
                                &mut inst.segs,
                            );
                        }
                        if let Some(m) = self.markers {
                            markers(self.main, m, &lod, &mut inst.pts, &mut Vec::new());
                        }
                    }
                }
                layers.push(CachedLayer {
                    who,
                    pane,
                    slot,
                    origin,
                    y_window: Some(y_window),
                    inst: Arc::new(inst),
                });
            }
            let mut vol_inst = Instances::default();
            if self.volume {
                let cs = self.candle_style();
                let lod = Lod::new(level, window, (window.0 as f64, 0.0));
                volume(self.main, &cs, 150, &lod, &mut vol_inst.rects);
            }
            state.stats.instances =
                layers.iter().map(|l| l.inst.count()).sum::<usize>() + vol_inst.count();
            state.layers = layers;
            state.vol_layer = Arc::new(vol_inst);
            state.stamp = NEXT_STAMP.fetch_add(1, Ordering::Relaxed);
            state.cache = Some(CacheKey {
                level,
                window,
                content,
                row_step,
                zoomed_in,
            });
            state.stats.build_ms = now_ms() - t0;
            state.stats.rebuilds += 1;
        }
        let key = state.cache.unwrap();
        state.stats.lod_level = level;
        state.stats.rebuilt = rebuilt;
        // marker text: only when few enough markers are on screen to read
        // (hundreds of labels would just be clutter). The overlap pass starts
        // a little left of the screen (`labels_from`); if that lead-in holds
        // many off-screen markers it is skipped, so the per-frame work stays
        // bounded by a few hundred labels.
        if let Some(m) = self.markers
            && m.in_range(vis.0, vis.1).len() <= 200
        {
            let lead = labels_from(vis.0, state.cam.width(), slot);
            let start = if m.in_range(lead, vis.1).len() <= 400 {
                lead
            } else {
                vis.0 / slot * slot
            };
            let lod = Lod::new(level, (start, vis.1), (key.window.0 as f64, 0.0));
            markers(self.main, m, &lod, &mut Vec::new(), &mut marker_labels);
        }

        // volume pane fit: per-bar volume of bars on screen, same spring
        let mut vol_max = None;
        if self.volume {
            let (first, items) = self.main.pyramid().visible(level, fit.0, fit.1);
            let target = items
                .iter()
                .enumerate()
                .map(|(i, b)| avg_volume(self.main, level, first, i, b))
                .fold(0.0f64, f64::max)
                .max(1e-9)
                * 1.1;
            let spring = state.vol.get_or_insert(Spring { x: target, v: 0.0 });
            animating |= spring.step(target, dt, t, target * 1e-4);
            vol_max = Some(spring.x.max(1e-9));
        }
        if animating {
            ctx.request_repaint();
        }

        // --- background, grid, axes ---
        let painter = ui.painter_at(full);
        painter.rect_filled(body, 0.0, style.background);
        let font = FontId::monospace(11.0);
        let fmt = |p: f64, d: usize| self.fmt_price(p, d);
        let main_mode = main_map.mode;
        let y_of =
            |p: f64| price.min.y + (state.cam.to_px(0.0, main_map.scale_of(p)).1 / ppp) as f32;
        let text_of = |v: f64| {
            let y = main_map.scale_of(v);
            let dec = (value_decimals(main_mode, main_y, y) + 1).max(2);
            scale::label(main_mode, y, dec, &fmt)
        };
        let axis_labels = self.axis_labels(&painter, price, axis_w, &font, &y_of, &text_of);
        for (pi, rect) in pane_rects.iter().enumerate() {
            for side in [PriceScaleId::Right, PriceScaleId::Left] {
                let key = (pi, side);
                if !axis_visible(key) {
                    continue;
                }
                let mode = self.scale_options(pi, side).mode;
                let Some(y) = scale_y(key) else { continue };
                let cam = Camera2D::new(state.cam.x, y, size_px(*rect));
                let count = ((rect.height() / 40.0) as usize).clamp(2, 8);
                // grid from the right scale, or the left one if there is none
                let grid = side == PriceScaleId::Right || !axis_visible((pi, PriceScaleId::Right));
                let mut prev = f32::INFINITY;
                for (v, dec) in scale::ticks(mode, y.0, y.1, count) {
                    let sy = rect.min.y + (cam.to_px(0.0, v).1 / ppp) as f32;
                    if !(rect.min.y..=rect.max.y).contains(&sy) {
                        continue;
                    }
                    if grid {
                        painter.hline(rect.x_range(), sy, (1.0, style.grid));
                    }
                    // keep labels apart (log ticks can bunch up), inside their
                    // pane where it borders another, and hide a tick whose
                    // text would sit under a price/last-value label
                    let half = font.size * 0.5 + 1.0;
                    if (prev - sy).abs() < font.size + 4.0
                        || (pi > 0 && sy - half < rect.min.y)
                        || (pi + 1 < panes && sy + half > rect.max.y)
                        || (key == main_key
                            && axis_labels.iter().any(|l| {
                                l.text.is_some()
                                    && sy + half > l.rect.min.y
                                    && sy - half < l.rect.max.y
                            }))
                    {
                        continue;
                    }
                    prev = sy;
                    let (x, align) = match side {
                        PriceScaleId::Left => (body.min.x - 6.0, Align2::RIGHT_CENTER),
                        _ => (body.max.x + 6.0, Align2::LEFT_CENTER),
                    };
                    painter.text(
                        Pos2::new(x, sy),
                        align,
                        scale::label(mode, v, dec, &fmt),
                        font.clone(),
                        style.text,
                    );
                }
            }
        }
        let xstep =
            nice_step(state.cam.width(), (price.width() / 140.0).max(2.0) as usize).max(1.0);
        let mut i = (state.cam.x.0 / xstep).ceil() * xstep;
        while i <= state.cam.x.1 {
            if i >= 0.0 && (i as usize) < n {
                let x = price.min.x + (state.cam.to_px(i + 0.5, 0.0).0 / ppp) as f32;
                painter.vline(x, body.y_range(), (1.0, style.grid));
                let t = self.main.time_at(i as usize).unwrap_or_default();
                painter.text(
                    Pos2::new(x, body.max.y + 4.0),
                    Align2::CENTER_TOP,
                    self.fmt_time(t),
                    font.clone(),
                    style.text,
                );
            }
            i += xstep;
        }
        for w in pane_rects.windows(2) {
            painter.hline(
                body.x_range(),
                (w[0].max.y + w[1].min.y) * 0.5,
                (1.0, style.grid),
            );
        }
        if self.volume {
            painter.hline(body.x_range(), vol.min.y - gap * 0.5, (1.0, style.grid));
        }

        // --- GPU panes: every layer with the transform of its scale ---
        for (pi, rect) in pane_rects.iter().enumerate() {
            let layers: Vec<(u16, Arc<Instances>, GpuTransform)> = state
                .layers
                .iter()
                .zip(&specs)
                .filter(|(l, _)| l.pane == pi)
                .filter_map(|(l, (_, p, id, m))| {
                    let cam =
                        Camera2D::new(state.cam.x, low_window(*m, (*p, *id))?, size_px(*rect));
                    Some((l.slot, l.inst.clone(), cam.gpu_transform(l.origin)))
                })
                .collect();
            if layers.is_empty() {
                continue;
            }
            painter.add(egui_wgpu::Callback::new_paint_callback(
                *rect,
                PaneCallback {
                    id: id.with(("pane", pi)),
                    layers,
                    stamp: state.stamp,
                    rect: *rect,
                },
            ));
        }
        if let Some(vmax) = vol_max {
            let vcam = Camera2D::new(state.cam.x, (0.0, vmax), size_px(vol));
            painter.add(egui_wgpu::Callback::new_paint_callback(
                vol,
                PaneCallback {
                    id: id.with("volume"),
                    layers: vec![(
                        0,
                        state.vol_layer.clone(),
                        vcam.gpu_transform((key.window.0 as f64, 0.0)),
                    )],
                    stamp: state.stamp,
                    rect: vol,
                },
            ));
        }

        // --- marker text, price-line titles and axis labels ---
        let to_screen_x =
            |logical: f64| price.min.x + (state.cam.to_px(logical, 0.0).0 / ppp) as f32;
        let label_font = FontId::proportional(11.0);
        // Greedy in bar order: a label that would overlap one already placed
        // is dropped. The pass starts a little left of the screen at a
        // position aligned to a coarse grid (see `labels_from`), so which
        // labels win does not flicker while panning.
        let mut placed_text: Vec<ERect> = Vec::with_capacity(marker_labels.len());
        // text at the pane's edges is clipped, never drawn over the axes
        let pane_painter = painter.with_clip_rect(price);
        for l in &marker_labels {
            let pos = Pos2::new(to_screen_x(l.x), y_of(l.price) - l.offset_px / ppp as f32);
            if !pos.y.is_finite() {
                continue;
            }
            let anchor = if l.above {
                Align2::CENTER_BOTTOM
            } else {
                Align2::CENTER_TOP
            };
            // the overlap test uses an estimated size (no text layout for
            // labels that end up dropped or off screen)
            let size = egui::vec2(
                l.text.chars().count() as f32 * label_font.size * 0.6,
                label_font.size * 1.25,
            );
            let r = anchor.anchor_size(pos, size).expand(1.0);
            if placed_text.iter().rev().any(|q| q.intersects(r)) {
                continue;
            }
            placed_text.push(r);
            if price.intersects(r) {
                pane_painter.text(pos, anchor, l.text, label_font.clone(), to_color32(l.color));
            }
        }
        // axis labels (price lines + last value) and price-line titles, which
        // sit in the pane next to their axis label like lightweight-charts'
        for l in axis_labels {
            let fill = to_color32(l.color);
            if let Some(title) = l.title {
                let w = title.size().x + 10.0;
                let r = ERect::from_min_max(
                    Pos2::new(price.max.x - w, l.rect.min.y),
                    Pos2::new(price.max.x, l.rect.max.y),
                );
                painter.rect_filled(r, 2.0, fill);
                painter.galley(
                    Pos2::new(r.min.x + 5.0, r.min.y + 2.0),
                    title,
                    style.label_text,
                );
            }
            if let Some(text) = l.text {
                painter.rect_filled(l.rect, 2.0, fill);
                painter.galley(
                    Pos2::new(l.rect.min.x + 5.0, l.rect.min.y + 2.0),
                    text,
                    style.label_text,
                );
            }
        }

        // --- crosshair, OHLC readout, events ---
        let mut hovered = None;
        if let Some(p) = response.hover_pos().filter(|p| body.contains(*p)) {
            painter.hline(body.x_range(), p.y, (1.0, style.crosshair));
            painter.vline(p.x, body.y_range(), (1.0, style.crosshair));
            let dx = state.cam.from_px((p.x - price.min.x) as f64 * ppp, 0.0).0;
            let pane = pane_rects.iter().position(|r| r.contains(p));
            let mut hit_price = None;
            if let Some(pi) = pane {
                let rect = pane_rects[pi];
                for side in [PriceScaleId::Right, PriceScaleId::Left] {
                    let key = (pi, side);
                    let Some(y) = scale_keys.contains(&key).then(|| scale_y(key)).flatten() else {
                        continue;
                    };
                    let cam = Camera2D::new(state.cam.x, y, size_px(rect));
                    let v = cam.from_px(0.0, (p.y - rect.min.y) as f64 * ppp).1;
                    // the price under the pointer, from the first series on
                    // the pane's main scale (right, else left)
                    if hit_price.is_none() {
                        let map = if key == main_key {
                            Some(main_map)
                        } else {
                            placed
                                .iter()
                                .zip(&maps)
                                .find(|((pp, id, _), m)| (*pp, *id) == key && m.is_some())
                                .and_then(|(_, m)| *m)
                        };
                        hit_price = map.map(|m| m.price_of(v));
                    }
                    if !axis_visible(key) {
                        continue;
                    }
                    let mode = self.scale_options(pi, side).mode;
                    let (x, align) = match side {
                        PriceScaleId::Left => (body.min.x - 6.0, Align2::RIGHT_CENTER),
                        _ => (body.max.x + 6.0, Align2::LEFT_CENTER),
                    };
                    painter.text(
                        Pos2::new(x, p.y),
                        align,
                        scale::label(mode, v, value_decimals(mode, y, v) + 1, &fmt),
                        font.clone(),
                        style.text,
                    );
                }
            }
            if dx >= 0.0 && (dx as usize) < n {
                let lvl = self.main.pyramid().level(level);
                let si = ((dx as usize) / slot).min(lvl.len() - 1);
                let b = lvl[si];
                let d = (scale_decimals(PriceScaleMode::Normal, main_low_prices(main_map, main_y))
                    + 1)
                .max(2);
                painter.text(
                    price.min + egui::vec2(8.0, 8.0),
                    Align2::LEFT_TOP,
                    format!(
                        "{}  O {}  H {}  L {}  C {}  V {:.0}",
                        self.fmt_time(b.time),
                        self.fmt_price(b.open, d),
                        self.fmt_price(b.high, d),
                        self.fmt_price(b.low, d),
                        self.fmt_price(b.close, d),
                        b.volume
                    ),
                    font,
                    style.text,
                );
                hovered = Some(Hit {
                    index: si * slot,
                    time: b.time,
                    bar: b,
                    pane,
                    price: hit_price,
                    bars_per_candle: slot,
                });
            }
        }
        let clicked = if response.clicked() { hovered } else { None };
        ChartResponse {
            response,
            hovered,
            clicked,
            visible_range_changed,
        }
    }

    /// Price-axis labels (price lines and the last value) laid out top to
    /// bottom and stacked so they never overlap. Prices keep at least 2
    /// decimals even when ticks are whole numbers.
    fn axis_labels(
        &self,
        painter: &egui::Painter,
        price: ERect,
        axis_w: f32,
        font: &FontId,
        y_of: &dyn Fn(f64) -> f32,
        text_of: &dyn Fn(f64) -> String,
    ) -> Vec<AxisLabel> {
        let inside = |y: f32| (price.min.y..=price.max.y).contains(&y);
        let mut raw: Vec<(f32, Rgba, Option<String>, Option<String>)> = Vec::new();
        for pl in &self.price_lines {
            let y = y_of(pl.price);
            let title = (!pl.title.is_empty()).then(|| pl.title.clone());
            if inside(y) && (pl.axis_label || title.is_some()) {
                let text = pl.axis_label.then(|| text_of(pl.price));
                raw.push((y, pl.color, text, title));
            }
        }
        if self.last_value
            && let Some((v, c)) = self.last_point()
        {
            let y = y_of(v);
            if inside(y) {
                raw.push((y, c, Some(text_of(v)), None));
            }
        }
        raw.sort_by(|a, b| a.0.total_cmp(&b.0));
        let h = font.size + 6.0;
        let mut next_free = f32::NEG_INFINITY;
        raw.into_iter()
            .map(|(y, color, text, title)| {
                let top = (y - h / 2.0).max(next_free);
                next_free = top + h + 1.0;
                let lay =
                    |t: String| painter.layout_no_wrap(t, font.clone(), self.style.label_text);
                AxisLabel {
                    rect: ERect::from_min_size(
                        Pos2::new(price.max.x + 1.0, top),
                        egui::vec2(axis_w - 2.0, h),
                    ),
                    color,
                    text: text.map(lay),
                    title: title.map(lay),
                }
            })
            .collect()
    }

    /// The candle style of the main series (for volume colours).
    fn candle_style(&self) -> CandleStyle {
        match self.main_draw.as_ref() {
            Some(Series::Candles(_, st)) => *st,
            Some(Series::Bars(_, st)) => CandleStyle {
                up: st.up,
                down: st.down,
                ..Default::default()
            },
            _ => CandleStyle::default(),
        }
    }

    /// Last value and colour of the main series as drawn (`None` if hidden).
    fn last_point(&self) -> Option<(f64, Rgba)> {
        let b = *self.main.bars().last()?;
        let cs = self.candle_style();
        let last_of = |l: &LineSeries| l.len().checked_sub(1).and_then(|i| l.value(i));
        match self.main_draw.as_ref()? {
            Series::Candles(..) | Series::Bars(..) => {
                Some((b.close, if b.close >= b.open { cs.up } else { cs.down }))
            }
            Series::Line(l, st) => Some((last_of(l)?, st.color)),
            Series::Area(l, st) => Some((last_of(l)?, st.line.color)),
            Series::Baseline(l, st) => {
                let v = last_of(l)?;
                Some((
                    v,
                    if v >= st.base_value {
                        st.top_line
                    } else {
                        st.bottom_line
                    },
                ))
            }
            Series::Histogram(h, st) => {
                let i = h.len().checked_sub(1)?;
                Some((h.value(i)?, h.color_at(i).unwrap_or(st.color)))
            }
        }
        .filter(|(v, _)| v.is_finite())
    }
}

/// Split `stack` into pane rects (top to bottom) with heights proportional
/// to `stretch` and `gap` points between them.
fn stack_panes(stack: ERect, stretch: &[f32], gap: f32) -> Vec<ERect> {
    let total: f32 = stretch.iter().sum::<f32>().max(1e-6);
    let usable = (stack.height() - gap * stretch.len().saturating_sub(1) as f32).max(0.0);
    let mut y = stack.min.y;
    let last = stretch.len().saturating_sub(1);
    stretch
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let h = if i == last {
                stack.max.y - y
            } else {
                (usable * s / total).round()
            };
            let r = ERect::from_min_max(Pos2::new(stack.min.x, y), Pos2::new(stack.max.x, y + h));
            y += h + gap;
            r
        })
        .collect()
}

/// A series' price range `(lo, hi)` in its scale's units, or `None` if the
/// scale can't show it (no positive values on a log scale).
fn scale_range(m: SeriesMap, (lo, hi): (f64, f64)) -> Option<(f64, f64)> {
    let r = match m.mode {
        PriceScaleMode::Logarithmic => {
            if !(hi > 0.0) {
                return None;
            }
            // non-positive lows can't be drawn; keep a decade below the high
            let lo = if lo > 0.0 {
                lo.ln()
            } else {
                hi.ln() - std::f64::consts::LN_10
            };
            (lo, hi.ln())
        }
        _ => (m.scale_of(lo), m.scale_of(hi)),
    };
    (r.0.is_finite() && r.1.is_finite() && r.1 >= r.0).then_some(r)
}

/// Decimals of the tick step for a visible range `y` (scale units).
fn scale_decimals(mode: PriceScaleMode, y: (f64, f64)) -> usize {
    let span = match mode {
        PriceScaleMode::Logarithmic => y.1.exp() - y.0.exp(),
        _ => y.1 - y.0,
    };
    decimals(nice_step(span, 8))
}

/// Decimals for labelling scale value `v` with visible range `y`: from the
/// tick step, or on a log scale from the value's own magnitude (four
/// significant digits), since one step can't suit every decade.
fn value_decimals(mode: PriceScaleMode, y: (f64, f64), v: f64) -> usize {
    match mode {
        PriceScaleMode::Logarithmic if v.is_finite() => {
            (3.0 - v.exp().log10().floor()).clamp(0.0, 10.0) as usize
        }
        _ => scale_decimals(mode, y),
    }
}

/// The main scale's visible range as prices (for the OHLC readout).
fn main_low_prices(m: SeriesMap, y: (f64, f64)) -> (f64, f64) {
    (m.price_of(y.0), m.price_of(y.1))
}

/// Where the marker-label overlap pass starts: a quarter screen or more to
/// the left of the first visible bar, on a power-of-two grid (a multiple of
/// `slot`). The grid comes from the camera width in bars, which a pure pan
/// does not change, so the start only moves in coarse steps while panning
/// and the labels that win the overlap test stay the same.
fn labels_from(first: usize, width_bars: f64, slot: usize) -> usize {
    let grid = ((width_bars / 4.0).max(1.0) as usize)
        .next_power_of_two()
        .max(slot);
    first.saturating_sub(grid) / grid * grid
}

fn to_color32(c: Rgba) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), c.a())
}

#[cfg(not(target_arch = "wasm32"))]
fn now_ms() -> f64 {
    use std::sync::OnceLock;
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
        * 1000.0
}

#[cfg(target_arch = "wasm32")]
fn now_ms() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map(|p| p.now())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::{
        ChartState, ERect, Geometry, Pos2, PriceScaleMode, ScaleState, Series, SeriesMap, Spring,
        labels_from, scale_range, stack_panes,
    };
    use luxel_finance::{HistogramSeries, HistogramStyle, LineSeries, LineStyle};

    #[test]
    fn first_value_finds_late_starting_series() {
        // 10,000 NaNs (an indicator warm-up / a symbol listed later)
        let mut v = vec![f64::NAN; 10_000];
        v.extend([50.0, 51.0, 52.0]);
        let l = LineSeries::new(&v);
        let s = Series::Line(&l, LineStyle::default());
        assert_eq!(s.first_value(0), Some(50.0));
        assert_eq!(s.first_value(10_001), Some(51.0));
        assert_eq!(s.first_value(10_003), None);
        let empty = LineSeries::new(&[f64::NAN; 3]);
        assert_eq!(
            Series::Line(&empty, LineStyle::default()).first_value(0),
            None
        );
    }

    #[test]
    fn rebasing_keeps_the_reference_series_still() {
        // a percentage scale showing the series from base 100; panning moves
        // the base to 110: the springs follow so a price keeps its height
        let old = SeriesMap::new(PriceScaleMode::Percentage, 100.0);
        let new = SeriesMap::new(PriceScaleMode::Percentage, 110.0);
        let mut st = ScaleState::snapped((-5.0, 15.0), old);
        st.lo.v = 1.0;
        st.rebase(new);
        let frac = |m: SeriesMap, lo: f64, hi: f64, p: f64| (m.scale_of(p) - lo) / (hi - lo);
        let before = frac(old, -5.0, 15.0, 104.0);
        let after = frac(new, st.lo.x, st.hi.x, 104.0);
        assert!((before - after).abs() < 1e-12);
        assert!((st.lo.v - 100.0 / 110.0).abs() < 1e-12);
    }

    #[test]
    fn panes_stack_without_gaps_or_overlap() {
        let r = ERect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(100.0, 504.0));
        let p = stack_panes(r, &[3.0, 1.0, 1.0], 4.0);
        assert_eq!(p.len(), 3);
        assert_eq!(p[0].min.y, 0.0);
        assert_eq!(p[2].max.y, 504.0);
        for w in p.windows(2) {
            assert_eq!(w[1].min.y - w[0].max.y, 4.0);
        }
        assert!((p[0].height() - 3.0 * p[1].height()).abs() <= 1.0);
    }

    #[test]
    fn log_scales_ignore_non_positive_bases() {
        let h = HistogramSeries::new(&[1.0, 10.0, 100.0, 1000.0]);
        let s = Series::Histogram(&h, HistogramStyle::default());
        assert_eq!(s.range(0, 4, false), Some((0.0, 1000.0)), "base 0 merged");
        assert_eq!(s.range(0, 4, true), Some((1.0, 1000.0)), "not on log");
        let log = SeriesMap::new(PriceScaleMode::Logarithmic, 1.0);
        let r = scale_range(log, (1.0, 1000.0)).unwrap();
        assert!((r.0 - 0.0).abs() < 1e-12 && (r.1 - 1000f64.ln()).abs() < 1e-12);
        assert_eq!(scale_range(log, (-1.0, -0.5)), None);
    }

    #[test]
    fn marker_label_pass_start_is_stable_while_panning() {
        // panning by less than a grid step keeps the same start, and the
        // start is always a multiple of the slot, left of the view
        let slot = 8;
        assert_eq!(
            labels_from(10_000, 4_000.0, slot),
            labels_from(10_100, 4_000.0, slot)
        );
        // the grid depends on the camera width only, so fractional widths
        // near a power-of-two boundary do not flip it while panning
        for first in 1_000..1_200 {
            let s = labels_from(first, 130.5, 1);
            assert_eq!(s % 32, 0, "grid stays 32 at width 130.5");
        }
        for (first, w) in [(0, 50.0), (5, 900.0), (123_457, 6_544.3)] {
            let s = labels_from(first, w, slot);
            assert!(s <= first && s.is_multiple_of(slot), "{first} {w} -> {s}");
        }
    }

    #[test]
    fn logical_coordinates_match_lightweight_charts() {
        // bar i is centred at logical i
        let mut st = ChartState::default();
        st.cam.x = (10.0, 20.0);
        st.cam.size_px = (100.0, 100.0);
        st.geom = Geometry {
            price: ERect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(100.0, 100.0)),
            ppp: 1.0,
            ..Geometry::default()
        };
        assert_eq!(st.logical_to_x(9.5), Some(0.0));
        assert_eq!(st.x_to_logical(0.0), Some(9.5));
        assert_eq!(st.visible_logical_range(), (9.5, 19.5));
        st.set_visible_logical_range(0.0, 10.0);
        assert_eq!(st.visible_logical_range(), (0.0, 10.0));
        assert_eq!(
            ChartState::default().logical_to_x(1.0),
            None,
            "no geometry before first frame"
        );
    }

    #[test]
    fn spring_settles_without_overshoot() {
        let mut s = Spring { x: 0.0, v: 0.0 };
        let mut prev = 0.0;
        let mut frames = 0;
        while s.step(100.0, 1.0 / 120.0, 0.12, 0.01) {
            assert!(s.x <= 100.0 + 1e-9, "overshoot at {}", s.x);
            assert!(s.x >= prev - 1e-9, "not monotonic");
            prev = s.x;
            frames += 1;
            assert!(frames < 240, "did not settle within 2 s");
        }
        assert_eq!(s.x, 100.0);
    }

    #[test]
    fn spring_is_frame_rate_independent() {
        let run = |hz: f64| {
            let mut s = Spring { x: 0.0, v: 0.0 };
            for _ in 0..(hz * 0.1) as usize {
                s.step(1.0, 1.0 / hz, 0.12, 1e-9);
            }
            s.x
        };
        assert!((run(60.0) - run(240.0)).abs() < 1e-6);
    }
}
