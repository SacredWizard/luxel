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
    LastValue, LineDash, LineSeries, LineStyle, LineType, Lod, MarkerLabel, Markers, OhlcSeries,
    PriceLine, PriceLineSource, PriceMap, area, avg_volume, baseline, candles, curve_steps_for,
    histogram, hline, line, markers, ohlc_bars, price_lines, volume,
};
use luxel_gpu::{Layer, Renderer};

mod crosshair;
mod scale;
pub use crosshair::{CrosshairLine, CrosshairMarker, CrosshairMode, CrosshairOptions};
pub use scale::{DEFAULT_MARGIN, PriceScaleId, PriceScaleMode, PriceScaleOptions};
use scale::{SeriesMap, decimals, drag_scale, fit_with_margins, pan_scale};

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
    /// (slot, instances, transform, stamp of the instances)
    layers: Vec<(u16, Arc<Instances>, GpuTransform, u64)>,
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
        for (slot, inst, transform, new_stamp) in &self.layers {
            let (layer, stamp) = layers
                .entry((self.id, *slot))
                .or_insert_with(|| (Layer::new(device, renderer), u64::MAX));
            if *stamp != *new_stamp {
                layer.set_bands(device, queue, &inst.bands);
                layer.set_rects(device, queue, &inst.rects);
                layer.set_segments(device, queue, &inst.segs);
                layer.set_points(device, queue, &inst.pts);
                *stamp = *new_stamp;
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
    /// Text on coloured axis labels and label boxes; light fills (a
    /// yellow series, say) get black text instead, for contrast (as in
    /// lightweight-charts).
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
    /// Pieces per bar gap of curved lines (power-of-two zoom buckets).
    curve_steps: u32,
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

/// Fitting state of one price scale.
#[derive(Clone, Copy, Debug)]
struct ScaleState {
    lo: Spring,
    hi: Spring,
    /// The mapping of the scale's reference series (the main series for
    /// pane 0's right scale, else the first series on it) the springs'
    /// values are in.
    map: SeriesMap,
    /// Visible range in scale units (always `lo < hi`; an inverted scale
    /// flips only where it is drawn).
    y: (f64, f64),
    /// Autoscale in effect: the option, unless the axis was dragged since
    /// (lightweight-charts keeps one flag that both write).
    auto: bool,
    /// The `auto_scale` option last frame (a change of it applies once).
    opt_auto: bool,
    /// `invert_scale` last frame.
    inverted: bool,
    /// Margins above the high end and below the low end of the range last
    /// frame ([`PriceScaleOptions::range_margins`], clamped).
    margins: (f64, f64),
    /// Kept only because all its series are hidden (nothing to fit).
    frozen: bool,
}

/// [`PriceScaleOptions::range_margins`] clamped as the fit uses them.
fn clamped_margins(o: &PriceScaleOptions) -> (f64, f64) {
    let (a, b) = o.range_margins();
    ((a as f64).clamp(0.0, 0.45), (b as f64).clamp(0.0, 0.45))
}

impl ScaleState {
    fn snapped(target: (f64, f64), map: SeriesMap, opts: &PriceScaleOptions) -> Self {
        // percentage / indexed scales always start autoscaled (as
        // lightweight-charts' setMode does)
        let relative = matches!(
            map.mode,
            PriceScaleMode::Percentage | PriceScaleMode::IndexedTo100
        );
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
            auto: opts.auto_scale || relative,
            opt_auto: opts.auto_scale,
            inverted: opts.invert_scale,
            margins: clamped_margins(opts),
            frozen: false,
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

    /// Set the range by hand (axis drag, vertical pan): autoscale off.
    fn set_manual(&mut self, y: (f64, f64)) {
        if y.0.is_finite() && y.1.is_finite() && y.1 > y.0 && y != self.y {
            self.auto = false;
            self.lo = Spring { x: y.0, v: 0.0 };
            self.hi = Spring { x: y.1, v: 0.0 };
            self.y = y;
        }
    }

    /// One frame: follow `target` (the fitted range of the data in view,
    /// `None` if none) while autoscaling, else keep the manual range.
    /// Returns true while animating.
    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        target: Option<(f64, f64)>,
        reference: SeriesMap,
        opts: &PriceScaleOptions,
        overlay: bool,
        dt: f64,
        t: f64,
    ) -> bool {
        if opts.auto_scale != self.opt_auto {
            self.opt_auto = opts.auto_scale;
            self.auto = opts.auto_scale;
        }
        let relative = matches!(
            reference.mode,
            PriceScaleMode::Percentage | PriceScaleMode::IndexedTo100
        );
        if self.map.mode != reference.mode {
            // the springs hold values in the old units: refit (once, even
            // when manual, like lightweight-charts); percentage / indexed
            // scales autoscale again
            if let Some(target) = target {
                let auto = self.auto || relative;
                *self = ScaleState {
                    auto,
                    ..ScaleState::snapped(target, reference, opts)
                };
                self.opt_auto = opts.auto_scale;
            }
            return false;
        }
        if self.map != reference {
            self.rebase(reference);
        }
        if overlay {
            self.auto = true;
        }
        if opts.invert_scale != self.inverted {
            // the flip is instant; an autoscaled range with uneven margins
            // has a new target, which it takes at once too
            self.inverted = opts.invert_scale;
            if self.auto
                && let Some(target) = target
            {
                self.lo = Spring {
                    x: target.0,
                    v: 0.0,
                };
                self.hi = Spring {
                    x: target.1,
                    v: 0.0,
                };
            }
        }
        let m = clamped_margins(opts);
        if m != self.margins {
            // a manual range keeps the data window inside the margins
            // (lightweight-charts' price range) when they change or swap
            // sides (inversion); the margins stay at the screen edges
            if !self.auto {
                let (t, b) = self.margins;
                let s = self.hi.x - self.lo.x;
                let (ilo, ihi) = (self.lo.x + b * s, self.hi.x - t * s);
                let s2 = (ihi - ilo) / (1.0 - m.0 - m.1);
                let lo = ilo - m.1 * s2;
                if lo.is_finite() && s2.is_finite() && s2 > 0.0 {
                    self.lo.x = lo;
                    self.hi.x = lo + s2;
                }
            }
            self.margins = m;
        }
        let mut animating = false;
        if self.auto
            && let Some(target) = target
        {
            let eps = (target.1 - target.0) * 1e-4;
            animating |= self.lo.step(target.0, dt, t, eps);
            animating |= self.hi.step(target.1, dt, t, eps);
            self.y = if self.hi.x > self.lo.x {
                (self.lo.x, self.hi.x)
            } else {
                target
            };
        } else {
            self.lo.v = 0.0;
            self.hi.v = 0.0;
            if self.hi.x > self.lo.x {
                self.y = (self.lo.x, self.hi.x);
            }
        }
        animating
    }
}

/// A coloured price-axis label and, for price lines, its title box.
struct AxisLabel {
    /// Pane and axis side (left or right) it is on.
    group: (usize, PriceScaleId),
    /// The box on the price axis (its vertical extent is used even when
    /// only a title is shown).
    rect: ERect,
    /// Box colour (opaque).
    fill: Color32,
    text: Option<Arc<egui::Galley>>,
    title: Option<Arc<egui::Galley>>,
}

/// An axis label before layout: its group (pane, side), the y it points
/// at, colour, value text and title.
type RawLabel<'t> = (
    (usize, PriceScaleId),
    f32,
    Rgba,
    Option<String>,
    Option<&'t str>,
);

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
    /// Pane 0's right scale is inverted.
    main_inverted: bool,
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            price: ERect::NOTHING,
            ppp: 0.0,
            main_map: SeriesMap::new(PriceScaleMode::Normal, 1.0),
            main_inverted: false,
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
    /// Autoscale turned on/off through the API, applied next frame.
    auto_requests: Vec<((usize, PriceScaleId), bool)>,
    /// Scales dropped while autoscaling against their options (turned on
    /// at run time), to autoscale again when they come back; forgotten
    /// with the scale once no series uses it.
    kept_auto: Vec<(usize, PriceScaleId)>,
    /// An axis being dragged to scale it.
    axis_drag: Option<AxisDrag>,
    /// Price lines following the last bar in view: per series index, a
    /// hash of what they show, their instances and stamp.
    live: Vec<(usize, u64, Arc<Instances>, u64)>,
}

/// A drag on an axis (lightweight-charts' `axisPressedMouseMove`).
#[derive(Clone, Copy, Debug)]
enum AxisDrag {
    /// Price axis of a scale: pointer height above the pane bottom at the
    /// press and the scale's range then.
    Price {
        key: (usize, PriceScaleId),
        mode: PriceScaleMode,
        start: f32,
        snap: (f64, f64),
    },
    /// Time axis: pointer x (from the pane's left edge) at the press and
    /// the visible width then.
    Time { start: f32, width: f64 },
}

/// A camera request that needs the series length (applied on next show).
#[derive(Clone, Copy)]
enum Pending {
    FitContent,
    RealTime,
    ResetTime,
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
            auto_requests: Vec::new(),
            kept_auto: Vec::new(),
            axis_drag: None,
            live: Vec::new(),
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
        let cam = self.cam.invert_y(self.geom.main_inverted);
        (self.geom.ppp > 0.0 && y.is_finite())
            .then(|| self.geom.price.min.y + (cam.to_px(0.0, y).1 / self.geom.ppp) as f32)
    }

    /// Main-series price under a screen y (egui points).
    pub fn y_to_price(&self, y: f32) -> Option<f64> {
        (self.geom.ppp > 0.0).then(|| {
            let s = self
                .cam
                .invert_y(self.geom.main_inverted)
                .from_px(0.0, (y - self.geom.price.min.y) as f64 * self.geom.ppp)
                .1;
            self.geom.main_map.price_of(s)
        })
    }

    /// Whether a price scale fits the data in view (lightweight-charts'
    /// `priceScale(id).options().autoScale`). `true` for a scale not shown
    /// yet (until its first frame decides from its options).
    pub fn auto_scale(&self, pane: usize, id: PriceScaleId) -> bool {
        if let Some((_, on)) = self.auto_requests.iter().find(|(k, _)| *k == (pane, id)) {
            return *on;
        }
        if self.kept_auto.contains(&(pane, id)) {
            return true;
        }
        self.scales.get(&(pane, id)).is_none_or(|s| s.auto)
    }

    /// Turn autoscale of a price scale on or off (lightweight-charts'
    /// `priceScale(id).setAutoScale`). Off keeps the current range, which
    /// the price axis and the pane then move by dragging.
    pub fn set_auto_scale(&mut self, pane: usize, id: PriceScaleId, on: bool) {
        self.auto_requests.retain(|(k, _)| *k != (pane, id));
        self.kept_auto.retain(|k| *k != (pane, id));
        self.auto_requests.push(((pane, id), on));
    }

    /// Fit a price scale to the data again (double-click on its axis).
    pub fn reset_price_scale(&mut self, pane: usize, id: PriceScaleId) {
        self.set_auto_scale(pane, id, true);
    }

    /// Back to the default zoom at the latest bars (double-click on the
    /// time axis; lightweight-charts' `timeScale().resetTimeScale()`).
    pub fn reset_time_scale(&mut self) {
        self.pending = Some(Pending::ResetTime);
        self.placed = true;
    }

    /// Forget a scale's state; an autoscale turned on at run time (that
    /// its options don't give) is kept for when it comes back.
    fn drop_scale(&mut self, key: (usize, PriceScaleId)) {
        if let Some(s) = self.scales.remove(&key)
            && s.auto
            && !s.opt_auto
            && !self.auto_requests.iter().any(|(k, _)| *k == key)
            && !self.kept_auto.contains(&key)
        {
            self.kept_auto.push(key);
        }
    }

    fn snap_axes(&mut self) {
        self.pending = None; // the latest explicit camera call wins
        // autoscaled scales fit instantly on the next frame; manual ranges
        // stay (a time-scale change leaves them alone, as in lightweight-charts)
        let auto: Vec<_> = self
            .scales
            .iter()
            .filter(|(_, s)| s.auto && !s.frozen)
            .map(|(k, _)| *k)
            .collect();
        for key in auto {
            self.drop_scale(key);
        }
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
    /// (its right scale if shown, else its left one, else the scale of its
    /// first series).
    pub price: Option<f64>,
    /// Price at the crosshair's horizontal line on that scale: the pointer's
    /// price, or the value the magnet snapped to
    /// ([`CrosshairMode::Magnet`]).
    pub crosshair_price: Option<f64>,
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

    /// The last finite value at or before bar `i` and its index (searching
    /// back to the start: a short scan, then a binary search over the range
    /// pyramid for long `NaN` runs, `O(log² n)`).
    fn last_value_at_or_before(&self, i: usize) -> Option<(usize, f64)> {
        let n = self.len();
        let i = i.min(n.checked_sub(1)?);
        let finite = |k: usize| self.value_at(k).filter(|v| v.is_finite()).map(|v| (k, v));
        if let Some(r) = (i.saturating_sub(63)..=i).rev().find_map(finite) {
            return Some(r);
        }
        // largest k with a finite value in [k, i]
        let has = |k: usize| self.data_range(k, i + 1).is_some();
        if !has(0) {
            return None;
        }
        let (mut lo, mut hi) = (0, i);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if has(mid) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        (0..=lo).rev().find_map(finite)
    }

    /// What is drawn for the slot holding bar `i` at LOD `level` (each
    /// series capped at its own coarsest level): the slot's first bar and
    /// centre (bar position), its open / high / low / close (the value
    /// four times for single-value series) and the value a magnet snaps to
    /// (the close, the line's value, the histogram column).
    fn slot_values(&self, level: usize, i: usize) -> Option<(usize, f64, [f64; 4], f64)> {
        let slot_of = |max: usize| {
            let k = level.min(max);
            (k, 1usize << k)
        };
        let (start, slot, vals) = match self {
            Series::Candles(x, _) | Series::Bars(x, _) => {
                let (k, slot) = slot_of(x.pyramid().max_level());
                let b = x.pyramid().level(k).get(i >> k)?;
                ((i >> k) << k, slot, [b.open, b.high, b.low, b.close])
            }
            Series::Line(x, _) | Series::Area(x, _) | Series::Baseline(x, _) => {
                let (k, slot) = slot_of(x.pyramid().max_level());
                let start = (i >> k) << k;
                // the slot's last finite value (what a line draws there)
                let base = x.pyramid().base();
                let end = (start + slot).min(base.len());
                let v = base
                    .get(start..end)?
                    .iter()
                    .rev()
                    .map(|m| m.min)
                    .find(|v| v.is_finite())?;
                (start, slot, [v; 4])
            }
            Series::Histogram(x, st) => {
                let (k, slot) = slot_of(x.pyramid().max_level());
                let pk = x.pyramid().level(k).get(i >> k)?;
                let v = if (pk.max - st.base).abs() >= (pk.min - st.base).abs() {
                    pk.max
                } else {
                    pk.min
                };
                ((i >> k) << k, slot, [v; 4])
            }
        };
        vals[3]
            .is_finite()
            .then_some((start, start as f64 + slot as f64 * 0.5, vals, vals[3]))
    }

    /// The series' colour at bar `i` showing value `v` (lightweight-charts'
    /// bar colour: up / down for candles and bars, the line colour, the
    /// side of the base for baselines).
    fn bar_color(&self, i: usize, v: f64) -> Rgba {
        match self {
            Series::Candles(x, st) => match x.bars().get(i) {
                Some(b) if b.close < b.open => st.down,
                _ => st.up,
            },
            Series::Bars(x, st) => match x.bars().get(i) {
                Some(b) if b.close < b.open => st.down,
                _ => st.up,
            },
            Series::Line(_, st) => st.color,
            Series::Area(_, st) => st.line.color,
            Series::Baseline(_, st) => {
                if v >= st.base_value {
                    st.top_line
                } else {
                    st.bottom_line
                }
            }
            Series::Histogram(h, st) => h.color_at(i).unwrap_or(st.color),
        }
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

/// Which axes react to the pointer (lightweight-charts'
/// `handleScale.axisPressedMouseMove` and `axisDoubleClickReset`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisInteraction {
    /// Price axes (each pane's left and right scale).
    pub price: bool,
    /// The time axis.
    pub time: bool,
}

impl AxisInteraction {
    pub const ALL: Self = Self {
        price: true,
        time: true,
    };
    pub const NONE: Self = Self {
        price: false,
        time: false,
    };
}

impl Default for AxisInteraction {
    fn default() -> Self {
        Self::ALL
    }
}

/// Options every series has (lightweight-charts' `SeriesOptionsCommon`).
/// Set them for the series added last with [`Chart::title`],
/// [`Chart::visible`], [`Chart::last_value_options`],
/// [`Chart::crosshair_marker`] or [`Chart::series_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeriesOptions<'a> {
    /// Shown in a box in the pane next to the series' last-value label on
    /// its price axis (empty: none).
    pub title: &'a str,
    /// A hidden series keeps its pane and scale (the layout doesn't move)
    /// but is not drawn, not autoscaled and has no labels, markers or
    /// crosshair snapping; for the main series that includes its markers
    /// and price lines.
    pub visible: bool,
    /// Last-value label and price line. Off for added series by default
    /// ([`LastValue::HIDDEN`]); the main series has a label and a dotted
    /// line.
    pub last_value: LastValue,
    /// The dot the crosshair draws on line, area and baseline series (when
    /// [`CrosshairOptions::series_markers`] is on).
    pub crosshair_marker: CrosshairMarker,
}

impl Default for SeriesOptions<'_> {
    fn default() -> Self {
        Self {
            title: "",
            visible: true,
            last_value: LastValue::HIDDEN,
            crosshair_marker: CrosshairMarker::default(),
        }
    }
}

impl<'a> SeriesOptions<'a> {
    pub fn title(mut self, title: &'a str) -> Self {
        self.title = title;
        self
    }
    pub fn visible(mut self, on: bool) -> Self {
        self.visible = on;
        self
    }
    pub fn last_value(mut self, last_value: LastValue) -> Self {
        self.last_value = last_value;
        self
    }
    pub fn crosshair_marker(mut self, marker: CrosshairMarker) -> Self {
        self.crosshair_marker = marker;
        self
    }
}

/// A series with the pane and price scale it is drawn in.
struct Placed<'a> {
    series: Series<'a>,
    pane: usize,
    scale: PriceScaleId,
    opts: SeriesOptions<'a>,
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
    /// Options of the main series.
    main_opts: SeriesOptions<'a>,
    crosshair: CrosshairOptions,
    style: ChartStyle,
    price_fmt: Option<&'a dyn Fn(f64) -> String>,
    time_fmt: Option<&'a dyn Fn(i64) -> String>,
    axis_drag_scale: AxisInteraction,
    axis_double_click_reset: AxisInteraction,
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
            main_opts: SeriesOptions {
                last_value: LastValue {
                    dash: LineDash::Dotted,
                    ..LastValue::default()
                },
                ..SeriesOptions::default()
            },
            crosshair: CrosshairOptions::default(),
            style: ChartStyle::default(),
            price_fmt: None,
            time_fmt: None,
            axis_drag_scale: AxisInteraction::ALL,
            axis_double_click_reset: AxisInteraction::ALL,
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

    /// Options of each series of [`Chart::placed`], in the same order.
    fn placed_opts(&self) -> impl Iterator<Item = SeriesOptions<'a>> + '_ {
        let main = self.main_draw.iter().map(|_| self.main_opts);
        main.chain(self.series.iter().map(|p| p.opts))
    }

    /// Options of the series added last (the main series if none).
    fn last_opts(&mut self) -> &mut SeriesOptions<'a> {
        match self.series.last_mut() {
            Some(p) => &mut p.opts,
            None => &mut self.main_opts,
        }
    }

    /// Title of the series added last (the main series if none was added
    /// yet): shown in the pane next to its last-value label.
    pub fn title(mut self, title: &'a str) -> Self {
        self.last_opts().title = title;
        self
    }

    /// Show or hide the series added last (the main series if none was
    /// added yet), keeping the layout (lightweight-charts' `visible`).
    pub fn visible(mut self, on: bool) -> Self {
        self.last_opts().visible = on;
        self
    }

    /// Last-value label and price line of the series added last (the main
    /// series if none was added yet). Added series have none by default.
    pub fn last_value_options(mut self, last_value: LastValue) -> Self {
        self.last_opts().last_value = last_value;
        self
    }

    /// Crosshair marker of the series added last (the main series if none).
    pub fn crosshair_marker(mut self, marker: CrosshairMarker) -> Self {
        self.last_opts().crosshair_marker = marker;
        self
    }

    /// All [`SeriesOptions`] of the series added last (the main series if
    /// none was added yet).
    pub fn series_options(mut self, opts: SeriesOptions<'a>) -> Self {
        *self.last_opts() = opts;
        self
    }

    /// Crosshair behaviour and look (default: luxel's plain crosshair;
    /// [`CrosshairOptions::lightweight`] for lightweight-charts').
    pub fn crosshair(mut self, options: CrosshairOptions) -> Self {
        self.crosshair = options;
        self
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
            opts: SeriesOptions::default(),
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

    /// Last-value label and dotted price line of the main series (on by
    /// default). [`Chart::last_value_options`] sets them in detail.
    pub fn last_value(mut self, on: bool) -> Self {
        self.main_opts.last_value.label = on;
        self.main_opts.last_value.line = on;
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

    /// Which axes scale when dragged (default: both). Dragging a price axis
    /// up zooms its scale in around the middle and turns its autoscale off;
    /// dragging the time axis left zooms in, keeping the right edge.
    /// Percentage and indexed scales don't scale by dragging.
    pub fn axis_drag_scale(mut self, on: AxisInteraction) -> Self {
        self.axis_drag_scale = on;
        self
    }

    /// Which axes reset on a double-click (default: both): a price axis
    /// turns its autoscale back on, the time axis goes back to the latest
    /// bars at the default zoom.
    pub fn axis_double_click_reset(mut self, on: AxisInteraction) -> Self {
        self.axis_double_click_reset = on;
        self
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
        (generation, self.volume).hash(&mut h);
        (
            std::ptr::from_ref(self.main) as usize,
            self.main.len(),
            self.main.revision(),
        )
            .hash(&mut h);
        for ((pane, scale, s), o) in self.placed().zip(self.placed_opts()) {
            (s.addr(), s.revision(), s.style_debug(), pane, scale).hash(&mut h);
            // what is lowered: visibility and a last-bar price line
            let l = o.last_value;
            (o.visible, l.line, l.source, l.width_px.to_bits(), l.dash).hash(&mut h);
            l.color.map(|c| c.0).hash(&mut h);
        }
        let m = self.main_opts;
        (m.visible, m.last_value.line, m.last_value.source).hash(&mut h);
        // log scales lower in log space; inverted ones fill areas toward
        // the other end and anchor markers on the other extreme
        for key in self.scales_in_use() {
            let o = self.scale_options(key.0, key.1);
            (key, o.mode, o.invert_scale).hash(&mut h);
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
                Pending::ResetTime => state.show_last(n, 300),
            }
            state.snap_axes();
        }

        // --- layout: panes stacked over one time axis, volume at the bottom ---
        let (axis_w, axis_h, gap) = (70.0, 22.0, 4.0);
        let panes = self.pane_count();
        let placed: Vec<(usize, PriceScaleId, &Series<'a>)> = self.placed().collect();
        let sopts: Vec<SeriesOptions<'a>> = self.placed_opts().collect();
        let scale_keys = self.scales_in_use();
        let axis_visible = |key: (usize, PriceScaleId)| {
            !matches!(key.1, PriceScaleId::Overlay(_))
                && scale_keys.contains(&key)
                && self.scale_options(key.0, key.1).visible
        };
        // an inverted scale is drawn through a mirrored camera; its range
        // (`scale_y`) stays sorted
        let inverted = |key: (usize, PriceScaleId)| self.scale_options(key.0, key.1).invert_scale;
        // a pane's main price scale: right if shown, else left if shown,
        // else the scale of its first series (lightweight-charts'
        // `defaultPriceScale`)
        let default_scale = |pi: usize| {
            [PriceScaleId::Right, PriceScaleId::Left]
                .into_iter()
                .map(|side| (pi, side))
                .find(|k| axis_visible(*k))
                .or_else(|| {
                    placed
                        .iter()
                        .find(|(p, ..)| *p == pi)
                        .map(|(p, id, _)| (*p, *id))
                })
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

        // --- axes: drag a price axis to scale it, the time axis to zoom;
        // double-click resets (lightweight-charts' handleScale). The axes
        // always take their own pointer input, so with the options off a
        // drag or double-click there does nothing (it never pans the pane).
        // Pointer positions are in this layer's space.
        let to_layer = ctx.layer_transform_from_global(ui.layer_id());
        let local = |p: Pos2| to_layer.map_or(p, |t| t * p);
        let press = ctx.input(|i| i.pointer.press_origin()).map(local);
        let pointer = ctx.input(|i| i.pointer.hover_pos()).map(local);
        if ctx.dragged_id().is_none() {
            state.axis_drag = None; // the release can happen while we're not shown
        }
        let primary = egui::PointerButton::Primary;
        let mut axis_busy = false;
        let mut axis_hovered = false;
        let (drag_on, reset_on) = (self.axis_drag_scale, self.axis_double_click_reset);
        for (pi, rect) in pane_rects.iter().enumerate() {
            for (si, side) in [PriceScaleId::Right, PriceScaleId::Left]
                .into_iter()
                .enumerate()
            {
                let key = (pi, side);
                if !axis_visible(key) {
                    continue;
                }
                let opts = self.scale_options(pi, side);
                let xs = match side {
                    PriceScaleId::Left => full.min.x..=body.min.x,
                    _ => body.max.x..=full.max.x,
                };
                let r = ERect::from_x_y_ranges(xs, rect.y_range());
                let resp = ui.interact(r, id.with(("price-axis", pi, si)), Sense::click_and_drag());
                axis_hovered |= resp.hovered();
                let relative = matches!(
                    opts.mode,
                    PriceScaleMode::Percentage | PriceScaleMode::IndexedTo100
                );
                let scalable = drag_on.price && !relative;
                if scalable && (resp.hovered() || resp.dragged()) {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeVertical);
                }
                if resp.drag_started_by(primary)
                    && scalable
                    && let (Some(o), Some(st)) = (press, state.scales.get(&key))
                {
                    state.axis_drag = Some(AxisDrag::Price {
                        key,
                        mode: opts.mode,
                        start: rect.max.y - o.y,
                        snap: st.y,
                    });
                }
                if resp.dragged() {
                    axis_busy = true;
                    if let Some(AxisDrag::Price {
                        key: k,
                        mode,
                        start,
                        snap,
                    }) = state.axis_drag
                        && k == key
                    {
                        // the range snapshot is in the units of the mode
                        // the drag started in
                        if !scalable || mode != opts.mode {
                            state.axis_drag = None;
                        } else if let (Some(p), Some(st)) =
                            (resp.interact_pointer_pos(), state.scales.get_mut(&key))
                        {
                            let m = opts.range_margins();
                            let h = rect.height();
                            st.set_manual(drag_scale(snap, m, h, start, rect.max.y - p.y));
                            ctx.request_repaint();
                        }
                    }
                }
                if resp.drag_stopped() {
                    state.axis_drag = None;
                }
                if resp.double_clicked() && reset_on.price {
                    state.reset_price_scale(pi, side);
                    ctx.request_repaint();
                }
            }
        }
        // time axis: the strip under the panes
        let zoom_limits = |w: f64| (10.0f64.min(w), (n as f64 * 1.2).max(10.0).max(w));
        {
            let r = ERect::from_min_max(
                Pos2::new(body.min.x, body.max.y),
                Pos2::new(body.max.x, full.max.y),
            );
            let resp = ui.interact(r, id.with("time-axis"), Sense::click_and_drag());
            axis_hovered |= resp.hovered();
            if drag_on.time && (resp.hovered() || resp.dragged()) {
                ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
            if resp.drag_started_by(primary)
                && drag_on.time
                && let Some(o) = press
            {
                state.axis_drag = Some(AxisDrag::Time {
                    start: o.x - price.min.x,
                    width: state.cam.width(),
                });
            }
            if resp.dragged() {
                axis_busy = true;
                if let (Some(AxisDrag::Time { start, width }), Some(p)) =
                    (state.axis_drag, resp.interact_pointer_pos())
                {
                    // bar spacing scales with the distance to the right edge
                    let w_pt = price.width() as f64;
                    let a = (w_pt - (p.x - price.min.x) as f64).clamp(0.0, w_pt);
                    let b = (w_pt - start as f64).clamp(0.0, w_pt);
                    if a > 0.0 && b > 0.0 {
                        let (lo, hi) = zoom_limits(width);
                        let w = (width * b / a).clamp(lo, hi);
                        state.cam.x = (state.cam.x.1 - w, state.cam.x.1);
                        ctx.request_repaint();
                    }
                }
            }
            if resp.drag_stopped() {
                state.axis_drag = None;
            }
            if resp.double_clicked() && reset_on.time {
                state.show_last(n, 300);
                ctx.request_repaint();
            }
        }

        // --- input: drag = pan (vertically too once a scale is manual),
        // wheel/pinch = zoom at cursor, double-click = reset ---
        if response.dragged_by(primary) && !resizing && !axis_busy {
            let d = response.drag_delta();
            state.cam.pan_px(d.x as f64 * ppp, 0.0);
            if let Some(pi) = press.and_then(|o| pane_rects.iter().position(|r| r.contains(o)))
                && let Some(key) = default_scale(pi)
                && let Some(st) = state.scales.get_mut(&key)
                && !st.auto
            {
                st.set_manual(pan_scale(st.y, d.y, pane_rects[pi].height(), inverted(key)));
            }
        }
        if response.double_clicked() {
            state.show_last(n, 300);
        }
        // the wheel zooms over the panes and the axes, not while something
        // (an axis, a separator, another widget) is being dragged
        if (response.hovered() || axis_hovered) && !axis_busy && !resizing {
            let (scroll, zoom) = ctx.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            if scroll.x != 0.0 {
                state.cam.pan_px(scroll.x as f64 * ppp, 0.0);
            }
            let factor = (-(scroll.y as f64) * 0.003).exp() / zoom as f64;
            if (factor - 1.0).abs() > 1e-6 {
                // clamp the resulting width (never turn a zoom-out into a zoom-in)
                let w = state.cam.width();
                let (min_w, max_w) = zoom_limits(w);
                let factor = (w * factor).clamp(min_w, max_w) / w;
                // around the bar under the pointer (the nearest pane edge
                // over a price axis)
                let anchor = pointer
                    .map(|p| (p.x - price.min.x).clamp(0.0, price.width()) as f64 * ppp)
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
                    .zip(&sopts)
                    .filter(move |(((p, id, _), _), _)| (*p, *id) == key)
                    .filter_map(|(((.., s), m), o)| m.map(|m| (*s, m, o.visible)))
            };
            // hidden series don't count for the fit (but their units do)
            let mut range = on_key()
                .filter(|(.., visible)| *visible)
                .filter_map(|(s, m, _)| s.range(fit.0, fit.1, log).and_then(|r| scale_range(m, r)))
                .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
            // main(None) with nothing else on pane 0's right scale: the main
            // series' data backs the axis
            let main_backs =
                key == main_key && self.main_draw.is_none() && on_key().next().is_none();
            let all_hidden = if main_backs {
                !self.main_opts.visible
            } else {
                // (a drawn main series is one of the series on its scale)
                on_key().next().is_some() && on_key().all(|(.., v)| !v)
            };
            if range.is_none() && main_backs && self.main_opts.visible {
                range = self
                    .main
                    .price_range(fit.0, fit.1)
                    .and_then(|r| scale_range(main_map, r));
            }
            // the series whose units the springs are kept in
            let reference = if key == main_key {
                Some(main_map)
            } else {
                on_key().map(|(_, m, _)| m).next()
            };
            let Some(reference) = reference else {
                state.drop_scale(key); // nothing on it: no axis
                continue;
            };
            let target = range.map(|(lo, hi)| fit_with_margins(lo, hi, opts.range_margins()));
            // a manual range outlives an empty view (its axis stays put), and
            // so does any range while all its series are hidden (as in
            // lightweight-charts); an autoscaled scale with nothing in view
            // has no axis
            let keep = state
                .scales
                .get(&key)
                .is_some_and(|s| (!s.auto || all_hidden) && s.map.mode == reference.mode);
            let Some(first) = target.or_else(|| keep.then_some((0.0, 1.0))) else {
                state.drop_scale(key);
                continue;
            };
            let st = state
                .scales
                .entry(key)
                .or_insert_with(|| ScaleState::snapped(first, reference, &opts));
            if let Some(i) = state.auto_requests.iter().position(|(k, _)| *k == key) {
                st.auto = state.auto_requests.swap_remove(i).1;
            } else if let Some(i) = state.kept_auto.iter().position(|k| *k == key) {
                state.kept_auto.swap_remove(i);
                st.auto = true;
            }
            st.frozen = all_hidden;
            let overlay = matches!(key.1, PriceScaleId::Overlay(_));
            animating |= st.update(target, reference, &opts, overlay, dt, t);
        }
        // a scale no series uses any more starts afresh when one does again
        // (lightweight-charts' removeDataSource)
        let gone: Vec<_> = (state.scales.keys())
            .filter(|k| !scale_keys.contains(k))
            .copied()
            .collect();
        for k in gone {
            state.scales.remove(&k);
            state.auto_requests.retain(|(r, _)| *r != k);
        }
        // (scales no longer in use start afresh from their options)
        state.kept_auto.retain(|k| scale_keys.contains(k));
        if let Some(AxisDrag::Price { key, .. }) = state.axis_drag
            && !scale_keys.contains(&key)
        {
            state.axis_drag = None;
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
        let main_inv = inverted(main_key);
        state.geom = Geometry {
            price,
            ppp,
            main_map,
            main_inverted: main_inv,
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
        // curved lines are tessellated by bar spacing (in power-of-two
        // buckets, so zooming re-lowers only when it crosses one)
        // (only shown, solid curves are tessellated)
        let curved = placed.iter().zip(&sopts).any(|((_, _, s), o)| {
            let (t, dash) = match s {
                Series::Line(_, st) => (st.line_type, st.dash),
                Series::Area(_, st) => (st.line.line_type, st.line.dash),
                Series::Baseline(_, st) => (st.line_type, st.dash),
                _ => (LineType::Simple, LineDash::Solid),
            };
            o.visible && t == LineType::Curved && dash == LineDash::Solid
        });
        let curve_steps = if curved && level == 0 {
            // a hair over the spacing, so pan jitter at a bucket edge
            // (width changing by an ulp) can't flip the bucket
            curve_steps_for(state.cam.size_px.0 / state.cam.width() * (1.0 + 1e-9))
        } else {
            1
        };
        let fits = |k: &CacheKey| {
            k.level == level
                && k.zoomed_in == zoomed_in
                && k.curve_steps == curve_steps
                && k.content == content
                && k.row_step == row_step
                && vis.0 >= k.window.0
                && vis.1 <= k.window.1
                && state.layers.len() == specs.len()
                && state.layers.iter().zip(&specs).all(|(l, (who, p, id, m))| {
                    let inside = match (low_window(*m, (*p, *id)), l.y_window) {
                        // a manual scale zoomed in over 10x since the build:
                        // rebuild so the f32 origin recentres
                        (Some(w), Some(yw)) => {
                            let manual = state.scales.get(&(*p, *id)).is_some_and(|s| !s.auto);
                            w.0 >= yw.0
                                && w.1 <= yw.1
                                && (!manual || (w.1 - w.0) * 30.0 >= yw.1 - yw.0)
                        }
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
                    ceil: y_window.1,
                    inverted: inverted((pane, scale)),
                    map: map.lowering(),
                    curve_steps,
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
                    // hidden: built empty, keeping its slot
                    Who::Series(k) if !sopts[k].visible => {}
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
                        // the main series' price lines, last-value line
                        // and markers, over every series
                        if self.main_opts.visible {
                            price_lines(&self.price_lines, &lod, &mut inst.segs);
                            if let Some(s) = &self.main_draw {
                                last_bar_line(s, &self.main_opts.last_value, &lod, &mut inst.segs);
                            }
                            if let Some(m) = self.markers {
                                markers(self.main, m, &lod, &mut inst.pts, &mut Vec::new());
                            }
                        }
                    }
                }
                // an added series' last-bar price line, over the series
                if let Who::Series(k) = who
                    && sopts[k].visible
                    && !(k == 0 && self.main_draw.is_some())
                {
                    last_bar_line(placed[k].2, &sopts[k].last_value, &lod, &mut inst.segs);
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
                curve_steps,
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
        if self.main_opts.visible
            && let Some(m) = self.markers
            && m.in_range(vis.0, vis.1).len() <= 200
        {
            let lead = labels_from(vis.0, state.cam.width(), slot);
            let start = if m.in_range(lead, vis.1).len() <= 400 {
                lead
            } else {
                vis.0 / slot * slot
            };
            let lod = Lod {
                inverted: main_inv,
                ..Lod::new(level, (start, vis.1), (key.window.0 as f64, 0.0))
            };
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
        let main_cam = state.cam.invert_y(main_inv);
        let y_of =
            |p: f64| price.min.y + (main_cam.to_px(0.0, main_map.scale_of(p)).1 / ppp) as f32;
        let text_of = |v: f64| {
            let y = main_map.scale_of(v);
            let dec = (value_decimals(main_mode, main_y, y) + 1).max(2);
            scale::label(main_mode, y, dec, &fmt)
        };
        // axis labels: price lines (main pane, right) and last values,
        // on the side of each series' scale (an overlay scale's go on the
        // right axis, else the left one)
        let mut raw: Vec<RawLabel<'_>> = Vec::new();
        if self.main_opts.visible {
            for pl in &self.price_lines {
                let title = (!pl.title.is_empty()).then_some(pl.title.as_str());
                if pl.axis_label || title.is_some() {
                    let text = pl.axis_label.then(|| text_of(pl.price));
                    raw.push((main_key, y_of(pl.price), pl.color, text, title));
                }
            }
        }
        let label_side = |p: usize, id: PriceScaleId| match id {
            // no label on an axis that isn't shown
            PriceScaleId::Right | PriceScaleId::Left => axis_visible((p, id)).then_some(id),
            PriceScaleId::Overlay(_) => {
                if self.scale_options(p, PriceScaleId::Right).visible {
                    Some(PriceScaleId::Right)
                } else {
                    (left_axis && self.scale_options(p, PriceScaleId::Left).visible)
                        .then_some(PriceScaleId::Left)
                }
            }
        };
        // the label shows the last value in view (lightweight-charts')
        let last_in_view = vis.1.saturating_sub(1);
        for (k, ((p, id, s), o)) in placed.iter().zip(&sopts).enumerate() {
            let lv = o.last_value;
            let titled = !o.title.is_empty();
            if !o.visible || !(lv.label || titled) {
                continue;
            }
            let (Some(m), Some(side), Some(y)) = (maps[k], label_side(*p, *id), scale_y((*p, *id)))
            else {
                continue;
            };
            // like lightweight-charts: nothing for a series with no data
            // from the left edge of the view on
            let Some((v, c)) = s
                .first_value(vis.0)
                .and_then(|_| last_value_at(s, &lv, last_in_view))
            else {
                continue;
            };
            let sv = m.scale_of(v);
            if !sv.is_finite() {
                continue;
            }
            let rect = pane_rects[*p];
            let cam = Camera2D::new(state.cam.x, y, size_px(rect)).invert_y(inverted((*p, *id)));
            let sy = rect.min.y + (cam.to_px(0.0, sv).1 / ppp) as f32;
            let text = lv.label.then(|| {
                let dec = (value_decimals(m.mode, y, sv) + 1).max(2);
                scale::label(m.mode, sv, dec, &fmt)
            });
            let title = (!o.title.is_empty()).then_some(o.title);
            raw.push(((*p, side), sy, c, text, title));
        }
        let axis_labels = self.axis_labels(&painter, &pane_rects, body, full, axis_w, &font, raw);
        for (pi, rect) in pane_rects.iter().enumerate() {
            for side in [PriceScaleId::Right, PriceScaleId::Left] {
                let key = (pi, side);
                if !axis_visible(key) {
                    continue;
                }
                let mode = self.scale_options(pi, side).mode;
                let Some(y) = scale_y(key) else { continue };
                let cam = Camera2D::new(state.cam.x, y, size_px(*rect)).invert_y(inverted(key));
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
                        || axis_labels.iter().any(|l| {
                            l.group == key
                                && l.text.is_some()
                                && sy + half > l.rect.min.y
                                && sy - half < l.rect.max.y
                        })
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

        // --- price lines following the last bar in view: they move while
        // panning, so each is a tiny layer of its own, uploaded again only
        // when the value it shows changes ---
        let mut live = Vec::new();
        for (k, ((_, _, s), o)) in placed.iter().zip(&sopts).enumerate() {
            let lv = o.last_value;
            if !(o.visible && lv.line && lv.source == PriceLineSource::LastVisible) {
                continue;
            }
            let (Some(layer), Some(m)) = (
                state.layers.iter().find(|l| l.who == Who::Series(k)),
                maps[k],
            ) else {
                continue;
            };
            let Some((v, c)) = s
                .first_value(vis.0)
                .and_then(|_| last_value_at(s, &lv, last_in_view))
            else {
                continue;
            };
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let log = matches!(m.lowering(), PriceMap::Log);
            (v.to_bits(), c.0, lv.width_px.to_bits(), lv.dash, key.window).hash(&mut h);
            (layer.origin.0.to_bits(), layer.origin.1.to_bits(), log).hash(&mut h);
            let hash = h.finish();
            match state.live.iter().find(|e| e.0 == k && e.1 == hash) {
                Some(e) => live.push(e.clone()),
                None => {
                    let lod = Lod {
                        map: m.lowering(),
                        ..Lod::new(level, key.window, layer.origin)
                    };
                    let mut inst = Instances::default();
                    hline(
                        v,
                        c,
                        lv.width_px,
                        lv.dash.pattern(lv.width_px),
                        &lod,
                        &mut inst.segs,
                    );
                    let stamp = NEXT_STAMP.fetch_add(1, Ordering::Relaxed);
                    live.push((k, hash, Arc::new(inst), stamp));
                }
            }
        }
        state.live = live;

        // --- GPU panes: every layer with the transform of its scale ---
        for (pi, rect) in pane_rects.iter().enumerate() {
            let mut layers: Vec<(u16, Arc<Instances>, GpuTransform, u64)> = Vec::new();
            for (l, (who, p, id, m)) in state.layers.iter().zip(&specs) {
                if l.pane != pi {
                    continue;
                }
                if let Who::Series(k) = who
                    && !sopts[*k].visible
                {
                    continue; // hidden: nothing to draw
                }
                let Some(w) = low_window(*m, (*p, *id)) else {
                    continue;
                };
                let cam =
                    Camera2D::new(state.cam.x, w, size_px(*rect)).invert_y(inverted((*p, *id)));
                let t = cam.gpu_transform(l.origin);
                layers.push((l.slot, l.inst.clone(), t, state.stamp));
                // a live price line goes over its series; the main series'
                // over everything, like its last-bar line (the overlay layer)
                let main_k = self.main_draw.is_some().then_some(0);
                let live_k = match who {
                    Who::Series(k) if Some(*k) != main_k => Some(*k),
                    Who::Overlay => main_k,
                    _ => None,
                };
                if let Some(k) = live_k
                    && let Some((.., inst, stamp)) = state.live.iter().find(|e| e.0 == k)
                {
                    let t = match who {
                        // the main series' layer may have another origin
                        Who::Overlay => (state.layers.iter().zip(&specs))
                            .find(|(l, _)| l.who == Who::Series(k))
                            .and_then(|(l, (_, p, id, m))| {
                                let w = low_window(*m, (*p, *id))?;
                                let cam = Camera2D::new(state.cam.x, w, size_px(*rect))
                                    .invert_y(inverted((*p, *id)));
                                Some(cam.gpu_transform(l.origin))
                            })
                            .unwrap_or(t),
                        _ => t,
                    };
                    layers.push((0x8000 | k as u16, inst.clone(), t, *stamp));
                }
            }
            if layers.is_empty() {
                continue;
            }
            painter.add(egui_wgpu::Callback::new_paint_callback(
                *rect,
                PaneCallback {
                    id: id.with(("pane", pi)),
                    layers,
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
                        state.stamp,
                    )],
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
        // axis labels (price lines and last values) and their titles, which
        // sit in the pane next to their axis like lightweight-charts'
        for l in axis_labels {
            let fg = crosshair::contrast_text(l.fill, style.label_text);
            let pane = pane_rects[l.group.0];
            // a label never runs into a neighbouring pane's rows (the axis
            // column included)
            let pi = l.group.0;
            let top = if pi > 0 { pane.min.y } else { full.min.y };
            let bottom = if pi + 1 < pane_rects.len() {
                pane.max.y
            } else {
                full.max.y
            };
            let rows = painter.with_clip_rect(ERect::from_x_y_ranges(full.x_range(), top..=bottom));
            if let Some(title) = l.title {
                let w = title.size().x + 10.0;
                let xs = match l.group.1 {
                    PriceScaleId::Left => pane.min.x..=pane.min.x + w,
                    _ => pane.max.x - w..=pane.max.x,
                };
                let r = ERect::from_x_y_ranges(xs, l.rect.y_range());
                let in_pane = painter.with_clip_rect(pane);
                in_pane.rect_filled(r, 2.0, l.fill);
                in_pane.galley(Pos2::new(r.min.x + 5.0, r.min.y + 2.0), title, fg);
            }
            if let Some(text) = l.text {
                rows.rect_filled(l.rect, 2.0, l.fill);
                let x = match l.group.1 {
                    // right-aligned on a left axis
                    PriceScaleId::Left => l.rect.max.x - 5.0 - text.size().x,
                    _ => l.rect.min.x + 5.0,
                };
                rows.galley(Pos2::new(x, l.rect.min.y + 2.0), text, fg);
            }
        }

        // --- crosshair, OHLC readout, events ---
        let ch = self.crosshair;
        let mut hovered = None;
        if let Some(p) = response.hover_pos().filter(|p| body.contains(*p)) {
            let dx = state.cam.from_px((p.x - price.min.x) as f64 * ppp, 0.0).0;
            let pane = pane_rects.iter().position(|r| r.contains(p));
            let bar = (dx >= 0.0 && (dx as usize) < n).then_some(dx as usize);
            let to_x = |logical: f64| price.min.x + (state.cam.to_px(logical, 0.0).0 / ppp) as f32;
            // the camera of a scale over its pane
            let scale_cam = |key: (usize, PriceScaleId)| {
                let y = scale_y(key)?;
                let rect = pane_rects[key.0];
                Some(Camera2D::new(state.cam.x, y, size_px(rect)).invert_y(inverted(key)))
            };
            // x: the centre of the bar (slot) under the pointer (also when
            // series markers are drawn, which sit there), or the pointer
            let cx = if ch.snap_to_bars || ch.series_markers {
                let sl = slot as f64;
                to_x((dx / sl).floor() * sl + sl * 0.5)
            } else {
                p.x
            };
            // y: the pointer, or the nearest value of a series in the pane
            // (magnet; lightweight-charts snaps in Hidden mode too)
            let mut cy = p.y;
            if ch.mode != CrosshairMode::Normal
                && let (Some(pi), Some(i)) = (pane, bar)
            {
                let rect = pane_rects[pi];
                let mut ys: Vec<f32> = Vec::new();
                for (k, ((pp, id, s), o)) in placed.iter().zip(&sopts).enumerate() {
                    if *pp != pi || matches!(id, PriceScaleId::Overlay(_)) || !o.visible {
                        continue;
                    }
                    let (Some(m), Some(cam)) = (maps[k], scale_cam((*pp, *id))) else {
                        continue;
                    };
                    let Some((.., vals, close)) = s.slot_values(level, i) else {
                        continue;
                    };
                    let all = [close];
                    let vs: &[f64] = if ch.mode == CrosshairMode::MagnetOhlc {
                        &vals
                    } else {
                        &all
                    };
                    for v in vs {
                        let sy = rect.min.y + (cam.to_px(0.0, m.scale_of(*v)).1 / ppp) as f32;
                        ys.push(sy);
                    }
                }
                cy = crosshair::magnet(p.y, ys);
            }
            let shown = ch.mode != CrosshairMode::Hidden;
            let draw_line = |a: Pos2, b: Pos2, l: &CrosshairLine| {
                let stroke = egui::Stroke::new(l.width, l.color.unwrap_or(style.crosshair));
                if l.dash == LineDash::Solid {
                    painter.line_segment([a, b], stroke);
                } else {
                    let [on, off] = l.dash.pattern(l.width);
                    painter.extend(egui::Shape::dashed_line(&[a, b], stroke, on, off));
                }
            };
            // the horizontal line only in its pane (where it can be)
            let hrect = pane.map_or(body, |pi| pane_rects[pi]);
            if shown && ch.horz_line.visible && (hrect.min.y..=hrect.max.y).contains(&cy) {
                if ch.horz_line == CrosshairLine::default() {
                    painter.hline(body.x_range(), cy, (1.0, style.crosshair));
                } else {
                    draw_line(
                        Pos2::new(body.min.x, cy),
                        Pos2::new(body.max.x, cy),
                        &ch.horz_line,
                    );
                }
            }
            // a bar cut by the pane's edge has its centre outside: the line
            // then isn't drawn (it would cross the axis)
            if shown && ch.vert_line.visible && (body.min.x..=body.max.x).contains(&cx) {
                if ch.vert_line == CrosshairOptions::default().vert_line {
                    painter.vline(cx, body.y_range(), (1.0, style.crosshair));
                } else {
                    draw_line(
                        Pos2::new(cx, body.min.y),
                        Pos2::new(cx, body.max.y),
                        &ch.vert_line,
                    );
                }
            }
            // a label box (lightweight-charts' look) or plain text
            let axis_text = |pos: Pos2, align: Align2, text: String, bg: Option<Color32>| match bg {
                None => {
                    painter.text(pos, align, text, font.clone(), style.text);
                }
                Some(bg) => {
                    // opaque, like lightweight-charts' label colours
                    let [r, g, b, _] = bg.to_srgba_unmultiplied();
                    let bg = Color32::from_rgb(r, g, b);
                    let fg = crosshair::contrast_text(bg, style.label_text);
                    let g = painter.layout_no_wrap(text, font.clone(), fg);
                    let r = align
                        .anchor_size(pos, g.size())
                        .expand2(egui::vec2(4.0, 2.0));
                    painter.rect_filled(r, 2.0, bg);
                    painter.galley(r.min + egui::vec2(4.0, 2.0), g, fg);
                }
            };
            let mut hit_price = None;
            let mut cross_price = None;
            if let Some(pi) = pane {
                let rect = pane_rects[pi];
                // the price under the pointer (and the crosshair) on the
                // pane's main scale: its first series' units
                if let Some(key) = default_scale(pi)
                    && let Some(cam) = scale_cam(key)
                {
                    let map = if key == main_key {
                        Some(main_map)
                    } else {
                        placed
                            .iter()
                            .zip(&maps)
                            .find(|((pp, id, _), m)| (*pp, *id) == key && m.is_some())
                            .and_then(|(_, m)| *m)
                    };
                    let at = |y: f32| cam.from_px(0.0, (y - rect.min.y) as f64 * ppp).1;
                    hit_price = map.map(|m| m.price_of(at(p.y)));
                    cross_price = map.map(|m| m.price_of(at(cy)));
                }
                let in_pane = (rect.min.y..=rect.max.y).contains(&cy);
                for side in [PriceScaleId::Right, PriceScaleId::Left] {
                    let key = (pi, side);
                    if !(shown && in_pane && ch.horz_line.label_visible && axis_visible(key)) {
                        continue;
                    }
                    let (Some(y), Some(cam)) = (scale_y(key), scale_cam(key)) else {
                        continue;
                    };
                    let v = cam.from_px(0.0, (cy - rect.min.y) as f64 * ppp).1;
                    let mode = self.scale_options(pi, side).mode;
                    let (x, align) = match side {
                        PriceScaleId::Left => (body.min.x - 6.0, Align2::RIGHT_CENTER),
                        _ => (body.max.x + 6.0, Align2::LEFT_CENTER),
                    };
                    let text = scale::label(mode, v, value_decimals(mode, y, v) + 1, &fmt);
                    match ch.horz_line.label_background {
                        // a box across the axis column, like the axis labels
                        // (and over them)
                        Some(bg) => {
                            let [r, g, b, _] = bg.to_srgba_unmultiplied();
                            let bg = Color32::from_rgb(r, g, b);
                            let fg = crosshair::contrast_text(bg, style.label_text);
                            let h = font.size + 6.0;
                            let xs = match side {
                                PriceScaleId::Left => full.min.x + 1.0..=body.min.x - 1.0,
                                _ => body.max.x + 1.0..=full.max.x - 1.0,
                            };
                            let r = ERect::from_x_y_ranges(xs, cy - h / 2.0..=cy + h / 2.0);
                            let rows = painter.with_clip_rect(ERect::from_x_y_ranges(
                                full.x_range(),
                                rect.y_range(),
                            ));
                            rows.rect_filled(r, 2.0, bg);
                            let g = painter.layout_no_wrap(text, font.clone(), fg);
                            let tx = match side {
                                PriceScaleId::Left => r.max.x - 5.0 - g.size().x,
                                _ => r.min.x + 5.0,
                            };
                            rows.galley(Pos2::new(tx, r.min.y + 2.0), g, fg);
                        }
                        None => axis_text(Pos2::new(x, cy), align, text, None),
                    }
                }
            }
            if let Some(i) = bar {
                let lvl = self.main.pyramid().level(level);
                let si = (i / slot).min(lvl.len() - 1);
                let b = lvl[si];
                if shown && ch.vert_line.label_visible {
                    // under the line, kept inside the time axis
                    let text = self.fmt_time(b.time);
                    let w = painter
                        .layout_no_wrap(text.clone(), font.clone(), style.text)
                        .size()
                        .x;
                    let pad = if ch.vert_line.label_background.is_some() {
                        4.0
                    } else {
                        0.0
                    };
                    let half = w * 0.5 + pad;
                    let x = if body.width() > 2.0 * half {
                        cx.clamp(body.min.x + half, body.max.x - half)
                    } else {
                        cx
                    };
                    axis_text(
                        Pos2::new(x, body.max.y + 4.0),
                        Align2::CENTER_TOP,
                        text,
                        ch.vert_line.label_background,
                    );
                }
                // dots where the vertical line crosses line-type series
                if shown && ch.series_markers {
                    for (k, ((pp, id, s), o)) in placed.iter().zip(&sopts).enumerate() {
                        let mk = o.crosshair_marker;
                        let line_like = matches!(
                            s,
                            Series::Line(..) | Series::Area(..) | Series::Baseline(..)
                        );
                        if !(o.visible && mk.visible && line_like) {
                            continue;
                        }
                        let (Some(m), Some(cam)) = (maps[k], scale_cam((*pp, *id))) else {
                            continue;
                        };
                        let Some((start, x, _, v)) = s.slot_values(level, i) else {
                            continue;
                        };
                        let rect = pane_rects[*pp];
                        let sy = rect.min.y + (cam.to_px(0.0, m.scale_of(v)).1 / ppp) as f32;
                        let at = Pos2::new(to_x(x), sy);
                        let fill = to_color32(mk.background_color.unwrap_or(s.bar_color(start, v)));
                        let ring = mk.border_color.map_or(style.background, to_color32);
                        let clip = painter.with_clip_rect(rect);
                        clip.circle_filled(at, mk.radius + mk.border_width, ring);
                        clip.circle_filled(at, mk.radius, fill);
                    }
                }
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
                    crosshair_price: cross_price,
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

    /// Price-axis labels laid out top to bottom in each group (pane and
    /// side) and stacked so they never overlap; labels whose point is
    /// outside their pane are dropped. Prices keep at least 2 decimals even
    /// when ticks are whole numbers.
    #[allow(clippy::too_many_arguments)]
    fn axis_labels(
        &self,
        painter: &egui::Painter,
        panes: &[ERect],
        body: ERect,
        full: ERect,
        axis_w: f32,
        font: &FontId,
        mut raw: Vec<RawLabel<'_>>,
    ) -> Vec<AxisLabel> {
        raw.retain(|(g, y, ..)| (panes[g.0].min.y..=panes[g.0].max.y).contains(y));
        let order = |g: (usize, PriceScaleId)| (g.0, g.1 == PriceScaleId::Left);
        raw.sort_by(|a, b| order(a.0).cmp(&order(b.0)).then(a.1.total_cmp(&b.1)));
        let h = font.size + 6.0;
        // tops: stacked down from each label's point, kept inside the pane;
        // a group running past the pane's bottom moves up as a whole (as far
        // as its top allows), like lightweight-charts' label overlap fix
        let mut tops = vec![0.0f32; raw.len()];
        let mut i = 0;
        while i < raw.len() {
            let g = raw[i].0;
            let pane = panes[g.0];
            let end = i + raw[i..].iter().take_while(|r| r.0 == g).count();
            let mut next_free = pane.min.y;
            for k in i..end {
                tops[k] = (raw[k].1 - h / 2.0).max(next_free);
                next_free = tops[k] + h + 1.0;
            }
            let over = tops[end - 1] + h - pane.max.y;
            let room = tops[i] - pane.min.y;
            let up = over.min(room);
            if up > 0.0 {
                for t in &mut tops[i..end] {
                    *t -= up;
                }
            }
            i = end;
        }
        raw.into_iter()
            .zip(tops)
            .map(|((g, _, color, text, title), top)| {
                let fill = to_color32(color.with_alpha(255));
                let fg = crosshair::contrast_text(fill, self.style.label_text);
                let lay = |t: String| painter.layout_no_wrap(t, font.clone(), fg);
                let x = match g.1 {
                    PriceScaleId::Left => full.min.x + 1.0,
                    _ => body.max.x + 1.0,
                };
                AxisLabel {
                    group: g,
                    rect: ERect::from_min_size(Pos2::new(x, top), egui::vec2(axis_w - 2.0, h)),
                    fill,
                    text: text.map(lay),
                    title: title.map(|t| lay(t.to_string())),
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
}

/// Value and colour of a series' last value at bar `i` or before (the
/// colour of that bar unless `lv` sets one).
fn last_value_at(s: &Series, lv: &LastValue, i: usize) -> Option<(f64, Rgba)> {
    let (k, v) = s.last_value_at_or_before(i)?;
    Some((v, lv.color.unwrap_or_else(|| s.bar_color(k, v))))
}

/// A series' price line at its latest value, when it follows the last bar
/// (one that follows the last visible bar changes while panning, so it is
/// drawn per frame instead).
fn last_bar_line(s: &Series, lv: &LastValue, lod: &Lod, out: &mut Vec<Segment>) {
    if lv.line
        && lv.source == PriceLineSource::LastBar
        && let Some((v, c)) = last_value_at(s, lv, usize::MAX)
    {
        hline(v, c, lv.width_px, lv.dash.pattern(lv.width_px), lod, out);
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
        ChartState, ERect, Geometry, Pos2, PriceScaleMode, PriceScaleOptions, ScaleState, Series,
        SeriesMap, Spring, labels_from, scale_range, stack_panes,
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
        let mut st = ScaleState::snapped((-5.0, 15.0), old, &PriceScaleOptions::default());
        st.lo.v = 1.0;
        st.rebase(new);
        let frac = |m: SeriesMap, lo: f64, hi: f64, p: f64| (m.scale_of(p) - lo) / (hi - lo);
        let before = frac(old, -5.0, 15.0, 104.0);
        let after = frac(new, st.lo.x, st.hi.x, 104.0);
        assert!((before - after).abs() < 1e-12);
        assert!((st.lo.v - 100.0 / 110.0).abs() < 1e-12);
    }

    #[test]
    fn autoscale_follows_the_option_and_manual_ranges_hold() {
        let map = SeriesMap::new(PriceScaleMode::Normal, 1.0);
        let auto = PriceScaleOptions::default();
        let manual = auto.auto_scale(false);
        let step = |st: &mut ScaleState, target, o: &PriceScaleOptions| {
            st.update(Some(target), map, o, false, 1.0, 0.0)
        };
        // created with autoscale off: fitted once, then stays put
        let mut st = ScaleState::snapped((0.0, 10.0), map, &manual);
        assert!(!st.auto);
        step(&mut st, (5.0, 20.0), &manual);
        assert_eq!(st.y, (0.0, 10.0));
        // turning the option on fits again
        step(&mut st, (5.0, 20.0), &auto);
        assert!(st.auto);
        assert_eq!(st.y, (5.0, 20.0));
        // a drag turns it off although the option stays on
        st.set_manual((6.0, 9.0));
        step(&mut st, (5.0, 20.0), &auto);
        assert!(!st.auto);
        assert_eq!(st.y, (6.0, 9.0));
        // an unchanged range (a click on the axis) leaves autoscale alone
        let mut st2 = ScaleState::snapped((0.0, 10.0), map, &auto);
        st2.set_manual((0.0, 10.0));
        assert!(st2.auto);
        // overlay scales always autoscale
        st.update(Some((5.0, 20.0)), map, &auto, true, 1.0, 0.0);
        assert!(st.auto);
        assert_eq!(st.y, (5.0, 20.0));
        // nothing in view: a manual range is kept
        let mut st3 = ScaleState::snapped((0.0, 10.0), map, &manual);
        st3.update(None, map, &manual, false, 1.0, 0.0);
        assert_eq!(st3.y, (0.0, 10.0));
    }

    #[test]
    fn mode_changes_refit_and_relative_modes_autoscale() {
        let normal = SeriesMap::new(PriceScaleMode::Normal, 1.0);
        let log = SeriesMap::new(PriceScaleMode::Logarithmic, 1.0);
        let pct = SeriesMap::new(PriceScaleMode::Percentage, 50.0);
        let manual = PriceScaleOptions::default().auto_scale(false);
        let mut st = ScaleState::snapped((0.0, 10.0), normal, &PriceScaleOptions::default());
        st.set_manual((2.0, 3.0));
        // Normal -> Log on a manual scale: refit once, still manual
        st.update(Some((1.0, 2.0)), log, &manual, false, 1.0, 0.0);
        assert_eq!(st.y, (1.0, 2.0));
        assert!(!st.auto);
        // -> Percentage: autoscale again
        st.update(Some((-1.0, 1.0)), pct, &manual, false, 1.0, 0.0);
        assert!(st.auto);
    }

    #[test]
    fn toggling_inversion_snaps_an_autoscaled_range() {
        let map = SeriesMap::new(PriceScaleMode::Normal, 1.0);
        let o = PriceScaleOptions::default();
        let mut st = ScaleState::snapped((0.0, 10.0), map, &o);
        // slow springs: without a snap the new target would animate
        let anim = st.update(
            Some((1.0, 12.0)),
            map,
            &o.invert_scale(true),
            false,
            0.001,
            10.0,
        );
        assert!(st.inverted && !anim);
        assert_eq!(st.y, (1.0, 12.0));
        // a manual range survives the flip
        st.set_manual((3.0, 4.0));
        st.update(Some((1.0, 12.0)), map, &o, false, 0.001, 10.0);
        assert_eq!(st.y, (3.0, 4.0));
    }

    #[test]
    fn inverting_a_manual_scale_keeps_the_data_window_inside_the_margins() {
        let map = SeriesMap::new(PriceScaleMode::Normal, 1.0);
        let o = PriceScaleOptions::default()
            .margins(0.2, 0.1)
            .auto_scale(false);
        let mut st = ScaleState::snapped((0.0, 100.0), map, &o);
        // inner low (10) sits 0.1 of the pane above the bottom; inverted it
        // must sit 0.2 of the pane below the top (the top margin)
        st.update(None, map, &o.invert_scale(true), false, 1.0, 0.0);
        assert!(
            (st.y.0 + 10.0).abs() < 1e-5 && (st.y.1 - 90.0).abs() < 1e-5,
            "{:?}",
            st.y
        );
        st.update(None, map, &o, false, 1.0, 0.0);
        assert!(
            st.y.0.abs() < 1e-5 && (st.y.1 - 100.0).abs() < 1e-5,
            "{:?}",
            st.y
        );
    }

    #[test]
    fn last_value_looks_back_over_nan_runs() {
        let mut v = vec![1.0, 2.0];
        v.extend(std::iter::repeat_n(f64::NAN, 10_000));
        let l = LineSeries::new(&v);
        let s = Series::Line(&l, LineStyle::default());
        assert_eq!(s.last_value_at_or_before(usize::MAX), Some((1, 2.0)));
        assert_eq!(s.last_value_at_or_before(0), Some((0, 1.0)));
        assert_eq!(s.last_value_at_or_before(5_000), Some((1, 2.0)));
        let empty = LineSeries::new(&[f64::NAN; 3]);
        assert_eq!(
            Series::Line(&empty, LineStyle::default()).last_value_at_or_before(2),
            None
        );
    }

    #[test]
    fn margin_changes_keep_a_manual_data_window() {
        let map = SeriesMap::new(PriceScaleMode::Normal, 1.0);
        let o = PriceScaleOptions::default()
            .margins(0.1, 0.1)
            .auto_scale(false);
        let mut st = ScaleState::snapped((0.0, 100.0), map, &o);
        // inner band [10, 90]; a 30% top margin keeps it, below the margin
        st.update(None, map, &o.margins(0.3, 0.1), false, 1.0, 0.0);
        let (lo, hi) = st.y;
        let s = hi - lo;
        assert!((lo + 0.1 * s - 10.0).abs() < 1e-5 && (hi - 0.3 * s - 90.0).abs() < 1e-5);
    }

    #[test]
    fn a_frozen_scale_survives_a_time_reset() {
        let map = SeriesMap::new(PriceScaleMode::Normal, 1.0);
        let mut state = ChartState::default();
        let key = (1, crate::PriceScaleId::Right);
        let mut st = ScaleState::snapped((0.0, 1.0), map, &PriceScaleOptions::default());
        st.frozen = true;
        state.scales.insert(key, st);
        state.show_last(1000, 100);
        assert!(state.scales.contains_key(&key));
        state.scales.get_mut(&key).unwrap().frozen = false;
        state.show_last(1000, 100);
        assert!(!state.scales.contains_key(&key), "an autoscaled one refits");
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

/// The widget driven headless through egui with synthetic pointer input.
#[cfg(test)]
mod interaction_tests {
    use super::{
        AxisDrag, AxisInteraction, Chart, ChartState, ChartStyle, CrosshairMode, CrosshairOptions,
        Hit, PriceScaleId, PriceScaleMode, PriceScaleOptions, SeriesOptions,
    };
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, vec2};
    use luxel_finance::{
        LastValue, LineSeries, LineStyle, OhlcSeries, PriceLineSource, random_walk,
    };

    /// A 1000x600 chart: the main pane is x 0..930, y 0..578; the right
    /// price axis x 930..1000; the time axis y 578..600.
    struct Rig {
        ctx: egui::Context,
        state: ChartState,
        series: OhlcSeries,
        t: f64,
        opts: PriceScaleOptions,
        axis: AxisInteraction,
        /// A line in pane 1 (the main pane then ends above it).
        pane_line: Option<LineSeries>,
        /// A line on the main pane's right scale, with its options.
        line: Option<(LineSeries, SeriesOptions<'static>)>,
        crosshair: CrosshairOptions,
        main_last_value: Option<LastValue>,
        hovered: Option<Hit>,
    }

    impl Rig {
        fn new(opts: PriceScaleOptions) -> Self {
            let mut r = Rig {
                ctx: egui::Context::default(),
                state: ChartState::default(),
                series: OhlcSeries::new(random_walk(2000, 7)),
                t: 0.0,
                opts,
                axis: AxisInteraction::ALL,
                pane_line: None,
                line: None,
                crosshair: CrosshairOptions::default(),
                main_last_value: None,
                hovered: None,
            };
            r.frame(vec![]);
            r.frame(vec![]);
            r
        }

        fn frame(&mut self, events: Vec<Event>) {
            self.t += 1.0 / 60.0;
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 600.0))),
                time: Some(self.t),
                events,
                ..Default::default()
            };
            let (series, state, opts) = (&self.series, &mut self.state, self.opts);
            let (axis, pane_line) = (self.axis, self.pane_line.as_ref());
            let (line, crosshair, main_lv) =
                (self.line.as_ref(), self.crosshair, self.main_last_value);
            let mut hovered = None;
            let _ = self.ctx.run_ui(input, |ui| {
                let style = ChartStyle {
                    y_smooth_secs: 0.0,
                    ..ChartStyle::dark()
                };
                let mut chart = Chart::new("t", series)
                    .style(style)
                    .price_scale(0, PriceScaleId::Right, opts)
                    .axis_drag_scale(axis)
                    .axis_double_click_reset(axis)
                    .crosshair(crosshair);
                if let Some(lv) = main_lv {
                    chart = chart.last_value_options(lv);
                }
                if let Some((l, o)) = line {
                    chart = chart.line(l, LineStyle::default()).series_options(*o);
                }
                if let Some(l) = pane_line {
                    chart = chart.pane(1).line(l, LineStyle::default());
                }
                hovered = chart.show(ui, state).hovered;
            });
            self.hovered = hovered;
        }

        fn button(&mut self, pos: Pos2, pressed: bool) {
            self.press(pos, pressed, PointerButton::Primary);
        }

        fn press(&mut self, pos: Pos2, pressed: bool, button: PointerButton) {
            self.frame(vec![Event::PointerButton {
                pos,
                button,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }

        /// Press at `from`, move to `to` in a few steps, release.
        fn drag(&mut self, from: Pos2, to: Pos2) {
            self.drag_with(from, to, PointerButton::Primary);
        }

        fn drag_with(&mut self, from: Pos2, to: Pos2, button: PointerButton) {
            self.frame(vec![Event::PointerMoved(from)]);
            self.press(from, true, button);
            for k in 1..=4 {
                let p = from + (to - from) * (k as f32 / 4.0);
                self.frame(vec![Event::PointerMoved(p)]);
            }
            self.press(to, false, button);
            self.frame(vec![]);
        }

        fn wheel(&mut self, at: Pos2, dy: f32) {
            self.frame(vec![Event::PointerMoved(at)]);
            self.frame(vec![Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: vec2(0.0, dy),
                phase: egui::TouchPhase::Move,
                modifiers: Modifiers::NONE,
            }]);
            for _ in 0..30 {
                self.frame(vec![]);
            }
        }

        fn double_click(&mut self, at: Pos2) {
            self.frame(vec![Event::PointerMoved(at)]);
            for _ in 0..2 {
                self.button(at, true);
                self.button(at, false);
            }
            self.frame(vec![]);
        }

        fn y(&self) -> (f64, f64) {
            self.state.cam.y
        }
    }

    #[test]
    fn dragging_the_price_axis_scales_and_double_click_resets() {
        let mut r = Rig::new(PriceScaleOptions::default());
        let fitted = r.y();
        assert!(r.state.auto_scale(0, PriceScaleId::Right));
        // drag up: zoom in around the middle, autoscale off
        r.drag(Pos2::new(960.0, 400.0), Pos2::new(960.0, 200.0));
        let zoomed = r.y();
        assert!(!r.state.auto_scale(0, PriceScaleId::Right));
        assert!(
            zoomed.1 - zoomed.0 < (fitted.1 - fitted.0) * 0.8,
            "{zoomed:?} vs {fitted:?}"
        );
        let mid = |y: (f64, f64)| (y.0 + y.1) * 0.5;
        assert!((mid(zoomed) - mid(fitted)).abs() < (fitted.1 - fitted.0) * 1e-6);
        // panning time keeps the manual range
        r.drag(Pos2::new(500.0, 300.0), Pos2::new(700.0, 300.0));
        assert!(!r.state.auto_scale(0, PriceScaleId::Right));
        // double-click the axis: autoscale on, fitted again
        r.double_click(Pos2::new(960.0, 300.0));
        assert!(r.state.auto_scale(0, PriceScaleId::Right));
        let refit = r.y();
        assert!(
            (refit.1 - refit.0) > (zoomed.1 - zoomed.0) * 1.2,
            "{refit:?}"
        );
    }

    #[test]
    fn the_pane_pans_vertically_only_when_manual() {
        let mut r = Rig::new(PriceScaleOptions::default());
        let before = r.y();
        // autoscaled: a vertical drag only pans time, y stays fitted
        let x0 = r.state.cam.x;
        r.drag(Pos2::new(400.0, 200.0), Pos2::new(400.0, 400.0));
        assert_eq!(r.y(), before);
        assert_eq!(r.state.cam.x, x0);
        // manual: dragging down 100 points moves the range up by 100/578 of it
        r.state.set_auto_scale(0, PriceScaleId::Right, false);
        r.frame(vec![]);
        let y0 = r.y();
        r.drag(Pos2::new(400.0, 200.0), Pos2::new(400.0, 300.0));
        let y1 = r.y();
        let expect = (y0.1 - y0.0) * 100.0 / 578.0;
        assert!(
            ((y1.0 - y0.0) - expect).abs() < expect * 1e-3,
            "{y0:?} -> {y1:?}"
        );
        assert!(((y1.1 - y1.0) - (y0.1 - y0.0)).abs() < 1e-9);
    }

    #[test]
    fn dragging_the_time_axis_zooms_keeping_the_right_edge() {
        let mut r = Rig::new(PriceScaleOptions::default());
        let x0 = r.state.cam.x;
        // dragging right (600 -> 330 points from the right edge) narrows
        // the bars: more of them fit, keeping the right edge
        r.drag(Pos2::new(330.0, 590.0), Pos2::new(600.0, 590.0));
        let x1 = r.state.cam.x;
        assert!((x1.1 - x0.1).abs() < 1e-9, "right edge kept");
        let w = (x0.1 - x0.0) * (930.0 - 330.0) / (930.0 - 600.0);
        assert!(((x1.1 - x1.0) - w).abs() < 1e-6, "{x0:?} -> {x1:?}");
        // double-click: back to the default zoom at the latest bars
        r.double_click(Pos2::new(400.0, 590.0));
        assert!(r.state.cam.x.1 > 2000.0 && (r.state.cam.x.0 - 1700.0).abs() < 1e-9);
    }

    #[test]
    fn the_wheel_zooms_over_the_price_axis_too() {
        let mut r = Rig::new(PriceScaleOptions::default());
        let w0 = r.state.cam.width();
        r.frame(vec![Event::PointerMoved(Pos2::new(960.0, 300.0))]);
        r.frame(vec![Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, 200.0),
            phase: egui::TouchPhase::Move,
            modifiers: Modifiers::NONE,
        }]);
        for _ in 0..30 {
            r.frame(vec![]);
        }
        assert!(
            r.state.cam.width() < w0 * 0.9,
            "{} vs {w0}",
            r.state.cam.width()
        );
    }

    #[test]
    fn an_inverted_scale_puts_high_prices_low() {
        let mut r = Rig::new(PriceScaleOptions::default().invert_scale(true));
        r.frame(vec![]);
        let (lo, hi) = r.y();
        let (ylo, yhi) = (
            r.state.price_to_y(lo).unwrap(),
            r.state.price_to_y(hi).unwrap(),
        );
        assert!(yhi > ylo, "high price below the low one: {ylo} {yhi}");
        let back = r.state.y_to_price(ylo).unwrap();
        assert!((back - lo).abs() < (hi - lo) * 1e-6);
        // dragging the axis of an inverted scale still zooms in when dragged up
        let span = hi - lo;
        r.drag(Pos2::new(960.0, 400.0), Pos2::new(960.0, 200.0));
        assert!(r.y().1 - r.y().0 < span * 0.8);
    }

    #[test]
    fn autoscale_turned_on_survives_a_time_reset() {
        // option off; turned on by the user; a double-click on the pane
        // (show_last) must not bring the option's "off" back
        let mut r = Rig::new(PriceScaleOptions::default().auto_scale(false));
        assert!(!r.state.auto_scale(0, PriceScaleId::Right));
        r.state.set_auto_scale(0, PriceScaleId::Right, true);
        r.frame(vec![]);
        r.double_click(Pos2::new(400.0, 300.0));
        r.frame(vec![]);
        assert!(r.state.auto_scale(0, PriceScaleId::Right));
    }

    #[test]
    fn a_scale_reused_later_starts_fitted() {
        let mut r = Rig::new(PriceScaleOptions::default());
        let closes: Vec<f64> = r.series.bars().iter().map(|b| b.close * 10.0).collect();
        r.pane_line = Some(LineSeries::new(&closes));
        r.frame(vec![]);
        r.frame(vec![]);
        r.state.set_auto_scale(1, PriceScaleId::Right, false);
        r.frame(vec![]);
        assert!(!r.state.auto_scale(1, PriceScaleId::Right));
        // pane removed and added back: fitted (autoscale) again
        let line = r.pane_line.take();
        r.frame(vec![]);
        r.pane_line = line;
        r.frame(vec![]);
        assert!(r.state.auto_scale(1, PriceScaleId::Right));
    }

    #[test]
    fn the_wheel_over_the_time_axis_zooms_around_the_pointer() {
        let mut r = Rig::new(PriceScaleOptions::default());
        let at = 100.0;
        let before = r.state.x_to_logical(at).unwrap();
        r.wheel(Pos2::new(at, 590.0), 200.0);
        let after = r.state.x_to_logical(at).unwrap();
        assert!((after - before).abs() < 0.05, "{before} -> {after}");
        assert!(r.state.cam.width() < 300.0);
    }

    #[test]
    fn a_lost_release_does_not_block_the_wheel() {
        let mut r = Rig::new(PriceScaleOptions::default());
        r.state.axis_drag = Some(AxisDrag::Time {
            start: 0.0,
            width: 1.0,
        });
        let w0 = r.state.cam.width();
        r.wheel(Pos2::new(400.0, 300.0), 200.0);
        assert!(r.state.axis_drag.is_none());
        assert!(r.state.cam.width() < w0 * 0.9);
    }

    #[test]
    fn disabled_axes_ignore_drags_and_double_clicks() {
        let mut r = Rig::new(PriceScaleOptions::default());
        r.axis = AxisInteraction::NONE;
        r.frame(vec![]);
        let (x0, y0) = (r.state.cam.x, r.y());
        r.drag(Pos2::new(960.0, 400.0), Pos2::new(800.0, 200.0));
        r.drag(Pos2::new(300.0, 590.0), Pos2::new(600.0, 590.0));
        r.double_click(Pos2::new(960.0, 300.0));
        assert_eq!((r.state.cam.x, r.y()), (x0, y0));
        assert!(r.state.auto_scale(0, PriceScaleId::Right));
    }

    #[test]
    fn only_the_primary_button_scales_an_axis() {
        let mut r = Rig::new(PriceScaleOptions::default());
        let y0 = r.y();
        r.drag_with(
            Pos2::new(960.0, 400.0),
            Pos2::new(960.0, 200.0),
            PointerButton::Secondary,
        );
        assert_eq!(r.y(), y0);
        assert!(r.state.auto_scale(0, PriceScaleId::Right));
    }

    #[test]
    fn percentage_scales_start_autoscaled() {
        let opts = PriceScaleOptions::default()
            .mode(PriceScaleMode::Percentage)
            .auto_scale(false);
        let r = Rig::new(opts);
        assert!(r.state.auto_scale(0, PriceScaleId::Right));
    }

    #[test]
    fn hidden_series_keep_out_of_the_fit() {
        let mut r = Rig::new(PriceScaleOptions::default());
        let fitted = r.y();
        // a line far above the candles on the same scale
        let high: Vec<f64> = r.series.bars().iter().map(|b| b.close * 3.0).collect();
        let hidden = SeriesOptions::default().visible(false);
        r.line = Some((LineSeries::new(&high), hidden));
        r.frame(vec![]);
        r.frame(vec![]);
        assert_eq!(r.y(), fitted, "hidden: no change");
        r.line.as_mut().unwrap().1 = SeriesOptions::default();
        r.frame(vec![]);
        r.frame(vec![]);
        assert!(r.y().1 > fitted.1 * 2.0, "shown: fitted in");
    }

    #[test]
    fn the_magnet_snaps_the_crosshair_to_the_close() {
        let mut r = Rig::new(PriceScaleOptions::default());
        r.crosshair = CrosshairOptions::lightweight().mode(CrosshairMode::Magnet);
        r.frame(vec![Event::PointerMoved(Pos2::new(500.0, 50.0))]);
        r.frame(vec![]);
        let h = r.hovered.expect("hovering the pane");
        let close = h.bar.close;
        assert!((h.crosshair_price.unwrap() - close).abs() < close * 1e-6);
        assert!(
            (h.price.unwrap() - close).abs() > close * 1e-4,
            "pointer elsewhere"
        );
        // plain crosshair: the line follows the pointer
        r.crosshair = CrosshairOptions::default();
        r.frame(vec![]);
        let h = r.hovered.unwrap();
        assert_eq!(h.crosshair_price, h.price);
    }

    #[test]
    fn a_last_visible_price_line_reuploads_alone() {
        let mut r = Rig::new(PriceScaleOptions::default());
        r.main_last_value = Some(LastValue::default().source(PriceLineSource::LastVisible));
        r.frame(vec![]);
        // scroll back so the last bar in view changes while panning
        r.state.set_visible_logical_range(1000.0, 1300.0);
        r.frame(vec![]);
        let (stamp, live) = (r.state.stamp, r.state.live[0].3);
        // a pan within one bar: nothing new to upload
        r.drag(Pos2::new(500.0, 300.0), Pos2::new(500.5, 300.0));
        assert_eq!((r.state.stamp, r.state.live[0].3), (stamp, live));
        // a pan across bars: only the live line gets a new stamp
        r.drag(Pos2::new(500.0, 300.0), Pos2::new(530.0, 300.0));
        assert_eq!(r.state.stamp, stamp, "cached layers untouched");
        assert_ne!(r.state.live[0].3, live);
    }

    #[test]
    fn magnet_ohlc_snaps_to_the_nearest_of_four() {
        let mut r = Rig::new(PriceScaleOptions::default());
        r.crosshair = CrosshairOptions::lightweight().mode(CrosshairMode::MagnetOhlc);
        // hover just above the bar under x = 500: its high is nearest
        r.frame(vec![Event::PointerMoved(Pos2::new(500.0, 300.0))]);
        r.frame(vec![]);
        let b = r.hovered.unwrap().bar;
        let y_high = r.state.price_to_y(b.high).unwrap() - 2.0;
        r.frame(vec![Event::PointerMoved(Pos2::new(500.0, y_high))]);
        r.frame(vec![]);
        let h = r.hovered.unwrap();
        assert_eq!(h.bar, b);
        assert!((h.crosshair_price.unwrap() - b.high).abs() < b.high * 1e-6);
    }

    #[test]
    fn a_runtime_autoscale_is_forgotten_with_its_scale() {
        // pane 1's right scale: autoscale off by option, turned on at run
        // time, dropped (nothing in view), then its series removed and
        // added back: it starts afresh from its options (manual)
        let mut r = Rig::new(PriceScaleOptions::default());
        let mut v = vec![f64::NAN; 1500];
        v.extend(r.series.bars()[1500..].iter().map(|b| b.close));
        r.pane_line = Some(LineSeries::new(&v));
        r.frame(vec![]);
        let key = (1, crate::PriceScaleId::Right);
        r.state.set_auto_scale(key.0, key.1, false);
        r.frame(vec![]);
        r.state.reset_price_scale(key.0, key.1);
        r.frame(vec![]);
        assert!(r.state.auto_scale(key.0, key.1));
        // the opt_auto of a default scale is on: emulate "off by option"
        r.state.scales.get_mut(&key).unwrap().opt_auto = false;
        r.state.set_visible_logical_range(100.0, 400.0); // all NaN
        r.frame(vec![]);
        assert!(!r.state.scales.contains_key(&key));
        assert!(r.state.kept_auto.contains(&key));
        let line = r.pane_line.take();
        r.frame(vec![]);
        assert!(r.state.kept_auto.is_empty(), "forgotten with the scale");
        r.pane_line = line;
        r.frame(vec![]);
    }
}
