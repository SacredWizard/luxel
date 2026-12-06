//! luxel demo: millions of candles + order-book heatmap + volume, GPU-rendered
//! inside egui via the `luxel-egui` widget.
//!
//! Native: `cargo run -p luxel-demo --release`
//! Web:    `examples/luxel-demo/build-web.sh`, then serve `examples/luxel-demo/web`.
//!
//! Options (env vars natively, URL query on the web, e.g. `?bars=10000000&bench=1`):
//! * `bars`: dataset size (default 1,000,000)
//! * `bench`: run a scripted zoom sweep and print frame-time stats
//! * `book`: start with the order-book heatmap on
//! * `view=all`: start fully zoomed out
//! * `kind=candles|bars|line|area|baseline`, `theme=light|dark`: starting view
//! * `scale=log|pct|idx`: price-scale mode; `panes=1`: MACD and RSI panes
//! * `invert=1`: inverted price scale; `autoscale=0`: start with the price
//!   scale fixed (drag the axis to scale it, the pane to move it)
//! * `curve=1`: curved lines; `labels=1`: series titles and last values
//! * `crosshair=magnet|ohlc|hidden`: lightweight-charts' crosshair modes;
//!   `source=visible`: price lines follow the last bar in view
//! * `back=N`: end the view N bars before the latest (with `last`);
//!   `hover=x,y`: hold the pointer there (screenshots of the crosshair)
//! * `last=N`: show the last N bars; `toolbar=0`: hide the controls (screenshots)
//! * `shot=path.ppm` (native only): save a screenshot after a few frames and exit

use eframe::egui;
use luxel_core::{Heatmap, Rgba, Shape};
use luxel_egui::{
    Chart, ChartState, ChartStyle, CrosshairMode, CrosshairOptions, PriceScaleId, PriceScaleMode,
    PriceScaleOptions, Series,
};
use luxel_finance::{
    AreaStyle, BarStyle, BaselineStyle, HistogramSeries, LastValue, LineDash, LineSeries,
    LineStyle, LineType, Marker, MarkerPosition, Markers, OhlcSeries, PriceLine, PriceLineSource,
    ema, random_walk, sma, synthetic_book,
};

/// How the main series is drawn (the lightweight-charts series types).
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Candles,
    Bars,
    Line,
    Area,
    Baseline,
}

/// Bars of synthetic order-book history (one heatmap column per bar).
const BOOK_BARS: usize = 20_000;
const BOOK_ROWS: usize = 160;

struct App {
    series: OhlcSeries,
    sma50: LineSeries,
    ema200: LineSeries,
    closes: LineSeries,
    /// Baseline series base: the average close of the last 5,000 bars, so the
    /// recent price swings back and forth across it.
    baseline_base: f64,
    macd: HistogramSeries,
    macd_line: LineSeries,
    macd_signal: LineSeries,
    rsi: LineSeries,
    trades: Markers,
    book: Heatmap,
    chart: ChartState,
    kind: Kind,
    light: bool,
    show_ma: bool,
    show_trades: bool,
    show_volume: bool,
    show_book: bool,
    show_panes: bool,
    mode: PriceScaleMode,
    inverted: bool,
    curved: bool,
    /// Titles and last-value labels / lines on the indicator series.
    labels: bool,
    /// `None`: the plain crosshair; else lightweight-charts' in this mode.
    crosshair: Option<CrosshairMode>,
    /// Price lines follow the last bar in view instead of the latest bar.
    source_visible: bool,
    /// A pointer position held every frame (`hover=x,y`).
    hover: Option<egui::Pos2>,
    /// Autoscale option of the main price scale (the chart turns it off
    /// when the axis is dragged; the toolbar shows the chart's state).
    auto_scale: bool,
    frames: u64,
    ui_ms: f64,
    bench: Option<Bench>,
    load_ms: f64,
}

/// Scripted zoom sweep: from 300 bars to the whole series and back, panning
/// along the way; records frame intervals and per-frame CPU time.
struct Bench {
    frame: usize,
    total: usize,
    last: f64,
    intervals: Vec<f64>,
    cpu: Vec<f64>,
    /// Price-axis range each frame, to measure how smoothly it moves.
    axis: Vec<(f64, f64)>,
    done: bool,
}

impl Bench {
    fn new() -> Self {
        Self {
            frame: 0,
            total: 600,
            last: 0.0,
            intervals: Vec::new(),
            axis: Vec::new(),
            cpu: Vec::new(),
            done: false,
        }
    }
}

fn option(name: &str) -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::var(format!("LUXEL_{}", name.to_uppercase())).ok()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let search = web_sys::window()?.location().search().ok()?;
        search.trim_start_matches('?').split('&').find_map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, "1"));
            (k == name).then(|| v.to_string())
        })
    }
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        luxel_egui::install(
            cc.wgpu_render_state
                .as_ref()
                .expect("luxel-demo needs the wgpu renderer"),
        );
        let n = option("bars")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1_000_000);
        let mut app = Self {
            series: OhlcSeries::default(),
            sma50: LineSeries::default(),
            ema200: LineSeries::default(),
            closes: LineSeries::default(),
            baseline_base: 0.0,
            macd: HistogramSeries::default(),
            macd_line: LineSeries::default(),
            macd_signal: LineSeries::default(),
            rsi: LineSeries::default(),
            trades: Markers::default(),
            book: Heatmap::new(1, 0, 0.0, 1.0),
            chart: ChartState::default(),
            kind: Kind::Candles,
            light: false,
            show_ma: true,
            show_trades: true,
            show_volume: true,
            show_book: option("book").is_some() || option("bench").is_some(),
            show_panes: option("panes").is_some(),
            mode: match option("scale").as_deref() {
                Some("log") => PriceScaleMode::Logarithmic,
                Some("pct") => PriceScaleMode::Percentage,
                Some("idx") => PriceScaleMode::IndexedTo100,
                _ => PriceScaleMode::Normal,
            },
            inverted: option("invert").is_some_and(|v| v != "0"),
            curved: option("curve").is_some_and(|v| v != "0"),
            labels: option("labels").is_some_and(|v| v != "0"),
            source_visible: option("source").as_deref() == Some("visible"),
            hover: option("hover").and_then(|v| {
                let (x, y) = v.split_once(',')?;
                Some(egui::pos2(x.parse().ok()?, y.parse().ok()?))
            }),
            crosshair: match option("crosshair").as_deref() {
                Some("magnet") => Some(CrosshairMode::Magnet),
                Some("ohlc") => Some(CrosshairMode::MagnetOhlc),
                Some("hidden") => Some(CrosshairMode::Hidden),
                _ => None,
            },
            auto_scale: option("autoscale").as_deref() != Some("0"),
            frames: 0,
            ui_ms: 0.0,
            bench: option("bench").map(|_| Bench::new()),
            load_ms: 0.0,
        };
        app.load(n);
        app.kind = match option("kind").as_deref() {
            Some("bars") => Kind::Bars,
            Some("line") => Kind::Line,
            Some("area") => Kind::Area,
            Some("baseline") => Kind::Baseline,
            _ => Kind::Candles,
        };
        app.light = option("theme").as_deref() == Some("light");
        if let Some(last) = option("last").and_then(|v| v.parse::<usize>().ok()) {
            app.chart.show_last(n, last);
            if let Some(back) = option("back").and_then(|v| v.parse::<usize>().ok()) {
                let end = n.saturating_sub(back) as f64;
                app.chart
                    .set_visible_logical_range(end - last as f64, end + 2.0);
            }
        }
        if option("view").as_deref() == Some("all") {
            app.chart.show_all(n);
        }
        app
    }

    fn load(&mut self, n: usize) {
        let bars = random_walk(n, 42);
        let fast = sma(&bars, 50);
        let slow = ema(&bars, 200);
        // demo trades: markers where SMA50 crosses EMA200
        let mut trades = Vec::new();
        for i in 1..bars.len() {
            let (a0, b0, a1, b1) = (fast[i - 1], slow[i - 1], fast[i], slow[i]);
            if !(a0.is_finite() && a1.is_finite()) {
                continue;
            }
            if a0 <= b0 && a1 > b1 {
                trades.push(
                    Marker::new(
                        i,
                        MarkerPosition::BelowBar,
                        Shape::ArrowUp,
                        Rgba::rgb(38, 166, 154),
                    )
                    .text("Buy"),
                );
            } else if a0 >= b0 && a1 < b1 {
                trades.push(
                    Marker::new(
                        i,
                        MarkerPosition::AboveBar,
                        Shape::ArrowDown,
                        Rgba::rgb(239, 83, 80),
                    )
                    .text("Sell"),
                );
            }
        }
        self.trades = Markers::new(trades);
        self.sma50 = LineSeries::new(&fast);
        self.ema200 = LineSeries::new(&slow);
        self.book = synthetic_book(&bars, n.saturating_sub(BOOK_BARS), BOOK_ROWS, 7);
        let t = now_ms();
        self.series = OhlcSeries::new(bars);
        self.load_ms = now_ms() - t; // OHLC pyramid build (comparable to setData)
        self.closes = self.series.closes();
        let bars = self.series.bars();
        let tail = &bars[bars.len().saturating_sub(5_000)..];
        self.baseline_base = tail.iter().map(|b| b.close).sum::<f64>() / tail.len().max(1) as f64;
        // indicator panes are built on first use (they cost memory)
        self.macd = HistogramSeries::default();
        self.macd_line = LineSeries::default();
        self.macd_signal = LineSeries::default();
        self.rsi = LineSeries::default();
        self.chart.show_last(n, 300);
        self.chart.data_changed();
    }

    /// MACD (12, 26, 9) and RSI (14) for the indicator panes.
    fn build_indicators(&mut self) {
        if self.rsi.len() == self.series.len() {
            return;
        }
        let bars = self.series.bars();
        let (e12, e26) = (ema(bars, 12), ema(bars, 26));
        let macd: Vec<f64> = e12.iter().zip(&e26).map(|(a, b)| a - b).collect();
        let signal = ema_of(&macd, 9);
        let hist: Vec<f64> = macd.iter().zip(&signal).map(|(m, s)| m - s).collect();
        let (up, down) = (Rgba::rgb(38, 166, 154), Rgba::rgb(239, 83, 80));
        let colors = hist
            .iter()
            .map(|h| Some(if *h >= 0.0 { up } else { down }.with_alpha(170)))
            .collect();
        self.macd = HistogramSeries::with_colors(&hist, colors);
        self.macd_line = LineSeries::new(&macd);
        self.macd_signal = LineSeries::new(&signal);
        self.rsi = LineSeries::new(&rsi(bars, 14));
    }

    fn drive_bench(&mut self, ctx: &egui::Context) {
        let n = self.series.len();
        let Some(b) = &mut self.bench else { return };
        if b.done {
            return;
        }
        let t = now_ms();
        if b.frame > 0 {
            b.intervals.push(t - b.last);
            b.cpu.push(self.ui_ms);
            b.axis.push(self.chart.cam.y);
        }
        b.last = t;
        // 0..1..0 sweep, log-spaced visible width from 300 bars to all bars
        let p = b.frame as f64 / b.total as f64;
        let s = 1.0 - (2.0 * p - 1.0).abs();
        let w = 300f64 * (n as f64 / 300.0).max(1.0).powf(s);
        let end = n as f64 - (n as f64 - w).max(0.0) * 0.3 * s;
        self.chart.cam.x = (end - w, end);
        b.frame += 1;
        ctx.request_repaint();
        if b.frame > b.total {
            b.done = true;
            let stats = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.total_cmp(b));
                let q = |f: f64| v[((v.len() - 1) as f64 * f) as usize];
                (
                    v.iter().sum::<f64>() / v.len() as f64,
                    q(0.5),
                    q(0.95),
                    q(0.99),
                    *v.last().unwrap(),
                )
            };
            // axis smoothness: largest single-frame move and p99 per-frame
            // acceleration of either axis end, in % of the axis height
            let ax = &b.axis;
            let mut step = 0.0f64;
            let mut acc: Vec<f64> = Vec::new();
            for i in 1..ax.len() {
                let h = (ax[i].1 - ax[i].0).max(1e-12);
                let d = ((ax[i].0 - ax[i - 1].0).abs()).max((ax[i].1 - ax[i - 1].1).abs());
                step = step.max(d / h * 100.0);
                if i >= 2 {
                    let a0 = ax[i].0 - 2.0 * ax[i - 1].0 + ax[i - 2].0;
                    let a1 = ax[i].1 - 2.0 * ax[i - 1].1 + ax[i - 2].1;
                    acc.push(a0.abs().max(a1.abs()) / h * 100.0);
                }
            }
            acc.sort_by(|a, b| a.total_cmp(b));
            let acc99 = acc
                .get((acc.len().max(1) - 1) * 99 / 100)
                .copied()
                .unwrap_or(0.0);
            let (im, i50, i95, i99, imax) = stats(&mut b.intervals);
            let (cm, c50, c95, c99, cmax) = stats(&mut b.cpu);
            let json = format!(
                "{{\"engine\":\"luxel\",\"bars\":{n},\"load_ms\":{:.0},\"frames\":{},\"fps\":{:.1},\"interval_ms\":{{\"mean\":{im:.2},\"p50\":{i50:.2},\"p95\":{i95:.2},\"p99\":{i99:.2},\"max\":{imax:.2}}},\"cpu_ms\":{{\"mean\":{cm:.3},\"p50\":{c50:.3},\"p95\":{c95:.3},\"p99\":{c99:.3},\"max\":{cmax:.3}}},\"rebuilds\":{},\"axis_max_step_pct\":{step:.2},\"axis_accel_p99_pct\":{acc99:.3}}}",
                self.load_ms,
                b.total,
                1000.0 / im,
                self.chart.stats.rebuilds
            );
            log_line(&format!("LUXEL_BENCH {json}"));
        }
    }
}

impl eframe::App for App {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw: &mut egui::RawInput) {
        if let Some(p) = self.hover {
            raw.events.push(egui::Event::PointerMoved(p));
        }
    }

    fn ui(&mut self, root: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = root.ctx().clone();
        let t0 = now_ms();
        self.drive_bench(&ctx);
        let toolbar = option("toolbar").as_deref() != Some("0");
        if toolbar {
            egui::Panel::top("bar").show(root, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("luxel");
                    for (label, n) in [("100K", 100_000), ("1M", 1_000_000), ("10M", 10_000_000)] {
                        if ui
                            .selectable_label(self.series.len() == n, format!("{label} bars"))
                            .clicked()
                        {
                            self.load(n);
                        }
                    }
                    ui.separator();
                    for (k, label) in [
                        (Kind::Candles, "Candles"),
                        (Kind::Bars, "Bars"),
                        (Kind::Line, "Line"),
                        (Kind::Area, "Area"),
                        (Kind::Baseline, "Baseline"),
                    ] {
                        ui.selectable_value(&mut self.kind, k, label);
                    }
                    ui.separator();
                    ui.checkbox(&mut self.show_ma, "SMA50 / EMA200");
                    ui.checkbox(&mut self.show_trades, "Trades");
                    ui.checkbox(&mut self.show_volume, "Volume");
                    ui.checkbox(&mut self.show_book, "Order book (last 20K bars)");
                    ui.checkbox(&mut self.show_panes, "MACD / RSI panes");
                    egui::ComboBox::from_id_salt("scale-mode")
                        .selected_text(mode_label(self.mode))
                        .show_ui(ui, |ui| {
                            for m in [
                                PriceScaleMode::Normal,
                                PriceScaleMode::Logarithmic,
                                PriceScaleMode::Percentage,
                                PriceScaleMode::IndexedTo100,
                            ] {
                                ui.selectable_value(&mut self.mode, m, mode_label(m));
                            }
                        });
                    ui.checkbox(&mut self.inverted, "Inverted");
                    ui.checkbox(&mut self.curved, "Curved");
                    ui.checkbox(&mut self.labels, "Series labels");
                    egui::ComboBox::from_id_salt("crosshair")
                        .selected_text(crosshair_label(self.crosshair))
                        .show_ui(ui, |ui| {
                            for m in [
                                None,
                                Some(CrosshairMode::Magnet),
                                Some(CrosshairMode::MagnetOhlc),
                                Some(CrosshairMode::Hidden),
                            ] {
                                ui.selectable_value(&mut self.crosshair, m, crosshair_label(m));
                            }
                        });
                    let mut auto = self.chart.auto_scale(0, PriceScaleId::Right);
                    if ui
                        .checkbox(&mut auto, "Auto scale")
                        .on_hover_text(
                            "Drag the price axis to scale it, the pane to move it; \
                             double-click the axis to fit again",
                        )
                        .changed()
                    {
                        self.chart.set_auto_scale(0, PriceScaleId::Right, auto);
                    }
                    ui.checkbox(&mut self.light, "Light");
                    ui.separator();
                    let s = self.chart.stats;
                    ui.label(format!(
                        "LOD {} | {} instances | rebuild {:.2} ms | ui {:.2} ms | {:.0} fps",
                        s.lod_level,
                        s.instances,
                        s.build_ms,
                        self.ui_ms,
                        1.0 / ctx.input(|i| i.stable_dt).max(1e-6)
                    ));
                });
            });
        }
        if self.show_panes {
            self.build_indicators();
        }
        let bg = if self.light {
            egui::Color32::from_rgb(252, 252, 251)
        } else {
            egui::Color32::from_rgb(18, 20, 26)
        };
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(bg))
            .show(root, |ui| {
                let mut style = if self.light {
                    ChartStyle::light()
                } else {
                    ChartStyle::dark()
                };
                if let Some(t) = option("smooth").and_then(|v| v.parse().ok()) {
                    style.y_smooth_secs = t; // e.g. smooth=0 to compare with snapping
                }
                let blue = Rgba::rgb(41, 98, 255);
                let lt = if self.curved {
                    LineType::Curved
                } else {
                    LineType::Simple
                };
                // titles and last values on the indicators, when asked for
                let source = if self.source_visible {
                    PriceLineSource::LastVisible
                } else {
                    PriceLineSource::LastBar
                };
                let (lv, title) = if self.labels {
                    (LastValue::default().source(source), true)
                } else {
                    (LastValue::HIDDEN, false)
                };
                let t = |s: &'static str| if title { s } else { "" };
                let main = match self.kind {
                    Kind::Candles => Some(Series::Candles(&self.series, Default::default())),
                    Kind::Bars => Some(Series::Bars(&self.series, BarStyle::default())),
                    Kind::Line => Some(Series::Line(
                        &self.closes,
                        LineStyle::new(blue).line_type(lt),
                    )),
                    Kind::Area => Some(Series::Area(
                        &self.closes,
                        AreaStyle {
                            line: LineStyle::new(blue).line_type(lt),
                            ..AreaStyle::new(blue)
                        },
                    )),
                    Kind::Baseline => Some(Series::Baseline(
                        &self.closes,
                        BaselineStyle {
                            line_type: lt,
                            ..BaselineStyle::new(self.baseline_base)
                        },
                    )),
                };
                let mut chart = Chart::new("main", &self.series)
                    .main(main)
                    .volume(self.show_volume)
                    .style(style)
                    .price_scale(
                        0,
                        PriceScaleId::Right,
                        PriceScaleOptions::default()
                            .mode(self.mode)
                            .invert_scale(self.inverted)
                            .auto_scale(self.auto_scale),
                    );
                if self.show_book {
                    chart = chart.heatmap(&self.book);
                }
                if let Some(m) = self.crosshair {
                    chart = chart.crosshair(CrosshairOptions::lightweight().mode(m));
                }
                if self.source_visible {
                    chart = chart.last_value_options(
                        LastValue::default().dash(LineDash::Dotted).source(source),
                    );
                }
                // hidden (not removed) when off: the layout stays put
                chart = chart
                    .line(
                        &self.sma50,
                        LineStyle::new(Rgba::rgb(255, 193, 7))
                            .width(1.5)
                            .line_type(lt),
                    )
                    .visible(self.show_ma)
                    .title(t("SMA 50"))
                    .last_value_options(lv)
                    .line(
                        &self.ema200,
                        LineStyle::new(Rgba::rgb(171, 71, 188))
                            .width(1.5)
                            .line_type(lt),
                    )
                    .visible(self.show_ma)
                    .title(t("EMA 200"))
                    .last_value_options(lv);
                if self.show_trades {
                    chart = chart.markers(&self.trades);
                }
                if let Some(b) = self
                    .series
                    .bars()
                    .get(self.series.len().saturating_sub(120))
                {
                    chart = chart
                        .price_line(PriceLine::new(b.close, Rgba::rgb(255, 152, 0)).title("entry"));
                }
                if self.show_panes {
                    // pane 1: MACD histogram + lines; pane 2: RSI on a left scale
                    chart = chart
                        .pane(1)
                        .histogram(&self.macd, Default::default())
                        .line(&self.macd_line, LineStyle::new(blue).width(1.5))
                        .title(t("MACD"))
                        .last_value_options(lv)
                        .line(
                            &self.macd_signal,
                            LineStyle::new(Rgba::rgb(255, 152, 0)).width(1.5),
                        )
                        .title(t("Signal"))
                        .last_value_options(lv)
                        .pane(2)
                        .scale(PriceScaleId::Left)
                        .line(
                            &self.rsi,
                            LineStyle::new(Rgba::rgb(171, 71, 188)).width(1.5),
                        )
                        .title(t("RSI 14"))
                        .last_value_options(lv);
                }
                chart.show(ui, &mut self.chart);
            });
        self.ui_ms = now_ms() - t0;
        self.frames += 1;
        self.debug_screenshot(&ctx);
    }
}

impl App {
    /// `LUXEL_SHOT=out.ppm` saves a screenshot after a few frames and exits.
    #[cfg(not(target_arch = "wasm32"))]
    fn debug_screenshot(&mut self, ctx: &egui::Context) {
        let Some(path) = option("shot") else { return };
        let wait = if self.bench.is_some() { 620 } else { 30 };
        if self.frames == wait {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        }
        let shot = ctx.input(|i| {
            i.raw.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(img) = shot {
            let [w, h] = img.size;
            let mut ppm = format!("P6 {w} {h} 255\n").into_bytes();
            for p in &img.pixels {
                ppm.extend_from_slice(&[p.r(), p.g(), p.b()]);
            }
            std::fs::write(&path, ppm).unwrap();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        ctx.request_repaint();
    }

    #[cfg(target_arch = "wasm32")]
    fn debug_screenshot(&mut self, _ctx: &egui::Context) {}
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

#[cfg(not(target_arch = "wasm32"))]
fn log_line(s: &str) {
    eprintln!("{s}");
}

#[cfg(target_arch = "wasm32")]
fn log_line(s: &str) {
    web_sys::console::log_1(&s.into());
    if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
        doc.set_title(s);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 800.0])
            .with_title("luxel demo"),
        ..Default::default()
    };
    eframe::run_native(
        "luxel demo",
        opts,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast;
    std::panic::set_hook(Box::new(|p| {
        web_sys::console::error_1(&format!("luxel panic: {p}").into())
    }));
    wasm_bindgen_futures::spawn_local(async {
        let window = web_sys::window().expect("window");
        let doc = window.document().expect("document");
        // eframe drops the initial font-texture upload if its first frame runs
        // while the page is hidden, then panics on the next frame. Wait until
        // the page is visible (re-checked after every visibility change) and
        // start in the same task, so there is no gap for it to hide again.
        while doc.hidden() {
            let p = js_sys::Promise::new(&mut |resolve, _| {
                let _ = doc.add_event_listener_with_callback("visibilitychange", &resolve);
            });
            let _ = wasm_bindgen_futures::JsFuture::from(p).await;
        }
        let canvas = doc
            .get_element_by_id("luxel")
            .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            .expect("canvas #luxel");
        eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| Ok(Box::new(App::new(cc)))),
            )
            .await
            .expect("start");
    });
}

fn crosshair_label(m: Option<CrosshairMode>) -> &'static str {
    match m {
        None => "Plain crosshair",
        Some(CrosshairMode::Magnet) => "Magnet crosshair",
        Some(CrosshairMode::MagnetOhlc) => "Magnet OHLC crosshair",
        Some(CrosshairMode::Hidden) => "Hidden crosshair",
        Some(CrosshairMode::Normal) => "Normal crosshair",
    }
}

fn mode_label(m: PriceScaleMode) -> &'static str {
    match m {
        PriceScaleMode::Normal => "Normal scale",
        PriceScaleMode::Logarithmic => "Log scale",
        PriceScaleMode::Percentage => "% scale",
        PriceScaleMode::IndexedTo100 => "Indexed to 100",
    }
}

/// Exponential moving average of a value series (NaN until the first value).
fn ema_of(values: &[f64], period: usize) -> Vec<f64> {
    let k = 2.0 / (period as f64 + 1.0);
    let mut prev = f64::NAN;
    values
        .iter()
        .map(|v| {
            prev = if prev.is_nan() {
                *v
            } else {
                prev + k * (v - prev)
            };
            prev
        })
        .collect()
}

/// Wilder's relative strength index of the closes.
fn rsi(bars: &[luxel_finance::Bar], period: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; bars.len()];
    let (mut gain, mut loss) = (0.0, 0.0);
    for i in 1..bars.len() {
        let d = bars[i].close - bars[i - 1].close;
        let (g, l) = (d.max(0.0), (-d).max(0.0));
        if i <= period {
            gain += g / period as f64;
            loss += l / period as f64;
            if i < period {
                continue;
            }
        } else {
            gain = (gain * (period - 1) as f64 + g) / period as f64;
            loss = (loss * (period - 1) as f64 + l) / period as f64;
        }
        out[i] = if loss == 0.0 {
            100.0
        } else {
            100.0 - 100.0 / (1.0 + gain / loss)
        };
    }
    out
}
