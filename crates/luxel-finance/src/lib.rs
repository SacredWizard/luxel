//! # luxel-finance
//!
//! Financial charting on top of `luxel-core`, with the series types of
//! TradingView's lightweight-charts (candlestick, OHLC bar, line, area,
//! baseline, histogram), series markers and price lines. Every series keeps
//! an LOD pyramid, so millions of bars lower to about one primitive per
//! pixel, and a revision counter, so renderers can cache instances and
//! still pick up `push`/`update_last` automatically.
//!
//! Series are addressed by **bar index** (x = index), so session gaps never
//! show as empty space; all series drawn together share that index space.

mod curve;
mod lower;
mod markers;
mod style;

pub use lower::{
    Lod, MAX_CURVE_STEPS, PriceMap, area, avg_volume, baseline, candles, curve_steps_for,
    histogram, hline, line, marker_radius, ohlc_bars, volume,
};
pub use markers::{
    LastValue, Marker, MarkerLabel, MarkerPosition, Markers, PriceLine, PriceLineSource, markers,
    price_lines,
};
pub use style::{
    AreaStyle, BarStyle, BaselineStyle, CandleStyle, HistogramStyle, LineDash, LineLod, LineStyle,
    LineType,
};

use luxel_core::{Aggregate, Heatmap, MinMax, Pyramid, Rgba};

/// One OHLCV bar. `time` is a Unix timestamp in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Bar {
    pub time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

impl Bar {
    pub fn new(time: i64, open: f64, high: f64, low: f64, close: f64, volume: f64) -> Self {
        Self {
            time,
            open,
            high,
            low,
            close,
            volume,
        }
    }
}

impl Aggregate for Bar {
    /// Coarser candle: first open, last close, true high/low, summed volume.
    #[inline]
    fn merge(&self, next: &Self) -> Self {
        Bar {
            time: self.time,
            open: self.open,
            high: self.high.max(next.high),
            low: self.low.min(next.low),
            close: next.close,
            volume: self.volume + next.volume,
        }
    }
}

/// OHLCV bars with an LOD pyramid. Bars must be in time order.
#[derive(Clone, Debug, Default)]
pub struct OhlcSeries {
    pyramid: Pyramid<Bar>,
    revision: u64,
}

impl OhlcSeries {
    pub fn new(bars: Vec<Bar>) -> Self {
        Self {
            pyramid: Pyramid::build(bars),
            revision: 0,
        }
    }
    pub fn len(&self) -> usize {
        self.pyramid.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pyramid.is_empty()
    }
    pub fn bars(&self) -> &[Bar] {
        self.pyramid.base()
    }
    pub fn pyramid(&self) -> &Pyramid<Bar> {
        &self.pyramid
    }
    /// Append a bar (real-time). `O(log n)`.
    pub fn push(&mut self, b: Bar) {
        self.pyramid.push(b);
        self.revision += 1;
    }
    /// Replace the last (still forming) bar. `O(log n)`.
    pub fn update_last(&mut self, b: Bar) {
        self.pyramid.update_last(b);
        self.revision += 1;
    }
    /// Changes on every mutation; renderers use it to invalidate caches.
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn time_at(&self, idx: usize) -> Option<i64> {
        self.bars().get(idx).map(|b| b.time)
    }
    /// Index of the bar at `time_ms` (`Ok`), or where it would be (`Err`).
    pub fn index_of_time(&self, time_ms: i64) -> Result<usize, usize> {
        self.bars().binary_search_by_key(&time_ms, |b| b.time)
    }
    /// (lowest low, highest high) over bar indices `[s, e)` in `O(log n)`.
    pub fn price_range(&self, s: usize, e: usize) -> Option<(f64, f64)> {
        self.pyramid.query(s, e).map(|b| (b.low, b.high))
    }
    /// Closing prices, e.g. to draw the series as a line or area.
    pub fn closes(&self) -> LineSeries {
        LineSeries::new(&self.bars().iter().map(|b| b.close).collect::<Vec<_>>())
    }
}

/// One value per bar (indicators, line/area/baseline series) with a min/max
/// pyramid. `NaN` marks a gap.
#[derive(Clone, Debug, Default)]
pub struct LineSeries {
    pyramid: Pyramid<MinMax>,
    revision: u64,
}

impl LineSeries {
    pub fn new(values: &[f64]) -> Self {
        Self {
            pyramid: Pyramid::build(values.iter().map(|v| MinMax::point(*v)).collect()),
            revision: 0,
        }
    }
    pub fn len(&self) -> usize {
        self.pyramid.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pyramid.is_empty()
    }
    pub fn pyramid(&self) -> &Pyramid<MinMax> {
        &self.pyramid
    }
    pub fn value(&self, idx: usize) -> Option<f64> {
        self.pyramid.base().get(idx).map(|m| m.min)
    }
    pub fn push(&mut self, v: f64) {
        self.pyramid.push(MinMax::point(v));
        self.revision += 1;
    }
    pub fn update_last(&mut self, v: f64) {
        self.pyramid.update_last(MinMax::point(v));
        self.revision += 1;
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    /// (min, max) of finite values over `[s, e)` in `O(log n)`.
    pub fn range(&self, s: usize, e: usize) -> Option<(f64, f64)> {
        self.pyramid
            .query(s, e)
            .filter(|m| m.min.is_finite() && m.max.is_finite())
            .map(|m| (m.min, m.max))
    }
}

/// Min and max of a span of values with the index of each, so a zoomed-out
/// histogram column can take the colour of the bar that produced it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peak {
    pub min: f64,
    pub min_at: usize,
    pub max: f64,
    pub max_at: usize,
}

impl Peak {
    pub fn point(v: f64, at: usize) -> Self {
        Self {
            min: v,
            min_at: at,
            max: v,
            max_at: at,
        }
    }
}

impl Aggregate for Peak {
    /// NaN-aware: a NaN side never wins.
    #[inline]
    fn merge(&self, next: &Self) -> Self {
        let (min, min_at) = if next.min < self.min || self.min.is_nan() {
            (next.min, next.min_at)
        } else {
            (self.min, self.min_at)
        };
        let (max, max_at) = if next.max > self.max || self.max.is_nan() {
            (next.max, next.max_at)
        } else {
            (self.max, self.max_at)
        };
        Self {
            min,
            min_at,
            max,
            max_at,
        }
    }
}

/// Histogram values with optional per-bar colours.
#[derive(Clone, Debug, Default)]
pub struct HistogramSeries {
    pyramid: Pyramid<Peak>,
    colors: Vec<Option<Rgba>>,
    revision: u64,
}

impl HistogramSeries {
    pub fn new(values: &[f64]) -> Self {
        Self::with_colors(values, Vec::new())
    }
    /// Values with a colour each (`None` = the style's colour).
    pub fn with_colors(values: &[f64], colors: Vec<Option<Rgba>>) -> Self {
        let peaks = values
            .iter()
            .enumerate()
            .map(|(i, v)| Peak::point(*v, i))
            .collect();
        Self {
            pyramid: Pyramid::build(peaks),
            colors,
            revision: 0,
        }
    }
    pub fn len(&self) -> usize {
        self.pyramid.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pyramid.is_empty()
    }
    pub fn pyramid(&self) -> &Pyramid<Peak> {
        &self.pyramid
    }
    pub fn value(&self, idx: usize) -> Option<f64> {
        self.pyramid.base().get(idx).map(|p| p.min)
    }
    /// Append a value (real-time).
    pub fn push(&mut self, v: f64, color: Option<Rgba>) {
        let at = self.len();
        self.pyramid.push(Peak::point(v, at));
        if color.is_some() || !self.colors.is_empty() {
            self.colors.resize(at, None);
            self.colors.push(color);
        }
        self.revision += 1;
    }
    /// Replace the last value (the still forming bar).
    pub fn update_last(&mut self, v: f64, color: Option<Rgba>) {
        let Some(at) = self.len().checked_sub(1) else {
            return self.push(v, color);
        };
        self.pyramid.update_last(Peak::point(v, at));
        if color.is_some() || at < self.colors.len() {
            self.colors.resize(at + 1, None);
            self.colors[at] = color;
        }
        self.revision += 1;
    }
    pub fn set_color(&mut self, idx: usize, color: Rgba) {
        if idx >= self.colors.len() {
            self.colors.resize(idx + 1, None);
        }
        self.colors[idx] = Some(color);
        self.revision += 1;
    }
    pub fn color_at(&self, idx: usize) -> Option<Rgba> {
        self.colors.get(idx).copied().flatten()
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    /// (min, max) of finite values over `[s, e)` in `O(log n)`.
    pub fn range(&self, s: usize, e: usize) -> Option<(f64, f64)> {
        self.pyramid
            .query(s, e)
            .filter(|p| p.min.is_finite() && p.max.is_finite())
            .map(|p| (p.min, p.max))
    }
}

/// Synthetic order-book liquidity for bars `[start, end)`: one heatmap column
/// per bar, `rows` price buckets. Liquidity clusters near price, with
/// persistent "walls" that appear, linger and get eaten when price trades
/// through them. For demos and benchmarks.
pub fn synthetic_book(bars: &[Bar], start: usize, rows: usize, seed: u64) -> Heatmap {
    let span = &bars[start.min(bars.len())..];
    let lo = span.iter().map(|b| b.low).fold(f64::INFINITY, f64::min);
    let hi = span
        .iter()
        .map(|b| b.high)
        .fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = if lo.is_finite() && hi > lo {
        (lo, hi)
    } else {
        (0.0, 1.0)
    };
    let pad = (hi - lo) * 0.1;
    let (y0, dy) = (lo - pad, (hi - lo + 2.0 * pad) / rows as f64);
    let mut h = Heatmap::new(rows, start.min(bars.len()), y0, dy);
    let mut state = seed.max(1);
    let mut rnd = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f32 / (1u64 << 53) as f32
    };
    // (row, size, remaining life)
    let mut walls: Vec<(usize, f32, u32)> = Vec::new();
    let mut col = vec![0.0f32; rows];
    for b in span {
        let pr = ((b.close - y0) / dy) as f32;
        if rnd() < 0.04 {
            let off = (rnd() - 0.5) * rows as f32 * 0.5;
            let r = (pr + off).clamp(0.0, rows as f32 - 1.0) as usize;
            walls.push((r, 2.0 + rnd() * 5.0, 200 + (rnd() * 3000.0) as u32));
        }
        let (bl, bh) = (((b.low - y0) / dy) as usize, ((b.high - y0) / dy) as usize);
        walls.retain_mut(|w| {
            w.2 = w.2.saturating_sub(1);
            w.2 > 0 && !(w.0 >= bl && w.0 <= bh && rnd() < 0.5)
        });
        for (r, v) in col.iter_mut().enumerate() {
            let d = (r as f32 - pr).abs();
            *v = (2.0 * (-d / (rows as f32 * 0.06)).exp() + 0.3 * rnd()) * (0.6 + 0.4 * rnd());
        }
        for w in &walls {
            col[w.0] += w.1;
        }
        h.push_column(&col);
    }
    h
}

/// Simple moving average over closes. `NaN` until `period` bars are seen,
/// and `NaN` while the window contains a non-finite close; a bad tick does
/// not poison later values.
pub fn sma(bars: &[Bar], period: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; bars.len()];
    if period == 0 {
        return out;
    }
    let (mut sum, mut bad) = (0.0, 0usize);
    for i in 0..bars.len() {
        let v = bars[i].close;
        if v.is_finite() {
            sum += v
        } else {
            bad += 1
        }
        if i >= period {
            let old = bars[i - period].close;
            if old.is_finite() {
                sum -= old
            } else {
                bad -= 1
            }
        }
        if i + 1 >= period && bad == 0 {
            out[i] = sum / period as f64;
        }
    }
    out
}

/// Exponential moving average over closes, seeded with the first close.
pub fn ema(bars: &[Bar], period: usize) -> Vec<f64> {
    let k = 2.0 / (period as f64 + 1.0);
    let mut prev = f64::NAN;
    bars.iter()
        .map(|b| {
            prev = if prev.is_nan() {
                b.close
            } else {
                b.close * k + prev * (1.0 - k)
            };
            prev
        })
        .collect()
}

/// Deterministic random-walk bars for demos and benchmarks (1-minute bars).
pub fn random_walk(n: usize, seed: u64) -> Vec<Bar> {
    let mut state = seed.max(1);
    let mut rnd = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    };
    // log-space walk with weak mean reversion: realistic, never drifts to 0
    let mut logp = 100f64.ln();
    let mut price = 100.0f64;
    let t0 = 1_600_000_000_000i64;
    (0..n)
        .map(|i| {
            let open = price;
            logp += (rnd() - 0.5) * 0.004 - (logp - 100f64.ln()) * 2e-5;
            let close = logp.exp();
            let high = open.max(close) + rnd() * 0.006 * price;
            let low = (open.min(close) - rnd() * 0.006 * price).max(0.001);
            price = close;
            Bar::new(
                t0 + i as i64 * 60_000,
                open,
                high,
                low,
                close,
                100.0 + rnd() * 1000.0,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn price_range_matches_brute_force() {
        let bars = random_walk(5000, 7);
        let s = OhlcSeries::new(bars.clone());
        for (a, b) in [(0, 5000), (3, 4097), (1000, 1001), (17, 2999)] {
            let lo = bars[a..b]
                .iter()
                .map(|x| x.low)
                .fold(f64::INFINITY, f64::min);
            let hi = bars[a..b]
                .iter()
                .map(|x| x.high)
                .fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(s.price_range(a, b), Some((lo, hi)));
        }
    }

    #[test]
    fn aggregated_candle_keeps_open_close() {
        let bars = random_walk(64, 1);
        let s = OhlcSeries::new(bars.clone());
        let top = s.pyramid().level(6)[0];
        assert_eq!(top.open, bars[0].open);
        assert_eq!(top.close, bars[63].close);
    }

    #[test]
    fn revisions_and_time_lookup() {
        let bars = random_walk(10, 1);
        let mut s = OhlcSeries::new(bars.clone());
        let r = s.revision();
        s.update_last(bars[9]);
        assert_ne!(s.revision(), r);
        assert_eq!(s.index_of_time(bars[4].time), Ok(4));
        assert_eq!(s.index_of_time(bars[4].time + 1), Err(5));
        let mut l = s.closes();
        let r = l.revision();
        l.push(1.0);
        assert_ne!(l.revision(), r);
        assert_eq!(l.value(10), Some(1.0));
        let mut h = HistogramSeries::new(&[1.0]);
        let r = h.revision();
        h.push(2.0, Some(Rgba::rgb(1, 2, 3)));
        assert_ne!(h.revision(), r);
        assert_eq!(
            (h.color_at(0), h.color_at(1)),
            (None, Some(Rgba::rgb(1, 2, 3)))
        );
        h.update_last(5.0, None);
        assert_eq!((h.value(1), h.color_at(1)), (Some(5.0), None));
        assert_eq!(h.range(0, 2), Some((1.0, 5.0)));
    }

    #[test]
    fn sma_recovers_after_nan() {
        let mut bars: Vec<Bar> = (1..=6)
            .map(|i| Bar {
                close: i as f64,
                ..Default::default()
            })
            .collect();
        bars[1].close = f64::NAN;
        let s = sma(&bars, 2);
        assert!(s[1].is_nan() && s[2].is_nan());
        assert_eq!(&s[3..], &[3.5, 4.5, 5.5]);
    }

    #[test]
    fn volume_and_book() {
        let bars = random_walk(5000, 3);
        let s = OhlcSeries::new(bars.clone());
        let mut out = Vec::new();
        let max = volume(
            &s,
            &CandleStyle::default(),
            140,
            &Lod::new(0, (100, 200), (100.0, 0.0)),
            &mut out,
        );
        assert_eq!(out.len(), 100);
        assert!(max > 0.0 && out.iter().all(|r| r.max[1] as f64 <= max + 1e-3));
        let mut coarse = Vec::new();
        let cmax = volume(
            &s,
            &CandleStyle::default(),
            140,
            &Lod::new(3, (96, 200), (96.0, 0.0)),
            &mut coarse,
        );
        assert!(
            cmax <= 1100.0 && cmax > 100.0,
            "avg volume per bar, got {cmax}"
        );
        let h = synthetic_book(&bars, 1000, 64, 9);
        assert_eq!(h.cols(), 4000);
        assert!(h.max_value() > 0.0);
    }

    #[test]
    fn sma_values() {
        let bars: Vec<Bar> = (1..=5)
            .map(|i| Bar {
                close: i as f64,
                ..Default::default()
            })
            .collect();
        let s = sma(&bars, 2);
        assert!(s[0].is_nan());
        assert_eq!(&s[1..], &[1.5, 2.5, 3.5, 4.5]);
    }
}
