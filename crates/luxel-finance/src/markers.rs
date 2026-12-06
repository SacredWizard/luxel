//! Series markers (buy/sell arrows, event dots) and price lines.

use luxel_core::{Point, Rgba, Segment, Shape};

use crate::OhlcSeries;
use crate::lower::{Lod, hline, marker_radius};
use crate::style::LineDash;

/// Where a marker sits relative to its bar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MarkerPosition {
    /// Above the bar's high.
    AboveBar,
    /// Below the bar's low.
    BelowBar,
    /// At the middle of the bar's body.
    InBar,
    /// At an exact price.
    AtPrice(f64),
}

/// A marker on a bar.
#[derive(Clone, Debug, PartialEq)]
pub struct Marker {
    /// Bar index (use [`OhlcSeries::index_of_time`] to find it from a time).
    pub index: usize,
    pub position: MarkerPosition,
    pub shape: Shape,
    pub color: Rgba,
    /// Optional label drawn next to the marker.
    pub text: String,
    /// Size multiplier (1.0 = default).
    pub size: f32,
}

impl Marker {
    pub fn new(index: usize, position: MarkerPosition, shape: Shape, color: Rgba) -> Self {
        Self {
            index,
            position,
            shape,
            color,
            text: String::new(),
            size: 1.0,
        }
    }
    pub fn text(mut self, text: impl Into<String>) -> Self {
        self.text = text.into();
        self
    }
    pub fn size(mut self, size: f32) -> Self {
        self.size = size;
        self
    }
}

/// Markers kept sorted by bar index, with a revision counter for caching.
#[derive(Clone, Debug, Default)]
pub struct Markers {
    items: Vec<Marker>,
    revision: u64,
}

impl Markers {
    pub fn new(mut items: Vec<Marker>) -> Self {
        items.sort_by_key(|m| m.index);
        Self { items, revision: 0 }
    }
    pub fn push(&mut self, m: Marker) {
        let at = self.items.partition_point(|x| x.index <= m.index);
        self.items.insert(at, m);
        self.revision += 1;
    }
    pub fn clear(&mut self) {
        self.items.clear();
        self.revision += 1;
    }
    pub fn as_slice(&self) -> &[Marker] {
        &self.items
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    /// Changes on every mutation; renderers use it to invalidate caches.
    pub fn revision(&self) -> u64 {
        self.revision
    }
    /// Markers with `start <= index < end`.
    pub fn in_range(&self, start: usize, end: usize) -> &[Marker] {
        let a = self.items.partition_point(|m| m.index < start);
        let b = self.items.partition_point(|m| m.index < end);
        &self.items[a..b.max(a)]
    }
}

/// Where to draw a marker's text: data position plus a vertical pixel
/// offset (positive = up). `above` says whether the text sits above that
/// point (anchor at its bottom) or below it (anchor at its top).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkerLabel<'a> {
    /// Bar position (fractional index) of the marker's slot centre.
    pub x: f64,
    /// Price the marker is anchored to.
    pub price: f64,
    pub offset_px: f32,
    pub above: bool,
    pub text: &'a str,
    pub color: Rgba,
}

/// Lower visible markers into points (and label positions). Markers that
/// share a slot and a side stack outward instead of overlapping.
pub fn markers<'a>(
    series: &OhlcSeries,
    markers: &'a Markers,
    ctx: &Lod,
    out: &mut Vec<Point>,
    labels: &mut Vec<MarkerLabel<'a>>,
) {
    let p = series.pyramid();
    let k = ctx.level.min(p.max_level());
    let slot = 1usize << k;
    let level = p.level(k);
    // Markers are sorted by index, so slots arrive in order: stacking only
    // needs the pixels used on each side of the current slot (O(markers)).
    let mut cur_slot = usize::MAX;
    let mut used_side = [0.0f32; 3]; // below, centre, above
    // start at the beginning of the slot holding window.0, so stacking in a
    // partially windowed slot counts every marker drawn in it
    let start = (ctx.window.0 >> k) << k;
    for m in markers.in_range(start, ctx.window.1.min(series.len())) {
        let si = m.index >> k;
        let Some(b) = level.get(si) else { continue };
        let r = marker_radius(m.shape, m.size);
        // above / below are on screen: an inverted scale draws the low on top
        let (top, bottom) = if ctx.inverted {
            (b.low, b.high)
        } else {
            (b.high, b.low)
        };
        let (price, side) = match m.position {
            MarkerPosition::AboveBar => (top, 1i8),
            MarkerPosition::BelowBar => (bottom, -1),
            MarkerPosition::InBar => ((b.open + b.close) * 0.5, 0),
            MarkerPosition::AtPrice(v) => (v, 0),
        };
        let Some(y) = ctx.y(price) else { continue };
        if si != cur_slot {
            cur_slot = si;
            used_side = [0.0; 3];
        }
        let used = used_side[(side + 1) as usize];
        used_side[(side + 1) as usize] += 2.0 * r + 4.0;
        let offset = match side {
            1 => r + 5.0 + used,
            -1 => -(r + 5.0 + used),
            _ => 0.0,
        };
        let x_bar = (si * slot) as f64 + slot as f64 * 0.5;
        out.push(
            Point::new([ctx.x(x_bar), y], m.color, r)
                .shape(m.shape)
                .offset(offset),
        );
        if !m.text.is_empty() {
            let above = side >= 0;
            labels.push(MarkerLabel {
                x: x_bar,
                price,
                offset_px: offset + if above { r + 3.0 } else { -(r + 3.0) },
                above,
                text: &m.text,
                color: m.color,
            });
        }
    }
}

/// A horizontal line at a price (entry, stop-loss, alert levels).
#[derive(Clone, Debug, PartialEq)]
pub struct PriceLine {
    pub price: f64,
    pub color: Rgba,
    pub width_px: f32,
    pub dash: LineDash,
    /// Text shown in a box at the right edge of the pane, next to the
    /// price-axis label (lightweight-charts' price-line title).
    pub title: String,
    /// Show the price in a coloured box on the price axis.
    pub axis_label: bool,
}

impl PriceLine {
    pub fn new(price: f64, color: Rgba) -> Self {
        Self {
            price,
            color,
            width_px: 1.0,
            dash: LineDash::Dashed,
            title: String::new(),
            axis_label: true,
        }
    }
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }
    pub fn dash(mut self, dash: LineDash) -> Self {
        self.dash = dash;
        self
    }
    pub fn width(mut self, px: f32) -> Self {
        self.width_px = px;
        self
    }
    pub fn axis_label(mut self, on: bool) -> Self {
        self.axis_label = on;
        self
    }
}

/// Which bar a series' last-value price line follows (lightweight-charts'
/// `PriceLineSource`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PriceLineSource {
    /// The latest bar of the series, wherever the view is.
    #[default]
    LastBar,
    /// The last bar in view (at or left of the right edge).
    LastVisible,
}

/// A series' last-value label on its price axis and price line across the
/// pane (lightweight-charts' `lastValueVisible`, `priceLineVisible`,
/// `priceLineSource`, `priceLineWidth`, `priceLineColor` and
/// `priceLineStyle`). The label shows the last value in view, like
/// lightweight-charts; `source` picks the bar the line follows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LastValue {
    /// Show the value in a coloured box on the price axis.
    pub label: bool,
    /// Draw a horizontal line at the value.
    pub line: bool,
    pub source: PriceLineSource,
    pub width_px: f32,
    /// Line and label colour; `None` uses the series' colour at that bar
    /// (up/down colour for candles and bars).
    pub color: Option<Rgba>,
    pub dash: LineDash,
}

impl Default for LastValue {
    /// lightweight-charts' defaults: label and dashed 1 px line, following
    /// the latest bar.
    fn default() -> Self {
        Self {
            label: true,
            line: true,
            source: PriceLineSource::LastBar,
            width_px: 1.0,
            color: None,
            dash: LineDash::Dashed,
        }
    }
}

impl LastValue {
    /// Neither label nor line.
    pub const HIDDEN: Self = Self {
        label: false,
        line: false,
        source: PriceLineSource::LastBar,
        width_px: 1.0,
        color: None,
        dash: LineDash::Dashed,
    };
    pub fn label(mut self, on: bool) -> Self {
        self.label = on;
        self
    }
    pub fn line(mut self, on: bool) -> Self {
        self.line = on;
        self
    }
    pub fn source(mut self, source: PriceLineSource) -> Self {
        self.source = source;
        self
    }
    pub fn width(mut self, px: f32) -> Self {
        self.width_px = px;
        self
    }
    pub fn color(mut self, color: Rgba) -> Self {
        self.color = Some(color);
        self
    }
    pub fn dash(mut self, dash: LineDash) -> Self {
        self.dash = dash;
        self
    }
}

/// Lower price lines across the window.
pub fn price_lines(lines: &[PriceLine], ctx: &Lod, out: &mut Vec<Segment>) {
    for l in lines {
        hline(
            l.price,
            l.color,
            l.width_px,
            l.dash.pattern(l.width_px),
            ctx,
            out,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random_walk;

    #[test]
    fn inverted_markers_anchor_on_the_bar_end_drawn_on_top() {
        let s = OhlcSeries::new(random_walk(20, 3));
        let ms = Markers::new(vec![
            Marker::new(
                5,
                MarkerPosition::AboveBar,
                Shape::ArrowDown,
                Rgba::rgb(9, 9, 9),
            ),
            Marker::new(
                5,
                MarkerPosition::BelowBar,
                Shape::ArrowUp,
                Rgba::rgb(9, 9, 9),
            ),
        ]);
        let b = s.bars()[5];
        let lower = |inverted: bool| {
            let mut c = Lod::new(0, (0, 20), (0.0, 0.0));
            c.inverted = inverted;
            let mut pts = Vec::new();
            markers(&s, &ms, &c, &mut pts, &mut Vec::new());
            pts
        };
        let plain = lower(false);
        let inv = lower(true);
        let y = |p: f64| p as f32;
        // stacking order within a slot follows the marker order
        let above = |pts: &[Point]| pts.iter().find(|p| p.offset_px > 0.0).unwrap().pos[1];
        let below = |pts: &[Point]| pts.iter().find(|p| p.offset_px < 0.0).unwrap().pos[1];
        assert_eq!(above(&plain), y(b.high));
        assert_eq!(below(&plain), y(b.low));
        assert_eq!(
            above(&inv),
            y(b.low),
            "above the bar = above its low when inverted"
        );
        assert_eq!(below(&inv), y(b.high));
    }

    #[test]
    fn markers_sorted_windowed_and_stacked() {
        let s = OhlcSeries::new(random_walk(100, 1));
        let mut ms = Markers::new(vec![
            Marker::new(
                50,
                MarkerPosition::AboveBar,
                Shape::ArrowDown,
                Rgba::rgb(255, 0, 0),
            )
            .text("sell"),
            Marker::new(
                10,
                MarkerPosition::BelowBar,
                Shape::ArrowUp,
                Rgba::rgb(0, 255, 0),
            )
            .text("buy"),
            Marker::new(
                50,
                MarkerPosition::AboveBar,
                Shape::Circle,
                Rgba::rgb(0, 0, 255),
            ),
        ]);
        assert_eq!(ms.as_slice()[0].index, 10);
        let rev = ms.revision();
        ms.push(Marker::new(
            5,
            MarkerPosition::InBar,
            Shape::Square,
            Rgba::rgb(9, 9, 9),
        ));
        assert_ne!(ms.revision(), rev);
        assert_eq!(ms.in_range(6, 51).len(), 3);

        let ctx = Lod::new(0, (0, 100), (0.0, 0.0));
        let (mut pts, mut labels) = (Vec::new(), Vec::new());
        markers(&s, &ms, &ctx, &mut pts, &mut labels);
        assert_eq!(pts.len(), 4);
        assert_eq!(labels.len(), 2);
        let above: Vec<f32> = pts
            .iter()
            .filter(|p| p.offset_px > 0.0)
            .map(|p| p.offset_px)
            .collect();
        assert_eq!(above.len(), 2);
        assert!(
            above[1] > above[0],
            "second marker on the same bar stacks outward"
        );
        assert!(
            pts.iter().any(|p| p.offset_px < 0.0),
            "below-bar marker sits below"
        );
        let sell = labels.iter().find(|l| l.text == "sell").unwrap();
        assert!(sell.above && sell.price == s.bars()[50].high);
    }

    #[test]
    fn price_line_is_dashed_across_window() {
        let ctx = Lod::new(0, (10, 20), (10.0, 0.0));
        let mut out = Vec::new();
        price_lines(
            &[PriceLine::new(5.0, Rgba::rgb(1, 2, 3)).title("TP")],
            &ctx,
            &mut out,
        );
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].a, out[0].b), ([0.0, 5.0], [10.0, 5.0]));
        assert!(out[0].dash_px[0] > 0.0);
    }
}
