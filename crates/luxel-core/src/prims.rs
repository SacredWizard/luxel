//! GPU-ready primitive instances. Every chart type (candles, bars, heatmaps,
//! scatter, lines, areas) is lowered into these four, so one renderer serves
//! all of them. Coordinates are `f32` data units relative to a layer origin
//! (see [`crate::Camera2D::gpu_transform`]).

use bytemuck::{Pod, Zeroable};

/// Packed RGBA8 colour (`0xRRGGBBAA`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct Rgba(pub u32);

impl Rgba {
    pub const TRANSPARENT: Rgba = Rgba(0);

    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self::rgba(r, g, b, 255)
    }
    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self(((r as u32) << 24) | ((g as u32) << 16) | ((b as u32) << 8) | a as u32)
    }
    /// Same colour with a new alpha.
    pub const fn with_alpha(self, a: u8) -> Self {
        Self((self.0 & !0xff) | a as u32)
    }
    pub const fn r(self) -> u8 {
        (self.0 >> 24) as u8
    }
    pub const fn g(self) -> u8 {
        (self.0 >> 16) as u8
    }
    pub const fn b(self) -> u8 {
        (self.0 >> 8) as u8
    }
    pub const fn a(self) -> u8 {
        self.0 as u8
    }
}

/// Axis-aligned rectangle (candle body, bar, heatmap cell, wick).
/// `min_px` enforces a minimum on-screen size around the rect centre, so a
/// 1px wick or a zero-height doji never disappears at any zoom. `inset_px`
/// shrinks it on every side after pixel snapping (when it is big enough),
/// so a rect drawn over an identical one leaves a crisp border.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Rect {
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub min_px: [f32; 2],
    pub color: Rgba,
    pub inset_px: f32,
}

impl Rect {
    pub fn new(min: [f32; 2], max: [f32; 2], color: Rgba) -> Self {
        Self {
            min,
            max,
            min_px: [0.0, 0.0],
            color,
            inset_px: 0.0,
        }
    }
    pub fn with_min_px(mut self, w: f32, h: f32) -> Self {
        self.min_px = [w, h];
        self
    }
    pub fn inset(mut self, px: f32) -> Self {
        self.inset_px = px;
        self
    }
}

/// Line segment with a constant pixel width (polylines, indicators, grid,
/// price lines). `dash_px = [on, off]` draws a dash pattern in pixels;
/// `[0, 0]` is solid.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Segment {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub color: Rgba,
    pub width_px: f32,
    pub dash_px: [f32; 2],
}

impl Segment {
    pub fn new(a: [f32; 2], b: [f32; 2], color: Rgba, width_px: f32) -> Self {
        Self {
            a,
            b,
            color,
            width_px,
            dash_px: [0.0, 0.0],
        }
    }
    pub fn dashed(mut self, on_px: f32, off_px: f32) -> Self {
        self.dash_px = [on_px, off_px];
        self
    }
}

/// Marker shape of a [`Point`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Shape {
    #[default]
    Circle = 0,
    Square = 1,
    ArrowUp = 2,
    ArrowDown = 3,
    Diamond = 4,
}

/// Point / marker with a pixel radius (scatter plots, series markers).
/// `offset_px` shifts it vertically in pixels (positive = up), e.g. to sit
/// a marker a few pixels above a candle's high at any zoom.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Point {
    pub pos: [f32; 2],
    pub color: Rgba,
    pub radius_px: f32,
    pub shape: u32,
    pub offset_px: f32,
}

impl Point {
    pub fn new(pos: [f32; 2], color: Rgba, radius_px: f32) -> Self {
        Self {
            pos,
            color,
            radius_px,
            shape: Shape::Circle as u32,
            offset_px: 0.0,
        }
    }
    pub fn shape(mut self, shape: Shape) -> Self {
        self.shape = shape as u32;
        self
    }
    pub fn offset(mut self, offset_px: f32) -> Self {
        self.offset_px = offset_px;
        self
    }
}

/// Where a [`Band`]'s gradient ends (it always starts at the base).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum BandGradient {
    /// `color_top` at the band's own top edge: each band is shaded relative
    /// to its own height (stacked areas, streamgraphs, ribbons).
    #[default]
    Edge = 0,
    /// `color_top` at the viewport edge on the band's side of the base (the
    /// top edge for bands above it, the bottom edge for bands below), with
    /// the base clamped into the viewport. The shade then depends only on
    /// screen height, so a row of bands reads as one smooth fill, as in
    /// lightweight-charts' area and baseline series.
    Viewport = 1,
}

/// Vertical band between `base` and a sloped top edge from `(x0, y0)` to
/// `(x1, y1)`, with a vertical gradient from `color_base` (at the base) to
/// `color_top` (where [`BandGradient`] says). Area, baseline, stacked-area
/// and streamgraph fills are rows of these.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Band {
    pub x: [f32; 2],
    pub y: [f32; 2],
    pub base: f32,
    pub color_top: Rgba,
    pub color_base: Rgba,
    /// A [`BandGradient`] as `u32` (set it with [`Band::gradient`]).
    pub gradient: u32,
}

impl Band {
    pub fn new(x: [f32; 2], y: [f32; 2], base: f32, color_top: Rgba, color_base: Rgba) -> Self {
        Self {
            x,
            y,
            base,
            color_top,
            color_base,
            gradient: BandGradient::Edge as u32,
        }
    }
    pub fn gradient(mut self, gradient: BandGradient) -> Self {
        self.gradient = gradient as u32;
        self
    }
}

/// Turn a polyline into segments.
pub fn polyline(points: &[[f32; 2]], color: Rgba, width_px: f32, out: &mut Vec<Segment>) {
    out.extend(
        points
            .windows(2)
            .map(|w| Segment::new(w[0], w[1], color, width_px)),
    );
}

/// Turn a polyline into a filled area down to `base` (one [`Band`] per edge).
pub fn area(points: &[[f32; 2]], base: f32, top: Rgba, bottom: Rgba, out: &mut Vec<Band>) {
    out.extend(
        points
            .windows(2)
            .map(|w| Band::new([w[0][0], w[1][0]], [w[0][1], w[1][1]], base, top, bottom)),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_sizes_are_stable() {
        // The GPU vertex layouts in luxel-gpu depend on these exact sizes.
        assert_eq!(size_of::<Rect>(), 32);
        assert_eq!(size_of::<Segment>(), 32);
        assert_eq!(size_of::<Point>(), 24);
        assert_eq!(size_of::<Band>(), 32);
    }

    #[test]
    fn rgba_parts() {
        let c = Rgba::rgba(1, 2, 3, 4);
        assert_eq!((c.r(), c.g(), c.b(), c.a()), (1, 2, 3, 4));
        assert_eq!(c.with_alpha(9).a(), 9);
    }
}
