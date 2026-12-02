// luxel-gpu shaders. One uniform per layer: data -> clip affine transform
// plus the viewport size, so pan/zoom never re-uploads instance data.

struct View {
    scale: vec2<f32>,
    offset: vec2<f32>,
    viewport_px: vec2<f32>,
    _pad: vec2<f32>,
};
@group(0) @binding(0) var<uniform> view: View;

fn to_px(p: vec2<f32>) -> vec2<f32> {
    let clip = p * view.scale + view.offset;
    return (clip * 0.5 + 0.5) * view.viewport_px;
}

fn px_to_clip(px: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(px / view.viewport_px * 2.0 - 1.0, 0.0, 1.0);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, c <= vec3(0.04045));
}

fn unpack(c: u32) -> vec4<f32> {
    let v = vec4<f32>(
        f32((c >> 24u) & 255u), f32((c >> 16u) & 255u),
        f32((c >> 8u) & 255u), f32(c & 255u)) / 255.0;
    // colours are sRGB bytes; an *Srgb target re-encodes, so linearise first
    if (SRGB_TARGET) {
        return vec4(srgb_to_linear(v.rgb), v.a);
    }
    return v;
}

fn corner(vi: u32) -> vec2<f32> {
    var c = array<vec2<f32>, 6>(
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
        vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0));
    return c[vi];
}

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    // point: local pixel offset from the centre; segment: (along_px, 0)
    @location(1) uv: vec2<f32>,
    // point: (radius_px, shape); segment: (dash_on_px, dash_off_px)
    @location(2) extra: vec2<f32>,
    // band only: (x0, x1, top0, top1) in pixels
    @location(3) band: vec4<f32>,
    // band only: (base_px, pixel x, pixel y, gradient mode)
    @location(4) band2: vec4<f32>,
    // band only: colour at the base (location 0 holds the top colour)
    @location(5) color2: vec4<f32>,
};

// Snap a [lo, hi] pixel span to the pixel grid, enforcing a minimum size.
fn snap_span(lo_in: f32, hi_in: f32, min_px: f32) -> vec2<f32> {
    var lo = min(lo_in, hi_in);
    var hi = max(lo_in, hi_in);
    if (hi - lo < min_px) {
        let c = (lo + hi) * 0.5;
        lo = c - min_px * 0.5;
        hi = c + min_px * 0.5;
    }
    // floor(x + 0.5): ties always go the same way (round() is half-to-even)
    let s0 = floor(lo + 0.5);
    let s1 = max(floor(hi + 0.5), s0 + floor(max(min_px, 0.0) + 0.5));
    return vec2(s0, s1);
}

@vertex
fn vs_rect(
    @builtin(vertex_index) vi: u32,
    @location(0) mn: vec2<f32>,
    @location(1) mx: vec2<f32>,
    @location(2) min_px: vec2<f32>,
    @location(3) color: u32,
    @location(4) inset_px: f32,
) -> VOut {
    let a = to_px(mn);
    let b = to_px(mx);
    var sx = snap_span(a.x, b.x, min_px.x);
    var sy = snap_span(a.y, b.y, min_px.y);
    // inset (borders): only when the rect stays at least 1px after shrinking
    if (inset_px > 0.0) {
        if (sx.y - sx.x > 2.0 * inset_px) { sx = sx + vec2(inset_px, -inset_px); }
        if (sy.y - sy.x > 2.0 * inset_px) { sy = sy + vec2(inset_px, -inset_px); }
    }
    let k = corner(vi);
    let px = vec2(mix(sx.x, sx.y, k.x), mix(sy.x, sy.y, k.y));
    var o: VOut;
    o.pos = px_to_clip(px);
    o.color = unpack(color);
    o.uv = vec2(0.0);
    o.extra = vec2(0.0);
    o.band = vec4(0.0);
    o.band2 = vec4(0.0);
    o.color2 = vec4(0.0);
    return o;
}

@vertex
fn vs_segment(
    @builtin(vertex_index) vi: u32,
    @location(0) a: vec2<f32>,
    @location(1) b: vec2<f32>,
    @location(2) color: u32,
    @location(3) width_px: f32,
    @location(4) dash_px: vec2<f32>,
) -> VOut {
    var pa = to_px(a);
    var pb = to_px(b);
    // Axis-aligned lines (price lines, grids, steps): snap the perpendicular
    // coordinate to the pixel grid (pixel centres for odd widths) so they are
    // crisp and can never fall between two pixel rows and vanish.
    // odd widths centre on a pixel centre, even widths on the nearest boundary
    let wpx = floor(max(width_px, 1.0) + 0.5);
    let odd = (u32(wpx) & 1u) == 1u;
    if (abs(pb.y - pa.y) < 1e-3) {
        let y = select(floor(pa.y + 0.5), floor(pa.y) + 0.5, odd);
        pa.y = y;
        pb.y = y;
    } else if (abs(pb.x - pa.x) < 1e-3) {
        let x = select(floor(pa.x + 0.5), floor(pa.x) + 0.5, odd);
        pa.x = x;
        pb.x = x;
    }
    var d = pb - pa;
    let len = length(d);
    d = select(vec2(1.0, 0.0), d / len, len > 1e-6);
    let n = vec2(-d.y, d.x);
    let k = corner(vi);
    let hw = max(width_px, 1.0) * 0.5;
    // extend opaque, solid segments by half-width for clean joins; translucent
    // or dashed ones are not extended, so joints are not blended twice
    let solid = dash_px.x <= 0.0;
    let ext = select(0.0, hw, (color & 255u) == 255u && solid);
    let along = mix(pa - d * ext, pb + d * ext, k.x);
    let px = along + n * (k.y * 2.0 - 1.0) * hw;
    var o: VOut;
    o.pos = px_to_clip(px);
    o.color = unpack(color);
    // dash phase in screen space (distance along the direction from the
    // viewport origin): continuous across a polyline's segments and fixed
    // while panning, instead of restarting at every segment start
    o.uv = vec2(dot(along, d), 0.0);
    o.extra = dash_px;
    o.band = vec4(0.0);
    o.band2 = vec4(0.0);
    o.color2 = vec4(0.0);
    return o;
}

@vertex
fn vs_point(
    @builtin(vertex_index) vi: u32,
    @location(0) p: vec2<f32>,
    @location(1) color: u32,
    @location(2) radius_px: f32,
    @location(3) shape: u32,
    @location(4) offset_px: f32,
) -> VOut {
    let c = to_px(p) + vec2(0.0, offset_px);
    let k = corner(vi) * 2.0 - 1.0;
    let r = max(radius_px, 0.5) + 1.0; // +1px for anti-aliasing
    var o: VOut;
    o.pos = px_to_clip(c + k * r);
    o.color = unpack(color);
    o.uv = k * r;
    o.extra = vec2(max(radius_px, 0.5), f32(shape));
    o.band = vec4(0.0);
    o.band2 = vec4(0.0);
    o.color2 = vec4(0.0);
    return o;
}

@vertex
fn vs_band(
    @builtin(vertex_index) vi: u32,
    @location(0) xs: vec2<f32>,
    @location(1) ys: vec2<f32>,
    @location(2) base: f32,
    @location(3) color_top: u32,
    @location(4) color_base: u32,
    @location(5) gradient: u32,
) -> VOut {
    let k = corner(vi);
    let x = mix(xs.x, xs.y, k.x);
    let top = mix(ys.x, ys.y, k.x);
    let px = to_px(vec2(x, mix(base, top, k.y)));
    let p0 = to_px(vec2(xs.x, ys.x));
    let p1 = to_px(vec2(xs.y, ys.y));
    var o: VOut;
    o.pos = px_to_clip(px);
    o.color = unpack(color_top);
    o.color2 = unpack(color_base);
    o.uv = vec2(0.0);
    o.extra = vec2(0.0);
    // the gradient is evaluated per pixel (against the sloped top edge, or
    // the viewport edge), so it has no seam along the quad's diagonal
    o.band = vec4(p0.x, p1.x, p0.y, p1.y);
    o.band2 = vec4(to_px(vec2(x, base)).y, px.x, px.y, f32(gradient));
    return o;
}

@fragment
fn fs_band(i: VOut) -> @location(0) vec4<f32> {
    let span = i.band.y - i.band.x;
    let f = select(0.0, clamp((i.band2.y - i.band.x) / span, 0.0, 1.0), abs(span) > 1e-6);
    let top = mix(i.band.z, i.band.w, f);
    var base = i.band2.x;
    var end = top;
    if (i.band2.w > 0.5) {
        // viewport mode: base clamped into the viewport, colour_top at the
        // viewport edge on the band's side, so the shade depends only on y
        let h_vp = view.viewport_px.y;
        let up = top >= base;
        base = clamp(base, 0.0, h_vp);
        end = select(0.0, h_vp, up);
    }
    let h = end - base;
    let t = select(1.0, clamp((i.band2.z - base) / h, 0.0, 1.0), abs(h) > 1e-6);
    return mix(i.color2, i.color, t);
}

@fragment
fn fs_solid(i: VOut) -> @location(0) vec4<f32> {
    return i.color;
}

@fragment
fn fs_segment(i: VOut) -> @location(0) vec4<f32> {
    let on = i.extra.x;
    let off = i.extra.y;
    if (on > 0.0) {
        let period = on + max(off, 0.0);
        if (i.uv.x - floor(i.uv.x / period) * period > on) {
            discard;
        }
    }
    return i.color;
}

// Signed distance to the half-plane on the left of edge a->b (negative inside).
fn edge(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let e = b - a;
    let n = normalize(vec2(e.y, -e.x));
    return dot(p - a, n);
}

fn triangle(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    return max(max(edge(p, a, b), edge(p, b, c)), edge(p, c, a));
}

@fragment
fn fs_point(i: VOut) -> @location(0) vec4<f32> {
    let r = i.extra.x;
    let shape = u32(i.extra.y + 0.5);
    let p = i.uv;
    var d: f32;
    switch shape {
        case 1u: { // square
            d = max(abs(p.x), abs(p.y)) - r * 0.85;
        }
        case 2u: { // arrow up (counter-clockwise triangle, apex up)
            d = triangle(p, vec2(-r, -r * 0.7), vec2(r, -r * 0.7), vec2(0.0, r));
        }
        case 3u: { // arrow down
            d = triangle(p, vec2(r, r * 0.7), vec2(-r, r * 0.7), vec2(0.0, -r));
        }
        case 4u: { // diamond
            d = (abs(p.x) + abs(p.y) - r) * 0.7071;
        }
        default: { // circle
            d = length(p) - r;
        }
    }
    let a = clamp(0.5 - d, 0.0, 1.0);
    if (a <= 0.0) {
        discard;
    }
    return vec4(i.color.rgb, i.color.a * a);
}
