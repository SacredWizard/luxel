//! Monotone cubic curves for [`LineType::Curved`](crate::LineType::Curved),
//! a port of lightweight-charts' `getControlPoints` / `monotoneSlope`
//! (`renderers/walk-line.ts`).
//!
//! lightweight-charts draws each gap as a Bézier with both control points a
//! third of the way in horizontally, so `x(t)` is linear and the curve is the
//! cubic Hermite `y(x)` with the endpoint slopes below. The slopes are
//! homogeneous under independent x and y scaling (flips included), so
//! computing them in (bar index, lowered price) space gives the same curve
//! as lightweight-charts computes in pixels, at any zoom.

/// `Math.sign`: 0 for 0 (and NaN), unlike `f32::signum`.
#[inline]
fn sign(v: f32) -> f32 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Slope of the chord `a`-`b` (0 for a vertical chord).
#[inline]
fn chord(a: [f32; 2], b: [f32; 2]) -> f32 {
    let w = b[0] - a[0];
    if w != 0.0 { (b[1] - a[1]) / w } else { 0.0 }
}

/// Steffen's (1990) slope limiter: the slope at the point shared by a
/// segment of width `wl` and slope `sl` and one of width `wr` and slope
/// `sr`. 0 at a local extremum; otherwise it has the segments' sign and is
/// at most twice the smaller slope, so the curve stays monotone.
#[inline]
fn monotone_slope(wl: f32, sl: f32, wr: f32, sr: f32) -> f32 {
    if wl <= 0.0 || wr <= 0.0 {
        return 0.0;
    }
    let weighted = (sl * wr + sr * wl) / (wl + wr);
    (sign(sl) + sign(sr)) * sl.abs().min(sr.abs()).min(0.5 * weighted.abs())
}

/// Slope of the curve through `point`, one end of a segment of width `w`
/// and slope `s`; `neighbour` is the point on the other side (`None` where
/// the line begins or ends: the curve then follows the segment's chord).
#[inline]
fn slope_through(point: [f32; 2], neighbour: Option<[f32; 2]>, w: f32, s: f32) -> f32 {
    match neighbour {
        None => s,
        Some(n) => monotone_slope((n[0] - point[0]).abs(), chord(point, n), w, s),
    }
}

/// Endpoint slopes `(m0, m1)` of the gap `run[i - 1]`..`run[i]`. `before`
/// and `after` are the neighbours just outside the run, if the line goes on.
#[inline]
pub(crate) fn gap_slopes(
    run: &[[f32; 2]],
    i: usize,
    before: Option<[f32; 2]>,
    after: Option<[f32; 2]>,
) -> (f32, f32) {
    let (p0, p1) = (run[i - 1], run[i]);
    let (w, s) = (p1[0] - p0[0], chord(p0, p1));
    let prev = if i >= 2 { Some(run[i - 2]) } else { before };
    let next = run.get(i + 1).copied().or(after);
    (slope_through(p0, prev, w, s), slope_through(p1, next, w, s))
}

/// The curve's y at `t` in `0..=1` across the gap `p0`-`p1` with endpoint
/// slopes `m0`, `m1` (its x is `p0.x + t * width`). A flat gap
/// (`dy = m0 = m1 = 0`) gives exactly `p0`'s y.
#[inline]
pub(crate) fn hermite(p0: [f32; 2], p1: [f32; 2], m0: f32, m1: f32, t: f32) -> f32 {
    let (w, dy) = (p1[0] - p0[0], p1[1] - p0[1]);
    let (t2, t3) = (t * t, t * t * t);
    let h01 = 3.0 * t2 - 2.0 * t3;
    let h10 = t3 - 2.0 * t2 + t;
    let h11 = t3 - t2;
    p0[1] + dy * h01 + w * (m0 * h10 + m1 * h11)
}

/// Append the curve through `run` (at least 2 points, increasing x) as a
/// polyline with `steps` pieces of equal width per gap. The data points are
/// copied exactly; the points between them lie on the curve, clamped to
/// their gap's value range (the curve never leaves it, this only guards
/// against `f32` rounding).
pub(crate) fn tessellate(
    run: &[[f32; 2]],
    before: Option<[f32; 2]>,
    after: Option<[f32; 2]>,
    steps: u32,
    out: &mut Vec<[f32; 2]>,
) {
    let Some(&first) = run.first() else {
        return;
    };
    let steps = steps.max(1);
    out.reserve((run.len() - 1) * steps as usize + 1);
    out.push(first);
    let inv = 1.0 / steps as f32;
    for i in 1..run.len() {
        let (p0, p1) = (run[i - 1], run[i]);
        let (m0, m1) = gap_slopes(run, i, before, after);
        let w = p1[0] - p0[0];
        let (lo, hi) = (p0[1].min(p1[1]), p0[1].max(p1[1]));
        for j in 1..steps {
            let t = j as f32 * inv;
            let y = hermite(p0, p1, m0, m1, t);
            out.push([p0[0] + w * t, y.clamp(lo, hi)]);
        }
        out.push(p1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cubic Bézier with lightweight-charts' control points, at `t`.
    fn bezier(p0: [f32; 2], p1: [f32; 2], m0: f32, m1: f32, t: f32) -> [f32; 2] {
        let o = (p1[0] - p0[0]) / 3.0;
        let c1 = [p0[0] + o, p0[1] + o * m0];
        let c2 = [p1[0] - o, p1[1] - o * m1];
        let u = 1.0 - t;
        let f = |a: f32, b: f32, c: f32, d: f32| {
            u * u * u * a + 3.0 * u * u * t * b + 3.0 * u * t * t * c + t * t * t * d
        };
        [f(p0[0], c1[0], c2[0], p1[0]), f(p0[1], c1[1], c2[1], p1[1])]
    }

    fn rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as f32 / (1u64 << 24) as f32
    }

    #[test]
    fn control_slopes_match_lightweight_charts() {
        // getControlPoints for the segment (1,2)-(2,3) of (0,0),(1,2),(2,3),(3,3):
        // left: monotone_slope(1, 2, 1, 1) = 2 * min(2, 1, 0.75) = 1.5;
        // right: neighbours' slopes 1 and 0 differ in sign -> 0
        let run = [[0.0, 0.0], [1.0, 2.0], [2.0, 3.0], [3.0, 3.0]];
        assert_eq!(gap_slopes(&run, 2, None, None), (1.5, 0.0));
        // ends with no neighbour follow the chord
        assert_eq!(gap_slopes(&run, 1, None, None).0, 2.0);
        assert_eq!(gap_slopes(&run, 3, None, None).1, 0.0);
        // uneven widths weight the narrow segment's slope more
        let m = monotone_slope(1.0, 1.0, 3.0, 2.0);
        assert!((m - 2.0 * 1.0f32.min(0.5 * (1.0 * 3.0 + 2.0 * 1.0) / 4.0)).abs() < 1e-6);
    }

    #[test]
    fn tessellation_lies_on_the_bezier() {
        let run = [[0.5, 1.0], [1.5, 4.0], [2.5, 3.5], [3.5, 9.0], [4.5, 9.0]];
        let mut out = Vec::new();
        tessellate(&run, None, None, 8, &mut out);
        assert_eq!(out.len(), 4 * 8 + 1);
        for i in 1..run.len() {
            let (m0, m1) = gap_slopes(&run, i, None, None);
            for j in 0..=8 {
                let t = j as f32 / 8.0;
                let b = bezier(run[i - 1], run[i], m0, m1, t);
                let p = out[(i - 1) * 8 + j];
                assert!((p[0] - b[0]).abs() < 1e-5 && (p[1] - b[1]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn passes_through_every_point_exactly() {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let run: Vec<[f32; 2]> = (0..50)
            .map(|i| [i as f32 + 0.5, rng(&mut seed) * 100.0])
            .collect();
        let mut out = Vec::new();
        tessellate(&run, None, None, 5, &mut out);
        for (i, p) in run.iter().enumerate() {
            assert_eq!(out[i * 5].map(f32::to_bits), p.map(f32::to_bits));
        }
    }

    #[test]
    fn two_points_are_straight() {
        let run = [[2.5, 1.0], [3.5, 7.0]];
        let mut out = Vec::new();
        tessellate(&run, None, None, 16, &mut out);
        for p in &out {
            let on_chord = 1.0 + (p[0] - 2.5) * 6.0;
            assert!((p[1] - on_chord).abs() < 1e-5, "{p:?}");
        }
    }

    #[test]
    fn monotone_without_overshoot_on_random_data() {
        let mut seed = 42;
        for steps in [2, 7, 32] {
            let mut v = 100.0f32;
            let run: Vec<[f32; 2]> = (0..2000)
                .map(|i| {
                    // a walk with flat stretches and occasional spikes
                    let r = rng(&mut seed);
                    v += match r {
                        r if r < 0.1 => 0.0,
                        r if r < 0.12 => (r - 0.11) * 3000.0,
                        r => (r - 0.56) * 4.0,
                    };
                    [i as f32 + 0.5, v]
                })
                .collect();
            // the exact (unclamped) curve stays in each gap's range, moving
            // one way only
            for i in 1..run.len() {
                let (a, b) = (run[i - 1], run[i]);
                let (m0, m1) = gap_slopes(&run, i, None, None);
                let (lo, hi) = (a[1].min(b[1]) - 1e-3, a[1].max(b[1]) + 1e-3);
                let mut prev = a[1];
                for j in 1..=64 {
                    let y = hermite(a, b, m0, m1, j as f32 / 64.0);
                    assert!(y >= lo && y <= hi, "overshoot in gap {i}: {y}");
                    assert!((y - prev) * (b[1] - a[1]) >= -1e-3, "non-monotone");
                    prev = y;
                }
            }
            // and so does the tessellation
            let mut out = Vec::new();
            tessellate(&run, None, None, steps, &mut out);
            for (i, gap) in out.windows(2).enumerate() {
                let g = i / steps as usize;
                let (a, b) = (run[g], run[g + 1]);
                let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
                assert!(gap[1][1] >= lo && gap[1][1] <= hi, "overshoot in gap {g}");
                assert!(gap[1][0] > gap[0][0], "x strictly increasing");
                // monotone: every piece moves the same way as its gap
                let d = gap[1][1] - gap[0][1];
                assert!(d * (b[1] - a[1]) >= 0.0, "non-monotone in gap {g}");
            }
        }
    }

    #[test]
    fn extrema_get_horizontal_tangents() {
        let run = [[0.0, 0.0], [1.0, 5.0], [2.0, 1.0], [3.0, 1.0], [4.0, 3.0]];
        // peak at 1, trough at 2 (next to a flat gap): both slopes 0
        assert_eq!(gap_slopes(&run, 1, None, None).1, 0.0);
        assert_eq!(gap_slopes(&run, 2, None, None), (0.0, 0.0));
        let mut out = Vec::new();
        tessellate(&run, None, None, 8, &mut out);
        assert!(out.iter().all(|p| p[1] <= 5.0 && p[1] >= 0.0));
        // the flat gap stays exactly flat
        assert!(
            out[16..=24]
                .iter()
                .all(|p| p[1].to_bits() == 1.0f32.to_bits())
        );
    }

    #[test]
    fn neighbours_outside_the_run_set_the_end_tangents() {
        let run = [[1.0, 1.0], [2.0, 2.0]];
        let (m0, m1) = gap_slopes(&run, 1, Some([0.0, 0.0]), Some([3.0, 2.0]));
        assert_eq!((m0, m1), (1.0, 0.0));
        // and the curve of a longer run's middle is the same as that of the
        // two-point run with those neighbours
        let long = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 2.0]];
        assert_eq!(gap_slopes(&long, 2, None, None), (m0, m1));
    }

    #[test]
    fn slopes_are_invariant_under_axis_scaling() {
        let mut seed = 7;
        let run: Vec<[f32; 2]> = (0..20).map(|i| [i as f32, rng(&mut seed) * 10.0]).collect();
        let (ax, ay, by) = (13.0f32, -37.0f32, 400.0f32);
        let mapped: Vec<[f32; 2]> = run
            .iter()
            .map(|p| [p[0] * ax + 5.0, p[1] * ay + by])
            .collect();
        for i in 1..run.len() {
            let (m0, m1) = gap_slopes(&run, i, None, None);
            let (n0, n1) = gap_slopes(&mapped, i, None, None);
            let k = ay / ax;
            assert!((n0 - m0 * k).abs() < 1e-3 * (1.0 + n0.abs()));
            assert!((n1 - m1 * k).abs() < 1e-3 * (1.0 + n1.abs()));
        }
    }
}
