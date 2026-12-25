//! A curve rebuilt to a degree and a tolerance instead of a span count: the rebuilt curve is a
//! clamped spline of that degree on `[0, 1]` within the tolerance of the curve at every
//! parameter (the kernel's certified bound), and leaves or reaches each given end along the
//! given direction. And any curve of the record over an interval, open or closed, rebuilt on a
//! count of control points or to a tolerance (`rebuild_curve`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::float_arithmetic,
    clippy::disallowed_methods
)]

use solidcore::eval::CurveEval;
use solidcore::math::det;
use solidcore_ops::curve_fit::{
    closed_cv_curve, curve_distance, ep_curve, ep_curve_with_ends, rebuild_curve, rebuild_within,
    Closing, RebuildAsk, RebuildEnds, Rebuilt, SplineSize,
};
use solidcore_ops::Error;
use solidcore_record::brep::{Curve, Frame, Natural, MAX_SPLINE_DEGREE};

/// Nine points on a circle of radius 50 about the origin, from 0 to 120 degrees.
fn arc_points() -> Vec<[f64; 3]> {
    (0..=8)
        .map(|i| {
            let t = f64::from(i) / 8.0 * 2.0 * std::f64::consts::FRAC_PI_3;
            [50.0 * det::cos(t), 50.0 * det::sin(t), 0.0]
        })
        .collect()
}

/// A half section in the plane x = 0, from the centreline (y = 0) out and down.
const HALF: [[f64; 3]; 5] = [
    [0.0, 0.0, 900.0],
    [0.0, 250.0, 880.0],
    [0.0, 520.0, 800.0],
    [0.0, 760.0, 640.0],
    [0.0, 880.0, 420.0],
];

/// The knots and control points of a spline record.
fn spline(c: &Curve) -> (&[f64], &[[f64; 3]]) {
    let Curve::Spline { knots, points } = c else {
        panic!("a spline: {c:?}")
    };
    (knots.as_slice(), points.as_slice())
}

/// The point of the record curve `c` at `t`, by the kernel's evaluator of records.
fn at(c: &Curve, t: f64) -> [f64; 3] {
    let curve = CurveEval::new(&solidcore_convert::curve(c).unwrap()).unwrap();
    let p = curve.point(t).unwrap();
    [p.x, p.y, p.z]
}

/// The rebuilt curve is a clamped spline of `degree` on `[0, 1]`.
fn clamped_on_unit(c: &Curve, degree: usize) {
    let (knots, points) = spline(c);
    assert_eq!(knots.len(), points.len() + degree + 1, "{knots:?}");
    assert_eq!(c.natural(), Natural::Range(0.0, 1.0));
    let tail = knots.len() - degree - 1;
    assert!(knots[..=degree].iter().all(|&k| k == 0.0), "{knots:?}");
    assert!(knots[tail..].iter().all(|&k| k == 1.0), "{knots:?}");
    // the interior knots simple and increasing
    let inner = &knots[degree + 1..tail];
    assert!(inner.windows(2).all(|w| w[0] < w[1]), "{knots:?}");
}

#[test]
fn a_curve_through_points_is_rebuilt_within_the_tolerance() {
    let (source, _) = ep_curve(&arc_points(), 3).unwrap();
    for degree in [1, 2, 3, 5] {
        for tolerance in [1e-2, 1e-4] {
            let (c, bound) = rebuild_within(&source, degree, tolerance, None, None).unwrap();
            assert!(
                bound <= tolerance,
                "degree {degree}: {bound} past {tolerance}"
            );
            clamped_on_unit(&c, degree);
            // through the curve's two ends: the ends of a clamped spline are its end control
            // points, and the rebuilt curve's are the curve's own, not points within the bound
            let (_, from) = spline(&source);
            let (_, to) = spline(&c);
            assert_eq!(to[0], from[0], "degree {degree}");
            assert_eq!(to[to.len() - 1], from[from.len() - 1], "degree {degree}");
        }
    }
}

/// A span too narrow for `[0, 1]` to hold is not lost. The polyline is on `[-1, 1]`, and its
/// last span is the last float below 1: in it the polyline runs 5 on, from (1, 0, 0) to
/// (1, 5, 0). Mapped onto `[0, 1]`, the knot `1 - 2^-53` becomes 1 and that span has no
/// parameter left, so the rebuild is made on the polyline's own domain and its bound is
/// against the polyline as it is given. Its answer is a curve that ends where the polyline
/// ends, or the bound it reached. That bound cannot be small. Where the rebuilt curve's last
/// span starts (at `a`, two floats or more below 1) it is some `d` from the polyline, which is
/// by (1, 0, 0) there; at `1 - 2^-53`, halfway or more along that span to (1, 5, 0), it is
/// then at least `5/2 - d/2` from (1, 0, 0), where the polyline still is. The larger of `d`
/// and `5/2 - d/2` is never below 5/3.
#[test]
fn a_span_too_narrow_for_zero_to_one_is_not_lost() {
    let end = [1.0, 5.0, 0.0];
    let source = Curve::Spline {
        knots: vec![-1.0, -1.0, 1.0 - f64::EPSILON / 2.0, 1.0, 1.0],
        points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], end],
    };
    match rebuild_within(&source, 1, 1e-3, None, None) {
        Ok((c, bound)) => {
            let (_, to) = spline(&c);
            assert_eq!(to[to.len() - 1], end);
            assert!(bound <= 1e-3, "{bound}");
        }
        Err(Error::PastTolerance { bound }) => assert!(bound >= 1.6, "{bound}"),
        Err(e) => panic!("{e:?}"),
    }
}

/// A polyline with a span one float wide in the middle of its domain is rebuilt. The polyline
/// is on `[-1, 1]`. Between its knot 0.5 and the next float it runs 1.5e-3 up, from (1, 0, 0)
/// to (1, 1.5e-3, 0). A polyline through the middle of that leg is within 0.75e-3 of it at
/// every parameter, so a tolerance of 1e-3 can be met. No curve comes nearer than half the
/// leg: within one float of parameter the polyline is at both of the leg's ends.
///
/// Mapped onto `[0, 1]` first, the two knots are one (0.75), a knot of a multiplicity above
/// the degree. The mapped curve has no parameter for the leg, the kernel's evaluation at that
/// knot gives the leg's far end, and a fit of those samples is pulled across the leg: it was
/// refused past the tolerance. On its own domain every span of the polyline has its
/// parameters.
#[test]
fn a_polyline_with_a_span_one_float_wide_in_its_middle_is_rebuilt() {
    let leg = 1.5e-3;
    let at = 0.5_f64;
    let next = f64::from_bits(at.to_bits() + 1);
    let (start, end) = ([0.0, 0.0, 0.0], [2.0, leg, 0.0]);
    let source = Curve::Spline {
        knots: vec![-1.0, -1.0, at, next, 1.0, 1.0],
        points: vec![start, [1.0, 0.0, 0.0], [1.0, leg, 0.0], end],
    };
    let (c, bound) = rebuild_within(&source, 1, 1e-3, None, None).unwrap();
    assert!(bound <= 1e-3, "{bound}");
    assert!(bound >= 0.499 * leg, "{bound}");
    clamped_on_unit(&c, 1);
    let (_, to) = spline(&c);
    assert_eq!(to[0], start);
    assert_eq!(to[to.len() - 1], end);
}

/// A tolerance below what the rounding of the curve's own coordinates allows any bound to be
/// is answered with the bound of the first fit: no count of control points reaches it.
#[test]
fn a_tolerance_below_the_rounding_of_the_curve_is_past_the_tolerance() {
    let (source, _) = ep_curve(&arc_points(), 3).unwrap();
    for tolerance in [f64::MIN_POSITIVE, 1e-300, 1e-20] {
        match rebuild_within(&source, 3, tolerance, None, None) {
            Err(Error::PastTolerance { bound }) => {
                assert!(bound > tolerance && bound.is_finite(), "{bound}");
            }
            other => panic!("{tolerance}: {other:?}"),
        }
    }
}

/// An end leg only a few roundings of its coordinates long cannot lie along a direction, and
/// the rebuild says so instead of giving a curve that leaves another way. The curve is a cubic
/// of one span whose control points are steps of the grid of the floats near 2^29 (`g =
/// 2^-23`), forty steps across, its first leg the step (14, 3). The direction asked for has
/// the slope `sqrt(2) - 1.2`; the nearest steps of that grid to it, the multiples of (14, 3),
/// are 7e-5 radians off, forty times the kernel's numeric zero for angles. The same steps at
/// the origin, a unit each, are rebuilt with the first leg along the direction.
#[test]
fn an_end_leg_a_few_roundings_long_is_refused_not_turned() {
    let g = det::powi(2.0_f64, -23);
    let base = det::powi(2.0_f64, 29);
    let steps = [[0.0, 0.0], [14.0, 3.0], [28.0, 12.0], [40.0, 40.0]];
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let d = [1.0, 2.0_f64.sqrt() - 1.2, 0.0];
    let far = Curve::Spline {
        knots: knots.clone(),
        points: steps
            .iter()
            .map(|&[x, y]| [base + x * g, base + y * g, 0.0])
            .collect(),
    };
    assert!(matches!(
        rebuild_within(&far, 3, 8.0 * g, Some(d), None),
        Err(Error::Unsupported(_))
    ));
    // without a direction the same curve is rebuilt
    let (_, bound) = rebuild_within(&far, 3, 8.0 * g, None, None).unwrap();
    assert!(bound <= 8.0 * g, "{bound}");

    let near = Curve::Spline {
        knots,
        points: steps.iter().map(|&[x, y]| [x, y, 0.0]).collect(),
    };
    let (c, bound) = rebuild_within(&near, 3, 1e-2, Some(d), None).unwrap();
    assert!(bound <= 1e-2, "{bound}");
    let (_, points) = spline(&c);
    let leg = [points[1][0] - points[0][0], points[1][1] - points[0][1]];
    // along the direction: the cross product with it is rounding against the two lengths
    let across = leg[0] * d[1] - leg[1] * d[0];
    let along = leg[0] * d[0] + leg[1] * d[1];
    assert!(along > 0.0 && across.abs() <= 1e-12 * along, "{leg:?}");
    assert_eq!(points[1][2], 0.0);
}

#[test]
fn a_curve_on_another_domain_is_rebuilt_on_zero_to_one() {
    let (knots, points) = {
        let (source, _) = ep_curve(&arc_points(), 3).unwrap();
        let (k, p) = spline(&source);
        (
            k.iter().map(|k| 2.0 + 3.0 * k).collect::<Vec<f64>>(),
            p.to_vec(),
        )
    };
    let source = Curve::Spline { knots, points };
    let (c, bound) = rebuild_within(&source, 3, 1e-3, None, None).unwrap();
    assert!(bound <= 1e-3, "{bound}");
    clamped_on_unit(&c, 3);
}

/// Given directions along the axes, the rebuilt curve's end legs are along them exactly: the
/// second control point is the first plus the reach times the unit direction, whose zero
/// coordinates add nothing, so the leg's other coordinates are zero; the sense is the
/// direction's (the reach is positive when the rebuild is within its tolerance).
#[test]
fn the_rebuilt_curve_leaves_and_reaches_its_ends_along_the_directions() {
    let (start, end) = ([0.0, 1.0, 0.0], [0.0, 0.0, -1.0]);
    let (source, _) = ep_curve_with_ends(&HALF, 3, Some(start), Some(end)).unwrap();
    // a direction of any length: the source's start given at twice its length
    let (c, bound) = rebuild_within(&source, 3, 1e-3, Some([0.0, 2.0, 0.0]), Some(end)).unwrap();
    assert!(bound <= 1e-3, "{bound}");
    clamped_on_unit(&c, 3);
    let (_, points) = spline(&c);
    let n = points.len();
    let leg = |a: [f64; 3], b: [f64; 3]| [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let first = leg(points[0], points[1]);
    let last = leg(points[n - 2], points[n - 1]);
    assert!(
        first[0] == 0.0 && first[2] == 0.0 && first[1] > 0.0,
        "{first:?}"
    );
    assert!(
        last[0] == 0.0 && last[1] == 0.0 && last[2] < 0.0,
        "{last:?}"
    );
    // the start alone, the end alone, on a quadratic
    for (s, e) in [(Some(start), None), (None, Some(end))] {
        let (c, bound) = rebuild_within(&source, 2, 1e-3, s, e).unwrap();
        assert!(bound <= 1e-3, "{bound}");
        clamped_on_unit(&c, 2);
        let (_, points) = spline(&c);
        let n = points.len();
        if s.is_some() {
            let first = leg(points[0], points[1]);
            assert!(
                first[0] == 0.0 && first[2] == 0.0 && first[1] > 0.0,
                "{first:?}"
            );
        } else {
            let last = leg(points[n - 2], points[n - 1]);
            assert!(
                last[0] == 0.0 && last[1] == 0.0 && last[2] < 0.0,
                "{last:?}"
            );
        }
    }
}

#[test]
fn bad_arguments_are_refused() {
    let (source, _) = ep_curve(&arc_points(), 3).unwrap();
    let d = Some([0.0, 1.0, 0.0]);
    for (degree, tolerance, start, end) in [
        (0, 1e-3, None, None),
        (MAX_SPLINE_DEGREE + 1, 1e-3, None, None),
        (usize::MAX, 1e-3, None, None),
        (1, 1e-3, d, None),
        (1, 1e-3, None, d),
        (3, 0.0, None, None),
        (3, -1e-3, None, None),
        (3, f64::NAN, None, None),
        (3, f64::INFINITY, None, None),
        (3, 1e-3, Some([f64::NAN, 1.0, 0.0]), None),
        (3, 1e-3, None, Some([0.0, f64::INFINITY, 0.0])),
        (3, 1e-3, Some([0.0; 3]), None),
        (3, 1e-3, None, Some([0.0; 3])),
    ] {
        assert_eq!(
            rebuild_within(&source, degree, tolerance, start, end).err(),
            Some(Error::Argument),
            "{degree} {tolerance} {start:?} {end:?}"
        );
    }
    // a closed curve is not taken
    let square = [
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [10.0, 10.0, 0.0],
        [0.0, 10.0, 0.0],
    ];
    let closed = closed_cv_curve(&square, 3).unwrap();
    assert_eq!(
        rebuild_within(&closed, 3, 1e-3, None, None).err(),
        Some(Error::Argument)
    );
}

/// A rational quarter circle of radius 10 is rebuilt as a polynomial spline within each
/// tolerance, free and held to the arc's end tangents (up at (10, 0), back along x at (0, 10)):
/// every sampled point is within the bound of the circle, and the held ends' legs run along
/// their directions. A weight that is not positive is no curve the record takes.
#[test]
fn a_rational_arc_is_rebuilt_within_the_tolerance() {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let arc = |w: f64| Curve::RationalSpline {
        knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        homogeneous: vec![
            [10.0, 0.0, 0.0, 1.0],
            [10.0 * w, 10.0 * w, 0.0, w],
            [0.0, 10.0, 0.0, 1.0],
        ],
    };
    let (up, back) = ([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]);
    for (start, end) in [(None, None), (Some(up), Some(back))] {
        let mut counts = Vec::new();
        for tolerance in [1e-2, 1e-4, 1e-6] {
            let (c, bound) = rebuild_within(&arc(w), 3, tolerance, start, end).unwrap();
            assert!(bound <= tolerance, "{bound} past {tolerance}");
            clamped_on_unit(&c, 3);
            for i in 0..=500 {
                let [x, y, z] = at(&c, f64::from(i) / 500.0);
                let off = ((x * x + y * y).sqrt() - 10.0).abs().max(z.abs());
                assert!(off <= bound + 1e-13, "{off} past {bound}");
            }
            let (_, points) = spline(&c);
            if start.is_some() {
                let (first, last) = (points[1], points[points.len() - 2]);
                assert!(
                    (first[0] - 10.0).abs() < 1e-13 && first[1] > 0.0,
                    "{first:?}"
                );
                assert!((last[1] - 10.0).abs() < 1e-13 && last[0] > 0.0, "{last:?}");
            }
            counts.push(points.len());
        }
        assert!(counts.windows(2).all(|w| w[0] < w[1]), "{counts:?}");
    }
    assert_eq!(
        rebuild_within(&arc(-1.0), 3, 1e-3, None, None).err(),
        Some(Error::Argument)
    );
}

/// Two rebuilds of one curve on `[0, 1]`, to 1e-3 and to 1e-5, are each within its tolerance of
/// the curve at every parameter, so within 1e-3 + 1e-5 of each other: the distance
/// [`curve_distance`] proves between them is no more (with each rebuild's own bound, which is
/// tighter still). A curve is within rounding of itself; a line is not a spline.
#[test]
fn curve_distance_between_two_rebuilds_is_within_their_tolerances() {
    let (curve, _) = ep_curve(&arc_points(), 3).unwrap();
    let (coarse, b1) = rebuild_within(&curve, 3, 1e-3, None, None).unwrap();
    let (fine, b2) = rebuild_within(&curve, 3, 1e-5, None, None).unwrap();
    let d = curve_distance(&coarse, &fine).unwrap();
    assert!(d <= b1 + b2 + 1e-12, "{d} > {b1} + {b2}");
    assert!(d <= 1e-3 + 1e-5, "{d}");
    let itself = curve_distance(&coarse, &coarse).unwrap();
    assert!(itself < 1e-9, "{itself}");
    let line = Curve::Line {
        start: [0.0; 3],
        end: [1.0, 0.0, 0.0],
    };
    assert!(matches!(
        curve_distance(&coarse, &line),
        Err(Error::Argument)
    ));
}

const TAU: f64 = std::f64::consts::TAU;
const QUARTER: f64 = std::f64::consts::FRAC_PI_2;

fn by_count(degree: usize, points: usize) -> RebuildAsk {
    RebuildAsk::ByCount { degree, points }
}

fn by_tolerance(degree: usize, tolerance: f64) -> RebuildAsk {
    RebuildAsk::ByTolerance { degree, tolerance }
}

/// A frame at (5, -3, 2) whose x axis is the z axis' and whose y axis is the x axis'.
fn frame() -> Frame {
    Frame {
        origin: [5.0, -3.0, 2.0],
        x_axis: [0.0, 0.0, 1.0],
        y_axis: [1.0, 0.0, 0.0],
    }
}

/// Every sampled point of the rebuilt curve is within its bound of the source's point at the
/// same share of the interval; the farthest sample is where and as far as the answer says; the
/// bound is no more than a thirty-second and rounding above it.
fn follows(source: &Curve, [lo, hi]: [f64; 2], r: &Rebuilt) {
    let gap = |a: [f64; 3], b: [f64; 3]| {
        let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    };
    let mut most = 0.0_f64;
    for i in 0..=2000 {
        let x = f64::from(i) / 2000.0;
        let d = gap(at(&r.curve, x), at(source, lo + (hi - lo) * x));
        assert!(d <= r.bound + 1e-11, "at {x}: {d} past {}", r.bound);
        most = most.max(d);
    }
    let far = r.farthest;
    assert!((lo..=hi).contains(&far.parameter), "{far:?}");
    assert!(gap(at(source, far.parameter), far.place) < 1e-11, "{far:?}");
    let there = at(&r.curve, (far.parameter - lo) / (hi - lo));
    assert!(
        (gap(there, far.place) - far.distance).abs() < 1e-11,
        "{far:?}"
    );
    assert!(far.distance >= 0.96 * most - 1e-11, "{far:?} of {most}");
    assert!(
        r.bound <= 1.04 * far.distance + 1e-11,
        "{} of {far:?}",
        r.bound
    );
}

/// How far the least-squares cubic on `n` even periodic spans is from the unit circle at its
/// angle: `φ⁴ / A (2 + cos h) / 3 - 1`, `h = 2 π / n`, `φ = sin(h/2) / (h/2)`, `A = (2416 + 2
/// (1191 cos h + 120 cos 2h + cos 3h)) / 5040`, reached at the knots; about `h⁴ / 720`. The
/// kernel's tests of `nurbs::crv_fit::rebuild` derive it.
fn cubic_off_circle(n: usize) -> f64 {
    let h = TAU / n as f64;
    let phi = det::sin(h / 2.0) / (h / 2.0);
    let a = (2416.0 + 2.0 * (1191.0 * det::cos(h) + 120.0 * det::cos(2.0 * h) + det::cos(3.0 * h)))
        / 5040.0;
    det::powi(phi, 4) / a * (2.0 + det::cos(h)) / 3.0 - 1.0
}

/// A whole circle, and a whole ellipse from any angle on, on 12 points: closed periodic cubics.
/// The ellipse is the circle's image under the map that scales the axes, and least squares
/// commutes with it, so its cubic is the circle's scaled too: at the knot on the major axis it is
/// off by the circle's share of the major radius, and nowhere by more.
#[test]
fn a_circle_and_an_ellipse_are_rebuilt_closed() {
    let share = cubic_off_circle(12);
    let circle = Curve::Circle {
        frame: frame(),
        radius: 20.0,
    };
    let ellipse = Curve::Ellipse {
        frame: frame(),
        radii: [20.0, 8.0],
    };
    for (source, from) in [
        (&circle, 0.0),
        (&circle, -1.0),
        (&ellipse, 0.0),
        (&ellipse, TAU / 4.0),
    ] {
        let interval = [from, from + TAU];
        let r = rebuild_curve(source, interval, by_count(3, 12), RebuildEnds::Kept).unwrap();
        assert_eq!(r.closing, Closing::Smooth);
        assert_eq!(
            (r.before, r.after),
            (
                None,
                SplineSize {
                    degree: 3,
                    points: 12
                }
            )
        );
        let (knots, points) = spline(&r.curve);
        assert_eq!((knots.len(), points.len()), (19, 15));
        assert_eq!(points[..3], points[12..]);
        assert_eq!(r.curve.natural(), Natural::Range(0.0, 1.0));
        let want = 20.0 * share;
        assert!(
            (0.999 * want..=1.033 * want).contains(&r.bound),
            "{} of {want}",
            r.bound
        );
        follows(source, interval, &r);
    }
}

/// A quarter of a circle to a tolerance, its ends held to the circle's own directions there.
#[test]
fn an_arc_is_rebuilt_open_along_its_own_directions() {
    let circle = Curve::Circle {
        frame: frame(),
        radius: 20.0,
    };
    let interval = [0.0, QUARTER];
    let mut last = 0;
    for tolerance in [1e-1, 1e-3, 1e-5] {
        let ask = by_tolerance(3, tolerance);
        let r = rebuild_curve(&circle, interval, ask, RebuildEnds::Kept).unwrap();
        assert!(r.bound <= tolerance && r.closing == Closing::Open, "{r:?}");
        assert_eq!(r.held, [true, true]);
        clamped_on_unit(&r.curve, 3);
        follows(&circle, interval, &r);
        let (_, p) = spline(&r.curve);
        assert_eq!(p.len(), r.after.points);
        assert!(p.len() >= last, "{} after {last}", p.len());
        last = p.len();
        // from (5, -3, 22) along x to (25, -3, 2) against z
        let (first, end) = (p[1], p[p.len() - 2]);
        assert!(
            (first[2] - 22.0).abs() < 1e-13 && first[0] > 5.0,
            "{first:?}"
        );
        assert!((end[0] - 25.0).abs() < 1e-13 && end[2] > 2.0, "{end:?}");
        assert!(p.iter().all(|p| (p[1] + 3.0).abs() < 1e-13));
    }
}

/// A line over its own range on two points is its two ends, and over a part of its range (0.25
/// to 1.5 of a line 8 long) the points there; a polyline of evenly spaced knots on its own
/// count of points is itself, closed with a corner where it ends at its start.
#[test]
fn a_line_and_a_polyline_are_themselves() {
    let line = Curve::Line {
        start: [1.0, 2.0, 3.0],
        end: [9.0, 2.0, 3.0],
    };
    let r = rebuild_curve(&line, [0.0, 1.0], by_count(1, 2), RebuildEnds::Free).unwrap();
    assert_eq!(spline(&r.curve).1, [[1.0, 2.0, 3.0], [9.0, 2.0, 3.0]]);
    let two = SplineSize {
        degree: 1,
        points: 2,
    };
    assert_eq!(
        (r.before, r.after, r.closing),
        (Some(two), two, Closing::Open)
    );
    assert!(r.bound < 1e-13 && r.farthest.distance < 1e-13);
    let r = rebuild_curve(&line, [0.25, 1.5], by_count(3, 4), RebuildEnds::Kept).unwrap();
    let (_, p) = spline(&r.curve);
    for (p, x) in p.iter().zip([3.0, 19.0 / 3.0, 29.0 / 3.0, 13.0]) {
        assert!(
            (p[0] - x).abs() < 1e-13 && p[1] == 2.0 && p[2] == 3.0,
            "{p:?}"
        );
    }
    let square = Curve::Polyline {
        points: vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
    };
    let r = rebuild_curve(&square, [0.0, 4.0], by_count(1, 5), RebuildEnds::Free).unwrap();
    assert_eq!((r.closing, r.before), (Closing::Corner, Some(r.after)));
    let (_, p) = spline(&r.curve);
    assert_eq!(p[0], p[4]);
    let Curve::Polyline { points } = &square else {
        panic!("a polyline")
    };
    for (a, b) in p.iter().zip(points) {
        assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-13), "{a:?} {b:?}");
    }
}

/// A closed periodic spline on its own degree and count is itself, repeated points and all; so
/// is an open one. A rational circle of nine points, closed smoothly, becomes a polynomial
/// spline that follows it, and half of it an open one.
#[test]
fn splines_open_closed_and_rational_are_rebuilt() {
    let ring: Vec<[f64; 3]> = (0..7)
        .map(|i| {
            let (s, c) = det::sin_cos(TAU * f64::from(i) / 7.0);
            [30.0 * c, 20.0 * s, f64::from(i % 2)]
        })
        .collect();
    let closed = closed_cv_curve(&ring, 3).unwrap();
    let own = SplineSize {
        degree: 3,
        points: 7,
    };
    let r = rebuild_curve(&closed, [0.0, 1.0], by_count(3, 7), RebuildEnds::Kept).unwrap();
    assert_eq!(
        (r.closing, r.before, r.after),
        (Closing::Smooth, Some(own), own)
    );
    assert_eq!(spline(&r.curve).0, spline(&closed).0);
    for (a, b) in spline(&r.curve).1.iter().zip(spline(&closed).1) {
        assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-11), "{a:?} {b:?}");
    }
    // on fewer points it is another curve, still closed
    let r = rebuild_curve(&closed, [0.0, 1.0], by_count(4, 6), RebuildEnds::Free).unwrap();
    assert!(r.closing == Closing::Smooth && r.after.points == 6);
    follows(&closed, [0.0, 1.0], &r);

    let w = std::f64::consts::FRAC_1_SQRT_2;
    let homogeneous = [
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [-1.0, 0.0],
        [-1.0, -1.0],
        [0.0, -1.0],
        [1.0, -1.0],
        [1.0, 0.0],
    ]
    .iter()
    .enumerate()
    .map(|(i, [x, y])| {
        let w = if i % 2 == 1 { w } else { 1.0 };
        [10.0 * x * w, 10.0 * y * w, 0.0, w]
    })
    .collect();
    let circle = Curve::RationalSpline {
        knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0],
        homogeneous,
    };
    let nine = Some(SplineSize {
        degree: 2,
        points: 9,
    });
    for (interval, closing) in [([0.0, 4.0], Closing::Smooth), ([0.5, 2.5], Closing::Open)] {
        let ask = by_tolerance(3, 1e-3);
        let r = rebuild_curve(&circle, interval, ask, RebuildEnds::Kept).unwrap();
        assert_eq!((r.closing, r.before), (closing, nine));
        assert!(r.bound <= 1e-3, "{}", r.bound);
        follows(&circle, interval, &r);
        let (_, p) = spline(&r.curve);
        assert!(p.iter().all(|p| p[2] == 0.0));
    }
}

#[test]
fn a_rebuild_of_any_curve_refuses_bad_arguments() {
    let circle = Curve::Circle {
        frame: frame(),
        radius: 20.0,
    };
    let turn = [0.0, TAU];
    let arc = [0.0, QUARTER];
    for (interval, ask, ends) in [
        (turn, by_count(0, 9), RebuildEnds::Free),
        (turn, by_count(MAX_SPLINE_DEGREE + 1, 40), RebuildEnds::Free),
        (turn, by_count(usize::MAX, 40), RebuildEnds::Free),
        (turn, by_count(3, 3), RebuildEnds::Free),
        (turn, by_count(3, 4097), RebuildEnds::Free),
        (turn, by_count(3, usize::MAX), RebuildEnds::Free),
        (arc, by_count(3, 3), RebuildEnds::Free),
        (arc, by_count(2, 3), RebuildEnds::Kept),
        (arc, by_count(1, 9), RebuildEnds::Kept),
        (arc, by_tolerance(1, 1e-2), RebuildEnds::Kept),
        (turn, by_tolerance(3, 0.0), RebuildEnds::Free),
        (turn, by_tolerance(3, -1.0), RebuildEnds::Free),
        (turn, by_tolerance(3, f64::NAN), RebuildEnds::Free),
        (turn, by_tolerance(3, f64::INFINITY), RebuildEnds::Free),
        ([0.0, 7.0], by_count(3, 9), RebuildEnds::Free),
        ([1.0, 1.0], by_count(3, 9), RebuildEnds::Free),
        ([1.0, 0.0], by_count(3, 9), RebuildEnds::Free),
        ([f64::NAN, 1.0], by_count(3, 9), RebuildEnds::Free),
    ] {
        assert_eq!(
            rebuild_curve(&circle, interval, ask, ends).err(),
            Some(Error::Argument),
            "{interval:?} {ask:?} {ends:?}"
        );
    }
    let flat = Curve::Circle {
        frame: frame(),
        radius: -1.0,
    };
    let refused = rebuild_curve(&flat, turn, by_count(3, 9), RebuildEnds::Free);
    assert_eq!(refused.err(), Some(Error::Argument));
    // a tolerance no count reaches, with the bound of the fit it stopped at
    let past = rebuild_curve(&circle, turn, by_tolerance(3, 1e-18), RebuildEnds::Free);
    assert!(
        matches!(past, Err(Error::PastTolerance { bound }) if bound > 1e-18 && bound.is_finite()),
        "{past:?}"
    );
}
