//! A record curve's end aligned to another through ops: a line to a circular arc at each of its
//! ends and at an angle inside it, an arc and an ellipse as the curve that moves, part of a
//! spline, and the refusals.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::float_arithmetic
)]

use solidcore_ops::curve::closest_point;
use solidcore_ops::curve_match::{align_end, CurveEnd, CurveRange, EndAligned, Leave, MatchOrder};
use solidcore_ops::Error;
use solidcore_record::brep::{Curve, Frame};

/// The circle of radius `r` about `(0, r, 0)`, its angle from `-y`: at angle 0 it is at the origin
/// going along `+x`.
fn circle(r: f64) -> Curve {
    Curve::Circle {
        frame: Frame {
            origin: [0.0, r, 0.0],
            x_axis: [0.0, -1.0, 0.0],
            y_axis: [1.0, 0.0, 0.0],
        },
        radius: r,
    }
}

fn line(start: [f64; 3], end: [f64; 3]) -> Curve {
    Curve::Line { start, end }
}

fn ranged(curve: &Curve, range: [f64; 2]) -> CurveRange<'_> {
    CurveRange {
        curve,
        range: Some(range),
    }
}

/// The control points and knots of a polynomial spline.
fn spline(c: &Curve) -> (&[[f64; 3]], &[f64]) {
    match c {
        Curve::Spline { knots, points } => (points, knots),
        other => panic!("not a spline: {other:?}"),
    }
}

/// The first and second derivatives at the start of a clamped spline, from its first three control
/// points (*The NURBS Book*, eq. 5.29): the start's tangent and curvature vector follow.
fn start_bend(c: &Curve) -> ([f64; 3], [f64; 3]) {
    let (p, u) = spline(c);
    let d = u.len() - p.len() - 1;
    let k = d as f64;
    let (a, b) = (u[d + 1] - u[0], u[d + 2] - u[0]);
    let d1: [f64; 3] = std::array::from_fn(|i| k / a * (p[1][i] - p[0][i]));
    let d2: [f64; 3] = std::array::from_fn(|i| {
        k * (k - 1.0) / a * ((p[2][i] - p[1][i]) / b - (p[1][i] - p[0][i]) / a)
    });
    let dot = |x: &[f64; 3], y: &[f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let speed2 = dot(&d1, &d1);
    let along = dot(&d2, &d1) / speed2;
    let tangent = d1.map(|x| x / speed2.sqrt());
    let bend = std::array::from_fn(|i| (d2[i] - along * d1[i]) / speed2);
    (tangent, bend)
}

fn near(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

fn aligned(
    curve: &Curve,
    target: CurveRange<'_>,
    at: f64,
    leave: Option<Leave>,
    order: MatchOrder,
) -> EndAligned {
    align_end(
        CurveRange::whole(curve),
        CurveEnd::Start,
        target,
        at,
        leave,
        order,
        None,
    )
    .unwrap()
}

/// A line's start aligned at G2 to the end of a quarter arc of radius 5 that comes into the origin
/// along `+x`: it leaves the origin along `+x` and bends by 1/5 towards the centre `(0, 5)`. At the
/// arc's other end it leaves back along the arc's start: at angle -90 degrees the circle is at
/// `(-5, 5)` going down, so the line leaves up, bending towards the centre, `+x`. At the angle 0
/// inside a half circle it leaves the way nearer its own, or the way asked.
#[test]
fn a_line_is_aligned_to_an_arc_at_either_end_and_inside_it() {
    let arc = circle(5.0);
    let quarter = std::f64::consts::FRAC_PI_2;
    let away = line([1.0, 1.0, 0.0], [20.0, 3.0, 2.0]);
    let r = aligned(
        &away,
        ranged(&arc, [-quarter, 0.0]),
        0.0,
        None,
        MatchOrder::G2,
    );
    assert!(near(spline(&r.curve).0[0], [0.0; 3], 1e-12));
    let (t, k) = start_bend(&r.curve);
    assert!(near(t, [1.0, 0.0, 0.0], 1e-10), "{t:?}");
    assert!(near(k, [0.0, 0.2, 0.0], 1e-10), "{k:?}");
    assert!((r.before.gap - 2.0_f64.sqrt()).abs() < 1e-12);
    assert!((r.before.curvature - 0.2).abs() < 1e-12);
    assert!(r.after.curvature < 1e-10 && r.after.angle < 1e-10);
    // the far end, and the direction it arrives in
    let (p, _) = spline(&r.curve);
    let [.., a, b] = p else { panic!("{p:?}") };
    assert!(near(*b, [20.0, 3.0, 2.0], 1e-12));
    let slope = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    assert!(near(
        [slope[1] / slope[0], slope[2] / slope[0], 0.0],
        [2.0 / 19.0, 2.0 / 19.0, 0.0],
        1e-10
    ));

    let up = line([-6.0, 6.0, 0.0], [-7.0, 20.0, 0.0]);
    let r = aligned(
        &up,
        ranged(&arc, [-quarter, 0.0]),
        -quarter,
        None,
        MatchOrder::G2,
    );
    let (t, k) = start_bend(&r.curve);
    assert!(near(spline(&r.curve).0[0], [-5.0, 5.0, 0.0], 1e-12));
    assert!(near(t, [0.0, 1.0, 0.0], 1e-10), "{t:?}");
    assert!(near(k, [0.2, 0.0, 0.0], 1e-10), "{k:?}");

    let half = ranged(&arc, [-quarter, quarter]);
    let r = aligned(&away, half, 0.0, None, MatchOrder::G2);
    assert!(near(start_bend(&r.curve).0, [1.0, 0.0, 0.0], 1e-10));
    let r = aligned(&away, half, 0.0, Some(Leave::Against), MatchOrder::G2);
    let (t, k) = start_bend(&r.curve);
    assert!(near(t, [-1.0, 0.0, 0.0], 1e-10), "{t:?}");
    assert!(near(k, [0.0, 0.2, 0.0], 1e-10), "{k:?}");
}

/// An arc as the curve that moves: its end put on a line's start at G1 is rational still, is where
/// it was at its own start, and meets the line.
#[test]
fn an_arc_moves_as_its_exact_spline() {
    let arc = circle(5.0);
    let ahead = line([1.0, 0.5, 0.0], [9.0, 0.5, 0.0]);
    let r = align_end(
        ranged(&arc, [-1.5, 0.0]),
        CurveEnd::End,
        CurveRange::whole(&ahead),
        0.0,
        None,
        MatchOrder::G1,
        None,
    )
    .unwrap();
    let Curve::RationalSpline { homogeneous, .. } = &r.curve else {
        panic!("not rational: {:?}", r.curve);
    };
    let point = |q: &[f64; 4]| [q[0] / q[3], q[1] / q[3], q[2] / q[3]];
    // at the angle -1.5 the circle is at (5 sin(-1.5), 5 - 5 cos(-1.5))
    let was = closest_point(&arc, point(&homogeneous[0]), 1e-9)
        .unwrap()
        .unwrap();
    assert!(was.distance < 1e-12, "{was:?}");
    let last = point(homogeneous.last().unwrap());
    assert!(near(last, [1.0, 0.5, 0.0], 1e-12), "{last:?}");
    // the line at its start leaves back the way it came: the arc comes in along +x, against it
    assert!((r.before.angle).abs() < 1e-9, "{:?}", r.before);
    assert!(r.after.angle < 1e-10, "{:?}", r.after);
}

/// Part of a spline is the curve of that part, its ends those of the part; and a spline whole
/// keeps its degree and knots where they have control points enough.
#[test]
fn a_spline_keeps_its_knots_and_a_part_is_that_part() {
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0];
    let points: Vec<[f64; 3]> = (0..7)
        .map(|i| [f64::from(i) * 2.0, f64::from(i % 2), 0.0])
        .collect();
    let c = Curve::Spline {
        knots: knots.clone(),
        points: points.clone(),
    };
    let arc = circle(5.0);
    let onto = ranged(&arc, [-1.0, 0.0]);
    let r = aligned(&c, onto, 0.0, None, MatchOrder::G2);
    let (p, u) = spline(&r.curve);
    assert_eq!(u, knots.as_slice());
    assert_eq!(p[5..], points[5..]);
    let part = align_end(
        ranged(&c, [1.0, 3.0]),
        CurveEnd::Start,
        onto,
        0.0,
        None,
        MatchOrder::G0,
        None,
    )
    .unwrap();
    let (p, u) = spline(&part.curve);
    assert_eq!((u[0], *u.last().unwrap()), (1.0, 3.0));
    assert!(near(p[0], [0.0; 3], 1e-12));
    // at the knot 3 of a uniform cubic: (P3 + 4 P4 + P5) / 6 with one knot spacing to the end
    // left clamped, read by the closest point instead: the part's end is on the whole curve
    let end = closest_point(&c, *p.last().unwrap(), 1e-9)
        .unwrap()
        .unwrap();
    assert!(
        end.distance < 1e-12 && (end.parameter - 3.0).abs() < 1e-9,
        "{end:?}"
    );
}

/// The refusals: a parameter outside the target's range, fewer points than the order fixes, a
/// target without a direction.
#[test]
fn what_cannot_be_aligned_is_refused() {
    let arc = circle(5.0);
    let c = line([1.0, 1.0, 0.0], [20.0, 3.0, 2.0]);
    let with = |target, at, points| {
        align_end(
            CurveRange::whole(&c),
            CurveEnd::Start,
            target,
            at,
            None,
            MatchOrder::G2,
            points,
        )
    };
    assert_eq!(
        with(ranged(&arc, [0.0, 1.0]), 1.5, None),
        Err(Error::Argument)
    );
    assert_eq!(
        with(ranged(&arc, [0.0, 1.0]), 1.0, Some(2)),
        Err(Error::Argument)
    );
    let stuck = Curve::Spline {
        knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        points: vec![[0.0; 3], [0.0; 3], [1.0, 0.0, 0.0]],
    };
    assert_eq!(
        with(CurveRange::whole(&stuck), 0.0, None),
        Err(Error::Argument)
    );
}
