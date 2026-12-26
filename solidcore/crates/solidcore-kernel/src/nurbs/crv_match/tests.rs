//! A curve's end aligned to another curve: a line's end to a circle arc at G2 and G3 (curvature
//! `1/r`, its rate zero), to a parabola and a twisted cubic at G3 (rates and torsion from their
//! closed forms), what stays where it was, how far the change reaches, arcs in a chain, and the
//! refusals. The results are read with the curve's own evaluators, not the seam report alone.

use super::*;

fn v(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

/// A curve of degree `points - inner knots - 1` on clamped knots over `[0, 1]`.
fn spline(points: &[Vec3], inner: &[f64]) -> Curve {
    let p = points.len() - inner.len() - 1;
    let mut knots = vec![0.0; p + 1];
    knots.extend(inner);
    knots.extend(vec![1.0; p + 1]);
    Curve::new(
        points.iter().copied().map(CPoint::from_point).collect(),
        p,
        knots,
    )
    .unwrap()
}

/// The quarter circle of radius `r` about `(0, r, 0)` that comes into the origin along `+x`:
/// from `(-r, r, 0)`, the exact rational quadratic.
fn arc_into_origin(r: f64) -> Curve {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    Curve::new(
        vec![
            CPoint::weighted(v(-r, r, 0.0), 1.0),
            CPoint::weighted(v(-r, 0.0, 0.0), w),
            CPoint::weighted(v(0.0, 0.0, 0.0), 1.0),
        ],
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    )
    .unwrap()
}

/// Largest difference in anything the orders up to `k` compare.
fn worst(seam: &SeamJumps, k: usize) -> f64 {
    [seam.gap, seam.angle, seam.curvature, seam.rate]
        .iter()
        .take(k + 1)
        .copied()
        .fold(0.0, f64::max)
}

const ORDERS: [MatchOrder; 4] = [
    MatchOrder::G0,
    MatchOrder::G1,
    MatchOrder::G2,
    MatchOrder::G3,
];

/// A line that starts 2 off a circle arc's end and level with it: aligned at G2 it leaves the
/// arc's end along `+x` with curvature `1/r` towards `(0, r)`; at G3 the curvature's rate is the
/// circle's, zero. Each order holds all the ones below it. The line's far end and the direction
/// it arrives in are what they were.
#[test]
fn a_lines_end_takes_an_arcs_curvature() {
    let r = 5.0;
    let line = spline(&[v(1.0, 2.0, 0.0), v(10.0, 3.0, 1.0)], &[]);
    let arc = arc_into_origin(r);
    let target = AlignTarget::on(&arc, 1.0).unwrap();
    for order in ORDERS {
        let k = order.order();
        let made = align_end(&line, CurveEnd::Start, &target, order, None).unwrap();
        // the line starts sqrt(5) from the origin, 0 curvature against 1/r
        assert!((made.before.gap - 5.0_f64.sqrt()).abs() < 1e-12);
        assert!((made.before.curvature - 1.0 / r).abs() < 1e-12);
        assert!(worst(&made.after, k) < 1e-10, "{order:?}: {:?}", made.after);
        let c = &made.curve;
        assert_eq!(c.degree(), (k + 1).max(2), "{order:?}");
        let d = c.derivs(0.0, Side::Left, 3).unwrap();
        assert_eq!(d[0], v(0.0, 0.0, 0.0), "{order:?}");
        if k >= 1 {
            assert!(d[1].x > 0.0 && d[1].y.abs() < 1e-12 * d[1].x.max(1.0));
        }
        if k >= 2 {
            let bend = c.eval_curvature(0.0, Side::Left, true).unwrap();
            assert!((bend.kappa - 1.0 / r).abs() < 1e-12, "{}", bend.kappa);
            let (centre, _) = bend.circle.unwrap();
            assert!((centre - v(0.0, r, 0.0)).length() < 1e-9, "{centre:?}");
        }
        if k >= 3 {
            let rate = c.curvature_deriv(0.0, Side::Left).unwrap();
            assert!(rate.abs() < 1e-12, "{rate}");
        }
        let far = c.derivs(1.0, Side::Right, 1).unwrap();
        let was = line.derivs(1.0, Side::Right, 1).unwrap();
        assert!((far[0] - was[0]).length() < 1e-14);
        assert!((far[1] - was[1]).length() < 1e-12);
    }
}

/// The parabola `y = x^2 / 2` as a Bezier over `x` in `[0, 1]`. With `s' = sqrt(1 + x^2)` its
/// curvature is `(1 + x^2)^(-3/2)` and that curvature's rate along the arc `-3 x (1 + x^2)^(-3)`:
/// at `x = 1`, `2^(-3/2)` and `-3/8`.
#[test]
fn g3_against_a_parabola_takes_its_rate_of_curvature() {
    let parabola = spline(&[v(0.0, 0.0, 0.0), v(0.5, 0.0, 0.0), v(1.0, 0.5, 0.0)], &[]);
    let onward = spline(
        &[
            v(1.2, 0.4, 0.0),
            v(2.0, 1.0, 0.0),
            v(3.0, 3.0, 0.0),
            v(5.0, 3.0, 0.0),
        ],
        &[],
    );
    let target = AlignTarget::on(&parabola, 1.0).unwrap();
    let made = align_end(&onward, CurveEnd::Start, &target, MatchOrder::G3, None).unwrap();
    assert!(worst(&made.after, 3) < 1e-10, "{:?}", made.after);
    let c = &made.curve;
    let kappa = c.eval_curvature(0.0, Side::Left, false).unwrap().kappa;
    // the evaluator's derivative is by the parameter
    let speed = c.derivs(0.0, Side::Left, 1).unwrap()[1].length();
    let rate = c.curvature_deriv(0.0, Side::Left).unwrap() / speed;
    assert!((kappa - 0.125_f64.sqrt()).abs() < 1e-12, "{kappa}");
    assert!((rate + 0.375).abs() < 1e-11, "{rate}");
    // leaving the parabola's start the other way, against its parameter: at x = 0 the curvature
    // is 1 and its rate 0
    let back = spline(
        &[v(0.1, 0.2, 0.0), v(-2.0, 1.0, 0.0), v(-3.0, 0.0, 0.0)],
        &[],
    );
    let target = AlignTarget::on(&parabola, 0.0).unwrap();
    let made = align_end(&back, CurveEnd::Start, &target, MatchOrder::G3, None).unwrap();
    let c = &made.curve;
    assert!(c.derivs(0.0, Side::Left, 1).unwrap()[1].x < 0.0);
    let kappa = c.eval_curvature(0.0, Side::Left, false).unwrap().kappa;
    assert!((kappa - 1.0).abs() < 1e-11, "{kappa}");
    assert!(c.curvature_deriv(0.0, Side::Left).unwrap().abs() < 1e-10);
}

/// The twisted cubic `(t, t^2, t^3)` at `t = 0` has curvature 2 and torsion 3 (its derivatives
/// there are `(1, 0, 0)`, `(0, 2, 0)`, `(0, 0, 6)`), its curvature's rate zero: G3 carries the
/// torsion too, `(c' x c'') . c''' / |c' x c''|^2`.
#[test]
fn g3_takes_a_space_curves_torsion() {
    let third = 1.0 / 3.0;
    let cubic = spline(
        &[
            v(0.0, 0.0, 0.0),
            v(third, 0.0, 0.0),
            v(2.0 * third, third, 0.0),
            v(1.0, 1.0, 1.0),
        ],
        &[],
    );
    let jet = CurveJet::at(&cubic, 0.0, Side::Left).unwrap();
    let target = AlignTarget {
        jet,
        leave: Leave::Along,
    };
    let c = spline(&[v(0.5, 0.0, 1.0), v(4.0, 1.0, 0.0), v(8.0, 0.0, 2.0)], &[]);
    let made = align_end(&c, CurveEnd::Start, &target, MatchOrder::G3, None).unwrap();
    assert!(worst(&made.after, 3) < 1e-9, "{:?}", made.after);
    let d = made.curve.derivs(0.0, Side::Left, 3).unwrap();
    let b = d[1].cross(d[2]);
    let torsion = b.dot(d[3]) / b.length_squared();
    assert!((torsion - 3.0).abs() < 1e-9, "{torsion}");
}

/// The end of a curve as well as its start: a curve run backwards gives the same points run
/// backwards.
#[test]
fn an_end_is_aligned_as_a_start_is() {
    let c = spline(
        &[
            v(1.0, 2.0, 0.0),
            v(3.0, 0.0, 0.0),
            v(6.0, 4.0, 0.0),
            v(8.0, 4.0, 1.0),
            v(9.0, 0.0, 0.0),
        ],
        &[0.4],
    );
    let arc = arc_into_origin(4.0);
    let target = AlignTarget::on(&arc, 1.0).unwrap();
    let a = align_end(&c, CurveEnd::Start, &target, MatchOrder::G2, None).unwrap();
    let back = c.reversed().unwrap();
    let b = align_end(&back, CurveEnd::End, &target, MatchOrder::G2, None).unwrap();
    assert!(worst(&b.after, 2) < 1e-10, "{:?}", b.after);
    let n = a.curve.cpts().len();
    assert_eq!(n, b.curve.cpts().len());
    for i in 0..n {
        let (p, q) = (a.curve.cpts()[i], b.curve.cpts()[n - 1 - i]);
        assert!((p.to_euclid() - q.to_euclid()).length() < 1e-9);
    }
}

/// An end that already holds the order is left as it is: a curve aligned twice does not move the
/// second time, and the second half of a cubic against its first half does not move at all.
#[test]
fn an_end_that_holds_the_order_does_not_move() {
    let cubic = spline(
        &[
            v(0.0, 0.0, 0.0),
            v(2.0, 3.0, 0.0),
            v(5.0, 3.0, 2.0),
            v(8.0, -1.0, 0.0),
        ],
        &[],
    );
    let (first, second) = cubic.split(0.4).unwrap();
    let (_, end) = first.param_bounds();
    let target = AlignTarget::on(&first, end).unwrap();
    for order in ORDERS {
        let made = align_end(&second, CurveEnd::Start, &target, order, None).unwrap();
        assert!(made.moved < 1e-10, "{order:?}: {}", made.moved);
    }
    let arc = arc_into_origin(3.0);
    let target = AlignTarget::on(&arc, 1.0).unwrap();
    let c = spline(&[v(1.0, 2.0, 0.0), v(5.0, 0.0, 0.0), v(9.0, 3.0, 0.0)], &[]);
    for order in ORDERS {
        let once = align_end(&c, CurveEnd::Start, &target, order, None).unwrap();
        let twice = align_end(&once.curve, CurveEnd::Start, &target, order, None).unwrap();
        assert!(once.moved > 1.0);
        assert!(twice.moved < 1e-9, "{order:?}: {}", twice.moved);
    }
}

/// Only the points allowed to move do: of a cubic's 12 control points 4 may move, the other 8
/// keep their bits, and its knots are its own. Moving more points spreads the change further: at
/// G2 the integral of its third derivative squared is the least there is, and the changes of 4
/// points are among those of 10. A cubic's third derivative is constant between knots, so the
/// integral is the sum of its squares at the middles of the nine spans, over 9.
#[test]
fn the_change_stays_within_its_reach() {
    let points: Vec<Vec3> = (0..12)
        .map(|i| v(f64::from(i), if i % 2 == 0 { 0.0 } else { 0.5 }, 0.0))
        .collect();
    let inner: Vec<f64> = (1..9).map(|i| f64::from(i) / 9.0).collect();
    let c = spline(&points, &inner);
    let target = AlignTarget {
        jet: CurveJet {
            point: v(0.0, 1.0, 0.0),
            tangent: v(1.0, 0.0, 0.0),
            curvature: v(0.0, 0.0, 0.0),
            rate: v(0.0, 0.0, 0.0),
        },
        leave: Leave::Nearer,
    };
    let mut bend = Vec::new();
    for reach in [4, 10] {
        let made = align_end(&c, CurveEnd::Start, &target, MatchOrder::G2, Some(reach)).unwrap();
        assert!(worst(&made.after, 2) < 1e-9, "{:?}", made.after);
        assert_eq!(made.curve.knots(), c.knots());
        assert_eq!(made.curve.degree(), 3);
        for (i, (p, q)) in made.curve.cpts().iter().zip(c.cpts()).enumerate() {
            assert_eq!(i >= reach, p == q, "{reach}, {i}");
        }
        for i in 0..=90 {
            let u = f64::from(i) / 90.0;
            let side = if i == 90 { Side::Right } else { Side::Left };
            let a = made.curve.derivs(u, side, 0).unwrap();
            let b = c.derivs(u, side, 0).unwrap();
            assert!((a[0] - b[0]).length() <= made.moved * (1.0 + 1e-12));
        }
        let energy: f64 = (0..9)
            .map(|i| {
                let u = (f64::from(i) + 0.5) / 9.0;
                let a = made.curve.derivs(u, Side::Left, 3).unwrap();
                let b = c.derivs(u, Side::Left, 3).unwrap();
                (a[3] - b[3]).length().powi(2) / 9.0
            })
            .sum();
        bend.push(energy);
    }
    assert!(bend[1] < bend[0], "{bend:?}");
}

/// The chord between two ends met only in position: the change of a straight line whose start
/// moves by `d`, held at the far end with its tangent, of least bending. With one control point
/// free behind the start (a cubic without inner knots) the change is `d (1 - u)^2 (1 + a u)`;
/// its bending is least when `a = 1/2` (the beam clamped at one end and pushed at the other,
/// `d (1 - u)^2 (2 + u) / 2`), so its control points are `d` and `d / 2`.
#[test]
fn a_moved_end_bends_as_a_beam_does() {
    let line = spline(
        &[
            v(0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            v(2.0, 0.0, 0.0),
            v(3.0, 0.0, 0.0),
        ],
        &[],
    );
    let target = AlignTarget {
        jet: CurveJet {
            point: v(0.0, 1.0, 0.0),
            tangent: v(1.0, 0.0, 0.0),
            curvature: v(0.0, 0.0, 0.0),
            rate: v(0.0, 0.0, 0.0),
        },
        leave: Leave::Along,
    };
    let made = align_end(&line, CurveEnd::Start, &target, MatchOrder::G0, None).unwrap();
    let ys: Vec<f64> = made.curve.cpts().iter().map(|q| q.y).collect();
    for (y, want) in ys.iter().zip([1.0, 0.5, 0.0, 0.0]) {
        assert!((y - want).abs() < 1e-12, "{ys:?}");
    }
    assert!((made.moved - 1.0).abs() < 1e-12);
}

/// A half circle of two rational quarter arcs, its start aligned at G2 to a line below it: its
/// curvature there is the line's, zero. The second quarter is still the circle, point for point,
/// and the joint is as smooth as it was (the knots alone do not hold it smooth there).
#[test]
fn a_chain_of_arcs_changes_in_its_first_piece_only() {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let half = Curve::new(
        vec![
            CPoint::weighted(v(10.0, 0.0, 0.0), 1.0),
            CPoint::weighted(v(10.0, 10.0, 0.0), w),
            CPoint::weighted(v(0.0, 10.0, 0.0), 1.0),
            CPoint::weighted(v(-10.0, 10.0, 0.0), w),
            CPoint::weighted(v(-10.0, 0.0, 0.0), 1.0),
        ],
        2,
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
    )
    .unwrap();
    let below = spline(&[v(11.0, -8.0, 0.0), v(11.0, -1.0, 0.0)], &[]);
    let target = AlignTarget::on(&below, 1.0).unwrap();
    let made = align_end(&half, CurveEnd::Start, &target, MatchOrder::G2, None).unwrap();
    assert!(worst(&made.after, 2) < 1e-10, "{:?}", made.after);
    let c = &made.curve;
    assert!(c.is_rational());
    let bend = c.eval_curvature(0.0, Side::Left, false).unwrap();
    assert!(bend.kappa.abs() < 1e-10, "{}", bend.kappa);
    for i in 0..=20 {
        let u = 0.5 + f64::from(i) / 40.0;
        let p = c
            .eval(u, if i == 20 { Side::Right } else { Side::Left })
            .unwrap();
        assert!((p.length() - 10.0).abs() < 1e-12, "{u}: {p:?}");
    }
    // from the first piece's side of the joint: the circle's tangent -x and curvature 1/10
    let joint = CurveJet::at(c, 0.5, Side::Right).unwrap();
    assert!((joint.tangent - v(-1.0, 0.0, 0.0)).length() < 1e-9);
    assert!((joint.curvature - v(0.0, -0.1, 0.0)).length() < 1e-9);
}

/// A polyline turns a corner at (5, 0): aligning its start leaves everything from the corner on.
#[test]
fn a_change_stops_at_a_corner() {
    let c = Curve::new(
        vec![
            CPoint::from_point(v(0.0, 0.0, 0.0)),
            CPoint::from_point(v(5.0, 0.0, 0.0)),
            CPoint::from_point(v(5.0, 5.0, 0.0)),
        ],
        1,
        vec![0.0, 0.0, 1.0, 2.0, 2.0],
    )
    .unwrap();
    let target = AlignTarget {
        jet: CurveJet {
            point: v(0.0, 1.0, 0.0),
            tangent: v(0.6, 0.8, 0.0),
            curvature: v(0.0, 0.0, 0.0),
            rate: v(0.0, 0.0, 0.0),
        },
        leave: Leave::Nearer,
    };
    let made = align_end(&c, CurveEnd::Start, &target, MatchOrder::G1, None).unwrap();
    assert!(worst(&made.after, 1) < 1e-12, "{:?}", made.after);
    for i in 0..=10 {
        let u = 1.0 + f64::from(i) / 10.0;
        let p = made
            .curve
            .eval(u, if i == 10 { Side::Right } else { Side::Left })
            .unwrap();
        assert!((p - v(5.0, 5.0 * (u - 1.0), 0.0)).length() < 1e-13, "{p:?}");
    }
    let d = made.curve.derivs(1.0, Side::Right, 1).unwrap();
    assert!((d[1] - v(5.0, 0.0, 0.0)).length() < 1e-11, "{d:?}");
}

/// The refusals: fewer points than the order fixes, knots not clamped, an end without a tangent,
/// a parameter off the target, a point that is not a number.
#[test]
fn what_cannot_be_aligned_is_refused() {
    let refused = |r: Result<AlignedEnd>| matches!(r, Err(SolidError::InvalidInput { .. }));
    let line = spline(&[v(0.0, 0.0, 0.0), v(9.0, 0.0, 0.0)], &[]);
    let arc = arc_into_origin(5.0);
    let target = AlignTarget::on(&arc, 1.0).unwrap();
    let with = |c: &Curve, t: &AlignTarget, m| align_end(c, CurveEnd::Start, t, MatchOrder::G2, m);
    assert!(refused(with(&line, &target, Some(2))));
    let open = Curve::new(line.cpts().to_vec(), 1, vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    assert!(refused(with(&open, &target, None)));
    let stuck = spline(&[v(0.0, 0.0, 0.0), v(0.0, 0.0, 0.0), v(9.0, 0.0, 0.0)], &[]);
    assert!(refused(with(&stuck, &target, None)));
    let nan = spline(&[v(f64::NAN, 0.0, 0.0), v(9.0, 0.0, 0.0)], &[]);
    assert!(refused(with(&nan, &target, None)));
    let lost = AlignTarget {
        jet: CurveJet {
            point: v(0.0, f64::INFINITY, 0.0),
            ..target.jet
        },
        ..target
    };
    assert!(refused(with(&line, &lost, None)));
    assert!(AlignTarget::on(&arc, 1.5).is_err());
    assert!(AlignTarget::on(&stuck, 0.0).is_err());
}
