//! A boundary matched to a target it did not take before: at G3, a rational surface, on its own
//! net where that carries the target and on no more knots than it needs where it does not, part
//! of a boundary, both sides moving, and a sheet that folds onto its target. The seams are read
//! from the derivatives by closed forms, not from the report alone.

use super::*;
use crate::nurbs::srf_match::match_boundary;

fn v(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Clamped knots of degree `p` over 0 to 1 with the inner knots `inner`.
fn knots(p: usize, inner: &[f64]) -> Vec<f64> {
    let mut k = vec![0.0; p + 1];
    k.extend(inner);
    k.extend(vec![1.0; p + 1]);
    k
}

/// A surface through the control rows `rows` (each along v), with inner knots along v.
fn sheet(rows: &[Vec<Vec3>], inner: &[f64]) -> Surface {
    let (p, q) = (rows.len() - 1, rows[0].len() - inner.len() - 1);
    let net = rows
        .iter()
        .map(|r| r.iter().copied().map(CPoint::from_point).collect())
        .collect();
    Surface::new(net, p, q, knots(p, &[]), knots(q, inner)).unwrap()
}

/// The flat 10 by 10 sheet from `x = 0` (its `u = 0` side) to `x = 10`, at `z = h`.
fn flat_sheet(h: f64) -> Surface {
    sheet(
        &[
            vec![v(0.0, 0.0, h), v(0.0, 10.0, h)],
            vec![v(10.0, 0.0, h), v(10.0, 10.0, h)],
        ],
        &[],
    )
}

/// The cylinder over `y` with the profile `z = a x^2 / 2 + c x^3 / 6` for `x` from -6 to 0: its
/// `u = 1` side is the line `x = 0`, where its normal section has curvature `a` and rate `c` (the
/// height's second and third derivatives where its first is 0).
fn arch(a: f64, c: f64) -> Surface {
    // the cubic's Bezier points over x = -6 + 6 u, from its value and derivatives at x = 0
    let points = [
        v(-6.0, 0.0, 18.0 * a - 36.0 * c),
        v(-4.0, 0.0, 6.0 * a),
        v(-2.0, 0.0, 0.0),
        v(0.0, 0.0, 0.0),
    ];
    let rows: Vec<Vec<Vec3>> = points
        .iter()
        .map(|p| vec![*p, *p + v(0.0, 10.0, 0.0)])
        .collect();
    sheet(&rows, &[])
}

/// The curvature and rate of the section `y` constant at the boundary `u = 0` of a sheet leaving
/// along `x` in the plane `z = 0`, from the chain rule: `z'' = h'' x'^2`,
/// `z''' = h''' x'^3 + 3 h'' x' x''`.
fn bend_and_rate(s: &Surface, g: f64) -> (f64, f64) {
    let d = s
        .derivs(0.0, g, Side::Left, side_at(g, 1.0), false, 3, 0)
        .unwrap();
    let (d1, d2, d3) = (d[1][0], d[2][0], d[3][0]);
    assert!(d1.z.abs() < 1e-10 * d1.x, "not level: {d1:?}");
    let bend = d2.z / (d1.x * d1.x);
    let rate = (d3.z - 3.0 * bend * d1.x * d2.x) / (d1.x * d1.x * d1.x);
    (bend, rate)
}

fn rows(n: usize) -> MatchRows {
    MatchRows {
        rows: n,
        blend: 0.5,
    }
}

const FINE: SeamJumps = SeamJumps {
    gap: 1e-9,
    angle: 1e-9,
    curvature: 1e-9,
    rate: 1e-9,
};

/// The flat sheet matched at G3 to the arch: its section has the arch's curvature -0.04 and rate
/// 0.006 at the seam, everywhere along it; the far edge and the way the sheet arrives there stay.
/// At G2 the rate is not the arch's.
#[test]
fn g3_takes_the_rate_of_curvature_across_the_seam() {
    let (a, c) = (-0.04, 0.006);
    let target = arch(a, c);
    let rim = BoundaryRim::new(&target, Boundary::Right, None).unwrap();
    let flat = flat_sheet(0.0);
    let m = match_rim(&flat, Boundary::Left, &rim, MatchOrder::G3, rows(4), &FINE).unwrap();
    assert!((m.before.curvature - 0.04).abs() < 1e-12, "{:?}", m.before);
    assert!((m.before.rate - 0.006).abs() < 1e-12, "{:?}", m.before);
    assert!(m.after.within(MatchOrder::G3, &FINE), "{:?}", m.after);
    assert_eq!(m.folds, Some(false));
    for g in [0.0, 0.13, 0.5, 1.0] {
        let (bend, rate) = bend_and_rate(&m.surface, g);
        assert!((bend - a).abs() < 1e-10, "{bend}");
        assert!((rate - c).abs() < 1e-10, "{rate}");
        let d = m
            .surface
            .derivs(1.0, g, Side::Right, side_at(g, 1.0), false, 1, 0)
            .unwrap();
        assert!((d[0][0] - v(10.0, 10.0 * g, 0.0)).length() < 1e-12);
        assert!((d[1][0] - v(10.0, 0.0, 0.0)).length() < 1e-12);
    }
    let m = match_rim(&flat, Boundary::Left, &rim, MatchOrder::G2, rows(3), &FINE).unwrap();
    assert!(m.after.rate > 1e-3, "{:?}", m.after);
}

/// A sheet and a target meeting along an arc whose normal turns, off by a tilt that varies: G3 at
/// every station and, between them, within the tolerance asked, by the seam's own measure across
/// the edge (`n x t`, not the direction the solve works in).
#[test]
fn g3_holds_between_the_stations_where_the_normal_turns() {
    let along = [v(10.0, 0.0, 0.0), v(10.0, 10.0, 0.0), v(0.0, 10.0, 0.0)];
    let ring = |scale: [f64; 3], z: f64| -> Vec<Vec3> {
        along
            .iter()
            .zip(scale)
            .map(|(p, s)| *p * s + v(0.0, 0.0, z))
            .collect()
    };
    let target = sheet(
        &[
            ring([1.5, 1.3, 1.6], -12.0),
            ring([1.4, 1.2, 1.3], -8.0),
            ring([1.1, 1.2, 1.1], -4.0),
            ring([1.0, 1.0, 1.0], 0.0),
        ],
        &[],
    );
    let own = sheet(
        &[
            ring([1.0, 1.0, 1.0], 0.0),
            ring([1.1, 1.0, 1.2], 5.0),
            ring([1.2, 1.1, 1.2], 10.0),
        ],
        &[],
    );
    let within = SeamJumps {
        gap: 1e-6,
        angle: 1e-5,
        curvature: 1e-5,
        rate: 1e-5,
    };
    let rim = BoundaryRim::new(&target, Boundary::Right, None).unwrap();
    let m = match_rim(&own, Boundary::Left, &rim, MatchOrder::G3, rows(4), &within).unwrap();
    assert!(m.at_stations.gap < 1e-12 && m.at_stations.angle < 1e-10);
    assert!(m.at_stations.curvature < 1e-10, "{:?}", m.at_stations);
    assert!(m.at_stations.rate < 1e-9, "{:?}", m.at_stations);
    assert!(m.after.within(MatchOrder::G3, &within), "{:?}", m.after);
    for i in 0..=97 {
        let g = f64::from(i) / 97.0;
        let (s, t) = (
            partials(&m.surface, 0.0, g).unwrap(),
            partials(&target, 1.0, g).unwrap(),
        );
        let n = t[1][0].cross(t[0][1]).unitize().unwrap();
        let w = n.cross(t[0][1]).unitize().unwrap();
        let (a, b) = (section(&s, n, w).unwrap(), section(&t, n, w).unwrap());
        assert!((a[0] - b[0]).abs() < 2e-5, "{g}: {a:?} {b:?}");
        assert!((a[1] - b[1]).abs() < 4e-5, "{g}: {a:?} {b:?}");
    }
}

/// A quarter of a cylinder of radius 10 (rational along its edge, three columns) matched in
/// position to one of radius 10.5 on the same axis: its edge is that circle exactly, on its own
/// net, its weights as they were.
#[test]
fn a_rational_edge_takes_a_circle_on_its_own_net() {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let quarter = |r: f64, z: [f64; 2]| {
        let row = |z: f64| {
            vec![
                CPoint::weighted(v(r, 0.0, z), 1.0),
                CPoint::weighted(v(r, r, z), w),
                CPoint::weighted(v(0.0, r, z), 1.0),
            ]
        };
        Surface::new(
            vec![row(z[0]), row(z[1])],
            1,
            2,
            knots(1, &[]),
            knots(2, &[]),
        )
        .unwrap()
    };
    let (own, target) = (quarter(10.0, [0.0, 8.0]), quarter(10.5, [-8.0, 0.0]));
    let rim = BoundaryRim::new(&target, Boundary::Right, None).unwrap();
    let m = match_rim(&own, Boundary::Left, &rim, MatchOrder::G0, rows(1), &FINE).unwrap();
    assert!((m.before.gap - 0.5).abs() < 1e-12, "{:?}", m.before);
    assert_eq!((m.surface.m(), m.surface.degrees().1), (2, 2));
    for i in 0..=20 {
        let g = f64::from(i) / 20.0;
        let p = partials(&m.surface, 0.0, g).unwrap()[0][0];
        assert!((p.x.hypot(p.y) - 10.5).abs() < 1e-12 && p.z.abs() < 1e-12);
    }
    // tangent to it as well, once the edge stands on it: both walls run along the axis there
    let m = match_rim(&own, Boundary::Left, &rim, MatchOrder::G2, rows(3), &FINE).unwrap();
    assert!(m.at_stations.within(MatchOrder::G2, &FINE), "{m:?}");
}

/// A cubic sheet against a flat one whose straight edge has 9 inner knots: its own net carries a
/// straight edge, so it keeps its degree and gets no knot of the target's.
#[test]
fn a_net_that_carries_the_target_is_not_refined() {
    let row = |x: f64, z: f64, n: i32| -> Vec<Vec3> {
        (0..n)
            .map(|j| v(x, 10.0 * f64::from(j) / f64::from(n - 1), z))
            .collect()
    };
    // columns at the Greville abscissae, so the edge runs at an even pace in its parameter
    let inner: Vec<f64> = (1..10).map(|i| f64::from(i) / 10.0).collect();
    let k = knots(3, &inner);
    let even = |x: f64, z: f64| -> Vec<Vec3> {
        (0..13)
            .map(|j| v(x, 10.0 * (k[j + 1] + k[j + 2] + k[j + 3]) / 3.0, z))
            .collect()
    };
    let target = sheet(&[even(-10.0, 1.0), even(0.0, 1.0)], &inner);
    let own = sheet(
        &[
            row(0.0, 0.0, 4),
            row(3.0, 0.5, 4),
            row(6.0, 0.0, 4),
            row(9.0, 1.0, 4),
        ],
        &[],
    );
    let m = match_boundary(
        &own,
        Boundary::Left,
        &target,
        Boundary::Right,
        MatchOrder::G1,
        rows(2),
    )
    .unwrap();
    assert_eq!(m.surface.degrees(), (3, 3));
    assert_eq!((m.surface.n(), m.surface.m()), (3, 3));
    assert!(
        m.after.gap < 1e-12 && m.after.angle < 1e-12,
        "{:?}",
        m.after
    );
}

/// A flat sheet of one span against a cubic edge that waves over 4 spans: the sheet is raised to
/// the cubic and given the target's 3 inner knots, no more (7 columns), and then has the edge
/// exactly.
#[test]
fn a_net_that_does_not_carry_the_target_takes_its_knots() {
    let inner = [0.2, 0.5, 0.6];
    let wave: Vec<Vec3> = [0.0, 2.0, -2.0, 1.0, 3.0, -1.0, 0.0]
        .iter()
        .enumerate()
        .map(|(j, z)| v(0.0, 10.0 * j as f64 / 6.0, *z))
        .collect();
    let back = wave.iter().map(|p| *p - v(10.0, 0.0, 0.0)).collect();
    let target = sheet(&[back, wave], &inner);
    let rim = BoundaryRim::new(&target, Boundary::Right, None).unwrap();
    let m = match_rim(
        &flat_sheet(0.0),
        Boundary::Left,
        &rim,
        MatchOrder::G0,
        rows(1),
        &FINE,
    )
    .unwrap();
    assert_eq!((m.surface.degrees().1, m.surface.m() + 1), (3, 7));
    for i in 0..=40 {
        let g = f64::from(i) / 40.0;
        let gap = partials(&m.surface, 0.0, g).unwrap()[0][0] - rim.at(g).unwrap().point;
        assert!(gap.length() < 1e-12, "{g}: {gap:?}");
    }
}

/// A sheet 10 wide beside an edge 40 long, matched to the part from 0.25 to 0.5 of it, either way
/// round: its corners land on the points of the edge at 10 and at 20.
#[test]
fn part_of_a_longer_edge_is_matched() {
    let target = sheet(
        &[
            vec![v(-10.0, 0.0, 2.0), v(-10.0, 40.0, 2.0)],
            vec![v(0.0, 0.0, 2.0), v(0.0, 40.0, 2.0)],
        ],
        &[],
    );
    for (part, ends) in [([0.25, 0.5], [10.0, 20.0]), ([0.5, 0.25], [20.0, 10.0])] {
        let rim = BoundaryRim::new(&target, Boundary::Right, Some(part)).unwrap();
        let m = match_rim(
            &flat_sheet(0.0),
            Boundary::Left,
            &rim,
            MatchOrder::G0,
            rows(1),
            &FINE,
        )
        .unwrap();
        for (g, y) in [0.0, 1.0].iter().zip(ends) {
            let p = partials(&m.surface, 0.0, *g).unwrap()[0][0];
            assert!((p - v(0.0, y, 2.0)).length() < 1e-12, "{p:?}");
        }
    }
    assert!(BoundaryRim::new(&target, Boundary::Right, Some([0.5, 1.5])).is_err());
    assert!(BoundaryRim::new(&target, Boundary::Right, Some([0.5, 0.5])).is_err());
}

/// Both sides move half way. In position: two flat sheets 1 apart meet at the half. In tangent:
/// the two slopes of a roof, 20 degrees each, meet level. In curvature: a flat sheet and an arch
/// of curvature -0.04 meet at -0.02. Whichever way the second sheet runs.
#[test]
fn both_sides_meet_half_way() {
    let turned = |s: &Surface| {
        let mut t = s.clone();
        t.swap_uv();
        t = super::super::reverse_u(&t).unwrap();
        t.swap_uv();
        t
    };
    let left_of = |s: &Surface| s.clone();
    for run in [left_of, turned] {
        let low = run(&sheet(
            &[
                vec![v(-10.0, 0.0, 0.0), v(-10.0, 10.0, 0.0)],
                vec![v(0.0, 0.0, 0.0), v(0.0, 10.0, 0.0)],
            ],
            &[],
        ));
        let m = match_both(
            (&flat_sheet(1.0), Boundary::Left),
            (&low, Boundary::Right),
            MatchOrder::G0,
            rows(1),
            &FINE,
        )
        .unwrap();
        assert!((m.before.gap - 1.0).abs() < 1e-12, "{:?}", m.before);
        assert!(m.after.gap < 1e-10, "{:?}", m.after);
        assert!((m.first.moved[0] - 0.5).abs() < 1e-10);
        assert!((m.second.moved[0] - 0.5).abs() < 1e-10);

        let a = 20.0_f64.to_radians();
        let (c, s) = (
            10.0 * crate::math::det::cos(a),
            10.0 * crate::math::det::sin(a),
        );
        let slope = |x: f64| {
            sheet(
                &[
                    vec![v(0.0, 0.0, 0.0), v(0.0, 10.0, 0.0)],
                    vec![v(x, 0.0, -s), v(x, 10.0, -s)],
                ],
                &[],
            )
        };
        let m = match_both(
            (&slope(c), Boundary::Left),
            (&run(&slope(-c)), Boundary::Left),
            MatchOrder::G1,
            rows(2),
            &FINE,
        )
        .unwrap();
        assert!((m.before.angle - 2.0 * a).abs() < 1e-12, "{:?}", m.before);
        assert!(
            m.after.gap < 1e-10 && m.after.angle < 1e-10,
            "{:?}",
            m.after
        );
        assert_eq!((m.first.folds, m.second.folds), (Some(false), Some(false)));
        for (made, way) in [(&m.first, 1.0), (&m.second, -1.0)] {
            let across = partials(&made.surface, 0.0, 0.3).unwrap()[1][0];
            assert!(across.z.abs() < 1e-10 && across.x * way > 0.0, "{across:?}");
        }

        let m = match_both(
            (&flat_sheet(0.0), Boundary::Left),
            (&run(&arch(-0.04, 0.0)), Boundary::Right),
            MatchOrder::G2,
            rows(3),
            &FINE,
        )
        .unwrap();
        assert!((m.before.curvature - 0.04).abs() < 1e-12, "{:?}", m.before);
        assert!(m.after.curvature < 1e-9, "{:?}", m.after);
        let (bend, _) = bend_and_rate(&m.first.surface, 0.4);
        assert!((bend + 0.02).abs() < 1e-10, "{bend}");
    }
}

/// A sheet lying over its target, both to `x > 0` of the edge, meets it tangent but folded; the
/// result says so.
#[test]
fn a_sheet_folded_onto_its_target_is_named() {
    let below = sheet(
        &[
            vec![v(0.0, 0.0, 0.0), v(0.0, 10.0, 0.0)],
            vec![v(10.0, 0.0, -3.0), v(10.0, 10.0, -3.0)],
        ],
        &[],
    );
    let rim = BoundaryRim::new(&below, Boundary::Left, None).unwrap();
    let flat = flat_sheet(0.0);
    let m = match_rim(&flat, Boundary::Left, &rim, MatchOrder::G1, rows(2), &FINE).unwrap();
    assert!(m.after.angle < 1e-12);
    assert_eq!(m.folds, Some(true));
}

/// The refusals: rows below the order or past the most, a weight that is not positive, a sheet
/// that leaves square to its target's plane (at G0 it is taken: nothing is asked of its slope).
#[test]
fn what_cannot_be_matched_is_refused() {
    let refused = |r: Result<MatchedRim>| matches!(r, Err(crate::SolidError::InvalidInput { .. }));
    let target = arch(-0.04, 0.0);
    let rim = BoundaryRim::new(&target, Boundary::Right, None).unwrap();
    let flat = flat_sheet(0.0);
    let with = |s: &Surface, o, n| match_rim(s, Boundary::Left, &rim, o, rows(n), &FINE);
    assert!(refused(with(&flat, MatchOrder::G3, 3)));
    assert!(refused(with(&flat, MatchOrder::G0, MAX_ROWS + 1)));
    let net = flat
        .rows()
        .map(|r| r.iter().map(|q| CPoint::new(q.x, q.y, q.z, -1.0)).collect())
        .collect();
    let minus = Surface::new(net, 1, 1, knots(1, &[]), knots(1, &[])).unwrap();
    assert!(refused(with(&minus, MatchOrder::G0, 1)));
    let wall = sheet(
        &[
            vec![v(0.0, 0.0, 0.0), v(0.0, 10.0, 0.0)],
            vec![v(0.0, 0.0, 10.0), v(0.0, 10.0, 10.0)],
        ],
        &[],
    );
    assert!(refused(with(&wall, MatchOrder::G1, 2)));
    let m = with(&wall, MatchOrder::G0, 1).unwrap();
    assert!((m.after.angle - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
}
