//! A sheet's boundary matched to edges of a cylinder and of a plate: circles and lines on the
//! surfaces they come with, part of an edge, and a run that turns a corner.

use super::*;
use crate::kernel::KernelOptions;
use crate::math::Point3;
use crate::nurbs::crv_basic::Boundary;
use crate::nurbs::crv_match::SeamJumps;
use crate::nurbs::knots::Side;
use crate::nurbs::math::CPoint;
use crate::nurbs::srf_basic::Surface as NurbSurface;
use crate::nurbs::srf_match::{match_rim, MatchOrder, MatchRows, MatchedRim};
use crate::primitive::api_primitives::create_cylinder;
use crate::topology::Brep;

fn v(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

/// The sheet of straight lines from `from[j]` to `to[j]`, each side a Bezier curve.
fn lines(from: &[Vec3], to: &[Vec3]) -> NurbSurface {
    let q = from.len() - 1;
    let row = |r: &[Vec3]| r.iter().copied().map(CPoint::from_point).collect();
    let mut kv = vec![0.0; q + 1];
    kv.extend(vec![1.0; q + 1]);
    NurbSurface::new(vec![row(from), row(to)], 1, q, vec![0.0, 0.0, 1.0, 1.0], kv).unwrap()
}

/// The boundary `u = 0` of `s` as a curve.
fn left_edge(s: &NurbSurface) -> NurbCurve {
    NurbCurve::new(s.row(0).unwrap().to_vec(), s.q(), s.v_knots().to_vec()).unwrap()
}

/// The wall of a cylinder about the z axis and its circle at `z = 0`.
fn wall_and_circle<'a>(k: &Kernel, b: &'a Brep) -> (&'a Surface, &'a Curve, Extent1d) {
    let wall = b
        .face_list()
        .iter()
        .map(|&f| b.face(f).unwrap().surface.as_ref().unwrap())
        .find(|s| {
            let at = s.natural_uv_domain_with_nurb(k).unwrap().evaluate(0.3, 0.4);
            let n = crate::query::brep::evaluate_surface_normal(k, Some(s), at).unwrap();
            n.z.abs() < 1e-9 * n.length()
        })
        .unwrap();
    let (c, i) = b
        .edge_list()
        .iter()
        .map(|&e| b.edge(e).unwrap())
        .map(|e| (e.curve.as_ref().unwrap(), e.interval))
        .find(|(c, i)| {
            [0.0, 0.3, 0.6].iter().all(|f| {
                let p = c.evaluate(k, i.evaluate(*f), 0, false, false).unwrap()[0];
                p.z.abs() < 1e-9
            })
        })
        .unwrap();
    (wall, c, i)
}

const WITHIN: SeamJumps = SeamJumps {
    gap: 1e-6,
    angle: 1e-5,
    curvature: 1e-6,
    rate: 1e-6,
};

fn matched(s: &NurbSurface, rim: &EdgeRim<'_>, order: MatchOrder) -> MatchedRim {
    let how = MatchRows {
        rows: order.order() + 1,
        blend: 0.0,
    };
    match_rim(s, Boundary::Left, rim, order, how, &WITHIN).unwrap()
}

/// A sheet flaring out below the first quarter of a cylinder's rim, a millimetre off it, matched
/// at G2: its edge is on the circle (radius 10, `z = 0`), it leaves straight down (the wall's
/// tangent plane holds the axis), and along the axis a cylinder does not bend.
#[test]
fn a_sheet_meets_a_quarter_of_a_cylinders_rim() {
    let mut k = Kernel::new(&KernelOptions::default());
    let b = create_cylinder(&mut k, Point3::new(0.0, 0.0, 0.0), 10.0, 20.0).unwrap();
    let (wall, circle, i) = wall_and_circle(&k, &b);
    let ends = [i.min(), i.min() + 0.25 * (i.max() - i.min())];
    let at = |t: f64| circle.evaluate(&k, t, 0, false, false).unwrap()[0];
    let (p0, p1) = (at(ends[0]), at(ends[1]));
    // the corner of the square about the quarter circle, and the sheet's edge 1 mm below
    let corner = (p0 + p1) * 1.0;
    let near = [p0, corner, p1].map(|p| p - v(0.0, 0.0, 1.0));
    let far = near.map(|p| v(1.5 * p.x, 1.5 * p.y, -12.0));
    let sheet = lines(&near, &far);
    let piece = EdgePiece {
        curve: circle,
        ends,
        surface: wall,
        face_on_left: None,
    };
    let rim = EdgeRim::new(&k, vec![piece], &left_edge(&sheet), None).unwrap();
    assert_eq!(rim.part(), [0.0, 1.0]);
    let m = matched(&sheet, &rim, MatchOrder::G2);
    assert!(m.after.within(MatchOrder::G2, &WITHIN), "{:?}", m.after);
    assert_eq!(m.folds, None);
    for j in 0..=33 {
        let g = f64::from(j) / 33.0;
        let side = if j == 33 { Side::Right } else { Side::Left };
        let d = m
            .surface
            .derivs(0.0, g, Side::Left, side, false, 2, 1)
            .unwrap();
        let p = d[0][0];
        let r = (p.x * p.x + p.y * p.y).sqrt();
        assert!((r - 10.0).abs() < 2e-6 && p.z.abs() < 2e-6, "{g}: {p:?}");
        // square to the radius within the angle asked
        let out = v(p.x / r, p.y / r, 0.0);
        let slope = d[1][0].dot(out) / d[1][0].length();
        assert!(slope.abs() < 2e-5, "{g}: {slope}");
        assert!(d[1][0].z < 0.0);
    }
    // run the other way, and only the half of it nearest a shorter sheet
    let back = EdgePiece {
        ends: [ends[1], ends[0]],
        ..piece
    };
    let turned = EdgeRim::new(&k, vec![back], &left_edge(&sheet), None).unwrap();
    assert_eq!(turned.part(), [1.0, 0.0]);
}

/// The part of a long straight edge beside a short boundary: a sheet from `y = 2` to `y = 5`
/// beside an edge from 0 to 20 takes the shares 0.1 to 0.25 of it, and lands there; on two pieces
/// of 8 and 12 the same shares of the whole run.
#[test]
fn a_boundary_takes_the_part_of_a_longer_edge_beside_it() {
    let k = Kernel::new(&KernelOptions::default());
    let plate = Surface::from(
        crate::nurbs::b_spline_surface::BSplineSurface::from_gw_nurb(&lines(
            &[v(0.0, 0.0, 0.0), v(0.0, 20.0, 0.0)],
            &[v(-9.0, 0.0, 0.0), v(-9.0, 20.0, 0.0)],
        )),
    );
    let straight = |a: f64, b: f64| {
        let points = [a, b].map(|y| CPoint::from_point(v(0.0, y, 0.0))).to_vec();
        let c = NurbCurve::new(points, 1, vec![0.0, 0.0, 1.0, 1.0]).unwrap();
        Curve::from(BSplineCurve::from_gw_nurb(3, &c))
    };
    let sheet = lines(
        &[v(1.0, 2.0, 0.5), v(1.0, 5.0, 0.5)],
        &[v(9.0, 2.0, 0.5), v(9.0, 5.0, 0.5)],
    );
    let (whole, first, second) = (straight(0.0, 20.0), straight(0.0, 8.0), straight(8.0, 20.0));
    let piece = |curve| EdgePiece {
        curve,
        ends: [0.0, 1.0],
        surface: &plate,
        // the plate is at x < 0, on the left of +y seen from S_u x S_v = -x cross +y = -z: the
        // right seen from above, so not on the left from below
        face_on_left: Some(false),
    };
    for pieces in [vec![piece(&whole)], vec![piece(&first), piece(&second)]] {
        let rim = EdgeRim::new(&k, pieces, &left_edge(&sheet), None)
            .unwrap()
            .beside()
            .unwrap();
        let [a, b] = rim.part();
        assert!((a - 0.1).abs() < 1e-9 && (b - 0.25).abs() < 1e-9, "{a} {b}");
        let m = matched(&sheet, &rim, MatchOrder::G1);
        assert!(m.after.within(MatchOrder::G1, &WITHIN), "{:?}", m.after);
        assert_eq!(m.folds, Some(false));
        for (j, y) in [(0, 2.0), (1, 5.0)] {
            let p = m.surface.cpt(0, j).unwrap().to_euclid();
            assert!((p - v(0.0, y, 0.0)).length() < 1e-7, "{p:?}");
        }
        assert_eq!(m.surface.m(), 1);
    }
}

/// The refusals: no edges, a run that closes, a part of no length.
#[test]
fn runs_that_cannot_be_matched_are_refused() {
    let mut k = Kernel::new(&KernelOptions::default());
    let b = create_cylinder(&mut k, Point3::new(0.0, 0.0, 0.0), 10.0, 20.0).unwrap();
    let (wall, circle, i) = wall_and_circle(&k, &b);
    let sheet = lines(
        &[v(10.0, 0.0, 0.0), v(0.0, 10.0, 0.0)],
        &[v(20.0, 0.0, 0.0), v(0.0, 20.0, 0.0)],
    );
    let edge = left_edge(&sheet);
    let part = |a: f64, b: f64| EdgePiece {
        curve: circle,
        ends: [
            i.min() + a * (i.max() - i.min()),
            i.min() + b * (i.max() - i.min()),
        ],
        surface: wall,
        face_on_left: None,
    };
    let refused = |r: Result<EdgeRim<'_>>| matches!(r, Err(SolidError::InvalidInput { .. }));
    assert!(refused(EdgeRim::new(&k, Vec::new(), &edge, None)));
    let round = || vec![part(0.0, 0.5), part(0.5, 1.0)];
    let whole = EdgeRim::new(&k, round(), &edge, None).unwrap();
    assert!(whole.at(0.5).is_err());
    let twice = Some([0.0, 1.5]);
    assert!(refused(EdgeRim::new(&k, round(), &edge, twice)));
    let half = Some([0.5, 0.5]);
    assert!(refused(EdgeRim::new(&k, vec![part(0.0, 0.5)], &edge, half)));
}

/// Round a whole circle of two edges, a boundary beside the quarter that passes the circle's
/// start takes that quarter, not the other three: the middle of it is the start.
#[test]
fn a_part_of_a_circle_may_pass_its_start() {
    let mut k = Kernel::new(&KernelOptions::default());
    let b = create_cylinder(&mut k, Point3::new(0.0, 0.0, 0.0), 10.0, 20.0).unwrap();
    let (wall, circle, i) = wall_and_circle(&k, &b);
    let t = |x: f64| i.min() + x * (i.max() - i.min());
    let at = |x: f64| circle.evaluate(&k, t(x), 0, false, false).unwrap()[0];
    // an eighth either side of the start: the tangents there meet at the square's corner
    let (p0, p1) = (at(0.875), at(0.125));
    let corner = p0 + p1;
    let sheet = lines(&[p0, corner, p1], &[p0 * 2.0, corner * 2.0, p1 * 2.0]);
    let piece = |a: f64, b: f64| EdgePiece {
        curve: circle,
        ends: [t(a), t(b)],
        surface: wall,
        face_on_left: None,
    };
    let round = vec![piece(0.0, 0.5), piece(0.5, 1.0)];
    let rim = EdgeRim::new(&k, round, &left_edge(&sheet), None)
        .unwrap()
        .beside()
        .unwrap();
    let [a, b] = rim.part();
    assert!((b - a - 0.25).abs() < 1e-6, "{a} {b}");
    assert!((rim.at(0.5).unwrap().point - at(0.0)).length() < 1e-5);
    assert!((rim.breaks()[0] - 0.5).abs() < 1e-6, "{:?}", rim.breaks());
}
