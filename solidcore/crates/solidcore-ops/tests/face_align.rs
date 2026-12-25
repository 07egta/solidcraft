//! A face's side matched to edges by its own control points: to a circle of a cylinder, across the
//! edge it shares with its neighbour in one body, on a box that stays a solid, two sides that both
//! move, and the refusals.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::float_arithmetic
)]

use solidcore_ops::continuity::ContinuityTolerances;
use solidcore_ops::stitch::sew;
use solidcore_ops::surface::ruled;
use solidcore_ops::surface_cvs::align::{
    match_face, match_faces, FaceSide, MatchAsk, RunEdge, SeamJumps, Span,
};
use solidcore_ops::surface_cvs::{face_net, MatchOrder, MatchRows};
use solidcore_ops::{make_box, make_cylinder, Body, Error};
use solidcore_record::brep::{Brep, Curve};

fn line(a: [f64; 3], b: [f64; 3]) -> Curve {
    Curve::Spline {
        knots: vec![0.0, 0.0, 1.0, 1.0],
        points: vec![a, b],
    }
}

/// The sheet of straight lines from the line `a` to the line `b`.
fn sheet(a: [[f64; 3]; 2], b: [[f64; 3]; 2]) -> Brep {
    ruled(&line(a[0], a[1]), &line(b[0], b[1]), false).unwrap()
}

/// The record edge of `r` through every one of `points`.
fn edge_through(r: &Brep, points: &[[f64; 3]]) -> usize {
    let (body, order) = Body::from_record(r, true).unwrap();
    (0..order.edges.len())
        .find(|&i| {
            points.iter().all(|p| {
                body.edge_closest_point(&order, i, *p)
                    .unwrap()
                    .is_some_and(|at| at.distance < 1e-7)
            })
        })
        .unwrap_or_else(|| panic!("no edge through {points:?}"))
}

/// The faces of edge `e`.
fn faces_of(r: &Brep, e: usize) -> Vec<usize> {
    r.edges[e].uses.iter().map(|u| u.face as usize).collect()
}

fn ask(order: MatchOrder) -> MatchAsk {
    MatchAsk {
        order,
        how: MatchRows {
            rows: order.order() + 1,
            blend: 0.0,
        },
        within: Some(SeamJumps {
            gap: 1e-6,
            angle: 1e-6,
            curvature: 1e-6,
            rate: 1e-6,
        }),
    }
}

/// The largest height of a control point of face `f` of `r` above `z`, or below it.
fn off_level(r: &Brep, f: usize, z: f64) -> f64 {
    let net = face_net(r, f).unwrap();
    net.points
        .iter()
        .map(|p| (p[2] - z).abs())
        .fold(0.0, f64::max)
}

/// A flared sheet beside a quarter of a cylinder's top rim, 1 above it: matched at G2 to the part
/// of the rim beside it (the cylinder's edge is the whole circle) and to the wall's tangent there.
/// Its edge is on the circle of radius 10 at `z = 20`, found on the result as an edge near points
/// of the circle.
#[test]
fn a_sheet_takes_the_part_of_a_cylinders_rim_beside_it() {
    let cylinder = make_cylinder([0.0, 0.0, 0.0], 10.0, 20.0).unwrap();
    let target = cylinder.to_record().unwrap().0;
    let arc = |r: f64, z: f64| Curve::Spline {
        knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        points: vec![[r, 0.0, z], [r, r, z], [0.0, r, z]],
    };
    let own = ruled(&arc(10.0, 21.0), &arc(16.0, 30.0), false).unwrap();
    let edge = edge_through(&own, &[[10.0, 0.0, 21.0], [0.0, 10.0, 21.0]]);
    let rim = edge_through(&target, &[[10.0, 0.0, 20.0], [0.0, -10.0, 20.0]]);
    // the wall: the rim's face that is also a face of the bottom circle
    let bottom = edge_through(&target, &[[10.0, 0.0, 0.0], [0.0, -10.0, 0.0]]);
    let wall = *faces_of(&target, rim)
        .iter()
        .find(|f| faces_of(&target, bottom).contains(f))
        .unwrap();
    let run = [RunEdge {
        edge: rim,
        face: wall,
        forward: true,
    }];
    let side = FaceSide {
        body: &own,
        face: 0,
        edge,
    };
    let (made, report) =
        match_face(side, &target, &run, Span::Beside, &ask(MatchOrder::G2)).unwrap();
    assert!(report.holds, "{report:?}");
    // 1 below, and the sheet's own arc bulges past the circle by up to 0.61 at its middle
    assert!(
        report.before.gap > 0.99 && report.before.gap < 1.3,
        "{report:?}"
    );
    assert_eq!(report.folds, Some(false));
    let s = std::f64::consts::FRAC_1_SQRT_2 * 10.0;
    let (body, order) = Body::from_record(&made, false).unwrap();
    for p in [
        [10.0, 0.0, 20.0],
        [s, s, 20.0],
        [6.0, 8.0, 20.0],
        [0.0, 10.0, 20.0],
    ] {
        let at = body.edge_closest_point(&order, edge, p).unwrap().unwrap();
        assert!(at.distance < 2e-6, "{p:?}: {at:?}");
    }
    // the whole circle has no two ends to pair with the sheet's
    assert!(matches!(
        match_face(side, &target, &run, Span::Whole, &ask(MatchOrder::G2)),
        Err(Error::Unsupported(_))
    ));
}

/// Two sheets of one body with a 20 degree crease at the edge they share. Matched at G1 across it
/// the rising one leaves level; at G2 as well (its neighbour is flat). The edge and the neighbour
/// stay as they were, bit for bit, and the body's own continuity report finds the seam G2.
#[test]
fn a_face_is_matched_to_its_neighbour_across_their_edge() {
    let (c, s) = (
        10.0 * 0.939_692_620_785_908_4,
        10.0 * 0.342_020_143_325_668_7,
    );
    let level = sheet(
        [[-10.0, 0.0, 0.0], [-10.0, 10.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
    );
    let rising = sheet(
        [[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        [[c, 0.0, s], [c, 10.0, s]],
    );
    let bodies = [&level, &rising].map(|r| Body::from_record(r, true).unwrap().0);
    let sewn = sew(&[&bodies[0], &bodies[1]], 1e-6).unwrap();
    let r = sewn.body.to_record().unwrap().0;
    let seam = edge_through(&r, &[[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]);
    let (up, flat) = match faces_of(&r, seam)[..] {
        [a, b] if off_level(&r, a, 0.0) > 1.0 => (a, b),
        [a, b] => (b, a),
        ref other => panic!("{other:?}"),
    };
    let side = FaceSide {
        body: &r,
        face: up,
        edge: seam,
    };
    let run = [RunEdge {
        edge: seam,
        face: flat,
        forward: true,
    }];
    let (made, report) = match_face(side, &r, &run, Span::Whole, &ask(MatchOrder::G2)).unwrap();
    assert!((report.before.angle.to_degrees() - 20.0).abs() < 1e-9);
    assert!(report.holds && report.folds == Some(false), "{report:?}");
    assert_eq!(made.edges[seam].curve, r.edges[seam].curve);
    assert_eq!(made.faces[flat].surface, r.faces[flat].surface);
    let (body, order) = Body::from_record(&made, false).unwrap();
    let tolerances = ContinuityTolerances {
        gap_mm: 1e-6,
        angle_rad: 1e-6,
        curvature_per_mm: 1e-6,
        curvature_change_per_mm2: 1e-6,
        curvature_change_rate_per_mm3: 1e-6,
    };
    let seams = body
        .continuity_report(&order, &[seam], 17, tolerances)
        .unwrap();
    let [measured] = seams.seams.as_slice() else {
        panic!("{seams:?}");
    };
    // both faces are straight along the seam and the level one flat, so every order holds up to
    // the one asked at least
    assert!(measured.order_at_stations >= Some(2), "{measured:?}");
    // the far edge is where it was
    edge_through(&made, &[[c, 0.0, s], [c, 10.0, s]]);
}

/// A 10 mm box's top matched at G1 to a sheet that comes up to its edge at `x = 0` on a slope of
/// 1 in 5: the top leaves the edge on that slope, its sides follow in their planes, and the box
/// is a closed solid still.
#[test]
fn a_boxs_top_takes_a_slope_and_the_box_stays_a_solid() {
    let r = make_box([0.0; 3], [10.0; 3])
        .unwrap()
        .to_record()
        .unwrap()
        .0;
    let ramp = sheet(
        [[-10.0, 0.0, 8.0], [-10.0, 10.0, 8.0]],
        [[0.0, 0.0, 10.0], [0.0, 10.0, 10.0]],
    );
    let ends = [[0.0, 0.0, 10.0], [0.0, 10.0, 10.0]];
    let (edge, onto) = (edge_through(&r, &ends), edge_through(&ramp, &ends));
    let top = *faces_of(&r, edge)
        .iter()
        .find(|&&f| {
            faces_of(
                &r,
                edge_through(&r, &[[10.0, 0.0, 10.0], [10.0, 10.0, 10.0]]),
            )
            .contains(&f)
        })
        .unwrap();
    let side = FaceSide {
        body: &r,
        face: top,
        edge,
    };
    let run = [RunEdge {
        edge: onto,
        face: 0,
        forward: true,
    }];
    let (made, report) = match_face(side, &ramp, &run, Span::Whole, &ask(MatchOrder::G1)).unwrap();
    assert!(report.holds, "{report:?}");
    let (body, _) = Body::from_record(&made, false).unwrap();
    body.check_solid_allowing_kinks().unwrap();
    // the net's control points beside the edge at x = 0 rise by a fifth of their x
    let net = face_net(&made, top).unwrap();
    let next = net
        .points
        .iter()
        .filter(|p| p[0] > 1e-9)
        .map(|p| p[0])
        .fold(f64::INFINITY, f64::min);
    let beside: Vec<_> = net
        .points
        .iter()
        .filter(|p| (p[0] - next).abs() < 1e-9)
        .collect();
    assert!(beside.len() >= 2);
    for p in beside {
        assert!((p[2] - 10.0 - 0.2 * p[0]).abs() < 1e-9, "{p:?}");
    }
}

/// Two level sheets a gap of 1 apart in height, both moved: their edges meet half way at G1, each
/// sheet's far edge where it was.
#[test]
fn two_sides_meet_half_way() {
    let low = sheet(
        [[-10.0, 0.0, 0.0], [-10.0, 10.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
    );
    let high = sheet(
        [[0.0, 0.0, 1.0], [0.0, 10.0, 1.0]],
        [[10.0, 0.0, 1.0], [10.0, 10.0, 1.0]],
    );
    let on = |r: &Brep, z: f64| edge_through(r, &[[0.0, 0.0, z], [0.0, 10.0, z]]);
    let (a, b) = (
        FaceSide {
            body: &high,
            face: 0,
            edge: on(&high, 1.0),
        },
        FaceSide {
            body: &low,
            face: 0,
            edge: on(&low, 0.0),
        },
    );
    let (up, down, [ra, rb]) = match_faces(a, b, &ask(MatchOrder::G1)).unwrap();
    let down = down.unwrap();
    assert!(ra.holds && rb.holds, "{ra:?} {rb:?}");
    assert!((ra.before.gap - 1.0).abs() < 1e-12);
    on(&up, 0.5);
    on(&down, 0.5);
    edge_through(&up, &[[10.0, 0.0, 1.0], [10.0, 10.0, 1.0]]);
    edge_through(&down, &[[-10.0, 0.0, 0.0], [-10.0, 10.0, 0.0]]);
}

/// The refusals: an edge that is not the face's, a cylinder's wall (closed round its rim), a run
/// whose edge is not of the face named.
#[test]
fn what_cannot_be_matched_is_refused() {
    let r = make_cylinder([0.0; 3], 10.0, 20.0)
        .unwrap()
        .to_record()
        .unwrap()
        .0;
    let flat = sheet(
        [[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        [[10.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
    );
    let onto = edge_through(&flat, &[[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]);
    let run = |face| {
        [RunEdge {
            edge: onto,
            face,
            forward: true,
        }]
    };
    let rim = edge_through(&r, &[[10.0, 0.0, 20.0], [0.0, -10.0, 20.0]]);
    let bottom = edge_through(&r, &[[10.0, 0.0, 0.0], [0.0, -10.0, 0.0]]);
    let wall = *faces_of(&r, rim)
        .iter()
        .find(|f| faces_of(&r, bottom).contains(f))
        .unwrap();
    let with = |body, face, edge, run: &[RunEdge]| {
        match_face(
            FaceSide { body, face, edge },
            &flat,
            run,
            Span::Whole,
            &ask(MatchOrder::G0),
        )
    };
    assert_eq!(
        with(&r, wall, rim, &run(0)).unwrap_err(),
        Error::Unsupported("a face closed along the edge")
    );
    assert_eq!(with(&flat, 0, 99, &run(0)).unwrap_err(), Error::Argument);
    assert_eq!(with(&flat, 0, onto, &run(7)).unwrap_err(), Error::Argument);
    assert_eq!(
        with(&flat, 0, onto, &[]).unwrap_err(),
        Error::Unsupported("no edges to match to")
    );
}
