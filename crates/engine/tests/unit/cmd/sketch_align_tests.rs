//! `sketch.spline.align`: an end of a sketch curve made to meet another curve at G0 to G3.

use serde_json::Value;
use solidcraft_derive::json;
use solidcraft_sketch::{CurveKind, Sketch};

use crate::Session;

const ALIGN: &str = "sketch.spline.align";

fn run(s: &mut Session, id: &str, p: Value) -> Value {
    match s.execute(id, &p) {
        Ok(v) => v,
        Err(e) => panic!("{id} {p}: {e}"),
    }
}

fn refused(s: &mut Session, p: Value) -> String {
    s.execute(ALIGN, &p).unwrap_err().to_string()
}

fn new_sketch() -> Session {
    let mut s = crate::session();
    run(&mut s, "sketch.create", json!({"plane": "XY"}));
    s
}

fn sketch(s: &Session) -> Sketch {
    s.model.state().sketch(s.active_sketch.unwrap()).unwrap().sketch.clone()
}

fn curve(r: &Value) -> String {
    r["curve"].as_str().or_else(|| r["curves"][0].as_str()).or_else(|| r["created"]["curves"][0].as_str()).unwrap().to_owned()
}

fn line(s: &mut Session, a: [f64; 2], b: [f64; 2]) -> String {
    curve(&run(s, "sketch.line", json!({"points": [a, b]})))
}

/// The control points of spline `id`, and its degree.
fn control(sk: &Sketch, id: &str) -> (Vec<[f64; 2]>, u8) {
    match &sk.curves[sk.curve_index(id).unwrap()].kind {
        CurveKind::Spline { pts, control: true, degree, .. } => (pts.iter().map(|p| sk.point(*p).unwrap()).map(|p| [p.x, p.y]).collect(), *degree),
        other => panic!("{other:?}"),
    }
}

fn near(a: [f64; 2], b: [f64; 2], tolerance: f64) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) <= tolerance
}

fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("{v}"))
}

/// A line from (12, 5) to (20, 10) onto the end of the line from (0, 0) to (10, 0), at g2. Before:
/// √(2² + 5²) apart and atan(5/8) apart in direction, both straight. After: it starts at (10, 0)
/// along +X with no curvature, so its second and third control points lie on the X axis too. Its
/// far end keeps its place and its slope of 5/8.
#[test]
fn a_line_meets_the_end_of_another_with_its_curvature() {
    let mut s = new_sketch();
    let target = line(&mut s, [0.0, 0.0], [10.0, 0.0]);
    let moved = line(&mut s, [12.0, 5.0], [20.0, 10.0]);
    let r = run(&mut s, ALIGN, json!({"curve": moved, "target": target}));
    assert_eq!((&r["curve"], &r["end"], &r["at"]), (&json!(moved), &json!("start"), &json!([10.0, 0.0])), "{r}");
    assert!((number(&r["before"]["gap_mm"]) - 29.0_f64.sqrt()).abs() < 1e-9, "{r}");
    assert!((number(&r["before"]["angle_deg"]) - 5.0_f64.atan2(8.0).to_degrees()).abs() < 1e-9, "{r}");
    assert!(number(&r["before"]["curvature_per_mm"]).abs() < 1e-9, "{r}");
    for (key, most) in [("gap_mm", 1e-9), ("angle_deg", 1e-6), ("curvature_per_mm", 1e-8)] {
        assert!(number(&r["after"][key]) < most, "{key}: {r}");
    }
    let sk = sketch(&s);
    assert_eq!(sk.curves.len(), 2);
    let (points, _) = control(&sk, &moved);
    assert!(near(points[0], [10.0, 0.0], 1e-9), "{points:?}");
    assert!(points[1][0] > 10.0 && points[1][1].abs() < 1e-7 && points[2][1].abs() < 1e-7, "{points:?}");
    let [.., before_last, last] = points[..] else { panic!() };
    assert!(near(last, [20.0, 10.0], 1e-9), "{points:?}");
    let slope = (last[1] - before_last[1]) / (last[0] - before_last[0]);
    assert!((slope - 0.625).abs() < 1e-7, "{points:?}");
    // The two share the line's end point now, and one undo gives the line back.
    let (shared, joined) = (sk.resolve_point(&format!("{target}.end")), r["joined"].as_str().unwrap());
    assert_eq!(sk.resolve_point(&format!("{moved}.start")), shared);
    assert_eq!(sk.resolve_point(joined), shared);
    run(&mut s, "edit.undo", json!({}));
    assert!(matches!(sketch(&s).curves[1].kind, CurveKind::Line { .. }));
}

/// Each order asked for holds, and only the ones asked for: g0 leaves the direction, g1 the
/// curvature. The target is an arc of radius 10, so a straight curve is 0.1/mm off its curvature
/// until g2 asks for it; an arc's curvature does not change along it, so g3 asks for no change.
#[test]
fn each_order_holds_on_an_arc() {
    for (order, gap, angle, curvature, change) in
        [("g0", true, false, false, false), ("g1", true, true, false, false), ("g2", true, true, true, false), ("g3", true, true, true, true)]
    {
        let mut s = new_sketch();
        // A quarter from (10, 0) to (0, 10) about the origin, ending along -X.
        let target = curve(&run(&mut s, "sketch.arc.center_point", json!({"center": [0, 0], "start": [10, 0], "end": [0, 10]})));
        let moved = line(&mut s, [-3.0, 14.0], [-20.0, 30.0]);
        let r = run(&mut s, ALIGN, json!({"curve": moved, "end": "start", "target": target, "at": "end", "order": order}));
        assert!((number(&r["before"]["curvature_per_mm"]) - 0.1).abs() < 1e-9, "{order}: {r}");
        let after = &r["after"];
        for (key, asked, most) in
            [("gap_mm", gap, 1e-9), ("angle_deg", angle, 1e-6), ("curvature_per_mm", curvature, 1e-8), ("curvature_change_per_mm2", change, 1e-8)]
        {
            if asked {
                assert!(number(&after[key]) < most, "{order} {key}: {r}");
            }
        }
        if order == "g0" {
            assert!(number(&after["angle_deg"]) > 1.0, "{r}");
        }
        let (points, _) = control(&sketch(&s), &moved);
        assert!(near(points[0], [0.0, 10.0], 1e-9), "{points:?}");
    }
}

/// On a circle, which has no ends, the curve meets the point nearest the end that moves: (20, 0)
/// is nearest (10, 0). The curve heads away along +X, so either way round the circle is as near
/// its direction; `along` a circle is counter-clockwise, +Y there, and `against` it is -Y.
#[test]
fn a_curve_meets_a_circle_at_its_nearest_point_either_way_round() {
    for (leave, sign) in [("along", 1.0), ("against", -1.0)] {
        let mut s = new_sketch();
        let circle = curve(&run(&mut s, "sketch.circle.center_diameter", json!({"center": [0, 0], "diameter": 20})));
        let moved = line(&mut s, [20.0, 0.0], [40.0, 0.0]);
        let r = run(&mut s, ALIGN, json!({"curve": moved, "target": circle, "leave": leave, "order": "g1"}));
        assert!(r["joined"].is_null(), "{r}");
        assert!((number(&r["before"]["gap_mm"]) - 10.0).abs() < 1e-9, "{r}");
        let (points, _) = control(&sketch(&s), &moved);
        assert!(near(points[0], [10.0, 0.0], 1e-9), "{points:?}");
        assert!((points[1][0] - 10.0).abs() < 1e-7 && points[1][1] * sign > 0.0, "{leave}: {points:?}");
    }
}

/// The ends of an arc drawn clockwise are named as it was drawn. From (0, 10) over the top to
/// (10, 0), its end at (10, 0) runs down; moved onto a line's start at (12, -4), its start stays.
#[test]
fn an_arc_drawn_clockwise_keeps_its_start() {
    let mut s = new_sketch();
    let arc = curve(&run(&mut s, "sketch.arc.three_point", json!({"start": [0, 10], "through": [50.0_f64.sqrt(), 50.0_f64.sqrt()], "end": [10, 0]})));
    let target = line(&mut s, [12.0, -4.0], [12.0, -20.0]);
    let r = run(&mut s, ALIGN, json!({"curve": arc, "end": "end", "target": target, "at": "start"}));
    assert_eq!(r["end"], json!("end"), "{r}");
    let sk = sketch(&s);
    let at = |name: &str| sk.point(sk.resolve_point(&format!("{arc}.{name}")).unwrap()).map(|p| [p.x, p.y]).unwrap();
    assert!(near(at("start"), [0.0, 10.0], 1e-9) && near(at("end"), [12.0, -4.0], 1e-9), "{:?} {:?}", at("start"), at("end"));
    // It leaves the line's start back past it, upwards, as the line run on that way would.
    let (points, _) = control(&sk, &arc);
    let [.., before_last, last] = points[..] else { panic!() };
    assert!((before_last[0] - last[0]).abs() < 1e-7 && before_last[1] > last[1], "{points:?}");
}

/// A curve that leaves the line it was tangent to leaves the Tangent constraint behind, so the
/// line stays where it is and the seam it now has stays as it was made.
#[test]
fn the_tangency_to_a_curve_it_has_left_goes() {
    let mut s = new_sketch();
    let first = line(&mut s, [0.0, 0.0], [10.0, 0.0]);
    let spline =
        curve(&run(&mut s, "sketch.spline.control_point", json!({"points": [format!("{first}.end"), [15, 0], [20, 5], [25, 10], [30, 10]]})));
    let tangent = run(&mut s, "sketch.constraint.tangent", json!({"a": first, "b": spline}));
    let other = line(&mut s, [0.0, -20.0], [8.0, -20.0]);
    let r = run(&mut s, ALIGN, json!({"curve": spline, "end": "start", "target": other, "at": "end", "order": "g1"}));
    assert_eq!(r["constraints_removed"].as_array().map(Vec::len), Some(1), "{tangent} {r}");
    let sk = sketch(&s);
    let (points, _) = control(&sk, &spline);
    assert!(near(points[0], [8.0, -20.0], 1e-7) && (points[1][1] + 20.0).abs() < 1e-6, "{points:?}");
    let end = sk.point(sk.resolve_point(&format!("{first}.end")).unwrap()).unwrap();
    assert!(near([end.x, end.y], [10.0, 0.0], 1e-9), "{end:?}");
}

/// What it refuses, each time leaving the design as it was.
#[test]
fn what_it_refuses() {
    let mut s = new_sketch();
    let a = line(&mut s, [0.0, 0.0], [10.0, 0.0]);
    let b = line(&mut s, [12.0, 5.0], [20.0, 10.0]);
    let circle = curve(&run(&mut s, "sketch.circle.center_diameter", json!({"center": [50, 0], "diameter": 20})));
    let before = s.doc.to_json();
    for (params, why) in [
        (json!({"curve": circle, "target": a}), "is closed: it has no end to move"),
        (json!({"curve": a, "target": circle, "at": "end"}), "give `at` as a point"),
        (json!({"curve": "nothing", "target": a}), "unknown curve `nothing`"),
        (json!({"curve": a, "target": "nothing"}), "unknown curve `nothing`"),
        (json!({"curve": a, "target": b, "order": "g4"}), "`order` must be g0, g1, g2 or g3"),
        (json!({"curve": a, "target": b, "end": "middle"}), "`end` must be start, end or a point [x, y]"),
        (json!({"curve": a, "target": b, "leave": "back"}), "`leave` must be onward, along or against"),
        (json!({"curve": a, "target": b, "points": 0}), "`points` must be a whole number from 1 to 500"),
        (json!({"curve": a, "target": b, "order": "g2", "points": 2}), ""),
    ] {
        let said = refused(&mut s, params.clone());
        assert!(said.contains(why), "{params}: {said}");
        assert_eq!(s.doc.to_json(), before, "{params}");
    }
}
