//! `sketch.spline.rebuild`: a sketch curve made again as a clean control point spline, in the
//! curve's place or as a copy.

use solidcraft_geom::Vec2Geom;
use serde_json::Value;
use solidcraft_derive::json;
use solidcraft_geom::MeshGeom;
use solidcraft_sketch::{CurveKind, Sketch};

use crate::Session;

fn run(s: &mut Session, id: &str, p: Value) -> Value {
    match s.execute(id, &p) {
        Ok(v) => v,
        Err(e) => panic!("{id} {p}: {e}"),
    }
}

fn refused(s: &mut Session, p: Value) -> String {
    s.execute("sketch.spline.rebuild", &p).unwrap_err().to_string()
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
    r["curve"].as_str().or_else(|| r["created"]["curves"][0].as_str()).unwrap().to_owned()
}

fn position(sk: &Sketch, point: &str) -> [f64; 2] {
    let p = sk.point(sk.resolve_point(point).unwrap()).unwrap();
    [p.x, p.y]
}

fn near(a: [f64; 2], b: [f64; 2], tolerance: f64) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) <= tolerance
}

fn volume(s: &Session) -> f64 {
    let state = s.model.state();
    let [body] = &state.bodies[..] else { panic!("one body") };
    body.body.mesh(&solidcraft_kernel::MeshTolerance::chord(1e-3)).unwrap().measure().volume
}

/// A straight line of 9 mm as a cubic of four points: the points stand at thirds, for a cubic
/// Bézier at an even speed. Its ends stay the line's own points.
#[test]
fn a_line_becomes_a_cubic_with_its_points_at_thirds() {
    let mut s = new_sketch();
    let line = curve(&run(&mut s, "sketch.line", json!({"points": [[1, 2], [10, 2]]})));
    let r = run(&mut s, "sketch.spline.rebuild", json!({"curve": line, "points": 4}));
    assert_eq!(r["curve"], json!(line));
    assert_eq!(r["before"], json!({"degree": 1, "points": 2}));
    assert_eq!(r["after"], json!({"degree": 3, "points": 4}));
    assert!(r["bound"].as_f64().unwrap() < 1e-9, "{r}");
    let sk = sketch(&s);
    assert_eq!(sk.curves.len(), 1);
    let CurveKind::Spline { pts, control: true, degree: 3, periodic: false, .. } = &sk.curves[0].kind else { panic!("{:?}", sk.curves[0]) };
    for (i, p) in pts.iter().enumerate() {
        let at = sk.point(*p).unwrap();
        assert!(near([at.x, at.y], [1.0 + 3.0 * i as f64, 2.0], 1e-9), "point {i}: {at:?}");
    }
}

/// A circle of 10 mm within 0.01 mm becomes a closed spline: every point of it is within the
/// certified bound of the circle, and the extruded volume is the cylinder's within the ring that
/// bound allows (2πr·bound·height).
#[test]
fn a_circle_becomes_a_closed_spline_that_extrudes() {
    let mut s = new_sketch();
    let circle = curve(&run(&mut s, "sketch.circle.center_diameter", json!({"center": [5, 5], "diameter": 20})));
    let r = run(&mut s, "sketch.spline.rebuild", json!({"curve": circle, "tolerance": 0.01}));
    assert_eq!((&r["closed"], &r["before"]), (&json!(true), &Value::Null), "{r}");
    let bound = r["bound"].as_f64().unwrap();
    assert!(bound > 0.0 && bound <= 0.01, "{r}");
    let sk = sketch(&s);
    assert!(matches!(&sk.curves[..], [c] if matches!(c.kind, CurveKind::Spline { control: true, periodic: true, .. })), "{:?}", sk.curves);
    for p in sk.polyline(0) {
        let off = ((p.x - 5.0).hypot(p.y - 5.0) - 10.0).abs();
        assert!(off <= bound + 1e-9, "{off} past {bound}");
    }
    run(&mut s, "sketch.finish", json!({}));
    run(&mut s, "solid.extrude", json!({"distance": 3}));
    let cylinder = std::f64::consts::PI * 100.0 * 3.0;
    assert!((volume(&s) - cylinder).abs() < std::f64::consts::TAU * 10.0 * 0.013 * 3.0, "{}", volume(&s));
}

/// The rounded end of a slot-like outline, an arc between two lines tangent to it: rebuilt it
/// still joins them at the same points and still extrudes. The tangencies stay and hold, the
/// radius goes, named in the reply.
#[test]
fn an_arc_in_an_outline_stays_joined_and_tangent() {
    let mut s = new_sketch();
    run(&mut s, "sketch.line", json!({"points": [[0, 5], [0, -5], [20, -5]]}));
    let arc = curve(&run(&mut s, "sketch.arc.center_point", json!({"center": [20, 0], "start": [20, -5], "end": [20, 5]})));
    let top = curve(&run(&mut s, "sketch.line", json!({"points": [[20, 5], [0, 5]]})));
    let radius = run(&mut s, "sketch.dimension", json!({"entities": [arc], "value": 5}))["created"]["dimensions"][0].clone();
    run(&mut s, "sketch.constraint.tangent", json!({"entities": [arc, top]}));
    let before = sketch(&s);
    let ends = [position(&before, &format!("{arc}.start")), position(&before, &format!("{arc}.end"))];
    let tangencies = |sk: &Sketch| sk.constraints.iter().filter(|c| c.kind.name() == "Tangent").count();
    let r = run(&mut s, "sketch.spline.rebuild", json!({"curve": arc, "tolerance": 0.001}));
    assert_eq!(r["directions_kept"], json!([true, true]));
    assert_eq!(r["sketch"]["solved"], true, "{r}");
    assert!(r["constraints_removed"].as_array().unwrap().contains(&radius), "{radius}: {r}");
    let sk = sketch(&s);
    assert_eq!(tangencies(&sk), tangencies(&before));
    for (name, at) in ["start", "end"].iter().zip(ends) {
        assert!(near(position(&sk, &format!("{arc}.{name}")), at, 1e-3), "{name}");
    }
    run(&mut s, "sketch.finish", json!({}));
    run(&mut s, "solid.extrude", json!({"distance": 2}));
    // the rectangle 20 by 10 and half the circle, within the arc's length times the tolerance
    let whole = (200.0 + std::f64::consts::PI * 12.5) * 2.0;
    assert!((volume(&s) - whole).abs() < std::f64::consts::PI * 5.0 * 0.004 * 2.0, "{} for {whole}", volume(&s));
}

/// A fit point spline through many points comes down to the control points asked for, and stays
/// within the bound: the rebuilt curve measured back against a copy of the first one.
#[test]
fn a_spline_of_many_points_comes_down_to_the_count_asked_for() {
    let mut s = new_sketch();
    let points: Vec<[f64; 2]> = (0..30).map(|i| [f64::from(i), if i % 2 == 0 { 0.0 } else { 0.02 }]).collect();
    let spline = curve(&run(&mut s, "sketch.spline.fit_point", json!({"points": points})));
    let before = sketch(&s);
    let r = run(&mut s, "sketch.spline.rebuild", json!({"curve": spline, "points": 6, "degree": 5}));
    assert_eq!(r["after"], json!({"degree": 5, "points": 6}));
    let bound = r["bound"].as_f64().unwrap();
    // It smooths the ripple of 0.02 mm away, so it is off by about half of that and not far more.
    assert!((0.005..0.03).contains(&bound), "{r}");
    let sk = sketch(&s);
    assert_eq!((sk.curves.len(), sk.points.len()), (1, 7), "the origin and six points: {:?}", sk.points);
    let old = before.polyline(0);
    for p in sk.polyline(0) {
        let off = old.windows(2).map(|w| {
            let (d, v) = (w[1] - w[0], p - w[0]);
            let t = (v.dot(d) / d.dot(d)).clamp(0.0, 1.0);
            p.dist(w[0] + d * t)
        });
        assert!(off.fold(f64::INFINITY, f64::min) <= bound + 1e-4);
    }
}

/// A copy leaves the curve and all its constraints, and stands beside it on points of its own.
/// A patterned curve is refused in place, with the way out, and copied.
#[test]
fn a_copy_leaves_the_curve_and_takes_one_a_pattern_holds() {
    let mut s = new_sketch();
    let arc = curve(&run(&mut s, "sketch.arc.center_point", json!({"center": [20, 0], "start": [25, 0], "end": [20, 5]})));
    run(&mut s, "sketch.pattern.rectangular", json!({"entities": [arc], "dir": [1, 0], "count": 2, "spacing": 30}));
    let before = sketch(&s);
    let why = refused(&mut s, json!({"curve": arc}));
    assert!(why.contains("pattern") && why.contains("copy"), "{why}");
    assert_eq!(sketch(&s).curves.len(), before.curves.len());
    let r = run(&mut s, "sketch.spline.rebuild", json!({"curve": arc, "copy": true}));
    assert_ne!(r["curve"], json!(arc));
    assert_eq!(r["constraints_removed"], json!([]));
    let sk = sketch(&s);
    assert_eq!(sk.curves.len(), before.curves.len() + 1);
    assert_eq!(sk.constraints.len(), before.constraints.len());
    assert!(near(position(&sk, &format!("{}.start", curve(&r))), [25.0, 0.0], 1e-9));
}

/// An arc drawn clockwise is a spline that starts where the arc was drawn from.
#[test]
fn a_clockwise_arc_keeps_its_drawn_start() {
    let mut s = new_sketch();
    let arc = curve(&run(&mut s, "sketch.arc.center_point", json!({"center": [0, 0], "start": [10, 0], "sweep": -90})));
    run(&mut s, "sketch.spline.rebuild", json!({"curve": arc, "tolerance": 0.001}));
    let sk = sketch(&s);
    assert!(near(position(&sk, &format!("{arc}.start")), [10.0, 0.0], 1e-6));
    assert!(near(position(&sk, &format!("{arc}.end")), [0.0, -10.0], 1e-6));
    let middle = sk.polyline(0);
    assert!(middle.iter().all(|p| (p.x.hypot(p.y) - 10.0).abs() < 0.0011), "it runs the short way round");
}

/// What the command cannot take it refuses by name and changes nothing.
#[test]
fn bad_asks_are_refused_and_change_nothing() {
    let mut s = new_sketch();
    let line = curve(&run(&mut s, "sketch.line", json!({"points": [[0, 0], [10, 0]]})));
    let before = sketch(&s);
    for (p, part) in [
        (json!({"curve": line, "points": 8, "tolerance": 0.1}), "not both"),
        (json!({"curve": line, "points": 3}), "at least 4"),
        (json!({"curve": line, "degree": 10}), "degree"),
        (json!({"curve": line, "tolerance": 0}), "tolerance"),
        (json!({"curve": line, "tolerance": -1.0}), "tolerance"),
        (json!({"curve": "nothing"}), "nothing"),
        (json!({}), "curve"),
    ] {
        let why = refused(&mut s, p.clone());
        assert!(why.contains(part), "{p}: {why}");
    }
    assert_eq!(sketch(&s).curves.len(), before.curves.len());
    assert_eq!(sketch(&s).points.len(), before.points.len());
}
