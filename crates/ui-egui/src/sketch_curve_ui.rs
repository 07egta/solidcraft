//! The windows of the two commands that make a sketch curve again: Rebuild Curve
//! (`sketch.spline.rebuild`), a clean spline in the curve's place, and Align Curve
//! (`sketch.spline.align`), an end of a curve moved to meet another. Both are sketch modify
//! windows ([`crate::sketch_modify_ui`]) and show what the preview's command reports: how far a
//! rebuilt curve is from the old one at most, and how two aligned curves met before and meet after.
//! They compute nothing of their own.

use serde_json::{Value, json};
use solidcraft_engine::doc::Document;
use solidcraft_engine::doc::expr::Kind as ValueKind;
use solidcraft_engine::kernel::Continuity;
use solidcraft_engine::schema::sketch_rebuild::{MAX_DEGREE, MAX_POINTS, TOLERANCES};

use crate::dialogs::tool_body::{ToolBody, render};
use crate::selection::{CURVES, SelInput};
use crate::tool_form::{Content, Field, Numeric, Report};

pub const REBUILD: &str = "sketch.spline.rebuild";
pub const ALIGN: &str = "sketch.spline.align";

/// How a rebuild is asked for (labels), in the order of its Method row.
const METHODS: [&str; 2] = ["Tolerance", "ui.rebuild_curve.points"];
const BY_POINTS: usize = 1;

/// The end of the curve that moves (labels, and `end`; none: the command's own choice).
const ENDS: [(&str, Option<&str>); 3] =
    [("ui.align_curve.nearest_end", None), ("ui.align_curve.start", Some("start")), ("ui.align_curve.end", Some("end"))];
/// The place on the target (labels, and `at`).
const PLACES: [(&str, Option<&str>); 4] = [
    ("ui.align_curve.nearest_end", None),
    ("ui.align_curve.start", Some("start")),
    ("ui.align_curve.end", Some("end")),
    ("ui.align_curve.nearest_place", Some("nearest")),
];
/// The way the curve leaves the target (labels, and `leave`).
const WAYS: [(&str, Option<&str>); 3] =
    [("ui.align_curve.onward", None), ("ui.align_curve.along", Some("along")), ("ui.align_curve.against", Some("against"))];

/// Rebuild Curve's values.
#[derive(Clone, Debug, PartialEq)]
pub struct RebuildCurve {
    pub degree: u32,
    /// An index into [`METHODS`].
    pub method: usize,
    /// How far the new curve may be from the old one, as typed.
    pub tolerance: String,
    pub points: u32,
    pub keep_directions: bool,
    pub copy: bool,
}

impl Default for RebuildCurve {
    /// The command's own defaults.
    fn default() -> Self {
        Self { degree: 3, method: 0, tolerance: "0.01 mm".into(), points: 6, keep_directions: true, copy: false }
    }
}

/// Align Curve's values.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignCurve {
    pub order: Continuity,
    /// An index into [`ENDS`].
    pub end: usize,
    /// An index into [`PLACES`].
    pub at: usize,
    /// An index into [`WAYS`].
    pub leave: usize,
}

impl Default for AlignCurve {
    fn default() -> Self {
        Self { order: Continuity::G2, end: 0, at: 0, leave: 0 }
    }
}

pub fn rebuild_inputs() -> Vec<SelInput> {
    vec![SelInput::new("Curve", CURVES, false).tip("ui.rebuild_curve.curve_tip")]
}

pub fn align_inputs() -> Vec<SelInput> {
    vec![
        SelInput::new("ui.align_curve.curve", CURVES, false).tip("ui.align_curve.curve_tip"),
        SelInput::new("ui.align_curve.target", CURVES, false).tip("ui.align_curve.target_tip"),
    ]
}

fn labels<const N: usize>(choices: [(&'static str, Option<&str>); N]) -> [&'static str; N] {
    choices.map(|(label, _)| label)
}

fn limit(most: u64) -> u32 {
    u32::try_from(most).unwrap_or(u32::MAX)
}

/// A line of the window's report, under its rows.
fn report_line(host: &mut impl ToolBody, id: &str, line: String) {
    render(host, [Field::content(id, Content::Report(&[Report::line(id, line)]))]);
}

/// Rebuild Curve's rows. True when Enter was pressed in a field.
pub fn rebuild_rows(host: &mut impl ToolBody, o: &mut RebuildCurve, doc: &Document, report: Option<&Value>) -> bool {
    let most = limit(MAX_DEGREE);
    let mut enter = render(
        host,
        [
            Field::numeric("rebuild_curve_degree", Numeric::Unsigned("Degree", &mut o.degree, 1..=most, 1.0, ""))
                .with_help(tr!("ui.rebuild_curve.degree_tip")),
            Field::choice("rebuild_curve_method", "ui.rebuild_curve.method", &mut o.method, &METHODS).with_help(tr!("ui.rebuild_curve.method_tip")),
        ],
    );
    if o.method == BY_POINTS {
        let least = o.degree.saturating_add(1);
        o.points = o.points.max(least);
        let points = Numeric::Unsigned("ui.rebuild_curve.points", &mut o.points, least..=limit(MAX_POINTS), 1.0, "");
        enter |= render(host, [Field::numeric("rebuild_curve_points", points)]);
    } else {
        enter |= render(host, [Field::expr("tolerance", "Tolerance", &mut o.tolerance, "").with_help(tr!("ui.rebuild_curve.tolerance_tip"))]);
    }
    render(
        host,
        [
            Field::toggle("rebuild_curve_directions", "ui.rebuild_curve.keep_directions", &mut o.keep_directions)
                .with_help(tr!("ui.rebuild_curve.keep_directions_tip")),
            Field::toggle("rebuild_curve_copy", "ui.rebuild_curve.copy", &mut o.copy).with_help(tr!("ui.rebuild_curve.copy_tip")),
        ],
    );
    if let Some(line) = report.and_then(|r| rebuilt_line(doc, r)) {
        report_line(host, "rebuild_curve_result", line);
    }
    enter
}

/// Align Curve's rows.
pub fn align_rows(host: &mut impl ToolBody, o: &mut AlignCurve, doc: &Document, report: Option<&Value>) -> bool {
    let orders = [Continuity::G0, Continuity::G1, Continuity::G2, Continuity::G3];
    crate::dialogs_surface::continuity_row(host, "Continuity", "align_curve_order", &mut o.order, &orders);
    render(
        host,
        [
            Field::choice("align_curve_end", "ui.align_curve.moving_end", &mut o.end, &labels(ENDS)).with_help(tr!("ui.align_curve.moving_end_tip")),
            Field::choice("align_curve_at", "ui.align_curve.meets_at", &mut o.at, &labels(PLACES)).with_help(tr!("ui.align_curve.meets_at_tip")),
        ],
    );
    // By position alone the two have no direction to agree on.
    if o.order > Continuity::G0 {
        let ways = labels(WAYS);
        render(host, [Field::choice("align_curve_leave", "ui.align_curve.leaves", &mut o.leave, &ways).with_help(tr!("ui.align_curve.leaves_tip"))]);
    }
    if let Some([before, after]) = report.and_then(|r| aligned_lines(doc, r)) {
        let lines = [Report::line("align_curve_before", before), Report::line("align_curve_after", after)];
        render(host, [Field::content("align_curve_result", Content::Report(&lines))]);
    }
    false
}

/// A length in the design's unit, rounded up to a nanometre: what it says is never less than the
/// kernel's number.
fn shown(doc: &Document, mm: f64) -> String {
    crate::length_input::shown(doc, (mm * 1e6).ceil() / 1e6)
}

/// "7 control points, degree 3, at most 0.008 mm from the old curve".
fn rebuilt_line(doc: &Document, reply: &Value) -> Option<String> {
    let after = reply.get("after")?;
    let (points, degree) = (after.get("points")?.as_u64()?.to_string(), after.get("degree")?.as_u64()?.to_string());
    let bound = shown(doc, reply.get("bound")?.as_f64()?);
    Some(tr!("ui.rebuild_curve.result", points = &points, degree = &degree, bound = &bound))
}

/// How the curves met before and how they meet after: the gap, the angle and the difference of
/// their curvatures.
fn aligned_lines(doc: &Document, reply: &Value) -> Option<[String; 2]> {
    let seam = |key: &str| {
        let seam = reply.get(key)?;
        let angle = format!("{:.3}", seam.get("angle_deg")?.as_f64()?);
        let curvature = seam.get("curvature_per_mm")?.as_f64().map_or_else(|| "–".into(), |k| format!("{k:.4}"));
        Some((shown(doc, seam.get("gap_mm")?.as_f64()?), angle, curvature))
    };
    let ((gap, angle, curvature), (gap2, angle2, curvature2)) = (seam("before")?, seam("after")?);
    Some([
        tr!("ui.align_curve.before", gap = &gap, angle = &angle, curvature = &curvature),
        tr!("ui.align_curve.after", gap = &gap2, angle = &angle2, curvature = &curvature2),
    ])
}

/// What the status line says after OK.
pub fn status(doc: &Document, id: &str, reply: &Value) -> Option<String> {
    match id {
        REBUILD => rebuilt_line(doc, reply),
        ALIGN => aligned_lines(doc, reply).map(|[_, after]| after),
        _ => None,
    }
}

/// `sketch.spline.rebuild`'s parameters, `curve` the picked one's id.
pub fn rebuild_command(o: &RebuildCurve, doc: &Document, curve: Option<&String>) -> Result<(&'static str, Value), String> {
    let curve = curve.ok_or_else(|| tr!("ui.rebuild_curve.pick").to_string())?;
    let mut p = json!({"curve": curve, "degree": o.degree, "keep_directions": o.keep_directions, "copy": o.copy});
    if o.method == BY_POINTS {
        p["points"] = json!(o.points);
    } else {
        let tolerance = doc.eval(o.tolerance.trim(), ValueKind::Length).map_err(|e| format!("Tolerance: {e}"))?;
        if !TOLERANCES.contains(&tolerance) {
            return Err(tr!("ui.rebuild_curve.tolerance_range").to_string());
        }
        p["tolerance"] = json!(tolerance);
    }
    Ok((REBUILD, p))
}

/// `sketch.spline.align`'s parameters, `curve` and `target` the picked ones' ids.
pub fn align_command(o: &AlignCurve, curve: Option<&String>, target: Option<&String>) -> Result<(&'static str, Value), String> {
    let curve = curve.ok_or_else(|| tr!("ui.align_curve.pick_curve").to_string())?;
    let target = target.ok_or_else(|| tr!("ui.align_curve.pick_target").to_string())?;
    let mut p = json!({"curve": curve, "target": target, "order": o.order.as_str()});
    let chosen = |choices: &[(&str, Option<&'static str>)], at: usize| choices.get(at).and_then(|(_, word)| *word);
    let leave = chosen(&WAYS, o.leave).filter(|_| o.order > Continuity::G0);
    for (key, word) in [("end", chosen(&ENDS, o.end)), ("at", chosen(&PLACES, o.at)), ("leave", leave)] {
        if let Some(word) = word {
            p[key] = json!(word);
        }
    }
    Ok((ALIGN, p))
}
