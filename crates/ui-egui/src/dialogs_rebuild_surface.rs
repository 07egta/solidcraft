//! The Rebuild Surface dialog: `surface.rebuild` from the Surface tab, the command search and a
//! face's context menu. Picks the faces (of one body); the values are the degree and the spans
//! along U and V, the tolerance and what the faces keep where they meet. The net the picked face
//! has now shows next to the net it gets (spans plus degree control points each way), and the
//! preview says how far the faces move at most: the kernel's certified bound, as the command
//! reports it. After OK the status line says it too.
//!
//! The dialog computes nothing of its own: the present net is the kernel's
//! (`kernel::nets::face_net`), the bound is the command's or, in Edit Feature, the edited
//! feature's report.

use std::cell::RefCell;
use std::sync::{Arc, Weak};

use serde_json::{Value, json};
use solidcraft_engine::doc::{FeatureKind, ModelState, NetContinuity, NetCounts};
use solidcraft_engine::kernel::nets::{MAX_NET_POINTS, NetEdited, NetShape, face_net};
use solidcraft_engine::schema::net_edits::{MAX_DEGREE, MAX_POINTS};
use solidcraft_engine::{Sel, Session};

use crate::SolveApp;
use crate::dialogs::tool_body::{ToolBody, render};
use crate::selection::{FACES, SelInput, items};
use crate::tool_form::{Content, Field, Numeric, Report};

/// The command the dialog runs.
pub const COMMAND: &str = "surface.rebuild";

/// What an edge keeps (labels, and the `continuity` parameter).
const CONTINUITY: [(&str, &str); 2] = [("ui.rebuild_surface.keep", "keep"), ("ui.rebuild_surface.position_only", "g0")];

/// The dialog's values.
#[derive(Clone, Debug, PartialEq)]
pub struct RebuildOpts {
    /// The degrees along U and V.
    pub degree: [u32; 2],
    /// The spans along U and V.
    pub spans: [u32; 2],
    /// How far a face may move, as typed (an expression of the design).
    pub tolerance: String,
    /// An index into [`CONTINUITY`].
    pub continuity: usize,
    /// Whether the degree and spans were started from a picked face's net (done once per dialog,
    /// so a later pick never changes a value).
    pub(crate) started: bool,
}

impl Default for RebuildOpts {
    /// Cubic, four spans each way, within the machining preset of Check Control Net.
    fn default() -> Self {
        Self { degree: [3; 2], spans: [4; 2], tolerance: "0.05 mm".into(), continuity: 0, started: false }
    }
}

/// The picks: the faces to rebuild.
pub fn inputs() -> Vec<SelInput> {
    vec![SelInput::new("Faces", FACES, true).tip("ui.rebuild_surface.faces_tip")]
}

/// The control net the picked faces have now.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Present {
    /// The largest net among them.
    net: NetShape,
    /// Whether a rebuild takes every one of them: untrimmed, clamped and not rational.
    taken: bool,
}

/// The net of the picked faces, kept for the picks and the model it was read from: the form is
/// drawn at every frame, and a net is read whole.
struct ReadNet {
    world: Weak<ModelState>,
    picks: Vec<Sel>,
    present: Option<Present>,
}

thread_local! {
    static READ_NET: RefCell<Option<ReadNet>> = const { RefCell::new(None) };
}

/// The picked faces' present net; `None` with nothing picked, or when a pick has none (a plane, a
/// cylinder: not on a B-spline surface).
fn present_net(s: &Session, picks: &[Sel]) -> Option<Present> {
    if picks.is_empty() {
        return None;
    }
    let world = crate::open_meshing::session_world(s);
    READ_NET.with_borrow_mut(|read| {
        if let Some(r) = read.as_ref().filter(|r| r.world.as_ptr() == Arc::as_ptr(&world) && r.picks == picks) {
            return r.present;
        }
        let net_of = |pick: &Sel| {
            let Sel::Face { body, index, .. } = pick else { return None };
            let net = face_net(&world.body(body)?.body, *index, MAX_NET_POINTS).ok()?;
            Some(Present { net: NetShape { degree: net.degree, count: net.count }, taken: net.editable.is_ok() && !net.rational })
        };
        let larger = |a: Present, b: Present| {
            let points = |p: &Present| p.net.count.iter().product::<usize>();
            Present { net: if points(&b) > points(&a) { b.net } else { a.net }, taken: a.taken && b.taken }
        };
        // Every pick has a net, or none is shown: the first without one stops the reading.
        let nets: Option<Vec<Present>> = picks.iter().map(net_of).collect();
        let present = nets.and_then(|nets| nets.into_iter().reduce(larger));
        *read = Some(ReadNet { world: Arc::downgrade(&world), picks: picks.to_vec(), present });
        present
    })
}

/// Whether Rebuild Surface takes what is selected: faces of one body, each on a B-spline surface
/// of its own that is not trimmed. A face's menu leaves the command out for any other.
pub(crate) fn takes(s: &Session, selection: &[Sel]) -> bool {
    let Some(Sel::Face { body, .. }) = selection.first() else { return false };
    selection.iter().all(|x| matches!(x, Sel::Face { body: of, .. } if of == body)) && present_net(s, selection).is_some_and(|p| p.taken)
}

/// Starts the degree and spans from the picked face's net, once per dialog and only while
/// they are as the dialog opened: the first preview is then the face as it is, on evenly spaced
/// spans, and fewer spans make it simpler.
fn start_from(o: &mut RebuildOpts, present: Option<Present>) {
    let Some(Present { net, .. }) = present.filter(|_| !o.started) else { return };
    o.started = true;
    let fresh = RebuildOpts::default();
    if (o.degree, o.spans) != (fresh.degree, fresh.spans) {
        return;
    }
    for ((degree, spans), (d, n)) in o.degree.iter_mut().zip(&mut o.spans).zip(net.degree.into_iter().zip(net.count)) {
        *degree = u32::try_from(d).unwrap_or(MAX_DEGREE).clamp(1, MAX_DEGREE);
        *spans = u32::try_from(n.saturating_sub(d)).unwrap_or(MAX_POINTS).clamp(1, most_spans(*degree));
    }
}

/// The most spans a net of this degree takes: spans plus degree are its control points.
const fn most_spans(degree: u32) -> u32 {
    MAX_POINTS.saturating_sub(degree)
}

/// The net the faces get: spans plus degree control points each way.
fn new_net(o: &RebuildOpts) -> NetShape {
    let along = |i: usize| (o.degree.get(i).copied().unwrap_or(1), o.spans.get(i).copied().unwrap_or(1));
    let [(du, su), (dv, sv)] = [along(0), along(1)];
    NetShape { degree: [du as usize, dv as usize], count: [su.saturating_add(du) as usize, sv.saturating_add(dv) as usize] }
}

/// A net in words: "7 × 2 points, degree 3 × 1".
fn net_text(net: NetShape) -> String {
    let [u, v] = net.count.map(|n| n.to_string());
    let [du, dv] = net.degree.map(|d| d.to_string());
    tr!("ui.rebuild_surface.net", u = &u, v = &v, degree_u = &du, degree_v = &dv)
}

/// The Spans rows. The command always takes the spans typed here; a switch that leaves their
/// number to it goes above them, with the rows shown while it is off and `spans` left out of
/// [`command`]'s parameters while it is on.
fn span_rows(host: &mut impl ToolBody, o: &mut RebuildOpts) -> bool {
    let tip = tr!("ui.rebuild_surface.spans_tip");
    let [most_u, most_v] = o.degree.map(most_spans);
    let [u, v] = &mut o.spans;
    render(
        host,
        [
            Field::numeric("rebuild_spans_u", Numeric::Unsigned("ui.rebuild_surface.spans_u", u, 1..=most_u, 1.0, "")).with_help(tip),
            Field::numeric("rebuild_spans_v", Numeric::Unsigned("ui.rebuild_surface.spans_v", v, 1..=most_v, 1.0, "")).with_help(tip),
        ],
    )
}

/// The rows after the pick. True when Enter was pressed in a field.
pub(crate) fn rows(app: &SolveApp, host: &mut impl ToolBody, o: &mut RebuildOpts, inputs: &[SelInput]) -> bool {
    let picks = items(inputs, 0);
    let present = present_net(&app.session, picks);
    start_from(o, present);
    let tip = tr!("ui.rebuild_surface.degree_tip");
    let [du, dv] = &mut o.degree;
    let mut enter = render(
        host,
        [
            Field::numeric("rebuild_degree_u", Numeric::Unsigned("ui.rebuild_surface.degree_u", du, 1..=MAX_DEGREE, 1.0, "")).with_help(tip),
            Field::numeric("rebuild_degree_v", Numeric::Unsigned("ui.rebuild_surface.degree_v", dv, 1..=MAX_DEGREE, 1.0, "")).with_help(tip),
        ],
    );
    enter |= span_rows(host, o);
    if !picks.is_empty() {
        let now = present.map_or_else(|| tr!("ui.rebuild_surface.no_net").to_string(), |p| net_text(p.net));
        render(
            host,
            [Field::value("rebuild_present_net", "ui.rebuild_surface.present_net", &now).with_help(tr!("ui.rebuild_surface.present_net_tip"))],
        );
    }
    let after = net_text(new_net(o));
    render(host, [Field::value("rebuild_new_net", "ui.rebuild_surface.new_net", &after).with_help(tr!("ui.rebuild_surface.new_net_tip"))]);
    enter |= render(host, [Field::expr("tolerance", "Tolerance", &mut o.tolerance, "").with_help(tr!("ui.rebuild_surface.tolerance_tip"))]);
    render(
        host,
        [Field::choice("rebuild_continuity", "Continuity", &mut o.continuity, &CONTINUITY.map(|(label, _)| label))
            .with_help(tr!("ui.rebuild_surface.continuity_tip"))],
    );
    if let Some(bound) = app.preview.report.as_ref().and_then(largest_bound) {
        let line = tr!("ui.rebuild_surface.bound", bound = &shown_bound(app, bound));
        render(host, [Field::content("rebuild_bound", Content::Report(&[Report::line("rebuild_bound", line)]))]);
    }
    enter
}

/// `surface.rebuild`'s parameters from the dialog.
pub fn command(o: &RebuildOpts, inputs: &[SelInput]) -> Result<(&'static str, Value), String> {
    let mut faces =
        items(inputs, 0).iter().filter_map(|x| if let Sel::Face { body, point, .. } = x { Some((body, *point)) } else { None }).peekable();
    let Some(body) = faces.peek().map(|(body, _)| (*body).clone()) else {
        return Err(tr!("ui.rebuild_surface.pick_faces").to_string());
    };
    let mut points = Vec::new();
    for (of, point) in faces {
        if *of != body {
            return Err(tr!("ui.rebuild_surface.one_body").to_string());
        }
        points.push(crate::selection::point_value(point));
    }
    let along = |[u, v]: [u32; 2]| json!({"u": u, "v": v});
    Ok((
        COMMAND,
        json!({
            "body": body,
            "faces": points,
            "degree": along(o.degree),
            "spans": along(o.spans),
            "tolerance": o.tolerance,
            "continuity": CONTINUITY.get(o.continuity).map_or("keep", |(_, word)| *word),
        }),
    ))
}

/// The dialog's values and picks for a Rebuild Surface feature. `None` when `kind` is another
/// feature, or a saved face no longer comes back on its body: the feature keeps its picks then.
pub fn for_feature(s: &Session, kind: &FeatureKind) -> Option<(RebuildOpts, Vec<SelInput>)> {
    let FeatureKind::SurfaceRebuild { body, faces, degree, spans, tolerance, continuity } = kind else { return None };
    let along = |n: &NetCounts| [n.u, n.v];
    let o = RebuildOpts {
        degree: along(degree),
        spans: along(spans),
        tolerance: tolerance.to_string(),
        continuity: match continuity {
            NetContinuity::Keep => 0,
            NetContinuity::G0 => 1,
        },
        started: true,
    };
    let picks = faces.iter().map(|p| crate::dialogs::face_sel_on(s, Some(body.as_ref()), p.0)).collect::<Option<Vec<_>>>()?;
    let mut ins = inputs();
    if let Some(input) = ins.first_mut() {
        input.items = picks;
    }
    Some((o, ins))
}

/// What the preview of an edited rebuild reports: the redefine's reply names no faces, so each
/// face's bound comes from what the feature reported.
pub(crate) fn report(edited: &NetEdited) -> Value {
    json!({"faces": edited.faces.iter().map(|f| json!({"bound_mm": f.bound})).collect::<Vec<_>>()})
}

/// The largest bound of a rebuild's reply, in mm: no face moves farther.
fn largest_bound(reply: &Value) -> Option<f64> {
    reply.get("faces")?.as_array()?.iter().filter_map(|f| f.get("bound_mm")?.as_f64()).max_by(f64::total_cmp)
}

/// A bound in the design's unit, rounded up to a nanometre: what it says is never less than the
/// bound.
fn shown_bound(app: &SolveApp, mm: f64) -> String {
    crate::length_input::shown(&app.session.doc, (mm * 1e6).ceil() / 1e6)
}

/// What the status line says after OK: how far the faces moved at most. An edit's reply names the
/// feature only, whose report the model holds.
pub(crate) fn status(app: &SolveApp, reply: &Value) -> Option<String> {
    let bound = largest_bound(reply).or_else(|| {
        let id = reply.get("feature").and_then(Value::as_u64)?;
        largest_bound(&report(app.session.model.state().net_edit_report(id)?))
    })?;
    Some(tr!("ui.rebuild_surface.done", bound = &shown_bound(app, bound)))
}
