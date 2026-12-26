//! Align: a side of a face matched to edges by the face's own control points
//! (`solidcore_ops::surface_cvs::align`). This file reads the picks (which face, which of its
//! edges moves, which edges it moves to and on which of their faces) and takes the record back as
//! a body; the match and its measure are solidcore's.

use solidcore_ops::curve_match::MatchOrder;
use solidcore_ops::eval_curve::ExactCurve;
use solidcore_ops::surface_cvs::align::{FaceMatched, FaceSide, MatchAsk, RunEdge, SeamJumps, Span, match_face, match_faces};
use solidcore_ops::surface_cvs::{MatchRows, NetShape as OpsShape};
use solidcore_record::Vec3;
use solidcore_record::brep as b;
use solidcraft_geom::prelude::*;
use solidcraft_kernel_api::align::{AlignSpan, SeamJump, SidePick, SurfaceAlign, SurfaceAligned};
use solidcraft_kernel_api::nets::NetShape;

use super::{Patch, chain_distance, chain_mid, chain_polyline};
use crate::backend::body_in_place;
use crate::body::{Body, ops_stopped};
use crate::bridge::{self, Continuity};
use crate::surfaces::Chain;
use crate::{KernelError, Result};

/// The share of its neighbour's move that a row past those the order fixes takes: each half of
/// the one before, so the change dies away into the face.
const BLEND: f64 = 0.5;

/// solidcore's order for the interface's; `None` for G4, which no match holds.
pub(crate) fn match_order(order: Continuity) -> Option<MatchOrder> {
    Some(match order {
        Continuity::G0 => MatchOrder::G0,
        Continuity::G1 => MatchOrder::G1,
        Continuity::G2 => MatchOrder::G2,
        Continuity::G3 => MatchOrder::G3,
        Continuity::G4 => return None,
    })
}

/// solidcore's measure of a seam as the interface's.
pub(crate) fn seam_jump(j: SeamJumps) -> SeamJump {
    SeamJump { gap_mm: j.gap, angle_deg: j.angle.to_degrees(), curvature: j.curvature, curvature_change: j.rate }
}

fn shape(s: OpsShape) -> NetShape {
    NetShape { degree: s.degree, count: s.count }
}

fn aligned(face: usize, m: FaceMatched) -> SurfaceAligned {
    SurfaceAligned {
        face,
        before: seam_jump(m.before),
        after: seam_jump(m.after),
        holds: m.holds,
        net_before: shape(m.net_before),
        net_after: shape(m.net_after),
        moved_mm: m.moved,
        folds: m.folds,
    }
}

/// solidcore's refusal in the words a user reads.
fn refused(e: solidcore_ops::Error) -> KernelError {
    match e {
        solidcore_ops::Error::Unsupported(why) => KernelError::Invalid(format!("align: {why}")),
        e if ops_stopped(&e) => KernelError::Stopped(format!("align: {e}")),
        e => crate::body::ops_failure("align", e),
    }
}

/// The edges of `face`'s loops, each once.
fn edges_of(r: &b::Brep, face: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for l in r.faces.get(face).map(|f| f.loops.as_slice()).unwrap_or_default() {
        let b::Loop::Edges { edges } = l else { continue };
        for u in edges {
            let e = u.edge as usize;
            if !out.contains(&e) {
                out.push(e);
            }
        }
    }
    out
}

/// The edge of `face` that is moved: the one nearest `at`, or without a pick the one that runs
/// nearest the target's edges (the mean distance of its points from them).
fn moved_edge(r: &b::Brep, face: usize, at: Option<Vec3>, target: &[Vec3]) -> Result<usize> {
    if at.is_some_and(|p| !p.is_finite()) {
        return Err(KernelError::Invalid("align: the point on the side to move is not finite".into()));
    }
    let mut best: Option<(f64, usize)> = None;
    for e in edges_of(r, face) {
        let Ok(line) = chain_polyline(r, &vec![(e, true)]) else { continue };
        let off = match at {
            Some(p) => chain_distance(&line, p),
            None => line.iter().map(|p| chain_distance(target, *p)).sum::<f64>() / line.len().max(1) as f64,
        };
        if off.is_finite() && best.is_none_or(|(d, _)| off < d) {
            best = Some((off, e));
        }
    }
    best.map(|(_, e)| e).ok_or_else(|| KernelError::Invalid("align: the face has no edges".into()))
}

/// The middle of edge `e`.
fn middle(r: &b::Brep, e: usize) -> Option<Vec3> {
    let edge = r.edges.get(e)?;
    ExactCurve::read(edge.parameters()).ok()?.point(0.5 * (edge.interval[0] + edge.interval[1]))
}

/// The direction the face leaves its edge `e` in: from the edge's middle towards its other edges'.
fn leaves(r: &b::Brep, face: usize, e: usize) -> Option<Vec3> {
    let from = middle(r, e)?;
    let others: Vec<Vec3> = edges_of(r, face).into_iter().filter(|x| *x != e).filter_map(|x| middle(r, x)).collect();
    let sum = others.iter().fold(Vec3::ZERO, |a, p| a + (*p - from));
    sum.normalized().filter(|d| d.is_finite())
}

/// The face of `target` that edge `e` is read on: of the faces it bounds, but for `not` (the face
/// that moves, in one body), the one whose tangent plane holds the direction `leave` best. A
/// sheet leaving a box's top edge level goes on from the top, one leaving it down from the wall.
fn read_on(target: &Body, e: usize, not: Option<usize>, leave: Option<Vec3>) -> Result<usize> {
    let r = target.record();
    let at = middle(r, e);
    let mut best: Option<(f64, usize)> = None;
    for u in r.edges.get(e).map(|x| x.uses.as_slice()).unwrap_or_default() {
        let f = u.face as usize;
        if Some(f) == not {
            continue;
        }
        let normal = at.and_then(|p| Patch::of(r, f).ok()?.normal_near(p)).map(|(n, _)| n);
        let score = match (normal, leave) {
            (Some(n), Some(leave)) => (leave - n * leave.dot(n)).len(),
            _ => 0.0,
        };
        if best.is_none_or(|(s, _)| score > s) {
            best = Some((score, f));
        }
    }
    best.map(|(_, f)| f)
        .ok_or_else(|| KernelError::Invalid("align: the picked edge has no face besides the one to move: pick an edge of another face".into()))
}

/// The side of a face of `body` that `side` picks moved onto the edges of `target` picked by
/// `edges` (points on one chain of them), by the face's own control points beside that side
/// ([`SurfaceAlign`]). `target` is `None` for edges of `body` itself. With [`SurfaceAlign::both`]
/// the target's face moves too and the two meet half way.
///
/// The bodies come back with their faces and edges in their places, the faces that changed marked
/// modified: `body`, then `target` where it is another body and moved. The reports are of the
/// moved faces, in the same order.
///
/// # Errors
/// [`KernelError::Invalid`]: a mesh body, picks that find nothing, an order past G3, and
/// solidcore's refusals in its words (a trimmed face, a face closed along the side, a neighbour
/// that would have to change); [`KernelError::Stopped`] for cancelled work.
pub fn align_surface(
    body: &Body,
    side: &SidePick,
    target: Option<&Body>,
    edges: &[Vec3],
    how: &SurfaceAlign,
) -> Result<(Body, Option<Body>, Vec<SurfaceAligned>)> {
    body.require_brep("align")?;
    let onto = target.unwrap_or(body);
    onto.require_brep("align")?;
    let order = match_order(how.order).ok_or_else(|| KernelError::Invalid("align: a side is aligned at g0, g1, g2 or g3".into()))?;
    let r = body.record();
    let chain = bridge::chain(onto, edges)?;
    let line = chain_polyline(onto.record(), &chain)?;
    chain_mid(&line)?;
    let face = side.face;
    if face >= r.faces.len() {
        return Err(KernelError::Invalid(format!("align: the body has no face {face}")));
    }
    let edge = moved_edge(r, face, side.edge, &line)?;
    let leave = leaves(r, face, edge);
    let not = target.is_none().then_some(face);
    let rows = how.rows.unwrap_or(order.order() + 1);
    let ask = MatchAsk { order, how: MatchRows { rows, blend: BLEND }, within: None };
    let own = FaceSide { body: r, face, edge };
    if how.both {
        return both(body, own, target, &chain, not, leave, &ask);
    }
    let run =
        chain.iter().map(|&(e, forward)| Ok(RunEdge { edge: e, face: read_on(onto, e, not, leave)?, forward })).collect::<Result<Vec<RunEdge>>>()?;
    if how.span == AlignSpan::Whole && bridge::chain_closes(onto, &chain) {
        return Err(KernelError::Invalid(
            "align: the picked edges close on themselves, so they have no two ends for the side to run between: align to the part beside it".into(),
        ));
    }
    let span = match how.span {
        AlignSpan::Whole => Span::Whole,
        AlignSpan::Beside => Span::Beside,
        AlignSpan::Part(part) => Span::Part(part),
    };
    let made = crate::guard("align", || Ok(crate::watch::under_stop(|| match_face(own, onto.record(), &run, span, &ask))))?;
    let (record, report) = made.map_err(refused)?;
    Ok((body_in_place(body, &[face], &record, "align")?, None, vec![aligned(face, report)]))
}

/// The two faces on either side both moved ([`align_surface`]).
fn both(
    body: &Body,
    own: FaceSide<'_>,
    target: Option<&Body>,
    chain: &Chain,
    not: Option<usize>,
    leave: Option<Vec3>,
    ask: &MatchAsk,
) -> Result<(Body, Option<Body>, Vec<SurfaceAligned>)> {
    let &[(edge, _)] = chain.as_slice() else {
        return Err(KernelError::Invalid("align: two sides that both move are one edge each: pick one edge of the target".into()));
    };
    let onto = target.unwrap_or(body);
    let other = FaceSide { body: onto.record(), face: read_on(onto, edge, not, leave)?, edge };
    let made = crate::guard("align", || Ok(crate::watch::under_stop(|| match_faces(own, other, ask))))?;
    let (record, second, reports) = made.map_err(refused)?;
    let reports = [own.face, other.face].into_iter().zip(reports).map(|(face, m)| aligned(face, m)).collect();
    match (second, target) {
        (Some(second), Some(target)) => {
            Ok((body_in_place(body, &[own.face], &record, "align")?, Some(body_in_place(target, &[other.face], &second, "align")?), reports))
        }
        _ => Ok((body_in_place(body, &[own.face, other.face], &record, "align")?, None, reports)),
    }
}
