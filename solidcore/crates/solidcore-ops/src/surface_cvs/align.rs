//! [`match_face`] and [`match_faces`]: one side of a face of a body matched to edges of a body
//! (another, or the same one) by its own control points, G0 to G3, its degree and knots kept
//! where they carry the target and its other faces as they were; or two sides both moved to the
//! mean of the two. The match and its measure are the kernel's
//! ([`solidcore::nurbs::srf_match::match_rim`], [`match_both`]), the target's edges are read on
//! their faces by [`solidcore::query::edge_rim::EdgeRim`], and the result is spliced into the
//! record as the net edits are ([`splice`]): faces, edges and vertices keep their places in it.
//!
//! **Which edges move.** A free edge of the face goes with its side. An edge another face shares
//! stays where its side moved by no more than the body's tolerance (so a face is matched to its
//! own neighbour across the edge they share); moved further, it must stay in the plane of the
//! face beyond, and is refused by name of the reason otherwise: a match never changes a face it
//! was not given.
//!
//! **Refused in words**: a trimmed face or one with holes (its edges are not its surface's
//! sides), a side of several edges, a face closed along the edge, and the kernel's refusals.

use solidcore::nurbs::b_spline_surface::BSplineSurface;
use solidcore::nurbs::crv_basic::{Boundary, Curve as NurbCurve};
pub use solidcore::nurbs::crv_match::SeamJumps;
use solidcore::nurbs::srf_basic::Surface as NurbSurface;
use solidcore::nurbs::srf_match::{
    boundary_curve, match_both, match_rim, MatchOrder, MatchRows, MatchedRim, SideMove,
};
use solidcore::query::edge_rim::{EdgePiece, EdgeRim};
use solidcore::surface::side::BoxSide;
use solidcore::topology::edge;
use solidcore::topology::face::p2::{surface, upward_faceuse};
use solidcore::SolidError;
use solidcore_record::brep::Brep;

use super::{
    face_sheet, first_side, kernel_surface, sheet_sided_loop, splice, untrimmed, Edit, NetShape,
};
use crate::body::Body;
use crate::continuity::runs_forward;
use crate::error::status;
use crate::session::{read_body, run, Answer};
use crate::surface::{record, sheet_starting};
use crate::{Error, Result};

const CALL: &str = "surface_cvs::match_face";

impl Answer for MatchedRim {}

/// A side of a face, by an edge on it.
#[derive(Clone, Copy, Debug)]
pub struct FaceSide<'a> {
    /// The body.
    pub body: &'a Brep,
    /// The face's record index.
    pub face: usize,
    /// The record index of the edge along the side.
    pub edge: usize,
}

/// An edge of the target, read on one of its faces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunEdge {
    /// The edge's record index.
    pub edge: usize,
    /// The face whose tangent plane and curvature the match takes.
    pub face: usize,
    /// Whether the run of edges goes along the edge's own parameter.
    pub forward: bool,
}

/// How much of the target's edges the side is matched to.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Span {
    /// All of them, end to end.
    #[default]
    Whole,
    /// The part beside the side: between the places nearest the side's two ends.
    Beside,
    /// Between two shares (0 to 1) of their length, at the side's start and end.
    Part([f64; 2]),
}

/// What a match is asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchAsk {
    /// The order the seam is to hold.
    pub order: MatchOrder,
    /// How far the change reaches into the face.
    pub how: MatchRows,
    /// The seam to reach between the stations as well; `None`: a gap of a tenth of the body's
    /// tolerance and [`SeamJumps::fine`] for the rest.
    pub within: Option<SeamJumps>,
}

/// What a match did to a face.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceMatched {
    /// The seam before, the largest of each jump along it.
    pub before: SeamJumps,
    /// The seam after, measured the same way (at the net's stations and between them).
    pub after: SeamJumps,
    /// Whether `after` is within what was asked at every order up to the one asked.
    pub holds: bool,
    /// The face's net before.
    pub net_before: NetShape,
    /// Its net after.
    pub net_after: NetShape,
    /// The largest move of a control point of each row from the side.
    pub moved: Vec<f64>,
    /// Whether the face now lies folded onto its target, both on one side of the seam; `None`
    /// where that could not be told.
    pub folds: Option<bool>,
}

/// A side read for a match.
struct Read {
    surface: NurbSurface,
    side: Boundary,
    /// The side the sheet's loop starts on, which its moved sheet starts on too.
    first: Option<BoxSide>,
}

/// The surface of `at`'s face as an untrimmed spline and the side of it its edge runs along.
fn read(at: FaceSide<'_>) -> Result<Read> {
    let face = at.body.faces.get(at.face).ok_or(Error::Argument)?;
    let sheet = face_sheet(at.body, at.face)?;
    let [on_sheet] = sheet.faces.as_slice() else {
        return Err(Error::Argument);
    };
    let sided = sheet_sided_loop(face, on_sheet)?;
    let side = sided
        .iter()
        .find(|(u, _)| usize::try_from(u.edge).is_ok_and(|e| e == at.edge))
        .map(|(_, side)| *side)
        .ok_or(Error::Argument)?;
    let first = first_side(&sheet)?;
    let ((u, v), net) = untrimmed(&sheet)?;
    let surface = kernel_surface(u, v, net)?;
    let boundary = boundary_curve(&surface, side).map_err(status)?;
    if boundary.is_closed_tol(at.body.tolerance) {
        return Err(Error::Unsupported("a face closed along the edge"));
    }
    Ok(Read {
        surface,
        side,
        first,
    })
}

/// The seam asked for, for a body of tolerance `tolerance` and a side `size` long.
fn within(ask: &MatchAsk, tolerance: f64, boundary: &NurbCurve) -> Result<SeamJumps> {
    let size = boundary.bbox_max_diag_dist().map_err(status)?;
    Ok(ask.within.unwrap_or(SeamJumps {
        gap: 0.1 * tolerance,
        ..SeamJumps::fine(size)
    }))
}

/// The face of `at` with the side its edge is on matched to the run `edges` of `target` (which
/// may be the same body), over `span` of it; see the module docs. The record comes back with that
/// face on its new surface, and what the match did.
///
/// # Errors
/// [`Error::Argument`]: an index the record has not, an edge not of the face, an edge of the run
/// not of its face, no edges, rows or a blend out of range, a target the kernel refuses;
/// [`Error::Unsupported`]: the module's refusals; [`Error::NotSolidBecause`] where a solid is no
/// longer one; the kernel's status otherwise.
pub fn match_face(
    at: FaceSide<'_>,
    target: &Brep,
    edges: &[RunEdge],
    span: Span,
    ask: &MatchAsk,
) -> Result<(Brep, FaceMatched)> {
    let own = read(at)?;
    let boundary = boundary_curve(&own.surface, own.side).map_err(status)?;
    let within = within(ask, at.body.tolerance, &boundary)?;
    let (body, order) = Body::from_record(target, true)?;
    let made = read_body(CALL, &body, |k, b| {
        let mut read = Vec::with_capacity(edges.len());
        for asked in edges {
            let (Ok(e), Ok(f)) = (
                crate::order::edge(&order, asked.edge),
                crate::order::face(&order, asked.face),
            ) else {
                return Ok(Err(Error::Argument));
            };
            // the loop of the face's upward use runs with the face on its left, seen from the
            // surface's own normal; an edge not in it is not of the face
            let with = match upward_faceuse(b, f)? {
                Some(fu) => runs_forward(b, e, fu)?,
                None => None,
            };
            let Some(with) = with else {
                return Ok(Err(Error::Argument));
            };
            // the copy that carries the edge's tolerance, which the run's length is measured to
            let (Some(curve), Some(surface)) = (edge::evaluation_curve(b, e)?, surface(b, f)?)
            else {
                return Ok(Err(Error::Argument));
            };
            let i = edge::interval(b, e)?;
            let ends = if asked.forward {
                [i.min(), i.max()]
            } else {
                [i.max(), i.min()]
            };
            read.push((curve, ends, surface, with == asked.forward));
        }
        let pieces = read
            .iter()
            .map(|(curve, ends, surface, left)| EdgePiece {
                curve,
                ends: *ends,
                surface,
                face_on_left: Some(*left),
            })
            .collect();
        let part = match span {
            Span::Part(part) => Some(part),
            Span::Whole | Span::Beside => None,
        };
        let matched = EdgeRim::new(k, pieces, &boundary, part)
            .and_then(|rim| match span {
                Span::Beside => rim.beside(),
                Span::Whole | Span::Part(_) => Ok(rim),
            })
            .and_then(|rim| match_rim(&own.surface, own.side, &rim, ask.order, ask.how, &within));
        match matched {
            Ok(m) => Ok(Ok(m)),
            Err(SolidError::InvalidInput { reason, .. }) => Ok(Err(refusal(reason))),
            Err(e) => Err(e),
        }
    })??;
    let report = report(&own, &made, ask, &within, made.before, made.after);
    let edit = edit(at, &own, &made)?;
    Ok((splice(at.body, &[edit], false)?, report))
}

/// The two sides `a` and `b` both moved to the mean of the two, so they meet at the order asked
/// with neither held; see the module docs. `None` for the second record where both faces are of
/// one body (`b.body` the same record as `a.body`): the first then holds both.
///
/// # Errors
/// As [`match_face`]; [`Error::Argument`] for one face given twice.
pub fn match_faces(
    a: FaceSide<'_>,
    b: FaceSide<'_>,
    ask: &MatchAsk,
) -> Result<(Brep, Option<Brep>, [FaceMatched; 2])> {
    let one_body = std::ptr::eq(a.body, b.body);
    if one_body && a.face == b.face {
        return Err(Error::Argument);
    }
    let (ra, rb) = (read(a)?, read(b)?);
    let boundary = boundary_curve(&ra.surface, ra.side).map_err(status)?;
    let within = within(ask, a.body.tolerance.min(b.body.tolerance), &boundary)?;
    let made = match match_both(
        (&ra.surface, ra.side),
        (&rb.surface, rb.side),
        ask.order,
        ask.how,
        &within,
    ) {
        Ok(made) => made,
        Err(SolidError::InvalidInput { reason, .. }) => return Err(refusal(reason)),
        Err(e) => return Err(status(e)),
    };
    let reports = [(&ra, &made.first), (&rb, &made.second)]
        .map(|(own, m)| report(own, m, ask, &within, made.before, made.after));
    let (ea, eb) = (edit(a, &ra, &made.first)?, edit(b, &rb, &made.second)?);
    if one_body {
        return Ok((splice(a.body, &[ea, eb], false)?, None, reports));
    }
    Ok((
        splice(a.body, &[ea], false)?,
        Some(splice(b.body, &[eb], false)?),
        reports,
    ))
}

/// The kernel's refusal of a match, in its words.
fn refusal(reason: &'static str) -> Error {
    Error::Unsupported(reason)
}

fn shape(s: &NurbSurface) -> NetShape {
    NetShape {
        degree: [s.p(), s.q()],
        count: [s.n().saturating_add(1), s.m().saturating_add(1)],
    }
}

fn report(
    own: &Read,
    made: &MatchedRim,
    ask: &MatchAsk,
    within: &SeamJumps,
    before: SeamJumps,
    after: SeamJumps,
) -> FaceMatched {
    FaceMatched {
        before,
        after,
        holds: after.within(ask.order, within),
        net_before: shape(&own.surface),
        net_after: shape(&made.surface),
        moved: made.moved.iter().copied().take(ask.how.rows).collect(),
        folds: made.folds,
    }
}

/// The splice's edit of `at`'s face onto the matched surface: which sides of it moved, and which
/// corners.
fn edit(at: FaceSide<'_>, own: &Read, made: &MatchedRim) -> Result<Edit> {
    let surface = BSplineSurface::from_gw_nurb(&made.surface);
    let moved = record(run(CALL, |k| sheet_starting(k, surface, own.first)))?;
    let face = at.body.faces.get(at.face).ok_or(Error::Argument)?;
    let [new_face] = moved.faces.as_slice() else {
        return Err(Error::Argument);
    };
    let sided = sheet_sided_loop(face, new_face)?;
    let (rows, cols) = (
        made.surface.n().saturating_add(1),
        made.surface.m().saturating_add(1),
    );
    let (last_i, last_j) = (rows.saturating_sub(1), cols.saturating_sub(1));
    // the sides beside the matched one, at its start and at its end, and the corners there
    let (beside, corners) = match own.side {
        Boundary::Left => ([Boundary::Bottom, Boundary::Top], [(0, 0), (0, last_j)]),
        Boundary::Right => (
            [Boundary::Bottom, Boundary::Top],
            [(last_i, 0), (last_i, last_j)],
        ),
        Boundary::Bottom => ([Boundary::Left, Boundary::Right], [(0, 0), (last_i, 0)]),
        Boundary::Top => (
            [Boundary::Left, Boundary::Right],
            [(0, last_j), (last_i, last_j)],
        ),
    };
    let [first, second] = made.beside;
    let far = made.moved.first().copied().unwrap_or(0.0);
    let sides = [
        (own.side, far),
        (beside[0], first.side),
        (beside[1], second.side),
    ];
    let mut changed = Vec::new();
    for (side, by) in sides {
        let on: Vec<usize> = sided
            .iter()
            .filter(|(_, s)| *s == side)
            .filter_map(|(u, _)| usize::try_from(u.edge).ok())
            .collect();
        let shared = on
            .iter()
            .any(|e| at.body.edges.get(*e).is_some_and(|e| e.uses.len() > 1));
        // an edge shared with another face stays the edge it is while the side is within the
        // body's tolerance of it
        if by <= 0.0 || (shared && by <= at.body.tolerance) {
            continue;
        }
        if on.len() > 1 {
            return Err(Error::Unsupported(
                "a side of the face that holds more than one edge",
            ));
        }
        changed.push(side);
    }
    let corners = corners
        .into_iter()
        .zip([first, second])
        .filter(|(_, m): &(_, SideMove)| m.corner > at.body.tolerance)
        .map(|(corner, _)| corner)
        .collect();
    Ok(Edit {
        face: at.face,
        moved,
        changed,
        corners,
        dims: (rows, cols),
    })
}
