//! [`fit_faces`]: [`edit_faces`] with the spans of some faces left to the kernel, which takes the
//! fewest it finds within the tolerance.
//!
//! Each such face's spans come from the kernel's search ([`fewest_spans`]) on that face alone:
//! only a refit's certified bound says that it is within the tolerance. The faces of one call
//! then have to agree where they meet, so the spans found are a start:
//! - two picked faces sharing an edge need one span count along it, so both take the larger;
//! - an edge a neighbour holds can stay only where the refit's space holds it (its knots among the
//!   refit's), or where the refit is within the body's tolerance of it. If [`edit_faces`]
//!   refuses such an edge ([`EditRefusal::HeldEdge`]), its face's spans along it go up to the next
//!   multiple of the surface's own, and if that is not enough, the face is searched again at the
//!   body's tolerance;
//! - a refit whose bound is past the tolerance once its shared rows are set, or whose edge lost
//!   the continuity to keep, takes a quarter more spans.
//!
//! [`edit_faces`] makes and judges every attempt, so its result here is one it gives for spans
//! written out, and the refusals are its own. There are at most [`MOST_ROUNDS`] attempts.

use std::collections::{BTreeMap, BTreeSet};

use solidcore::nurbs::crv_basic::Boundary;
use solidcore::nurbs::srf_rebuild::MAX_COUNT;
use solidcore::nurbs::srf_spans::{fewest_spans, own_spans};
use solidcore_record::brep::Brep;

use super::{
    check, edit_faces, on_forms, read, trimmed, with_slack, EditLimits, EditRefusal, EditReport,
    FaceRebuild, Picked, CALL, REBUILD_MAX_SAMPLES,
};
use crate::session::run;
use crate::Error;

/// One face of a [`fit_faces`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaceFit {
    /// The face's record index.
    pub face: usize,
    /// The degrees along u and v.
    pub degree: [usize; 2],
    /// The spans along u and v; `None` for the fewest the kernel finds within the tolerance.
    pub spans: Option<[usize; 2]>,
}

/// The most times one [`fit_faces`] call runs [`edit_faces`].
pub const MOST_ROUNDS: usize = 24;

/// A face whose spans are chosen.
struct Chosen {
    /// Its index in the call.
    at: usize,
    face: Picked,
    /// Its surface's own even spans over its box ([`own_spans`]).
    own: [Option<usize>; 2],
    /// Whether it was searched at the body's tolerance already.
    close: bool,
}

/// [`edit_faces`] for `fits`, the spans of a face that gives none chosen by the kernel: the
/// fewest it finds along u and v whose certified bound is within `limits.tolerance`, and more
/// where the body's other faces ask for them (module docs). A face's chosen spans are its
/// [`super::FaceEdited::after`] count less its degree. With every face's spans given this is
/// [`edit_faces`] itself.
///
/// # Errors
/// Those of [`edit_faces`]; [`EditRefusal::PastTolerance`] with the smallest bound found for a
/// face that no spans within the budgets bring within the tolerance.
pub fn fit_faces(
    body: &Brep,
    fits: &[FaceFit],
    limits: &EditLimits,
) -> Result<(Brep, EditReport), EditRefusal> {
    let mut asked: Vec<FaceRebuild> = fits
        .iter()
        .map(|f| FaceRebuild {
            face: f.face,
            degree: f.degree,
            spans: f.spans.unwrap_or([1, 1]),
        })
        .collect();
    if fits.iter().all(|f| f.spans.is_some()) {
        return edit_faces(body, &asked, limits);
    }
    check(&asked, limits)?;
    let (formed, slacks) = on_forms(body, &asked)?;
    let formed = formed.as_ref();
    let mut chosen: BTreeMap<usize, Chosen> = BTreeMap::new();
    let mut read_faces: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (at, (fit, a)) in fits.iter().zip(&asked).enumerate() {
        let slack = slacks.get(&fit.face).copied().unwrap_or(0.0);
        let inside = trimmed::is_trimmed(formed, fit.face);
        let face = read(formed, a, slack, inside)?;
        let along = face.uses.iter().map(|&(e, side, _)| (e, way(side)));
        read_faces.insert(at, along.collect());
        if fit.spans.is_none() {
            let [u, v] = face.on;
            let own = [
                own_spans(face.original.u_knots(), u),
                own_spans(face.original.v_knots(), v),
            ];
            chosen.insert(
                fit.face,
                Chosen {
                    at,
                    face,
                    own,
                    close: false,
                },
            );
        }
    }
    for c in chosen.values() {
        let spans = search(c, fits, limits.tolerance)?;
        if let Some(a) = asked.get_mut(c.at) {
            a.spans = spans;
        }
    }
    let links = links(&read_faces);
    let mut rounds = 1;
    loop {
        level(fits, &mut asked, &links);
        let refused = match edit_faces(body, &asked, limits) {
            Ok(made) => return Ok(made),
            Err(e) => e,
        };
        if rounds >= MOST_ROUNDS {
            return Err(refused);
        }
        rounds += 1;
        let before = asked.clone();
        match refused {
            EditRefusal::PastTolerance { face, .. } => {
                if let Some(c) = chosen.get(&face) {
                    more(&mut asked, c.at);
                }
            }
            EditRefusal::ContinuityLost { edge, .. } => {
                for f in faces_of(body, edge) {
                    if let Some(c) = chosen.get(&f) {
                        more(&mut asked, c.at);
                    }
                }
            }
            EditRefusal::HeldEdge { edge, .. } => {
                for f in faces_of(body, edge) {
                    let Some(c) = chosen.get_mut(&f) else {
                        continue;
                    };
                    closer(
                        c,
                        fits,
                        &mut asked,
                        edge,
                        body.tolerance.min(limits.tolerance),
                    )?;
                }
            }
            _ => return Err(refused),
        }
        if asked == before {
            return Err(refused);
        }
    }
}

/// The parameter the side `side` of a box runs along: 0 for u, 1 for v.
fn way(side: Boundary) -> usize {
    match side {
        Boundary::Bottom | Boundary::Top => 0,
        Boundary::Left | Boundary::Right => 1,
    }
}

/// The fewest spans of `c` within `tolerance` of the face's surface, how far its form is from it
/// counted.
fn search(c: &Chosen, fits: &[FaceFit], tolerance: f64) -> Result<[usize; 2], EditRefusal> {
    let degree = fits.get(c.at).ok_or(Error::Argument)?.degree;
    let p = &c.face;
    // what is left for the refit, so that `with_slack` of its bound is still within
    let left = tolerance * (1.0 - 8.0 * f64::EPSILON) - p.slack;
    let past = |bound: f64| EditRefusal::PastTolerance {
        face: fits.get(c.at).map_or(0, |f| f.face),
        bound: with_slack(bound, p.slack),
    };
    if left.is_nan() || left <= 0.0 {
        return Err(past(0.0));
    }
    let found = run(CALL, |k| {
        fewest_spans(k, &p.original, p.on, degree, left, REBUILD_MAX_SAMPLES).map(Ok::<_, Error>)
    })??;
    if found.within {
        Ok(found.spans)
    } else {
        Err(past(found.bound))
    }
}

/// Two faces of the call, by their index in it, each with the parameter their shared edge runs
/// along on it.
type Link = [(usize, usize); 2];

/// The edges two of the faces read share, each face's edges with the parameter each runs along.
fn links(faces: &BTreeMap<usize, Vec<(usize, usize)>>) -> Vec<Link> {
    let mut first: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut out = Vec::new();
    for (&at, uses) in faces {
        for &(edge, way) in uses {
            match first.get(&edge) {
                Some(&other) if other.0 != at => out.push([other, (at, way)]),
                Some(_) => {}
                None => {
                    first.insert(edge, (at, way));
                }
            }
        }
    }
    out
}

/// Gives the two faces of each link the larger of their span counts along it, where a face's
/// spans are chosen; round after round until nothing changes (a count passes at least one link a
/// round, so there are at most as many rounds as links, and one more).
fn level(fits: &[FaceFit], asked: &mut [FaceRebuild], links: &[Link]) {
    for _ in 0..=links.len() {
        let mut changed = false;
        for link in links {
            let most = link
                .iter()
                .filter_map(|&(at, way)| asked.get(at)?.spans.get(way).copied())
                .max()
                .unwrap_or(1);
            for &(at, way) in link {
                if fits.get(at).is_none_or(|f| f.spans.is_some()) {
                    continue;
                }
                if let Some(own) = asked.get_mut(at).and_then(|a| a.spans.get_mut(way)) {
                    changed |= *own < most;
                    *own = most.max(*own);
                }
            }
        }
        if !changed {
            return;
        }
    }
}

/// The faces of `body` edge `edge` bounds, once each.
fn faces_of(body: &Brep, edge: usize) -> BTreeSet<usize> {
    body.edges
        .get(edge)
        .into_iter()
        .flat_map(|e| &e.uses)
        .filter_map(|u| usize::try_from(u.face).ok())
        .collect()
}

/// A quarter more spans each way for the call's face `at`, at least one, as far as a refit goes.
fn more(asked: &mut [FaceRebuild], at: usize) {
    let Some(a) = asked.get_mut(at) else {
        return;
    };
    for (spans, degree) in a.spans.iter_mut().zip(a.degree) {
        let most = MAX_COUNT.saturating_sub(degree).max(1);
        *spans = spans
            .saturating_add((*spans >> 2).max(1))
            .min(most.max(*spans));
    }
}

/// Spans for `c` that may keep its edge `edge` where it is (module docs): along the edge the next
/// multiple of the surface's own; where they are one already, or the edge is no side of the
/// face's box, those of a search at `tolerance`; after that a quarter more.
fn closer(
    c: &mut Chosen,
    fits: &[FaceFit],
    asked: &mut [FaceRebuild],
    edge: usize,
    tolerance: f64,
) -> Result<(), EditRefusal> {
    let along = c.face.uses.iter().find(|u| u.0 == edge).map(|u| way(u.1));
    if let Some(way) = along {
        let own = c.own.get(way).copied().flatten().unwrap_or(1);
        let spans = asked.get_mut(c.at).and_then(|a| a.spans.get_mut(way));
        if let Some(spans) = spans {
            if let Some(up) = spans.checked_next_multiple_of(own) {
                if up != *spans && up <= MAX_COUNT {
                    *spans = up;
                    return Ok(());
                }
            }
        }
    }
    if c.close {
        more(asked, c.at);
        return Ok(());
    }
    c.close = true;
    let found = search(c, fits, tolerance)?;
    if let Some(a) = asked.get_mut(c.at) {
        for (spans, found) in a.spans.iter_mut().zip(found) {
            *spans = found.max(*spans);
        }
    }
    Ok(())
}
