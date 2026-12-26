//! Evaluation of a match that moves a face's own control points (`FeatureKind::SurfaceMatch` with
//! `align`, `kernel::align_surface`): the side of the face beside the target's edges goes onto
//! them at the order asked for, and the rest of the face, its name and its edges' names stay.

use super::*;
use crate::{BodyName, MatchAlign, MatchSpan};
use kernel::Continuity;
use kernel::api::align::{AlignSpan, SidePick, SurfaceAlign, SurfaceAligned};

/// A face a match moved, on which body, and how well it met its target before and after.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AlignedFace {
    pub body: BodyName,
    pub aligned: SurfaceAligned,
}

fn invalid(why: impl std::fmt::Display) -> DocError {
    DocError::Invalid(format!("Match Surface: {why}"))
}

/// The one face of `mb` at `picks`, or its only face when nothing is picked.
fn moved_face(mb: &ModelBody, picks: &[crate::FacePick]) -> Result<usize> {
    let mut found = None;
    for p in picks {
        let at = crate::appearance::one_face_at(mb, p.0).map_err(|held| invalid(crate::appearance::one_face_problem(&mb.name, p.0, &held)))?;
        if found.is_some_and(|f| f != at) {
            return Err(invalid("the picks are on different faces: match one face"));
        }
        found = Some(at);
    }
    match found {
        Some(face) => Ok(face),
        None if mb.body.face_count() == 1 => Ok(0),
        None => Err(invalid(format!("`{}` has several faces: pick the one to move", mb.name))),
    }
}

/// What the seam holds less than it was asked to, or a face folded over, in words for the
/// feature's warning.
fn note(order: Continuity, report: &SurfaceAligned) -> Option<String> {
    if !report.holds {
        let s = report.after;
        let mut off = format!("{:.6} mm apart", s.gap_mm);
        if order >= Continuity::G1 {
            off = format!("{off}, {:.4}° off tangent", s.angle_deg);
        }
        if order >= Continuity::G2 {
            off = format!("{off}, {:.6}/mm off in curvature", s.curvature);
        }
        return Some(format!("the seam is not {} all along: at most {off}", order.code()));
    }
    (report.folds == Some(true))
        .then(|| "the moved face lies folded back over its target: its other sides are on the same side of the seam as the target's face".into())
}

/// `SurfaceMatch` with `align`.
pub(super) fn eval(f: &Feature, st: &mut ModelState, warning: &mut Option<String>) -> Result<()> {
    let FeatureKind::SurfaceMatch { body, faces, target, edges, order, align: Some(MatchAlign { side, rows, span, both }) } = &f.kind else {
        return Err(invalid("not a match that moves control points"));
    };
    let find = |name: &BodyName| st.bodies.iter().position(|b| &b.name == name).ok_or_else(|| DocError::Unknown(format!("body `{name}`")));
    let i = find(body)?;
    let j = if target == body { None } else { Some(find(target)?) };
    let Some(mb) = st.bodies.get(i).cloned() else { return Err(DocError::Invalid("body".into())) };
    let onto = j.and_then(|j| st.bodies.get(j).cloned());
    if edges.is_empty() {
        return Err(invalid("pick a chain of the target's edges"));
    }
    let pick = SidePick { face: moved_face(&mb, faces)?, edge: side.map(|p| p.0) };
    let how = SurfaceAlign {
        order: *order,
        rows: rows.map(|n| usize::try_from(n).unwrap_or(usize::MAX)),
        span: match span {
            MatchSpan::Whole => AlignSpan::Whole,
            MatchSpan::Beside => AlignSpan::Beside,
            MatchSpan::Part(part) => AlignSpan::Part(*part),
        },
        both: *both,
    };
    let (made, second, reports) = kernel::align_surface(&mb.body, &pick, onto.as_ref().map(|t| &t.body), &crate::plain(edges), &how)?;
    let mut notes: Vec<String> = warning.take().into_iter().collect();
    notes.extend(reports.iter().filter_map(|r| note(*order, r)));
    if !notes.is_empty() {
        *warning = Some(notes.join("; "));
    }
    // The kernel's history maps every face and edge to the one it was, so each body keeps its
    // names.
    let remade = mb.remade(mb.traced().then(made));
    if let Some(slot) = st.bodies.get_mut(i) {
        *slot = remade;
    }
    if let (Some(j), Some(onto), Some(second)) = (j, onto, second) {
        let remade = onto.remade(onto.traced().then(second));
        if let Some(slot) = st.bodies.get_mut(j) {
            *slot = remade;
        }
    }
    let on = [body, target].into_iter().cloned();
    st.aligns.insert(f.id, on.zip(reports).map(|(body, aligned)| AlignedFace { body, aligned }).collect());
    Ok(())
}
