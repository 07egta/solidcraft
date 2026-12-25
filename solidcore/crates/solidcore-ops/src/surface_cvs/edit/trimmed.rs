//! [`super::edit_faces`]' faces trimmed inside their boxes: a face with holes, or with an edge
//! that is no side of a box of its surface's parameters.
//!
//! Such a face is refitted over its box on the same parameters, so its loops keep their pcurves
//! and only its edges' curves need judging. For each edge of a picked face, in this order:
//! - **held**: the curve it has is proved within the body's tolerance of every refitted surface
//!   it bounds, at every parameter of its pcurves there ([`certified_lift`]). The edge stays
//!   exactly where it is, whatever else it bounds; its stored tolerance is raised to the proved
//!   distance where that is more. A plane's refit is the plane, so all of a plane's edges are.
//! - **free** (one use) and **seam** (both uses on one face): the curve is made again as the
//!   image of its pcurve on the refitted surface, proved within the body's tolerance of that
//!   image for each of its uses. A seam that runs along two opposite sides of the box has the
//!   refit's two rows there made one first.
//! - **followed** (between two faces): nothing in the parameters says where the two surfaces now
//!   meet, so the kernel's local operation cuts the refitted surfaces and their neighbours to one
//!   another again ([`local_operation_simple`]), which takes a closed solid. Its faces and edges
//!   come back one for one or the edit is refused, naming an edge that could not be held.
//!
//! A vertex moves only where every edge it ends was made again.

use std::collections::{BTreeMap, BTreeSet};

use solidcore::curve::curve::{Curve, CurveKind};
use solidcore::curve::from_parameters::{from_parameters, record_of, uv_trim_on_edge};
use solidcore::geom::extent1d::Extent1d;
use solidcore::geom::tol::ZONE_TOL_3D;
use solidcore::kernel::Kernel;
use solidcore::nurbs::b_spline_surface::BSplineSurface;
use solidcore::nurbs::crv_basic::Boundary;
use solidcore::nurbs::srf_basic::Surface as NurbSurface;
use solidcore::offset::offset_executive::p2::local_operation_simple;
use solidcore::surface::surface::exact_pieces::certified_lift;
use solidcore::surface::surface::Surface;
use solidcore_record::brep::{self, Brep, Loop};

use super::super::{side_in, solid_verdict, stays_solid};
use super::{
    certificates, edge_orders, fitted, kept_continuity, read, row_of, seam_orders, set_row,
    spline_of, with_slack, EdgeEdited, EdgeKind, EditLimits, EditRefusal, EditReport, FaceEdited,
    FaceRebuild, NetShape, Picked, ANGLE_ONLY, CALL,
};
use crate::body::Body;
use crate::error::status;
use crate::history::{recorded, FaceOrigin, History, Made};
use crate::session::{run, with_body};
use crate::Error;

/// Whether face `face` of `body` (on a B-spline surface) is trimmed inside its box: no one loop
/// round the four sides of it.
pub(super) fn is_trimmed(body: &Brep, face: usize) -> bool {
    body.faces.get(face).is_some_and(|f| {
        matches!(
            f.surface,
            brep::Surface::Spline { .. } | brep::Surface::RationalSpline { .. }
        ) && f.nurbs.is_none()
            && super::super::sided_loop(f).is_err()
    })
}

/// An edge of a picked face after the refit.
enum Judged {
    /// Its curve is within this of every refitted surface it bounds.
    Held(f64),
    /// Its curve made again on the refitted surface, with its ends and the proved distance.
    Again(Box<Remade>),
    /// Between two faces, and no longer on the refitted one: it must be cut again.
    Cut,
}

/// An edge's curve made again.
struct Remade {
    curve: brep::Curve,
    nurbs: Option<brep::Curve>,
    ends: [[f64; 3]; 2],
    bound: f64,
}

/// `body` with each of `edits`' faces, trimmed inside its box, refitted (module docs).
///
/// # Errors
/// As [`super::edit_faces`].
pub(super) fn edit(
    body: &Brep,
    edits: &[FaceRebuild],
    slacks: &BTreeMap<usize, f64>,
    limits: &EditLimits,
) -> Result<(Brep, EditReport), EditRefusal> {
    let mut picked: BTreeMap<usize, Picked> = BTreeMap::new();
    for asked in edits {
        let slack = slacks.get(&asked.face).copied().unwrap_or(0.0);
        picked.insert(asked.face, read(body, asked, slack, true)?);
    }
    certificates(&picked, |p| {
        let [u, v] = &p.knots;
        [u.as_slice(), v.as_slice()]
    })?;
    let touched: Vec<usize> = body
        .edges
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.uses
                .iter()
                .any(|u| usize::try_from(u.face).is_ok_and(|f| picked.contains_key(&f)))
        })
        .map(|(i, _)| i)
        .collect();
    let seams = seams(body, &picked, &touched)?;
    for (&f, p) in &mut picked {
        p.fit = fitted(p)?;
        // a closed face's two rows made one, so its seam stays one curve
        for &(_, _, s1, s2) in seams.iter().filter(|s| s.1 == f) {
            let row = row_of(&p.fit, s1).map_err(status)?;
            set_row(&mut p.fit, s2, &row).map_err(status)?;
        }
        let (original, fit) = (&p.original, &p.fit);
        let bound = run(CALL, |k| {
            solidcore::nurbs::srf_rebuild::refit_distance(k, original, fit).map(Ok::<f64, Error>)
        })??;
        let bound = with_slack(bound, p.slack);
        if bound.is_nan() || bound > limits.tolerance {
            return Err(EditRefusal::PastTolerance { face: f, bound });
        }
        p.bound = bound;
    }
    let (before_body, before_order) = Body::from_record(body, true)?;
    let was_solid = solid_verdict(&before_body)?;
    let judged = judge(body, &picked, &touched)?;
    let cut = touched
        .iter()
        .find(|e| matches!(judged.get(e), Some(Judged::Cut)))
        .copied();
    let (out, moved) = match cut {
        None => in_place(body, &picked, judged)?,
        Some(edge) => {
            let refused = EditRefusal::HeldEdge {
                edge,
                neighbour: neighbour(body, edge, &picked),
            };
            if !was_solid {
                return Err(refused);
            }
            cut_again(body, &picked, &touched)?.ok_or(refused)?
        }
    };
    let (after_body, after_order) = Body::from_record(&out, true)?;
    stays_solid(was_solid, &after_body)?;
    let two_faced: Vec<usize> = touched
        .iter()
        .copied()
        .filter(|&e| {
            body.edges
                .get(e)
                .is_some_and(|e| matches!(e.uses.as_slice(), [a, b] if a.face != b.face))
        })
        .collect();
    let t = limits.keep.unwrap_or(ANGLE_ONLY);
    let edges_after = edge_orders(&after_body, &after_order, &two_faced, t)?;
    let seams_after = seam_orders(&picked, &seams, t, |p| &p.fit)?;
    if limits.keep.is_some() {
        kept_continuity(
            &edge_orders(&before_body, &before_order, &two_faced, t)?,
            &edges_after,
        )?;
        kept_continuity(
            &seam_orders(&picked, &seams, t, |p| &p.original)?,
            &seams_after,
        )?;
    }
    let mut report = EditReport::default();
    for asked in edits {
        let p = picked.get(&asked.face).ok_or(Error::Argument)?;
        report.faces.push(FaceEdited {
            face: asked.face,
            before: p.before,
            after: NetShape {
                degree: [p.fit.p(), p.fit.q()],
                count: [p.fit.n().saturating_add(1), p.fit.m().saturating_add(1)],
            },
            bound: p.bound,
        });
    }
    for (edge, kind, moved_at_most) in moved {
        report.edges.push(EdgeEdited {
            edge,
            kind,
            moved_at_most,
            angle_after_deg: edges_after
                .get(&edge)
                .or_else(|| seams_after.get(&edge))
                .map(|&(_, angle)| angle),
        });
    }
    Ok((out, report))
}

/// The face on the other side of `edge` from a picked face: one not picked where there is one.
fn neighbour(body: &Brep, edge: usize, picked: &BTreeMap<usize, Picked>) -> usize {
    let faces: Vec<usize> = body
        .edges
        .get(edge)
        .map(|e| {
            e.uses
                .iter()
                .filter_map(|u| usize::try_from(u.face).ok())
                .collect()
        })
        .unwrap_or_default();
    faces
        .iter()
        .copied()
        .find(|f| !picked.contains_key(f))
        .or_else(|| faces.last().copied())
        .unwrap_or_default()
}

/// The seams of the picked faces that run along two opposite sides of their boxes: the edge, the
/// face and the two sides.
#[allow(clippy::type_complexity)]
fn seams(
    body: &Brep,
    picked: &BTreeMap<usize, Picked>,
    touched: &[usize],
) -> Result<Vec<(usize, usize, Boundary, Boundary)>, EditRefusal> {
    let mut out = Vec::new();
    for &e in touched {
        let edge = body.edges.get(e).ok_or(Error::Argument)?;
        let [a, b] = edge.uses.as_slice() else {
            continue;
        };
        if a.face != b.face {
            continue;
        }
        let f = usize::try_from(a.face).map_err(|_| Error::Argument)?;
        let Some(p) = picked.get(&f) else {
            continue;
        };
        let side = |u: &brep::EdgeUseRef| pcurve_of(body, u).and_then(|c| side_in(p.on, c));
        if let (Some(s1), Some(s2)) = (side(a), side(b)) {
            if matches!(
                (s1, s2),
                (Boundary::Left, Boundary::Right)
                    | (Boundary::Right, Boundary::Left)
                    | (Boundary::Bottom, Boundary::Top)
                    | (Boundary::Top, Boundary::Bottom)
            ) {
                out.push((e, f, s1, s2));
            }
        }
    }
    Ok(out)
}

/// The pcurve of the edge use `at` names.
fn pcurve_of<'a>(body: &'a Brep, at: &brep::EdgeUseRef) -> Option<&'a brep::Curve2> {
    let f = body.faces.get(usize::try_from(at.face).ok()?)?;
    let Loop::Edges { edges } = f.loops.get(usize::try_from(at.r#loop).ok()?)? else {
        return None;
    };
    edges
        .get(usize::try_from(at.position).ok()?)
        .map(|u| &u.pcurve)
}

/// The refit of a picked face as the kernel's surface.
fn surface_of(fit: &NurbSurface) -> Surface {
    Surface::from(BSplineSurface::from_gw_nurb(fit))
}

/// Each edge of `touched` judged on the refitted surfaces (module docs).
fn judge(
    body: &Brep,
    picked: &BTreeMap<usize, Picked>,
    touched: &[usize],
) -> Result<BTreeMap<usize, Judged>, EditRefusal> {
    let surfaces: BTreeMap<usize, Surface> = picked
        .iter()
        .map(|(&f, p)| (f, surface_of(&p.fit)))
        .collect();
    let mut out = BTreeMap::new();
    for &e in touched {
        let edge = body.edges.get(e).ok_or(Error::Argument)?;
        let mut on = Vec::new();
        let mut faces: BTreeSet<u32> = BTreeSet::new();
        for u in &edge.uses {
            faces.insert(u.face);
            let f = usize::try_from(u.face).map_err(|_| Error::Argument)?;
            if let Some(s) = surfaces.get(&f) {
                on.push((s, pcurve_of(body, u).ok_or(Error::Argument)?));
            }
        }
        let one_face = faces.len() == 1;
        let judged = run(CALL, |k| {
            judge_one(k, edge, &on, one_face, body.tolerance).map(Ok::<_, Error>)
        })??;
        out.insert(e, judged);
    }
    Ok(out)
}

/// Edge `edge` with its uses `on` the refitted surfaces, all of one face for `one_face`, judged
/// within `tol`.
fn judge_one(
    k: &Kernel,
    edge: &brep::Edge,
    on: &[(&Surface, &brep::Curve2)],
    one_face: bool,
    tol: f64,
) -> solidcore::Result<Judged> {
    let bad = |_| solidcore::SolidError::invalid_input(CALL, "an edge's curve is not read");
    let record = solidcore_convert::curve(edge.parameters()).map_err(bad)?;
    let own = from_parameters(k, &record, edge.interval)?;
    let mut trims = Vec::new();
    for &(s, pcurve) in on {
        let uv = uv_trim_on_edge(
            &solidcore_convert::curve2(pcurve),
            edge.interval,
            &own.interval,
            [1.0, 1.0],
        )?;
        trims.push((s, uv));
    }
    if let Some(bound) = within(k, &trims, &own.curve, own.interval, tol)? {
        return Ok(Judged::Held(bound));
    }
    let Some((s, uv)) = trims.first().filter(|_| one_face) else {
        return Ok(Judged::Cut);
    };
    let lifted = s
        .lift_curve_matching_parameterization(
            k,
            &s.natural_uv_domain_with_nurb(k)?,
            uv,
            &own.interval,
            ZONE_TOL_3D,
            false,
        )?
        .curve;
    let Some(bound) = within(k, &trims, &lifted, own.interval, tol)? else {
        return Ok(Judged::Cut);
    };
    let made = record_of(k, &lifted, &own.interval)?;
    let same = [own.interval.min(), own.interval.max()]
        .iter()
        .zip(&made.interval)
        .all(|(a, b)| a == b);
    if !same || matches!(lifted.kind(), CurveKind::Line(_)) {
        return Ok(Judged::Cut);
    }
    let ends = [own.interval.min(), own.interval.max()].map(|t| lifted.evaluate_point(k, t));
    let [a, b] = ends;
    let (a, b) = (a?, b?);
    let curve = |c| solidcore_convert::record_curve(c).map_err(bad);
    Ok(Judged::Again(Box::new(Remade {
        curve: curve(made.curve)?,
        nurbs: made.nurbs.map(curve).transpose()?,
        ends: [[a.x, a.y, a.z], [b.x, b.y, b.z]],
        bound,
    })))
}

/// The proved bound of how far `curve` is from the image of each trim of `trims` on its surface,
/// at the same parameters; `None` where one is not proved within `tol`.
fn within(
    k: &Kernel,
    trims: &[(&Surface, Curve)],
    curve: &Curve,
    interval: Extent1d,
    tol: f64,
) -> solidcore::Result<Option<f64>> {
    let mut worst = 0.0_f64;
    for (s, uv) in trims {
        match certified_lift(k, s, uv, curve, interval, tol) {
            Ok(bound) => worst = worst.max(bound),
            Err(e) if e.is_unported_or_cancelled() => return Err(e),
            Err(_) => return Ok(None),
        }
    }
    Ok(Some(worst))
}

/// What became of each edge: its index, its kind and the most it moved.
type Moved = Vec<(usize, EdgeKind, f64)>;

/// `body` with the picked faces on their refits, its topology and pcurves as they are, and the
/// edges `judged` made again on them (module docs).
fn in_place(
    body: &Brep,
    picked: &BTreeMap<usize, Picked>,
    judged: BTreeMap<usize, Judged>,
) -> Result<(Brep, Moved), EditRefusal> {
    let mut out = body.clone();
    for (&f, p) in picked {
        let face = out.faces.get_mut(f).ok_or(Error::Argument)?;
        face.surface = spline_of(&p.fit);
        face.nurbs = None;
    }
    let again: BTreeSet<usize> = judged
        .iter()
        .filter(|(_, j)| matches!(j, Judged::Again(_)))
        .map(|(&e, _)| e)
        .collect();
    // the vertices every edge of which is made again
    let mut free: BTreeSet<u32> = BTreeSet::new();
    let mut fixed: BTreeSet<u32> = BTreeSet::new();
    for (i, e) in body.edges.iter().enumerate() {
        if again.contains(&i) {
            free.extend(e.vertices);
        } else {
            fixed.extend(e.vertices);
        }
    }
    let mut moved = Vec::new();
    for (e, j) in judged {
        let edge = out.edges.get_mut(e).ok_or(Error::Argument)?;
        match j {
            Judged::Held(bound) => {
                edge.tolerance = edge.tolerance.max(bound);
                moved.push((e, EdgeKind::Held, 0.0));
            }
            Judged::Again(made) => {
                edge.curve = made.curve;
                edge.nurbs = made.nurbs;
                edge.tolerance = edge.tolerance.max(made.bound);
                for (v, end) in edge.vertices.iter().zip(made.ends) {
                    let vertex = usize::try_from(*v)
                        .ok()
                        .and_then(|i| out.vertices.get_mut(i))
                        .ok_or(Error::Argument)?;
                    if free.contains(v) && fixed.insert(*v) {
                        vertex.point = end;
                    }
                    // the distance, each of its few roundings up
                    let gap = vertex
                        .point
                        .iter()
                        .zip(end)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                        .sqrt()
                        * (1.0 + 8.0 * f64::EPSILON);
                    vertex.tolerance = vertex.tolerance.max(gap);
                }
                let (kind, most) = {
                    let faces: Vec<usize> = edge
                        .uses
                        .iter()
                        .filter_map(|u| usize::try_from(u.face).ok())
                        .collect();
                    let kind = if faces.len() > 1 {
                        EdgeKind::Seam
                    } else {
                        EdgeKind::Free
                    };
                    let most = faces
                        .iter()
                        .filter_map(|f| picked.get(f))
                        .fold(0.0_f64, |m, p| m.max(p.bound));
                    (kind, most)
                };
                moved.push((e, kind, most));
            }
            Judged::Cut => return Err(EditRefusal::Argument("an edge to cut kept in place")),
        }
    }
    Ok((out, moved))
}

/// `body` (a closed solid) with the picked faces on their refits, those and the faces round them
/// cut to one another again by the kernel's local operation; `None` where it does not give the
/// body's own faces and edges back, one for one.
fn cut_again(
    body: &Brep,
    picked: &BTreeMap<usize, Picked>,
    touched: &[usize],
) -> Result<Option<(Brep, Moved)>, EditRefusal> {
    let (kb, order) = Body::from_record(body, true)?;
    let mut faces = Vec::new();
    let mut surfaces = Vec::new();
    for (&f, p) in picked {
        faces.push(crate::order::face(&order, f)?);
        surfaces.push(surface_of(&p.fit));
    }
    let moved: Vec<usize> = picked.keys().copied().collect();
    let made = recorded(&kb, &order, Made::Local { moved: &moved }, || {
        with_body(CALL, &kb, |k, b| {
            local_operation_simple(k, b, &faces, surfaces).map(Ok::<(), Error>)
        })?
    });
    let history = match made {
        Ok(h) => h,
        Err(e @ (Error::Cancelled | Error::OutOfFuel { .. })) => return Err(e.into()),
        Err(_) => return Ok(None),
    };
    let (made, _) = kb.to_record()?;
    let Some(out) = back_in_order(body, &made, &history) else {
        return Ok(None);
    };
    let mut moved = Vec::new();
    for &e in touched {
        let uses = body.edges.get(e).map_or(&[][..], |e| &e.uses);
        let most = uses
            .iter()
            .filter_map(|u| picked.get(&usize::try_from(u.face).ok()?))
            .fold(0.0_f64, |m, p| m.max(p.bound));
        moved.push((e, EdgeKind::Followed, most));
    }
    Ok(Some((out, moved)))
}

/// `made`, the record of `body` after an edit whose history is `history`, with its faces, edges
/// and vertices in `body`'s order; `None` where they are not `body`'s own, one for one.
///
/// A face or edge is the one its history names. A vertex is the one that ends the same edges;
/// where two do (both ends of one or more edges between the same two vertices), the nearest.
fn back_in_order(body: &Brep, made: &Brep, history: &History) -> Option<Brep> {
    let faces = one_for_one(
        history.faces.iter().map(|f| match f.origins.as_slice() {
            [FaceOrigin::Face(j)] => Some(*j),
            _ => None,
        }),
        body.faces.len(),
    )?;
    let edges = one_for_one(
        history.edges.iter().map(|t| match t.as_slice() {
            [j] => Some(*j),
            _ => None,
        }),
        body.edges.len(),
    )?;
    let own: Vec<u32> = (0..u32::try_from(body.edges.len()).ok()?).collect();
    // the vertices of `body` by the edges they end: at most both ends of an edge end the same
    let mut was: BTreeMap<Vec<u32>, Vec<usize>> = BTreeMap::new();
    for (i, ends) in ends_of(body, &own)?.into_iter().enumerate() {
        let like = was.entry(ends).or_default();
        like.push(i);
        if like.len() > 2 {
            return None;
        }
    }
    let mut to: Vec<Option<usize>> = Vec::new();
    for (vertex, ends) in made.vertices.iter().zip(ends_of(made, &edges.to)?) {
        let far = |i: usize| {
            body.vertices.get(i).map_or(f64::INFINITY, |b| {
                b.point
                    .iter()
                    .zip(&vertex.point)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
            })
        };
        let like = was.get_mut(&ends)?;
        let nearest = like
            .iter()
            .copied()
            .min_by(|&a, &b| far(a).total_cmp(&far(b)))?;
        like.retain(|&i| i != nearest);
        to.push(Some(nearest));
    }
    let vertices = one_for_one(to.into_iter(), body.vertices.len())?;
    let mut out = made.clone();
    out.faces = faces.permuted(&made.faces)?;
    out.edges = edges.permuted(&made.edges)?;
    out.vertices = vertices.permuted(&made.vertices)?;
    for f in &mut out.faces {
        for l in &mut f.loops {
            match l {
                Loop::Edges { edges: uses } => {
                    for u in uses {
                        u.edge = edges.of(u.edge)?;
                    }
                }
                Loop::Vertex { vertex } => *vertex = vertices.of(*vertex)?,
            }
        }
    }
    for e in &mut out.edges {
        for v in &mut e.vertices {
            *v = vertices.of(*v)?;
        }
        for u in &mut e.uses {
            u.face = faces.of(u.face)?;
        }
    }
    for s in &mut out.shells {
        match s {
            brep::Shell::Faces { faces: on, wires } => {
                for f in on {
                    f.face = faces.of(f.face)?;
                }
                for e in wires {
                    *e = edges.of(*e)?;
                }
            }
            brep::Shell::Wire { edges: on } => {
                for e in on {
                    *e = edges.of(*e)?;
                }
            }
            brep::Shell::Vertex { vertex } => *vertex = vertices.of(*vertex)?,
        }
    }
    Some(out)
}

/// Where each item of a list goes in another of the same length, one for one.
struct Order {
    to: Vec<u32>,
}

impl Order {
    /// Where item `i` goes.
    fn of(&self, i: u32) -> Option<u32> {
        self.to.get(usize::try_from(i).ok()?).copied()
    }

    /// `items` in the other list's order.
    fn permuted<T: Clone>(&self, items: &[T]) -> Option<Vec<T>> {
        let mut from: Vec<(u32, &T)> = self.to.iter().copied().zip(items).collect();
        from.sort_by_key(|&(to, _)| to);
        (from.len() == items.len()).then(|| from.into_iter().map(|(_, x)| x.clone()).collect())
    }
}

/// The order `to` gives, if it names each of `0..count` once.
fn one_for_one(to: impl Iterator<Item = Option<usize>>, count: usize) -> Option<Order> {
    let to: Vec<u32> = to
        .map(|x| x.and_then(|x| u32::try_from(x).ok()))
        .collect::<Option<_>>()?;
    let once: BTreeSet<u32> = to.iter().copied().collect();
    let whole = to.len() == count
        && once.len() == count
        && once
            .last()
            .is_none_or(|&l| usize::try_from(l).is_ok_and(|l| l < count));
    whole.then_some(Order { to })
}

/// For each vertex of `body`, the edges it ends by `named`'s names for them, in order (a closed
/// edge twice).
fn ends_of(body: &Brep, named: &[u32]) -> Option<Vec<Vec<u32>>> {
    let mut out: Vec<Vec<u32>> = body.vertices.iter().map(|_| Vec::new()).collect();
    for (e, &name) in body.edges.iter().zip(named) {
        for &v in &e.vertices {
            out.get_mut(usize::try_from(v).ok()?)?.push(name);
        }
    }
    for v in &mut out {
        v.sort_unstable();
    }
    Some(out)
}
