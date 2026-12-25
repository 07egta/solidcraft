//! A surface's boundary matched to a boundary of another surface: the control rows next to the
//! boundary moved so the two meet in position (G0), tangent plane (G1), normal curvature
//! across the seam (G2) or that curvature's rate (G3). Or matched to its own mirror image in a plane ([`match_plane`]): the
//! boundary put on the plane and the next row square to it, so a half surface and its mirror
//! meet as one smooth surface.
//!
//! Not upstream. The surface is a clamped B-spline surface, its boundary one side of its
//! parameter rectangle. Everything is worked on the surface turned so its boundary is `u = umin` (`swap_uv`
//! and a reversal of u), and turned back after.
//!
//! The match itself, to a boundary or to any other edge, is [`match_rim`]'s (the module
//! `rim`: the row solve, the refinement and the measure); [`match_boundary`] is that match with
//! a whole boundary of a B-spline surface as the target and [`SeamJumps::fine`] as the seam to
//! reach between the stations, reporting the seam at the stations, where the solve is exact.
//! [`match_both`] moves both boundaries to the mean of the two.

#![allow(clippy::neg_cmp_op_on_partial_ord)] // NaN-refusing tests

use crate::error::{Result, SolidError};
use crate::math::det;
use crate::math::{Vec3, EFF_ZERO};
use crate::nurbs::crv_basic::{Boundary, Curve};
use crate::nurbs::crv_fit::p1::interp_given_params;
use crate::nurbs::crv_match::SeamJumps;
use crate::nurbs::knots::{KnotVector, Side};
use crate::nurbs::math::CPoint;
use crate::nurbs::srf_basic::{Direction, Surface};
use crate::nurbs::srf_tool::p1::insert_knot;
use crate::nurbs::srf_tool::p2::elevate_degree;

mod rim;
pub use rim::{
    match_both, match_rim, BoundaryRim, MatchedBoth, MatchedRim, Rim, RimPoint, SideMove,
};

const OP: &str = "nurbs::srf_match::match_boundary";

/// The most knots of the target inserted along the boundary.
const MAX_INSERTED: usize = 64;
/// The most halvings of the first span across the boundary.
const MAX_HALVINGS: usize = 8;
/// The most rows from a boundary a match moves.
pub const MAX_ROWS: usize = 8;

/// The continuity a matched boundary, or a curve's aligned end
/// ([`crate::nurbs::crv_match`]), meets its target with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MatchOrder {
    /// In position.
    G0,
    /// In position and tangent plane.
    G1,
    /// In position, tangent plane and normal curvature across the seam.
    G2,
    /// In position, tangent plane, normal curvature across the seam and its rate of change.
    G3,
}

impl MatchOrder {
    /// The order, 0 to 3.
    #[must_use]
    pub const fn order(self) -> usize {
        match self {
            MatchOrder::G0 => 0,
            MatchOrder::G1 => 1,
            MatchOrder::G2 => 2,
            MatchOrder::G3 => 3,
        }
    }
}

/// How far the change of a match reaches into the surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchRows {
    /// The rows from the boundary that may move, 1 to [`MAX_ROWS`], at least the order plus one.
    pub rows: usize,
    /// Each row beyond those the order fixes moves by this share of the row before it's move,
    /// 0 to 1.
    pub blend: f64,
}

/// A seam measured at the stations: the largest of each measure over them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeamBounds {
    /// The gap between the boundary and the target's boundary.
    pub gap: f64,
    /// The angle between the two surfaces' normals, radians (0 to pi / 2: normals are lines).
    pub angle: f64,
    /// The jump of the normal curvature across the seam, in the surface's direction across.
    pub curvature: f64,
}

/// A matched surface: the surface (refined as the match needed), the seam before and after,
/// and how far each of the first rows from the boundary moved (the largest move of a control
/// point of the row; 0 for a row that did not move).
#[derive(Clone, Debug, PartialEq)]
pub struct Matched {
    /// The surface, its boundary matched.
    pub surface: Surface,
    /// The seam before the match (on the refined surface: the same shape).
    pub before: SeamBounds,
    /// The seam after.
    pub after: SeamBounds,
    /// The largest move of a control point of each row from the boundary.
    pub moved: [f64; MAX_ROWS],
}

fn invalid(reason: &'static str) -> SolidError {
    SolidError::invalid_input(OP, reason)
}

/// `srf` with the control rows next to its boundary `side` moved so it meets boundary
/// `target_side` of `target` at `order`, at most `how.rows` rows moving, the change spread by
/// `how.blend`; refined first where its knots cannot carry the target ([`match_rim`]).
///
/// # Errors
/// As [`match_rim`] and [`BoundaryRim::new`].
pub fn match_boundary(
    srf: &Surface,
    side: Boundary,
    target: &Surface,
    target_side: Boundary,
    order: MatchOrder,
    how: MatchRows,
) -> Result<Matched> {
    let rim = BoundaryRim::beside(target, target_side, srf, side)?;
    let within = SeamJumps::fine(rim::size_of(&rim)?);
    let m = match_rim(srf, side, &rim, order, how, &within)?;
    let bounds = |j: SeamJumps| SeamBounds {
        gap: j.gap,
        angle: j.angle,
        curvature: j.curvature,
    };
    Ok(Matched {
        surface: m.surface,
        before: bounds(m.before),
        after: bounds(m.at_stations),
        moved: m.moved,
    })
}

/// Boundary `side` of the clamped surface `s` as a curve, run up its parameter: its boundary row
/// on the surface's knots along it.
///
/// # Errors
/// `InvalidInput` for an unclamped surface; those of [`Curve::new`].
pub fn boundary_curve(s: &Surface, side: Boundary) -> Result<Curve> {
    if !clamped(s) {
        return Err(invalid("an unclamped surface or target"));
    }
    let turned = to_left(s, side)?;
    Curve::new(
        turned.row(0)?.to_vec(),
        turned.q(),
        turned.v_knots().to_vec(),
    )
}

// ---- a boundary matched to its own mirror ----------------------------------------------------

/// `srf` with the control rows next to its boundary `side` moved so it meets its own mirror
/// image in the plane through `origin` with normal `normal` at `order`, at most `how.rows` rows
/// moving, the change spread by `how.blend`. The module notes' turning and refinement across the
/// boundary apply; the rows are set column by column, so the seam holds all along the boundary,
/// not only at stations:
/// - G0: the boundary row put on the plane (each control point moved along the normal);
/// - G1: the next row put square to the plane behind it (each control point at its column's
///   boundary point plus its old offset along the normal), so the derivative across the
///   boundary is along the normal and the mirror's is its continuation;
/// - G2: as G1. A surface whose derivative across the boundary is square to the mirror plane is
///   curvature continuous with its mirror there: the mirror's second derivative across differs
///   from the surface's only along the plane's normal, which lies in their shared tangent plane.
///
/// The seam with the mirror is measured at the stations (the boundary's Greville abscissae),
/// before and after: the gap is the boundary's distance from the plane, the angle the one
/// between the surface's normal and its mirror's, the curvature the jump of the normal
/// curvature across.
///
/// # Errors
/// `InvalidInput` for a normal of no length, a boundary that does not leave the plane to one
/// side (a column whose next control point is on the plane, or columns leaving to both sides:
/// such a surface folds onto its mirror or crosses it), rows outside 1..=3 or below the rows
/// the order fixes (1 for G0, 2 otherwise), a blend outside 0..=1, a rational or unclamped
/// surface; those of the refinement and the evaluations.
pub fn match_plane(
    srf: &Surface,
    side: Boundary,
    origin: Vec3,
    normal: Vec3,
    order: MatchOrder,
    how: MatchRows,
) -> Result<Matched> {
    let k = order.order().min(1);
    if !(1..=3).contains(&how.rows) || how.rows < k + 1 {
        return Err(invalid(
            "the rows that move are 1 to 3, and at least the rows the order fixes",
        ));
    }
    if !(how.blend.is_finite() && (0.0..=1.0).contains(&how.blend)) {
        return Err(invalid("a blend factor is between 0 and 1"));
    }
    if srf.is_rational() || !clamped(srf) {
        return Err(invalid("a rational or unclamped surface"));
    }
    let n = normal
        .unitize()
        .map_err(|_| invalid("the plane's normal has no length"))?;
    let turned = to_left(srf, side)?;
    let mut s = halve_across(raise_across(turned, k)?, how.rows)?;
    let plane = Mirror { origin, normal: n };
    let before = plane.measure(&s)?;

    let old: Vec<Vec<Vec3>> = (0..how.rows).map(|i| row(&s, i)).collect::<Result<_>>()?;
    let mut new: Vec<Vec<Vec3>> = old.clone();
    // G0: each boundary control point onto the plane, along the normal
    let row0: Vec<Vec3> = row_of(&old, 0)?
        .iter()
        .map(|p| *p - n * n.dot(*p - origin))
        .collect();
    set_moved(&mut new, &old, 0, row0)?;
    if k >= 1 {
        // G1: each next control point square to the plane behind its boundary point, at its
        // old offset along the normal; the offsets leave the plane to one side
        let offsets = zip_with(row_of(&old, 1)?, row_of(&old, 0)?, |a, b| a - b)?;
        let along: Vec<f64> = offsets.iter().map(|d| n.dot(*d)).collect();
        let reach = offsets.iter().map(|d| d.length()).fold(0.0, f64::max);
        let leaves = |d: f64| d.abs() > EFF_ZERO * (1.0 + reach);
        let one_side = along.iter().all(|&d| leaves(d) && d > 0.0)
            || along.iter().all(|&d| leaves(d) && d < 0.0);
        if !one_side {
            return Err(invalid(
                "the boundary does not leave the mirror plane to one side",
            ));
        }
        let row1: Vec<Vec3> = row_of(&new, 0)?
            .iter()
            .zip(&along)
            .map(|(p, d)| *p + n * *d)
            .collect();
        set_moved(&mut new, &old, 1, row1)?;
        spread(&mut new, &old, 2, how)?;
    } else {
        spread(&mut new, &old, 1, how)?;
    }

    s = with_rows(&s, &new)?;
    let after = plane.measure(&s)?;
    let mut moved = [0.0; MAX_ROWS];
    for (i, m) in moved.iter_mut().enumerate() {
        if let (Some(a), Some(b)) = (old.get(i), new.get(i)) {
            *m = a
                .iter()
                .zip(b)
                .map(|(x, y)| (*y - *x).length())
                .fold(0.0, f64::max);
        }
    }
    Ok(Matched {
        surface: from_left(s, side)?,
        before,
        after,
        moved,
    })
}

/// A mirror plane: a point on it and its unit normal.
struct Mirror {
    origin: Vec3,
    normal: Vec3,
}

impl Mirror {
    /// `v` reflected in the plane (a direction: the plane's point does not enter).
    fn reflect(&self, v: Vec3) -> Vec3 {
        v - self.normal * (2.0 * self.normal.dot(v))
    }

    /// The seam between `s`'s boundary (turned) and its mirror image, at the boundary's
    /// Greville abscissae.
    fn measure(&self, s: &Surface) -> Result<SeamBounds> {
        let (_, q) = s.degrees();
        let r = s.parameter_bounds();
        let v = s.v_knots();
        let mut out = SeamBounds::default();
        for j in 0..=s.m() {
            let g = if q == 0 {
                v.get(j).copied().unwrap_or(r.vb)
            } else {
                v.iter().skip(j + 1).take(q).sum::<f64>() / q as f64
            };
            let d = derivs(s, r.ul, g, v)?;
            let (p, su, sv, suu) = (
                at2(&d, 0, 0)?,
                at2(&d, 1, 0)?,
                at2(&d, 0, 1)?,
                at2(&d, 2, 0)?,
            );
            out.gap = out.gap.max(self.normal.dot(p - self.origin).abs());
            let Ok(n) = su.cross(sv).unitize() else {
                return Err(invalid("the surface has no tangent plane at a station"));
            };
            // the mirror's normal there, turned to face as the surface's does (normals are lines)
            let mut m = self.reflect(n);
            if m.dot(n) < 0.0 {
                m *= -1.0;
            }
            out.angle = out.angle.max(det::atan2(n.cross(m).length(), n.dot(m)));
            // across the seam the mirror's second derivative is the reflected one
            let len2 = su.length_squared();
            if len2 > EFF_ZERO {
                let jump = (suu.dot(n) - self.reflect(suu).dot(m)) / len2;
                out.curvature = out.curvature.max(jump.abs());
            }
        }
        Ok(out)
    }
}

// ---- the surface turned so its boundary is u = umin ----------------------------------------

/// Whether both knot vectors are clamped: `p + 1` equal knots at each end.
fn clamped(s: &Surface) -> bool {
    let (p, q) = s.degrees();
    let ends = |k: &[f64], d: usize| {
        let (Some(first), Some(last)) = (k.first(), k.last()) else {
            return false;
        };
        k.len() >= 2 * (d + 1)
            && k.iter().take(d + 1).all(|x| x == first)
            && k.iter().rev().take(d + 1).all(|x| x == last)
    };
    ends(s.u_knots(), p) && ends(s.v_knots(), q)
}

/// `s` with u reversed: rows in reverse order, knots `u_0 + u_r - u_(r-i)`.
fn reverse_u(s: &Surface) -> Result<Surface> {
    let (p, q) = s.degrees();
    let u = s.u_knots();
    let (Some(&a), Some(&b)) = (u.first(), u.last()) else {
        return Err(invalid("an empty knot vector"));
    };
    let ru: Vec<f64> = u.iter().rev().map(|x| a + b - x).collect();
    let mut net: Vec<Vec<CPoint>> = s.rows().map(<[CPoint]>::to_vec).collect();
    net.reverse();
    Surface::new(net, p, q, ru, s.v_knots().to_vec())
}

/// `s` turned so its boundary `side` is `u = umin`.
fn to_left(s: &Surface, side: Boundary) -> Result<Surface> {
    match side {
        Boundary::Left => Ok(s.clone()),
        Boundary::Right => reverse_u(s),
        Boundary::Bottom => {
            let mut t = s.clone();
            t.swap_uv();
            Ok(t)
        }
        Boundary::Top => {
            let mut t = s.clone();
            t.swap_uv();
            reverse_u(&t)
        }
    }
}

/// [`to_left`] undone.
fn from_left(s: Surface, side: Boundary) -> Result<Surface> {
    match side {
        Boundary::Left => Ok(s),
        Boundary::Right => reverse_u(&s),
        Boundary::Bottom => {
            let mut t = s;
            t.swap_uv();
            Ok(t)
        }
        Boundary::Top => {
            let mut t = reverse_u(&s)?;
            t.swap_uv();
            Ok(t)
        }
    }
}

// ---- evaluation -------------------------------------------------------------------------------

/// The half-open side a parameter is evaluated from: the span after it, but the one before at
/// the end of the range.
fn side_at(t: f64, hi: f64) -> Side {
    if t >= hi {
        Side::Right
    } else {
        Side::Left
    }
}

/// `d[k][l]`.
fn at2(d: &[Vec<Vec3>], k: usize, l: usize) -> Result<Vec3> {
    d.get(k)
        .and_then(|r| r.get(l))
        .copied()
        .ok_or_else(|| invalid("a derivative the evaluation did not give"))
}

/// The point of `s` at `(u, v)`.
#[cfg(test)]
fn point(s: &Surface, u: f64, v: f64) -> Result<Vec3> {
    let r = s.parameter_bounds();
    at2(
        &s.derivs(u, v, side_at(u, r.ur), side_at(v, r.vt), false, 0, 0)?,
        0,
        0,
    )
}

/// The derivatives of `s` to second order across, on its boundary `u = u0`, at `v` (the side of
/// `v` from the knots `vk`).
fn derivs(s: &Surface, u0: f64, v: f64, vk: &[f64]) -> Result<Vec<Vec<Vec3>>> {
    let hi = vk.last().copied().unwrap_or(f64::INFINITY);
    s.derivs(u0, v, Side::Left, side_at(v, hi), false, 2, 1)
}

// ---- refinement across ------------------------------------------------------------------

/// `s` (turned) raised across its boundary to degree at least `k + 1`.
fn raise_across(s: Surface, k: usize) -> Result<Surface> {
    let (p, _) = s.degrees();
    if p < k + 1 {
        elevate_degree(&s, k + 1 - p, Direction::U)
    } else {
        Ok(s)
    }
}

/// `s` (turned) with the first span across its boundary halved until the `rows` rows that move
/// leave the far side's two where they were.
fn halve_across(mut s: Surface, rows: usize) -> Result<Surface> {
    for _ in 0..MAX_HALVINGS {
        if s.n() > rows {
            break;
        }
        let (p, _) = s.degrees();
        let u = s.u_knots();
        let (Some(&a), Some(&b)) = (u.get(p), u.get(p + 1)) else {
            return Err(invalid("a knot vector shorter than its degree"));
        };
        s = insert_knot(&s, (a + b) / 2.0, 1, Direction::U)?;
    }
    if s.n() < rows + 1 {
        return Err(invalid("the surface cannot be refined to rows enough"));
    }
    Ok(s)
}

// ---- rows ------------------------------------------------------------------------------------

/// Row `i` of `s`'s net as points.
fn row(s: &Surface, i: usize) -> Result<Vec<Vec3>> {
    (0..=s.m())
        .map(|j| s.cpt(i, j).map(CPoint::to_euclid))
        .collect()
}

fn row_of(rows: &[Vec<Vec3>], i: usize) -> Result<&Vec<Vec3>> {
    rows.get(i).ok_or_else(|| invalid("a row past the net"))
}

/// `f(a[j], b[j])` over two rows of one length.
fn zip_with(a: &[Vec3], b: &[Vec3], f: impl Fn(Vec3, Vec3) -> Vec3) -> Result<Vec<Vec3>> {
    if a.len() != b.len() {
        return Err(invalid("rows of different lengths"));
    }
    Ok(a.iter().zip(b).map(|(x, y)| f(*x, *y)).collect())
}

/// Row `i` of `new` set to `to`.
fn set_moved(new: &mut [Vec<Vec3>], old: &[Vec<Vec3>], i: usize, to: Vec<Vec3>) -> Result<()> {
    if row_of(old, i)?.len() != to.len() {
        return Err(invalid("a solved row of another length"));
    }
    let slot = new
        .get_mut(i)
        .ok_or_else(|| invalid("a row past the net"))?;
    *slot = to;
    Ok(())
}

/// Row `i` of `new` (when it moves) moved as row `i - 1` moved, before its own solve.
fn carry_into(new: &mut [Vec<Vec3>], old: &[Vec<Vec3>], i: usize) -> Result<()> {
    let Some(prev) = i.checked_sub(1) else {
        return Ok(());
    };
    if i >= new.len() {
        return Ok(());
    }
    let shift = zip_with(row_of(new, prev)?, row_of(old, prev)?, |a, b| a - b)?;
    let carried = zip_with(row_of(old, i)?, &shift, |a, b| a + b)?;
    set_moved(new, old, i, carried)
}

/// Row `i` and the rows after it that move, each moved by `how.blend` times the move of the row
/// before it.
fn spread(new: &mut [Vec<Vec3>], old: &[Vec<Vec3>], from: usize, how: MatchRows) -> Result<()> {
    for i in from..new.len() {
        let Some(prev) = i.checked_sub(1) else {
            continue;
        };
        let shift = zip_with(row_of(new, prev)?, row_of(old, prev)?, |a, b| {
            (a - b) * how.blend
        })?;
        let moved = zip_with(row_of(old, i)?, &shift, |a, b| a + b)?;
        set_moved(new, old, i, moved)?;
    }
    Ok(())
}

/// `s` with its first rows replaced by `rows`.
fn with_rows(s: &Surface, rows: &[Vec<Vec3>]) -> Result<Surface> {
    let mut t = s.clone();
    for (i, r) in rows.iter().enumerate() {
        for (j, p) in r.iter().enumerate() {
            *t.cpt_mut(i, j)? = CPoint::from_point(*p);
        }
    }
    Ok(t)
}

/// The control points of the curve of degree `q` on knots `knots` through `values` at `params`.
fn interp(values: &[Vec3], params: &[f64], knots: &[f64], q: usize) -> Result<Vec<Vec3>> {
    let kv = KnotVector::from_slice(knots)?;
    let c = interp_given_params(values, params, &kv, q)?;
    Ok(c.cpts()
        .iter()
        .take(values.len())
        .copied()
        .map(CPoint::to_euclid)
        .collect())
}

#[cfg(test)]
mod tests;
