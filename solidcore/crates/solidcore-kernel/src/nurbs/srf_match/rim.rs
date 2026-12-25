//! A surface's boundary matched to any [`Rim`]: a boundary of another B-spline surface or a part
//! of it ([`BoundaryRim`]), edges of a face on any surface
//! ([`crate::query::edge_rim::EdgeRim`]), or the mean of two boundaries that both move
//! ([`match_both`]). In position, tangent plane, curvature across the seam and its rate (G0 to
//! G3).
//!
//! Not upstream. The surface is turned so its boundary is `u = umin` and the rows of its net
//! counted from there; its own weights stay. The solve goes row by row, each order moving one:
//!
//! **The row solve.** At the boundary of a clamped surface the derivative of order `i` across it
//! hears the rows `0 ..= i` only, row `i` through `c_i = N_i^(i)(umin)`. So with the rows before
//! it set, row `i` alone sets the order `i`: a change `d` of the surface's `i`-th derivative at a
//! station (weight `w` there) takes a change `w d / c_i` of the row's homogeneous points there,
//! and the row is the interpolant of those changes at the Greville abscissae. The change wanted
//! at a station, with `n` the target's normal and `S_u` the surface's derivative across:
//!
//! ```text
//! G0:  T - S
//! G1:  -(S_u . n) n                      into the target's tangent plane, else as it left
//! G2:  (k_T - k_S) |S_u|^2 n             k  the curvature of the normal section along S_u
//! G3:  (k'_T - k'_S) |S_u|^3 n           k' its rate along the section's arc length
//! ```
//!
//! *Why G3 is that.* Write both surfaces over the tangent plane at the station as heights `h`.
//! Two surfaces that meet at G2 all along the seam have equal second derivatives of `h` and equal
//! third ones but for the one across, `h_www` along `w = S_u / |S_u|`; that one is the rate of the
//! normal section's curvature there (`h'(0) = 0`), and `S_uuu . n` holds it times `|S_u|^3` with
//! terms that are equal already.
//!
//! Each row the order fixes first carries the move of the row before it, so a boundary that is
//! moved takes its slope along. Rows past the order follow by the blend. ([`super`], the older
//! notes on the same solve.)
//!
//! **As few control points as carry it.** The solve is exact at the stations, one for each column
//! of the net; between them it is what the net's own knots can carry. So the surface is matched
//! on its own degree and knots first, and the seam measured between the stations as well, 8 times
//! in each span. Only where that is past the tolerance is the net refined, and solved again from
//! the surface as it was: first raised to the target's degree along the seam (a cubic at least), then, in the spans
//! that fail, given the target's own knots, or a knot in the middle where it has none there.
//! Rounds that no longer help are dropped.
//!
//! **Both sides.** [`match_both`] moves two boundaries to one strip of surface between them: its
//! points and normals the mean of the two's, its curvature and rate across the mean of the two
//! normal sections'. Each side is then matched to the strip as to any target.
//!
//! **Refused**, naming why: an unclamped surface, weights not positive, rows below the order plus
//! one or past [`MAX_ROWS`], a blend outside 0..=1, a target without a tangent plane at a
//! station, a boundary that leaves square to the target's tangent plane (it has no direction in
//! it), and those of the refinement and the interpolation. Bounded: 3 degree elevations a
//! direction, 8 halvings across, 64 knots along in at most 8 rounds; no recursion.

use super::{at2, clamped, from_left, halve_across, invalid, raise_across, side_at, to_left};
use super::{carry_into, interp, row, row_of, set_moved, spread, zip_with};
use super::{MatchOrder, MatchRows, MAX_INSERTED, MAX_ROWS};
use crate::error::Result;
use crate::eval::normal_section::normal_section;
use crate::eval::{Partials, MAX_PARTIAL_ORDER};
use crate::math::{Vec3, EFF_ZERO};
use crate::nurbs::basis_basic::basis_derivs;
use crate::nurbs::crv_basic::{Boundary, Curve};
use crate::nurbs::crv_match::{angle, SeamJumps};
use crate::nurbs::knots::{KnotVector, Side};
use crate::nurbs::math::{CPoint, NOW};
use crate::nurbs::srf_basic::{Direction, Surface};
use crate::nurbs::srf_tool::p1::insert_knots;
use crate::nurbs::srf_tool::p2::elevate_degree;

/// Measurements in each span along the seam.
const DENSE: usize = 8;
/// The most rounds of refinement along the seam, and how many may pass without the seam getting a
/// quarter better before the refinement stops.
const MAX_ROUNDS: usize = 8;
const PATIENCE: usize = 2;
/// The most degrees the surface is raised along the seam.
const MAX_RAISED: usize = 3;
/// A direction with less than this share of its length in a plane has none there.
const SQUARE: f64 = 1e-6;

/// A target at one point of the seam.
#[derive(Clone, Copy, Debug)]
pub struct RimPoint {
    /// The point.
    pub point: Vec3,
    /// The target's unit normal, either way round.
    pub normal: Vec3,
    /// The way into the target from its boundary, any length; `None` where that is not known.
    pub into: Option<Vec3>,
    partials: Partials,
}

impl RimPoint {
    /// The point of `partials` (`[0][0]`), the target on the side `into` of its boundary there.
    ///
    /// # Errors
    /// `InvalidInput` where the first partials span no plane (a pole, a degenerate point).
    pub fn of(partials: Partials, into: Option<Vec3>) -> Result<Self> {
        let [[point, tv, ..], [tu, ..], ..] = partials;
        let normal = tu
            .cross(tv)
            .unitize()
            .map_err(|_| invalid("the target has no tangent plane at a station"))?;
        Ok(Self {
            point,
            normal,
            into,
            partials,
        })
    }

    /// The curvature across and its rate of the normal section along `w` (its part in the
    /// tangent plane), against [`Self::normal`].
    fn section(&self, w: Vec3) -> Result<[f64; 2]> {
        section(&self.partials, self.normal, w)
    }
}

/// What a boundary is matched to: a target's edge, by the fraction `f` in `0..=1` of the
/// boundary's parameter range.
pub trait Rim {
    /// The target at `f`.
    ///
    /// # Errors
    /// Where the target has no point or no tangent plane; those of its evaluation.
    fn at(&self, f: f64) -> Result<RimPoint>;

    /// The fractions inside `0..1` where the target is less than smooth along the edge, in order:
    /// the first knots a surface that cannot carry it takes.
    fn breaks(&self) -> Vec<f64>;

    /// The degree along the edge that carries the target, or near enough where none does.
    fn degree(&self) -> usize;
}

/// How far `rim` reaches from its start, read at its quarters: its size, whether or not it closes.
pub(super) fn size_of(rim: &dyn Rim) -> Result<f64> {
    let start = rim.at(0.0)?.point;
    let mut size: f64 = 0.0;
    for f in [0.25, 0.5, 0.75, 1.0] {
        size = size.max((rim.at(f)?.point - start).length());
    }
    Ok(size)
}

/// The normal section of `d`'s surface along the part of `w` in its tangent plane.
fn section(d: &Partials, normal: Vec3, w: Vec3) -> Result<[f64; 2]> {
    let direction = flat(w, normal)?;
    let jet = normal_section(d, normal, direction)
        .ok_or_else(|| invalid("a surface that is degenerate at a station"))?;
    Ok([jet.curvature, jet.curvature_change])
}

/// The unit vector along the part of `w` square to the unit vector `normal`.
fn flat(w: Vec3, normal: Vec3) -> Result<Vec3> {
    let part = w - normal * w.dot(normal);
    if !(part.length() > SQUARE * w.length()) {
        return Err(invalid(
            "a boundary that leaves square to the target's tangent plane",
        ));
    }
    part.unitize()
        .map_err(|_| invalid("no direction across the seam at a station"))
}

/// A boundary of a B-spline surface, or a part of it, as the target.
pub struct BoundaryRim<'a> {
    surface: &'a Surface,
    side: Boundary,
    part: [f64; 2],
}

impl<'a> BoundaryRim<'a> {
    /// Boundary `side` of `surface` between the parameters `part` along it, run from the first to
    /// the second (backwards when that is the smaller); `None` is the whole of it.
    ///
    /// # Errors
    /// `InvalidInput` for a part outside the boundary or of no length, an unclamped surface or
    /// weights not positive.
    pub fn new(surface: &'a Surface, side: Boundary, part: Option<[f64; 2]>) -> Result<Self> {
        checked(surface)?;
        let r = surface.parameter_bounds();
        let (lo, hi) = match side {
            Boundary::Left | Boundary::Right => (r.vb, r.vt),
            Boundary::Bottom | Boundary::Top => (r.ul, r.ur),
        };
        let part = part.unwrap_or([lo, hi]);
        let [a, b] = part;
        let holds = |t: f64| t >= lo && t <= hi;
        if !(holds(a) && holds(b) && (b - a).abs() > 0.0) {
            return Err(invalid("a part outside the target's boundary"));
        }
        Ok(Self {
            surface,
            side,
            part,
        })
    }

    /// The whole of boundary `side` of `surface`, run the way that pairs its ends with the nearer
    /// ends of boundary `own_side` of `own`.
    ///
    /// # Errors
    /// As [`BoundaryRim::new`].
    pub fn beside(
        surface: &'a Surface,
        side: Boundary,
        own: &Surface,
        own_side: Boundary,
    ) -> Result<Self> {
        let one = Self::new(surface, side, None)?;
        let ours = Self::new(own, own_side, None)?;
        let [a, b] = one.part;
        let ends = |r: &Self| -> Result<(Vec3, Vec3)> { Ok((r.at(0.0)?.point, r.at(1.0)?.point)) };
        let ((t0, t1), (s0, s1)) = (ends(&one)?, ends(&ours)?);
        let turned =
            (s0 - t1).length() + (s1 - t0).length() < (s0 - t0).length() + (s1 - t1).length();
        Ok(Self {
            part: if turned { [b, a] } else { [a, b] },
            ..one
        })
    }

    /// The surface's degree and knots along the boundary.
    fn along(&self) -> (usize, &[f64]) {
        let (p, q) = self.surface.degrees();
        match self.side {
            Boundary::Left | Boundary::Right => (q, self.surface.v_knots()),
            Boundary::Bottom | Boundary::Top => (p, self.surface.u_knots()),
        }
    }
}

impl Rim for BoundaryRim<'_> {
    fn at(&self, f: f64) -> Result<RimPoint> {
        let [a, b] = self.part;
        // both ends exactly, so the end of the surface is evaluated from inside it
        let t = if f >= 1.0 { b } else { a + (b - a) * f };
        let r = self.surface.parameter_bounds();
        let (u, v) = match self.side {
            Boundary::Left => (r.ul, t),
            Boundary::Right => (r.ur, t),
            Boundary::Bottom => (t, r.vb),
            Boundary::Top => (t, r.vt),
        };
        let d = partials(self.surface, u, v)?;
        let [[_, dv, ..], [du, ..], ..] = d;
        let into = match self.side {
            Boundary::Left => du,
            Boundary::Right => -du,
            Boundary::Bottom => dv,
            Boundary::Top => -dv,
        };
        RimPoint::of(d, Some(into))
    }

    fn breaks(&self) -> Vec<f64> {
        let [a, b] = self.part;
        let mut out: Vec<f64> = self
            .along()
            .1
            .iter()
            .map(|t| (t - a) / (b - a))
            .filter(|f| *f > 0.0 && *f < 1.0)
            .collect();
        out.sort_by(f64::total_cmp);
        out.dedup();
        out
    }

    fn degree(&self) -> usize {
        self.along().0
    }
}

/// `s`'s partials at `(u, v)`, from the span after each parameter but at its last.
fn partials(s: &Surface, u: f64, v: f64) -> Result<Partials> {
    let r = s.parameter_bounds();
    let n = MAX_PARTIAL_ORDER;
    let d = s.derivs(u, v, side_at(u, r.ur), side_at(v, r.vt), true, n, n)?;
    let mut out: Partials = [[Vec3::ZERO; MAX_PARTIAL_ORDER + 1]; MAX_PARTIAL_ORDER + 1];
    for (row, from) in out.iter_mut().zip(&d) {
        for (x, y) in row.iter_mut().zip(from) {
            *x = *y;
        }
    }
    Ok(out)
}

/// How far a match moved one of the two sides beside the seam: the net's first or last column,
/// whose edge the next face may share.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SideMove {
    /// The largest move of a control point of the side.
    pub side: f64,
    /// The move of its corner on the seam.
    pub corner: f64,
}

/// A surface matched to a [`Rim`].
#[derive(Clone, Debug, PartialEq)]
pub struct MatchedRim {
    /// The surface, its boundary matched, refined no more than that took.
    pub surface: Surface,
    /// The seam before, the largest of each jump at the stations and between them.
    pub before: SeamJumps,
    /// The seam after, measured the same way. Whether it is within the tolerance asked is for the
    /// caller to judge: a target no net of the size allowed carries leaves it past it.
    pub after: SeamJumps,
    /// The seam after at the stations alone, where the solve is exact.
    pub at_stations: SeamJumps,
    /// The largest move of a control point of each row from the boundary (0 past the rows that
    /// move).
    pub moved: [f64; MAX_ROWS],
    /// The sides beside the seam, at its start and at its end.
    pub beside: [SideMove; 2],
    /// Whether the surface leaves the seam to the side the target lies on: the two then touch
    /// along the edge folded onto each other, whatever the jumps say. `None` where the target's
    /// side is not known.
    pub folds: Option<bool>,
}

/// `srf` with the rows next to its boundary `side` moved so it meets `rim` at `order`, the seam
/// within `within` where a net of the size allowed can (see the module notes).
///
/// # Errors
/// `InvalidInput` for the refusals the module names; those of the refinement, the interpolation
/// and the evaluations.
pub fn match_rim(
    srf: &Surface,
    side: Boundary,
    rim: &dyn Rim,
    order: MatchOrder,
    how: MatchRows,
    within: &SeamJumps,
) -> Result<MatchedRim> {
    let k = order.order();
    if !(k + 1..=MAX_ROWS).contains(&how.rows) {
        return Err(invalid(
            "the rows that move are at least the order plus one, and at most 8",
        ));
    }
    if !(how.blend.is_finite() && (0.0..=1.0).contains(&how.blend)) {
        return Err(invalid("a blend factor is between 0 and 1"));
    }
    checked(srf)?;
    let turned = halve_across(raise_across(to_left(srf, side)?, k)?, how.rows)?;
    let (before, _) = measure(&turned, rim, order, within)?;
    if !(size_of(rim)? > EFF_ZERO) {
        return Err(invalid("the target's boundary is a point"));
    }

    let mut net = turned;
    let mut best: Option<(f64, Solved, SeamJumps)> = None;
    let mut raised = false;
    let mut inserted = 0;
    let mut without = 0;
    for _ in 0..=MAX_ROUNDS {
        let made = solve(&net, rim, k, how)?;
        let (after, failing) = measure(&made.surface, rim, order, within)?;
        let worst = share(&after, within, k);
        if best.as_ref().is_none_or(|(w, _, _)| worst < 0.75 * w) {
            best = Some((worst, made, after));
            without = 0;
        } else {
            without += 1;
        }
        if failing.is_empty() || without >= PATIENCE {
            break;
        }
        let (_, q) = net.degrees();
        // a cubic at least: it follows a target it cannot carry with far fewer knots than a
        // lower degree does
        let to = rim.degree().max(3);
        if !raised && to > q {
            raised = true;
            net = elevate_degree(&net, (to - q).min(MAX_RAISED), Direction::V)?;
            continue;
        }
        let add = knots_for(&net, rim, &failing, MAX_INSERTED - inserted);
        if add.is_empty() {
            break;
        }
        inserted += add.len();
        net = insert_knots(&net, &add, Direction::V)?;
    }
    let (_, made, after) = best.ok_or_else(|| invalid("a match that was never tried"))?;
    Ok(MatchedRim {
        at_stations: made.at_stations,
        moved: made.moved,
        beside: made.beside,
        folds: made.folds,
        surface: from_left(made.surface, side)?,
        before,
        after,
    })
}

/// The largest share of the tolerance any jump up to order `k` takes.
fn share(jumps: &SeamJumps, within: &SeamJumps, k: usize) -> f64 {
    [
        (jumps.gap, within.gap),
        (jumps.angle, within.angle),
        (jumps.curvature, within.curvature),
        (jumps.rate, within.rate),
    ]
    .iter()
    .take(k + 1)
    .map(|(a, b)| if *a > 0.0 { a / b } else { 0.0 })
    .fold(0.0, f64::max)
}

/// The knots the failing spans of `s` along the seam take next, at most `most`: the target's own
/// inside them, or the middle of a span that has none.
fn knots_for(s: &Surface, rim: &dyn Rim, failing: &[[f64; 2]], most: usize) -> Vec<f64> {
    let r = s.parameter_bounds();
    let near = 1e-9 * (r.vt - r.vb);
    let breaks: Vec<f64> = rim
        .breaks()
        .iter()
        .map(|f| r.vb + f * (r.vt - r.vb))
        .collect();
    let mut add = Vec::new();
    for [lo, hi] in failing {
        let inside = |x: f64| x > lo + near && x < hi - near;
        let own: Vec<f64> = breaks.iter().copied().filter(|x| inside(*x)).collect();
        if own.is_empty() {
            let mid = 0.5 * lo + 0.5 * hi;
            if inside(mid) {
                add.push(mid);
            }
        } else {
            add.extend(own);
        }
    }
    add.truncate(most);
    add
}

/// Refuses a surface the solve does not take: unclamped, or with a weight that is not positive.
fn checked(s: &Surface) -> Result<()> {
    if !clamped(s) {
        return Err(invalid("an unclamped surface or target"));
    }
    let rational = s.is_rational();
    let whole = s.rows().flatten().all(|q| {
        (q.w == NOW) != rational
            && (!rational || (q.w > 0.0 && q.w.is_finite()))
            && q.x.is_finite()
            && q.y.is_finite()
            && q.z.is_finite()
    });
    if !whole {
        return Err(invalid(
            "a surface whose control points are not finite or whose weights are not positive",
        ));
    }
    Ok(())
}

// ---- the rows -----------------------------------------------------------------------------------

/// A net solved once.
struct Solved {
    surface: Surface,
    at_stations: SeamJumps,
    moved: [f64; MAX_ROWS],
    beside: [SideMove; 2],
    folds: Option<bool>,
}

/// The fraction of `s`'s range along the seam at `g`.
fn fraction(s: &Surface, g: f64) -> f64 {
    let r = s.parameter_bounds();
    (g - r.vb) / (r.vt - r.vb)
}

/// `s` (turned) with its first rows solved for order `k` at its own stations.
fn solve(s: &Surface, rim: &dyn Rim, k: usize, how: MatchRows) -> Result<Solved> {
    let (p, q) = s.degrees();
    let r = s.parameter_bounds();
    let v = s.v_knots().to_vec();
    let columns = s.m() + 1;
    let mut stations = Vec::with_capacity(columns);
    for j in 0..columns {
        let sum: f64 = v.iter().skip(j + 1).take(q).sum();
        let g = (sum / q as f64).max(r.vb).min(r.vt);
        stations.push((g, rim.at(fraction(s, g))?));
    }
    let params: Vec<f64> = stations.iter().map(|(g, _)| *g).collect();
    let across = basis_derivs(
        &KnotVector::from_slice(s.u_knots())?,
        p,
        r.ul,
        Side::Left,
        k,
    )?;
    let old: Vec<Vec<Vec3>> = (0..how.rows).map(|i| row(s, i)).collect::<Result<_>>()?;
    let mut new = old.clone();
    let mut net = s.clone();
    // the boundary's own weights, which no row's move changes
    let weights = boundary_weights(s)?;
    for i in 0..=k {
        carry_into(&mut new, &old, i)?;
        set_rows(&mut net, &new)?;
        let c = across
            .derivs
            .get(i)
            .and_then(|d| d.get(i))
            .copied()
            .filter(|c| c.abs() > 0.0)
            .ok_or_else(|| invalid("an empty first span across the boundary"))?;
        let mut change = Vec::with_capacity(columns);
        for (g, target) in &stations {
            let d = partials(&net, r.ul, *g)?;
            let w = match &weights {
                Some(c) => c.eval(*g, side_at(*g, r.vt))?.x,
                None => 1.0,
            };
            change.push(wanted(&d, target, i)? * (w / c));
        }
        let change = interp(&change, &params, &v, q)?;
        let mut moved = Vec::with_capacity(columns);
        for (j, (at, x)) in row_of(&new, i)?.iter().zip(&change).enumerate() {
            let w = s.cpt(i, j)?.w;
            moved.push(*at + if w == NOW { *x } else { *x / w });
        }
        set_moved(&mut new, &old, i, moved)?;
    }
    spread(&mut new, &old, k + 1, how)?;
    set_rows(&mut net, &new)?;

    let mut moved = [0.0; MAX_ROWS];
    let mut beside = [SideMove::default(); 2];
    for (i, (m, (a, b))) in moved.iter_mut().zip(old.iter().zip(&new)).enumerate() {
        let moves = zip_with(a, b, |x, y| y - x)?;
        *m = moves.iter().map(|x| x.length()).fold(0.0, f64::max);
        for (at, x) in beside.iter_mut().zip([moves.first(), moves.last()]) {
            let by = x.map_or(0.0, |x| x.length());
            at.side = at.side.max(by);
            if i == 0 {
                at.corner = by;
            }
        }
    }
    let mut at_stations = SeamJumps::default();
    let mut onto = 0.0;
    let mut known = true;
    for (g, target) in &stations {
        let d = partials(&net, r.ul, *g)?;
        at_stations = at_stations.or_worse(jumps(&d, target, true)?);
        match target.into {
            Some(into) => {
                let [_, [su, ..], ..] = d;
                onto += su.unitize_or_z().dot(into.unitize_or_z());
            }
            None => known = false,
        }
    }
    Ok(Solved {
        surface: net,
        at_stations,
        moved,
        beside,
        folds: known.then_some(onto > 0.0),
    })
}

/// The change of the surface's `i`-th derivative across the seam that meets `target` at order
/// `i`, the lower orders met: the module notes' table. `d` the surface's partials.
fn wanted(d: &Partials, target: &RimPoint, i: usize) -> Result<Vec3> {
    let n = target.normal;
    let [[point, ..], [su, ..], ..] = *d;
    match i {
        0 => Ok(target.point - point),
        1 => {
            flat(su, n)?;
            Ok(-(n * su.dot(n)))
        }
        _ => {
            let (own, other) = (section(d, n, su)?, target.section(su)?);
            let speed = su.length();
            let by = |[bend, rate]: [f64; 2]| if i == 2 { bend } else { rate * speed };
            Ok(n * ((by(other) - by(own)) * speed * speed))
        }
    }
}

/// The weights along `s`'s boundary `u = umin` as a curve (its x), for a rational surface.
fn boundary_weights(s: &Surface) -> Result<Option<Curve>> {
    if !s.is_rational() {
        return Ok(None);
    }
    let net = s
        .row(0)?
        .iter()
        .map(|q| CPoint::from_point(Vec3::new(q.w, 0.0, 0.0)))
        .collect();
    let (_, q) = s.degrees();
    Curve::new(net, q, s.v_knots().to_vec()).map(Some)
}

/// The first rows of `s` put at `rows`, their weights kept.
fn set_rows(s: &mut Surface, rows: &[Vec<Vec3>]) -> Result<()> {
    for (i, r) in rows.iter().enumerate() {
        for (j, p) in r.iter().enumerate() {
            let q = s.cpt_mut(i, j)?;
            *q = CPoint::weighted(*p, q.w);
        }
    }
    Ok(())
}

// ---- the seam, measured --------------------------------------------------------------------------

/// How the surface with partials `d` (across it first, along the seam second) meets `target`.
/// Inside the seam (`end` false) a distance along it is no gap: the two boundaries pass through
/// the same places at slightly other parameters. A surface that leaves square to the target's
/// tangent plane has no section in it to compare: its curvature and rate are then infinitely far
/// off.
fn jumps(d: &Partials, target: &RimPoint, end: bool) -> Result<SeamJumps> {
    let [[point, sv, ..], [su, ..], ..] = *d;
    let mut n = su
        .cross(sv)
        .unitize()
        .map_err(|_| invalid("the surface has no tangent plane at a station"))?;
    if n.dot(target.normal) < 0.0 {
        n = -n;
    }
    let off = point - target.point;
    let off = match sv.unitize() {
        Ok(t) if !end => off - t * off.dot(t),
        _ => off,
    };
    let mut out = SeamJumps {
        gap: off.length(),
        angle: angle(n, target.normal),
        curvature: f64::INFINITY,
        rate: f64::INFINITY,
    };
    if flat(su, target.normal).is_ok() {
        let ([bend, rate], [to_bend, to_rate]) = (section(d, n, su)?, target.section(su)?);
        out.curvature = (bend - to_bend).abs();
        out.rate = (rate - to_rate).abs();
    }
    Ok(out)
}

/// The seam between `s`'s boundary (turned) and `rim`, [`DENSE`] times in each span along it, and
/// the spans where it is not within `within` at `order`.
fn measure(
    s: &Surface,
    rim: &dyn Rim,
    order: MatchOrder,
    within: &SeamJumps,
) -> Result<(SeamJumps, Vec<[f64; 2]>)> {
    let r = s.parameter_bounds();
    let mut all = SeamJumps::default();
    let mut failing = Vec::new();
    for w in s.v_knots().windows(2) {
        let [lo, hi] = *w else { continue };
        if !(hi > lo) {
            continue;
        }
        let mut span = SeamJumps::default();
        for i in 0..=DENSE {
            let g = if i == DENSE {
                hi
            } else {
                lo + (hi - lo) * (i as f64 / DENSE as f64)
            };
            let d = partials(s, r.ul, g)?;
            let end = g <= r.vb || g >= r.vt;
            span = span.or_worse(jumps(&d, &rim.at(fraction(s, g))?, end)?);
        }
        if !span.within(order, within) {
            failing.push([lo, hi]);
        }
        all = all.or_worse(span);
    }
    Ok((all, failing))
}

// ---- both sides ----------------------------------------------------------------------------------

/// Two surfaces matched to each other, both moved.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchedBoth {
    /// The first surface, matched to the mean of the two boundaries.
    pub first: MatchedRim,
    /// The second, matched to the same mean.
    pub second: MatchedRim,
    /// The seam between the two before, measured along the first's boundary.
    pub before: SeamJumps,
    /// The seam between the two after.
    pub after: SeamJumps,
}

/// `a`'s boundary `a_side` and `b`'s boundary `b_side` both moved to the mean of the two, so the
/// surfaces meet at `order` with neither held; see the module notes. Each boundary is taken
/// whole, `b`'s run the way that pairs its ends with the nearer ends of `a`'s. The moves are
/// within half the tolerance each, so the seam between the two is within it.
///
/// # Errors
/// As [`match_rim`]; `InvalidInput` for boundaries that lie square to each other or whose
/// surfaces leave to the same side, where the two have no mean surface between them.
pub fn match_both(
    (a, a_side): (&Surface, Boundary),
    (b, b_side): (&Surface, Boundary),
    order: MatchOrder,
    how: MatchRows,
    within: &SeamJumps,
) -> Result<MatchedBoth> {
    let (ra, rb) = (
        BoundaryRim::new(a, a_side, None)?,
        BoundaryRim::beside(b, b_side, a, a_side)?,
    );
    let strip = mean_strip(&ra, &rb)?;
    let [b0, b1] = rb.part;
    let whole = strip.parameter_bounds();
    // the strip runs as `a` does, so against `b` where the two are paired turned round
    let along = if b1 < b0 {
        [whole.vt, whole.vb]
    } else {
        [whole.vb, whole.vt]
    };
    let half = SeamJumps {
        gap: 0.5 * within.gap,
        angle: 0.5 * within.angle,
        curvature: 0.5 * within.curvature,
        rate: 0.5 * within.rate,
    };
    let first = match_rim(
        a,
        a_side,
        &BoundaryRim::new(&strip, Boundary::Left, None)?,
        order,
        how,
        &half,
    )?;
    let second = match_rim(
        b,
        b_side,
        &BoundaryRim::new(&strip, Boundary::Left, Some(along))?,
        order,
        how,
        &half,
    )?;
    let seam = |a: &Surface, b: &Surface| -> Result<SeamJumps> {
        let rim = BoundaryRim::beside(b, b_side, a, a_side)?;
        measure(&to_left(a, a_side)?, &rim, MatchOrder::G3, within).map(|(jumps, _)| jumps)
    };
    Ok(MatchedBoth {
        before: seam(a, b)?,
        after: seam(&first.surface, &second.surface)?,
        // the strip runs into `a`: `a` should leave along it, and `b` away from it
        first: MatchedRim {
            folds: first.folds.map(|along| !along),
            ..first
        },
        second,
    })
}

/// A strip of surface along the mean of two boundaries, cubic across: its boundary `u = 0` the
/// mean curve, leaving it into `a`'s surface, its normal, curvature across and that curvature's
/// rate there the means of the two surfaces' along that direction. By its Taylor form
/// `M + u X + u^2 / 2 Y + u^3 / 6 Z`, with `X` in the mean tangent plane and `Y`, `Z` along the
/// mean normal.
fn mean_strip(a: &BoundaryRim<'_>, b: &BoundaryRim<'_>) -> Result<Surface> {
    let q = a.degree().max(b.degree()).max(3);
    let mut inner: Vec<f64> = a.breaks();
    inner.extend(b.breaks());
    // a strip finer than either boundary, so what it takes from both is carried
    inner.extend((1..DENSE).map(|i| i as f64 / DENSE as f64));
    inner.sort_by(f64::total_cmp);
    inner.dedup_by(|x, y| *x - *y < 1e-9);
    inner.retain(|x| *x > 1e-9 && *x < 1.0 - 1e-9);
    let mut knots = vec![0.0; q + 1];
    knots.extend(inner);
    knots.extend(std::iter::repeat_n(1.0, q + 1));
    let columns = knots.len().saturating_sub(q + 1);
    let params: Vec<f64> = (0..columns)
        .map(|j| (knots.iter().skip(j + 1).take(q).sum::<f64>() / q as f64).min(1.0))
        .collect();
    let size = size_of(a)?;
    if !(size > EFF_ZERO) {
        return Err(invalid("a boundary that is a point"));
    }
    let mut rows: [Vec<Vec3>; 4] = [const { Vec::new() }; 4];
    for f in &params {
        let (pa, pb) = (a.at(*f)?, b.at(*f)?);
        let no_mean = || invalid("two surfaces with no surface halfway between them");
        let other = if pa.normal.dot(pb.normal) < 0.0 {
            -pb.normal
        } else {
            pb.normal
        };
        let n = (pa.normal + other).unitize().map_err(|_| no_mean())?;
        let (Some(ia), Some(ib)) = (pa.into, pb.into) else {
            return Err(no_mean());
        };
        let out = ia.unitize_or_z() - ib.unitize_or_z();
        let x = flat(out, n).map_err(|_| no_mean())?;
        if !(out.length() > SQUARE) {
            return Err(no_mean());
        }
        // each section against its own normal; b's is the other way round where its normal is
        let turn = if pa.normal.dot(pb.normal) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let ([ka, ra], [kb, rb]) = (pa.section(x)?, pb.section(x)?);
        let m = pa.point * 0.5 + pb.point * 0.5;
        let dx = x * size;
        let dy = n * (0.5 * (ka + turn * kb) * size * size);
        let dz = n * (0.5 * (ra + turn * rb) * size * size * size);
        let sixth = 1.0 / 6.0;
        let net = [
            m,
            m + dx * (2.0 * sixth),
            m + dx * (4.0 * sixth) + dy * sixth,
            m + dx + dy * 0.5 + dz * sixth,
        ];
        for (row, p) in rows.iter_mut().zip(net) {
            row.push(p);
        }
    }
    let net = rows
        .iter()
        .map(|r| {
            Ok(interp(r, &params, &knots, q)?
                .into_iter()
                .map(CPoint::from_point)
                .collect())
        })
        .collect::<Result<Vec<Vec<CPoint>>>>()?;
    let across = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    Surface::new(net, 3, q, across, knots)
}

#[cfg(test)]
mod tests;
