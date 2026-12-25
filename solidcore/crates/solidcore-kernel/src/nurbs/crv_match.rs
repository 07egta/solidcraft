//! A curve's end aligned to a point of another curve: the control points next to the end moved
//! so the two meet in position (G0), tangent (G1), curvature (G2) or its rate along the arc
//! length (G3), while the far end and its tangent stay.
//!
//! Not upstream. The curve is a clamped B-spline, polynomial or rational (its weights stay);
//! the target is any curve's point with its derivatives there ([`CurveJet`]). Everything is
//! worked on the curve turned so the end is the start `u = a` of its knots, and turned back
//! after.
//!
//! **What the order fixes.** By arc length a curve leaves a point `p` as
//!
//! ```text
//! c' = T,   c'' = K,   c''' = R - |K|^2 T
//! ```
//!
//! with `T` its unit tangent, `K` its curvature vector and `R` the rate of `K` square to `T`
//! (`k' N + k t B` in the Frenet frame: the change of curvature, and the torsion). Two curves
//! meet at Gk when these agree to order `k`, whatever their parameters (Barsky and DeRose,
//! *Geometric Continuity of Parametric Curves*). In the curve's own parameter that leaves one
//! free length for each order above the first:
//!
//! ```text
//! C'   = b1 T,                                b1 > 0
//! C''  = b1^2 K + b2 T
//! C''' = b1^3 (R - |K|^2 T) + 3 b1 b2 K + b3 T
//! ```
//!
//! and the first `k + 1` control points of a clamped B-spline are fixed by `C .. C^(k)` there.
//!
//! **The change.** The aligned curve is the old one plus a change `D`, a B-spline of the curve's
//! degree with single inner knots, so the new curve is as smooth at each knot as the old one
//! was. `D` is zero from the last control point that may move on, with its derivatives. Of all
//! such changes that meet the order, with every free length `b1 .. bk` and every free control
//! point, the one taken has the least `integral |D^(q)|^2 du`, `q = max(k + 1, 2)`: the change
//! dies away evenly over its reach, and an end that already holds the order is left as it was.
//! (With `q > k` the condition on `D^(k)` at the end stays felt however fine the knots are.)
//! Elimination leaves a quadratic form in the first `k + 1` control points alone (a Schur
//! complement); for a given `b1` the other lengths are a linear solve, and `b1` is a search in
//! one variable, between a quarter and four times the curve's own speed at the end.
//!
//! **Refinement, only where control points are too few.** The degree is raised to
//! `max(k + 1, 2)`, so the change is as smooth inside the curve as the order asked at its end;
//! then the longest span is halved until `k + 1` control points can move and the far end's two
//! stay.
//!
//! **Joints.** Where the curve is smooth but its parameter is not (a chain of arcs, two pieces
//! joined tangent at different speeds), or where it turns a corner, a smooth change would leave
//! or alter a corner. The change stops at the first such knot, and the curve past it stays as it
//! was.
//!
//! **Refused**, naming why: an unclamped curve, weights out of range, numbers not finite, an end
//! or target without a tangent, fewer movable control points than the order fixes. Bounded: at
//! most [`MAX_MOVED`] control points move, 3 degree elevations, 8 knots inserted; no recursion.

#![allow(clippy::neg_cmp_op_on_partial_ord)] // NaN-refusing tests

use crate::error::{Result, SolidError};
use crate::geom::ordered_solve::{error as solve_error, Band};
use crate::math::det;
use crate::math::{Vec3, EFF_ZERO};
use crate::nurbs::basis_basic::basis_derivs;
use crate::nurbs::crv_adv::p1::CurveEnd;
use crate::nurbs::crv_basic::Curve;
use crate::nurbs::index::{at, at2, put};
use crate::nurbs::knots::{KnotVector, Side};
use crate::nurbs::math::{CPoint, NOW};
use crate::nurbs::srf_match::MatchOrder;
use solidcore_nurbs::spline::GAUSS_8;

const OP: &str = "nurbs::crv_match::align_end";

/// The most control points of a curve that move with its end.
pub const MAX_MOVED: usize = 4096;
/// The most knots inserted to give the end control points enough.
const MAX_INSERTED: usize = 8;
/// The steps of the search for the first free length each side of the curve's own, and the ratio
/// of one step: 16 steps of `2^(1/8)` are four times.
const SPEED_STEPS: usize = 16;
const SPEED_RATIO: f64 = 1.090_507_732_665_257_7;
/// The most halvings of the bracket around the best first free length (past the 52 bits of a
/// double nothing is left to halve).
const MAX_BISECTIONS: usize = 80;

fn invalid(reason: &'static str) -> SolidError {
    SolidError::invalid_input(OP, reason)
}

/// A curve at one of its points, by arc length: what the orders of geometric continuity compare.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveJet {
    /// The point.
    pub point: Vec3,
    /// The unit tangent `T`.
    pub tangent: Vec3,
    /// The curvature vector `K`: towards the centre of curvature, its length the curvature.
    pub curvature: Vec3,
    /// The rate of the curvature vector along the arc length, its part square to the tangent:
    /// `k' N + k t B`, with `k` the curvature and `t` the torsion.
    pub rate: Vec3,
}

impl CurveJet {
    /// The jet of a curve from its point and first three derivatives by any parameter.
    ///
    /// # Errors
    /// `InvalidInput` for numbers not finite, or a first derivative of no length.
    pub fn of([point, d1, d2, d3]: [Vec3; 4]) -> Result<Self> {
        let speed = d1.length();
        if !(speed > EFF_ZERO) {
            return Err(invalid("a curve without a tangent at the point to align"));
        }
        let tangent = d1 / speed;
        // c' = s T, c'' = s' T + s^2 K, c''' = s'' T + 3 s s' K + s^3 (R - |K|^2 T)
        let speed_rate = d2.dot(tangent);
        let curvature = square_to(d2, tangent) / (speed * speed);
        let rate = square_to(d3 - curvature * (3.0 * speed * speed_rate), tangent)
            / (speed * speed * speed);
        let jet = Self {
            point,
            tangent,
            curvature,
            rate,
        };
        if ![point, tangent, curvature, rate].into_iter().all(finite) {
            return Err(invalid("a curve whose derivatives are not finite"));
        }
        Ok(jet)
    }

    /// The jet of `curve` at `u`, evaluated from the span after it (`Left`) or before it
    /// (`Right`).
    ///
    /// # Errors
    /// As [`CurveJet::of`], and those of the evaluation.
    pub fn at(curve: &Curve, u: f64, side: Side) -> Result<Self> {
        let d = curve.derivs(u, side, 3)?;
        Self::of([
            at(&d, 0, OP)?,
            at(&d, 1, OP)?,
            at(&d, 2, OP)?,
            at(&d, 3, OP)?,
        ])
    }

    /// The same curve run the other way: the tangent and the rate turn round, the curvature
    /// vector does not.
    #[must_use]
    pub fn reversed(self) -> Self {
        Self {
            tangent: -self.tangent,
            rate: -self.rate,
            ..self
        }
    }
}

/// Which way an aligned end leaves its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leave {
    /// Along the target's parameter: the curve goes on where the target would.
    Along,
    /// Against the target's parameter.
    Against,
    /// Whichever of the two is nearer the way the curve already leaves its end.
    Nearer,
}

/// A point of a target curve an end is aligned to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlignTarget {
    /// The target there, run along its parameter.
    pub jet: CurveJet,
    /// Which way the aligned curve leaves it.
    pub leave: Leave,
}

impl AlignTarget {
    /// The point of `target` at `t`: at one of its two ends the aligned curve goes on past the
    /// target, inside it the curve leaves the way nearer its own.
    ///
    /// # Errors
    /// `InvalidInput` for a parameter outside the target's or a target without a tangent there;
    /// those of the evaluation.
    pub fn on(target: &Curve, t: f64) -> Result<Self> {
        let (lo, hi) = target.param_bounds();
        if !(t >= lo && t <= hi) {
            return Err(invalid("a parameter outside the target curve"));
        }
        let (side, leave) = if t == hi {
            (Side::Right, Leave::Along)
        } else if t == lo {
            (Side::Left, Leave::Against)
        } else {
            (Side::Left, Leave::Nearer)
        };
        Ok(Self {
            jet: CurveJet::at(target, t, side)?,
            leave,
        })
    }

    /// The target run the way a curve leaving along `own` leaves it.
    fn left_by(self, own: Vec3) -> CurveJet {
        let against = match self.leave {
            Leave::Along => false,
            Leave::Against => true,
            Leave::Nearer => own.dot(self.jet.tangent) < 0.0,
        };
        if against {
            self.jet.reversed()
        } else {
            self.jet
        }
    }
}

/// How two shapes meet, each order measured apart: a curve's end and its target, or a surface's
/// boundary and the surface it is matched to ([`crate::nurbs::srf_match::match_rim`]: the
/// largest of each along the boundary).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeamJumps {
    /// The distance between the two.
    pub gap: f64,
    /// The angle between the way the curve leaves and the way it is to leave, radians, 0 to pi;
    /// between two surfaces, the angle of their normals, 0 to pi / 2 (normals are lines).
    pub angle: f64,
    /// The length of the difference of the curvature vectors; between two surfaces, of the
    /// normal curvatures across the seam.
    pub curvature: f64,
    /// The length of the difference of their rates along the arc length ([`CurveJet::rate`]);
    /// between two surfaces, of the rates of the normal curvature across the seam.
    pub rate: f64,
}

impl SeamJumps {
    /// The seam to reach where the caller names none, for a boundary `size` long: a gap of a
    /// millionth, 1e-4 radians (0.006 degrees), a thousandth of the curvature `1/size` and a
    /// hundredth of its rate `1/size^2`.
    #[must_use]
    pub fn fine(size: f64) -> Self {
        let size = size.max(1e-6);
        Self {
            gap: 1e-6,
            angle: 1e-4,
            curvature: 1e-3 / size,
            rate: 1e-2 / (size * size),
        }
    }

    /// The seam between a curve's jet and the target's, both run the way the curve leaves.
    #[must_use]
    pub fn between(curve: &CurveJet, target: &CurveJet) -> Self {
        Self {
            gap: (curve.point - target.point).length(),
            angle: angle(curve.tangent, target.tangent),
            curvature: (curve.curvature - target.curvature).length(),
            rate: (curve.rate - target.rate).length(),
        }
    }

    /// Whether every jump up to `order` is at most that of `most`.
    #[must_use]
    pub fn within(&self, order: MatchOrder, most: &Self) -> bool {
        let each = [
            (self.gap, most.gap),
            (self.angle, most.angle),
            (self.curvature, most.curvature),
            (self.rate, most.rate),
        ];
        each.iter().take(order.order() + 1).all(|(a, b)| a <= b)
    }

    /// The larger of each jump.
    #[must_use]
    pub fn or_worse(self, other: Self) -> Self {
        Self {
            gap: self.gap.max(other.gap),
            angle: self.angle.max(other.angle),
            curvature: self.curvature.max(other.curvature),
            rate: self.rate.max(other.rate),
        }
    }
}

/// The angle between two vectors, 0 to pi: `atan2` of the cross and the dot, exact near 0, where
/// `acos` of a dot loses half the digits.
pub(crate) fn angle(a: Vec3, b: Vec3) -> f64 {
    det::atan2(a.cross(b).length(), a.dot(b))
}

/// An aligned curve: the curve, how its end met the target before and after, and how far it
/// moved.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignedEnd {
    /// The curve, its end aligned.
    pub curve: Curve,
    /// The end against the target before.
    pub before: SeamJumps,
    /// The end against the target after.
    pub after: SeamJumps,
    /// No point of the curve moved further than this at its own parameter.
    pub moved: f64,
}

/// `curve` with its end `end` meeting `target` at `order`, moved as little as that allows; see
/// the module notes. At most `points` control points next to the end move (at least the order
/// plus one); without it, every one but the two that hold the far end and its tangent.
///
/// # Errors
/// `InvalidInput` for the refusals the module names; those of the evaluations, the refinement
/// and the solve.
pub fn align_end(
    curve: &Curve,
    end: CurveEnd,
    target: &AlignTarget,
    order: MatchOrder,
    points: Option<usize>,
) -> Result<AlignedEnd> {
    let k = order.order();
    if points.is_some_and(|m| m < k + 1) {
        return Err(invalid(
            "the control points that may move are at least the order plus one",
        ));
    }
    let start = turned(checked(curve)?, end)?;
    let (a, _) = start.param_bounds();
    let own = CurveJet::at(&start, a, Side::Left)?;
    let jet = target.left_by(own.tangent);
    if ![jet.point, jet.tangent, jet.curvature, jet.rate]
        .into_iter()
        .all(finite)
    {
        return Err(invalid("a target that is not finite"));
    }
    let before = SeamJumps::between(&own, &jet);

    let least = (k + 1).max(2);
    let raised = if start.degree() < least {
        start.elevate_degree(least - start.degree())?
    } else {
        start
    };
    let (refined, room) = with_room(raised, k)?;
    let space = ChangeSpace::new(
        &refined,
        points.unwrap_or(MAX_MOVED).min(MAX_MOVED).min(room),
    )?;
    let ends = EndConditions::new(&refined, &space, &jet, k)?;
    let change = space.whole(ends.least_change(&refined, &jet)?)?;

    let moved = largest_move(&refined, &change)?;
    let made = add(refined, &space, change, jet.point)?;
    let after = SeamJumps::between(&CurveJet::at(&made, a, Side::Left)?, &jet);
    Ok(AlignedEnd {
        curve: turned_back(made, end, curve)?,
        before,
        after,
        moved,
    })
}

fn finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// `v` with its part along the unit vector `t` taken off.
fn square_to(v: Vec3, t: Vec3) -> Vec3 {
    v - t * v.dot(t)
}

// ---- the curve, turned so its end is its start --------------------------------------------------

/// `curve` in space, when it is one this module takes: clamped, finite, its weights in range.
fn checked(curve: &Curve) -> Result<Curve> {
    curve.counts_are_valid()?;
    curve.weights_are_valid()?;
    let p = curve.degree();
    let knots = curve.knots().get(..=curve.m()).unwrap_or_default();
    // the knots' own check: ends of `p + 1` equal knots, none falling, none inner past `p` times
    if p == 0 || curve.knot_vector()?.validate(p).is_err() {
        return Err(invalid("a curve whose knots are not clamped at its ends"));
    }
    let mut c = curve.clone();
    c.compress();
    if !c.is_3d() {
        c.to_3d();
    }
    let rational = c.is_rational();
    let whole = c.cpts().iter().all(|q| {
        q.x.is_finite()
            && q.y.is_finite()
            && q.z.is_finite()
            && (q.w == NOW) != rational
            && (!rational || q.w > 0.0)
    });
    if !whole || !knots.iter().all(|x| x.is_finite()) {
        return Err(invalid("a curve whose control points are not finite"));
    }
    Ok(c)
}

/// `c` run so that its end `end` is its start.
fn turned(c: Curve, end: CurveEnd) -> Result<Curve> {
    match end {
        CurveEnd::Start => Ok(c),
        CurveEnd::End => c.reversed(),
    }
}

/// [`turned`] undone. A curve with the knots it came with gets those of `was` back, not their
/// twice reversed values, which can differ in the last bit.
fn turned_back(c: Curve, end: CurveEnd, was: &Curve) -> Result<Curve> {
    let mut back = turned(c, end)?;
    if back.degree() == was.degree() && back.array_sizes() == was.array_sizes() {
        let knots = was.knots().get(..=was.m()).unwrap_or_default().to_vec();
        back.set_cpts_and_knots(back.cpts().to_vec(), knots)?;
    }
    Ok(back)
}

/// The homogeneous coordinates of a control point or derivative: `(w x, w y, w z)` and `w`, the
/// weight of a polynomial curve's point 1.
fn homogeneous(q: CPoint) -> Vec3 {
    Vec3::new(q.x, q.y, q.z)
}

// ---- room for the change ------------------------------------------------------------------------

/// Distinct knots of `c`, each once, from its first to its last.
fn breakpoints(c: &Curve) -> Vec<f64> {
    let mut out: Vec<f64> = c.knots().iter().take(c.m() + 1).copied().collect();
    out.dedup();
    out
}

/// Whether a change that is smooth at the inner knot `z` of `c` leaves the curve as smooth there
/// as it was. It does where the curve's homogeneous derivatives run on (to the second), and where
/// a polynomial curve's curvature itself jumps. It does not where the curve is smoother than its
/// parameter, nor should it reach past a corner.
fn runs_on(c: &Curve, z: f64) -> Result<bool> {
    let p = c.degree();
    let multiplicity = c.knots().iter().filter(|x| **x == z).count();
    let held = p.saturating_sub(multiplicity);
    if held >= 2 {
        return Ok(true);
    }
    let after = c.derivs_at_knot(z, Side::Left, 2)?;
    let before = c.derivs_at_knot(z, Side::Right, 2)?;
    // the rounding of a derivative of order i: the coordinates' over the shorter span beside z
    let next = c.knots().iter().find(|x| **x > z).copied();
    let last = c.knots().iter().rev().find(|x| **x < z).copied();
    let (Some(next), Some(last)) = (next, last) else {
        return Ok(true);
    };
    let per = p as f64 / (next - z).min(z - last);
    let reach = c
        .cpts()
        .iter()
        .map(|q| homogeneous(*q).length())
        .fold(1.0, f64::max);
    let mut floor = 256.0 * f64::EPSILON * reach;
    for i in 1..=2 {
        floor *= per;
        let (l, r) = (at(&before, i, OP)?, at(&after, i, OP)?);
        let size = homogeneous(l).length() + homogeneous(r).length();
        let jump = homogeneous(r) - homogeneous(l);
        let weights = if c.is_rational() {
            (r.w - l.w).abs()
        } else {
            0.0
        };
        if jump.length().max(weights) <= floor.max(1e-9 * size) {
            continue;
        }
        if i == 1 || c.is_rational() {
            return Ok(false);
        }
        // the second derivative jumps: along the tangent the curvature runs on, and the jump is
        // the parameter's; otherwise the curvature jumps already
        let first = homogeneous(at(&after, 1, OP)?);
        let Ok(tangent) = first.unitize() else {
            return Ok(false);
        };
        return Ok(square_to(jump, tangent).length() > 1e-6 * jump.length());
    }
    Ok(true)
}

/// `c` with its longest span halved until its change at order `k` has the `k + 1` control
/// points it needs, and how many control points may move at most.
fn with_room(c: Curve, k: usize) -> Result<(Curve, usize)> {
    let p = c.degree();
    let all = breakpoints(&c);
    let mut reach = 0;
    let mut joint = false;
    for z in all.iter().skip(1) {
        reach += 1;
        if reach + 1 < all.len() && !runs_on(&c, *z)? {
            joint = true;
            break;
        }
    }
    let mut kept: Vec<f64> = all.iter().take(reach + 1).copied().collect();
    // Of the change's control points (single inner knots), the first `spans` vanish past the
    // last span with their derivatives; at the curve's own end all but the last two do, which
    // hold its position and its tangent.
    let room = |spans: usize| {
        if joint {
            spans
        } else {
            (p + spans).saturating_sub(2)
        }
    };
    let mut inserted = Vec::new();
    while room(kept.len().saturating_sub(1)) < k + 1 {
        if inserted.len() >= MAX_INSERTED {
            return Err(invalid("a curve that cannot be refined enough"));
        }
        let mut best: Option<(f64, usize, f64)> = None;
        for (i, w) in kept.windows(2).enumerate() {
            if let [lo, hi] = *w {
                if best.is_none_or(|(d, _, _)| hi - lo > d) {
                    best = Some((hi - lo, i, 0.5 * lo + 0.5 * hi));
                }
            }
        }
        let Some((_, i, mid)) = best else {
            return Err(invalid("a curve without a span"));
        };
        if !(kept.get(i).is_some_and(|lo| *lo < mid) && kept.get(i + 1).is_some_and(|hi| mid < *hi))
        {
            return Err(invalid("a curve whose knots are too close to refine"));
        }
        kept.insert(i + 1, mid);
        inserted.push(mid);
    }
    let room = room(kept.len().saturating_sub(1));
    if inserted.is_empty() {
        return Ok((c, room));
    }
    inserted.sort_by(f64::total_cmp);
    Ok((c.refine(&inserted)?, room))
}

// ---- the space of changes -----------------------------------------------------------------------

/// The changes a curve can take: B-splines of its degree on its distinct knots, each inner one
/// single, of which the first `count` control points are not zero.
struct ChangeSpace {
    degree: usize,
    knots: Vec<f64>,
    count: usize,
}

impl ChangeSpace {
    fn new(c: &Curve, count: usize) -> Result<Self> {
        let degree = c.degree();
        let all = breakpoints(c);
        let (Some(&a), Some(&b)) = (all.first(), all.last()) else {
            return Err(invalid("a curve without knots"));
        };
        let mut knots = vec![a; degree];
        knots.extend(all);
        knots.extend(std::iter::repeat_n(b, degree));
        Ok(Self {
            degree,
            knots,
            count,
        })
    }

    /// `integral N_i^(q) N_j^(q) du` over the curve, for `i <= j` below the count, handed to
    /// `add`. By 8 point Gauss-Legendre on each span: exact while `degree - q <= 7`.
    fn energy(&self, q: usize, mut add: impl FnMut(usize, usize, f64) -> Result<()>) -> Result<()> {
        let kv = KnotVector::from_slice(&self.knots)?;
        let p = self.degree;
        for s in 0..self.count {
            let (lo, hi) = (at(&self.knots, p + s, OP)?, at(&self.knots, p + s + 1, OP)?);
            if !(hi > lo) {
                // past the last span
                break;
            }
            let (mid, half) = (0.5 * lo + 0.5 * hi, 0.5 * (hi - lo));
            for (x, w) in GAUSS_8 {
                let bd = basis_derivs(&kv, p, mid + half * x, Side::Left, q)?;
                let row = bd
                    .derivs
                    .get(q)
                    .ok_or_else(|| invalid("a basis derivative"))?;
                for (i, ni) in row.iter().enumerate() {
                    for (j, nj) in row.iter().enumerate().skip(i) {
                        if s + j < self.count {
                            add(s + i, s + j, w * half * ni * nj)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Every control point of the change whose first ones are `first`: the rest zero.
    fn whole(&self, mut first: Vec<Vec3>) -> Result<Vec<Vec3>> {
        let n = self
            .knots
            .len()
            .checked_sub(self.degree + 1)
            .filter(|n| *n >= first.len())
            .ok_or_else(|| invalid("a change longer than its curve"))?;
        first.resize(n, Vec3::ZERO);
        Ok(first)
    }
}

/// The conditions at the end as they bear on the change: the change's first `k + 1` control
/// points `d = l C - d0`, linear in the wanted derivatives `C_1 .. C_k` (taken with the target's
/// point as origin, so `C_0 = 0`), and the energy `sum s_ij d_i . d_j` once the control points
/// behind them have followed (`d_(k+1+f) = -sum follow_fi d_i`).
struct EndConditions {
    k: usize,
    l: Vec<Vec<f64>>,
    d0: Vec<Vec3>,
    s: Vec<Vec<f64>>,
    follow: Vec<Vec<f64>>,
}

/// The wanted derivatives and what the change then is, for given free lengths.
struct Tried {
    d: Vec<Vec3>,
    energy: f64,
    /// Half the energy's derivative by the first free length.
    slope: f64,
}

const BINOMIAL: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0],
    [1.0, 2.0, 1.0, 0.0],
    [1.0, 3.0, 3.0, 1.0],
];

impl EndConditions {
    fn new(c: &Curve, space: &ChangeSpace, jet: &CurveJet, k: usize) -> Result<Self> {
        let p = space.degree;
        let (a, _) = c.param_bounds();
        let old = c.derivs_at_knot(a, Side::Left, k)?;
        let weight = |i: usize| -> Result<f64> {
            if c.is_rational() {
                Ok(at(&old, i, OP)?.w)
            } else {
                Ok(if i == 0 { 1.0 } else { 0.0 })
            }
        };
        let kv = KnotVector::from_slice(&space.knots)?;
        let bd = basis_derivs(&kv, p, a, Side::Left, k)?;
        // The numerator's derivatives A^(i) = sum_j (i over j) w^(i - j) C_j are the change's
        // plus the old ones', and D^(i) = sum_(r <= i) N_r^(i) d_r: solved forward for d.
        let mut l: Vec<Vec<f64>> = Vec::with_capacity(k + 1);
        let mut d0: Vec<Vec3> = Vec::with_capacity(k + 1);
        for i in 0..=k {
            let mut row = Vec::with_capacity(k + 1);
            for j in 0..=k {
                row.push(if j <= i {
                    BINOMIAL
                        .get(i)
                        .and_then(|b| b.get(j))
                        .copied()
                        .unwrap_or(0.0)
                        * weight(i - j)?
                } else {
                    0.0
                });
            }
            let mut back = homogeneous(at(&old, i, OP)?) - jet.point * weight(i)?;
            for (r, (lr, dr)) in l.iter().zip(&d0).enumerate() {
                let n = at2(&bd.derivs, i, r, OP)?;
                for (x, y) in row.iter_mut().zip(lr) {
                    *x -= n * y;
                }
                back -= *dr * n;
            }
            let n = at2(&bd.derivs, i, i, OP)?;
            if !(n.abs() > 0.0) {
                return Err(invalid("a curve whose first span is empty"));
            }
            for x in &mut row {
                *x /= n;
            }
            l.push(row);
            d0.push(back / n);
        }

        // The energy's matrix, and the control points behind the end's following them.
        let held = k + 1;
        let free = space.count.saturating_sub(held);
        let mut s = vec![vec![0.0; held]; held];
        let mut cross = vec![vec![0.0; free]; held];
        let mut inner = Band::new(free, p).map_err(solve_error)?;
        space.energy(held.max(2), |i, j, g| {
            let Some(fj) = j.checked_sub(held) else {
                let x = at2(&s, i, j, OP)? + g;
                put(s.get_mut(i).ok_or_else(|| invalid("a row"))?, j, x, OP)?;
                return put(s.get_mut(j).ok_or_else(|| invalid("a row"))?, i, x, OP);
            };
            if let Some(fi) = i.checked_sub(held) {
                inner.add(fi, fj, g);
                Ok(())
            } else {
                let x = at2(&cross, i, fj, OP)? + g;
                put(cross.get_mut(i).ok_or_else(|| invalid("a row"))?, fj, x, OP)
            }
        })?;
        let mut columns = Vec::with_capacity(held);
        if free > 0 {
            let factored = inner.factor_rows().map_err(solve_error)?;
            for column in &cross {
                columns.push(factored.substitute(column.clone()).map_err(solve_error)?);
            }
        }
        let mut follow = vec![vec![0.0; held]; free];
        for (i, column) in columns.iter().enumerate() {
            for (row, x) in follow.iter_mut().zip(column) {
                put(row, i, *x, OP)?;
            }
        }
        for (i, row) in s.iter_mut().enumerate() {
            let own = cross.get(i).ok_or_else(|| invalid("a row"))?;
            for (x, column) in row.iter_mut().zip(&columns) {
                *x -= own.iter().zip(column).map(|(g, y)| g * y).sum::<f64>();
            }
        }
        Ok(Self {
            k,
            l,
            d0,
            s,
            follow,
        })
    }

    /// The change's first control points for the wanted derivatives `wanted` (`C_0` first).
    fn change(&self, wanted: &[Vec3]) -> Vec<Vec3> {
        self.l
            .iter()
            .zip(&self.d0)
            .map(|(row, d0)| {
                row.iter()
                    .zip(wanted)
                    .fold(-*d0, |sum, (x, c)| sum + *c * *x)
            })
            .collect()
    }

    /// `l' s`: half the energy's derivative by each wanted derivative, for the change `d`.
    fn pull(&self, d: &[Vec3]) -> Vec<Vec3> {
        let sd: Vec<Vec3> = self
            .s
            .iter()
            .map(|row| {
                row.iter()
                    .zip(d)
                    .fold(Vec3::ZERO, |sum, (x, d)| sum + *d * *x)
            })
            .collect();
        (0..=self.k)
            .map(|i| {
                self.l.iter().zip(&sd).fold(Vec3::ZERO, |sum, (row, y)| {
                    sum + *y * row.get(i).copied().unwrap_or(0.0)
                })
            })
            .collect()
    }

    /// `l' s l`: the energy of one wanted derivative against another.
    fn form(&self, i: usize, j: usize) -> f64 {
        let column = |j: usize| self.l.iter().map(move |r| r.get(j).copied().unwrap_or(0.0));
        self.s
            .iter()
            .zip(column(i))
            .map(|(row, x)| x * row.iter().zip(column(j)).map(|(s, y)| s * y).sum::<f64>())
            .sum()
    }

    /// The change of least energy with the first free length `b1`: `b2` and `b3` from the two
    /// linear equations of the least.
    fn with_speed(&self, jet: &CurveJet, b1: f64) -> Tried {
        let (t, kv) = (jet.tangent, jet.curvature);
        let third = jet.rate - t * kv.length_squared();
        let wanted = |b2: f64, b3: f64| {
            [
                Vec3::ZERO,
                t * b1,
                kv * (b1 * b1) + t * b2,
                third * (b1 * b1 * b1) + kv * (3.0 * b1 * b2) + t * b3,
            ]
        };
        let (mut b2, mut b3) = (0.0, 0.0);
        if self.k >= 2 {
            let pull = self.pull(&self.change(&wanted(0.0, 0.0)));
            let part = |i: usize| pull.get(i).copied().unwrap_or(Vec3::ZERO);
            // b2 moves C'' along T and C''' along 3 b1 K, b3 moves C''' along T; T and K are
            // square to each other
            let (r2, r3) = (
                part(2).dot(t) + part(3).dot(kv) * (3.0 * b1),
                part(3).dot(t),
            );
            let m22 = self.form(2, 2) + 9.0 * b1 * b1 * kv.length_squared() * self.form(3, 3);
            if self.k == 2 {
                b2 = -r2 / m22;
            } else {
                let (m23, m33) = (self.form(2, 3), self.form(3, 3));
                let det = m22 * m33 - m23 * m23;
                b2 = (r3 * m23 - r2 * m33) / det;
                b3 = (r2 * m23 - r3 * m22) / det;
            }
        }
        let d = self.change(&wanted(b2, b3));
        let pull = self.pull(&d);
        let by_speed = [
            Vec3::ZERO,
            t,
            kv * (2.0 * b1),
            third * (3.0 * b1 * b1) + kv * (3.0 * b2),
        ];
        let slope = pull.iter().zip(by_speed).map(|(g, x)| g.dot(x)).sum();
        let energy = self
            .s
            .iter()
            .zip(&d)
            .map(|(row, di)| {
                row.iter()
                    .zip(&d)
                    .map(|(s, dj)| s * di.dot(*dj))
                    .sum::<f64>()
            })
            .sum();
        Tried { d, energy, slope }
    }

    /// The control points of the change of least energy: the ones the order fixes, and those
    /// behind them that follow.
    fn least_change(&self, c: &Curve, jet: &CurveJet) -> Result<Vec<Vec3>> {
        let (a, _) = c.param_bounds();
        let speed = at(&c.derivs(a, Side::Left, 1)?, 1, OP)?.length();
        if !(speed > EFF_ZERO) {
            return Err(invalid("a curve without a tangent at its end"));
        }
        let mut best = self.with_speed(jet, speed);
        if self.k >= 1 {
            let mut speeds = vec![speed];
            let (mut up, mut down) = (speed, speed);
            for _ in 0..SPEED_STEPS {
                up *= SPEED_RATIO;
                down /= SPEED_RATIO;
                speeds.push(up);
                speeds.insert(0, down);
            }
            let mut at_best = SPEED_STEPS;
            for (i, b) in speeds.iter().enumerate() {
                let tried = self.with_speed(jet, *b);
                if tried.energy < best.energy {
                    best = tried;
                    at_best = i;
                }
            }
            let near = at_best
                .checked_sub(1)
                .and_then(|i| Some((*speeds.get(i)?, *speeds.get(at_best + 1)?)));
            if let Some((mut lo, mut hi)) = near {
                let falls = self.with_speed(jet, lo).slope < 0.0;
                let rises = self.with_speed(jet, hi).slope > 0.0;
                if falls && rises {
                    for _ in 0..MAX_BISECTIONS {
                        let mid = 0.5 * lo + 0.5 * hi;
                        if !(mid > lo && mid < hi) {
                            break;
                        }
                        best = self.with_speed(jet, mid);
                        if best.slope < 0.0 {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                }
            }
        }
        let mut out = best.d;
        let behind: Vec<Vec3> = self
            .follow
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&out)
                    .fold(Vec3::ZERO, |sum, (x, d)| sum - *d * *x)
            })
            .collect();
        out.extend(behind);
        if !out.iter().copied().all(finite) {
            return Err(invalid("a change that is not finite"));
        }
        Ok(out)
    }
}

// ---- the change added ---------------------------------------------------------------------------

/// How far the change `d` moves any point of `c` at its own parameter: a B-spline is within its
/// control points, and a rational curve's change is the numerator's over the weight.
fn largest_move(c: &Curve, d: &[Vec3]) -> Result<f64> {
    let furthest = d.iter().map(|x| x.length()).fold(0.0, f64::max);
    let least = if c.is_rational() {
        c.cpts().iter().map(|q| q.w).fold(f64::INFINITY, f64::min)
    } else {
        1.0
    };
    if !(least > 0.0) {
        return Err(invalid("a weight that is not positive"));
    }
    Ok(furthest / least)
}

/// `c` plus the change of control points `d` on the knots of `space`, its first point `start`
/// exactly.
fn add(c: Curve, space: &ChangeSpace, d: Vec<Vec3>, start: Vec3) -> Result<Curve> {
    let mut change = Curve::new(
        d.into_iter().map(CPoint::from_point).collect(),
        space.degree,
        space.knots.clone(),
    )?;
    // the curve's knots the change has not: every repeat of an inner knot
    let mut missing = Vec::new();
    let mut own = space.knots.iter().peekable();
    for x in c.knots().iter().take(c.m() + 1) {
        if own.peek().is_some_and(|y| *y == x) {
            own.next();
        } else {
            missing.push(*x);
        }
    }
    if !missing.is_empty() {
        change = change.refine(&missing)?;
    }
    if change.array_sizes() != c.array_sizes() {
        return Err(invalid("a change on other knots than its curve's"));
    }
    let mut out = c;
    let first_weight = out.cpts().first().map_or(NOW, |q| q.w);
    for (q, x) in out.cpts_mut().iter_mut().zip(change.cpts()) {
        q.x += x.x;
        q.y += x.y;
        q.z += x.z;
    }
    if let Some(q) = out.cpts_mut().first_mut() {
        *q = CPoint::weighted(start, first_weight);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
