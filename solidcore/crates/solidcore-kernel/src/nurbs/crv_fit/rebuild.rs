//! Any curve over an interval rebuilt as a clean spline: on the count of control points asked
//! for, or on the fewest found within a tolerance, open or closed, its largest distance from the
//! source certified.
//!
//! Upstream: none (not upstream; solidcore-native).
//!
//! | Rust              | Upstream |
//! |-------------------|----------|
//! | [`Source`]        | none     |
//! | [`Seam`]          | none     |
//! | [`Rebuild`]       | none     |
//! | [`to_count`]      | none     |
//! | [`to_tolerance`]  | none     |
//!
//! The result is on `[0, 1]`, its interior knots simple, fitted by least squares to samples of
//! the source at the source's own parameter: `[0, 1]` stands for the interval at an even speed.
//! The bound ([`certified_fit_distance_by_span`]) compares the two at equal parameters too, so
//! the fit minimises what the bound measures, and what is reported is the distance the count
//! really reaches. It also holds the distance between the two shapes, which is never more. A
//! source whose own speed is uneven (a joint where it jumps) asks for more points at a joint
//! than its shape does.
//!
//! **Open or closed** ([`Source::seam`]) is read from the curve, not asked for. The source is
//! closed where its two ends are one point (within [`MODEL_TOL`], the kernel's measure of a
//! closed curve, and nearer each other than half of how far the curve goes from its start, so
//! that a short open curve is not taken for a closed one). It turns a corner there where the
//! directions it ends and starts along are more than [`CORNER`] apart, the angle past which the
//! kernel's knot removal calls a joint a corner, or where it has none.
//!
//! - [`Seam::Open`]: a clamped spline through the two ends.
//! - [`Seam::Corner`]: a clamped spline whose first and last control points are the same point,
//!   the source's start, to the bit. The corner stays sharp.
//! - [`Seam::Smooth`]: a periodic spline ([`approx_closed`]). It joins itself at the seam as at
//!   any of its knots, with continuity one below the degree, and the seam is no special place:
//!   it need not run through the source's start.
//!
//! **Ends.** An open curve, and one with a corner, can be held to the directions the source
//! starts and ends along ([`approx_end_directions`]). An end the source reaches with no speed (its
//! last control points coincide) is left free, and [`Rebuild::held`] says so: a fit at the
//! source's parameter has no speed there either, and an end leg of no length has no direction to
//! hold. A smooth closed curve has no ends to hold.
//!
//! **To a count.** Even knots: the count fixes them, and even spans are the clean spline a
//! rebuild is asked for.
//!
//! **To a tolerance.** Two ways of placing knots are tried and the one with fewer control points
//! kept. Even knots: the count of spans is doubled until the fit is within the tolerance, then
//! the least count is closed in on by halves. Knots where they are needed: from the fewest spans
//! on, the spans past the tolerance are halved ([`Halving`]). A curve that bends alike all along
//! takes the first, one with a tight place in a plain run the second. Every fit counted is one
//! that was made and certified. The search does not try every count, so a smaller one it did
//! not meet may exist.
//!
//! Deviations: none (no upstream counterpart). No recursion: the doubling and the closing in
//! take as many rounds as the count has binary digits, and the halving adds a knot a round.

use crate::error::query::QueryFailure;
use crate::error::{Result, SolidError};
use crate::limits;
use crate::math::{Vec3, EFF_ZERO};
use crate::nurbs::crv_basic::Curve;
use crate::nurbs::crv_deviation::fitted::{
    certified_fit_distance_by_span, certified_fit_distance_floor, largest,
};
use crate::nurbs::crv_fit::closed::{approx_closed, periodic_knots};
use crate::nurbs::crv_fit::end_directions::{approx_end_directions, EndDirectionFit};
use crate::nurbs::crv_fit::within::{knots_of, samples, Halve, Halving, Round, WithinFit};
use crate::nurbs::crv_reduce::CORNER;
use crate::nurbs::knots::{clamped_uniform, periodic_uniform, KnotVector, Side, MAX_DEGREE};
use crate::nurbs::math::{gamma, MAX_DERIVATIVE, MODEL_TOL};

const OP: &str = "nurbs::crv_fit::rebuild";

/// How many places a source is looked at to tell how far it goes from its start.
const LOOKS: u32 = 16;

/// A curve to rebuild: a 3D B-spline, polynomial or rational with positive weights, clamped or
/// not, over a part of its domain.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    curve: &'a Curve,
    interval: [f64; 2],
    off: f64,
}

/// How a source closes ([module docs](self)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seam {
    /// Its two ends are two points.
    Open,
    /// It ends where it starts, and turns a corner there.
    Corner,
    /// It ends where it starts, running on along the direction it started in.
    Smooth,
}

/// A rebuilt curve ([`to_count`], [`to_tolerance`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Rebuild {
    /// The spline, on `[0, 1]`: clamped, or periodic for [`Seam::Smooth`].
    pub curve: Curve,
    /// How the source closes, and so what kind of spline `curve` is.
    pub seam: Seam,
    /// The certified bound of how far `curve` is from the source at every parameter.
    pub bound: f64,
    /// The largest distance the two reach at the parameters looked at, in plain floating point:
    /// `bound` is within a thirty-second of it and rounding.
    pub reached: f64,
    /// Where they reach it, in the source's parameter.
    pub at: f64,
    /// The source's point there.
    pub place: Vec3,
    /// Which of the two ends were to be held to the source's direction ([module docs](self)).
    pub held: [bool; 2],
    /// Whether every end of `held` leaves (or is reached) along that direction
    /// ([`WithinFit::ends_held`]); `true` where there is none.
    pub ends_held: bool,
    /// How many fits were made.
    pub fits: usize,
}

impl Rebuild {
    /// The control points of the result; those a closed smooth one repeats counted once.
    #[must_use]
    pub fn count(&self) -> usize {
        let stored = self.curve.cpts().len();
        match self.seam {
            Seam::Smooth => stored.saturating_sub(self.curve.degree()),
            Seam::Open | Seam::Corner => stored,
        }
    }
}

impl<'a> Source<'a> {
    /// `curve` over `interval`. `off` bounds how far `curve` is from what it stands for (0 where
    /// it is the thing itself; [`crate::curve::own_parameter::OwnSpline::off`]) and is added to
    /// every bound.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a curve or an interval the certificate does not take
    /// ([`certified_fit_distance_floor`]), or an `off` that is negative or not finite.
    pub fn new(curve: &'a Curve, interval: [f64; 2], off: f64) -> Result<Self> {
        certified_fit_distance_floor(curve, interval, 1)?;
        if !off.is_finite() || off < 0.0 {
            return Err(SolidError::invalid_input(OP, "a source off by no number"));
        }
        Ok(Self {
            curve,
            interval,
            off,
        })
    }

    /// The source's parameter that `x` of `[0, 1]` stands for.
    fn parameter(&self, x: f64) -> f64 {
        let [lo, hi] = self.interval;
        (lo * (1.0 - x) + hi * x).max(lo).min(hi)
    }

    /// The derivatives 0 to `order` at `x` of `[0, 1]`, by the source's own parameter, from the
    /// right at the start and from the left elsewhere.
    fn derivatives(&self, x: f64, order: usize) -> Result<Vec<Vec3>> {
        let side = if x > 0.0 { Side::Left } else { Side::Right };
        // the general basis: `Curve::eval` reads the ends of an unclamped domain as clamped
        self.curve.derivs(self.parameter(x), side, order)
    }

    /// The point at `x` of `[0, 1]`.
    fn point(&self, x: f64) -> Result<Vec3> {
        self.derivatives(x, 0)?.first().copied().ok_or_else(|| {
            SolidError::query(
                OP,
                QueryFailure::Defect {
                    why: "an evaluation that succeeds returns the point it is asked for",
                },
            )
        })
    }

    /// The unit direction the source starts along (`x` 0) or ends along (`x` 1): of its first
    /// derivative there that has a length, against the largest distance `size` it goes from its
    /// start. Near an end `C(t) - C(end)` runs as `C^(k) (t - end)^k`, so before an end an even
    /// derivative points back. With it, whether that is the first derivative: whether the source
    /// has a speed there. `None` where none has a length.
    fn direction(&self, x: f64, size: f64) -> Result<Option<(Vec3, bool)>> {
        let order = self.curve.degree().min(MAX_DERIVATIVE);
        let length = self.interval[1] - self.interval[0];
        let mut scale = 1.0;
        let derivatives = self.derivatives(x, order)?;
        for (k, d) in derivatives.iter().enumerate().skip(1) {
            scale *= length;
            let Some((len, unit)) = d.length_and_unit() else {
                continue;
            };
            if len * scale > EFF_ZERO * size {
                let back = x > 0.0 && k.is_multiple_of(2);
                return Ok(Some((if back { -unit } else { unit }, k == 1)));
            }
        }
        Ok(None)
    }

    /// How the source closes ([module docs](self)), and the directions it starts and ends along
    /// where it has a speed there.
    fn ends(&self) -> Result<(Seam, [Option<Vec3>; 2])> {
        let (start, end) = (self.point(0.0)?, self.point(1.0)?);
        let mut size = 0.0_f64;
        for i in 1..=LOOKS {
            let x = f64::from(i) / f64::from(LOOKS);
            size = size.max(self.point(x)?.distance(start));
        }
        let directions = [self.direction(0.0, size)?, self.direction(1.0, size)?];
        let along = directions.map(|d| d.and_then(|(unit, moving)| moving.then_some(unit)));
        let gap = start.distance(end);
        if gap >= MODEL_TOL || 2.0 * gap >= size {
            return Ok((Seam::Open, along));
        }
        let smooth = match directions {
            [Some((a, _)), Some((b, _))] => a.dot(b) > 0.0 && a.cross(b).length() <= CORNER,
            _ => false,
        };
        Ok((if smooth { Seam::Smooth } else { Seam::Corner }, along))
    }

    /// How the source closes, decided from its geometry ([module docs](self)).
    ///
    /// # Errors
    ///
    /// Those of the evaluation.
    pub fn seam(&self) -> Result<Seam> {
        Ok(self.ends()?.0)
    }
}

/// What every fit of one rebuild has in common.
struct Plan<'a> {
    source: Source<'a>,
    degree: usize,
    seam: Seam,
    /// The unit directions the ends are held to.
    held: [Option<Vec3>; 2],
}

impl<'a> Plan<'a> {
    /// The plan for `source`, its ends' directions held for `keep`; refuses a degree the
    /// kernel does not take and one below 2 with ends to hold.
    fn new(source: Source<'a>, degree: usize, keep: bool) -> Result<Self> {
        if degree == 0 || degree > MAX_DEGREE {
            return Err(SolidError::invalid_input(
                OP,
                "a degree of 0 or past the most",
            ));
        }
        let (seam, along) = source.ends()?;
        let held = if keep && seam != Seam::Smooth {
            along
        } else {
            [None; 2]
        };
        if degree < 2 && held.iter().any(Option::is_some) {
            return Err(SolidError::invalid_input(
                OP,
                "an end's direction kept on a degree below 2",
            ));
        }
        Ok(Self {
            source,
            degree,
            seam,
            held,
        })
    }

    /// The control points past the spans: `degree` on clamped knots, none on closed ones.
    fn past_spans(&self) -> usize {
        match self.seam {
            Seam::Smooth => 0,
            Seam::Open | Seam::Corner => self.degree,
        }
    }

    /// The fewest spans a fit can have. A closed curve needs a control point more than its
    /// degree; one span of degree 2 has a single inner control point, which cannot lie on both
    /// end lines; one of degree 1 cannot leave a point and come back to it.
    fn least_spans(&self) -> usize {
        let both = self.held.iter().all(Option::is_some);
        match self.seam {
            Seam::Smooth => self.degree.saturating_add(1),
            Seam::Corner if self.degree == 1 => 2,
            _ if self.degree == 2 && both => 2,
            _ => 1,
        }
    }

    /// The fit on `spans` even spans; `None` where they hold no samples.
    fn even(&self, spans: usize) -> Result<Option<Round>> {
        let p = self.degree;
        // more samples than the kernel allocates (`samples`): refused before the knots are built
        let sampled = p.saturating_mul(2).saturating_add(3).saturating_mul(spans);
        if !limits::fits::<Vec3>(sampled) {
            return Ok(None);
        }
        let knots = match self.seam {
            Seam::Smooth => periodic_uniform(spans, p)?,
            Seam::Open | Seam::Corner => clamped_uniform(spans.saturating_add(p), p)?,
        };
        self.on(&knots)
    }

    /// The fit with a simple knot at each of `breaks` between the first, 0, and the last, 1.
    fn at_breaks(&self, breaks: &[f64]) -> Result<Option<Round>> {
        let knots = match self.seam {
            Seam::Smooth => periodic_knots(breaks, self.degree),
            Seam::Open | Seam::Corner => knots_of(breaks, self.degree),
        };
        match knots {
            Some(knots) => self.on(&knots),
            None => Ok(None),
        }
    }

    /// The breaks of `knots`: its domain's ends and the simple knots between.
    fn breaks<'k>(&self, knots: &'k [f64]) -> &'k [f64] {
        let p = self.degree;
        let end = knots.len().saturating_sub(p);
        knots.get(p..end).unwrap_or(&[])
    }

    /// The least-squares fit on `knots` and the bound of its distance from the source over each
    /// of its spans; `None` where a span has no room for its samples.
    fn on(&self, knots: &[f64]) -> Result<Option<Round>> {
        let p = self.degree;
        let Some(params) = samples(self.breaks(knots), p) else {
            return Ok(None);
        };
        let mut data = params
            .iter()
            .map(|&x| self.source.point(x))
            .collect::<Result<Vec<Vec3>>>()?;
        let kv = KnotVector::from_slice(knots)?;
        let fit = if self.seam == Seam::Smooth {
            // the end of the domain is its start: sampled once
            let (Some(u), Some(a)) = (params.get(1..), data.get(1..)) else {
                return Ok(None);
            };
            EndDirectionFit {
                curve: approx_closed(a, u, &kv, p)?,
                start_reach: None,
                end_reach: None,
            }
        } else {
            if self.seam == Seam::Corner {
                if let (Some(&start), Some(end)) = (data.first().copied().as_ref(), data.last_mut())
                {
                    *end = start;
                }
            }
            let last = knots.len().saturating_sub(p.saturating_add(2));
            let [start, end] = self.held;
            approx_end_directions(&data, &params, &kv, last, p, start, end)?
        };
        let bounds =
            certified_fit_distance_by_span(self.source.curve, self.source.interval, &fit.curve)?
                .iter()
                .map(|s| self.with_off(s.bound))
                .collect();
        Ok(Some(Round { fit, bounds }))
    }

    /// A bound against the source's spline as one against what the spline stands for.
    fn with_off(&self, bound: f64) -> f64 {
        if self.source.off > 0.0 {
            (bound + self.source.off) * (1.0 + gamma(2))
        } else {
            bound
        }
    }

    /// The answer for the fit `round`, made as the last of `fits`.
    fn answer(&self, round: Round, fits: usize) -> Result<Rebuild> {
        let bound = round.bound();
        let [start_turn, end_turn] = round.turns(self.held[0], self.held[1]);
        let fit = WithinFit {
            curve: round.fit.curve,
            bound,
            fits,
            start_reach: round.fit.start_reach,
            end_reach: round.fit.end_reach,
            start_turn,
            end_turn,
        };
        let spans =
            certified_fit_distance_by_span(self.source.curve, self.source.interval, &fit.curve)?;
        let far = largest(&spans).ok_or_else(|| {
            SolidError::query(
                OP,
                QueryFailure::Defect {
                    why: "a fit has at least one span",
                },
            )
        })?;
        Ok(Rebuild {
            seam: self.seam,
            bound,
            reached: far.reached,
            at: self.source.parameter(far.at),
            place: self.source.point(far.at)?,
            held: self.held.map(|h| h.is_some()),
            ends_held: fit.ends_held(),
            curve: fit.curve,
            fits,
        })
    }
}

fn no_room() -> SolidError {
    SolidError::invalid_input(OP, "spans too short or too many to sample")
}

/// `source` rebuilt as a spline of `degree` with `count` control points on even knots
/// ([module docs](self)), its ends held to the source's directions there for `keep`. For a source
/// closed smoothly `count` is that of the distinct points. The caller asks
/// [`Rebuild::ends_held`]: a count too small to follow the source can bring an end to turn
/// back, and then the direction is not held.
///
/// # Errors
///
/// `InvalidInput` for a degree of 0 or past [`MAX_DEGREE`], `keep` on a degree below 2, a count
/// with too few control points for the degree (`degree + 1`; 4 for degree 2 with both ends held; 3
/// for a closed curve of degree 1) or more than the kernel allocates; those of the evaluation, the
/// fit and the certificate.
pub fn to_count(source: Source<'_>, degree: usize, count: usize, keep: bool) -> Result<Rebuild> {
    let plan = Plan::new(source, degree, keep)?;
    let spans = count
        .checked_sub(plan.past_spans())
        .filter(|&s| s >= plan.least_spans())
        .ok_or_else(|| SolidError::invalid_input(OP, "too few control points for the degree"))?;
    let round = plan.even(spans)?.ok_or_else(no_room)?;
    plan.answer(round, 1)
}

/// `source` rebuilt as a spline of `degree` within `tolerance` of it at every parameter, with the
/// fewest control points the search of the [module docs](self) finds, at most `most`; its ends
/// held as by [`to_count`]. The caller compares [`Rebuild::bound`] with its tolerance and asks
/// [`Rebuild::ends_held`]: where `most` control points do not reach it, the closest fit made is
/// given back with its bound, and where the tolerance is below what the certificate's
/// rounding comes to for the source, the first one.
///
/// # Errors
///
/// `InvalidInput` for a tolerance not finite or not positive, `most` below the fewest control points
/// of the degree, and as [`to_count`] refuses the rest.
pub fn to_tolerance(
    source: Source<'_>,
    degree: usize,
    tolerance: f64,
    keep: bool,
    most: usize,
) -> Result<Rebuild> {
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(SolidError::invalid_input(
            OP,
            "a tolerance not finite and positive",
        ));
    }
    let plan = Plan::new(source, degree, keep)?;
    let least = plan.least_spans();
    let most = most
        .checked_sub(plan.past_spans())
        .filter(|&s| s >= least)
        .ok_or_else(|| {
            SolidError::invalid_input(OP, "fewer control points allowed than the first fit needs")
        })?;
    let floor = certified_fit_distance_floor(source.curve, source.interval, degree)?;
    let reachable = plan.with_off(floor) <= tolerance;
    // Even spans, doubled until they are within the tolerance: `short` spans are not, `spans`
    // are the last tried.
    let mut spans = least;
    let mut short = least;
    let mut fits = 1_usize;
    let mut kept = plan.even(spans)?.ok_or_else(no_room)?;
    while reachable && !kept.is_within(tolerance) && spans < most {
        let next = spans.saturating_mul(2).min(most);
        let Some(round) = plan.even(next)? else {
            break;
        };
        fits += 1;
        (short, spans) = (spans, next);
        kept = nearer(kept, round, tolerance);
    }
    if !reachable {
        return plan.answer(kept, fits);
    }
    let within = kept.is_within(tolerance);
    // the least count between the two, by halves
    while within && spans.saturating_sub(short) > 1 {
        let middle = short + (spans - short) / 2;
        let Some(round) = plan.even(middle)? else {
            break;
        };
        fits += 1;
        if round.is_within(tolerance) {
            (spans, kept) = (middle, round);
        } else {
            short = middle;
        }
    }
    // Knots where they are needed, as long as that takes fewer.
    let fewer = if within {
        spans.saturating_sub(1)
    } else {
        most
    };
    if fewer >= least {
        let search = Halving {
            tolerance,
            reachable,
            each: Halve::Batch,
            most_spans: fewer,
        };
        let breaks: Vec<f64> = (0..=least).map(|i| i as f64 / least as f64).collect();
        let found = search.run(breaks, &mut |b| plan.at_breaks(b))?;
        if let Some((round, made)) = found {
            fits += made;
            if round.is_within(tolerance) {
                kept = round;
            } else if !within {
                kept = nearer(kept, round, tolerance);
            }
        }
    }
    plan.answer(kept, fits)
}

/// Of two fits, `b` where it is within the tolerance or no farther off than `a`.
fn nearer(a: Round, b: Round, tolerance: f64) -> Round {
    if b.is_within(tolerance) || b.bound() <= a.bound() {
        b
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::own_parameter::{own_spline, OwnSpline};
    use crate::eval::{Curve as Record, Frame};
    use crate::math::det;
    use crate::nurbs::math::CPoint;
    use std::f64::consts::{FRAC_PI_2, TAU};

    fn v(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3::new(x, y, z)
    }

    fn curve(points: &[Vec3], p: usize, knots: Vec<f64>) -> Curve {
        let pw = points.iter().map(|&q| CPoint::from_point(q)).collect();
        Curve::new(pw, p, knots).unwrap()
    }

    fn points(c: &Curve) -> Vec<Vec3> {
        c.cpts().iter().map(|q| v(q.x, q.y, q.z)).collect()
    }

    fn circle(radius: f64, interval: [f64; 2]) -> OwnSpline {
        let record = Record::Circle {
            frame: Frame {
                origin: [1.0, 2.0, 3.0],
                x_axis: [1.0, 0.0, 0.0],
                y_axis: [0.0, 1.0, 0.0],
            },
            radius,
        };
        own_spline(&record, interval).unwrap()
    }

    fn source(own: &OwnSpline) -> Source<'_> {
        Source::new(&own.spline, own.interval, own.off).unwrap()
    }

    fn whole(c: &Curve) -> Source<'_> {
        let p = c.degree();
        let domain = [c.knots()[p], c.knots()[c.cpts().len()]];
        Source::new(c, domain, 0.0).unwrap()
    }

    /// The point and derivatives of a rebuilt curve at an end of its domain.
    fn end(c: &Curve, x: f64) -> Vec<Vec3> {
        let side = if x > 0.0 { Side::Left } else { Side::Right };
        c.derivs(x, side, c.degree().min(MAX_DERIVATIVE)).unwrap()
    }

    /// The bound holds the distance sampled at `[0, 1]` and is within a thirty-second and
    /// rounding of it.
    fn held(s: &Source<'_>, r: &Rebuild) {
        let mut most = 0.0_f64;
        for i in 0..=4000 {
            let x = f64::from(i) / 4000.0;
            let side = if x > 0.0 { Side::Left } else { Side::Right };
            let fit = r.curve.derivs(x, side, 0).unwrap()[0];
            most = most.max(s.point(x).unwrap().distance(fit));
        }
        let rounding = 1e-11;
        assert!(most <= r.bound + rounding, "{most} past {}", r.bound);
        assert!(r.bound <= 1.04 * most + rounding, "{} for {most}", r.bound);
        assert!((r.reached - most).abs() <= 0.04 * most + rounding);
    }

    /// How far the least-squares cubic on `n` even periodic spans is from the unit circle at its
    /// angle. The splines are the sums of the shifts of one cubic B-spline by the span `h = 2 π
    /// / n`; the circle `e^(iθ)` picks out the sum `Σ_j e^(ijh) B(θ/h - j)` alone, times the
    /// factor that makes it nearest, which is the circle's product with it over its own: `φ⁴ / A`,
    /// `φ = sin(h/2) / (h/2)`, `A` the degree 7 B-spline's values at whole numbers, 2416, 1191,
    /// 120 and 1 over 5040, summed with `cos(j h)`. At a knot the sum is `(4 + 2 cos h) / 6`,
    /// and there the two are farthest apart (every wave the spline adds is in step): the
    /// distance is `φ⁴ / A (2 + cos h) / 3 - 1`. For many spans it is `h⁴ / 720`, the largest
    /// value of the fourth Bernoulli polynomial (`1/30`) over `4!`.
    fn cubic_off_circle(n: usize) -> f64 {
        let h = TAU / n as f64;
        let phi = det::sin(h / 2.0) / (h / 2.0);
        let a = (2416.0
            + 2.0 * (1191.0 * det::cos(h) + 120.0 * det::cos(2.0 * h) + det::cos(3.0 * h)))
            / 5040.0;
        det::powi(phi, 4) / a * (2.0 + det::cos(h)) / 3.0 - 1.0
    }

    /// A whole circle on `n` points: a periodic cubic whose bound is the closed form above, to
    /// a thirty-second above and a thousandth below (the fit is on nine samples a span, which
    /// changes the closed form by `(1/9)^4` of itself). The closed form is `h⁴ / 720` in the
    /// limit. The seam is a knot like the others: the point and the derivatives up to the
    /// second are the same on its two sides.
    #[test]
    fn a_circle_is_followed_to_the_fourth_power_of_its_span() {
        let radius = 25.0;
        let own = circle(radius, [0.0, TAU]);
        let s = source(&own);
        assert_eq!(s.seam().unwrap(), Seam::Smooth);
        for n in [8, 12, 16, 48] {
            for keep in [false, true] {
                let r = to_count(s, 3, n, keep).unwrap();
                assert_eq!(
                    (r.seam, r.count(), r.curve.cpts().len()),
                    (Seam::Smooth, n, n + 3)
                );
                let want = radius * cubic_off_circle(n);
                let near = want * 0.999..=want * 1.033 + 1e-12;
                assert!(near.contains(&r.bound), "{n}: {} for {want}", r.bound);
                held(&s, &r);
                let (a, b) = (end(&r.curve, 0.0), end(&r.curve, 1.0));
                for order in 0..=2 {
                    let size = radius * det::powi(TAU, order);
                    let jump = a[order as usize].distance(b[order as usize]);
                    assert!(jump <= 1e-10 * size, "{n}, order {order}: {jump}");
                }
            }
        }
        let h = TAU / 48.0;
        let limit = det::powi(h, 4) / 720.0;
        assert!((cubic_off_circle(48) / limit - 1.0).abs() < 0.01);
    }

    /// The same circle through its rational form is the reason a conic is fitted at its angle.
    /// Over a quarter, `s` from 0 to 1, the angle runs at `√2 / w(s)`, `w` the denominator, and
    /// its second derivative jumps by `J = 4 √2 - 4` where two quarters meet. No spline with a
    /// continuous second derivative follows such a jump: over the two spans `h` at a knot the
    /// nearest is off by `J h²` times the distance of `x₊² / 2` from `1, x, x², x³, x₊³` on `[-1,
    /// 1]`, which is a quarter of that of `x²` from `x, x³` on `[0, 1]`, 0.02763. On 16 points
    /// `h` is 1/4, so the bound is at least 7.1e-4 of the radius, 20 times the 3.43e-5 at the
    /// angle, but for terms of the next order in `h`; 15 times is asked.
    #[test]
    fn a_circle_at_its_angle_needs_far_fewer_points_than_at_its_rational_parameter() {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let corner = |x: f64, y: f64, w: f64| CPoint::new(25.0 * x * w, 25.0 * y * w, 0.0, w);
        let pw = vec![
            corner(1.0, 0.0, 1.0),
            corner(1.0, 1.0, w),
            corner(0.0, 1.0, 1.0),
            corner(-1.0, 1.0, w),
            corner(-1.0, 0.0, 1.0),
            corner(-1.0, -1.0, w),
            corner(0.0, -1.0, 1.0),
            corner(1.0, -1.0, w),
            corner(1.0, 0.0, 1.0),
        ];
        let knots = vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        let rational = Curve::new(pw, 2, knots).unwrap();
        let s = whole(&rational);
        assert_eq!(s.seam().unwrap(), Seam::Smooth);
        let r = to_count(s, 3, 16, false).unwrap();
        held(&s, &r);
        assert!(r.bound > 15.0 * 25.0 * cubic_off_circle(16), "{}", r.bound);
    }

    /// The fewest points for a circle within a tolerance: the closed form says how many even
    /// spans reach it, and the search finds that count, or the next where the thirty-second the
    /// bound may stand above the distance decides.
    #[test]
    fn a_circle_takes_the_count_its_tolerance_asks_for() {
        let radius = 25.0;
        let own = circle(radius, [1.0, 1.0 + TAU]);
        let s = source(&own);
        for tolerance in [1e-1, 1e-2, 1e-3, 1e-5] {
            let r = to_tolerance(s, 3, tolerance, true, 4096).unwrap();
            assert!(r.bound <= tolerance && r.ends_held);
            let least = |factor: f64| {
                (4..4096)
                    .find(|&n| radius * cubic_off_circle(n) * factor <= tolerance)
                    .unwrap()
            };
            let range = least(0.999)..=least(1.034);
            assert!(range.contains(&r.count()), "{range:?}: {}", r.count());
            held(&s, &r);
        }
    }

    /// A quarter circle on the four points of one cubic, through its ends. No cubic through them
    /// is nearer the circle than the best known one, `1.96e-4` of the radius, so no bound is
    /// below that; and the cubic with the arc's own end derivatives misses it at equal
    /// parameters by at most `(h/2)⁴ / 4! = h⁴ / 384`, `h = π/2`, which least squares does not
    /// do worse than. Held to the arc's end directions, its end legs run along them.
    #[test]
    fn a_quarter_circle_on_one_cubic_is_as_near_as_a_cubic_can_be() {
        let own = circle(1.0, [0.0, FRAC_PI_2]);
        let s = source(&own);
        assert_eq!(s.seam().unwrap(), Seam::Open);
        for keep in [false, true] {
            let r = to_count(s, 3, 4, keep).unwrap();
            let most = det::powi(FRAC_PI_2, 4) / 384.0;
            assert!((1.96e-4..=most).contains(&r.bound), "{}", r.bound);
            held(&s, &r);
            let p = points(&r.curve);
            assert!(p[0].distance(v(2.0, 2.0, 3.0)) < 1e-15);
            assert!(p[3].distance(v(1.0, 3.0, 3.0)) < 1e-15);
            if keep {
                assert!(r.ends_held);
                assert!((p[1].x - 2.0).abs() < 1e-15 && p[1].y > 2.0, "{:?}", p[1]);
                assert!((p[2].y - 3.0).abs() < 1e-15 && p[2].x > 1.0, "{:?}", p[2]);
            }
        }
    }

    /// A line is itself: on two points of degree 1 its own two ends to the bit, and on more
    /// points of a higher degree control points on the line at even shares of it (the Greville
    /// abscissae: `(0, 1/9, 1/3, 2/3, 8/9, 1)` for a cubic on three even spans).
    #[test]
    fn a_line_is_rebuilt_as_itself() {
        let (a, b) = (v(0.1, 0.2, 0.3), v(9.1, -0.7, 2.1));
        let line = curve(&[a, b], 1, vec![0.0, 0.0, 1.0, 1.0]);
        let s = whole(&line);
        let r = to_count(s, 1, 2, false).unwrap();
        assert_eq!(points(&r.curve), vec![a, b]);
        assert!(r.bound < 1e-13, "{}", r.bound);
        for keep in [false, true] {
            let r = to_count(s, 3, 6, keep).unwrap();
            assert!(r.bound < 1e-12 && r.ends_held, "{r:?}");
            let shares = [0.0, 1.0 / 9.0, 1.0 / 3.0, 2.0 / 3.0, 8.0 / 9.0, 1.0];
            for (p, x) in points(&r.curve).iter().zip(shares) {
                assert!(p.distance(a + (b - a) * x) < 1e-13, "{p:?} at {x}");
            }
            // to a tolerance: one span
            let r = to_tolerance(s, 3, 1e-9, keep, 4096).unwrap();
            assert_eq!((r.count(), r.fits), (4, 1));
        }
    }

    /// A spline rebuilt on its own degree and count is itself, whatever domain it is on: open
    /// on even knots, and closed on the periodic ones, where the seam stays its own place.
    #[test]
    fn a_spline_rebuilt_in_its_own_space_is_itself() {
        let net: Vec<Vec3> = (0..9)
            .map(|i| {
                let i = f64::from(i);
                v(10.0 * det::cos(0.7 * i), 10.0 * det::sin(0.7 * i), i)
            })
            .collect();
        for p in 2..=5_usize {
            let unit = clamped_uniform(9, p).unwrap();
            let moved: Vec<f64> = unit.iter().map(|k| 2.0 + 3.0 * k).collect();
            for knots in [unit.clone(), moved] {
                let c = curve(&net, p, knots);
                let r = to_count(whole(&c), p, 9, false).unwrap();
                assert_eq!((r.seam, r.curve.knots()), (Seam::Open, &unit[..]));
                assert!(r.bound < 1e-11, "degree {p}: {}", r.bound);
                for (a, b) in points(&r.curve).iter().zip(&net) {
                    assert!(a.distance(*b) < 1e-10, "degree {p}: {a:?} {b:?}");
                }
            }
            let ring: Vec<Vec3> = (0..9 + p)
                .map(|i| {
                    let (s, c) = det::sin_cos(TAU * (i % 9) as f64 / 9.0);
                    v((10.0 + (i % 9 % 2) as f64) * c, 6.0 * s, 0.0)
                })
                .collect();
            let c = curve(&ring, p, periodic_uniform(9, p).unwrap());
            let r = to_count(whole(&c), p, 9, true).unwrap();
            assert_eq!((r.seam, r.count()), (Seam::Smooth, 9));
            assert!(r.bound < 1e-11, "degree {p}: {}", r.bound);
            for (a, b) in points(&r.curve).iter().zip(&ring) {
                assert!(a.distance(*b) < 1e-10, "degree {p}: {a:?} {b:?}");
            }
        }
    }

    /// A drop: a cubic that leaves the origin along x and comes back to it along -y. It is
    /// closed with a corner, so the result is clamped, its last point its first to the bit, and
    /// held to the two directions. The same drop a tenth of a millimetre short of closing is
    /// open. A smooth closed source on clamped knots gives a periodic result.
    #[test]
    fn a_corner_at_the_seam_stays_and_a_smooth_seam_stays_smooth() {
        let knots = clamped_uniform(4, 3).unwrap();
        let drop = [
            v(0.0, 0.0, 0.0),
            v(30.0, 0.0, 0.0),
            v(0.0, 30.0, 0.0),
            v(0.0, 0.0, 0.0),
        ];
        let c = curve(&drop, 3, knots.clone());
        let s = whole(&c);
        assert_eq!(s.seam().unwrap(), Seam::Corner);
        for (degree, count) in [(1, 3), (2, 8), (3, 7), (5, 9)] {
            for keep in [false, degree > 1] {
                let r = to_count(s, degree, count, keep).unwrap();
                let p = points(&r.curve);
                assert_eq!((r.seam, p.len()), (Seam::Corner, count));
                assert_eq!(p[0], p[count - 1]);
                held(&s, &r);
                if keep {
                    let last = p[count - 2];
                    assert!(p[1].x > 0.0 && p[1].y == 0.0, "{:?}", p[1]);
                    assert!(last.y > 0.0 && last.x == 0.0, "{last:?}");
                }
            }
        }
        let mut short = drop;
        short[3].x = 0.1;
        let short = curve(&short, 3, knots);
        assert_eq!(whole(&short).seam().unwrap(), Seam::Open);
        // one point at the start and the end, the legs there in line and alike
        let egg = [
            v(0.0, 0.0, 0.0),
            v(10.0, 0.0, 0.0),
            v(20.0, 15.0, 0.0),
            v(0.0, 40.0, 0.0),
            v(-20.0, 15.0, 0.0),
            v(-10.0, 0.0, 0.0),
            v(0.0, 0.0, 0.0),
        ];
        let egg = curve(&egg, 3, clamped_uniform(7, 3).unwrap());
        let s = whole(&egg);
        assert_eq!(s.seam().unwrap(), Seam::Smooth);
        let r = to_tolerance(s, 3, 1e-3, true, 4096).unwrap();
        assert!(r.bound <= 1e-3 && r.curve.knots()[0] < 0.0, "{r:?}");
        held(&s, &r);
        let (a, b) = (end(&r.curve, 0.0), end(&r.curve, 1.0));
        for order in 0..=2 {
            let size = a[order].length().max(b[order].length()).max(1.0);
            assert!(a[order].distance(b[order]) <= 1e-9 * size, "{order}");
        }
    }

    /// An end whose first two control points coincide has no speed. The source's knots (thirds)
    /// are among the result's (ninths), so the result is the source, standing still at the
    /// start as it does: that end is not held, and the other, which has a speed, is.
    #[test]
    fn an_end_without_a_speed_is_left_free() {
        let net = [
            v(0.0, 0.0, 0.0),
            v(0.0, 0.0, 0.0),
            v(0.0, 6.0, 0.0),
            v(12.0, 9.0, 0.0),
            v(20.0, 4.0, 0.0),
            v(20.0, 0.0, 0.0),
        ];
        let c = curve(&net, 3, clamped_uniform(6, 3).unwrap());
        let r = to_count(whole(&c), 3, 12, true).unwrap();
        assert_eq!((r.held, r.ends_held), ([false, true], true));
        assert!(r.bound < 1e-11, "{}", r.bound);
        let p = points(&r.curve);
        assert!(p[1].length() < 1e-11, "{:?}", p[1]);
        assert!(
            (p[10].x - 20.0).abs() < 1e-13 && p[10].y > 0.0,
            "{:?}",
            p[10]
        );
        // To a tolerance the search ends too. It halves spans, so it never has a knot at a third,
        // where the source's third derivative jumps by a few thousand: around each of the two it
        // halves on until `J h³ / 384` is below the tolerance, at `h` of about a 1/500, nine
        // halvings with two new knots each at the most.
        let r = to_tolerance(whole(&c), 3, 1e-6, true, 4096).unwrap();
        assert!(
            r.bound <= 1e-6 && r.count() <= 4 + 2 * 2 * 9 + 8,
            "{} points",
            r.count()
        );
    }

    /// A plain run with a tight place in it: a bump a fiftieth of the curve wide. The knots go
    /// where they are needed, and even knots with as many points do not reach the tolerance.
    #[test]
    fn a_tight_place_takes_the_knots_and_a_plain_run_does_not() {
        let net: Vec<Vec3> = (0..=200)
            .map(|i| {
                let x = f64::from(i);
                let near = (x - 70.0) / 3.0;
                v(x, 5.0 * det::exp(-near * near), 0.0)
            })
            .collect();
        let c = curve(&net, 3, clamped_uniform(201, 3).unwrap());
        let s = whole(&c);
        let r = to_tolerance(s, 3, 1e-2, true, 4096).unwrap();
        assert!(r.bound <= 1e-2 && r.ends_held);
        held(&s, &r);
        let even = to_count(s, 3, r.count(), true).unwrap();
        assert!(even.bound > 1e-2, "{} on {}", even.bound, r.count());
        assert!(even.bound > r.bound);
    }

    /// Where the points allowed do not reach the tolerance, and where no count can, the closest
    /// and the first fit come back with their bounds.
    #[test]
    fn a_tolerance_out_of_reach_gives_the_bound_it_reached() {
        let own = circle(25.0, [0.0, TAU]);
        let s = source(&own);
        let r = to_tolerance(s, 3, 1e-6, true, 12).unwrap();
        assert!(r.bound > 1e-6 && r.count() <= 12);
        let want = 25.0 * cubic_off_circle(12);
        assert!(
            (want * 0.999..=want * 1.033).contains(&r.bound),
            "{}",
            r.bound
        );
        for tolerance in [f64::MIN_POSITIVE, 1e-300, 1e-16] {
            let r = to_tolerance(s, 3, tolerance, true, 4096).unwrap();
            assert_eq!((r.fits, r.count()), (1, 4));
            assert!(r.bound > tolerance && r.bound.is_finite());
        }
    }

    #[test]
    fn hostile_input_is_refused_or_answered_never_a_panic() {
        let own = circle(1.0, [0.0, 2.0]);
        let s = source(&own);
        let refused = |r: Result<Rebuild>| matches!(r, Err(SolidError::InvalidInput { .. }));
        for degree in [0, MAX_DEGREE + 1, usize::MAX] {
            assert!(refused(to_count(s, degree, 40, false)));
            assert!(refused(to_tolerance(s, degree, 1e-3, false, 4096)));
        }
        for count in [0, 1, 3] {
            assert!(refused(to_count(s, 3, count, false)), "{count}");
        }
        assert!(refused(to_count(s, 2, 3, true)));
        assert!(refused(to_count(s, 1, 9, true)));
        assert!(to_count(s, 3, usize::MAX, false).is_err());
        for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(refused(to_tolerance(s, 3, tolerance, false, 4096)));
        }
        assert!(refused(to_tolerance(s, 3, 1e-3, false, 3)));
        assert!(Source::new(&own.spline, [0.0, 3.0], 0.0).is_err());
        assert!(Source::new(&own.spline, [1.0, 1.0], 0.0).is_err());
        assert!(Source::new(&own.spline, [0.0, 2.0], f64::NAN).is_err());
        assert!(Source::new(&own.spline, [0.0, 2.0], -1.0).is_err());
        // a curve that is one point
        let still = curve(&[v(1.0, 1.0, 1.0); 4], 3, clamped_uniform(4, 3).unwrap());
        let r = to_count(whole(&still), 3, 6, true).unwrap();
        assert!(r.seam == Seam::Open && r.bound < 1e-14, "{r:?}");
        // an interval of a few floats: refused or answered
        let next = f64::from_bits(1.0_f64.to_bits() + 3);
        if let Ok(s) = Source::new(&own.spline, [1.0, next], 0.0) {
            let _ = to_count(s, 3, 9, true);
            let _ = to_tolerance(s, 3, 1e-3, true, 64);
        }
    }
}
