//! [`align_end`]: the end of one record curve moved to meet a point of another in position,
//! tangent, curvature or its rate (G0 to G3), changed as little as that allows, with the seam
//! measured before and after. The geometry is the kernel's ([`solidcore::nurbs::crv_match`]);
//! ops reads the two records and writes the result.

use solidcore::curve::from_parameters::{from_parameters, record_of as kernel_record, EdgeCurve};
use solidcore::kernel::Kernel;
pub use solidcore::nurbs::crv_adv::p1::CurveEnd;
use solidcore::nurbs::crv_basic::Curve as NurbCurve;
use solidcore::nurbs::crv_match::{
    align_end as kernel_align_end, AlignTarget, AlignedEnd, CurveJet,
};
pub use solidcore::nurbs::crv_match::{Leave, SeamJumps};
use solidcore::nurbs::math::CPoint;
pub use solidcore::nurbs::srf_match::MatchOrder;
use solidcore::SolidError;
use solidcore_record::brep::{check_curve, check_interval, Budget, Curve};

use crate::curve::own_range;
use crate::curve_knots::{nurb_of, record_of};
use crate::session::{run, Answer};
use crate::{Error, Result};

const CALL: &str = "curve_match::align_end";

impl Answer for AlignedEnd {}

/// A record curve over a range of its own parameter (radians on a circle or ellipse); `None` is
/// the whole of it, a line from its start to its end.
#[derive(Clone, Copy, Debug)]
pub struct CurveRange<'a> {
    /// The curve.
    pub curve: &'a Curve,
    /// Its range.
    pub range: Option<[f64; 2]>,
}

impl<'a> CurveRange<'a> {
    /// The whole of `curve`.
    #[must_use]
    pub const fn whole(curve: &'a Curve) -> Self {
        Self { curve, range: None }
    }

    /// The range, checked against the record's rules.
    fn checked(&self) -> Result<[f64; 2]> {
        check_curve(self.curve, &mut Budget::input()).map_err(|_| Error::Argument)?;
        let range = self
            .range
            .or_else(|| own_range(self.curve))
            .ok_or(Error::Argument)?;
        check_interval(&range, self.curve.natural()).map_err(|_| Error::Argument)?;
        Ok(range)
    }
}

/// A curve with its end aligned.
#[derive(Clone, Debug, PartialEq)]
pub struct EndAligned {
    /// The curve: a spline, or a rational spline where the curve given is one (or an arc or an
    /// ellipse), on the parameters the curve had.
    pub curve: Curve,
    /// How the end met its target before.
    pub before: SeamJumps,
    /// How it does now, measured on the curve made.
    pub after: SeamJumps,
    /// No point of the curve moved further than this at its own parameter.
    pub moved: f64,
}

/// `curve` with its end `end` moved to meet `target` at the target's parameter `at` (of its
/// record: radians on a circle or ellipse) at `order`; the other end and the way the curve
/// arrives there stay. At one of the target's ends the curve goes on past it; inside it the curve
/// leaves the way nearer its own; `leave` says otherwise. At most `points` control points next to
/// the end move (at least the order plus one; `None`: all that may). The curve keeps its degree
/// and knots unless they have too few control points for the order.
///
/// # Errors
/// [`Error::Argument`]: a curve or range the record refuses, a parameter outside the target's
/// range, fewer points than the order plus one, a curve without a tangent at the end or the
/// target, a curve whose knots are not clamped; [`Error::Unsupported`]: a traced intersection
/// curve; the kernel's status otherwise.
pub fn align_end(
    curve: CurveRange<'_>,
    end: CurveEnd,
    target: CurveRange<'_>,
    at: f64,
    leave: Option<Leave>,
    order: MatchOrder,
    points: Option<usize>,
) -> Result<EndAligned> {
    let (own, onto) = (curve.checked()?, target.checked()?);
    let moved = spline(curve.curve, own)?;
    let made = run(CALL, |k| {
        let onto = match target_at(k, target.curve, onto, at)? {
            Ok(found) => AlignTarget {
                leave: leave.unwrap_or(found.leave),
                ..found
            },
            Err(e) => return Ok(Err(e)),
        };
        refused(kernel_align_end(&moved, end, &onto, order, points))
    })??;
    Ok(EndAligned {
        curve: record_of(&made.curve)?,
        before: made.before,
        after: made.after,
        moved: made.moved,
    })
}

/// A kernel answer whose refusal of its input is [`Error::Argument`].
fn refused<T>(made: solidcore::Result<T>) -> solidcore::Result<Result<T>> {
    match made {
        Ok(x) => Ok(Ok(x)),
        Err(SolidError::InvalidInput { .. }) => Ok(Err(Error::Argument)),
        Err(SolidError::Unsupported { reason, .. }) => Ok(Err(Error::Unsupported(reason))),
        Err(e) => Err(e),
    }
}

/// The kernel's curve of `curve` over `range`.
fn read(k: &Kernel, curve: &Curve, range: [f64; 2]) -> solidcore::Result<Result<EdgeCurve>> {
    match solidcore_convert::curve(curve) {
        Ok(record) => refused(from_parameters(k, &record, range)),
        Err(_) => Ok(Err(Error::Argument)),
    }
}

/// The target at its record parameter `at`: the start of the curve taken from there on (so a
/// conic's angle needs no conversion), or the end of the whole.
fn target_at(
    k: &Kernel,
    curve: &Curve,
    [lo, hi]: [f64; 2],
    at: f64,
) -> solidcore::Result<Result<AlignTarget>> {
    if !(at >= lo && at <= hi) {
        return Ok(Err(Error::Argument));
    }
    let last = at >= hi;
    let made = match read(k, curve, if last { [lo, hi] } else { [at, hi] })? {
        Ok(made) => made,
        Err(e) => return Ok(Err(e)),
    };
    let t = if last {
        made.interval.max()
    } else {
        made.interval.min()
    };
    let d = made.curve.evaluate(k, t, 3, last, false)?;
    let [p, d1, d2, d3, ..] = d.as_slice() else {
        return Ok(Err(Error::Argument));
    };
    let leave = if last {
        Leave::Along
    } else if at > lo {
        Leave::Nearer
    } else {
        Leave::Against
    };
    refused(CurveJet::of([*p, *d1, *d2, *d3]).map(|jet| AlignTarget { jet, leave }))
}

/// The clamped spline of `curve` over `range`: itself where it is one, else the kernel's exact
/// form of it (a line of two points, a conic's rational quadratic).
fn spline(curve: &Curve, range: [f64; 2]) -> Result<NurbCurve> {
    let whole = match curve {
        Curve::Spline { .. } | Curve::RationalSpline { .. } => nurb_of(curve)?,
        _ => {
            let form = run(CALL, |k| {
                let made = match read(k, curve, range)? {
                    Ok(made) => made,
                    Err(e) => return Ok(Err(e)),
                };
                let form = kernel_record(k, &made.curve, &made.interval)?;
                let nurbs = form.nurbs.unwrap_or(form.curve);
                let ends = [
                    made.curve.evaluate_point(k, made.interval.min())?,
                    made.curve.evaluate_point(k, made.interval.max())?,
                ];
                Ok(match solidcore_convert::record_curve(nurbs) {
                    Ok(record) => Ok((record, form.interval, ends)),
                    Err(why) => Err(Error::Record(why.0.to_owned())),
                })
            })??;
            let (record, [lo, hi], ends) = form;
            if matches!(record, Curve::Line { .. }) {
                let points = ends.iter().copied().map(CPoint::from_point).collect();
                return NurbCurve::new(points, 1, vec![lo, lo, hi, hi])
                    .map_err(|_| Error::Argument);
            }
            return part_of(&nurb_of(&record)?, [lo, hi]);
        }
    };
    part_of(&whole, range)
}

/// `curve` over `range`, itself where that is all of it.
fn part_of(curve: &NurbCurve, [lo, hi]: [f64; 2]) -> Result<NurbCurve> {
    if curve.param_bounds() == (lo, hi) {
        return Ok(curve.clone());
    }
    run(CALL, |_| refused(curve.extract_seg(lo, hi)))?
}
