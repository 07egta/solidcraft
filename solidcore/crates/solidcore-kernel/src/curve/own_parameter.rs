//! A record's line, polyline, circle or ellipse as a polynomial spline of the record's own
//! parameter: what a fit samples, and what its certificate measures against.
//!
//! Upstream: none (not upstream; solidcore-native).
//!
//! | Rust           | Upstream |
//! |----------------|----------|
//! | [`OwnSpline`]  | none     |
//! | [`own_spline`] | none     |
//!
//! A line and a polyline are splines of degree 1 already, on the record's numbers.
//!
//! A circle or an ellipse has an exact rational form ([`super::from_parameters`]), but on
//! another parameter: a rational quadratic runs along its arc at a speed that rises and falls
//! in each quarter, and its second derivative jumps where two quarters meet. A smooth spline
//! fitted at those parameters misses the circle by the square of its span; fitted at the angle
//! it misses it by the fourth power (a cubic). So the conic is written here in its own
//! parameter, the angle: on pieces of at most an eighth of a half turn, the polynomial of
//! degree 11 with the point and the first five derivatives of the conic at both ends of the
//! piece (two-point Hermite interpolation).
//!
//! **How far it is from the conic.** On a piece of length `h` that interpolant misses a function
//! by at most `(h/2)^12 / 12!` of its twelfth derivative's largest size (Davis, *Interpolation
//! and Approximation*, §3.1), which for `cos` and `sin` is 1: with `h <= π/8` that is
//! `6.9e-18` of the radius, below the rounding of the radius itself. What the numbers round is
//! more: a sine or cosine is right to 2 units of rounding, a control point is a sum of at most
//! six terms whose coefficients add up to less than 1.4 and round fewer than 30 times, and
//! the frame and the radii enter with two products and two sums. [`OwnSpline::off`] counts all
//! of it, so a bound against the spline is one against the record when `off` is added.
//!
//! Deviations: none (no upstream counterpart). No recursion.

use core::f64::consts::{PI, TAU};

use super::from_parameters::polyline_knots;
use crate::error::{Result, SolidError};
use crate::eval::{Axes, Curve as Record};
use crate::math::{det, Vec3};
use crate::nurbs::crv_basic::Curve as NurbCurve;
use crate::nurbs::math::{gamma, CPoint};

const OP: &str = "curve::own_parameter::own_spline";

/// The degree of a conic's pieces: the point and five derivatives at each end.
const DEGREE: usize = 11;

/// The longest piece of a conic, in radians.
const PIECE: f64 = PI / 8.0;

/// A record's curve as a polynomial spline of the record's parameter ([`own_spline`]).
#[derive(Clone, Debug, PartialEq)]
pub struct OwnSpline {
    /// The spline, on clamped knots. Its domain holds `interval`.
    pub spline: NurbCurve,
    /// The part of it asked for, in the record's parameter.
    pub interval: [f64; 2],
    /// A bound of how far the spline is from the record at every parameter of `interval`,
    /// every rounding of making it included: 0 where it is the record's own points.
    pub off: f64,
}

/// `record` over `interval` as a polynomial spline of its own parameter ([module docs](self)):
/// a line (between 0 and 1 on the record's own two points), a polyline, a circle or an ellipse
/// (radians, a full turn at the most).
///
/// # Errors
///
/// `InvalidInput` for an interval not finite and increasing, past a polyline's range or past a
/// full turn of a conic, or numbers that are not finite; `Unsupported` for a spline (which is
/// one of its own parameter as it is) and for a traced intersection curve.
pub fn own_spline(record: &Record, interval: [f64; 2]) -> Result<OwnSpline> {
    let bad = |why: &'static str| SolidError::invalid_input(OP, why);
    let [lo, hi] = interval;
    if !(lo.is_finite() && hi.is_finite() && lo < hi) {
        return Err(bad("an interval that is not finite and increasing"));
    }
    let p3 = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
    match record {
        Record::Line { start, end } => line(p3(*start), p3(*end), interval),
        Record::Polyline { points } => {
            let last = points.len().saturating_sub(1) as f64;
            if lo < 0.0 || hi > last {
                return Err(bad("an interval past a polyline's range"));
            }
            let points = points.iter().map(|p| CPoint::from_point(p3(*p))).collect();
            made(points, 1, polyline_knots(last as usize + 1), interval, 0.0)
        }
        Record::Circle { frame, radius } => conic(&Axes::new(frame), [*radius; 2], interval),
        Record::Ellipse { frame, radii } => conic(&Axes::new(frame), *radii, interval),
        Record::Spline { .. } | Record::RationalSpline { .. } => Err(SolidError::Unsupported {
            operation: OP,
            reason: "a spline is one of its own parameter as it is",
        }),
        Record::SurfaceIntersection { .. } => Err(SolidError::Unsupported {
            operation: OP,
            reason: "a traced intersection curve is no spline of its parameter",
        }),
    }
}

/// The spline of `points` on `knots`, checked finite with its `off`.
fn made(
    points: Vec<CPoint>,
    degree: usize,
    knots: Vec<f64>,
    interval: [f64; 2],
    off: f64,
) -> Result<OwnSpline> {
    let finite = points
        .iter()
        .all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
    if !finite || !off.is_finite() {
        return Err(SolidError::invalid_input(OP, "numbers not finite"));
    }
    Ok(OwnSpline {
        spline: NurbCurve::new(points, degree, knots)?,
        interval,
        off,
    })
}

/// The largest coordinate of `v`.
fn largest(v: Vec3) -> f64 {
    v.x.abs().max(v.y.abs()).max(v.z.abs())
}

/// The line through `start` at 0 and `end` at 1: those two points where the interval lies
/// between them, else its points at the interval's ends, `start + t (end - start)`, each
/// coordinate right to three roundings of `|start| + |t| |end - start|`.
fn line(start: Vec3, end: Vec3, [lo, hi]: [f64; 2]) -> Result<OwnSpline> {
    if lo >= 0.0 && hi <= 1.0 {
        let points = vec![CPoint::from_point(start), CPoint::from_point(end)];
        return made(points, 1, vec![0.0, 0.0, 1.0, 1.0], [lo, hi], 0.0);
    }
    let along = end - start;
    let at = |t: f64| CPoint::from_point(start + along * t);
    let size = largest(start) + lo.abs().max(hi.abs()) * largest(along);
    let off = 2.0 * gamma(3) * size * (1.0 + gamma(4));
    made(vec![at(lo), at(hi)], 1, vec![lo, lo, hi, hi], [lo, hi], off)
}

/// The conic `o + r0 cos t x + r1 sin t y` ([module docs](self)).
fn conic(axes: &Axes, [r0, r1]: [f64; 2], [lo, hi]: [f64; 2]) -> Result<OwnSpline> {
    let bad = |why: &'static str| SolidError::invalid_input(OP, why);
    // the slack the record allows a full turn
    if hi - lo > TAU + 1e-12 * (1.0 + lo.abs().max(hi.abs())) {
        return Err(bad("an interval past a full turn"));
    }
    // at most 17: a turn holds 16
    let pieces = ((hi - lo) / PIECE).ceil().max(1.0);
    let mut breaks = vec![lo];
    for i in 1..pieces as usize {
        let share = i as f64 / pieces;
        breaks.push(lo * (1.0 - share) + hi * share);
    }
    breaks.push(hi);
    if !breaks.windows(2).all(|w| w.first() < w.get(1)) {
        return Err(bad("an interval too short to cut at its angles"));
    }
    let (x, y) = (axes.x * r0, axes.y * r1);
    let at = |[c, s]: [f64; 2]| CPoint::from_point(axes.o + x * c + y * s);
    let mut points = Vec::new();
    let mut knots = vec![lo; DEGREE + 1];
    for w in breaks.windows(2) {
        let &[a, b] = w else {
            continue;
        };
        let (from, to) = (end_points(a, b - a), end_points(b, a - b));
        if points.is_empty() {
            points.extend(from.first().map(|p| at(*p)));
        }
        points.extend(from.iter().skip(1).map(|p| at(*p)));
        points.extend(to.iter().rev().map(|p| at(*p)));
        let more = if b < hi { DEGREE } else { DEGREE + 1 };
        knots.extend(std::iter::repeat_n(b, more));
    }
    let reach = largest(axes.x) * r0 + largest(axes.y) * r1;
    // the rounding of a coordinate, and twice the interpolant's `6.9e-18` of a radius
    let rounded = gamma(48) * reach + gamma(3) * largest(axes.o);
    let off = (2.0 * rounded + 2e-17 * reach) * (1.0 + gamma(4));
    made(points, DEGREE, knots, [lo, hi], off)
}

/// The six Bézier points `(cos, sin)` nearest the angle `t` of the piece from `t` to `t + h`
/// (`h` negative for a piece that ends at `t`), from `t` on: with the falling product
/// `e_i = h/n · h/(n-1) ···` of `i` factors, the point `j` is
/// `Σ_(i <= j) C(j, i) e_i f^(i)(t)` (Piegl and Tiller, *The NURBS Book*, 2nd ed., §5.6: the end
/// derivatives of a Bézier curve are differences of its points).
fn end_points(t: f64, h: f64) -> [[f64; 2]; 6] {
    let (s, c) = det::sin_cos(t);
    // the derivatives 0 to 5 of the cosine and the sine
    let derivatives = [[c, s], [-s, c], [-c, -s], [s, -c], [c, s], [-s, c]];
    // each point from the differences so far: `C(j, i) = C(j, i - 1) (j - i + 1) / i`
    let mut out = [[0.0; 2]; 6];
    for (j, point) in out.iter_mut().enumerate() {
        let mut share = 1.0;
        for (i, d) in derivatives.iter().take(j + 1).enumerate() {
            if i > 0 {
                let choose = (j + 1).saturating_sub(i) as f64 / i as f64;
                share *= choose * (h / DEGREE.saturating_sub(i - 1) as f64);
            }
            for (x, v) in point.iter_mut().zip(d) {
                *x += share * v;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{CurveEval, Frame};
    use crate::nurbs::knots::Side;

    fn frame() -> Frame {
        Frame {
            origin: [3.0, -2.0, 5.0],
            x_axis: [0.6, 0.8, 0.0],
            y_axis: [0.0, 0.0, 1.0],
        }
    }

    /// The spline at each of 2000 even steps of the interval is the record's own point there,
    /// within `off` and the rounding of the two evaluations (some tens of roundings of the
    /// coordinates, 8 at the most here).
    fn follows(record: &Record, interval: [f64; 2]) -> OwnSpline {
        let own = own_spline(record, interval).unwrap();
        let exact = CurveEval::new(record).unwrap();
        for i in 0..=2000 {
            let x = f64::from(i) / 2000.0;
            let t = (interval[0] * (1.0 - x) + interval[1] * x).min(interval[1]);
            let p = own.spline.eval(t, Side::Left).unwrap();
            let gap = p.distance(exact.point(t).unwrap());
            assert!(
                gap <= own.off + 100.0 * f64::EPSILON * 8.0,
                "at {t}: {gap} past {}",
                own.off
            );
        }
        own
    }

    /// A whole circle, an arc across the end of the turn and an ellipse are the record's own
    /// points at every angle, to rounding: the interpolant's error is `(π/16)^12 / 12!`, some
    /// `7e-18` of the radius. A turn is cut into 16 pieces of degree 11 that share their ends.
    #[test]
    fn a_conic_is_followed_at_its_own_angle() {
        let circle = Record::Circle {
            frame: frame(),
            radius: 2.0,
        };
        let whole = follows(&circle, [0.0, TAU]);
        assert_eq!(whole.spline.cpts().len(), 16 * 11 + 1);
        assert!(whole.off < 1e-13, "{}", whole.off);
        follows(&circle, [5.0, 5.0 + 0.3]);
        follows(&circle, [-1.0, 4.0]);
        let ellipse = Record::Ellipse {
            frame: frame(),
            radii: [2.5, 0.5],
        };
        follows(&ellipse, [1.0, 1.0 + TAU]);
    }

    /// A line between its two points is those two points, to the bit; past them it is its
    /// points at the interval's ends. A polyline is its corners at whole numbers.
    #[test]
    fn a_line_and_a_polyline_are_their_own_points() {
        let (start, end) = ([0.1, 0.2, 0.3], [0.7, -0.4, 0.9]);
        let line = Record::Line { start, end };
        let own = follows(&line, [0.0, 1.0]);
        assert_eq!(own.off, 0.0);
        let ends: Vec<[f64; 3]> = own.spline.cpts().iter().map(|p| [p.x, p.y, p.z]).collect();
        assert_eq!(ends, vec![start, end]);
        follows(&line, [-2.0, 3.0]);
        let polyline = Record::Polyline {
            points: vec![[0.0; 3], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0]],
        };
        let own = follows(&polyline, [0.5, 2.0]);
        assert_eq!(own.off, 0.0);
        assert_eq!(own.spline.knots(), &[0.0, 0.0, 1.0, 2.0, 2.0]);
    }

    #[test]
    fn hostile_input_is_refused_not_a_panic() {
        let circle = Record::Circle {
            frame: frame(),
            radius: 2.0,
        };
        for interval in [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 7.0],
            [0.0, f64::INFINITY],
            [f64::NAN, 1.0],
            [-f64::MAX, f64::MAX],
        ] {
            assert!(own_spline(&circle, interval).is_err(), "{interval:?}");
        }
        // two neighbouring floats have no room for a cut, and need none
        let next = f64::from_bits(1.0_f64.to_bits() + 1);
        assert!(own_spline(&circle, [1.0, next]).is_ok());
        let wild = Record::Circle {
            frame: frame(),
            radius: f64::INFINITY,
        };
        assert!(own_spline(&wild, [0.0, 1.0]).is_err());
        let polyline = Record::Polyline {
            points: vec![[0.0; 3], [1.0, 0.0, 0.0]],
        };
        assert!(own_spline(&polyline, [0.0, 1.5]).is_err());
        assert!(own_spline(&Record::Polyline { points: vec![] }, [0.0, 1.0]).is_err());
        let spline = Record::Spline {
            knots: vec![0.0, 0.0, 1.0, 1.0],
            points: vec![[0.0; 3], [1.0, 0.0, 0.0]],
        };
        assert!(matches!(
            own_spline(&spline, [0.0, 1.0]),
            Err(SolidError::Unsupported { .. })
        ));
    }
}
