//! A certified bound of how far a fitted spline is from the curve it was fitted to, span by
//! span of the fit, for every source a fit samples: a polynomial or a rational B-spline, on
//! clamped or unclamped knots (a closed periodic curve), whole or over a part of its domain.
//!
//! Upstream: none (not upstream; solidcore-native).
//!
//! | Rust                               | Upstream |
//! |------------------------------------|----------|
//! | [`FitSpan`]                        | none     |
//! | [`certified_fit_distance_by_span`] | none     |
//! | [`certified_fit_distance_floor`]   | none     |
//! | [`largest`]                        | none     |
//!
//! [`super::certified_distance_by_span`] compares two polynomial curves by the control points
//! of their difference, once for each common span. That bound is quick, and up to some ten
//! times the largest distance: the difference of a curve and a good fit swings between the
//! data, and the control points of a swinging polynomial stand well outside it. The bound here
//! is cut down to the distance itself, so a search for the fewest control points does not
//! spend them on the bound's own slack, and it takes a rational source.
//!
//! **The difference.** Over an interval inside one span of each curve the source is
//! `A = P / w` (`w = 1` for a polynomial one) and the fit `B` a polynomial. With `c` any point,
//! `A - B = ((P - c w) - w (B - c)) / w`. The numerator `N` and `w` written on one Bernstein
//! basis of degree `p + q` have the coefficients
//! `N_i = Σ_j λ_ij (P'_j - w_j B'_(i-j))` and `W_i = Σ_j λ_ij w_j`,
//! `λ_ij = C(p, j) C(q, i - j) / C(p + q, i)` (the product of two Bernstein forms: Farouki and
//! Rajan, 1988), `P'` the control points of `P - c w` and `B'` those of `B - c`. With positive
//! weights `|A - B| = |Σ N_i b_i| / Σ W_i b_i <= max |N_i| / W_i`: a quotient of two sums with
//! positive denominators is at most the largest quotient of their terms.
//!
//! **Tight.** The piece whose quotient is largest is halved (de Casteljau at 1/2, on `N` and
//! `W`) until the largest quotient is within a thirty-second of the largest distance the curves
//! reach at the pieces' ends, or within what rounding counts for. The coefficients close in on the function
//! with the square of the length, so a few halvings do. The bound is then at most 33/32 of the
//! largest distance plus the rounding, unless the limit on halvings a span ([`HALVINGS`]) stops
//! it first; it is a bound either way.
//!
//! **Bézier points.** The control points over `[a, b]` inside one knot span are the values of
//! the span's blossom at `p - j` times `a` and `j` times `b` (Ramshaw, 1987), by de Boor's
//! recurrence. Each step is `β x + α y` with `α = (t - t_i) / d` and `β = (t_k - t) / d`, each
//! formed from its own difference: neither is negative and each is right to three roundings,
//! so every result carries a relative error on a sum of terms that do not cancel. No knot is
//! inserted, so unclamped knots and a part of the domain need nothing of their own.
//!
//! **Rounding** (docs/definitions-and-certificates.md §4.4). A level of the recurrence rounds
//! five times, the product and the sum over `j` at most `min(p, q) + 5` times more, so with
//! `K = 6 (p + q) + 10` each coordinate of `N_i` is right to `γ_K (M_A + M_B) W_i`, `M_A` and
//! `M_B` the largest coordinates of the two curves' points in the frame at `c`, and each `W_i`
//! to `γ_K W_i`. The move of a rational source's homogeneous points into that frame adds
//! `γ_3 (|P / w| + |c|)`. `D` halvings round `n D` times (`n = p + q`), on numbers no larger
//! than the first quotients. A coordinate error `e` moves a point by at most `2 e` (`√3 e`). `c`
//! is a control point of the source over the interval, so the rounding follows the curve's
//! size there, not its distance from the origin.
//!
//! **Which parameters are compared.** The fit's domain stands for the source's interval, end
//! for end. Where the two are the same two numbers, equal parameters are compared. Where they
//! are not, the straight map between them is taken at the breaks of both curves, rounded, and
//! run straight between those: an increasing map that differs from the straight one by the
//! rounding of a parameter. Every point of either curve is paired with one of the other, so
//! the bound is one of their Hausdorff distance too.
//!
//! Deviations: none (no upstream counterpart). No recursion.

use super::{finite, norm_up, shaped};
use crate::error::query::QueryFailure;
use crate::error::{Result, SolidError};
use crate::nurbs::crv_basic::Curve;
use crate::nurbs::knots::MAX_DEGREE;
use crate::nurbs::math::{gamma, pascal_triangle, NOW, NOZ};

const OP: &str = "nurbs::crv_deviation::fitted::certified_fit_distance_by_span";

/// The most halvings one span of the fit is given ([module docs](self)).
pub const HALVINGS: usize = 256;

/// How often one piece is halved at the most: past it the halves of a parameter interval
/// are within rounding of each other.
const DEEPEST: usize = 40;

/// How much larger than a distance the curves reach the bound may be left: the halving stops
/// there ([module docs](self)).
const CLOSE: f64 = 1.03125;

/// A homogeneous point: `x w`, `y w`, `z w` and `w`.
type Point = [f64; 4];

/// One span of a fit and how far the fit is from its source over it
/// ([`certified_fit_distance_by_span`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitSpan {
    /// Where the span starts, in the fit's parameter.
    pub from: f64,
    /// Where the span ends, in the fit's parameter.
    pub to: f64,
    /// A bound of the distance at every parameter of the span, every rounding included.
    pub bound: f64,
    /// The largest distance the curves reach at the parameters looked at: in plain floating
    /// point, not certified. `bound` is within a thirty-second of it and the rounding counted,
    /// unless the limit on halvings stopped the search ([module docs](self)).
    pub reached: f64,
    /// Where they reach it, in the fit's parameter.
    pub at: f64,
}

/// For each span of `fit`, in order from its domain's start to its end, a bound of how far it
/// is from `source` over `interval` at the parameters that stand for each other, and the
/// largest distance they reach ([module docs](self)).
///
/// `source` is a 3D B-spline curve, polynomial or rational with positive weights, on any
/// knots that do not decrease; `interval` lies in its domain. `fit` is a polynomial one, clamped
/// or not. Its domain stands for `interval`.
///
/// # Errors
///
/// `InvalidInput` for a 2D curve, a rational fit, a weight not positive, a number not finite, a
/// degree of 0 or past [`MAX_DEGREE`], knots that do not fit the points or decrease, a domain of
/// no length, or an interval reversed, of no length or not inside the source's domain;
/// [`QueryFailure::BoundOverflows`] when a bound overflows the floating range.
pub fn certified_fit_distance_by_span(
    source: &Curve,
    interval: [f64; 2],
    fit: &Curve,
) -> Result<Vec<FitSpan>> {
    let domain = taken(source)?;
    let on = taken(fit)?;
    if fit.cpts().iter().any(|p| p.w != NOW) {
        return Err(SolidError::invalid_input(OP, "a rational fit"));
    }
    inside(interval, domain)?;
    let a_spans = spans_over(source, interval);
    let b_spans = spans_over(fit, on);
    let (a, c) = local_source(source, &a_spans)?;
    let b = local_fit(fit, c);
    let (p, q) = (source.degree(), fit.degree());
    let n = p + q;
    let mix = product_weights(p, q)?;
    let err = rounding(p, q, &a, &b);
    let mut out: Vec<FitSpan> = Vec::new();
    let mut parts: Vec<Part> = Vec::new();
    let mut open: Option<Span> = None;
    for piece in common(&a_spans, interval, &b_spans, on) {
        if let Some(done) = open.filter(|s| s.k != piece.b.k) {
            out.push(certify(done, std::mem::take(&mut parts), n, &err)?);
            open = None;
        }
        open.get_or_insert(piece.b);
        let ends = bezier(source.knots(), p, &a.points, piece.a.k, piece.t).zip(bezier(
            fit.knots(),
            q,
            &b.points,
            piece.b.k,
            piece.s,
        ));
        let (pa, pb) = ends.ok_or_else(|| {
            defect("a span of a curve whose knots fit its points has degree + 1 of them")
        })?;
        parts.push(Part::new(difference(&pa, &pb, &mix), piece.s, 0)?);
    }
    if let Some(done) = open {
        out.push(certify(done, parts, n, &err)?);
    }
    Ok(out)
}

/// A number that no bound of [`certified_fit_distance_by_span`] for `source` over `interval`
/// and a fit of degree `degree` is below: the rounding the bounds count on the source's own
/// size. No refinement of the fit brings a bound within a tolerance under it.
///
/// It is the least of the rounding terms of a bound, those of the source's points alone, formed
/// by the operations the bounds are formed by on numbers that are never larger; each of them
/// rounds monotonically, so no bound is below it, to the bit.
///
/// # Errors
///
/// `InvalidInput` as [`certified_fit_distance_by_span`] refuses the source and the interval,
/// and for a degree of 0 or past [`MAX_DEGREE`].
pub fn certified_fit_distance_floor(
    source: &Curve,
    interval: [f64; 2],
    degree: usize,
) -> Result<f64> {
    if degree == 0 || degree > MAX_DEGREE {
        return Err(SolidError::invalid_input(
            OP,
            "a degree of 0 or past the most",
        ));
    }
    inside(interval, taken(source)?)?;
    let (a, _) = local_source(source, &spans_over(source, interval))?;
    Ok(2.0 * (gamma(roundings(source.degree(), degree)) * a.size))
}

/// The spans as one: from the first's start to the last's end, the largest of their bounds, and
/// the largest distance reached with its place (the first of equals). `None` for no span.
#[must_use]
pub fn largest(spans: &[FitSpan]) -> Option<FitSpan> {
    let mut all = *spans.first()?;
    for s in spans {
        all.to = s.to;
        all.bound = all.bound.max(s.bound);
        if s.reached > all.reached {
            (all.reached, all.at) = (s.reached, s.at);
        }
    }
    Some(all)
}

/// The kernel's own mistake, named.
fn defect(why: &'static str) -> SolidError {
    SolidError::query(OP, QueryFailure::Defect { why })
}

fn overflows() -> SolidError {
    SolidError::query(OP, QueryFailure::BoundOverflows)
}

/// The domain `[U_p, U_(n+1)]` of a curve the bound takes; the refusals of the others.
fn taken(c: &Curve) -> Result<[f64; 2]> {
    let refused = |why: &'static str| Err(SolidError::invalid_input(OP, why));
    if !shaped(c) {
        return refused("a degree of 0 or past the most, or knots that do not fit the points");
    }
    if !finite(c) {
        return refused("numbers not finite");
    }
    if c.cpts().iter().any(|p| p.z == NOZ) {
        return refused("a 2D curve");
    }
    let polynomial = c.cpts().iter().all(|p| p.w == NOW);
    if !polynomial && !c.cpts().iter().all(|p| p.w.is_finite() && p.w > 0.0) {
        return refused("a weight not positive or not finite");
    }
    if !c.knots().windows(2).all(|w| w.first() <= w.get(1)) {
        return refused("knots that decrease");
    }
    match (c.knots().get(c.degree()), c.knots().get(c.cpts().len())) {
        (Some(&lo), Some(&hi)) if lo < hi => Ok([lo, hi]),
        _ => refused("a domain of no length"),
    }
}

/// Refuses an interval that is not finite and increasing inside `domain`.
fn inside([lo, hi]: [f64; 2], domain: [f64; 2]) -> Result<()> {
    if lo.is_finite() && hi.is_finite() && lo < hi && domain[0] <= lo && hi <= domain[1] {
        return Ok(());
    }
    Err(SolidError::invalid_input(
        OP,
        "an interval not inside the source's domain",
    ))
}

/// One knot span of non-zero length, `[U_k, U_(k+1)]`, cut to an interval.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Span {
    k: usize,
    from: f64,
    to: f64,
}

/// The spans of `c` of non-zero length that `[lo, hi]`, inside its domain, reaches, in order,
/// cut to it: without a gap from `lo` to `hi`.
fn spans_over(c: &Curve, [lo, hi]: [f64; 2]) -> Vec<Span> {
    let p = c.degree();
    let domain = c.knots().get(p..=c.cpts().len()).unwrap_or(&[]);
    (p..)
        .zip(domain.windows(2))
        .filter_map(|(k, w)| match *w {
            [u, v] if u < v && u < hi && v > lo => Some(Span {
                k,
                from: u.max(lo),
                to: v.min(hi),
            }),
            _ => None,
        })
        .collect()
}

/// A curve's homogeneous points in the frame at `c`, and what the rounding is counted on.
struct Local {
    /// `P - c w` and `w`, for every control point.
    points: Vec<Point>,
    /// The largest coordinate `|P - c w| / w` of those over the spans looked at.
    size: f64,
    /// The largest `|P / w| + |c|` of those, where `P - c w` rounds on it; 0 where it does
    /// not (weights of 1).
    place: f64,
    /// The least and the largest weight of those.
    weights: [f64; 2],
}

/// `source` in the frame at one of its control points over `spans`, and that point.
fn local_source(source: &Curve, spans: &[Span]) -> Result<(Local, [f64; 3])> {
    let none = || defect("an interval of some length inside a curve's domain meets a span of it");
    let (first, last) = (
        spans.first().ok_or_else(none)?.k,
        spans.last().ok_or_else(none)?.k,
    );
    // the span `k` has the points `k - p ..= k`
    let start = first.saturating_sub(source.degree());
    let weight = |w: f64| if w == NOW { 1.0 } else { w };
    let at = source.cpts().get(first).ok_or_else(none)?;
    let w = weight(at.w);
    let c = [at.x / w, at.y / w, at.z / w];
    if !c.iter().all(|x| x.is_finite()) {
        return Err(overflows());
    }
    let mut local = Local {
        points: Vec::new(),
        size: 0.0,
        place: 0.0,
        weights: [f64::INFINITY, 0.0],
    };
    for (i, p) in source.cpts().iter().enumerate() {
        let w = weight(p.w);
        let q = [p.x - c[0] * w, p.y - c[1] * w, p.z - c[2] * w, w];
        local.points.push(q);
        if !(start..=last).contains(&i) {
            continue;
        }
        let of = |v: [f64; 3]| v[0].abs().max(v[1].abs()).max(v[2].abs());
        local.size = local.size.max(of([q[0], q[1], q[2]]) / w);
        if p.w != NOW {
            local.place = local.place.max(of([p.x, p.y, p.z]) / w + of(c));
        }
        local.weights = [local.weights[0].min(w), local.weights[1].max(w)];
    }
    Ok((local, c))
}

/// The polynomial `fit` in the frame at `c`: its points minus `c`, their weights 1.
fn local_fit(fit: &Curve, c: [f64; 3]) -> Local {
    let points: Vec<Point> = fit
        .cpts()
        .iter()
        .map(|p| [p.x - c[0], p.y - c[1], p.z - c[2], 1.0])
        .collect();
    let size = points.iter().fold(0.0_f64, |m, p| {
        m.max(p[0].abs()).max(p[1].abs()).max(p[2].abs())
    });
    Local {
        points,
        size,
        place: 0.0,
        weights: [1.0, 1.0],
    }
}

/// `K` of the module docs: how many roundings a coefficient of the difference carries.
fn roundings(p: usize, q: usize) -> usize {
    p.saturating_add(q).saturating_mul(6).saturating_add(10)
}

/// The rounding of the coefficients, before any halving.
struct Rounding {
    /// What a distance is off by at the most.
    absolute: f64,
    /// `K`: a quotient is right to `1 + γ_K`.
    count: usize,
}

fn rounding(p: usize, q: usize, a: &Local, b: &Local) -> Rounding {
    let count = roundings(p, q);
    // A product or a quotient below the normal numbers loses at most the smallest one, not a
    // share of itself. Fewer than 4096 of them enter a coefficient, each times a point's
    // coordinate or a weight, and the coefficient is divided by a weight.
    let lost = 4096.0 * f64::from_bits(1);
    let [least, most] = a.weights;
    let under = lost * ((1.0 + a.size + b.size) * (1.0 + most)) / least;
    Rounding {
        absolute: 2.0 * (gamma(count) * (a.size + b.size) + gamma(3) * a.place) + under,
        count,
    }
}

/// A piece of the common parameter inside one span of each curve: `t` in the source's
/// parameter stands for `s` in the fit's.
struct Common {
    a: Span,
    b: Span,
    t: [f64; 2],
    s: [f64; 2],
}

/// The pieces of the common parameter over which both curves are one polynomial each, in order:
/// `interval` cut at the source's breaks and at those of the fit, whose domain `on` stands for
/// it ([module docs](self)). A break is itself in the parameter of its own curve; in the
/// other's it is the straight map's value, rounded and held between its neighbours. A piece may
/// have no length in one of the two parameters, where rounding puts two breaks in the order
/// they do not have.
fn common(a: &[Span], interval: [f64; 2], b: &[Span], on: [f64; 2]) -> Vec<Common> {
    let map = |x: f64, from: [f64; 2], to: [f64; 2]| {
        if from == to {
            return x;
        }
        let share = (x - from[0]) / (from[1] - from[0]);
        to[0] * (1.0 - share) + to[1] * share
    };
    let mut out = Vec::new();
    let (mut i, mut j) = (0_usize, 0_usize);
    let (mut t, mut s) = (interval[0], on[0]);
    while let (Some(&in_a), Some(&in_b)) = (a.get(i), b.get(j)) {
        // each round passes one break of one curve, or ends
        let next_a = a.get(i + 1).map(|x| x.from);
        let next_b = b.get(j + 1).map(|x| (x.from, map(x.from, on, interval)));
        let (t_end, s_end) = match (next_a, next_b) {
            (_, Some((sb, tb))) if next_a.is_none_or(|ta| tb <= ta) => {
                j += 1;
                (tb.max(t).min(next_a.unwrap_or(interval[1])), sb)
            }
            (Some(ta), _) => {
                i += 1;
                let most = next_b.map_or(on[1], |(sb, _)| sb);
                (ta, map(ta, interval, on).max(s).min(most))
            }
            _ => {
                i += 1;
                (interval[1], on[1])
            }
        };
        if t < t_end || s < s_end {
            out.push(Common {
                a: in_a,
                b: in_b,
                t: [t, t_end],
                s: [s, s_end],
            });
        }
        (t, s) = (t_end, s_end);
    }
    out
}

/// The Bézier points over `[a, b]` of the curve of degree `p` on `knots` with the homogeneous
/// points `points`, `[a, b]` inside its span `[U_k, U_(k+1)]`: the span's blossom at `p - j`
/// times `a` and `j` times `b`, `j = 0..=p` ([module docs](self)). `None` where the knots or the
/// points do not reach.
fn bezier(
    knots: &[f64],
    p: usize,
    points: &[Point],
    k: usize,
    [a, b]: [f64; 2],
) -> Option<Vec<Point>> {
    let first = k.checked_sub(p)?;
    let net = points.get(first..=k)?;
    let mut out = Vec::new();
    for j in 0..=p {
        let mut d = [[0.0; 4]; MAX_DEGREE + 1];
        for (x, y) in d.iter_mut().zip(net) {
            *x = *y;
        }
        for r in 1..=p {
            let t = if r + j <= p { a } else { b };
            // from the last down: each takes its neighbour before this level changes it
            for m in (r..=p).rev() {
                let (&lo, &hi) = (knots.get(first + m)?, knots.get(k + m + 1 - r)?);
                let (alpha, beta) = ((t - lo) / (hi - lo), (hi - t) / (hi - lo));
                let before = *d.get(m - 1)?;
                for (x, y) in d.get_mut(m)?.iter_mut().zip(before) {
                    *x = beta * y + alpha * *x;
                }
            }
        }
        out.push(*d.get(p)?);
    }
    Some(out)
}

/// The weights of the product of two Bernstein forms of degrees `p` and `q`: for each
/// coefficient `i = 0..=p + q`, the pairs `(j, i - j)` of theirs with `λ_ij`
/// ([module docs](self)). The binomials and their products are whole numbers held exactly.
fn product_weights(p: usize, q: usize) -> Result<Vec<Vec<(usize, usize, f64)>>> {
    let triangle = pascal_triangle(p + q)?;
    let entry = |row: usize, j: usize| -> Result<f64> {
        triangle
            .get(row)
            .and_then(|r| r.get(j))
            .map(|&v| v as f64)
            .ok_or_else(|| defect("the triangle was made down to the row p + q"))
    };
    (0..=p + q)
        .map(|i| {
            (i.saturating_sub(q)..=i.min(p))
                .map(|j| {
                    let l = i - j;
                    Ok((j, l, entry(p, j)? * entry(q, l)? / entry(p + q, i)?))
                })
                .collect()
        })
        .collect()
}

/// The coefficients `(N_i, W_i)` of the difference of the source's piece `a` and the fit's `b`
/// ([module docs](self)).
fn difference(a: &[Point], b: &[Point], mix: &[Vec<(usize, usize, f64)>]) -> Vec<Point> {
    mix.iter()
        .map(|row| {
            let mut c = [0.0; 4];
            for &(j, l, share) in row {
                let (Some(&[x, y, z, w]), Some(&[u, v, t, _])) = (a.get(j), b.get(l)) else {
                    continue;
                };
                let term = [x - w * u, y - w * v, z - w * t, w];
                for (sum, d) in c.iter_mut().zip(term) {
                    *sum += share * d;
                }
            }
            c
        })
        .collect()
}

/// A piece of the difference: its coefficients, the parameters of the fit it is over, how many
/// halvings made it, and its largest quotient `|N_i| / W_i`.
struct Part {
    net: Vec<Point>,
    s: [f64; 2],
    halved: usize,
    reach: f64,
}

impl Part {
    fn new(net: Vec<Point>, s: [f64; 2], halved: usize) -> Result<Self> {
        let mut reach = 0.0_f64;
        for c in &net {
            reach = reach.max(quotient(c)?);
        }
        Ok(Self {
            net,
            s,
            halved,
            reach,
        })
    }

    /// The distances at the piece's two ends, with their parameters: a Bernstein form is its
    /// first coefficient at its start and its last at its end.
    fn ends(&self) -> Result<[(f64, f64); 2]> {
        let (Some(first), Some(last)) = (self.net.first(), self.net.last()) else {
            return Err(defect("a piece of degree p + q has p + q + 1 coefficients"));
        };
        Ok([(quotient(first)?, self.s[0]), (quotient(last)?, self.s[1])])
    }

    /// The piece's two halves (de Casteljau at 1/2).
    fn halves(&self) -> Result<[Self; 2]> {
        let mut row = self.net.clone();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        while let (Some(&first), Some(&last)) = (row.first(), row.last()) {
            left.push(first);
            right.push(last);
            row = row
                .windows(2)
                .filter_map(|w| match *w {
                    [[x, y, z, w], [a, b, c, d]] => Some([
                        0.5 * x + 0.5 * a,
                        0.5 * y + 0.5 * b,
                        0.5 * z + 0.5 * c,
                        0.5 * w + 0.5 * d,
                    ]),
                    _ => None,
                })
                .collect();
        }
        right.reverse();
        let middle = 0.5 * self.s[0] + 0.5 * self.s[1];
        let halved = self.halved + 1;
        Ok([
            Self::new(left, [self.s[0], middle], halved)?,
            Self::new(right, [middle, self.s[1]], halved)?,
        ])
    }
}

/// `|N| / W` of one coefficient, `|N|` rounded up.
fn quotient(&[x, y, z, w]: &Point) -> Result<f64> {
    let d = norm_up(x, y, z).ok_or_else(overflows)? / w;
    if d.is_finite() {
        Ok(d)
    } else {
        Err(overflows())
    }
}

/// The bound over one span of the fit from the pieces of the difference there, of degree `n`,
/// the piece with the largest quotient halved until the bound is tight ([module docs](self)).
fn certify(span: Span, mut parts: Vec<Part>, n: usize, err: &Rounding) -> Result<FitSpan> {
    let mut reached = (f64::NEG_INFINITY, span.from);
    let meet = |part: &Part, reached: &mut (f64, f64)| -> Result<()> {
        for (d, at) in part.ends()? {
            if d > reached.0 {
                *reached = (d, at);
            }
        }
        Ok(())
    };
    let mut first = 0.0_f64;
    for part in &parts {
        first = first.max(part.reach);
        meet(part, &mut reached)?;
    }
    let mut deepest = 0_usize;
    let mut left_over = HALVINGS;
    let worst = loop {
        // the piece with the largest quotient, the first of equals
        let mut most = f64::NEG_INFINITY;
        let mut at = 0_usize;
        for (i, part) in parts.iter().enumerate() {
            if part.reach > most {
                (at, most) = (i, part.reach);
            }
        }
        let Some(slot) = parts.get_mut(at) else {
            return Err(defect(
                "every span of the fit holds a piece of the common parameter",
            ));
        };
        let tight = most <= CLOSE * reached.0 + err.absolute;
        if tight || slot.halved >= DEEPEST || left_over == 0 {
            break most;
        }
        let [left, right] = slot.halves()?;
        meet(&right, &mut reached)?;
        deepest = deepest.max(right.halved);
        *slot = left;
        parts.push(right);
        left_over -= 1;
    };
    // what the halvings round, on numbers no larger than the first quotients
    let halving = gamma(n.saturating_mul(deepest));
    let grow = 1.0 + gamma(n.saturating_mul(deepest) + err.count + 2);
    let bound = ((worst + 2.0 * halving * first) * grow + err.absolute) * (1.0 + gamma(6));
    if !bound.is_finite() {
        return Err(overflows());
    }
    Ok(FitSpan {
        from: span.from,
        to: span.to,
        bound,
        reached: reached.0,
        at: reached.1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{det, Vec3};
    use crate::nurbs::crv_deviation::certified_distance;
    use crate::nurbs::knots::{clamped_uniform, periodic_uniform, Side};
    use crate::nurbs::math::CPoint;
    use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

    fn spline(points: &[[f64; 3]], knots: Vec<f64>, degree: usize) -> Curve {
        let pw = points
            .iter()
            .map(|&[x, y, z]| CPoint::from_point(Vec3::new(x, y, z)))
            .collect();
        Curve::new(pw, degree, knots).unwrap()
    }

    /// The rational curve with the Euclidean points `[x, y, z]` and the weights `w`.
    fn rational(points: &[[f64; 4]], knots: Vec<f64>, degree: usize) -> Curve {
        let pw = points
            .iter()
            .map(|&[x, y, z, w]| CPoint::new(x * w, y * w, z * w, w))
            .collect();
        Curve::new(pw, degree, knots).unwrap()
    }

    const ONE_SPAN: [f64; 2] = [0.0, 1.0];

    /// The quarter of the circle of radius `r` about `(x0, 0, 0)`, from its x axis to its y
    /// axis, as the rational quadratic with the middle weight `√2 / 2`.
    fn quarter(r: f64, x0: f64) -> Curve {
        rational(
            &[
                [x0 + r, 0.0, 0.0, 1.0],
                [x0 + r, r, 0.0, FRAC_1_SQRT_2],
                [x0, r, 0.0, 1.0],
            ],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            2,
        )
    }

    /// `4/3 (√2 - 1)`: the handle of the usual cubic of a quarter of the unit circle.
    fn handle() -> f64 {
        4.0 / 3.0 * (SQRT_2 - 1.0)
    }

    /// The cubic Bézier piece with the quarter's ends, its end tangents and its middle point.
    fn cubic_quarter(r: f64, x0: f64) -> Curve {
        let k = r * handle();
        spline(
            &[
                [x0 + r, 0.0, 0.0],
                [x0 + r, k, 0.0],
                [x0 + k, r, 0.0],
                [x0, r, 0.0],
            ],
            clamped_uniform(4, 3).unwrap(),
            3,
        )
    }

    fn point(c: &Curve, t: f64, side: Side) -> Vec3 {
        c.derivs(t, side, 0).unwrap()[0]
    }

    /// The largest distance sampled between `source` over `interval` and `fit` over its
    /// domain, `per` even steps to each span of the fit, every sample checked against its
    /// span's bound. A sample rounds too, by some tens of roundings of the coordinates:
    /// that is allowed on top of the bound.
    fn sampled(
        source: &Curve,
        interval: [f64; 2],
        fit: &Curve,
        spans: &[FitSpan],
        per: u32,
    ) -> f64 {
        let [lo, hi] = interval;
        let (from, to) = (spans[0].from, spans[spans.len() - 1].to);
        let size = source
            .cpts()
            .iter()
            .chain(fit.cpts())
            .fold(0.0_f64, |m, p| {
                let w = if p.w == NOW { 1.0 } else { p.w };
                m.max(p.x.abs() / w).max(p.y.abs() / w).max(p.z.abs() / w)
            });
        let mut most = 0.0_f64;
        for s in spans {
            for i in 0..=per {
                let share = f64::from(i) / f64::from(per);
                let u = (s.from * (1.0 - share) + s.to * share).clamp(s.from, s.to);
                let x = (u - from) / (to - from);
                let t = (lo * (1.0 - x) + hi * x).clamp(lo, hi);
                let side = if i == 0 { Side::Right } else { Side::Left };
                let d = point(source, t, side).distance(point(fit, u, side));
                let slack = 200.0 * f64::EPSILON * size;
                assert!(d <= s.bound + slack, "at {u}: {d} past {}", s.bound);
                assert!(s.reached <= s.bound, "{s:?}");
                most = most.max(d);
            }
        }
        most
    }

    /// The bound against dense sampling: never below it, and at most a thirty-second and
    /// `rounding` above. The sampling, at `per` steps a span, misses the top of the distance by
    /// `|d''| h² / 8`, less than a thousandth of it here.
    fn close(source: &Curve, interval: [f64; 2], fit: &Curve, rounding: f64) -> f64 {
        let spans = certified_fit_distance_by_span(source, interval, fit).unwrap();
        let most = sampled(source, interval, fit, &spans, 1000);
        let all = largest(&spans).unwrap();
        assert!(
            all.bound <= most * CLOSE * 1.001 + rounding,
            "{all:?} for {most}"
        );
        assert!(
            all.reached >= most / (CLOSE * 1.001) - rounding,
            "{all:?} for {most}"
        );
        all.bound
    }

    /// A rational quarter circle against the usual cubic of it. The cubic's own distance from
    /// the circle has a closed form. With the handle `k` its points
    /// `(1, 0), (1, k), (k, 1), (0, 1)` give `|B|² - 1` of degree 6, zero twice at both ends
    /// and at the middle, so it is `C t² (1 - t)² (2 t - 1)²`; the leading coefficients
    /// `2 - 3 k` and `3 k - 2` of `B` give `4 C = 2 (2 - 3 k)²`, and the largest
    /// `t² (1 - t)² (2 t - 1)²` is `1/108` (at `(2 t - 1)² = 1/3`). So the cubic runs up to
    /// `√(1 + (2 - 3 k)² / 216) - 1 = 2.725e-4` radii outside the circle. The bound is of the
    /// distance at equal parameters, which cannot be less; the two run at different speeds, so
    /// it is more, and dense sampling says how much.
    #[test]
    fn a_rational_quarter_circle_against_its_cubic_is_bounded_closely() {
        for (r, x0) in [(1.0, 0.0), (25.0, 0.0), (25.0, 1e6)] {
            let (a, b) = (quarter(r, x0), cubic_quarter(r, x0));
            let bound = close(&a, ONE_SPAN, &b, 1e-14 * (r + x0));
            let outside = r * ((1.0 + det::powi(2.0 - 3.0 * handle(), 2) / 216.0).sqrt() - 1.0);
            assert!(bound > outside, "{bound} below {outside}");
        }
    }

    /// The quartic whose y is the Chebyshev polynomial `T4` on `[0, 1]`, which swings between
    /// -1 and 1, against the line `y = 0` at its own speed: the distance is 1 at the most. Its
    /// Bernstein coefficients are 1, -7, 35/3, -7, 1, so the control points alone say 35/3. The
    /// bound says 1, within a thirty-second.
    #[test]
    fn a_swinging_difference_is_bounded_by_its_size_not_its_control_points() {
        let y = [1.0, -7.0, 35.0 / 3.0, -7.0, 1.0];
        let points: Vec<[f64; 3]> = (0..5)
            .map(|i| [f64::from(i) / 4.0, y[i as usize], 0.0])
            .collect();
        let a = spline(&points, clamped_uniform(5, 4).unwrap(), 4);
        let b = spline(
            &[[0.0; 3], [1.0, 0.0, 0.0]],
            clamped_uniform(2, 1).unwrap(),
            1,
        );
        let loose = certified_distance(&a, &b).unwrap();
        assert!((loose - 35.0 / 3.0).abs() < 1e-12, "{loose}");
        let spans = certified_fit_distance_by_span(&a, ONE_SPAN, &b).unwrap();
        let s = spans[0];
        assert!((1.0..=CLOSE + 1e-12).contains(&s.bound), "{s:?}");
        assert!((s.reached - 1.0).abs() < 1e-12, "{s:?}");
        // T4 is 1 or -1 at (1 + cos(k π / 4)) / 2
        let turns = [
            0.0,
            0.5 - 0.5 * FRAC_1_SQRT_2,
            0.5,
            0.5 + 0.5 * FRAC_1_SQRT_2,
            1.0,
        ];
        assert!(turns.iter().any(|t| (s.at - t).abs() < 1e-6), "{s:?}");
    }

    /// Weights from a thousandth to a thousand, several spans on each side at unrelated knots,
    /// degrees 1 to 5: held and close.
    #[test]
    fn uneven_weights_and_unrelated_knots_are_held_and_close() {
        let source = rational(
            &[
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 2.0, 0.0, 1e-3],
                [2.0, -1.0, 1.0, 2.0],
                [3.0, 3.0, 0.0, 1e3],
                [4.0, 0.0, 1.0, 0.5],
                [5.0, 1.0, 0.0, 30.0],
            ],
            vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0],
            3,
        );
        let wave: Vec<[f64; 3]> = (0..9)
            .map(|i| {
                let x = 5.0 * f64::from(i) / 8.0;
                [x, 1.0 + det::sin(x), 0.5]
            })
            .collect();
        for degree in 1..=5 {
            let fit = spline(&wave, clamped_uniform(9, degree).unwrap(), degree);
            close(&source, ONE_SPAN, &fit, 1e-12);
        }
    }

    /// A closed periodic curve, its knots not clamped, over its domain and over a part of it
    /// that starts and ends inside spans, against fits on a domain of their own. The cubic on
    /// the corners of a square is against its own quarter: the Bézier points of its first
    /// span, `(P0 + 4 P1 + P2) / 6`, `(2 P1 + P2) / 3`, `(P1 + 2 P2) / 3`,
    /// `(P1 + 4 P2 + P3) / 6`, are the same curve on `[0, 1]`, so the bound is rounding.
    #[test]
    fn an_unclamped_source_and_a_part_of_it_need_nothing_of_their_own() {
        let square = [
            [0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [6.0, 6.0, 0.0],
            [0.0, 6.0, 0.0],
        ];
        let mut wrapped = square.to_vec();
        wrapped.extend_from_slice(&square[..3]);
        let closed = spline(&wrapped, periodic_uniform(4, 3).unwrap(), 3);
        let first = spline(
            &[
                [5.0, 1.0, 0.0],
                [6.0, 2.0, 0.0],
                [6.0, 4.0, 0.0],
                [5.0, 5.0, 0.0],
            ],
            clamped_uniform(4, 3).unwrap(),
            3,
        );
        let spans = certified_fit_distance_by_span(&closed, [0.0, 0.25], &first).unwrap();
        assert!(spans.len() == 1 && spans[0].bound < 1e-12, "{spans:?}");
        // the whole of it and a part against a polygon at a domain of its own
        let ring: Vec<[f64; 3]> = [
            [5.0, 1.0, 0.0],
            [5.0, 5.0, 0.0],
            [1.0, 5.0, 0.0],
            [1.0, 1.0, 0.0],
            [5.0, 1.0, 0.0],
        ]
        .to_vec();
        let polygon = spline(&ring, vec![2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0], 1);
        close(&closed, [0.0, 1.0], &polygon, 1e-12);
        close(&closed, [0.1, 0.83], &polygon, 1e-12);
    }

    /// One curve on two domains whose knots do not map onto each other to the bit: thirds and
    /// sevenths of `[2, 5]` against those of `[0, 1]`. The bound is rounding: nothing is
    /// counted for the pieces the rounding leaves between two breaks that are one.
    #[test]
    fn breaks_that_differ_by_rounding_cost_nothing() {
        let inner = [1.0 / 7.0, 1.0 / 3.0, 3.0 / 7.0, 2.0 / 3.0];
        let points: Vec<[f64; 3]> = (0..8)
            .map(|i| [f64::from(i), f64::from(i * i % 5), 0.0])
            .collect();
        let knots = |lo: f64, hi: f64| {
            let mut k = vec![lo; 4];
            k.extend(inner.iter().map(|x| lo + (hi - lo) * x));
            k.extend([hi; 4]);
            k
        };
        let (a, b) = (
            spline(&points, knots(2.0, 5.0), 3),
            spline(&points, knots(0.0, 1.0), 3),
        );
        let spans = certified_fit_distance_by_span(&a, [2.0, 5.0], &b).unwrap();
        assert_eq!(spans.len(), 5);
        let all = largest(&spans).unwrap();
        assert!(all.bound < 1e-12, "{all:?}");
        assert_eq!((all.from, all.to), (0.0, 1.0));
        // no bound is below the floor
        let floor = certified_fit_distance_floor(&a, [2.0, 5.0], 3).unwrap();
        assert!(floor > 0.0 && spans.iter().all(|s| s.bound >= floor));
    }

    /// The source moved by 1/8 in z over one control point: a polynomial source, whose bound is
    /// at least the largest value of that point's basis function times 1/8 and close to it,
    /// and rounding on the spans the point does not reach.
    #[test]
    fn a_span_the_change_does_not_reach_is_at_rounding() {
        let points: Vec<[f64; 3]> = (0..12).map(|i| [f64::from(i), 0.0, 0.0]).collect();
        let knots = clamped_uniform(12, 3).unwrap();
        let a = spline(&points, knots.clone(), 3);
        let mut moved = points.clone();
        moved[6][2] = 0.125;
        let b = spline(&moved, knots, 3);
        let spans = certified_fit_distance_by_span(&a, ONE_SPAN, &b).unwrap();
        assert_eq!(spans.len(), 9);
        // point 6 of a cubic reaches the spans 3 to 6; the uniform cubic's basis function is
        // 2/3 at its middle knot
        for (i, s) in spans.iter().enumerate() {
            if (3..=6).contains(&i) {
                assert!(s.bound > 1e-3, "{i}: {s:?}");
            } else {
                assert!(s.bound < 1e-12, "{i}: {s:?}");
            }
        }
        let all = largest(&spans).unwrap();
        let top = 0.125 * 2.0 / 3.0;
        assert!((top..=top * CLOSE + 1e-12).contains(&all.bound), "{all:?}");
        assert!((all.at - 4.0 / 9.0 - 1.0 / 9.0).abs() < 1e-12, "{all:?}");
    }

    #[test]
    fn hostile_input_is_refused_not_a_panic() {
        let refused = |a: &Curve, i: [f64; 2], b: &Curve| {
            matches!(
                certified_fit_distance_by_span(a, i, b),
                Err(SolidError::InvalidInput { .. })
            )
        };
        let (a, b) = (quarter(1.0, 0.0), cubic_quarter(1.0, 0.0));
        assert!(refused(&a, ONE_SPAN, &a), "a rational fit");
        for i in [
            [0.0, 0.0],
            [1.0, 0.0],
            [-0.1, 1.0],
            [0.0, 1.1],
            [f64::NAN, 1.0],
            [0.0, f64::INFINITY],
        ] {
            assert!(refused(&a, i, &b), "{i:?}");
        }
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let c = rational(
                &[
                    [1.0, 0.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0, bad],
                    [0.0, 1.0, 0.0, 1.0],
                ],
                knots.clone(),
                2,
            );
            assert!(refused(&c, ONE_SPAN, &b), "a weight of {bad}");
        }
        let down = spline(
            &[[0.0; 3], [1.0; 3], [2.0; 3]],
            vec![0.0, 0.0, 0.0, 1.0, 0.5, 1.0],
            2,
        );
        assert!(refused(&down, ONE_SPAN, &b) && refused(&a, ONE_SPAN, &down));
        // too far apart for a bound
        let far = |x: f64| {
            spline(
                &[[x, x, 0.0], [x, x, 1.0]],
                clamped_uniform(2, 1).unwrap(),
                1,
            )
        };
        let e = certified_fit_distance_by_span(&far(8e307), ONE_SPAN, &far(-8e307)).unwrap_err();
        assert_eq!(e.query_failure(), Some(&QueryFailure::BoundOverflows));
        assert!(certified_fit_distance_floor(&a, ONE_SPAN, 0).is_err());
        assert!(certified_fit_distance_floor(&a, ONE_SPAN, usize::MAX).is_err());
        assert_eq!(largest(&[]), None);
    }
}
