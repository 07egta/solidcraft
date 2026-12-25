//! Least squares by a closed curve: the periodic spline of a given degree and knots nearest to
//! points sampled round a closed curve, smooth where it closes.
//!
//! Upstream: none (not upstream; solidcore-native).
//!
//! | Rust                | Upstream |
//! |---------------------|----------|
//! | [`approx_closed`]   | none     |
//! | [`periodic_knots`]  | none     |
//!
//! A closed curve is held as [`crate::nurbs::knots::periodic_uniform`] says: unclamped knots
//! that repeat after one period, and a control polygon that repeats its first `p` points after
//! its last. It joins itself with continuity `p - 1` at the seam as at any other simple knot
//! (Piegl and Tiller, *The NURBS Book*, 2nd ed., §12.2), whatever the points are, so nothing has
//! to be asked of the fit there, and no point of the seam is treated apart from the others.
//!
//! **The solve.** With `c` distinct points the normal matrix `NᵀN` of the least-squares fit is
//! banded but for two corners, where the last basis functions meet the first ones round the
//! seam. The `c - p` functions whose support lies inside the domain make a plain banded block
//! ([`free_normal_matrix`], the one build of that matrix); the `p` that run over the seam are
//! its border. The block is eliminated and the border's `p` by `p` system solved with what is
//! left of it (its Schur complement; Golub and Van Loan, *Matrix Computations*, 4th ed.,
//! §3.2.11), then the block's points follow. The work grows with the count of points, not its
//! cube.
//!
//! Plain floating point, not certified: the caller bounds the distance of the result
//! ([`crate::nurbs::crv_deviation::fitted`]).
//!
//! Deviations: none (no upstream counterpart). No recursion.

use crate::error::{Result, SolidError};
use crate::math::Vec3;
use crate::nurbs::crv_basic::Curve;
use crate::nurbs::crv_fit::end_directions::free_normal_matrix;
use crate::nurbs::knots::{is_periodic, KnotVector, Side};
use crate::nurbs::math::{CPoint, MatrixType, RealMatrix, LU_TOL};

const OP: &str = "nurbs::crv_fit::closed::approx_closed";

/// The knots of a closed curve of degree `p` with a simple knot at each of `breaks`, whose
/// first and last are the domain's two ends and one place on the curve: the breaks, and `p` more
/// either way, each one period off the break it repeats. `None` for fewer than `p + 1` spans.
#[must_use]
pub fn periodic_knots(breaks: &[f64], p: usize) -> Option<Vec<f64>> {
    let spans = breaks.len().checked_sub(1)?;
    if spans < p.checked_add(1)? {
        return None;
    }
    let period = breaks.last()? - breaks.first()?;
    let before = breaks.get(spans - p..spans)?.iter().map(|b| b - period);
    let after = breaks.get(1..=p)?.iter().map(|b| b + period);
    Some(before.chain(breaks.iter().copied()).chain(after).collect())
}

/// The closed curve of degree `p` on the periodic knots `knots` nearest to the points `a` at the
/// parameters `u` of its domain, by least squares ([module docs](self)): `knots.len() - p - 1`
/// control points, the last `p` of them the first `p` again, to the bit. `a` samples the curve
/// once round; the end of the domain is its start again, so a sample is given at one of the two
/// at the most.
///
/// # Errors
///
/// `InvalidInput` for knots that are not periodic
/// ([`is_periodic`]), fewer than `p + 1` distinct control points, a count of parameters that is
/// not that of the points, fewer points than control points, a parameter outside the domain, points that
/// do not fix the curve (a span with no point near it) or are not finite; those of the basis
/// evaluation.
pub fn approx_closed(a: &[Vec3], u: &[f64], knots: &KnotVector<'_>, p: usize) -> Result<Curve> {
    let bad = |why: &'static str| SolidError::invalid_input(OP, why);
    let loose = || bad("points that do not fix the curve");
    if !is_periodic(knots.knots(), p) {
        return Err(bad("knots that are not a closed curve's"));
    }
    // the distinct control points, and the last index of the polygon that repeats `p` of them
    let count = knots.knots().len().saturating_sub(2 * p + 1);
    let last = count + p - 1;
    if count <= p {
        return Err(bad("fewer control points than the degree and one"));
    }
    if a.len() != u.len() || a.len() < count {
        return Err(bad(
            "one parameter per point, and a point per control point",
        ));
    }
    let (Some(&lo), Some(&hi)) = (knots.knots().get(p), knots.knots().get(count + p)) else {
        return Err(bad("knots that are not a closed curve's"));
    };
    if !u.iter().all(|t| lo <= *t && *t <= hi) {
        return Err(bad("a parameter outside the domain"));
    }
    let inner = count - p;
    // The block of the functions `p .. count`, decomposed. Of the others `i` and `i + count` are
    // one function for `i < p`: the border.
    let block = free_normal_matrix(u, knots, last, p, p..count)
        .map_err(|_| loose())?
        .ok_or_else(loose)?;
    // N^T a and the border's rows: `coupled[r]` against the block, `corner` against itself
    let mut inner_rhs = vec![Vec3::ZERO; inner];
    let mut border_rhs = vec![Vec3::ZERO; p];
    let mut coupled = vec![vec![0.0_f64; inner]; p];
    let mut corner = vec![vec![0.0_f64; p]; p];
    for (&q, &t) in a.iter().zip(u) {
        let basis = knots.basis_eval(p, t, Side::Left)?;
        let first = basis.span.checked_sub(p).ok_or_else(loose)?;
        // each function by its distinct number: a border one, or one of the block
        let place = |i: usize| {
            let i = if i < count { i } else { i - count };
            i.checked_sub(p).ok_or(i)
        };
        for (i, &ni) in (first..).zip(&basis.values) {
            match place(i) {
                Ok(row) => *inner_rhs.get_mut(row).ok_or_else(loose)? += q * ni,
                Err(row) => {
                    *border_rhs.get_mut(row).ok_or_else(loose)? += q * ni;
                    for (j, &nj) in (first..).zip(&basis.values) {
                        let (line, at) = match place(j) {
                            Ok(col) => (coupled.get_mut(row), col),
                            Err(col) => (corner.get_mut(row), col),
                        };
                        *line.and_then(|l| l.get_mut(at)).ok_or_else(loose)? += ni * nj;
                    }
                }
            }
        }
    }
    let solved = |rhs: &[Vec3]| -> Result<Vec<Vec3>> {
        let points = block.for_back_points(rhs).map_err(|_| loose())?;
        Ok(points.iter().map(|c| Vec3::new(c.x, c.y, c.z)).collect())
    };
    // The block's points with the border's at zero, and how they follow each border point.
    let base = solved(&inner_rhs)?;
    let follow = coupled
        .iter()
        .map(|line| {
            let rhs: Vec<Vec3> = line.iter().map(|&x| Vec3::new(x, 0.0, 0.0)).collect();
            Ok(solved(&rhs)?.iter().map(|v| v.x).collect())
        })
        .collect::<Result<Vec<Vec<f64>>>>()?;
    let border =
        solve_border(&coupled, &corner, &border_rhs, &base, &follow).map_err(|_| loose())?;
    let mut points = border.clone();
    for (i, b) in base.iter().enumerate() {
        let mut q = *b;
        for (x, z) in follow.iter().zip(&border) {
            q -= *z * x.get(i).copied().unwrap_or(0.0);
        }
        points.push(q);
    }
    points.extend_from_slice(&border);
    if !points
        .iter()
        .all(|q| q.x.is_finite() && q.y.is_finite() && q.z.is_finite())
    {
        return Err(loose());
    }
    let points = points.into_iter().map(CPoint::from_point).collect();
    Curve::new(points, p, knots.knots().to_vec())
}

/// The border's points: `(D - C X) z = r - C y`, `C` the border's rows against the block, `D`
/// against itself, `X` and `y` the block's answers to `Cᵀ` and to its own right-hand side.
fn solve_border(
    coupled: &[Vec<f64>],
    corner: &[Vec<f64>],
    rhs: &[Vec3],
    base: &[Vec3],
    follow: &[Vec<f64>],
) -> Result<Vec<Vec3>> {
    let singular = || SolidError::invalid_input(OP, "a border that is not fixed");
    let top = coupled.len().checked_sub(1).ok_or_else(singular)?;
    let mut left = RealMatrix::new(top, top, MatrixType::Full, 0)?;
    let mut right = Vec::new();
    for (row, ((c, d), r)) in coupled.iter().zip(corner).zip(rhs).enumerate() {
        for (col, (x, own)) in follow.iter().zip(d).enumerate() {
            let taken: f64 = c.iter().zip(x).map(|(a, b)| a * b).sum();
            left.set(row, col, own - taken)?;
        }
        let mut q = *r;
        for (a, y) in c.iter().zip(base) {
            q -= *y * *a;
        }
        right.push(q);
    }
    left.lu_decompose()?;
    // the decomposition checks every pivot but the last
    let pivot = left.get(top, top)?;
    if pivot.is_nan() || pivot.abs() < LU_TOL {
        return Err(singular());
    }
    let points = left.for_back_points(&right)?;
    Ok(points.iter().map(|c| Vec3::new(c.x, c.y, c.z)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::det;
    use crate::nurbs::knots::periodic_uniform;
    use std::f64::consts::TAU;

    fn at(c: &Curve, t: f64, side: Side, order: usize) -> Vec3 {
        c.derivs(t, side, order).unwrap()[order]
    }

    /// `per` even steps in each span of `breaks`, without the domain's start.
    fn params(breaks: &[f64], per: u32) -> Vec<f64> {
        breaks
            .windows(2)
            .flat_map(|w| {
                (1..=per).map(|i| {
                    let x = f64::from(i) / f64::from(per);
                    w[0] * (1.0 - x) + w[1] * x
                })
            })
            .collect()
    }

    /// Points of a closed spline on its own knots, even or not, give that spline back: it is
    /// in the space, so it is its own least-squares fit. Degrees 1 to 5, down to the fewest
    /// points a closed curve has. The repeated points are the first ones to the bit, and the
    /// derivatives up to the degree less one are the same at both ends of the domain.
    #[test]
    fn a_closed_spline_is_its_own_fit() {
        for p in 1..=5_usize {
            for count in [p + 1, p + 2, 2 * p + 1, 3 * p + 4] {
                let uneven: Vec<f64> = (0..=count)
                    .map(|i| {
                        let x = i as f64 / count as f64;
                        2.0 + x + 0.3 * x * (1.0 - x)
                    })
                    .collect();
                let even = periodic_uniform(count, p).unwrap();
                for knots in [even, periodic_knots(&uneven, p).unwrap()] {
                    assert!(is_periodic(&knots, p));
                    let mut points: Vec<Vec3> = (0..count)
                        .map(|i| {
                            let i = i as f64;
                            Vec3::new(det::sin(2.0 * i), 5.0 * det::cos(i * i), i)
                        })
                        .collect();
                    points.extend_from_within(..p);
                    let pw = points.iter().map(|&q| CPoint::from_point(q)).collect();
                    let source = Curve::new(pw, p, knots.clone()).unwrap();
                    let breaks = &knots[p..=count + p];
                    let u = params(breaks, 2 * p as u32 + 3);
                    let a: Vec<Vec3> = u.iter().map(|&t| at(&source, t, Side::Left, 0)).collect();
                    let kv = KnotVector::from_slice(&knots).unwrap();
                    let fit = approx_closed(&a, &u, &kv, p).unwrap();
                    let got = fit.cpts();
                    assert_eq!(got.len(), count + p);
                    // the normal matrix of a B-spline basis has a condition number of at most
                    // about 4^(2 p): a million roundings hold degree 5
                    for (g, q) in got.iter().zip(&points) {
                        let gap = Vec3::new(g.x, g.y, g.z).distance(*q);
                        assert!(gap < 1e-9, "degree {p}, {count} points: {gap}");
                    }
                    for i in 0..p {
                        assert_eq!(got[i], got[count + i]);
                    }
                    let (lo, hi) = (breaks[0], breaks[count]);
                    for order in 0..p.min(4) {
                        let (a, b) = (
                            at(&fit, lo, Side::Right, order),
                            at(&fit, hi, Side::Left, order),
                        );
                        let size = a.length().max(b.length()).max(1.0);
                        assert!(
                            a.distance(b) <= 1e-9 * size,
                            "degree {p}, {count} points, order {order}: {a:?} {b:?}"
                        );
                    }
                }
            }
        }
    }

    /// The fit of a circle treats every span alike: its control points are the corners of a
    /// regular polygon. The circle sampled at the same places in each span is turned onto
    /// itself by one span, so the fit, which is one answer, is too: every control point is as
    /// far from the centre as the first, and from the next as the first from the second.
    #[test]
    fn a_circle_gives_a_regular_polygon() {
        let count = 9;
        let knots = periodic_uniform(count, 3).unwrap();
        let u = params(&knots[3..=count + 3], 9);
        let a: Vec<Vec3> = u
            .iter()
            .map(|t| {
                let (s, c) = det::sin_cos(TAU * t);
                Vec3::new(2.0 * c, 2.0 * s, 1.0)
            })
            .collect();
        let kv = KnotVector::from_slice(&knots).unwrap();
        let fit = approx_closed(&a, &u, &kv, 3).unwrap();
        let points: Vec<Vec3> = fit
            .cpts()
            .iter()
            .map(|c| Vec3::new(c.x, c.y, c.z))
            .collect();
        let centre = Vec3::new(0.0, 0.0, 1.0);
        let radius = points[0].distance(centre);
        let side = points[0].distance(points[1]);
        let turn = 2.0 * radius * det::sin(TAU / 18.0);
        assert!((side - turn).abs() < 1e-13 * 9.0, "{side} {turn}");
        for w in points.windows(2) {
            assert!((w[0].distance(centre) - radius).abs() < 1e-13);
            assert!((w[0].distance(w[1]) - side).abs() < 1e-13);
        }
    }

    #[test]
    fn data_that_do_not_fix_a_closed_curve_are_refused() {
        let knots = periodic_uniform(6, 3).unwrap();
        let kv = KnotVector::from_slice(&knots).unwrap();
        let u = params(&knots[3..=9], 5);
        let a = vec![Vec3::new(1.0, 2.0, 3.0); u.len()];
        let refused = |r: Result<Curve>| matches!(r, Err(SolidError::InvalidInput { .. }));
        assert!(approx_closed(&a, &u, &kv, 3).is_ok());
        assert!(refused(approx_closed(&a[1..], &u, &kv, 3)));
        assert!(refused(approx_closed(&a[..5], &u[..5], &kv, 3)));
        // every point in the first span
        let near: Vec<f64> = u.iter().map(|t| t / 6.0).collect();
        assert!(refused(approx_closed(&a, &near, &kv, 3)));
        let mut out = u.clone();
        out[0] = -0.5;
        assert!(refused(approx_closed(&a, &out, &kv, 3)));
        let mut wild = a.clone();
        wild[3].y = f64::NAN;
        assert!(refused(approx_closed(&wild, &u, &kv, 3)));
        // clamped knots, and a degree that is not theirs
        let clamped = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        let kc = KnotVector::from_slice(&clamped).unwrap();
        assert!(refused(approx_closed(&a, &u, &kc, 3)));
        assert!(refused(approx_closed(&a, &u, &kv, 0)));
        assert!(refused(approx_closed(&a, &u, &kv, usize::MAX)));
        assert_eq!(periodic_knots(&[0.0, 0.5, 1.0], 3), None);
        assert_eq!(periodic_knots(&[], 3), None);
        assert_eq!(periodic_knots(&[0.0, 1.0], usize::MAX), None);
    }
}
