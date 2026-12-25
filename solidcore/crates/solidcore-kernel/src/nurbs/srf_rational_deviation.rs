//! A certified bound of how far a rational surface, or a part of a surface, is from a polynomial
//! one at the same parameters.
//!
//! Upstream: none (not upstream; solidcore-native).
//!
//! | Rust                                  | Upstream |
//! |---------------------------------------|----------|
//! | [`certified_rational_distance_in`]    | none     |
//! | [`rational_patch_points`]             | none     |
//!
//! The rational form of [`crate::nurbs::srf_deviation::certified_distance`]. `A = H / w` is the
//! rational surface (homogeneous points `H`, positive weights `w`) and `B` the polynomial one, on
//! `A`'s domain or on a box inside it (then only `A`'s patches inside that box are compared, the
//! box's sides knots of the cutting like any other). Their difference is `A - B = (H - w B) / w`,
//! and both the numerator and the denominator are polynomials. Both surfaces are cut into Bézier
//! patches over the union of their
//! breakpoints ([`crate::nurbs::srf_deviation::certified_distance`]'s own cutting). On a patch of degrees `(p, q)` of `A`
//! and `(r, s)` of `B` the numerator is a patch of degrees `(p + r, q + s)` whose control points
//! are, by the product of Bernstein polynomials,
//! `D_k = Σ_(i + j = k) c_ij (H_i - w_i B_j)`, `c_ij = C(p, i) C(r, j) / C(p + r, k)` each way,
//! with `Σ c_ij = 1`; and the weights raised to the same degrees are `W_k = Σ c_ij w_i`, positive.
//! So
//!
//! `A - B = Σ_k β_k D_k / Σ_k β_k W_k = Σ_k λ_k (D_k / W_k)`, `λ_k = β_k W_k / Σ β W`,
//!
//! a convex combination of the points `D_k / W_k` (Farouki and Rajan 1987; Piegl and Tiller, *The
//! NURBS Book*, 2nd ed., §4.2): at no parameter of the patch are the surfaces farther apart than
//! the longest `D_k / W_k`. A polynomial `A` is taken the same way, its weights 1.
//!
//! **How close.** The patch with the largest bound is halved (de Casteljau at its middle, across
//! the direction its numerator bends in most) until that bound is within a tenth of a distance
//! the surfaces reach at a corner of a piece, or is all rounding, or the halvings are spent. The
//! control points of a halved patch close in on the patch quadratically, so few halvings are
//! needed. The bound is the largest left, so it holds wherever the halving stops; the corners say
//! only when to stop and are part of no claim.
//!
//! Rounding (docs/definitions-and-certificates.md §4.4). Both surfaces are first moved by minus
//! `A`'s first control point `c`: `H - w c` is one product and one subtraction, `γ_2 (|H| + |c| w)`
//! per coordinate, and `B - c` one subtraction. The cutting carries `γ_(12 (I + 1))` of twice the
//! size of what it cuts, `I` the knots inserted (as for two polynomial surfaces), in the points
//! and in the weights alike. With `e_H`, `e_B`, `e_w` those errors, `S_B` the size of `B` and
//! `w_max` the largest weight, each `H_i - w_i B_j` is off by `e_H + (w_max + e_w) e_B + S_B e_w`,
//! which the convex sums pass on unchanged; each sum of `N` such terms (each coefficient a
//! quotient of whole numbers below 2^53 each way: three roundings, the term's own two, its
//! product's one) rounds by `γ_(N + 8)` of `S_H + w_max S_B`. A halving forms each point through
//! at most the degree's number of midpoints, one rounding each. The points' lengths are rounded
//! up by `γ_8`, a coordinate error `e` lengthens one by at most `2 e`, and each weight is taken
//! smaller by its own error.
//!
//! Deviations: none (no upstream counterpart). No recursion: the pieces wait in a heap, and the
//! halvings are counted.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::error::query::QueryFailure;
use crate::error::{Result, SolidError};
use crate::kernel::Kernel;
use crate::nurbs::crv_deviation::norm_up;
use crate::nurbs::knots::MAX_DEGREE;
use crate::nurbs::math::{gamma, CPoint, NOW, NOZ};
use crate::nurbs::srf_basic::Surface;
use crate::nurbs::srf_deviation::{check, clamped, largest_coordinate, patch_points, patches};

const OP: &str = "nurbs::srf_rational_deviation::certified_rational_distance";

/// How much larger than a distance the surfaces reach the bound may be left: the halving stops
/// there (module docs).
const CLOSE: f64 = 1.1;

/// The halvings allowed for each patch of the cutting, spent where the bound is largest.
const HALVINGS_A_PATCH: usize = 24;

/// The halvings allowed besides, whatever the patches.
const HALVINGS_MORE: usize = 512;

/// The most control points of the patches [`certified_rational_distance_in`] makes, all together
/// before any is halved, for a surface of degrees `own` against a polynomial one of degrees
/// `other`, their knot vectors `u` and `v` (each the pair's, the surface's first): the patches
/// over the union of their breakpoints, `(p + r + 1) (q + s + 1)` points each (fewer are made
/// where the polynomial one is on a box inside the surface's domain). A caller that takes
/// surfaces it did not make bounds it first. `None` past `usize`.
#[must_use]
pub fn rational_patch_points(
    u: [&[f64]; 2],
    v: [&[f64]; 2],
    own: (usize, usize),
    other: (usize, usize),
) -> Option<usize> {
    let degrees = (own.0.checked_add(other.0)?, own.1.checked_add(other.1)?);
    patch_points(u, v, degrees)
}

/// A bound `d` with `|a(u, v) - b(u, v)| <= d` at every parameter of `b`'s domain, which is `a`'s
/// or a box inside it, every rounding of computing it included, for a surface `a` that may be
/// rational (its weights positive) and a polynomial surface `b` (module docs). The bound is within a tenth of the
/// largest distance the surfaces reach, but for rounding and for surfaces that spend the
/// halvings. The work polls `k`'s cancel token at each row of patches and at each halving.
///
/// # Errors
///
/// `InvalidInput` for a rational `b`, a weight not positive or lost to rounding beside the
/// largest, a 2D surface, a number not finite, a degree outside `1..=MAX_DEGREE` or knots that do
/// not fit the net, knots not clamped, or a domain of `b` that is not within `a`'s;
/// [`QueryFailure::BoundOverflows`] when the bound overflows the floating range; those of the
/// refinement and the extraction; `Cancelled` when `k` is cancelled.
pub fn certified_rational_distance_in(k: &Kernel, a: &Surface, b: &Surface) -> Result<f64> {
    let poll = || k.check_cancelled(OP);
    check_rational(a)?;
    check(b)?;
    let ends = |k: &[f64]| (k.first().copied(), k.last().copied());
    if !(within(b.u_knots(), a.u_knots()) && within(b.v_knots(), a.v_knots())) {
        return Err(SolidError::invalid_input(
            OP,
            "a polynomial surface not on a box of the other's domain",
        ));
    }
    let overflow = || SolidError::query(OP, QueryFailure::BoundOverflows);
    // both moved by minus `a`'s first point: any point does, so its own rounding is none
    let first = a.cpt(0, 0)?;
    let w0 = weight(first);
    let c = [first.x / w0, first.y / w0, first.z / w0];
    if !c.iter().all(|x| x.is_finite()) {
        return Err(overflow());
    }
    let [cx, cy, cz] = c;
    let c_max = cx.abs().max(cy.abs()).max(cz.abs());
    let mut w_max = 0.0_f64;
    let mut moved_from = 0.0_f64;
    let a_net = a
        .rows()
        .map(|row| {
            row.iter()
                .map(|p| {
                    let w = weight(*p);
                    w_max = w_max.max(w);
                    moved_from =
                        moved_from.max(p.x.abs().max(p.y.abs()).max(p.z.abs()) + c_max * w);
                    CPoint::new(p.x - cx * w, p.y - cy * w, p.z - cz * w, w)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let a_local = Surface::new(
        a_net,
        a.p(),
        a.q(),
        a.u_knots().to_vec(),
        a.v_knots().to_vec(),
    )?;
    let b_net = b
        .rows()
        .map(|row| {
            row.iter()
                .map(|p| CPoint::new(p.x - cx, p.y - cy, p.z - cz, NOW))
                .collect::<Vec<_>>()
        })
        .collect();
    let b_local = Surface::new(
        b_net,
        b.p(),
        b.q(),
        b.u_knots().to_vec(),
        b.v_knots().to_vec(),
    )?;
    let (size_h, size_b) = (largest_coordinate(&a_local), largest_coordinate(&b_local));
    // the cutting, with the error it carries for a size of 1 (none is raised)
    let (pa, unit_a) = patches(&a_local, &b_local, a.degrees(), 1.0, &poll)?;
    let (pb, unit_b) = patches(&b_local, &a_local, b.degrees(), 1.0, &poll)?;
    let e_h = unit_a * size_h + gamma(2) * moved_from;
    let e_b = unit_b * size_b + gamma(2) * size_b;
    let e_w = unit_a * w_max;
    let term_error = e_h + (w_max + e_w) * e_b + size_b * e_w;
    let term_size = size_h + w_max * size_b;
    let mismatch = || {
        SolidError::query(OP, QueryFailure::Defect { why: "both surfaces are cut into Bézier patches at the union of their knots, so their patches pair up span by span" })
    };
    // `a`'s patches inside `b`'s domain, which its cuts end at
    let pa: Vec<Vec<&Surface>> = pa
        .iter()
        .map(|row| {
            row.iter()
                .filter(|x| within(x.u_knots(), b.u_knots()) && within(x.v_knots(), b.v_knots()))
                .collect::<Vec<_>>()
        })
        .filter(|row| !row.is_empty())
        .collect();
    if pa.len() != pb.len() {
        return Err(mismatch());
    }
    let mut waiting: BinaryHeap<Waiting> = BinaryHeap::new();
    let mut reached = 0.0_f64;
    let mut made: usize = 0;
    for (ra, rb) in pa.iter().zip(&pb) {
        poll()?;
        if ra.len() != rb.len() {
            return Err(mismatch());
        }
        for (x, y) in ra.iter().zip(rb) {
            if ends(x.u_knots()) != ends(y.u_knots()) || ends(x.v_knots()) != ends(y.v_knots()) {
                return Err(mismatch());
            }
            let piece = Piece::product(x, y, term_error, term_size, e_w, w_max)?;
            reached = reached.max(piece.reached());
            let (upper, floor) = piece.bound().ok_or_else(lost_weight)?;
            waiting.push(Waiting {
                upper,
                floor,
                order: Reverse(made),
                piece,
            });
            made = made.saturating_add(1);
        }
    }
    let mut halvings = made
        .saturating_mul(HALVINGS_A_PATCH)
        .saturating_add(HALVINGS_MORE);
    let largest = loop {
        let Some(top) = waiting.pop() else {
            return Err(mismatch());
        };
        let done = top.upper <= CLOSE * reached || top.upper <= 2.0 * top.floor || halvings == 0;
        if done || !top.upper.is_finite() {
            break top.upper;
        }
        poll()?;
        halvings = halvings.saturating_sub(1);
        for piece in top.piece.halved() {
            reached = reached.max(piece.reached());
            let (upper, floor) = piece.bound().ok_or_else(lost_weight)?;
            waiting.push(Waiting {
                // a half's own bound, or the whole's where rounding makes that the smaller
                upper: upper.min(top.upper),
                floor,
                order: Reverse(made),
                piece,
            });
            made = made.saturating_add(1);
        }
    };
    if !largest.is_finite() {
        return Err(overflow());
    }
    Ok(largest)
}

/// Whether the range of the knots `inner` is within that of `outer`.
fn within(inner: &[f64], outer: &[f64]) -> bool {
    match (inner.first(), inner.last(), outer.first(), outer.last()) {
        (Some(a), Some(b), Some(lo), Some(hi)) => lo <= a && b <= hi,
        _ => false,
    }
}

/// The refusal of a weight so far below the largest that the rounding of cutting the net may
/// have lost it.
fn lost_weight() -> SolidError {
    SolidError::invalid_input(OP, "a weight lost to rounding beside the largest")
}

/// A control point's weight: 1 on a polynomial surface.
fn weight(p: CPoint) -> f64 {
    if p.w == NOW {
        1.0
    } else {
        p.w
    }
}

/// Refuses a surface the bound does not take as its rational one
/// ([`certified_rational_distance_in`]'s errors).
fn check_rational(s: &Surface) -> Result<()> {
    if !s.is_rational() {
        return check(s);
    }
    let (p, q) = s.degrees();
    let rows = s.n().saturating_add(1);
    let cols = s.m().saturating_add(1);
    if !((1..=MAX_DEGREE).contains(&p)
        && (1..=MAX_DEGREE).contains(&q)
        && s.u_knots().len() == rows + p + 1
        && s.v_knots().len() == cols + q + 1)
    {
        return Err(SolidError::invalid_input(
            OP,
            "a degree of 0 or past the most, or knots that do not fit the net",
        ));
    }
    if s.rows().flatten().any(|c| c.z == NOZ) {
        return Err(SolidError::invalid_input(OP, "a 2D surface"));
    }
    let finite = s
        .rows()
        .flatten()
        .all(|c| c.x.is_finite() && c.y.is_finite() && c.z.is_finite() && c.w.is_finite())
        && s.u_knots().iter().chain(s.v_knots()).all(|k| k.is_finite());
    if !finite {
        return Err(SolidError::invalid_input(OP, "numbers not finite"));
    }
    // (a polynomial point's mark is a negative weight, so a net that mixes the two is refused)
    if !s.rows().flatten().all(|c| c.w > 0.0) {
        return Err(SolidError::invalid_input(
            OP,
            "a weight that is not positive",
        ));
    }
    if !clamped(s.u_knots(), p) || !clamped(s.v_knots(), q) {
        return Err(SolidError::invalid_input(OP, "knots not clamped"));
    }
    Ok(())
}

/// The binomials `C(n, 0) ..= C(n, n)`, whole numbers below 2^53 for `n` at most twice
/// [`MAX_DEGREE`].
fn binomials(n: usize) -> Vec<f64> {
    let mut row = vec![1.0_f64];
    for _ in 0..n {
        let inner: Vec<f64> = row.windows(2).map(|w| w.iter().sum()).collect();
        row = std::iter::once(1.0)
            .chain(inner)
            .chain(std::iter::once(1.0))
            .collect();
    }
    row
}

/// The coefficients of the product of Bernstein polynomials of degrees `p` and `r`:
/// `out[i][j] = C(p, i) C(r, j) / C(p + r, i + j)`.
fn product_coefficients(p: usize, r: usize) -> Vec<Vec<f64>> {
    let (of_p, of_r, of_both) = (binomials(p), binomials(r), binomials(p.saturating_add(r)));
    of_p.iter()
        .enumerate()
        .map(|(i, x)| {
            of_r.iter()
                .zip(of_both.iter().skip(i))
                .map(|(y, z)| x * y / z)
                .collect()
        })
        .collect()
}

/// A Bézier patch of the numerator and the weights raised with it: `[dx, dy, dz, w]` at each
/// control point, row by row.
struct Piece {
    /// The points along v.
    cols: usize,
    net: Vec<[f64; 4]>,
    /// What each coordinate and each weight may be off by, the halvings not counted.
    error: [f64; 2],
    /// The largest coordinate and weight of the patch the piece is a part of.
    size: [f64; 2],
    /// The midpoints taken behind any one number.
    midpoints: usize,
}

impl Piece {
    /// The numerator `H - w B` and the weights of patch `x` of the rational surface and patch
    /// `y` of the polynomial one, `term_error` and `term_size` the error and the size of one
    /// term `H_i - w_i B_j`, `e_w` and `w_max` the weights'.
    fn product(
        x: &Surface,
        y: &Surface,
        term_error: f64,
        term_size: f64,
        e_w: f64,
        w_max: f64,
    ) -> Result<Self> {
        let ((p, q), (r, s)) = (x.degrees(), y.degrees());
        let (along_u, along_v) = (product_coefficients(p, r), product_coefficients(q, s));
        let cols = q.saturating_add(s).saturating_add(1);
        let rows = p.saturating_add(r).saturating_add(1);
        let mut net = vec![vec![[0.0_f64; 4]; cols]; rows];
        for ((i, row_x), cu) in x.rows().enumerate().zip(&along_u) {
            for ((j, row_y), a) in y.rows().enumerate().zip(cu) {
                let Some(out) = net.get_mut(i.saturating_add(j)) else {
                    continue;
                };
                for ((k, h), cv) in row_x.iter().enumerate().zip(&along_v) {
                    let w = weight(*h);
                    for ((b, e), to) in row_y.iter().zip(cv).zip(out.iter_mut().skip(k)) {
                        let c = a * e;
                        let term = [h.x - w * b.x, h.y - w * b.y, h.z - w * b.z, w];
                        for (sum, t) in to.iter_mut().zip(term) {
                            *sum += c * t;
                        }
                    }
                }
            }
        }
        let net: Vec<[f64; 4]> = net.into_iter().flatten().collect();
        // the terms of the longest sum
        let terms = p
            .min(r)
            .saturating_add(1)
            .saturating_mul(q.min(s).saturating_add(1));
        let rounding = gamma(terms.saturating_add(8));
        let largest = |pick: &dyn Fn(&[f64; 4]) -> f64| net.iter().map(pick).fold(0.0, f64::max);
        let size = [
            largest(&|[x, y, z, _]| x.abs().max(y.abs()).max(z.abs())),
            largest(&|[_, _, _, w]| *w),
        ];
        if !size.iter().all(|s| s.is_finite()) {
            return Err(SolidError::query(OP, QueryFailure::BoundOverflows));
        }
        Ok(Self {
            cols,
            net,
            error: [term_error + rounding * term_size, e_w + rounding * w_max],
            size,
            midpoints: 0,
        })
    }

    /// The largest distance the piece's control points allow, every rounding included, and how
    /// much of it is rounding alone; `None` where a weight may not be positive.
    fn bound(&self) -> Option<(f64, f64)> {
        let [e, e_w] = self.error;
        let [size, w_size] = self.size;
        let halved = gamma(self.midpoints);
        let (e, e_w) = (e + halved * size, e_w + halved * w_size);
        let (mut upper, mut floor) = (0.0_f64, 0.0_f64);
        for &[x, y, z, w] in &self.net {
            let least = w - e_w;
            if least.is_nan() || least <= 0.0 {
                return None;
            }
            let length = norm_up(x, y, z).unwrap_or(f64::INFINITY);
            let grow = 1.0 + gamma(8);
            upper = upper.max((length + 2.0 * e) / least * grow);
            floor = floor.max(2.0 * e / least * grow);
        }
        Some((upper, floor))
    }

    /// The largest of the distances at the piece's corners, which the surfaces reach there but
    /// for rounding: used only to stop halving.
    fn reached(&self) -> f64 {
        let last = self.net.len().saturating_sub(1);
        let across = self.cols.saturating_sub(1);
        [0, across, last.saturating_sub(across), last]
            .iter()
            .filter_map(|&i| self.net.get(i))
            .map(|&[x, y, z, w]| norm_up(x, y, z).unwrap_or(f64::INFINITY) / w)
            .fold(0.0, f64::max)
    }

    /// The piece's rows (along u) for `true`, its columns for `false`, each a line of points.
    fn lines(&self, by_row: bool) -> Vec<Vec<[f64; 4]>> {
        let rows: Vec<Vec<[f64; 4]>> = self
            .net
            .chunks(self.cols.max(1))
            .map(<[[f64; 4]]>::to_vec)
            .collect();
        if by_row {
            rows
        } else {
            turned(&rows)
        }
    }

    /// The piece cut at the middle of the direction its numerator bends in most (the largest
    /// second difference of its control points): the two halves.
    fn halved(&self) -> [Self; 2] {
        let bend = |lines: &[Vec<[f64; 4]>]| {
            lines
                .iter()
                .flat_map(|l| l.windows(3))
                .map(|w| match w {
                    [a, b, c] => a
                        .iter()
                        .zip(b)
                        .zip(c)
                        .take(3)
                        .map(|((a, b), c)| (a - 2.0 * b + c).abs())
                        .fold(0.0_f64, f64::max),
                    _ => 0.0,
                })
                .fold(0.0_f64, f64::max)
        };
        let (rows, columns) = (self.lines(true), self.lines(false));
        // along a row v runs, along a column u
        let in_v = bend(&rows) > bend(&columns);
        let lines = if in_v { rows } else { columns };
        let degree = lines.first().map_or(0, |l| l.len().saturating_sub(1));
        let (low, high): (Vec<_>, Vec<_>) = lines.iter().map(|l| halves(l)).unzip();
        let midpoints = self.midpoints.saturating_add(degree);
        [low, high].map(|half| {
            let half = if in_v { half } else { turned(&half) };
            Self {
                cols: self.cols,
                net: half.into_iter().flatten().collect(),
                error: self.error,
                size: self.size,
                midpoints,
            }
        })
    }
}

/// Rows of points read as columns.
fn turned(rows: &[Vec<[f64; 4]>]) -> Vec<Vec<[f64; 4]>> {
    let cols = rows.first().map_or(0, Vec::len);
    (0..cols)
        .map(|j| rows.iter().filter_map(|r| r.get(j).copied()).collect())
        .collect()
}

/// A Bézier line of control points cut at its middle (de Casteljau).
fn halves(line: &[[f64; 4]]) -> (Vec<[f64; 4]>, Vec<[f64; 4]>) {
    let mut now = line.to_vec();
    let (mut low, mut high) = (Vec::new(), Vec::new());
    while let (Some(&first), Some(&last)) = (now.first(), now.last()) {
        low.push(first);
        high.push(last);
        now = now
            .windows(2)
            .filter_map(|w| match w {
                [a, b] => {
                    let [ax, ay, az, aw] = a;
                    let [bx, by, bz, bw] = b;
                    Some([
                        0.5 * (ax + bx),
                        0.5 * (ay + by),
                        0.5 * (az + bz),
                        0.5 * (aw + bw),
                    ])
                }
                _ => None,
            })
            .collect();
    }
    high.reverse();
    (low, high)
}

/// A piece waiting to be halved: the largest bound first, the earliest made first among equals.
struct Waiting {
    upper: f64,
    floor: f64,
    order: Reverse<usize>,
    piece: Piece,
}

impl PartialEq for Waiting {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Waiting {}

impl PartialOrd for Waiting {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Waiting {
    fn cmp(&self, other: &Self) -> Ordering {
        self.upper
            .total_cmp(&other.upper)
            .then(self.order.cmp(&other.order))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::det;
    use crate::math::Vec3;
    use crate::nurbs::knots::Side;
    use crate::nurbs::srf_deviation::certified_distance;
    use crate::nurbs::srf_rebuild::{refit, refit_on, whole_box};

    const HALF: f64 = std::f64::consts::FRAC_1_SQRT_2;

    /// The points `(x, y)` and weights of a quarter turn of the unit circle, a rational quadratic.
    const QUARTER: [([f64; 2], f64); 3] =
        [([1.0, 0.0], 1.0), ([1.0, 1.0], HALF), ([0.0, 1.0], 1.0)];

    /// A quarter turn of a cylinder of radius `r` and height `h` about the z axis, on `[0, 1]²`:
    /// u round it (degree 2), v along it (degree 1).
    fn quarter_cylinder(r: f64, h: f64) -> Surface {
        let net = QUARTER
            .iter()
            .map(|&([x, y], w)| {
                [0.0, h]
                    .iter()
                    .map(|z| CPoint::new(r * x * w, r * y * w, z * w, w))
                    .collect()
            })
            .collect();
        let line = |d: usize| [vec![0.0; d + 1], vec![1.0; d + 1]].concat();
        Surface::new(net, 2, 1, line(2), line(1)).unwrap()
    }

    /// An eighth of a sphere of radius `r` about the origin, on `[0, 1]²`: u round the z axis, v
    /// from the equator to the pole.
    fn octant(r: f64) -> Surface {
        let net = QUARTER
            .iter()
            .map(|&([x, y], w)| {
                QUARTER
                    .iter()
                    .map(|&([rho, z], q)| {
                        let both = w * q;
                        CPoint::new(r * x * rho * both, r * y * rho * both, r * z * both, both)
                    })
                    .collect()
            })
            .collect();
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        Surface::new(net, 2, 2, knots.clone(), knots).unwrap()
    }

    /// The largest distance of `a` and `b` at the same parameters of a grid of `n` steps.
    fn sampled(a: &Surface, b: &Surface, n: u32) -> f64 {
        let mut largest = 0.0_f64;
        for i in 0..=n {
            for j in 0..=n {
                let (u, v) = (f64::from(i) / f64::from(n), f64::from(j) / f64::from(n));
                let p = a.eval(u, v, Side::Left, Side::Left).unwrap();
                let q = b.eval(u, v, Side::Left, Side::Left).unwrap();
                largest = largest.max((p - q).length());
            }
        }
        largest
    }

    fn refitted(s: &Surface, degree: [usize; 2], spans: [usize; 2]) -> Surface {
        refit(&Kernel::default(), s, degree, spans, 1 << 20).unwrap()
    }

    /// A quarter cylinder's cubic refit: the bound holds every sampled gap and is within a
    /// tenth of the largest, and that is the fourth order the arc's own fourth derivative gives.
    ///
    /// The quarter arc is `z(u) = (1 + a u) / (1 + ā u)` in the complex plane, `a = e^(iπ/4) - 1`
    /// (`w1 = cos π/4` makes numerator and weight the square and the squared length of
    /// `1 + a u`), so `|z''''| = 24 |a|³ |a - ā| / |1 + ā u|⁵`, largest at the middle, where
    /// `|1 + ā/2| = cos π/8`: with `|a| = 2 sin π/8` and `|a - ā| = √2` it is 22.6. A cubic
    /// Hermite fit on spans `h` long is off by at most `h⁴/384` of that, `r (π/2n)⁴ / 103`; the
    /// refit, a least-squares fit in the smoother space of splines on the same spans, is held to
    /// the same figure.
    #[test]
    fn a_quarter_cylinder_s_refit_is_bounded_near_its_distance() {
        let (r, h) = (10.0, 25.0);
        let s = quarter_cylinder(r, h);
        let eighth = std::f64::consts::FRAC_PI_8;
        let a = 2.0 * det::sin(eighth);
        let fourth =
            24.0 * det::powi(a, 3) * std::f64::consts::SQRT_2 / det::powi(det::cos(eighth), 5);
        assert!((fourth - 22.6).abs() < 0.05, "{fourth}");
        let mut before = f64::INFINITY;
        for n in [1_usize, 2, 4, 8] {
            let b = refitted(&s, [3, 1], [n, 1]);
            let bound = certified_rational_distance_in(&Kernel::default(), &s, &b).unwrap();
            let reached = sampled(&s, &b, 400);
            assert!(bound >= reached, "{n} spans: {bound} below {reached}");
            assert!(
                bound <= 1.12 * reached,
                "{n} spans: {bound} far above {reached}"
            );
            let hermite = r * fourth / 384.0 / det::powi(n as f64, 4);
            assert!(bound <= hermite, "{n} spans: {bound} past {hermite}");
            // the fourth order: at least a tenfold gain a doubling, from two spans on
            assert!(
                n <= 2 || bound < before / 10.0,
                "{n} spans: {bound} after {before}"
            );
            before = bound;
        }
    }

    /// A sphere's eighth, curved both ways and closed to its pole, refitted: the bound holds
    /// every sampled gap and is near the largest, and the refit closes to the pole's own point,
    /// whatever its weights are times (here 3: the same surface).
    #[test]
    fn a_sphere_patch_s_refit_is_bounded_near_its_distance() {
        let mut s = octant(5.0);
        for i in 0..=s.n() {
            for j in 0..=s.m() {
                let c = s.cpt_mut(i, j).unwrap();
                *c = CPoint::new(3.0 * c.x, 3.0 * c.y, 3.0 * c.z, 3.0 * c.w);
            }
        }
        for (degree, spans) in [
            ([3, 3], [2, 2]),
            ([3, 3], [4, 3]),
            ([5, 4], [1, 2]),
            ([2, 2], [3, 1]),
        ] {
            let b = refitted(&s, degree, spans);
            let bound = certified_rational_distance_in(&Kernel::default(), &s, &b).unwrap();
            let reached = sampled(&s, &b, 160);
            assert!(
                bound >= reached,
                "{degree:?} {spans:?}: {bound} below {reached}"
            );
            assert!(
                bound <= 1.12 * reached,
                "{degree:?} {spans:?}: {bound} above {reached}"
            );
            for i in 0..=b.n() {
                let pole = b.cpt(i, b.m()).unwrap();
                assert!(
                    (Vec3::new(pole.x, pole.y, pole.z) - Vec3::new(0.0, 0.0, 5.0)).length() < 1e-14
                );
                assert_eq!(pole, b.cpt(0, b.m()).unwrap());
            }
        }
    }

    /// A refit over a box inside the surface's domain is compared with the surface there only:
    /// the box [1/4, 1/2] x [1/3, 1] of the octant, its bound holding the gaps sampled in the box
    /// and near the largest; and an eighth turn of a cylinder, cut from its quarter, refits
    /// about sixteen times closer than the quarter does with as many spans.
    #[test]
    fn a_refit_over_a_box_is_bounded_over_that_box() {
        let k = Kernel::default();
        let s = octant(5.0);
        let on = [[0.25, 0.5], [1.0 / 3.0, 1.0]];
        let b = refit_on(&k, &s, on, [3, 3], [2, 3], 1 << 20).unwrap();
        assert_eq!(whole_box(&b).unwrap(), on);
        let bound = certified_rational_distance_in(&k, &s, &b).unwrap();
        let mut reached = 0.0_f64;
        for i in 0..=160 {
            for j in 0..=160 {
                let u = 0.25 + 0.25 * f64::from(i) / 160.0;
                let v = 1.0 / 3.0 + (1.0 - 1.0 / 3.0) * f64::from(j) / 160.0;
                let p = s.eval(u, v, Side::Left, Side::Left).unwrap();
                let q = b.eval(u, v, Side::Left, Side::Left).unwrap();
                reached = reached.max((p - q).length());
            }
        }
        assert!(
            bound >= reached && bound <= 1.12 * reached,
            "{bound} {reached}"
        );
        assert!(refit_on(&k, &s, [[0.5, 1.5], [0.0, 1.0]], [3, 3], [1, 1], 1 << 20).is_err());
        assert!(certified_rational_distance_in(&k, &b, &refitted(&s, [3, 3], [2, 2])).is_err());

        let c = quarter_cylinder(10.0, 5.0);
        let of = |on: [[f64; 2]; 2]| {
            let b = refit_on(&k, &c, on, [3, 1], [4, 1], 1 << 20).unwrap();
            certified_rational_distance_in(&k, &c, &b).unwrap()
        };
        let (whole, half) = (of([[0.0, 1.0], [0.0, 1.0]]), of([[0.0, 0.5], [0.0, 1.0]]));
        assert!((10.0..24.0).contains(&(whole / half)), "{whole} {half}");
    }

    /// Where the two surfaces are one the bound is rounding: a polynomial surface against itself,
    /// and the same surface written with every weight 3.
    #[test]
    fn a_surface_is_no_distance_from_itself_however_it_is_weighted() {
        let b = refitted(&octant(5.0), [3, 3], [2, 3]);
        let k = Kernel::default();
        assert!(certified_rational_distance_in(&k, &b, &b).unwrap() < 1e-12);
        let mut a = b.clone();
        for i in 0..=a.n() {
            for j in 0..=a.m() {
                let c = a.cpt_mut(i, j).unwrap();
                *c = CPoint::new(3.0 * c.x, 3.0 * c.y, 3.0 * c.z, 3.0);
            }
        }
        assert!(certified_rational_distance_in(&k, &a, &b).unwrap() < 1e-11);
        // moved a unit along z, it is a unit away
        for i in 0..=a.n() {
            for j in 0..=a.m() {
                a.cpt_mut(i, j).unwrap().z += 3.0;
            }
        }
        let d = certified_rational_distance_in(&k, &a, &b).unwrap();
        assert!((1.0..1.0 + 1e-10).contains(&d), "{d}");
    }

    /// For two polynomial surfaces the bound is a bound too, and never above the unhalved one by
    /// more than rounding.
    #[test]
    fn a_polynomial_pair_is_bounded_no_worse_than_by_its_control_points() {
        let a = refitted(&octant(5.0), [3, 3], [2, 3]);
        let b = refitted(&octant(5.0), [2, 3], [1, 2]);
        let near = certified_rational_distance_in(&Kernel::default(), &a, &b).unwrap();
        let hull = certified_distance(&a, &b).unwrap();
        let reached = sampled(&a, &b, 160);
        assert!(
            reached <= near && near <= 1.12 * reached,
            "{reached} {near}"
        );
        assert!(near <= hull * (1.0 + 1e-9), "{near} {hull}");
    }

    /// The patches' size is known from the knots: the quarter cylinder (one patch of degrees 2
    /// and 1) against cubics on 4 spans round it and 3 along it is 12 patches of 6 by 5 points.
    #[test]
    fn the_patch_points_are_counted_from_the_knots() {
        let s = quarter_cylinder(1.0, 1.0);
        let b = refitted(&s, [3, 3], [4, 3]);
        assert_eq!(
            rational_patch_points(
                [s.u_knots(), b.u_knots()],
                [s.v_knots(), b.v_knots()],
                s.degrees(),
                b.degrees(),
            ),
            Some(12 * 6 * 5)
        );
    }

    #[test]
    fn surfaces_the_bound_does_not_take_are_refused() {
        let k = Kernel::default();
        let s = quarter_cylinder(2.0, 3.0);
        let b = refitted(&s, [3, 1], [1, 1]);
        let invalid = |a: &Surface, b: &Surface| {
            matches!(
                certified_rational_distance_in(&k, a, b),
                Err(SolidError::InvalidInput { .. })
            )
        };
        assert!(!invalid(&s, &b));
        assert!(invalid(&s, &s), "a rational second surface");
        for w in [0.0, -1.0, f64::NAN, f64::INFINITY, NOW] {
            let mut bad = s.clone();
            bad.cpt_mut(1, 1).unwrap().w = w;
            assert!(invalid(&bad, &b), "a weight {w}");
        }
        // a weight so small beside the others that cutting the net may lose it
        let mut lost = s.clone();
        lost.cpt_mut(2, 1).unwrap().w = 1e-30;
        assert!(invalid(&lost, &b));
        let mut nan = s.clone();
        nan.cpt_mut(1, 1).unwrap().y = f64::NAN;
        assert!(invalid(&nan, &b));
        let mut other = b.clone();
        other
            .reparam_to_interval(
                crate::nurbs::geom::Rectangle {
                    ul: 0.0,
                    ur: 2.0,
                    vb: 0.0,
                    vt: 1.0,
                },
                crate::nurbs::srf_basic::Direction::U,
            )
            .unwrap();
        assert!(invalid(&s, &other), "another domain");
    }

    #[test]
    fn the_bound_under_a_cancelled_kernel_is_cancelled() {
        let mut k = Kernel::default();
        let token = crate::kernel::CancelToken::new();
        token.cancel();
        k.set_cancel_token(token);
        let s = quarter_cylinder(2.0, 3.0);
        let b = refitted(&s, [3, 1], [1, 1]);
        assert!(matches!(
            certified_rational_distance_in(&k, &s, &b),
            Err(SolidError::Cancelled { .. })
        ));
    }
}
