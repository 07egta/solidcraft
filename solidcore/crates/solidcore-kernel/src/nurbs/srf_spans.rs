//! The fewest spans a refit of a surface needs to stay within a tolerance.
//!
//! Upstream: none (not upstream; solidcore-native).
//!
//! | Rust              | Upstream |
//! |-------------------|----------|
//! | [`fewest_spans`]  | none     |
//! | [`own_spans`]     | none     |
//!
//! [`fewest_spans`] looks for the spans `(m, n)` of [`crate::nurbs::srf_rebuild::refit_on`] whose
//! certified bound ([`refit_distance`]) is within the tolerance. Only that bound says yes or no;
//! everything below only chooses what to try.
//!
//! **Growing.** A refit of degree `p` along u and `q` along v is off by about
//! `C_u m^-(p+1) + C_v n^-(q+1)` once its spans follow the surface's shape, one term from each
//! direction. The search starts at one span each way. While the bound is past the tolerance it
//! tries the next larger count along u alone and along v alone, and takes the one that leaves the
//! smaller bound, so a direction the surface is simple in (the straight way of a cylinder) stays
//! coarse; where neither helps much by itself both directions grow. The counts tried each way are
//! the powers of two and, where the surface's own spans are of one length, their count's doubles:
//! a surface that is already a refit is then met at its own knots, where the bound is only
//! rounding, and not at finer knots that miss its joints.
//!
//! **Shrinking.** From the first pair within the tolerance, spans are taken off again: a quarter
//! of each direction's, then an eighth and so on down to one, each time from the direction that
//! frees more control points among those that stay within. It ends at a pair that no longer stays
//! within with one span less either way.
//!
//! **How close to the fewest.** The error falls with the spans of each direction, so a pair with
//! fewer spans both ways is past the tolerance too, but for the few counts whose knots happen to
//! fall on joints of the surface; and because the spans come off both directions in turn, neither
//! term is left with the whole tolerance while the other is refined for nothing. The pair is the
//! smallest near it, not proved the smallest of all pairs.
//!
//! **Bounded.** The counts double, so growing takes at most two dozen steps of three tries; the
//! tries are remembered, and there are at most [`MOST_TRIES`] in all. A pair past the sample
//! budget is not tried. The refit and the bound ask for cancellation as they go.
//!
//! Deviations: none (no upstream counterpart). No recursion.

use std::collections::BTreeMap;

use crate::error::{Result, SolidError};
use crate::kernel::Kernel;
use crate::nurbs::srf_basic::Surface;
use crate::nurbs::srf_rebuild::{
    certificate_points, refit_budget, refit_count, refit_distance, refit_knots_on, refit_on,
    MAX_COUNT,
};

const OP: &str = "nurbs::srf_spans::fewest_spans";

/// The most refits one search makes.
pub const MOST_TRIES: usize = 128;

/// A direction grown alone has helped where the bound falls below this part of what it was;
/// otherwise both grow (module docs).
const HELPS: f64 = 0.75;

/// Distinct knots are of one length each where they lie this near to even steps, as a part of a
/// step. It chooses what is tried only.
const EVEN: f64 = 1e-6;

/// What [`fewest_spans`] found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spans {
    /// The spans along u and v.
    pub spans: [usize; 2],
    /// The certified bound of the refit with them.
    pub bound: f64,
    /// Whether that bound is within the tolerance: `false` where no refit within the budgets is,
    /// and the spans are then those of the smallest bound met.
    pub within: bool,
}

/// The spans of a knot vector inside `[a, b]`, where they are of one length each, its ends on
/// `a` and `b` or outside them: how many there are. `None` for spans of different lengths, or a
/// box that ends inside one.
#[must_use]
pub fn own_spans(knots: &[f64], [a, b]: [f64; 2]) -> Option<usize> {
    let mut inside: Vec<f64> = knots
        .iter()
        .copied()
        .filter(|t| (a..=b).contains(t))
        .collect();
    inside.dedup();
    let count = inside.len().checked_sub(1).filter(|&n| n > 0)?;
    #[allow(clippy::cast_precision_loss)] // a count of knots held in memory
    let step = (b - a) / count as f64;
    let even = inside.iter().enumerate().all(|(i, &t)| {
        #[allow(clippy::cast_precision_loss)] // as above
        let at = a + step * i as f64;
        (t - at).abs() <= EVEN * step
    });
    even.then_some(count)
}

/// The counts tried along one direction, rising (module docs).
fn ladder(degree: usize, own: Option<usize>) -> Vec<usize> {
    let doubles = |from: usize| {
        std::iter::successors(Some(from), |n| n.checked_mul(2))
            .take_while(move |&n| refit_count(degree, n).is_some())
    };
    let mut counts: Vec<usize> = doubles(1).collect();
    if let Some(own) = own.filter(|&n| n <= MAX_COUNT) {
        counts.extend(doubles(own));
    }
    counts.sort_unstable();
    counts.dedup();
    counts
}

/// The fewest spans (u, v), as the search of the module docs finds them, whose refit of `s` over
/// the box `on` at `degree` (u, v) has a certified bound of at most `tolerance`; or, with
/// [`Spans::within`] false, the closest refit it met within the budgets: at most `max_samples`
/// sample points a refit and as many points of its certificate's patches
/// ([`certificate_points`]).
///
/// # Errors
/// `InvalidInput` for a tolerance not finite, a degree of 0 or past the most, budgets that take
/// no refit at all, and what [`refit_on`] refuses; those of [`refit_distance`]; `Cancelled` when
/// `k` is cancelled.
pub fn fewest_spans(
    k: &Kernel,
    s: &Surface,
    on: [[f64; 2]; 2],
    degree: [usize; 2],
    tolerance: f64,
    max_samples: usize,
) -> Result<Spans> {
    if !tolerance.is_finite() {
        return Err(SolidError::invalid_input(OP, "a tolerance not finite"));
    }
    let [on_u, on_v] = on;
    let [du, dv] = degree;
    let along_u = ladder(du, own_spans(s.u_knots(), on_u));
    let along_v = ladder(dv, own_spans(s.v_knots(), on_v));
    let mut search = Search {
        k,
        s,
        on,
        degree,
        max_samples,
        tried: BTreeMap::new(),
    };
    let (mut u, mut v) = (along_u.iter().copied(), along_v.iter().copied());
    let (Some(mu), Some(mv)) = (u.next(), v.next()) else {
        return Err(SolidError::invalid_input(OP, "a degree out of range"));
    };
    let Some(first) = search.bound([mu, mv])? else {
        return Err(SolidError::invalid_input(OP, "budgets that take no refit"));
    };
    let mut at = Spans {
        spans: [mu, mv],
        bound: first,
        within: first <= tolerance,
    };
    let mut best = at;
    let (mut next_u, mut next_v) = (u.next(), v.next());
    while !at.within {
        let [m, n] = at.spans;
        let mut finer = |spans: Option<[usize; 2]>| -> Result<Option<Spans>> {
            let Some(spans) = spans else {
                return Ok(None);
            };
            Ok(search.bound(spans)?.map(|bound| Spans {
                spans,
                bound,
                within: bound <= tolerance,
            }))
        };
        let by_u = finer(next_u.map(|m| [m, n]))?;
        let by_v = finer(next_v.map(|n| [m, n]))?;
        let one = match (by_u, by_v) {
            (Some(a), Some(b)) => Some(better(a, b, degree)),
            (a, b) => a.or(b),
        };
        let step = match one {
            Some(one) if one.within || one.bound < HELPS * at.bound => Some(one),
            one => finer(next_u.zip(next_v).map(|(m, n)| [m, n]))?.or(one),
        };
        // past every budget: nothing finer is left to try
        let Some(step) = step else {
            break;
        };
        if step.spans.first() != Some(&m) {
            next_u = u.next();
        }
        if step.spans.last() != Some(&n) {
            next_v = v.next();
        }
        at = step;
        if at.bound < best.bound {
            best = at;
        }
    }
    if !at.within {
        return Ok(best);
    }
    let [m, n] = at.spans;
    let mut take = [(m >> 2).max(1), (n >> 2).max(1)];
    loop {
        let ([m, n], [less_m, less_n]) = (at.spans, take);
        let mut fewer: Option<Spans> = None;
        for spans in [
            m.checked_sub(less_m).map(|m| [m, n]),
            n.checked_sub(less_n).map(|n| [m, n]),
        ]
        .into_iter()
        .flatten()
        {
            if spans.contains(&0) {
                continue;
            }
            let Some(bound) = search.bound(spans)?.filter(|b| *b <= tolerance) else {
                continue;
            };
            let found = Spans {
                spans,
                bound,
                within: true,
            };
            fewer = Some(fewer.map_or(found, |x| better(x, found, degree)));
        }
        match fewer {
            Some(x) => at = x,
            None if take == [1, 1] => return Ok(at),
            None => take = take.map(|t| (t >> 1).max(1)),
        }
    }
}

/// Of two refits, the one within the tolerance; of two within it, the one of fewer control
/// points; else the one of the smaller bound, the first where they are alike.
fn better(a: Spans, b: Spans, degree: [usize; 2]) -> Spans {
    let points = |x: &Spans| {
        x.spans
            .iter()
            .zip(degree)
            .fold(1_usize, |n, (&m, d)| n.saturating_mul(m.saturating_add(d)))
    };
    let second = match (a.within, b.within) {
        (true, false) => false,
        (false, true) => true,
        (true, true) => (points(&b), b.bound) < (points(&a), a.bound),
        (false, false) => b.bound < a.bound,
    };
    if second {
        b
    } else {
        a
    }
}

/// A search's surface and the bounds it has worked out.
struct Search<'a> {
    k: &'a Kernel,
    s: &'a Surface,
    on: [[f64; 2]; 2],
    degree: [usize; 2],
    max_samples: usize,
    tried: BTreeMap<[usize; 2], f64>,
}

impl Search<'_> {
    /// The certified bound of the refit with `spans`; `None` past a budget or the most tries.
    fn bound(&mut self, spans: [usize; 2]) -> Result<Option<f64>> {
        if let Some(&known) = self.tried.get(&spans) {
            return Ok(Some(known));
        }
        let within = |n: Option<usize>| n.is_some_and(|n| n <= self.max_samples);
        if self.tried.len() >= MOST_TRIES || !within(refit_budget(self.degree, spans)) {
            return Ok(None);
        }
        let (k, s, on, degree) = (self.k, self.s, self.on, self.degree);
        let Some([u, v]) = refit_knots_on(s, on, degree, spans)? else {
            return Ok(None);
        };
        if !within(certificate_points(s, degree, [&u, &v])) {
            return Ok(None);
        }
        let fit = refit_on(k, s, on, degree, spans, self.max_samples)?;
        let bound = refit_distance(k, s, &fit)?;
        self.tried.insert(spans, bound);
        Ok(Some(bound))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nurbs::math::{CPoint, NOW};
    use crate::nurbs::srf_rebuild::whole_box;

    /// A quarter of a cylinder of radius `r` about z, height 1: the arc along u by its rational
    /// quadratic, the height along v by a line.
    fn quarter(r: f64) -> Surface {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let row = |x: f64, y: f64, w: f64| {
            vec![
                CPoint::new(x * w, y * w, 0.0, w),
                CPoint::new(x * w, y * w, w, w),
            ]
        };
        Surface::new(
            vec![row(r, 0.0, 1.0), row(r, r, w), row(0.0, r, 1.0)],
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
        )
        .unwrap()
    }

    /// The bound of `s`'s refit over its whole box with `spans`.
    fn bound(s: &Surface, degree: [usize; 2], spans: [usize; 2]) -> f64 {
        let k = Kernel::default();
        let on = whole_box(s).unwrap();
        let fit = refit_on(&k, s, on, degree, spans, 1 << 20).unwrap();
        refit_distance(&k, s, &fit).unwrap()
    }

    /// A quarter arc's cubic needs spans round it and one along it, and with one fewer it is past
    /// the tolerance. The arc's fourth derivative is at most `22.6 r` in its parameter, so the
    /// cubic Hermite interpolant on `n` spans is within `22.6 r / (384 n^4)`: for `r = 10` and a
    /// tolerance of 1e-3 that is `n = 5`, and a least-squares cubic, whose largest error may be a
    /// few times the best spline's, is met by 10 spans, a sixteenth of that error.
    #[test]
    fn a_quarter_cylinder_takes_spans_round_it_only() {
        let s = quarter(10.0);
        let on = whole_box(&s).unwrap();
        let k = Kernel::default();
        let found = fewest_spans(&k, &s, on, [3, 1], 1e-3, 1 << 20).unwrap();
        let [round, along] = found.spans;
        assert!(found.within && found.bound <= 1e-3, "{found:?}");
        assert_eq!(along, 1);
        assert!((2..=10).contains(&round), "{found:?}");
        assert_eq!(
            bound(&s, [3, 1], [round, 1]).to_bits(),
            found.bound.to_bits()
        );
        assert!(bound(&s, [3, 1], [round - 1, 1]) > 1e-3);
        // a looser tolerance takes no more spans
        let loose = fewest_spans(&k, &s, on, [3, 1], 1e-1, 1 << 20).unwrap();
        assert!(loose.within && loose.spans[0] <= round, "{loose:?}");
    }

    /// A flat patch is a bilinear one: one span each way.
    #[test]
    fn a_flat_patch_takes_one_span_each_way() {
        let p = |x: f64, y: f64| CPoint::new(x, y, 0.5 * x + 0.25 * y, NOW);
        let s = Surface::new(
            vec![
                vec![p(0.0, 0.0), p(0.0, 4.0)],
                vec![p(6.0, 0.0), p(6.0, 4.0)],
            ],
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
        )
        .unwrap();
        let on = whole_box(&s).unwrap();
        let k = Kernel::default();
        for degree in [[1, 1], [3, 2]] {
            let found = fewest_spans(&k, &s, on, degree, 1e-9, 1 << 20).unwrap();
            assert_eq!((found.spans, found.within), ([1, 1], true), "{found:?}");
        }
    }

    /// A cubic of five even spans along u, its third derivative jumping at each joint, is itself
    /// with five spans and no fewer: met at its own knots, not at a power of two that misses them.
    #[test]
    fn a_surface_of_five_even_spans_is_met_at_its_own() {
        let heights = [0.0, 3.0, -2.0, 4.0, 1.0, -3.0, 2.0, 0.0];
        let greville = |i: usize| i as f64;
        let net = heights
            .iter()
            .enumerate()
            .map(|(i, &z)| {
                vec![
                    CPoint::new(greville(i), 0.0, z, NOW),
                    CPoint::new(greville(i), 9.0, z, NOW),
                ]
            })
            .collect();
        let s = Surface::new(
            net,
            3,
            1,
            vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
        )
        .unwrap();
        assert_eq!(own_spans(s.u_knots(), [0.0, 1.0]), Some(5));
        let on = whole_box(&s).unwrap();
        let k = Kernel::default();
        let found = fewest_spans(&k, &s, on, [3, 1], 1e-6, 1 << 20).unwrap();
        assert_eq!((found.spans, found.within), ([5, 1], true), "{found:?}");
        assert!(found.bound < 1e-11, "{found:?}");
    }

    /// Spans of one length are counted on the box asked, spans of two lengths are not, and a box
    /// that ends inside a span has none of its own.
    #[test]
    fn own_spans_are_even_ones() {
        let knots = [0.0, 0.0, 1.0, 2.0, 3.0, 3.0];
        assert_eq!(own_spans(&knots, [0.0, 3.0]), Some(3));
        assert_eq!(own_spans(&knots, [1.0, 3.0]), Some(2));
        assert_eq!(own_spans(&knots, [0.5, 3.0]), None);
        assert_eq!(own_spans(&[0.0, 0.0, 1.0, 3.0, 3.0], [0.0, 3.0]), None);
        assert_eq!(own_spans(&knots, [0.2, 0.7]), None);
        assert_eq!(own_spans(&[], [0.0, 1.0]), None);
    }

    /// A tolerance no refit within the budget meets gives the closest one met, and says so; a
    /// budget too small for one span each way is refused.
    #[test]
    fn a_tolerance_out_of_reach_says_so() {
        let s = quarter(10.0);
        let on = whole_box(&s).unwrap();
        let k = Kernel::default();
        let found = fewest_spans(&k, &s, on, [3, 1], 1e-12, 1 << 10).unwrap();
        assert!(!found.within && found.bound > 1e-12, "{found:?}");
        assert!(refit_budget([3, 1], found.spans).unwrap() <= 1 << 10);
        assert!(matches!(
            fewest_spans(&k, &s, on, [3, 1], 1e-3, 8),
            Err(SolidError::InvalidInput { .. })
        ));
        assert!(fewest_spans(&k, &s, on, [0, 1], 1e-3, 1 << 20).is_err());
        assert!(fewest_spans(&k, &s, on, [3, 1], f64::NAN, 1 << 20).is_err());
    }

    /// The search under a cancelled kernel is cancelled.
    #[test]
    fn a_search_under_a_cancelled_kernel_is_cancelled() {
        let s = quarter(1.0);
        let on = whole_box(&s).unwrap();
        let mut k = Kernel::default();
        let token = crate::kernel::CancelToken::new();
        token.cancel();
        k.set_cancel_token(token);
        assert!(matches!(
            fewest_spans(&k, &s, on, [3, 1], 1e-3, 1 << 20),
            Err(SolidError::Cancelled { .. })
        ));
    }
}
