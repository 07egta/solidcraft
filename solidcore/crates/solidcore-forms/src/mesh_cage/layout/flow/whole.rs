//! Numbers of which some must be whole, tied by equations with whole factors: the equations worked
//! out, and the whole numbers found one after another, each time the one nearest to being whole.
//!
//! After Bommes, Zimmer and Kobbelt, "Mixed-integer quadrangulation" (2009).
//!
//! Upstream: none.

use std::collections::BTreeMap;

use solidcore_kernel::Result;

use super::super::super::{bad, Ask};
use super::super::list::{at, put};

/// A sum of unknowns, each times a whole number.
pub(super) type Sum = BTreeMap<usize, i64>;

/// The most terms of a sum: longer ones are of a mesh this is not made for.
const MOST_TERMS: usize = 4_000;

/// Adds `times` times `other` to `sum`.
pub(super) fn add(sum: &mut Sum, other: &Sum, times: i64) {
    for (&unknown, &factor) in other {
        let slot = sum.entry(unknown).or_insert(0);
        *slot = slot.saturating_add(factor.saturating_mul(times));
        if *slot == 0 {
            sum.remove(&unknown);
        }
    }
}

const fn common(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.saturating_abs()
}

/// Whole unknowns as sums of others.
#[derive(Clone, Debug, Default)]
pub(super) struct Ties {
    /// What each unknown that is gone is, in the order they went: only of ones that were there
    /// then.
    gone: Vec<(usize, Sum)>,
    place: BTreeMap<usize, usize>,
    /// How many unknowns there are.
    pub(super) count: usize,
}

impl Ties {
    pub(super) fn new(count: usize) -> Self {
        Self {
            count,
            ..Self::default()
        }
    }

    /// `sum` of unknowns that are not gone.
    fn reduced(&self, mut sum: Sum) -> Result<Sum> {
        // (each is of ones gone later, or of none)
        while let Some((unknown, place)) = sum
            .keys()
            .filter_map(|&u| Some((u, *self.place.get(&u)?)))
            .min_by_key(|&(_, place)| place)
        {
            let factor = sum.remove(&unknown).unwrap_or(0);
            if let Some((_, other)) = self.gone.get(place) {
                add(&mut sum, other, factor);
            }
            if sum.len() > MOST_TERMS {
                return Err(bad("the creases of the mesh are too tangled for a grid"));
            }
        }
        Ok(sum)
    }

    fn drop(&mut self, unknown: usize, sum: Sum) {
        self.place.insert(unknown, self.gone.len());
        self.gone.push((unknown, sum));
    }

    /// Makes `sum` nought from now on.
    ///
    /// # Errors
    /// Sums too long to work with.
    pub(super) fn tie(&mut self, sum: Sum) -> Result<()> {
        let mut sum = self.reduced(sum)?;
        loop {
            let shared = sum.values().fold(0, |held, &factor| common(held, factor));
            if shared == 0 {
                return Ok(());
            }
            for factor in sum.values_mut() {
                *factor /= shared;
            }
            let least = sum.iter().min_by_key(|(&u, &f)| (f.saturating_abs(), u));
            let Some((&unknown, &factor)) = least else {
                return Ok(());
            };
            sum.remove(&unknown);
            if factor.abs() == 1 {
                for other in sum.values_mut() {
                    *other *= -factor;
                }
                self.drop(unknown, sum);
                return Ok(());
            }
            // Another unknown in its place, that takes the whole parts of the other factors
            // over its own.
            let other = self.count;
            self.count += 1;
            let mut instead = Sum::from([(other, 1)]);
            for (&u, &f) in &sum {
                if f / factor != 0 {
                    instead.insert(u, -(f / factor));
                }
            }
            for f in sum.values_mut() {
                *f %= factor;
            }
            sum.retain(|_, f| *f != 0);
            sum.insert(other, factor);
            self.drop(unknown, instead);
        }
    }

    /// `sum` as one of the unknowns that are left.
    ///
    /// # Errors
    /// Sums too long to work with.
    pub(super) fn of(&self, sum: Sum) -> Result<Sum> {
        self.reduced(sum)
    }
}

/// The inverse of the symmetric positive `matrix`, row by row.
pub(super) fn inverse(mut matrix: Vec<Vec<f64>>, ask: Ask<'_>) -> Result<Vec<Vec<f64>>> {
    // Gauss and Jordan's way, in place.
    for k in 0..matrix.len() {
        ask()?;
        let mut line = matrix.get(k).cloned().unwrap_or_default();
        let pivot = at(&line, k);
        if !(pivot > 0.0 && pivot.is_finite()) {
            return Err(bad("the whole numbers of the grid cannot be found"));
        }
        put(&mut line, k, 1.0);
        for value in &mut line {
            *value /= pivot;
        }
        for (i, row) in matrix.iter_mut().enumerate() {
            if i == k {
                continue;
            }
            let much = at(row, k);
            put(row, k, 0.0);
            for (slot, &value) in row.iter_mut().zip(&line) {
                *slot -= much * value;
            }
        }
        if let Some(row) = matrix.get_mut(k) {
            *row = line;
        }
    }
    Ok(matrix)
}

/// The whole numbers near the best ones of a quadratic whose second derivatives have the inverse
/// `spread` and whose first at nought are `-pull`.
pub(super) fn rounded(mut spread: Vec<Vec<f64>>, pull: &[f64]) -> Vec<f64> {
    let mut best: Vec<f64> = spread
        .iter()
        .map(|row| row.iter().zip(pull).map(|(a, b)| a * b).sum())
        .collect();
    let mut left: Vec<usize> = (0..best.len()).collect();
    while !left.is_empty() {
        let off = |i: usize| (at(&best, i) - at(&best, i).round()).abs();
        let nearest = left.iter().enumerate();
        let nearest = nearest.min_by(|(_, &a), (_, &b)| off(a).total_cmp(&off(b)));
        let Some((slot, &k)) = nearest else { break };
        left.swap_remove(slot);
        let line = spread.get(k).cloned().unwrap_or_default();
        let whole = at(&best, k).round();
        let moved = (whole - at(&best, k)) / at(&line, k).max(1e-300);
        for &i in &left {
            let much = at(&line, i);
            let value = at(&best, i) + much * moved;
            put(&mut best, i, value);
            let much = much / at(&line, k).max(1e-300);
            if let Some(row) = spread.get_mut(i) {
                for &j in &left {
                    let value = at(row, j) - much * at(&line, j);
                    put(row, j, value);
                }
            }
        }
        put(&mut best, k, whole);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2a + 3b = 0 holds for whole numbers just where a = 3t and b = -2t.
    #[test]
    fn a_tie_without_a_factor_of_one_leaves_whole_numbers() {
        let mut ties = Ties::new(2);
        ties.tie(Sum::from([(0, 2), (1, 3)])).unwrap();
        let a = ties.of(Sum::from([(0, 1)])).unwrap();
        let b = ties.of(Sum::from([(1, 1)])).unwrap();
        let (Some((&t, &x)), Some((&s, &y))) = (a.first_key_value(), b.first_key_value()) else {
            panic!("{a:?} {b:?}");
        };
        assert!(a.len() == 1 && b.len() == 1 && t == s);
        assert_eq!([x.abs(), y.abs()], [3, 2]);
        assert_eq!(2 * x + 3 * y, 0);
    }

    /// The inverse of [[2, 1], [1, 2]] is [[2, -1], [-1, 2]] / 3; the least of the quadratic for
    /// the pull (3, 3.6) is at (0.8, 1.4). The first is rounded first, to 1, which moves the other
    /// to (3.6 - 1) / 2 = 1.3.
    #[test]
    fn the_one_nearest_a_whole_number_is_rounded_first() {
        let spread = inverse(vec![vec![2.0, 1.0], vec![1.0, 2.0]], &|| Ok(())).unwrap();
        assert!((spread[0][0] - 2.0 / 3.0).abs() < 1e-15);
        assert!((spread[1][0] + 1.0 / 3.0).abs() < 1e-15);
        assert_eq!(rounded(spread, &[3.0, 3.6]), [1.0, 1.0]);
    }
}
