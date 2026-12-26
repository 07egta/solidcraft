//! A symmetric positive system of a mesh's unknowns, solved by Cholesky's method. The unknowns are
//! numbered in rings from a far one, so that each row is filled only from its first entry on.
//!
//! Upstream: none.

use std::collections::VecDeque;

use solidcore_kernel::Result;

use super::super::super::{bad, Ask};
use super::super::list::{at, put};

/// How many rows are worked out between two asks whether to go on.
const ASK_EVERY: usize = 256;

/// The most numbers of a factor: 400 MB.
const MOST: usize = 50_000_000;

/// The entries of a symmetric matrix by row, each off its diagonal in both of its rows.
#[derive(Clone, Debug)]
pub(super) struct Rows(Vec<Vec<(usize, f64)>>);

impl Rows {
    pub(super) fn new(count: usize) -> Self {
        Self(vec![Vec::new(); count])
    }

    /// Adds `value` at `(row, column)` alone.
    pub(super) fn add(&mut self, row: usize, column: usize, value: f64) {
        if let Some(row) = self.0.get_mut(row) {
            row.push((column, value));
        }
    }

    /// Makes the entries of each place one.
    pub(super) fn settle(&mut self) {
        for row in &mut self.0 {
            row.sort_by_key(|&(column, _)| column);
            row.dedup_by(|next, held| {
                let same = next.0 == held.0;
                if same {
                    held.1 += next.1;
                }
                same
            });
        }
    }

    pub(super) fn row(&self, i: usize) -> &[(usize, f64)] {
        self.0.get(i).map_or(&[], Vec::as_slice)
    }

    /// The unknowns in rings, each part of the matrix from one that is far out, last first.
    fn order(&self) -> Vec<usize> {
        let count = self.0.len();
        let rings = |from: usize, seen: &mut Vec<bool>| {
            let mut list = vec![from];
            put(seen, from, true);
            let mut next = VecDeque::from([from]);
            while let Some(i) = next.pop_front() {
                let mut beside: Vec<usize> = self.row(i).iter().map(|&(j, _)| j).collect();
                beside.retain(|&j| !at(seen, j));
                beside.sort_by_key(|&j| (self.row(j).len(), j));
                for j in beside {
                    if !at(seen, j) {
                        put(seen, j, true);
                        list.push(j);
                        next.push_back(j);
                    }
                }
            }
            list
        };
        let mut seen = vec![false; count];
        let mut order = Vec::with_capacity(count);
        for i in 0..count {
            if at(&seen, i) {
                continue;
            }
            let mut far = i;
            for _ in 0..3 {
                let mut tried = seen.clone();
                far = rings(far, &mut tried).last().copied().unwrap_or(far);
            }
            order.extend(rings(far, &mut seen));
        }
        order.reverse();
        order
    }
}

/// The Cholesky factor of a matrix.
#[derive(Clone, Debug)]
pub(super) struct Factor {
    /// Where each unknown is in the order of the rows.
    place: Vec<usize>,
    /// Each row from its first entry to its diagonal.
    rows: Vec<Vec<f64>>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    // (in fours, which the machine can do at once)
    let (mut fours_a, mut fours_b) = (a.chunks_exact(4), b.chunks_exact(4));
    let mut sum = [0.0; 4];
    for (x, y) in fours_a.by_ref().zip(fours_b.by_ref()) {
        for (s, (x, y)) in sum.iter_mut().zip(x.iter().zip(y)) {
            *s += x * y;
        }
    }
    let rest: f64 = fours_a
        .remainder()
        .iter()
        .zip(fours_b.remainder())
        .map(|(x, y)| x * y)
        .sum();
    sum.iter().sum::<f64>() + rest
}

impl Factor {
    /// The factor of `matrix`.
    ///
    /// # Errors
    /// A matrix that is not positive or too large; `ask`'s.
    pub(super) fn of(matrix: &Rows, ask: Ask<'_>) -> Result<Self> {
        let order = matrix.order();
        let mut place = vec![0; order.len()];
        for (row, &i) in order.iter().enumerate() {
            put(&mut place, i, row);
        }
        let mut rows: Vec<Vec<f64>> = Vec::with_capacity(order.len());
        let mut size = 0;
        for (i, &unknown) in order.iter().enumerate() {
            if i % ASK_EVERY == 0 {
                ask()?;
            }
            let entries = || {
                let row = matrix.row(unknown).iter();
                row.map(|&(j, value)| (at(&place, j), value))
                    .filter(|&(j, _)| j <= i)
            };
            let first = entries().map(|(j, _)| j).min().unwrap_or(i);
            let mut row = vec![0.0; i + 1 - first];
            size += row.len();
            if size > MOST {
                return Err(bad("the mesh is too large to lay a grid over"));
            }
            for (j, value) in entries() {
                if let Some(slot) = row.get_mut(j - first) {
                    *slot += value;
                }
            }
            for j in first..i {
                let Some(other) = rows.get(j) else { continue };
                let start = j + 1 - other.len();
                let from = first.max(start);
                let (Some(ours), Some(theirs), Some(&pivot)) = (
                    row.get(from - first..j - first),
                    other.get(from - start..j - start),
                    other.last(),
                ) else {
                    continue;
                };
                let less = dot(ours, theirs);
                if let Some(slot) = row.get_mut(j - first) {
                    *slot = (*slot - less) / pivot;
                }
            }
            let Some((pivot, before)) = row.split_last_mut() else {
                continue;
            };
            let left = *pivot - dot(before, before);
            if !(left > 0.0 && left.is_finite()) {
                return Err(bad("a system of the grid cannot be solved"));
            }
            *pivot = left.sqrt();
            rows.push(row);
        }
        Ok(Self { place, rows })
    }

    /// The solution for `right`.
    pub(super) fn solve(&self, right: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; right.len()];
        for (&place, &value) in self.place.iter().zip(right) {
            put(&mut x, place, value);
        }
        for (i, row) in self.rows.iter().enumerate() {
            let Some((&pivot, before)) = row.split_last() else {
                continue;
            };
            let less = x.get(i - before.len()..i).map_or(0.0, |x| dot(before, x));
            if let Some(slot) = x.get_mut(i) {
                *slot = (*slot - less) / pivot;
            }
        }
        for (i, row) in self.rows.iter().enumerate().rev() {
            let Some((&pivot, before)) = row.split_last() else {
                continue;
            };
            let value = at(&x, i) / pivot;
            put(&mut x, i, value);
            if let Some(x) = x.get_mut(i - before.len()..i) {
                for (slot, &entry) in x.iter_mut().zip(before) {
                    *slot -= value * entry;
                }
            }
        }
        self.place.iter().map(|&place| at(&x, place)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ring of eight unknowns, each tied to the two beside it and to nought: 3 on the diagonal
    /// and -1 beside it, and to one across by -0.5. The solution is put in and has to come back.
    #[test]
    fn the_solution_put_in_comes_back() {
        let mut rows = Rows::new(9);
        for i in 0..8 {
            rows.add(i, i, 4.0);
            rows.add(i, (i + 1) % 8, -1.0);
            rows.add((i + 1) % 8, i, -1.0);
            rows.add(i, (i + 3) % 8, -0.25);
            rows.add((i + 3) % 8, i, -0.25);
        }
        // one tied to nothing
        rows.add(8, 8, 2.0);
        rows.settle();
        let wanted: Vec<f64> = (0..9).map(|i| f64::from(i * i) - 7.0).collect();
        let right: Vec<f64> = (0..9)
            .map(|i| rows.row(i).iter().map(|&(j, v)| v * wanted[j]).sum())
            .collect();
        let made = Factor::of(&rows, &|| Ok(())).unwrap().solve(&right);
        for (a, b) in made.iter().zip(&wanted) {
            assert!((a - b).abs() < 1e-12, "{made:?}");
        }
    }

    #[test]
    fn a_matrix_that_is_not_positive_is_refused() {
        let mut rows = Rows::new(2);
        rows.add(0, 0, 1.0);
        rows.add(1, 1, 1.0);
        rows.add(0, 1, 2.0);
        rows.add(1, 0, 2.0);
        assert!(Factor::of(&rows, &|| Ok(())).is_err());
    }
}
