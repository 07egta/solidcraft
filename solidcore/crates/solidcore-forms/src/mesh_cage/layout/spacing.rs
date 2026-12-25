//! Where the cage's points go along the feature curves: how many edges each curve gets, how long
//! each is, and where a loop's first point is.
//!
//! Upstream: none.

use solidcore_kernel::Vec3;

use super::super::SourceMesh;
use super::curves::{Curve, Curves};
use super::list::at;

/// The points along one curve, evenly spaced by the lengths asked along it.
#[derive(Clone, Debug, Default)]
pub(super) struct Spacing {
    /// Places along the curve, and how many edges there are up to each.
    knots: Vec<f64>,
    ranks: Vec<f64>,
    /// How many edges the curve has.
    pub(super) count: usize,
    /// How far past the loop's start its first point is, in edges; 0 on a chain.
    pub(super) shift: f64,
}

/// The value at `x` of the line through `xs` and `ys`, both rising.
fn between(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let after = xs.partition_point(|&a| a <= x);
    let i = after.saturating_sub(1).min(xs.len().saturating_sub(2));
    let (a, b) = (at(xs, i), at(xs, i + 1));
    let (from, to) = (at(ys, i), at(ys, i + 1));
    let t = if b > a { (x - a) / (b - a) } else { 0.0 };
    from + (to - from) * t.min(1.0).max(0.0)
}

impl Spacing {
    /// Spacing along `curve` for edges as long as `sizes` says at places along it (rising). The
    /// number of edges the lengths add up to is returned beside it; the spacing has the nearest
    /// whole one that is at least `fewest`.
    pub(super) fn of(curve: &Curve, sizes: &[(f64, f64)], fewest: usize) -> (Self, f64) {
        let length = curve.length();
        // the first and last length asked reach to the ends, on a loop to each other
        let first = sizes.first().map_or(length, |&(_, h)| h);
        let last = sizes.last().map_or(length, |&(_, h)| h);
        let end = if curve.closed {
            0.5 * (first + last)
        } else {
            0.0
        };
        let mut knots = vec![0.0];
        let mut lengths = vec![if curve.closed { end } else { first }];
        for &(u, h) in sizes {
            if u > at(&knots, knots.len() - 1) && u < length {
                knots.push(u);
                lengths.push(h);
            }
        }
        knots.push(length);
        lengths.push(if curve.closed { end } else { last });
        let mut ranks = vec![0.0];
        let mut sum = 0.0;
        for i in 1..knots.len() {
            let step = at(&knots, i) - at(&knots, i - 1);
            let size = 0.5 * (at(&lengths, i) + at(&lengths, i - 1));
            sum += if size > 0.0 { step / size } else { 0.0 };
            ranks.push(sum);
        }
        if !(sum > 0.0 && sum.is_finite()) {
            // (a curve of no length)
            ranks = vec![0.0, 1.0];
            knots = vec![0.0, length];
            sum = 1.0;
        }
        for rank in &mut ranks {
            *rank /= sum;
        }
        // (a hair under a half goes down, so equal curves get equal counts)
        let count = ((sum - 1e-6).round().max(1.0) as usize).max(fewest);
        let spacing = Self {
            knots,
            ranks,
            count,
            shift: 0.0,
        };
        (spacing, sum)
    }

    /// How many edges there are up to `u`.
    fn rank(&self, u: f64) -> f64 {
        between(&self.knots, &self.ranks, u) * self.count as f64
    }

    /// The number of the point nearest `u` of `curve`, and how far along that point is. On a
    /// loop the points are numbered around once from 0.
    pub(super) fn nearest(&self, curve: &Curve, u: f64) -> (usize, f64) {
        let near = (self.rank(u) - self.shift).round();
        let count = self.count.max(1) as f64;
        if curve.closed {
            let number = near.rem_euclid(count);
            let number = if number < count { number } else { 0.0 };
            (number as usize, self.place(curve, number))
        } else {
            let number = near.max(0.0).min(count);
            (number as usize, self.place(curve, number))
        }
    }

    /// How far along `curve` its point `number` is.
    fn place(&self, curve: &Curve, number: f64) -> f64 {
        let count = self.count.max(1) as f64;
        let share = (number + self.shift) / count;
        let share = if curve.closed {
            share.rem_euclid(1.0)
        } else {
            share
        };
        between(&self.ranks, &self.knots, share)
    }

    /// How long the edges are at `u`.
    pub(super) fn size(&self, u: f64) -> f64 {
        let i = self
            .knots
            .partition_point(|&a| a <= u)
            .saturating_sub(1)
            .min(self.knots.len().saturating_sub(2));
        let step = at(&self.knots, i + 1) - at(&self.knots, i);
        let ranks = at(&self.ranks, i + 1) - at(&self.ranks, i);
        if ranks > 0.0 {
            step / (ranks * self.count.max(1) as f64)
        } else {
            step
        }
    }

    /// Its point nearest `u`: its number and where it is.
    pub(super) fn pin(&self, source: &SourceMesh, curve: &Curve, u: f64) -> (usize, f64, Vec3) {
        let (number, u) = self.nearest(curve, u);
        (number, u, curve.point(source, u))
    }
}

/// The fewest edges a curve can have: a chain between two corners one, a chain from a corner
/// back to it three, a loop four.
pub(super) fn fewest(curve: &Curve) -> usize {
    if curve.closed {
        4
    } else if curve.points.first() == curve.points.last() {
        3
    } else {
        1
    }
}

/// Makes the number of edges around each patch even, as a patch of quads needs: where it is odd,
/// one curve gets an edge more or less, and with it the patch on its other side, and so on until
/// the changes meet or leave by a boundary. `asked` is the number each curve's lengths add up to.
pub(super) fn even_patches(
    source: &SourceMesh,
    curves: &Curves,
    spacings: &mut [Spacing],
    asked: &[f64],
) {
    let patches = source.patches.iter().max().map_or(0, |&p| p + 1);
    // the outside, across the boundaries, is one more place, and may be odd
    let outside = patches;
    let mut odd = vec![false; patches + 1];
    // (how much changing a curve by one costs, the count it would get, the curve, its two sides)
    let mut changes: Vec<(f64, usize, usize, [usize; 2])> = Vec::new();
    for (i, (curve, spacing)) in curves.all.iter().zip(spacings.iter()).enumerate() {
        let [one, other] = curve.patches(source).map(|p| p.unwrap_or(outside));
        if one == other {
            continue;
        }
        if spacing.count % 2 == 1 {
            for side in [one, other] {
                if let Some(odd) = odd.get_mut(side) {
                    *odd = !*odd;
                }
            }
        }
        let asked = at(asked, i);
        let up = spacing.count + 1;
        let down = spacing.count.saturating_sub(1).max(fewest(curve));
        let cost = |count: usize| (count as f64 - asked).abs() / asked.max(1.0);
        let to = if down < spacing.count && cost(down) < cost(up) {
            down
        } else {
            up
        };
        changes.push((cost(to), to, i, [one, other]));
    }
    // A forest of the cheapest changes joins the patches; from its leaves in, each odd patch
    // passes the change on over the curve that joins it to the rest.
    changes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
    let mut group: Vec<usize> = (0..=patches).collect();
    fn first(group: &mut [usize], mut i: usize) -> usize {
        while let Some(&up) = group.get(i) {
            if up == i {
                break;
            }
            let above = at(group, up);
            super::list::put(group, i, above);
            i = up;
        }
        i
    }
    let mut joins: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); patches + 1];
    for &(_, to, curve, [one, other]) in &changes {
        let (a, b) = (first(&mut group, one), first(&mut group, other));
        if a == b {
            continue;
        }
        super::list::put(&mut group, a.max(b), a.min(b));
        for (from, beside) in [(one, other), (other, one)] {
            if let Some(list) = joins.get_mut(from) {
                list.push((beside, curve, to));
            }
        }
    }
    // the outside first, so it is the root of its tree and what is left over leaves by it
    let mut seen = vec![false; patches + 1];
    for root in std::iter::once(outside).chain(0..patches) {
        if at(&seen, root) {
            continue;
        }
        super::list::put(&mut seen, root, true);
        // each place reached: over which curve, to what count, from where
        let mut order: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut reached = vec![root];
        while let Some(here) = reached.pop() {
            for &(beside, curve, to) in joins.get(here).into_iter().flatten() {
                if !at(&seen, beside) {
                    super::list::put(&mut seen, beside, true);
                    order.push((beside, curve, to, here));
                    reached.push(beside);
                }
            }
        }
        for &(place, curve, to, parent) in order.iter().rev() {
            if at(&odd, place) {
                if let Some(spacing) = spacings.get_mut(curve) {
                    spacing.count = to;
                }
                let parent_odd = at(&odd, parent);
                super::list::put(&mut odd, place, false);
                super::list::put(&mut odd, parent, !parent_odd);
            }
        }
    }
}
