//! Quads that run along a mesh's shape: down its limbs and around them, along its creases, with
//! few points where other than four meet.
//!
//! 1. A direction is found on each triangle of an even net over the mesh ([`cross`]).
//! 2. The net is cut open and laid flat so that those directions become those of the plane's axes
//!    and a square of the plane is about as large as a quad is to be. Along the cuts the two sides
//!    fit together moved by whole squares and turned by quarters, creases and boundaries lie on
//!    lines of whole numbers, and points the directions turn around on whole points ([`whole`]).
//!    Where a triangle comes out turned over, the squares around it are made smaller.
//! 3. The squares of the plane are taken back to the mesh ([`trace`]).
//!
//! After Bommes, Zimmer and Kobbelt, "Mixed-integer quadrangulation" (2009).
//!
//! Upstream: none.

use std::collections::BTreeMap;

use solidcore_kernel::Result;

use super::super::{bad, share, Ask};
use super::list::{at, put};
use super::net::Net;
use super::tri::{next, prev, NONE};

mod cross;
mod skyline;
mod trace;
mod whole;

use cross::{times, turned, Cross, Flat};
use skyline::{Factor, Rows};
pub(super) use trace::Traced;
use whole::{add, Sum, Ties};

/// How often the squares around triangles that are turned over are made smaller, and by how much.
const ROUNDS: usize = 40;
const SMALLER: f64 = 0.15;

/// How far around such a triangle that reaches, in triangles, and how much less each on.
const AROUND: usize = 12;
const FADING: f64 = 0.85;

/// The least area of a triangle laid flat, in that it was to have.
const LEAST_AREA: f64 = 0.01;

/// The least weight of a triangle's side: thin ones would have less than none.
const LEAST_WEIGHT: f64 = 0.02;

/// How much every unknown is held to nought, so that a part nothing else holds lies somewhere:
/// too little to be seen in where the others are.
const LOOSE: f64 = 1e-8;
const WHOLE_LOOSE: f64 = 1e-5;

/// The most whole numbers.
const MOST_WHOLE: usize = 900;

/// `v` turned by `quarters`.
fn quartered([x, y]: Flat, quarters: i64) -> Flat {
    match quarters.rem_euclid(4) {
        0 => [x, y],
        1 => [-y, x],
        2 => [-x, -y],
        _ => [y, -x],
    }
}

/// The two numbers of a point, turned by `quarters`.
fn quartered_sums([x, y]: [Sum; 2], quarters: i64) -> [Sum; 2] {
    let less = |mut sum: Sum| {
        for factor in sum.values_mut() {
            *factor = -*factor;
        }
        sum
    };
    match quarters.rem_euclid(4) {
        0 => [x, y],
        1 => [less(y), x],
        2 => [less(x), less(y)],
        _ => [y, less(x)],
    }
}

/// A net cut open, with all of the system to lay it flat but the size of the squares.
pub(super) struct Flow<'n, 'a> {
    net: &'n Net<'a>,
    cross: Cross,
    /// The two numbers of each corner of each triangle as sums of the unknowns: those that may be
    /// anything first.
    corners: Vec<[Vec<(usize, f64)>; 2]>,
    any: usize,
    factor: Factor,
    /// What the ones that may be anything are for each whole one, less.
    follow: Vec<Vec<f64>>,
    /// The inverse of the system of the whole ones.
    spread: Vec<Vec<f64>>,
}

/// Which sides of the net are cut and how the two sides of each fit together.
struct Cuts {
    /// How many quarters the directions turn by across each side.
    turns: Vec<i64>,
    /// The number of each cut side's chain, and whether the side runs along it.
    chain: Vec<Option<(usize, bool)>>,
    chains: usize,
    /// The points the directions turn around.
    turned_around: Vec<bool>,
}

impl Cuts {
    /// Turns the directions of `cross` so that few sides need a cut, and finds those.
    fn of(net: &Net<'_>, cross: &mut Cross) -> Self {
        let sides = net.tri.sides();
        let facets = sides / 3;
        let quarters: Vec<i64> = (0..sides)
            .map(|h| {
                if net.tri.twin(h) == NONE {
                    0
                } else {
                    cross.quarters(net, h)
                }
            })
            .collect();
        // a tree over the triangles with no turn across any of its sides
        let mut cut = vec![true; sides];
        let mut turn: Vec<Option<i64>> = vec![None; facets];
        for first in 0..facets {
            if at(&turn, first).is_some() {
                continue;
            }
            put(&mut turn, first, Some(0));
            let mut list = std::collections::VecDeque::from([first]);
            while let Some(f) = list.pop_front() {
                for h in [0, 1, 2].map(|k| 3 * f + k) {
                    let t = net.tri.twin(h);
                    if t == NONE || at(&turn, t / 3).is_some() {
                        continue;
                    }
                    let own = at(&turn, f).unwrap_or(0);
                    put(&mut turn, t / 3, Some(own - at(&quarters, h)));
                    put(&mut cut, h, false);
                    put(&mut cut, t, false);
                    list.push_back(t / 3);
                }
            }
        }
        let own = |f: usize| at(&turn, f).unwrap_or(0);
        for (f, angle) in cross.angles.iter_mut().enumerate() {
            *angle += own(f).rem_euclid(4) as f64 * std::f64::consts::FRAC_PI_2;
        }
        let turns: Vec<i64> = (0..sides)
            .map(|h| {
                let t = net.tri.twin(h);
                if t == NONE {
                    0
                } else {
                    (at(&quarters, h) + own(t / 3) - own(h / 3)).rem_euclid(4)
                }
            })
            .collect();
        for h in 0..sides {
            if net.tri.twin(h) == NONE {
                put(&mut cut, h, false);
            }
        }
        // the cut sides that start at each point
        let mut starting = vec![Vec::new(); net.points.len()];
        for h in (0..sides).filter(|&h| at(&cut, h)) {
            if let Some(list) = starting.get_mut(net.tri.from(h)) {
                list.push(h);
            }
        }
        let mut turned_around = vec![false; net.points.len()];
        for (p, list) in starting.iter().enumerate() {
            let sum: i64 = list.iter().map(|&h| at(&turns, h)).sum();
            put(&mut turned_around, p, !net.tri.open(p) && sum % 4 != 0);
        }
        // a cut that ends at a point where nothing turns is none
        let count = |list: &[Vec<usize>], p: usize| list.get(p).map_or(0, Vec::len);
        let ends = |p: usize| at(&turned_around, p) || net.tri.open(p);
        let mut loose: Vec<usize> = (0..net.points.len())
            .filter(|&p| count(&starting, p) == 1 && !ends(p))
            .collect();
        while let Some(p) = loose.pop() {
            let Some(h) = starting.get_mut(p).and_then(Vec::pop) else {
                continue;
            };
            let (t, q) = (net.tri.twin(h), net.tri.to(h));
            put(&mut cut, h, false);
            put(&mut cut, t, false);
            if let Some(list) = starting.get_mut(q) {
                list.retain(|&other| other != t);
            }
            if count(&starting, q) == 1 && !ends(q) {
                loose.push(q);
            }
        }
        // chains of cut sides between the points where they end or more than two meet
        let node = |p: usize| ends(p) || count(&starting, p) != 2;
        let mut chain = vec![None; sides];
        let mut chains = 0;
        let mut follow = |first: usize| {
            if at(&chain, first).is_some() {
                return;
            }
            let mut h = first;
            loop {
                put(&mut chain, h, Some((chains, true)));
                put(&mut chain, net.tri.twin(h), Some((chains, false)));
                let p = net.tri.to(h);
                let on = starting.get(p).into_iter().flatten();
                match on.copied().find(|&other| other != net.tri.twin(h)) {
                    Some(other) if !node(p) && at(&chain, other).is_none() => h = other,
                    _ => break,
                }
            }
            chains += 1;
        };
        let firsts = || (0..sides).filter(|&h| at(&cut, h));
        firsts()
            .filter(|&h| node(net.tri.from(h)))
            .for_each(&mut follow);
        firsts().for_each(&mut follow);
        Self {
            turns,
            chain,
            chains,
            turned_around,
        }
    }

    /// The sides that start at `p`, counter-clockwise, the first the one after a cut or a
    /// boundary, if there is one, and whether they go round.
    fn fan(&self, net: &Net<'_>, start: usize) -> (Vec<usize>, bool) {
        // back to a boundary, or else to the first cut
        let mut first = start;
        let mut cut = None;
        let mut round = false;
        for _ in 0..net.tri.sides() {
            if cut.is_none() && at(&self.chain, first).is_some() {
                cut = Some(first);
            }
            let t = net.tri.twin(first);
            if t == NONE {
                break;
            }
            first = next(t);
            if first == start {
                round = true;
                break;
            }
        }
        if round {
            first = cut.unwrap_or(start);
        }
        let mut list = vec![first];
        let mut h = first;
        for _ in 0..net.tri.sides() {
            let t = net.tri.twin(prev(h));
            if t == NONE || t == first {
                break;
            }
            list.push(t);
            h = t;
        }
        (list, round)
    }
}

impl<'n, 'a> Flow<'n, 'a> {
    /// The system over `net`.
    ///
    /// # Errors
    /// `ask`'s; `InvalidInput` for a net with too many parts, holes and creases.
    pub(super) fn over(net: &'n Net<'a>, ask: Ask<'_>) -> Result<Self> {
        let mut cross = Cross::over(net, ask)?;
        let cuts = Cuts::of(net, &mut cross);
        let points = net.points.len();
        // the unknowns: two for each point, then two for each chain
        let one = |unknown: usize| Sum::from([(unknown, 1)]);
        let moved = |chain: usize| [2 * points + 2 * chain, 2 * points + 2 * chain + 1].map(one);
        let mut sums: Vec<[Sum; 2]> = vec![<[Sum; 2]>::default(); net.tri.sides()];
        let mut ties = Ties::new(2 * points + 2 * cuts.chains);
        let mut whole = vec![false; 2 * points];
        let mut starts = vec![NONE; points];
        for h in net.tri.facets().flat_map(|f| [0, 1, 2].map(|k| 3 * f + k)) {
            put(&mut starts, net.tri.from(h), h);
        }
        for (p, &start) in starts.iter().enumerate() {
            if start == NONE {
                continue;
            }
            let (fan, round) = cuts.fan(net, start);
            let mut here = [2 * p, 2 * p + 1].map(one);
            for (i, &h) in fan.iter().enumerate() {
                if let Some(slot) = sums.get_mut(h) {
                    slot.clone_from(&here);
                }
                let across = prev(h);
                let Some((chain, along)) = at(&cuts.chain, across) else {
                    continue;
                };
                // The side that runs along the chain is on its left: there and then moved.
                let turn = -at(&cuts.turns, across);
                if along {
                    here = quartered_sums(here, turn);
                    for (sum, by) in here.iter_mut().zip(&moved(chain)) {
                        add(sum, by, 1);
                    }
                } else {
                    for (sum, by) in here.iter_mut().zip(&moved(chain)) {
                        add(sum, by, -1);
                    }
                    here = quartered_sums(here, turn);
                }
                if round && i + 1 == fan.len() {
                    for (k, mut sum) in here.clone().into_iter().enumerate() {
                        add(&mut sum, &one(2 * p + k), -1);
                        ties.tie(sum)?;
                    }
                }
            }
            if at(&cuts.turned_around, p) {
                put(&mut whole, 2 * p, true);
                put(&mut whole, 2 * p + 1, true);
            }
        }
        ask()?;
        // Along a feature the number across it is one whole number.
        for h in (0..net.tri.sides()).filter(|&h| net.tri.sharp(h)) {
            let angle = at(&cross.angles, h / 3);
            let [c, s] = turned(-angle);
            let way = times(cross.side(h), [c, s]);
            let k = usize::from(way[0].abs() >= way[1].abs());
            let [mut a, b] = [h, next(h)].map(|h| {
                let pair = sums.get(h).cloned().unwrap_or_default();
                let [x, y] = pair;
                if k == 0 {
                    x
                } else {
                    y
                }
            });
            for &unknown in a.keys().chain(b.keys()) {
                put(&mut whole, unknown, true);
            }
            add(&mut a, &b, -1);
            ties.tie(a)?;
        }
        ask()?;
        // Those that may be anything come first, then the whole ones that are left.
        let mut number: BTreeMap<usize, usize> = BTreeMap::new();
        let used = (0..points).filter(|&p| at(&starts, p) != NONE);
        for unknown in used.flat_map(|p| [2 * p, 2 * p + 1]) {
            if !at(&whole, unknown) {
                number.insert(unknown, number.len());
            }
        }
        let any = number.len();
        let mut corners = Vec::with_capacity(sums.len());
        for pair in sums {
            let mut made = [Vec::new(), Vec::new()];
            for (slot, sum) in made.iter_mut().zip(pair) {
                for (unknown, factor) in ties.of(sum)? {
                    let count = number.len();
                    let i = *number.entry(unknown).or_insert(count);
                    slot.push((i, factor as f64));
                }
            }
            corners.push(made);
        }
        let all = number.len();
        if all - any > MOST_WHOLE {
            return Err(bad(
                "the mesh has too many parts, holes or creases for a grid",
            ));
        }
        let mut rows = Rows::new(any);
        let mut ties = Rows::new(all - any);
        let mut beside = vec![vec![0.0; any]; all - any];
        for h in net.tri.facets().flat_map(|f| [0, 1, 2].map(|k| 3 * f + k)) {
            let weight = weight(&cross, h);
            for k in 0..2 {
                let far = difference(&corners, h, k);
                for &(i, a) in &far {
                    for &(j, b) in &far {
                        let value = weight * a * b;
                        if i < any && j < any {
                            rows.add(i, j, value);
                        } else if i >= any && j >= any {
                            ties.add(i - any, j - any, value);
                        } else if i >= any {
                            if let Some(slot) = beside.get_mut(i - any).and_then(|r| r.get_mut(j)) {
                                *slot += value;
                            }
                        }
                    }
                }
            }
        }
        rows.settle();
        ties.settle();
        for i in 0..any {
            rows.add(i, i, LOOSE);
        }
        let factor = Factor::of(&rows, ask)?;
        let follow = share::each(all - any, ask, |i, _| {
            Ok(beside
                .get(i)
                .map(|row| factor.solve(row))
                .unwrap_or_default())
        })?;
        let mut system = share::each(all - any, ask, |i, _| {
            let row = beside.get(i).map_or(&[][..], Vec::as_slice);
            let less =
                |other: &Vec<f64>| -> f64 { row.iter().zip(other).map(|(a, b)| a * b).sum() };
            Ok(follow
                .iter()
                .map(|other| -less(other))
                .collect::<Vec<f64>>())
        })?;
        for (i, row) in system.iter_mut().enumerate() {
            for &(j, value) in ties.row(i) {
                let sum = at(row, j) + value;
                put(row, j, sum);
            }
            let sum = at(row, i) + WHOLE_LOOSE;
            put(row, i, sum);
        }
        Ok(Self {
            net,
            cross,
            corners,
            any,
            factor,
            follow,
            spread: whole::inverse(system, ask)?,
        })
    }

    /// About `count` quads over the net; `None` where no whole numbers were found with which every
    /// square of the plane has its place on the mesh.
    ///
    /// # Errors
    /// `ask`'s.
    pub(super) fn quads(&self, count: usize, ask: Ask<'_>) -> Result<Option<Traced>> {
        let net = self.net;
        let facets = net.tri.sides() / 3;
        let area = |f: usize| {
            let (a, b) = (self.cross.side(3 * f), self.cross.side(3 * f + 1));
            0.5 * (a[0] * b[1] - a[1] * b[0])
        };
        let areas: Vec<f64> = (0..facets).map(area).collect();
        let long = (areas.iter().sum::<f64>() / count.max(1) as f64).sqrt();
        if !(long > 0.0 && long.is_finite()) {
            return Ok(None);
        }
        let all = self.any + self.spread.len();
        let mut finer = vec![1.0; facets];
        for _ in 0..ROUNDS {
            ask()?;
            let mut right = vec![0.0; all];
            for h in net.tri.facets().flat_map(|f| [0, 1, 2].map(|k| 3 * f + k)) {
                let much = weight(&self.cross, h) * at(&finer, h / 3) / long;
                let wanted = times(self.cross.side(h), turned(-at(&self.cross.angles, h / 3)));
                for (k, want) in wanted.into_iter().enumerate() {
                    for (i, factor) in difference(&self.corners, h, k) {
                        if let Some(slot) = right.get_mut(i) {
                            *slot += much * want * factor;
                        }
                    }
                }
            }
            let (any, pull) = right.split_at(self.any);
            let mut values = self.factor.solve(any);
            let pull: Vec<f64> = pull
                .iter()
                .zip(&self.follow)
                .map(|(&pull, row)| pull - row.iter().zip(any).map(|(a, b)| a * b).sum::<f64>())
                .collect();
            let whole = whole::rounded(self.spread.clone(), &pull);
            for (row, &whole) in self.follow.iter().zip(&whole) {
                for (slot, &much) in values.iter_mut().zip(row) {
                    *slot -= much * whole;
                }
            }
            values.extend(whole);
            let places: Vec<Flat> = self
                .corners
                .iter()
                .map(|pair| {
                    let [x, y] = pair;
                    [x, y].map(|sum| sum.iter().map(|&(i, f)| f * at(&values, i)).sum())
                })
                .collect();
            let folded: Vec<f64> = (0..facets)
                .map(|f| {
                    let [a, b, c] = [0, 1, 2].map(|k| at(&places, 3 * f + k));
                    let flat = trace::area([a, b, c]);
                    let wanted = at(&areas, f) / (long * long);
                    // (one that is no number is no better)
                    if !(flat >= LEAST_AREA * wanted) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            if folded.iter().all(|&f| f == 0.0) {
                return trace::traced(net, &places, ask);
            }
            for (slot, much) in finer.iter_mut().zip(self.spread_out(folded)) {
                *slot *= 1.0 + SMALLER * (2.0 * much).min(1.0);
            }
        }
        Ok(None)
    }

    /// `marks` on triangles, and less and less on those around.
    fn spread_out(&self, mut marks: Vec<f64>) -> Vec<f64> {
        for _ in 0..AROUND {
            let around = |f: usize| {
                let beside = [0, 1, 2].map(|k| self.net.tri.twin(3 * f + k));
                let marks = beside.map(|t| if t == NONE { 0.0 } else { at(&marks, t / 3) });
                FADING * marks.iter().sum::<f64>() / 3.0
            };
            marks = marks
                .iter()
                .enumerate()
                .map(|(f, own)| own.max(around(f)))
                .collect();
        }
        marks
    }
}

/// How much side `h` counts for: half the cotangent of the angle across from it.
fn weight(cross: &Cross, h: usize) -> f64 {
    let (a, b) = (cross.side(next(h)), cross.side(prev(h)));
    let cotangent = -(a[0] * b[0] + a[1] * b[1]) / (a[0] * b[1] - a[1] * b[0]).max(1e-300);
    (0.5 * cotangent).clamp(LEAST_WEIGHT, 1e3)
}

/// Number `k` of the end of side `h` less that of its start.
fn difference(corners: &[[Vec<(usize, f64)>; 2]], h: usize, k: usize) -> Vec<(usize, f64)> {
    let of = |h: usize| {
        corners
            .get(h)
            .and_then(|pair| pair.get(k))
            .into_iter()
            .flatten()
    };
    let mut sum: Vec<(usize, f64)> = of(next(h)).copied().collect();
    for &(i, factor) in of(h) {
        match sum.iter_mut().find(|(j, _)| *j == i) {
            Some((_, held)) => *held -= factor,
            None => sum.push((i, -factor)),
        }
    }
    sum.retain(|&(_, factor)| factor != 0.0);
    sum
}
