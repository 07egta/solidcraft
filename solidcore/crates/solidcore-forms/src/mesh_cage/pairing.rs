//! Which facets of a mesh join along each of its edges, for any mesh: facets listed more than once,
//! wound against each other, or more than two on an edge. Nothing is refused and no point moves; an
//! edge left with one facet is a boundary of the mesh.
//!
//! 1. Facets listed more than once are made one. A wall of them between two bodies that touch is
//!    left out, so the two are one ([`once_each`]).
//! 2. Facets joined by edges of two are wound alike, as most of them are ([`wound_alike`]).
//! 3. An edge that is still not one facet beside another gets a point in its middle, so that each
//!    pair of facets along it has an edge of its own ([`split_at_middles`]).
//! 4. Of the facets around such an edge, two with the inside of the mesh between them are joined
//!    ([`joined_sides`]).
//!
//! Upstream: none.

use std::collections::BTreeMap;

use solidcore_kernel::Vec3;

use super::source::{ends_of, unit, Side};

/// A side of a facet on the edge of the ends `ends` (the smaller first), which runs `back`
/// when it starts at the larger one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Lying {
    ends: [u32; 2],
    back: bool,
    side: Side,
}

/// The sides of `facets`, those on one edge next to each other.
fn lying(facets: &[[usize; 3]]) -> Vec<Lying> {
    let mut out = Vec::with_capacity(3 * facets.len());
    for f in 0..facets.len() {
        for side in 0..3_u8 {
            // (points and facets are below 12 * MAX_SOURCE_TRIANGLES)
            let [from, to] = ends_of(facets, f, usize::from(side)).map(|p| p as u32);
            out.push(Lying {
                ends: [from.min(to), from.max(to)],
                back: from > to,
                side: (f as u32, side),
            });
        }
    }
    out.sort_unstable();
    out
}

/// The sides on each edge of [`lying`]'s list.
fn by_edge(lying: &[Lying]) -> impl Iterator<Item = &[Lying]> {
    lying.chunk_by(|a, b| a.ends == b.ends)
}

/// Whether the sides on an edge are not simply one facet or two wound alike.
fn crowded(on: &[Lying]) -> bool {
    match on {
        [_] => false,
        [a, b] => a.back == b.back,
        _ => true,
    }
}

/// The points and facets of a mesh made fit to be joined, and the sides joined on each edge: the
/// one that runs from the edge's smaller end first.
pub(super) fn settled(
    mut points: Vec<Vec3>,
    facets: Vec<[usize; 3]>,
) -> (Vec<Vec3>, Vec<[usize; 3]>, Vec<[Option<Side>; 2]>) {
    let mut facets = once_each(facets);
    wound_alike(&mut facets);
    let facets = split_at_middles(&mut points, facets);
    let sides = joined_sides(&points, &facets);
    (points, facets, sides)
}

/// `facets` with each listed once. A patch of facets listed more than once whose whole rim lies on
/// other facets, two or more at each edge, is a wall inside the mesh and is left out.
fn once_each(facets: Vec<[usize; 3]>) -> Vec<[usize; 3]> {
    let mut alike: Vec<([usize; 3], usize)> = facets
        .iter()
        .enumerate()
        .map(|(f, facet)| {
            let mut key = *facet;
            key.sort_unstable();
            (key, f)
        })
        .collect();
    alike.sort_unstable();
    // for each facet: listed once, the first of several, or listed before
    let mut listed = vec![Some(false); facets.len()];
    for copies in alike.chunk_by(|a, b| a.0 == b.0).filter(|c| c.len() > 1) {
        for (i, (_, f)) in copies.iter().enumerate() {
            if let Some(slot) = listed.get_mut(*f) {
                *slot = (i == 0).then_some(true);
            }
        }
    }
    if !listed.contains(&None) {
        return facets;
    }
    let (out, repeated): (Vec<[usize; 3]>, Vec<bool>) = facets
        .into_iter()
        .zip(listed)
        .filter_map(|(facet, twice)| Some((facet, twice?)))
        .unzip();
    let twice = |f: usize| repeated.get(f).copied().unwrap_or(false);
    let edges = lying(&out);
    let beside = |f: usize, side: usize| {
        let [a, b] = ends_of(&out, f, side).map(|p| p as u32);
        let ends = [a.min(b), a.max(b)];
        let from = edges.partition_point(|l| l.ends < ends);
        let on = edges.get(from..).unwrap_or_default().iter();
        on.take_while(move |l| l.ends == ends)
            .map(|l| l.side.0 as usize)
    };
    let mut seen = vec![false; out.len()];
    let mut wall = vec![false; out.len()];
    for start in 0..out.len() {
        if !twice(start) || seen.get(start).copied().unwrap_or(true) {
            continue;
        }
        let (mut patch, mut open, mut rim, mut held) = (Vec::new(), vec![start], 0, true);
        while let Some(f) = open.pop() {
            if seen.get(f).copied().unwrap_or(true) {
                continue;
            }
            if let Some(slot) = seen.get_mut(f) {
                *slot = true;
            }
            patch.push(f);
            for side in 0..3 {
                let others = beside(f, side).filter(|&g| !twice(g)).count();
                let before = open.len();
                open.extend(beside(f, side).filter(|&g| g != f && twice(g)));
                if others > 0 || open.len() == before {
                    rim += 1;
                    held &= others >= 2;
                }
            }
        }
        if rim > 0 && held {
            for f in patch {
                if let Some(slot) = wall.get_mut(f) {
                    *slot = true;
                }
            }
        }
    }
    out.into_iter()
        .zip(wall)
        .filter_map(|(facet, wall)| (!wall).then_some(facet))
        .collect()
}

/// Turns facets over until any two that alone share an edge are wound alike, where the mesh has
/// two sides at all. Of each part joined so, the fewer facets are turned.
fn wound_alike(facets: &mut [[usize; 3]]) {
    let edges = lying(facets);
    let pairs = || {
        by_edge(&edges).filter_map(|on| match on {
            [a, b] => Some((a.side.0 as usize, b.side.0 as usize, a.back == b.back)),
            _ => None,
        })
    };
    if !pairs().any(|(_, _, against)| against) {
        return;
    }
    let mut beside: Vec<Vec<(usize, bool)>> = vec![Vec::new(); facets.len()];
    for (f, g, against) in pairs() {
        for (one, other) in [(f, g), (g, f)] {
            if let Some(list) = beside.get_mut(one) {
                list.push((other, against));
            }
        }
    }
    let mut turned: Vec<Option<bool>> = vec![None; facets.len()];
    for start in 0..facets.len() {
        if turned.get(start).copied().flatten().is_some() {
            continue;
        }
        let (mut part, mut open) = (Vec::new(), vec![(start, false)]);
        while let Some((f, turn)) = open.pop() {
            let Some(slot @ None) = turned.get_mut(f) else {
                continue;
            };
            *slot = Some(turn);
            part.push((f, turn));
            for &(g, other_way) in beside.get(f).into_iter().flatten() {
                open.push((g, turn != other_way));
            }
        }
        let most = 2 * part.iter().filter(|(_, turn)| *turn).count() > part.len();
        for (f, turn) in part {
            if turn != most {
                if let Some(facet) = facets.get_mut(f) {
                    facet.swap(1, 2);
                }
            }
        }
    }
}

/// `facets` with every crowded edge cut in two at its middle, and the facets on it with it.
fn split_at_middles(points: &mut Vec<Vec3>, facets: Vec<[usize; 3]>) -> Vec<[usize; 3]> {
    let mut middles: BTreeMap<[usize; 2], usize> = BTreeMap::new();
    for on in by_edge(&lying(&facets)).filter(|on| crowded(on)) {
        if let Some(ends) = on.first().map(|l| l.ends.map(|p| p as usize)) {
            let at = |i: usize| points.get(i).copied().unwrap_or(Vec3::ZERO);
            let middle = at(ends[0]) * 0.5 + at(ends[1]) * 0.5;
            middles.insert(ends, points.len());
            points.push(middle);
        }
    }
    if middles.is_empty() {
        return facets;
    }
    let mut out = Vec::with_capacity(facets.len() + 3 * middles.len());
    for facet in facets {
        let on = |i: usize, j: usize| middles.get(&[i.min(j), i.max(j)]).copied();
        let [a, b, c] = facet;
        // turned so that the cut sides come first
        let turns = [[a, b, c], [b, c, a], [c, a, b]];
        let cuts = |[i, j, k]: [usize; 3]| [on(i, j), on(j, k), on(k, i)];
        let turn = turns
            .into_iter()
            .map(|t| (t, cuts(t)))
            .max_by_key(|(_, m)| m.map(|x| x.is_some()));
        match turn {
            Some(([a, b, c], [Some(p), Some(q), Some(r)])) => {
                out.extend([[a, p, r], [p, b, q], [r, q, c], [p, q, r]]);
            }
            Some(([a, b, c], [Some(p), Some(q), None])) => {
                out.extend([[p, b, q], [a, p, q], [a, q, c]]);
            }
            Some(([a, b, c], [Some(p), None, _])) => out.extend([[a, p, c], [p, b, c]]),
            _ => out.push(facet),
        }
    }
    out
}

/// The sides joined on each edge, in the order of the edges' ends. On an edge of more than two
/// facets, two next to each other around it with the inside of the mesh between them are joined,
/// then two next to each other once those are taken away, and so on; one with no other left stands
/// alone.
fn joined_sides(points: &[Vec3], facets: &[[usize; 3]]) -> Vec<[Option<Side>; 2]> {
    let at = |i: usize| points.get(i).copied().unwrap_or(Vec3::ZERO);
    let mut out = Vec::new();
    for on in by_edge(&lying(facets)) {
        let one = |back: bool| on.iter().find(|l| l.back == back).map(|l| l.side);
        let Some(first) = on.first().filter(|_| crowded(on)) else {
            out.push([one(false), one(true)]);
            continue;
        };
        let [low, high] = first.ends.map(|p| at(p as usize));
        let along = unit(high - low);
        // where each facet stands around the edge, from the first one's place
        let away = |l: &Lying| {
            let (f, side) = l.side;
            let across = facets
                .get(f as usize)
                .and_then(|c| c.get((usize::from(side) + 2) % 3))
                .map_or(Vec3::ZERO, |&i| at(i) - low);
            unit(across - along * across.dot(along))
        };
        let zero = away(on.iter().min_by_key(|l| l.side).unwrap_or(first));
        let quarter = along.cross(zero);
        let mut order: Vec<(u32, bool, Side)> = on
            .iter()
            .map(|l| {
                let w = away(l);
                (turn_of(w.dot(zero), w.dot(quarter)), l.back, l.side)
            })
            .collect();
        order.sort_unstable();
        // The inside is past a side that runs back and before one that runs on.
        let mut waiting: Vec<Side> = Vec::new();
        let mut alone: Vec<Side> = Vec::new();
        for &(_, back, side) in &order {
            if back {
                waiting.push(side);
            } else if let Some(other) = waiting.pop() {
                out.push([Some(side), Some(other)]);
            } else {
                alone.push(side);
            }
        }
        // (past the first place again, the last ones waiting meet the first ones left alone)
        for side in alone {
            out.push([Some(side), waiting.pop()]);
        }
        out.extend(waiting.into_iter().map(|side| [None, Some(side)]));
    }
    out
}

/// The parts a quarter turn is counted in: facets nearer each other than one count as in one place,
/// so that both halves of a cut edge order them alike.
const PARTS: u32 = 1 << 20;

/// The place of `(x, y)` around the x axis: grows with the angle, from 0 to below `4 * PARTS`.
fn turn_of(x: f64, y: f64) -> u32 {
    let size = x.abs() + y.abs();
    if !(size > 0.0) {
        return 0;
    }
    let part = x / size;
    let turn = if y >= 0.0 { 1.0 - part } else { 3.0 + part };
    (turn * f64::from(PARTS)).round() as u32 % (4 * PARTS)
}
