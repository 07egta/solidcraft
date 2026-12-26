//! Puts right the small damage of a mesh that would show in smooth patches laid over it.
//!
//! A cage follows its mesh's boundary, so a few missing facets are a ragged hole with sharp
//! corners, and the patches around it are squeezed into them. Before a cage is laid out,
//!
//! 1. loose open pieces too small to be a part are left out ([`without_specks`]);
//! 2. gaps where a few facets are missing are filled ([`gap`]) with the triangles of the least
//!    area over their corners (Barequet and Sharir, "Filling gaps in the boundary of a
//!    polyhedron", 1995). An opening that was meant, larger or with long facets around it, stays;
//! 3. a boundary that goes up and down from facet to facet loses the facets that stand out of it
//!    ([`teeth_of`]) and has its notches filled ([`notches`]), and its points are moved until it runs evenly ([`evened`]).
//!
//! What was done is counted ([`Tidied`]), so that the caller can say so.
//!
//! Upstream: none.

use std::collections::{BTreeMap, BTreeSet};

use solidcore_kernel::{Result, Vec3};

use super::source::unit;
use super::{Ask, SourceMesh};

/// The widest a gap may be, in diagonals of the mesh.
const WIDEST_GAP: f64 = 0.1;

/// The longest side of the facets around a gap, on the mean, in widths of the gap: around an
/// opening cut into a face, long facets run from it to the face's own rim.
const LONGEST_AROUND: f64 = 2.5;

/// The least cosine between the way a gap's fill faces and the facets around it.
const LEAST_FACING: f64 = 0.3;

/// The most sides of a gap.
const MOST_SIDES: usize = 64;

/// A gap of this many sides or more that turns one way all round is a round opening.
const ROUND: usize = 8;

/// The largest share of the mesh's area, and of its diagonal, of an open piece left out.
const SPECK_AREA: f64 = 5e-4;
const SPECK_WIDTH: f64 = 0.03;

/// The fewest sides of a boundary that is evened, the turn at a point (its cosine) that is a
/// tooth, and the least share of the points that are teeth, each way.
const LEAST_RAGGED: usize = 12;
const TOOTH: f64 = 0.8;
const TEETH: f64 = 0.1;

/// The cosine of the widest corner of a facet that stands out of a ragged boundary.
const TOOTH_TIP: f64 = 0.17;

/// The most sides of a notch in a ragged boundary, and how wide it is at the most over how long
/// the boundary runs around it.
const MOST_NOTCH: usize = 8;
const NOTCH: f64 = 0.75;

/// How often each point of a ragged boundary goes half way to the middle of its neighbours.
const EVENINGS: usize = 12;

/// What was put right.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tidied {
    /// Loose open pieces left out.
    pub specks: usize,
    /// Gaps filled.
    pub gaps: usize,
    /// Boundaries evened.
    pub rims: usize,
}

impl Tidied {
    /// Whether nothing was.
    #[must_use]
    pub fn is_nothing(&self) -> bool {
        *self == Self::default()
    }
}

/// `source` with its small damage put right, and what that was.
///
/// # Errors
/// `ask`'s.
pub(super) fn tidied(
    source: SourceMesh,
    crease_angle: f64,
    ask: Ask<'_>,
) -> Result<(SourceMesh, Tidied)> {
    let mut done = Tidied::default();
    if source.closed() {
        return Ok((source, done));
    }
    let (mut facets, specks) = without_specks(&source);
    done.specks = specks;
    let mut points = source.points.clone();
    for rim in rims(&source) {
        ask()?;
        for ring in rings(&source.points, rim) {
            if let Some(fill) = gap(&source, &ring) {
                facets.extend(fill);
                done.gaps += 1;
            }
        }
    }
    let mut mesh = if done.is_nothing() {
        source
    } else {
        remade(&points, &facets, crease_angle, ask)?
    };
    let mut teeth = BTreeSet::new();
    for rim in rims(&mesh) {
        if is_ragged(&mesh, &rim) {
            done.rims += 1;
            teeth.extend(teeth_of(&mesh, &rim));
        }
    }
    if !teeth.is_empty() {
        let kept = mesh.facets.iter().enumerate();
        let kept = kept.filter(|(f, _)| !teeth.contains(f)).map(|(_, f)| *f);
        mesh = remade(&mesh.points, &kept.collect::<Vec<_>>(), crease_angle, ask)?;
    }
    if done.rims > 0 {
        let ragged = rims(&mesh).into_iter().filter(|rim| is_ragged(&mesh, rim));
        let fills: Vec<[usize; 3]> = ragged.flat_map(|rim| notches(&mesh, &rim)).collect();
        if !fills.is_empty() {
            let facets: Vec<[usize; 3]> = mesh.facets.iter().copied().chain(fills).collect();
            mesh = remade(&mesh.points, &facets, crease_angle, ask)?;
        }
        points.clone_from(&mesh.points);
        let mut moved = false;
        for rim in rims(&mesh) {
            ask()?;
            moved |= is_ragged(&mesh, &rim) && evened(&mesh, &rim, &mut points);
        }
        if moved {
            mesh = remade(&points, &mesh.facets, crease_angle, ask)?;
        }
    }
    Ok((mesh, done))
}

fn remade(
    points: &[Vec3],
    facets: &[[usize; 3]],
    crease_angle: f64,
    ask: Ask<'_>,
) -> Result<SourceMesh> {
    let places: Vec<[f64; 3]> = points.iter().map(|p| [p.x, p.y, p.z]).collect();
    // (below 12 * MAX_SOURCE_TRIANGLES)
    let facets: Vec<[u32; 3]> = facets.iter().map(|f| f.map(|v| v as u32)).collect();
    SourceMesh::new(&places, &facets, crease_angle, ask)
}

fn at(points: &[Vec3], i: usize) -> Vec3 {
    points.get(i).copied().unwrap_or(Vec3::ZERO)
}

/// The diagonal of the box around some points.
fn width(places: impl Iterator<Item = Vec3>) -> f64 {
    let far = f64::INFINITY;
    let start = (Vec3::new(far, far, far), Vec3::new(-far, -far, -far));
    let (low, high) = places.fold(start, |(low, high), p| {
        (
            Vec3::new(low.x.min(p.x), low.y.min(p.y), low.z.min(p.z)),
            Vec3::new(high.x.max(p.x), high.y.max(p.y), high.z.max(p.z)),
        )
    });
    (high - low).length()
}

/// The facets of `source` but those of its specks, and how many specks there are.
fn without_specks(source: &SourceMesh) -> (Vec<[usize; 3]>, usize) {
    let mut part: Vec<usize> = (0..source.facets.len()).collect();
    fn first(part: &mut [usize], mut f: usize) -> usize {
        while let Some(&up) = part.get(f) {
            if up == f {
                break;
            }
            let above = part.get(up).copied().unwrap_or(up);
            if let Some(slot) = part.get_mut(f) {
                *slot = above;
            }
            f = above;
        }
        f
    }
    for edge in &source.edges {
        if let [Some(f), Some(g)] = edge.facets {
            let (f, g) = (first(&mut part, f), first(&mut part, g));
            if let Some(slot) = part.get_mut(f.max(g)) {
                *slot = f.min(g);
            }
        }
    }
    let part: Vec<usize> = (0..part.len()).map(|f| first(&mut part, f)).collect();
    let mut open = BTreeSet::new();
    for edge in &source.edges {
        if let [Some(f), None] | [None, Some(f)] = edge.facets {
            open.insert(part.get(f).copied().unwrap_or(f));
        }
    }
    let mut pieces: BTreeMap<usize, (f64, Vec<usize>)> = BTreeMap::new();
    for (facet, &piece) in source.facets.iter().zip(&part) {
        if open.contains(&piece) {
            let [a, b, c] = facet.map(|v| at(&source.points, v));
            let (area, corners) = pieces.entry(piece).or_default();
            *area += 0.5 * (b - a).cross(c - a).length();
            corners.extend(facet);
        }
    }
    let specks: BTreeSet<usize> = pieces
        .into_iter()
        .filter(|(_, (area, corners))| {
            *area < SPECK_AREA * source.area
                && width(corners.iter().map(|&v| at(&source.points, v)))
                    < SPECK_WIDTH * source.diagonal
        })
        .map(|(piece, _)| piece)
        .collect();
    let kept = source.facets.iter().zip(&part);
    let kept = kept.filter(|(_, piece)| !specks.contains(piece));
    (kept.map(|(f, _)| *f).collect(), specks.len())
}

/// The boundaries of `mesh`, each once round with the opening on its left: against the facets
/// beside it, as facets that fill it are to run.
fn rims(mesh: &SourceMesh) -> Vec<Vec<usize>> {
    let mut next: BTreeMap<usize, usize> = BTreeMap::new();
    for edge in &mesh.edges {
        let [a, b] = edge.ends;
        match edge.facets {
            // the first facet runs from a to b
            [Some(_), None] => next.insert(b, a),
            [None, Some(_)] => next.insert(a, b),
            _ => None,
        };
    }
    let mut out = Vec::new();
    while let Some((&start, _)) = next.first_key_value() {
        let mut rim = Vec::new();
        let mut v = start;
        while let Some(to) = next.remove(&v) {
            rim.push(v);
            v = to;
        }
        out.push(rim);
    }
    out
}

/// `rim` cut where it comes back to a place it was at: gaps that touch at a point have one
/// boundary, whose points there are two at one place.
fn rings(points: &[Vec3], rim: Vec<usize>) -> Vec<Vec<usize>> {
    let place = |v: usize| {
        let p = at(points, v);
        [p.x, p.y, p.z].map(|x| (x + 0.0).to_bits())
    };
    let mut out = Vec::new();
    let mut held: Vec<usize> = Vec::new();
    let mut met: BTreeMap<[u64; 3], usize> = BTreeMap::new();
    for v in rim {
        if let Some(&from) = met.get(&place(v)) {
            let ring = held.split_off(from);
            for &gone in &ring {
                met.remove(&place(gone));
            }
            out.push(ring);
        }
        met.insert(place(v), held.len());
        held.push(v);
    }
    out.push(held);
    out
}

/// The facets that fill `ring`, if it is a gap where facets are missing.
fn gap(source: &SourceMesh, ring: &[usize]) -> Option<Vec<[usize; 3]>> {
    let wide = width(ring.iter().map(|&v| at(&source.points, v)));
    if !(3..=MOST_SIDES).contains(&ring.len()) || wide > WIDEST_GAP * source.diagonal {
        return None;
    }
    let (mut longest, mut count) = (0.0, 0.0);
    for f in ring.iter().flat_map(|&v| source.facets_at(v)) {
        let [a, b, c] = source.facets.get(f)?.map(|v| at(&source.points, v));
        let sides = [b - a, c - b, a - c].map(|s| s.length());
        longest += sides.into_iter().fold(0.0, f64::max);
        count += 1.0;
    }
    if longest > LONGEST_AROUND * wide * count {
        return None;
    }
    if ring.len() >= ROUND {
        let turns = turns(source, ring);
        if turns.iter().all(|&(_, left)| left) || turns.iter().all(|&(_, left)| !left) {
            return None;
        }
    }
    let fill = least_area(&source.points, ring)?;
    goes_on(source, ring, &fill).then_some(fill)
}

/// Whether `fill`, over the points of `ring`, faces as the facets around them do.
fn goes_on(source: &SourceMesh, ring: &[usize], fill: &[[usize; 3]]) -> bool {
    // Around a piece's own outside the fill would be its other side.
    let mut facing = Vec3::ZERO;
    for facet in fill {
        let [a, b, c] = facet.map(|v| at(&source.points, v));
        facing += (b - a).cross(c - a);
    }
    let around = ring.iter().flat_map(|&v| source.facets_at(v));
    let shades = around.filter_map(|f| source.shades.get(f));
    let around = shades.fold(Vec3::ZERO, |sum, &n| sum + n);
    unit(facing).dot(unit(around)) > LEAST_FACING
}

/// At each point of `rim`, the cosine of the turn there, and whether it is to the left, seen from
/// the side the facets face.
fn turns(mesh: &SourceMesh, rim: &[usize]) -> Vec<(f64, bool)> {
    let before = rim.iter().cycle().skip(rim.len().saturating_sub(1));
    let after = rim.iter().cycle().skip(1);
    let place = |v: usize| at(&mesh.points, v);
    rim.iter()
        .zip(before.zip(after))
        .map(|(&v, (&before, &after))| {
            let (come, go) = (
                unit(place(v) - place(before)),
                unit(place(after) - place(v)),
            );
            let shade = mesh
                .facets_at(v)
                .filter_map(|f| mesh.shades.get(f))
                .fold(Vec3::ZERO, |sum, &n| sum + n);
            (come.dot(go), come.cross(go).dot(shade) > 0.0)
        })
        .collect()
}

/// The triangles over the corners of `ring` whose areas together are the least.
fn least_area(points: &[Vec3], ring: &[usize]) -> Option<Vec<[usize; 3]>> {
    let n = ring.len();
    let place = |i: usize| ring.get(i).map_or(Vec3::ZERO, |&v| at(points, v));
    // (of triangulations of one area, as in a plane, the one of the shortest sides)
    let cost = |i: usize, k: usize, j: usize| {
        let (a, b, c) = (place(i), place(k), place(j));
        let sides = (b - a).dot(b - a) + (c - b).dot(c - b) + (a - c).dot(a - c);
        0.5 * (b - a).cross(c - a).length() + 1e-3 * sides
    };
    // the least over the corners from i to j, and the corner that makes it
    let mut best = vec![(0.0_f64, 0_usize); n * n];
    for apart in 2..n {
        for i in 0..n - apart {
            let j = i + apart;
            let mut least = (f64::INFINITY, i);
            for k in i + 1..j {
                let sum = best.get(i * n + k)?.0 + best.get(k * n + j)?.0 + cost(i, k, j);
                if sum < least.0 {
                    least = (sum, k);
                }
            }
            *best.get_mut(i * n + j)? = least;
        }
    }
    if !best.get(n - 1)?.0.is_finite() {
        return None;
    }
    let mut out = Vec::new();
    let mut open = vec![(0, n - 1)];
    while let Some((i, j)) = open.pop() {
        if j < i + 2 {
            continue;
        }
        let k = best.get(i * n + j)?.1;
        out.push([*ring.get(i)?, *ring.get(k)?, *ring.get(j)?]);
        open.extend([(i, k), (k, j)]);
    }
    Some(out)
}

/// Whether `rim` goes up and down from facet to facet: it has many teeth, both in and out.
fn is_ragged(mesh: &SourceMesh, rim: &[usize]) -> bool {
    if rim.len() < LEAST_RAGGED {
        return false;
    }
    let teeth = turns(mesh, rim);
    let count = |to_left: bool| {
        let one_way = teeth
            .iter()
            .filter(|&&(c, left)| c < TOOTH && left == to_left);
        one_way.count() as f64
    };
    count(true).min(count(false)) >= TEETH * rim.len() as f64
}

/// The facets that fill the notches of `rim`: where it is much shorter straight across than along
/// a few of its sides.
fn notches(mesh: &SourceMesh, rim: &[usize]) -> Vec<[usize; 3]> {
    let place = |v: usize| at(&mesh.points, v);
    let n = rim.len();
    let mut out = Vec::new();
    let mut start = 0;
    while start < n {
        let mut chain = vec![rim.get(start).copied().unwrap_or(0)];
        let mut along = 0.0;
        // how much shorter it is across, over how many sides, and the fill, of the best notch
        let mut best: Option<(f64, usize, Vec<[usize; 3]>)> = None;
        for sides in 1..=MOST_NOTCH.min(n.saturating_sub(start)) {
            let v = rim.get((start + sides) % n).copied().unwrap_or(0);
            let last = chain.last().copied().unwrap_or(v);
            along += (place(v) - place(last)).length();
            chain.push(v);
            let (Some(&first), true) = (chain.first(), sides > 1) else {
                continue;
            };
            let across = (place(v) - place(first)).length();
            let share = across / along;
            let held = best.as_ref().map_or(NOTCH, |held| held.0);
            if v == first || !(share < held) || across > WIDEST_GAP * mesh.diagonal {
                continue;
            }
            let fill = least_area(&mesh.points, &chain);
            // (none that is a line where the points across lie in a row)
            let stands = |f: &[usize; 3]| {
                let [a, b, c] = f.map(place);
                (b - a).cross(c - a).length() > 1e-6 * across * across
            };
            let fill = fill.filter(|fill| fill.iter().all(stands) && goes_on(mesh, &chain, fill));
            if let Some(fill) = fill {
                best = Some((share, sides, fill));
            }
        }
        match best {
            Some((_, sides, fill)) => {
                out.extend(fill);
                start += sides;
            }
            None => start += 1,
        }
    }
    out
}

/// The facets that stand out of `rim`, two of their sides on it with a sharp corner between them.
fn teeth_of(mesh: &SourceMesh, rim: &[usize]) -> Vec<usize> {
    let sides: BTreeSet<[usize; 2]> = rim
        .iter()
        .zip(rim.iter().cycle().skip(1))
        .map(|(&a, &b)| [a, b])
        .collect();
    // (the rim runs against the facets)
    let open = |a: usize, b: usize| sides.contains(&[b, a]);
    let place = |v: usize| at(&mesh.points, v);
    let facets: BTreeSet<usize> = rim.iter().flat_map(|&v| mesh.facets_at(v)).collect();
    let stands_out = |&f: &usize| {
        let Some(&[a, b, c]) = mesh.facets.get(f) else {
            return false;
        };
        [[a, b, c], [b, c, a], [c, a, b]].iter().any(|&[a, b, c]| {
            let (one, other) = (unit(place(a) - place(b)), unit(place(c) - place(b)));
            open(a, b) && open(b, c) && !open(c, a) && one.dot(other) > TOOTH_TIP
        })
    };
    facets.into_iter().filter(stands_out).collect()
}

/// Moves the points of `rim` in `points` until it runs evenly, no facet turned over by it.
/// Whether they moved.
fn evened(mesh: &SourceMesh, rim: &[usize], points: &mut [Vec3]) -> bool {
    let start: Vec<Vec3> = rim.iter().map(|&v| at(&mesh.points, v)).collect();
    let mut even = start.clone();
    for _ in 0..EVENINGS {
        let before = even.iter().cycle().skip(even.len().saturating_sub(1));
        let after = even.iter().cycle().skip(1);
        even = even
            .iter()
            .zip(before.zip(after))
            .map(|(&p, (&before, &after))| p * 0.5 + (before + after) * 0.25)
            .collect();
    }
    let mut share = vec![1.0_f64; rim.len()];
    let index: BTreeMap<usize, usize> = rim.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let around: BTreeSet<usize> = rim.iter().flat_map(|&v| mesh.facets_at(v)).collect();
    // A facet that would turn over holds its points back by half, again and again.
    for round in 0.. {
        for ((&v, share), (&from, &to)) in rim.iter().zip(&share).zip(start.iter().zip(&even)) {
            if let Some(slot) = points.get_mut(v) {
                *slot = from + (to - from) * *share;
            }
        }
        let mut turned = false;
        for &f in &around {
            let (Some(facet), Some(&normal)) = (mesh.facets.get(f), mesh.normals.get(f)) else {
                continue;
            };
            let [a, b, c] = facet.map(|v| at(points, v));
            let old = facet.map(|v| at(&mesh.points, v));
            let old = (old[1] - old[0]).cross(old[2] - old[0]).length();
            // (nor may it be left with next to no area)
            if (b - a).cross(c - a).dot(normal) < 0.1 * old {
                turned = true;
                for i in facet.iter().filter_map(|v| index.get(v)) {
                    if let Some(share) = share.get_mut(*i) {
                        *share = if round < 8 { *share * 0.5 } else { 0.0 };
                    }
                }
            }
        }
        // (past the eighth round each one more holds a point for good)
        if !turned || round > 9 + rim.len() {
            break;
        }
    }
    share.iter().any(|&s| s > 0.0)
}

#[cfg(test)]
#[path = "tidy_tests.rs"]
mod tests;
