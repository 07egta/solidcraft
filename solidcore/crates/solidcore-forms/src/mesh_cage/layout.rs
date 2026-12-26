//! Lays a cage's faces out over a mesh.
//!
//! 1. The mesh's triangles are made even, a few to the length a cage's edge is to have
//!    ([`net`]). Sharp edges stay chains of sharp edges ([`curves`]).
//! 2. A grid of squares is laid over them ([`field`]), its lines along the sharp chains, each of
//!    which is given a whole number of edges ([`spacing`]).
//! 3. The points nearest each corner of the grid are joined to one ([`extract`]), which leaves
//!    triangles that are halves of the grid's squares, and others where the grid does not fit
//!    together.
//! 4. The triangles are paired into quads ([`pair`]), and the quads made regular and square
//!    ([`quads`]).
//!
//! Every step keeps the mesh the surface it is. Where not every triangle can be paired, a layout
//! of a quarter as many faces is subdivided once, which makes quads of any faces.
//!
//! Upstream: none.

use solidcore_kernel::math::det;
use solidcore_kernel::{Result, Vec3};

use super::{bad, creased, share, Ask, SourceMesh, MAX_CAGE_FACES};
use crate::form_limit::ControlCage;

mod check;
mod curves;
mod extract;
mod field;
mod list;
mod net;
mod pair;
mod quads;
mod spacing;
mod tri;

use curves::Curves;
use field::Field;
use list::{at, put};
use net::{normal_of, Net, Place};
use pair::Pairing;
use quads::Quads;
use spacing::Spacing;

/// How many edges of the even triangles go to one of the cage's.
const FINENESS: f64 = 3.0;

/// The most a feature curve turns along one of the cage's edges (radians), as far as that needs
/// no edge shorter than `SHORTEST` of the others.
const TURN: f64 = std::f64::consts::FRAC_PI_4;
const SHORTEST: f64 = 0.2;

/// How much longer the cage's edges may get over the distance of one.
const GROWTH: f64 = 0.4;

/// The worst score of the pairs of a mesh's own triangles that are taken as its quads.
const WORST_OWN: f64 = 0.1;

/// How much shorter and longer than elsewhere the cage's edges get where the surface curves more
/// and less than on the mean.
const CURVED: f64 = 0.5;
const FLAT: f64 = 2.0;

/// The counts of faces laid out at once, over the one asked for.
const SIZES: [f64; 3] = [1.0, 1.2, 1.4];

/// How many counts of faces are tried, each more than the one before, until the quads are sound.
const TRIES: usize = 5;

/// The fewest and the most faces [`first_faces`] answers.
const FEWEST_FIRST: usize = 24;
const MOST_FIRST: usize = 1_500;

/// How many faces to try first for `tolerance`.
///
/// The limit surface over a face is a cubic along each edge. Over an edge of length `h` a cubic
/// can follow a circle of radius `r` to `h^4 / (384 r^3)`, so that is how long the edges can be.
/// How much the mesh curves is read from its edges: what its two facets turn by, over how wide
/// they are.
#[must_use]
pub fn first_faces(source: &SourceMesh, tolerance: f64) -> usize {
    let normal = |f: usize| at(&source.normals, f);
    let point = |p: usize| at(&source.points, p);
    let mut faces = 0.0;
    for edge in source.edges.iter().filter(|e| !e.sharp) {
        let [Some(f), Some(g)] = edge.facets else {
            continue;
        };
        let (n, m) = (normal(f), normal(g));
        let turn = det::atan2(n.cross(m).length(), n.dot(m));
        let area: f64 = [f, g]
            .iter()
            .map(|&f| 0.5 * normal_of(at(&source.facets, f).map(point)).length())
            .sum();
        let [a, b] = edge.ends.map(point);
        let length = (b - a).length();
        if !(area > 0.0 && length > 0.0) {
            continue;
        }
        let wide = area / length;
        let curved = turn / wide;
        // the facets themselves are this far off the surface they stand for, and nothing is won
        // by following them closer than a part of that
        let reached = tolerance.max(turn * wide / 32.0);
        // Each edge tells of one direction, and has a third of its two facets.
        faces += 2.0 * area / 3.0 * curved * (curved / (384.0 * reached)).sqrt();
    }
    let most = (source.facets.len() / 2).clamp(FEWEST_FIRST, MOST_FIRST);
    if faces.is_finite() {
        (faces as usize).clamp(FEWEST_FIRST, most)
    } else {
        most
    }
}

/// How long the cage's edges are to be at each point of `net`, over how long they are on the
/// mean: shorter where the surface curves more. A curve of radius `r` can be followed by edges
/// that grow with a power of `r`; the half power is kept to, since a grid whose squares change
/// size fast does not fit together.
fn shares_by_curving(net: &Net<'_>) -> Vec<f64> {
    let free = |p: usize| matches!(net.place(p), Place::Facet(_));
    let shade = |p: usize| match net.place(p) {
        Place::Facet(f) => at(&net.source.shades, f),
        _ => Vec3::ZERO,
    };
    let count = net.points.len();
    let mut ring = Vec::new();
    let mut curving = vec![0.0; count];
    for p in (0..count).filter(|&p| free(p)) {
        net.tri.ring(p, &mut ring);
        let (mut sum, mut of) = (0.0, 0.0);
        for &q in ring.iter().filter(|&&q| free(q)) {
            let far = (net.point(q) - net.point(p)).length();
            if far > 0.0 {
                sum += (shade(q) - shade(p)).length() / far;
                of += 1.0;
            }
        }
        put(&mut curving, p, if of > 0.0 { sum / of } else { 0.0 });
    }
    // evened out over about the width of a face; on the curves from what is beside them
    for _ in 0..5 {
        let mut next = curving.clone();
        for p in 0..count {
            net.tri.ring(p, &mut ring);
            let own = if free(p) { 1.0 } else { 0.0 };
            let (mut sum, mut of) = (own * at(&curving, p), own);
            for &q in ring.iter().filter(|&&q| free(q)) {
                sum += at(&curving, q);
                of += 1.0;
            }
            put(&mut next, p, if of > 0.0 { sum / of } else { 0.0 });
        }
        curving = next;
    }
    let (mut mean, mut area) = (0.0, 0.0);
    for f in net.tri.facets() {
        let corners = net.tri.corners(f);
        let part = normal_of(corners.map(|p| net.point(p))).length();
        mean += part * corners.iter().map(|&p| at(&curving, p)).sum::<f64>() / 3.0;
        area += part;
    }
    let mean = if area > 0.0 { mean / area } else { 0.0 };
    // (flat everywhere: nothing to choose by)
    if mean * net.source.diagonal < 1e-3 {
        return vec![1.0; count];
    }
    let share = |curved: f64| (mean / curved.max(0.05 * mean)).sqrt();
    curving
        .into_iter()
        .map(|curved| share(curved).clamp(CURVED, FLAT))
        .collect()
}

/// The lengths asked of the cage's edges at the points of `net`: `size` times each one's of
/// `shares`, less where a feature
/// curve turns more than `turn` over one and around such places.
fn lengths_asked(net: &Net<'_>, size: f64, shares: &[f64], turn: f64) -> Vec<f64> {
    let mut lengths: Vec<f64> = net
        .places
        .iter()
        .enumerate()
        .map(|(p, place)| {
            let own = size * shares.get(p).copied().unwrap_or(1.0);
            let Place::Curve(id, u) = *place else {
                return own;
            };
            let curve = net.curves.all.get(id);
            let turning = curve.map_or(0.0, |c| c.turning(u, 0.5 * own));
            own * (turn / turning.max(turn)).max(SHORTEST)
        })
        .collect();
    // (each round reaches as far as the points happen to follow each other; a few reach all)
    for _ in 0..64 {
        let mut changed = false;
        for h in (0..net.tri.sides()).chain((0..net.tri.sides()).rev()) {
            if !net.tri.alive(h) {
                continue;
            }
            let (a, b) = (net.tri.from(h), net.tri.to(h));
            let reach = GROWTH * net.length(h);
            for (from, to) in [(a, b), (b, a)] {
                let most = at(&lengths, from) + reach;
                if at(&lengths, to) > most * (1.0 + 1e-9) {
                    put(&mut lengths, to, most);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    lengths
}

/// How many squares as large as `lengths` say cover `net`.
fn squares(net: &Net<'_>, lengths: &[f64]) -> f64 {
    let mut sum = 0.0;
    for f in net.tri.facets() {
        let corners = net.tri.corners(f);
        let area = 0.5 * normal_of(corners.map(|p| net.point(p))).length();
        let size = corners.iter().map(|&p| at(lengths, p)).sum::<f64>() / 3.0;
        sum += area / (size * size);
    }
    sum
}

/// The spacing of the cage's points along each feature curve.
fn spaced(net: &Net<'_>, lengths: &[f64]) -> Vec<Spacing> {
    let mut along: Vec<Vec<(f64, f64)>> = vec![Vec::new(); net.curves.all.len()];
    let ends = |p: usize| at(lengths, p);
    for h in 0..net.tri.sides() {
        if !net.tri.alive(h) {
            continue;
        }
        let Some((id, start, end)) = net.span(h) else {
            continue;
        };
        let runs_along = net.tri.rail(h).is_some_and(|(_, along)| along);
        let (a, b) = (net.tri.from(h), net.tri.to(h));
        let (first, last) = if runs_along { (a, b) } else { (b, a) };
        if let (Some(list), Some(curve)) = (along.get_mut(id), net.curves.all.get(id)) {
            list.push((start, ends(first)));
            if end <= curve.length() {
                list.push((end, ends(last)));
            }
        }
    }
    let mut spacings = Vec::new();
    let mut asked = Vec::new();
    for (curve, mut sizes) in net.curves.all.iter().zip(along) {
        sizes.sort_by(|a, b| a.0.total_cmp(&b.0));
        sizes.dedup_by(|a, b| a.0 == b.0);
        let (spacing, sum) = Spacing::of(curve, &sizes, spacing::fewest(curve));
        spacings.push(spacing);
        asked.push(sum);
    }
    spacing::even_patches(net.source, net.curves, &mut spacings, &asked);
    spacings
}

/// The net whose triangles are halves of the squares of a grid of about `count` over `source`.
fn gridded<'a>(
    source: &'a SourceMesh,
    curves: &'a Curves,
    count: f64,
    turn: f64,
    ask: Ask<'_>,
) -> Result<Net<'a>> {
    let mut size = (source.area / count.max(1.0)).sqrt();
    // no more triangles than this, however long the source's edges are
    let most = |count: f64| (64.0 * count * FINENESS * FINENESS) as usize + 4 * 1024;
    let mut net = Net::of(source, curves, size / FINENESS);
    let fine = |lengths: &[f64]| lengths.iter().map(|&l| l / FINENESS).collect::<Vec<_>>();
    net.sizes = fine(&lengths_asked(&net, size, &[], turn));
    net.coarsen(ask)?;
    let most = most(count).max(net.tri.sides() / 3);
    net.remesh(1, most, ask)?;
    // All are larger or smaller by what brings their number to what is asked.
    let shares = shares_by_curving(&net);
    let mut lengths = lengths_asked(&net, size, &shares, turn);
    for _ in 0..5 {
        let over = squares(&net, &lengths) / count.max(1.0);
        if (0.95..1.05).contains(&over) || !over.is_finite() {
            break;
        }
        size *= over.sqrt().clamp(0.6, 1.6);
        lengths = lengths_asked(&net, size, &shares, turn);
    }
    let mut spacings = spaced(&net, &lengths);
    net.sizes = fine(&lengths);
    for (p, length) in net.sizes.iter_mut().enumerate() {
        if let Place::Curve(id, u) = at(&net.places, p) {
            // (each edge of a curve keeps points of its own)
            let edge = spacings.get(id).map_or(*length, |s| s.size(u) / FINENESS);
            *length = length.min(edge);
        }
    }
    net.remesh(3, most, ask)?;
    let lengths: Vec<f64> = net.sizes.iter().map(|&l| l * FINENESS).collect();
    let field = Field::over(&net, &lengths, &mut spacings, ask)?;
    net.sizes = lengths;
    extract::onto_grid(&mut net, field, &spacings, ask)?;
    net.settle_edges(ask)?;
    Ok(net)
}

/// The cage of `quads`.
fn cage_of(quads: &Quads<'_>) -> ControlCage {
    let mut sides = std::collections::BTreeMap::new();
    for &[a, b, c, d] in &quads.faces {
        for (p, q) in [(a, b), (b, c), (c, d), (d, a)] {
            *sides.entry([p.min(q), p.max(q)]).or_insert(0) += 1;
        }
    }
    // a boundary needs no entry: it is sharp as it is
    let sharp = quads.sharp.keys().copied();
    let edges = creased(sharp.filter(|edge| sides.get(edge) == Some(&2)));
    // A corner where three sharp edges or more meet is one by the subdivision's rules. Where two
    // meet, their curve would be rounded off there.
    let mut meeting = vec![0_usize; quads.points.len()];
    for edge in quads.sharp.keys() {
        for &p in edge {
            let count = at(&meeting, p) + 1;
            put(&mut meeting, p, count);
        }
    }
    let corners = quads.places.iter().zip(meeting).enumerate();
    let vertices = corners
        .filter(|(_, (place, count))| matches!(place, Place::Corner(_)) && *count == 2)
        .map(|(p, _)| (p, 10.0))
        .collect();
    ControlCage {
        points: quads.points.clone(),
        faces: quads.faces.iter().map(|f| f.to_vec()).collect(),
        edges,
        vertices,
        error: 0.0,
    }
}

/// The cage whose quads are pairs of the source's own triangles, where they pair into good ones:
/// a model of quads that was cut into triangles comes back as it was.
fn own_quads(source: &SourceMesh, curves: &Curves, ask: Ask<'_>) -> Result<Option<ControlCage>> {
    let net = Net::of(source, curves, 1.0);
    let pairing = Pairing::most(&net, ask)?;
    if pairing.worst(&net) < WORST_OWN {
        return Ok(None);
    }
    let quads = Quads::of_pairs(&net, &pairing);
    Ok(quads.filter(Quads::regular).map(|quads| cage_of(&quads)))
}

/// A cage of about `faces` faces over `source`, its points on the mesh.
///
/// # Errors
/// `ask`'s, and those of the layout.
pub fn lay_out(source: &SourceMesh, faces: usize, ask: Ask<'_>) -> Result<ControlCage> {
    ask()?;
    let curves = Curves::of(source);
    let facets = source.facets.iter().map(|f| f.iter().copied());
    let asked = check::shapes(source.points.len(), facets)
        .ok_or_else(|| bad("the mesh is not a surface"))?;
    let right =
        |cage: &ControlCage| cage.faces.len() <= MAX_CAGE_FACES && check::is_right(cage, &asked);
    if source.facets.len() <= faces.saturating_mul(2).saturating_add(faces / 5) {
        if let Some(cage) = own_quads(source, &curves, ask)?.filter(right) {
            return Ok(cage);
        }
    }
    let mut best: Option<(f64, ControlCage)> = None;
    let mut count = faces as f64;
    for _ in 0..TRIES {
        // How well a grid fits together changes with its size by chance, so a few sizes are laid
        // out and the best is taken. A layout of a quarter of the faces, subdivided once, has
        // fewer points with other than four quads for its size, and any faces will do for it.
        let made = share::each(2 * SIZES.len(), ask, |i, ask| {
            let count = count * at(&SIZES, i / 2);
            if i % 2 == 0 {
                return Ok(quads_of(source, &curves, count, TURN, ask)?.ok());
            }
            let coarse = quads_of(source, &curves, 0.25 * count, 1.6 * TURN, ask)?;
            refined(coarse, ask).map(Some)
        })?;
        let mut sound = false;
        for mut quads in made.into_iter().flatten() {
            quads.compact();
            let (cost, cage) = (quads.cost(faces), cage_of(&quads));
            if right(&cage) {
                sound = sound || quads.unsound() == 0;
                if best.as_ref().is_none_or(|&(held, _)| cost < held) {
                    best = Some((cost, cage));
                }
            }
        }
        // Too few faces cannot follow every tube and corner of the mesh: then more are tried.
        if sound || count >= MAX_CAGE_FACES as f64 {
            break;
        }
        count = (1.6 * count).min(MAX_CAGE_FACES as f64);
    }
    best.map(|(_, cage)| cage)
        .ok_or_else(|| bad("the mesh has too many parts, holes or creases for a cage"))
}

/// `source` with its short edges joined until it has no more than about `most` facets: its points
/// and facets.
///
/// # Errors
/// `ask`'s.
pub(super) fn coarse(
    source: &SourceMesh,
    most: usize,
    ask: Ask<'_>,
) -> Result<(Vec<Vec3>, Vec<[usize; 3]>)> {
    let curves = Curves::of(source);
    // an even triangle of side s has an area of about 0.43 s²
    let mut size = (source.area / (0.43 * most as f64)).sqrt();
    let mut net = Net::of(source, &curves, size);
    for _ in 0..TRIES {
        net.coarsen(ask)?;
        if net.tri.facets().count() <= most {
            break;
        }
        size *= 1.5;
        net.sizes = vec![size; net.points.len()];
    }
    let facets = net.tri.facets().map(|f| net.tri.corners(f)).collect();
    Ok((net.points, facets))
}

/// The quads of a grid of about `count` squares over `source`, or the net they were to be paired
/// from where not all of it could be.
fn quads_of<'a>(
    source: &'a SourceMesh,
    curves: &'a Curves,
    count: f64,
    turn: f64,
    ask: Ask<'_>,
) -> Result<std::result::Result<Quads<'a>, Net<'a>>> {
    let net = gridded(source, curves, count, turn, ask)?;
    let pairing = Pairing::most(&net, ask)?;
    let Some(mut quads) = Quads::of_pairs(&net, &pairing) else {
        return Ok(Err(net));
    };
    quads.even_out(8, ask)?;
    quads.tidy(ask)?;
    quads.even_out(20, ask)?;
    Ok(Ok(quads))
}

/// Subdivides once what [`quads_of`] made.
fn refined<'a>(coarse: std::result::Result<Quads<'a>, Net<'a>>, ask: Ask<'_>) -> Result<Quads<'a>> {
    let mut quads = match coarse {
        Ok(quads) => quads.refined(),
        Err(net) => Quads::of_step(&net, &Pairing::good(&net)),
    };
    quads.even_out(8, ask)?;
    quads.tidy(ask)?;
    quads.even_out(20, ask)?;
    Ok(quads)
}

#[cfg(test)]
#[path = "layout_tests.rs"]
mod tests;
