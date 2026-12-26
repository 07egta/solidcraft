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
use solidcore_kernel::{Result, SolidError, Vec3};

use super::source::Marked;
use super::{bad, creased, share, Ask, SourceMesh, MAX_CAGE_FACES};
use crate::form_limit::ControlCage;

mod check;
mod coarse;
mod curves;
mod extract;
mod field;
mod flow;
mod list;
mod net;
mod pair;
mod quads;
mod simple;
mod spacing;
mod tri;

pub use coarse::own_faces;
use curves::Curves;
use field::Field;
use flow::Flow;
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

/// How often a net is coarsened to more and more even triangles until it is small enough.
const COARSENINGS: usize = 5;

/// How many counts of faces are tried, each more than the one before, until the quads are sound.
const TRIES: usize = 5;

/// One face in this many may be folded or nearly in a layout that is good enough: the fit makes
/// those flat, and more faces everywhere for a few would show more.
const FOLDED: usize = 120;

/// More folded faces than this that more faces hardly lessen are the mesh's own, as at the root of
/// an ear: no more counts are tried.
const STUCK: usize = 5;

/// The faces that follow the thin and the turned parts of most meshes, to be made fewer.
const ENOUGH_TO_FOLLOW: usize = 900;

/// The facets of a mesh large quads are laid out over: one of more is made coarser first.
const ENOUGH_FACETS: usize = 6_000;

/// Rounds of evening out after quads are divided.
const EVENED: usize = 12;

/// Creases that hang together over less than this many sides of a quad of `ENOUGH_TO_FOLLOW` are
/// not kept: large quads cannot run around them.
const SHORT_RUN: f64 = 8.0;

/// The triangles of the even net that quads are found on along the shape, about.
const TRIANGLES: usize = 5_000;

/// The counts of quads tried there, over the one asked for: large ones fold over at the thin parts,
/// so the first is not always right.
const COUNTS: [f64; 10] = [1.0, 1.3, 1.7, 2.2, 2.9, 3.8, 5.0, 6.5, 8.5, 11.0];

/// How many of them are tried at once.
const AT_ONCE: usize = 4;

/// How many times as many quads as asked for a model of quads may have to be kept as it is.
const MOST_OWN: usize = 10;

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

/// The quads that are pairs of the source's own triangles, where they pair into good ones:
/// a model of quads that was cut into triangles comes back as it was. Where triangles are left over
/// the pairs are cut in four and those in three, if that makes `parts` quads at most.
fn own_quads<'a>(
    source: &'a SourceMesh,
    curves: &'a Curves,
    parts: usize,
    ask: Ask<'_>,
) -> Result<Option<Quads<'a>>> {
    let net = Net::of(source, curves, 1.0);
    let pairing = Pairing::most(&net, ask)?;
    if pairing.worst(&net) < WORST_OWN {
        return Ok(None);
    }
    let quads = Quads::of_pairs(&net, &pairing).or_else(|| {
        let few = 2 * source.facets.len() <= parts;
        few.then(|| Quads::of_step(&net, &pairing))
            .filter(|quads| quads.faces.len() <= parts)
    });
    Ok(quads.filter(Quads::regular))
}

/// A cage of about `faces` faces over `source`, its points on the mesh.
///
/// # Errors
/// `ask`'s, and those of the layout.
pub fn lay_out(source: &SourceMesh, faces: usize, ask: Ask<'_>) -> Result<ControlCage> {
    let curves = Curves::of(source);
    laid(source, &curves, faces, ask).map(|(cage, ..)| cage)
}

/// Cages over `source` whose quads are those of one of as few large ones as follow its shape,
/// about `target`, each divided evenly: in 4, 16 and so on, the first with about `faces` or more.
/// Each is given to `take`, with how often its large quads were divided, until that answers that it
/// is enough or the next would have too many faces.
///
/// # Errors
/// `take`'s and [`lay_out`]'s.
pub fn divided(
    source: &SourceMesh,
    target: usize,
    faces: usize,
    take: &mut dyn FnMut(ControlCage, usize) -> Result<bool>,
    ask: Ask<'_>,
) -> Result<()> {
    let fewer = if source.facets.len() > ENOUGH_FACETS + ENOUGH_FACETS / 2 {
        coarser(source, ENOUGH_FACETS, ask)?
    } else {
        None
    };
    let source = fewer.as_ref().unwrap_or(source);
    let longest = SHORT_RUN * (source.area / ENOUGH_TO_FOLLOW as f64).sqrt();
    let calmer = source.without_short_creases(longest, ask)?;
    let source = calmer.as_ref().unwrap_or(source);
    let curves = Curves::of(source);
    let facets = source.facets.iter().map(|f| f.iter().copied());
    let shapes = check::shapes(source.points.len(), facets)
        .ok_or_else(|| bad("the mesh is not a surface"))?;
    // (a model of few quads is laid out well as it is)
    let own = if source.facets.len() <= 2 * MOST_OWN * target {
        let quads = own_quads(source, &curves, target, ask)?;
        quads.filter(|quads| check::is_right(&cage_of(quads), &shapes))
    } else {
        None
    };
    let along = match own {
        Some(quads) => Some(quads),
        None => along_shape(source, &curves, target, &shapes, ask)?,
    };
    if let Some(quads) = along {
        return divide(quads, MAX_CAGE_FACES, take, ask);
    }
    // Where facets are large for the shape they turn like creases, and quads cannot follow them all.
    if let Some(smooth) = source.without_short_creases(f64::INFINITY, ask)? {
        let curves = Curves::of(&smooth);
        if let Some(quads) = along_shape(&smooth, &curves, target, &shapes, ask)? {
            // (smaller ones would follow the facets, not the shape)
            let most = (source.facets.len() / 2).min(MAX_CAGE_FACES);
            return divide(quads, most, take, ask);
        }
    }
    let (_, quads, _) = laid(source, &curves, faces.max(ENOUGH_TO_FOLLOW), ask)?;
    let made = share::each(simple::WAYS.len(), ask, |i, ask| {
        let mut quads = quads.clone();
        quads.simplify(target, at(&simple::WAYS, i), ask)?;
        quads.compact();
        Ok(check::is_right(&cage_of(&quads), &shapes).then_some(quads))
    })?;
    let fewest = made.into_iter().flatten().min_by_key(|q| q.faces.len());
    let mut quads = fewest.ok_or_else(|| bad("no large quads follow the mesh"))?;
    let mut steps = 0;
    while 4 * quads.faces.len() <= MAX_CAGE_FACES {
        steps += 1;
        quads = quads.refined();
        quads.even_out(EVENED, ask)?;
        if 2 * quads.faces.len() < faces && 4 * quads.faces.len() <= MAX_CAGE_FACES {
            continue;
        }
        if take(cage_of(&quads), steps)? {
            return Ok(());
        }
    }
    if steps == 0 {
        take(cage_of(&quads), 0)?;
    }
    Ok(())
}

/// `quads` given to `take`, as they are and then divided evenly again and again, until it answers
/// that it is enough or the next would be more than `most`.
fn divide(
    mut quads: Quads<'_>,
    most: usize,
    take: &mut dyn FnMut(ControlCage, usize) -> Result<bool>,
    ask: Ask<'_>,
) -> Result<()> {
    let mut steps = 0;
    while !take(cage_of(&quads), steps)? && 4 * quads.faces.len() <= most {
        quads = quads.refined();
        quads.even_out(EVENED, ask)?;
        steps += 1;
    }
    Ok(())
}

/// Quads of about one size that run along the shape of `source`, `target` of them or as few more as
/// follow it, with no corner on a straight side of the shape if that can be; `None` where no such ones are found.
fn along_shape<'a>(
    source: &'a SourceMesh,
    curves: &'a Curves,
    target: usize,
    shapes: &[check::Shape],
    ask: Ask<'_>,
) -> Result<Option<Quads<'a>>> {
    // (an even triangle of side s has an area of about 0.43 s²)
    let size = (source.area / (0.43 * TRIANGLES as f64)).sqrt();
    let mut net = Net::of(source, curves, size);
    net.coarsen(ask)?;
    net.remesh(3, 4 * TRIANGLES, ask)?;
    let flow = match Flow::over(&net, ask) {
        Err(SolidError::InvalidInput { .. }) => return Ok(None),
        made => made?,
    };
    let laid = |i: usize, ask: Ask<'_>| {
        let count = (target as f64 * at(&COUNTS, i)) as usize;
        let Some(traced) = flow.quads(count, ask)? else {
            return Ok(None);
        };
        let mut quads = Quads::of_traced(&net, traced);
        let cage = cage_of(&quads);
        if quads.faces.len() > MAX_CAGE_FACES || !check::is_right(&cage, shapes) {
            return Ok(None);
        }
        quads.even_out(4, ask)?;
        quads.compact();
        Ok(Some(quads))
    };
    // (a few at a time, always the same few)
    for some in (0..COUNTS.len()).step_by(AT_ONCE) {
        let count = AT_ONCE.min(COUNTS.len() - some);
        let made = share::each(count, ask, |i, ask| laid(some + i, ask))?;
        let fewest = made
            .into_iter()
            .flatten()
            .min_by_key(|q| (q.flat_corners(), q.faces.len()));
        if fewest.is_some() {
            return Ok(fewest);
        }
    }
    Ok(None)
}

/// What [`lay_out`] makes, with its quads, and whether they are the mesh's own.
fn laid<'a>(
    source: &'a SourceMesh,
    curves: &'a Curves,
    faces: usize,
    ask: Ask<'_>,
) -> Result<(ControlCage, Quads<'a>, bool)> {
    ask()?;
    let facets = source.facets.iter().map(|f| f.iter().copied());
    let asked = check::shapes(source.points.len(), facets)
        .ok_or_else(|| bad("the mesh is not a surface"))?;
    let right =
        |cage: &ControlCage| cage.faces.len() <= MAX_CAGE_FACES && check::is_right(cage, &asked);
    if source.facets.len() <= faces.saturating_mul(2).saturating_add(faces / 5) {
        if let Some(quads) = own_quads(source, curves, 0, ask)? {
            let cage = cage_of(&quads);
            if right(&cage) {
                return Ok((cage, quads, true));
            }
        }
    }
    let mut best: Option<(f64, usize, ControlCage, Quads<'a>)> = None;
    let mut before = usize::MAX;
    let mut count = faces as f64;
    for _ in 0..TRIES {
        // How well a grid fits together changes with its size by chance, so a few sizes are laid
        // out and the best is taken. A layout of a quarter of the faces, subdivided once, has
        // fewer points with other than four quads for its size, and any faces will do for it.
        let made = share::each(2 * SIZES.len(), ask, |i, ask| {
            let count = count * at(&SIZES, i / 2);
            if i % 2 == 0 {
                return Ok(quads_of(source, curves, count, TURN, ask)?.ok());
            }
            let coarse = quads_of(source, curves, 0.25 * count, 1.6 * TURN, ask)?;
            refined(coarse, ask).map(Some)
        })?;
        for mut quads in made.into_iter().flatten() {
            quads.compact();
            let (cost, cage) = (quads.cost(faces), cage_of(&quads));
            if right(&cage) && best.as_ref().is_none_or(|(held, ..)| cost < *held) {
                best = Some((cost, quads.unsound(), cage, quads));
            }
        }
        // Too few faces cannot follow every tube and corner of the mesh: then more are tried, but
        // where many stay folded whatever the count, more would only be more to look at.
        let folded = best.as_ref().map_or(usize::MAX, |&(_, folded, ..)| folded);
        let few = best
            .as_ref()
            .is_some_and(|(_, folded, cage, _)| folded * FOLDED <= cage.faces.len());
        let stuck = folded > before / 2 && folded < usize::MAX && folded > STUCK;
        if few || stuck || count >= MAX_CAGE_FACES as f64 {
            break;
        }
        before = folded;
        count = (1.6 * count).min(MAX_CAGE_FACES as f64);
    }
    best.map(|(.., cage, quads)| (cage, quads, false))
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
    let net = fewer_facets(source, &curves, most, ask)?;
    let facets = net.tri.facets().map(|f| net.tri.corners(f)).collect();
    Ok((net.points, facets))
}

/// The facets of `source` with the short edges joined until there are about `most`.
fn fewer_facets<'a>(
    source: &'a SourceMesh,
    curves: &'a Curves,
    most: usize,
    ask: Ask<'_>,
) -> Result<Net<'a>> {
    // an even triangle of side s has an area of about 0.43 s²
    let mut size = (source.area / (0.43 * most as f64)).sqrt();
    let mut net = Net::of(source, curves, size);
    for _ in 0..COARSENINGS {
        net.coarsen(ask)?;
        if net.tri.facets().count() <= most {
            break;
        }
        size *= 1.5;
        net.sizes = vec![size; net.points.len()];
    }
    Ok(net)
}

/// `source` with no more than about `most` facets and the same creases and corners; `None` where
/// that is not a surface of the same shape.
fn coarser(source: &SourceMesh, most: usize, ask: Ask<'_>) -> Result<Option<SourceMesh>> {
    let curves = Curves::of(source);
    let net = fewer_facets(source, &curves, most, ask)?;
    let from = |h: usize| net.point(net.tri.from(h));
    let sharp = (0..net.tri.sides()).filter(|&h| net.tri.alive(h) && net.span(h).is_some());
    let corners = (0..net.points.len()).filter(|&p| matches!(net.place(p), Place::Corner(_)));
    let marked = Marked::new(
        sharp.map(|h| [from(h), net.point(net.tri.to(h))]),
        corners.map(|p| net.point(p)),
        source.corner_angle,
    );
    let positions: Vec<[f64; 3]> = net.points.iter().map(|p| p.to_array()).collect();
    let facets: Vec<[u32; 3]> = net
        .tri
        .facets()
        // (fewer points than the source has)
        .map(|f| net.tri.corners(f).map(|p| p as u32))
        .collect();
    let made = match SourceMesh::with_marked(&positions, &facets, &marked, ask) {
        Err(SolidError::InvalidInput { .. }) => return Ok(None),
        made => made?,
    };
    let shape = |s: &SourceMesh| {
        let facets = s.facets.iter().map(|f| f.iter().copied());
        check::shapes(s.points.len(), facets)
    };
    Ok((shape(&made) == shape(source)).then_some(made))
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
