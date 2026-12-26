//! A cage whose limit surface is the mesh's own facets: every edge and point of it is sharp, so
//! the patch of a face is the one its corners span with straight sides.
//!
//! It is what is left for a mesh no smooth cage can be laid over or sewn: it takes any mesh and
//! nothing of it can fold. Two facets that make a convex quad as flat as the tolerance asks are
//! one face. A mesh of very many facets is coarsened first.
//!
//! Upstream: none.

use std::collections::BTreeMap;

use solidcore_kernel::{Result, Vec3};

use super::source::unit;
use super::{creased, layout, Ask, SourceMesh};
use crate::form_limit::ControlCage;

/// The most facets at a point: the subdivision rules take no more than 64 faces there.
const MOST_AT_A_POINT: usize = 60;

/// How often a mesh is coarsened further while it has too many facets, or too many at a point.
const COARSENINGS: usize = 6;

/// The most facets taken as they are.
const MOST_FACETS: usize = 8_000;

/// A facet lower than this, in diagonals of the mesh, is a line, and left out: its long side and
/// the other two lie on each other.
const LEAST_HEIGHT: f64 = 1e-7;

/// The least cosine between a corner of a quad and its middle.
const LEAST_FACING: f64 = 0.3;

/// The cage of `source`'s facets.
///
/// # Errors
/// `ask`'s, and a mesh with no facet that has an area.
pub(super) fn flat(source: &SourceMesh, tolerance: f64, ask: Ask<'_>) -> Result<ControlCage> {
    let (mut points, mut facets) = (source.points.clone(), source.facets.clone());
    let mut most = MOST_FACETS;
    for _ in 0..COARSENINGS {
        if facets.len() <= most && fewest_enough(&facets, points.len()) {
            break;
        }
        most = most.min(facets.len() * 3 / 4);
        (points, facets) = layout::coarse(source, most, ask)?;
    }
    let place = |v: usize| points.get(v).copied().unwrap_or(Vec3::ZERO);
    let stands = |f: &&[usize; 3]| {
        let [a, b, c] = f.map(place);
        let longest = [b - a, c - b, a - c].map(|s| s.length()).into_iter();
        let longest = longest.fold(0.0, f64::max);
        (b - a).cross(c - a).length() > LEAST_HEIGHT * source.diagonal * longest
    };
    let kept: Vec<[u32; 3]> = facets
        .iter()
        .filter(stands)
        .map(|f| f.map(|v| v as u32))
        .collect();
    let places: Vec<[f64; 3]> = points.iter().map(|p| [p.x, p.y, p.z]).collect();
    // (what is left out can leave fans that touch at a point: they are parted again)
    let mesh = SourceMesh::new(&places, &kept, std::f64::consts::PI, ask)?;
    let faces = paired(&mesh, tolerance);
    let mut sides = BTreeMap::new();
    for face in &faces {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            *sides.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
        }
    }
    let inside = sides.into_iter().filter(|&(_, count)| count == 2);
    Ok(ControlCage {
        edges: creased(inside.map(|(ends, _)| ends)),
        vertices: (0..mesh.points.len()).map(|v| (v, 10.0)).collect(),
        points: mesh.points,
        faces,
        error: 0.0,
    })
}

/// Whether no point has too many facets.
fn fewest_enough(facets: &[[usize; 3]], points: usize) -> bool {
    let mut count = vec![0_usize; points];
    for v in facets.iter().flatten() {
        if let Some(count) = count.get_mut(*v) {
            *count += 1;
        }
    }
    count.iter().all(|&count| count <= MOST_AT_A_POINT)
}

/// The facets of `mesh`, those that make good quads joined two by two, the best first.
fn paired(mesh: &SourceMesh, tolerance: f64) -> Vec<Vec<usize>> {
    let place = |v: usize| mesh.points.get(v).copied().unwrap_or(Vec3::ZERO);
    let mut around = vec![0_usize; mesh.points.len()];
    let mut open = vec![false; mesh.points.len()];
    let mut quads: Vec<(f64, [usize; 2], [usize; 2], [usize; 4])> = Vec::new();
    for edge in &mesh.edges {
        let [a, b] = edge.ends;
        for v in edge.ends {
            if let Some(count) = around.get_mut(v) {
                *count += 1;
            }
        }
        let [Some(f), Some(g)] = edge.facets else {
            for v in edge.ends {
                if let Some(open) = open.get_mut(v) {
                    *open = true;
                }
            }
            continue;
        };
        let far = |f: usize| {
            let facet = mesh.facets.get(f)?;
            facet.iter().copied().find(|&v| v != a && v != b)
        };
        let (Some(c), Some(d)) = (far(f), far(g)) else {
            continue;
        };
        // the first facet runs from a to b
        let quad = [a, d, b, c];
        if c == d {
            continue;
        }
        let [p, q, r, s] = quad.map(place);
        let corners = [(p, q, s), (q, r, p), (r, s, q), (s, p, r)]
            .map(|(at, next, before)| unit((next - at).cross(before - at)));
        let normal = unit((r - p).cross(s - q));
        let facing = corners.iter().map(|c| c.dot(normal)).fold(1.0, f64::min);
        let off = (r - p).dot(normal).abs().max((s - q).dot(normal).abs());
        let off = off.max((q - p).dot(normal).abs());
        // how square: the least cosine of a corner's sides, turned round
        let square = [(p, q, s), (q, r, p), (r, s, q), (s, p, r)]
            .map(|(at, next, before)| unit(next - at).cross(unit(before - at)).length())
            .into_iter()
            .fold(1.0, f64::min);
        if facing > LEAST_FACING && off <= tolerance && square > LEAST_FACING {
            quads.push((square, edge.ends, [f, g], quad));
        }
    }
    quads.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut taken = vec![false; mesh.facets.len()];
    let mut faces = Vec::new();
    for (_, ends, pair, quad) in quads {
        let free = pair.iter().all(|&f| taken.get(f) == Some(&false));
        // (a point inside the surface keeps three edges)
        let spare = |&v: &usize| {
            open.get(v) == Some(&true) || around.get(v).is_some_and(|&count| count > 3)
        };
        if !free || !ends.iter().all(spare) {
            continue;
        }
        for f in pair {
            if let Some(slot) = taken.get_mut(f) {
                *slot = true;
            }
        }
        for v in ends {
            if let Some(count) = around.get_mut(v) {
                *count -= 1;
            }
        }
        faces.push(quad.to_vec());
    }
    let alone = mesh.facets.iter().zip(&taken).filter(|(_, &taken)| !taken);
    faces.extend(alone.map(|(f, _)| f.to_vec()));
    faces
}

#[cfg(test)]
#[path = "flat_tests.rs"]
mod tests;
