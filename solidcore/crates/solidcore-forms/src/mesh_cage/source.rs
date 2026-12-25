//! The mesh a cage is made from: its corners welded where they coincide, its edges with the facets
//! beside them, its creases and boundaries, and the nearest point of it.
//!
//! Upstream: none.

use std::collections::BTreeMap;

use cad_geom::simplify::MeshDistance;
use solidcore_kernel::eval::vec::VecExt;
use solidcore_kernel::math::det;
use solidcore_kernel::{Result, Vec3};

use super::{bad, Ask, MAX_SOURCE_TRIANGLES};

/// How often a loop over the mesh asks whether to go on.
const ASK_EVERY: usize = 1 << 14;

/// Why a mesh with an edge of more than two facets, or of two wound against each other, is
/// refused. A caller with a mesh repair compares the reason with this to offer it.
pub const NOT_MANIFOLD: &str =
    "an edge of the mesh has more than two triangles, or two wound against each other";

/// An edge of a [`SourceMesh`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceEdge {
    /// Its ends, the smaller index first.
    pub ends: [usize; 2],
    /// The one or two facets beside it, the first the one that runs along it from its first end.
    pub facets: [Option<usize>; 2],
    /// Whether it stays sharp: its facets turn by more than the crease angle, or it is open.
    pub sharp: bool,
}

/// A welded, oriented, manifold triangle mesh with its features.
#[derive(Clone, Debug)]
pub struct SourceMesh {
    /// The points the facets use, each once.
    pub points: Vec<Vec3>,
    /// The facets, wound alike, none with a corner twice.
    pub facets: Vec<[usize; 3]>,
    /// The edges, ordered by their ends.
    pub edges: Vec<SourceEdge>,
    /// Each facet's unit normal (zero for a facet of no area).
    pub normals: Vec<Vec3>,
    /// The area of the facets together.
    pub area: f64,
    /// The diagonal of the box around the points.
    pub diagonal: f64,
    nearest: MeshDistance,
}

/// The nearest point of a [`SourceMesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nearest {
    /// The point.
    pub point: Vec3,
    /// The facet it is on.
    pub facet: usize,
    /// How far it is.
    pub distance: f64,
}

fn values(p: Vec3) -> cad_values::Vec3 {
    cad_values::Vec3::new(p.x, p.y, p.z)
}

impl SourceMesh {
    /// `triangles` over `positions`, corners at the same place made one, facets with a corner twice
    /// left out.
    ///
    /// # Errors
    /// As [`super::cage_of_mesh`] says of the mesh.
    pub fn new(
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
        crease_angle: f64,
        ask: Ask<'_>,
    ) -> Result<Self> {
        if triangles.is_empty() {
            return Err(bad("the mesh has no triangles"));
        }
        if triangles.len() > MAX_SOURCE_TRIANGLES {
            return Err(bad("the mesh has too many triangles"));
        }
        let mut points: Vec<Vec3> = Vec::new();
        let mut ids: BTreeMap<[u64; 3], usize> = BTreeMap::new();
        let mut facets = Vec::new();
        for (i, corners) in triangles.iter().enumerate() {
            if i % ASK_EVERY == 0 {
                ask()?;
            }
            let mut facet = [0; 3];
            for (slot, &corner) in facet.iter_mut().zip(corners) {
                let p = positions
                    .get(corner as usize)
                    .ok_or_else(|| bad("a triangle names a position the mesh does not have"))?;
                if p.iter().any(|x| !x.is_finite()) {
                    return Err(bad("a position is not finite"));
                }
                // (adding 0 makes -0 and 0 one place)
                let place = p.map(|x| (x + 0.0).to_bits());
                *slot = *ids.entry(place).or_insert_with(|| {
                    let [x, y, z] = *p;
                    points.push(Vec3::new(x + 0.0, y + 0.0, z + 0.0));
                    points.len() - 1
                });
            }
            let [a, b, c] = facet;
            if a != b && b != c && c != a {
                facets.push(facet);
            }
        }
        if facets.is_empty() {
            return Err(bad("every triangle of the mesh is degenerate"));
        }
        ask()?;
        let at = |i: usize| points.get(i).copied().unwrap_or(Vec3::ZERO);
        let mut area = 0.0;
        let normals: Vec<Vec3> = facets
            .iter()
            .map(|&[a, b, c]| {
                let n = (at(b) - at(a)).cross(at(c) - at(a));
                area += 0.5 * n.length();
                n.normalized().unwrap_or(Vec3::ZERO)
            })
            .collect();
        let edges = edges_of(&facets, &normals, crease_angle)?;
        let (mut low, mut high) = (at(0), at(0));
        for p in &points {
            low = Vec3::new(low.x.min(p.x), low.y.min(p.y), low.z.min(p.z));
            high = Vec3::new(high.x.max(p.x), high.y.max(p.y), high.z.max(p.z));
        }
        let diagonal = (high - low).length();
        if !(area.is_finite() && area > 0.0 && diagonal.is_finite()) {
            return Err(bad("the mesh has no area"));
        }
        let nearest = MeshDistance::over(
            points.iter().map(|&p| values(p)).collect(),
            facets
                .iter()
                // (below 3 * MAX_SOURCE_TRIANGLES)
                .map(|f| f.map(|i| i as u32))
                .collect(),
        );
        Ok(Self {
            points,
            facets,
            edges,
            normals,
            area,
            diagonal,
            nearest,
        })
    }

    /// The nearest point of the mesh closer than `within` (infinity for any).
    #[must_use]
    pub fn nearest(&self, p: Vec3, within: f64) -> Option<Nearest> {
        let hit = self.nearest.nearest(values(p), within)?;
        Some(Nearest {
            point: Vec3::new(hit.point.x, hit.point.y, hit.point.z),
            facet: hit.triangle,
            distance: hit.distance,
        })
    }

    /// Whether every edge has two facets.
    #[must_use]
    pub fn closed(&self) -> bool {
        self.edges
            .iter()
            .all(|e| e.facets.iter().all(Option::is_some))
    }
}

/// The edges of `facets` with the facets beside each.
fn edges_of(facets: &[[usize; 3]], normals: &[Vec3], crease_angle: f64) -> Result<Vec<SourceEdge>> {
    let mut beside: BTreeMap<[usize; 2], [Option<usize>; 2]> = BTreeMap::new();
    for (f, &[a, b, c]) in facets.iter().enumerate() {
        for [from, to] in [[a, b], [b, c], [c, a]] {
            let [first, second] = beside
                .entry([from.min(to), from.max(to)])
                .or_insert([None; 2]);
            let slot = if from < to { first } else { second };
            if slot.replace(f).is_some() {
                return Err(bad(NOT_MANIFOLD));
            }
        }
    }
    let sharp_below = det::cos(crease_angle);
    let normal = |f: usize| normals.get(f).copied().unwrap_or(Vec3::ZERO);
    Ok(beside
        .into_iter()
        .map(|(ends, facets)| {
            let sharp = match facets {
                [Some(f), Some(g)] => {
                    let (n, m) = (normal(f), normal(g));
                    // a facet of no area has no direction to turn from
                    n != Vec3::ZERO && m != Vec3::ZERO && n.dot(m) < sharp_below
                }
                _ => true,
            };
            SourceEdge {
                ends,
                facets,
                sharp,
            }
        })
        .collect())
}
