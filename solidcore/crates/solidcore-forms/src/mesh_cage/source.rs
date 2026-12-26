//! The mesh a cage is made from: its corners welded where they coincide, its edges with the facets
//! beside them, its creases, boundaries, corners and patches, and the nearest point of it.
//!
//! Upstream: none.

use std::collections::{BTreeMap, BTreeSet};

use cad_geom::simplify::MeshDistance;
use solidcore_kernel::math::det;
use solidcore_kernel::{Result, Vec3};

use super::pairing::settled;
use super::{bad, Ask, MAX_SOURCE_TRIANGLES};

/// How often a loop over the mesh asks whether to go on.
const ASK_EVERY: usize = 1 << 14;

/// No facet, in the tables of facets.
const NONE: u32 = u32::MAX;

/// The most steps [`SourceMesh::settle`] walks.
const MAX_WALK: usize = 4_096;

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
    /// The points the facets use, each once. Where two fans of facets touch only at a point, each
    /// has a point of its own there.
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
    /// Whether each point is a corner: a point where other than two sharp edges meet, or where
    /// the two that meet turn by more than [`Self::corner_angle`]. A point no sharp edge meets is
    /// none.
    pub corners: Vec<bool>,
    /// The patch each facet is in: facets joined across edges that are not sharp are in one.
    pub patches: Vec<usize>,
    /// A sharp chain that turns by more than this (radians) at a point has a corner there.
    pub corner_angle: f64,
    /// Each facet's normal averaged with those around it in its patch: the way the mesh faces
    /// there, less the noise of its facets.
    pub shades: Vec<Vec3>,
    /// The facet over each side of each facet, but none over a sharp one.
    over: Vec<[u32; 3]>,
    /// The facets around each point, one list after the other, and where each list starts.
    around: Vec<u32>,
    around_from: Vec<u32>,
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

/// `v` made one long, whatever its size; zero where it has no direction.
pub(super) fn unit(v: Vec3) -> Vec3 {
    let most = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if !(most > 0.0 && most.is_finite()) {
        return Vec3::ZERO;
    }
    let v = v * (1.0 / most);
    if !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) {
        return Vec3::ZERO;
    }
    v * (1.0 / v.length())
}

/// A point by its exact place.
type Key = [u64; 3];

fn key(p: Vec3) -> Key {
    p.to_array().map(f64::to_bits)
}

/// The creases and corners of a mesh, by the places of their points.
#[derive(Clone, Debug, Default)]
pub(super) struct Marked {
    edges: BTreeSet<[Key; 2]>,
    corners: BTreeSet<Key>,
    corner_angle: f64,
}

impl Marked {
    pub(super) fn new(
        edges: impl Iterator<Item = [Vec3; 2]>,
        corners: impl Iterator<Item = Vec3>,
        corner_angle: f64,
    ) -> Self {
        Self {
            edges: edges.map(|[a, b]| Self::ends(a, b)).collect(),
            corners: corners.map(key).collect(),
            corner_angle,
        }
    }

    fn ends(a: Vec3, b: Vec3) -> [Key; 2] {
        let (a, b) = (key(a), key(b));
        if a < b {
            [a, b]
        } else {
            [b, a]
        }
    }
}

/// What makes an edge a crease.
enum Creases<'a> {
    /// Its facets turn by more than this.
    Angle(f64),
    /// It is one of these.
    Marked(&'a Marked),
}

impl SourceMesh {
    /// `triangles` over `positions`, corners at the same place, or as good as there, made one, facets with a corner twice
    /// left out, those that join along each edge found ([`super::pairing`]), and a point where fans
    /// of facets touch only there split into one a fan.
    ///
    /// # Errors
    /// As [`super::cage_of_mesh`] says of the mesh.
    pub fn new(
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
        crease_angle: f64,
        ask: Ask<'_>,
    ) -> Result<Self> {
        Self::built(positions, triangles, &Creases::Angle(crease_angle), ask)
    }

    /// [`Self::new`] with the creases and corners `marked`, whatever the facets turn by.
    ///
    /// # Errors
    /// [`Self::new`]'s.
    pub(super) fn with_marked(
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
        marked: &Marked,
        ask: Ask<'_>,
    ) -> Result<Self> {
        Self::built(positions, triangles, &Creases::Marked(marked), ask)
    }

    /// This mesh with the creases smooth that hang together in runs shorter than `longest`; `None`
    /// where it has none.
    ///
    /// # Errors
    /// `ask`'s.
    pub(super) fn without_short_creases(&self, longest: f64, ask: Ask<'_>) -> Result<Option<Self>> {
        let mut edges = self.edges.clone();
        let least = longest.max(SCRAP * self.diagonal);
        if !without_scraps(&self.points, &mut edges, least / self.diagonal, longest) {
            return Ok(None);
        }
        self.with_creases(&edges, ask).map(Some)
    }

    /// This mesh with those of its creases smooth that turn by less than `least` (radians), and
    /// then all but smooth rings, as the rims of a tube are.
    ///
    /// # Errors
    /// `ask`'s.
    pub(super) fn without_slight_creases(&self, least: f64, ask: Ask<'_>) -> Result<Self> {
        let normal = |f: usize| self.normals.get(f).copied().unwrap_or(Vec3::ZERO);
        let most = det::cos(least);
        let mut edges = self.edges.clone();
        for edge in &mut edges {
            if let [Some(f), Some(g)] = edge.facets {
                edge.sharp &= normal(f).dot(normal(g)) < most;
            }
        }
        rings_only(&self.points, &mut edges);
        self.with_creases(&edges, ask)
    }

    /// This mesh with the creases of `edges`, its own but for that.
    fn with_creases(&self, edges: &[SourceEdge], ask: Ask<'_>) -> Result<Self> {
        let point = |p: usize| self.points.get(p).copied().unwrap_or(Vec3::ZERO);
        let sharp = || edges.iter().filter(|e| e.sharp);
        let held: BTreeSet<usize> = sharp().flat_map(|e| e.ends).collect();
        let corner = |p: &usize| self.corners.get(*p) == Some(&true);
        let marked = Marked::new(
            sharp().map(|e| e.ends.map(point)),
            held.iter().copied().filter(corner).map(point),
            self.corner_angle,
        );
        let positions: Vec<[f64; 3]> = self.points.iter().map(|p| p.to_array()).collect();
        // (below 12 * MAX_SOURCE_TRIANGLES)
        let facets: Vec<[u32; 3]> = self.facets.iter().map(|f| f.map(|p| p as u32)).collect();
        Self::with_marked(&positions, &facets, &marked, ask)
    }

    fn built(
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
        creases: &Creases<'_>,
        ask: Ask<'_>,
    ) -> Result<Self> {
        if triangles.is_empty() {
            return Err(bad("the mesh has no triangles"));
        }
        if triangles.len() > MAX_SOURCE_TRIANGLES {
            return Err(bad("the mesh has too many triangles"));
        }
        let (points, facets) = welded(positions, triangles, ask)?;
        ask()?;
        let (points, facets, sides) = settled(points, facets);
        ask()?;
        let (points, facets) = one_fan_each(&points, facets, &sides);
        let at = |i: usize| points.get(i).copied().unwrap_or(Vec3::ZERO);
        let mut area = 0.0;
        let normals: Vec<Vec3> = facets
            .iter()
            .map(|&[a, b, c]| {
                let n = (at(b) - at(a)).cross(at(c) - at(a));
                area += 0.5 * n.length();
                unit(n)
            })
            .collect();
        let angle = match creases {
            Creases::Angle(angle) => *angle,
            Creases::Marked(_) => std::f64::consts::PI,
        };
        let mut edges = edges_of(&facets, &sides, &normals, angle);
        let (around, around_from) = facets_around(&facets, points.len());
        match creases {
            Creases::Angle(angle) => {
                let turns = Broad {
                    points: &points,
                    facets: &facets,
                    normals: &normals,
                    around: &around,
                    around_from: &around_from,
                }
                .keep_real(&mut edges, *angle);
                without_loose_ends(&mut edges, &turns, *angle);
                without_scraps(&points, &mut edges, SCRAP, 0.0);
            }
            Creases::Marked(marked) => {
                for edge in &mut edges {
                    let [a, b] = edge.ends.map(at);
                    let open = edge.facets.contains(&None);
                    edge.sharp = open || marked.edges.contains(&Marked::ends(a, b));
                }
            }
        }
        ask()?;
        let (mut low, mut high) = (at(0), at(0));
        for p in &points {
            low = Vec3::new(low.x.min(p.x), low.y.min(p.y), low.z.min(p.z));
            high = Vec3::new(high.x.max(p.x), high.y.max(p.y), high.z.max(p.z));
        }
        let diagonal = (high - low).length();
        if !(area.is_finite() && area > 0.0 && diagonal.is_finite()) {
            return Err(bad("the mesh has no area"));
        }
        // A chain of short sides around a curve is no row of corners, whatever the crease angle.
        let (corner_angle, corners) = match creases {
            Creases::Angle(angle) => {
                let corner_angle = angle.clamp(0.35, 0.9);
                (corner_angle, corners_of(&points, &edges, corner_angle))
            }
            Creases::Marked(marked) => {
                let held = points.iter().map(|&p| marked.corners.contains(&key(p)));
                (marked.corner_angle, held.collect())
            }
        };
        let over = smooth_neighbours(&facets, &edges);
        let patches = patches_of(&over);
        let shades = shades_of(&points, &facets, &over);
        ask()?;
        let nearest = MeshDistance::over(
            points.iter().map(|&p| values(p)).collect(),
            facets
                .iter()
                // (below 12 * MAX_SOURCE_TRIANGLES)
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
            corners,
            patches,
            corner_angle,
            shades,
            over,
            around,
            around_from,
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

    /// The facets around `point`.
    pub fn facets_at(&self, point: usize) -> impl Iterator<Item = usize> + '_ {
        let from = |i: usize| self.around_from.get(i).map_or(0, |&n| n as usize);
        let list = self.around.get(from(point)..from(point + 1));
        list.unwrap_or(&[]).iter().map(|&f| f as usize)
    }

    /// The corners of `facet`.
    fn corners_at(&self, facet: usize) -> [Vec3; 3] {
        let corners = self.facets.get(facet).copied().unwrap_or([0; 3]);
        corners.map(|i| self.points.get(i).copied().unwrap_or(Vec3::ZERO))
    }

    /// The point of the mesh that a walk from `facet` reaches by going to a nearer facet beside
    /// it as long as there is one, without crossing a sharp edge: the nearest point of the patch
    /// on this side, where [`Self::nearest`] can jump to the far side of a thin wall.
    #[must_use]
    pub fn settle(&self, facet: usize, p: Vec3) -> Nearest {
        let on = |f: usize| {
            let (point, part) = nearest_on(p, self.corners_at(f));
            ((point - p).length_squared(), point, part)
        };
        let mut facet = facet;
        let (mut far, mut point, mut part) = on(facet);
        for _ in 0..MAX_WALK {
            let mut best: Option<(f64, Vec3, Part, usize)> = None;
            let mut offer = |f: usize| {
                let (d, q, part) = on(f);
                let held = best.map_or(far * (1.0 - 1e-12), |(held, ..)| held);
                if d < held {
                    best = Some((d, q, part, f));
                }
            };
            match part {
                Part::Inside => {}
                Part::Side(i) => {
                    let over = self.over.get(facet).and_then(|o| o.get(i));
                    if let Some(&over) = over.filter(|&&f| f != NONE) {
                        offer(over as usize);
                    }
                }
                Part::Corner(i) => {
                    let corner = self.facets.get(facet).and_then(|f| f.get(i));
                    let patch = self.patches.get(facet);
                    for f in corner.into_iter().flat_map(|&c| self.facets_at(c)) {
                        if self.patches.get(f) == patch {
                            offer(f);
                        }
                    }
                }
            }
            let Some((d, q, reached, f)) = best else {
                break;
            };
            (far, point, part, facet) = (d, q, reached, f);
        }
        Nearest {
            point,
            facet,
            distance: far.sqrt(),
        }
    }
}

/// Where on a triangle a point is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Inside,
    /// On the side from this corner to the next.
    Side(usize),
    Corner(usize),
}

/// The point of a triangle nearest `p`, and where on it that is: the nearest point of the plane
/// where it is inside, and else the nearest of the three sides'.
fn nearest_on(p: Vec3, corners: [Vec3; 3]) -> (Vec3, Part) {
    let [a, b, c] = corners;
    let normal = (b - a).cross(c - a);
    let size = normal.length_squared();
    if size > 0.0 {
        let inside = |from: Vec3, to: Vec3| (to - from).cross(p - from).dot(normal);
        let (ab, bc, ca) = (inside(a, b), inside(b, c), inside(c, a));
        if ab > 0.0 && bc > 0.0 && ca > 0.0 {
            // the weights of the corners, from the areas across from them
            let sum = ab + bc + ca;
            let q = a * (bc / sum) + b * (ca / sum) + c * (ab / sum);
            return (q, Part::Inside);
        }
    }
    let mut best = (f64::INFINITY, a, Part::Corner(0));
    for (i, (from, to)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
        let along = to - from;
        let length = along.length_squared();
        let t = if length > 0.0 {
            (p - from).dot(along) / length
        } else {
            0.0
        };
        let (q, part) = if t <= 0.0 {
            (from, Part::Corner(i))
        } else if t >= 1.0 {
            (to, Part::Corner((i + 1) % 3))
        } else {
            (from + along * t, Part::Side(i))
        };
        let d = (q - p).length_squared();
        if d < best.0 {
            best = (d, q, part);
        }
    }
    (best.1, best.2)
}

/// Corners nearer each other than this part of the mesh's size are one point: a file's numbers are
/// often no finer (single precision keeps seven digits), and what is smaller is no hole or edge.
const ONE_PLACE: f64 = 1e-7;

/// The points made so far, found by where they are.
struct Places {
    /// How near two corners are one point.
    near: f64,
    /// The points in each cell of a grid of four times that.
    cells: BTreeMap<[i64; 3], Vec<usize>>,
    points: Vec<Vec3>,
}

impl Places {
    /// The first point near `p`, or `p` as a new one.
    fn at(&mut self, p: Vec3) -> usize {
        let cell = |x: f64| (x / (4.0 * self.near)).floor() as i64;
        let reach = |x: f64| cell(x - self.near)..=cell(x + self.near);
        let mut found: Option<usize> = None;
        for x in reach(p.x) {
            for y in reach(p.y) {
                for z in reach(p.z) {
                    let here = self.cells.get(&[x, y, z]).into_iter().flatten();
                    let near = here.copied().filter(|&i| {
                        let q = self.points.get(i).copied().unwrap_or(p);
                        (q - p).length() <= self.near
                    });
                    found = found.into_iter().chain(near).min();
                }
            }
        }
        found.unwrap_or_else(|| {
            let own = [p.x, p.y, p.z].map(cell);
            self.points.push(p);
            let id = self.points.len() - 1;
            self.cells.entry(own).or_default().push(id);
            id
        })
    }
}

/// The points and facets of `triangles` with the corners at one place made one point.
fn welded(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    ask: Ask<'_>,
) -> Result<(Vec<Vec3>, Vec<[usize; 3]>)> {
    let largest = positions
        .iter()
        .flatten()
        .filter(|x| x.is_finite())
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    let mut places = Places {
        // (every corner at the origin: no facet is left, whatever this is)
        near: (ONE_PLACE * largest).max(f64::MIN_POSITIVE),
        cells: BTreeMap::new(),
        points: Vec::new(),
    };
    // the point each position was found to be, so its place is looked up once
    let mut known: Vec<u32> = vec![NONE; positions.len()];
    let mut facets = Vec::new();
    for (i, corners) in triangles.iter().enumerate() {
        if i % ASK_EVERY == 0 {
            ask()?;
        }
        let mut facet = [0; 3];
        for (slot, &corner) in facet.iter_mut().zip(corners) {
            let (Some(p), Some(known)) = (
                positions.get(corner as usize),
                known.get_mut(corner as usize),
            ) else {
                return Err(bad("a triangle names a position the mesh does not have"));
            };
            if *known == NONE {
                if p.iter().any(|x| !x.is_finite()) {
                    return Err(bad("a position is not finite"));
                }
                // (adding 0 makes -0 and 0 one place; below 3 * MAX_SOURCE_TRIANGLES)
                let [x, y, z] = p.map(|x| x + 0.0);
                *known = places.at(Vec3::new(x, y, z)) as u32;
            }
            *slot = *known as usize;
        }
        let [a, b, c] = facet;
        if a != b && b != c && c != a {
            facets.push(facet);
        }
    }
    if facets.is_empty() {
        return Err(bad("every triangle of the mesh is degenerate"));
    }
    Ok((places.points, facets))
}

/// The side of a facet from its corner `side` to the next.
pub(super) fn ends_of(facets: &[[usize; 3]], facet: usize, side: usize) -> [usize; 2] {
    let corners = facets.get(facet).copied().unwrap_or([0; 3]);
    let corner = |i: usize| corners.get(i % 3).copied().unwrap_or(0);
    [corner(side), corner(side + 1)]
}

/// A side of a facet: the facet and the corner the side starts at.
pub(super) type Side = (u32, u8);

/// `facets` with a point of its own for each fan of facets joined by edges, and the points they
/// use, in the order they use them.
fn one_fan_each(
    points: &[Vec3],
    facets: Vec<[usize; 3]>,
    sides: &[[Option<Side>; 2]],
) -> (Vec<Vec3>, Vec<[usize; 3]>) {
    // Each corner of each facet starts as a point of its own; the two facets of an edge share
    // its ends.
    let mut group: Vec<u32> = (0..facets.len() as u32 * 3).collect();
    fn first(group: &mut [u32], mut i: u32) -> u32 {
        while let Some(&up) = group.get(i as usize) {
            if up == i {
                break;
            }
            let above = group.get(up as usize).copied().unwrap_or(up);
            if let Some(slot) = group.get_mut(i as usize) {
                *slot = above;
            }
            i = up;
        }
        i
    }
    for side in sides {
        if let [Some((f, i)), Some((g, j))] = *side {
            let corner = |facet: u32, at: u8| facet * 3 + u32::from(at % 3);
            // the one runs from the end the other runs to
            for (one, other) in [
                (corner(f, i), corner(g, j + 1)),
                (corner(f, i + 1), corner(g, j)),
            ] {
                let (one, other) = (first(&mut group, one), first(&mut group, other));
                if let Some(slot) = group.get_mut(one.max(other) as usize) {
                    *slot = one.min(other);
                }
            }
        }
    }
    let mut ids: Vec<u32> = vec![NONE; group.len()];
    let mut used = Vec::new();
    let mut out = facets;
    for (f, facet) in out.iter_mut().enumerate() {
        for (i, corner) in facet.iter_mut().enumerate() {
            let fan = first(&mut group, (3 * f + i) as u32);
            if let Some(id) = ids.get_mut(fan as usize) {
                if *id == NONE {
                    *id = used.len() as u32;
                    used.push(points.get(*corner).copied().unwrap_or(Vec3::ZERO));
                }
                *corner = *id as usize;
            }
        }
    }
    (used, out)
}

/// The edges of `facets` with the facets beside each, ordered by their ends.
fn edges_of(
    facets: &[[usize; 3]],
    sides: &[[Option<Side>; 2]],
    normals: &[Vec3],
    crease_angle: f64,
) -> Vec<SourceEdge> {
    let sharp_below = det::cos(crease_angle);
    let normal = |f: usize| normals.get(f).copied().unwrap_or(Vec3::ZERO);
    let mut edges: Vec<SourceEdge> = sides
        .iter()
        .filter_map(|pair| {
            let mut beside = pair.map(|side| side.map(|(f, _)| f as usize));
            let [from, to] = match *pair {
                [Some((f, i)), _] => ends_of(facets, f as usize, usize::from(i)),
                [None, Some((g, j))] => {
                    let [to, from] = ends_of(facets, g as usize, usize::from(j));
                    [from, to]
                }
                [None, None] => return None,
            };
            // (a fan's new point can order an edge's ends the other way)
            if from > to {
                beside.reverse();
            }
            let sharp = match beside {
                [Some(f), Some(g)] => {
                    let (n, m) = (normal(f), normal(g));
                    // a facet of no area has no direction to turn from
                    n != Vec3::ZERO && m != Vec3::ZERO && n.dot(m) < sharp_below
                }
                _ => true,
            };
            Some(SourceEdge {
                ends: [from.min(to), from.max(to)],
                facets: beside,
                sharp,
            })
        })
        .collect();
    edges.sort_unstable_by_key(|e| e.ends);
    edges
}

/// The mesh around an edge, to tell a crease from the noise of small facets.
struct Broad<'a> {
    points: &'a [Vec3],
    facets: &'a [[usize; 3]],
    normals: &'a [Vec3],
    around: &'a [u32],
    around_from: &'a [u32],
}

/// How far around an edge the mesh is looked at, in edges of the mesh's mean length.
const BROAD_REACH: f64 = 1.5;

/// The most facets looked at around an edge.
const BROAD_FACETS: usize = 256;

/// The share of the crease angle the mesh turns by over a crease, taken broadly.
const BROAD_SHARE: f64 = 0.7;

/// The least cosine between a facet beside an edge and those that count with it: over another
/// crease the mesh is another side of the part.
const BROAD_ALIKE: f64 = 0.5;

impl Broad<'_> {
    fn at(&self, p: usize) -> Vec3 {
        self.points.get(p).copied().unwrap_or(Vec3::ZERO)
    }

    fn around(&self, p: usize) -> impl Iterator<Item = usize> + '_ {
        let from = self.around_from.get(p).copied().unwrap_or(0) as usize;
        let to = self.around_from.get(p + 1).copied().unwrap_or(0) as usize;
        let list = self.around.get(from..to).unwrap_or(&[]);
        list.iter().map(|&f| f as usize)
    }

    /// Makes smooth again the sharp edges of `edges` over which the mesh turns only because its
    /// facets there are small for their points' noise: what is around, by its area, does not. The
    /// cosines of what it turns by at each edge, 1 at those that were smooth.
    fn keep_real(&self, edges: &mut [SourceEdge], crease_angle: f64) -> Vec<f64> {
        let length = |e: &SourceEdge| {
            let [a, b] = e.ends;
            (self.at(b) - self.at(a)).length()
        };
        let mean = edges.iter().map(length).sum::<f64>() / edges.len().max(1) as f64;
        let least = det::cos(BROAD_SHARE * crease_angle);
        edges
            .iter_mut()
            .map(|edge| match edge.facets {
                [Some(f), Some(g)] if edge.sharp => {
                    let [one, other] = self.sides(edge.ends, [f, g], BROAD_REACH * mean);
                    let turn = one.dot(other);
                    edge.sharp = turn < least;
                    turn
                }
                _ => 1.0,
            })
            .collect()
    }

    /// The way the mesh faces on the two sides of an edge, over what is within `reach` of it: the
    /// facets on the side of each of its own two, `pair`, that face about as that one does.
    fn sides(&self, ends: [usize; 2], pair: [usize; 2], reach: f64) -> [Vec3; 2] {
        let [a, b] = ends.map(|p| self.at(p));
        let middle = (a + b) * 0.5;
        let normal = |f: usize| self.normals.get(f).copied().unwrap_or(Vec3::ZERO);
        let centre = |f: usize| {
            let facet = self.facets.get(f).copied().unwrap_or([0; 3]);
            let [a, b, c] = facet.map(|p| self.at(p));
            (a + b + c) * (1.0 / 3.0)
        };
        let [own, other] = pair.map(normal);
        // from the second facet's side of the edge to the first's
        let mut across = unit(own + other).cross(b - a);
        if (centre(pair[0]) - centre(pair[1])).dot(across) < 0.0 {
            across = across * -1.0;
        }
        let mut sums = [Vec3::ZERO; 2];
        let mut met: BTreeSet<usize> = pair.into_iter().collect();
        let mut list = pair.to_vec();
        let mut next = 0;
        while let Some(&f) = list.get(next) {
            next += 1;
            let facet = self.facets.get(f).copied().unwrap_or([0; 3]);
            let [p, q, r] = facet.map(|p| self.at(p));
            let area = (q - p).cross(r - p);
            let first = (centre(f) - middle).dot(across) >= 0.0;
            let side = usize::from(if pair.contains(&f) {
                f != pair[0]
            } else {
                !first
            });
            let beside = if side == 0 { own } else { other };
            if let Some(sum) = sums.get_mut(side) {
                if normal(f).dot(beside) > BROAD_ALIKE {
                    *sum += area;
                }
            }
            for v in facet {
                if (self.at(v) - middle).length() > reach || list.len() >= BROAD_FACETS {
                    continue;
                }
                for g in self.around(v) {
                    if met.insert(g) {
                        list.push(g);
                    }
                }
            }
        }
        sums.map(unit)
    }
}

/// How many crease angles the mesh turns by at least where a crease that ends in the open is kept.
const LOOSE_TURN: f64 = 2.0;

/// Makes smooth, from their loose ends on, the creases that fade out on the mesh: patches cannot
/// follow one that ends in the middle of them without a pinch there. One that turns by much, as a
/// cut into the part does, is kept. `turns` has the cosines of the turns over the edges.
fn without_loose_ends(edges: &mut [SourceEdge], turns: &[f64], crease_angle: f64) {
    let least = det::cos((LOOSE_TURN * crease_angle).min(std::f64::consts::FRAC_PI_2));
    let mut at_point = BTreeMap::<usize, Vec<usize>>::new();
    for (i, edge) in edges.iter().enumerate().filter(|(_, e)| e.sharp) {
        for p in edge.ends {
            at_point.entry(p).or_default().push(i);
        }
    }
    let mut loose: Vec<usize> = at_point.keys().copied().collect();
    while let Some(p) = loose.pop() {
        let around = at_point.get(&p).into_iter().flatten().copied();
        let sharp = |&i: &usize| edges.get(i).is_some_and(|e| e.sharp);
        let mut here = around.filter(sharp);
        let (Some(only), None) = (here.next(), here.next()) else {
            continue;
        };
        if let Some(edge) = edges.get_mut(only) {
            let fades = turns.get(only).is_some_and(|&turn| turn > least);
            if fades && !edge.facets.contains(&None) {
                edge.sharp = false;
                loose.extend(edge.ends);
            }
        }
    }
}

/// The most a ring of creases turns at a point of it (radians).
const RING_TURN: f64 = 1.2;

/// Makes smooth the sharp edges that hang together in anything but a smooth ring.
fn rings_only(points: &[Vec3], edges: &mut [SourceEdge]) {
    let inside = |e: &SourceEdge| e.sharp && !e.facets.contains(&None);
    let sharp: Vec<SourceEdge> = edges.iter().filter(|e| inside(e)).cloned().collect();
    let corners = corners_of(points, &sharp, RING_TURN);
    let mut at_point = BTreeMap::<usize, Vec<usize>>::new();
    for (i, edge) in sharp.iter().enumerate() {
        for p in edge.ends {
            at_point.entry(p).or_default().push(i);
        }
    }
    // from each point no ring has, along all that hangs on it
    let mut gone = vec![false; sharp.len()];
    let mut list: Vec<usize> = (0..points.len())
        .filter(|&p| corners.get(p) == Some(&true))
        .collect();
    while let Some(p) = list.pop() {
        for &i in at_point.get(&p).into_iter().flatten() {
            if let (Some(gone @ false), Some(edge)) = (gone.get_mut(i), sharp.get(i)) {
                *gone = true;
                list.extend(edge.ends);
            }
        }
    }
    let mut gone = gone.into_iter();
    for edge in edges.iter_mut().filter(|e| inside(e)) {
        edge.sharp = gone.next() != Some(true);
    }
}

/// The longest run of creases taken for noise, as a share of the mesh's diagonal.
const SCRAP: f64 = 0.05;

/// Makes smooth the sharp edges that hang together in a short run with loose ends: a scan's noise
/// leaves such scraps, and a small feature's edges close around it.
///
/// Those shorter than `share` of the diagonal go, and those that close around something where they
/// are shorter than `closed`. Whether any went is returned.
fn without_scraps(points: &[Vec3], edges: &mut [SourceEdge], share: f64, closed: f64) -> bool {
    let at = |p: usize| points.get(p).copied().unwrap_or(Vec3::ZERO);
    let (mut low, mut high) = (at(0), at(0));
    for &p in points {
        low = Vec3::new(low.x.min(p.x), low.y.min(p.y), low.z.min(p.z));
        high = Vec3::new(high.x.max(p.x), high.y.max(p.y), high.z.max(p.z));
    }
    let longest = share * (high - low).length();
    let mut any = false;
    let inside = |e: &SourceEdge| e.sharp && !e.facets.contains(&None);
    let mut at_point = BTreeMap::<usize, Vec<usize>>::new();
    for (i, edge) in edges.iter().enumerate().filter(|(_, e)| inside(e)) {
        for p in edge.ends {
            at_point.entry(p).or_default().push(i);
        }
    }
    let mut met = vec![false; edges.len()];
    for start in 0..edges.len() {
        if met.get(start) != Some(&false) || !edges.get(start).is_some_and(inside) {
            continue;
        }
        let mut run = vec![start];
        let mut ends = BTreeSet::new();
        let (mut next, mut length) = (0, 0.0);
        if let Some(met) = met.get_mut(start) {
            *met = true;
        }
        while let Some(edge) = run.get(next).and_then(|&i| edges.get(i)) {
            next += 1;
            let [a, b] = edge.ends;
            length += (at(b) - at(a)).length();
            for p in edge.ends {
                ends.insert(p);
                for &i in at_point.get(&p).into_iter().flatten() {
                    if let Some(met @ false) = met.get_mut(i) {
                        *met = true;
                        run.push(i);
                    }
                }
            }
        }
        // (a run without a loop has one point more than edges)
        let loose = length < longest && ends.len() > run.len();
        if loose || length < closed {
            any = true;
            for i in run {
                if let Some(edge) = edges.get_mut(i) {
                    edge.sharp = false;
                }
            }
        }
    }
    any
}

/// Which points are corners.
fn corners_of(points: &[Vec3], edges: &[SourceEdge], corner_angle: f64) -> Vec<bool> {
    let at = |i: usize| points.get(i).copied().unwrap_or(Vec3::ZERO);
    // how many sharp edges meet at each point, and the directions of the first two
    let mut meeting: Vec<(u8, [Vec3; 2])> = vec![(0, [Vec3::ZERO; 2]); points.len()];
    for edge in edges.iter().filter(|e| e.sharp) {
        let [a, b] = edge.ends;
        for (from, to) in [(a, b), (b, a)] {
            if let Some((count, ways)) = meeting.get_mut(from) {
                if let Some(way) = ways.get_mut(usize::from(*count)) {
                    *way = unit(at(to) - at(from));
                }
                *count = count.saturating_add(1);
            }
        }
    }
    let straight = det::cos(corner_angle);
    meeting
        .into_iter()
        .map(|(count, [one, other])| match count {
            0 => false,
            2 => -one.dot(other) < straight,
            _ => true,
        })
        .collect()
}

/// The facet over each side of each facet, but none over a sharp one.
fn smooth_neighbours(facets: &[[usize; 3]], edges: &[SourceEdge]) -> Vec<[u32; 3]> {
    let mut over = vec![[NONE; 3]; facets.len()];
    for edge in edges.iter().filter(|e| !e.sharp) {
        let [from, to] = edge.ends;
        if let [Some(f), Some(g)] = edge.facets {
            for (facet, start, other) in [(f, from, g), (g, to, f)] {
                let corners = facets.get(facet).copied().unwrap_or([0; 3]);
                let side = corners.iter().position(|&c| c == start);
                let slot = side.and_then(|i| over.get_mut(facet)?.get_mut(i));
                if let Some(slot) = slot {
                    *slot = other as u32;
                }
            }
        }
    }
    over
}

/// Each facet's normal averaged over the facets around it, a few times over.
fn shades_of(points: &[Vec3], facets: &[[usize; 3]], over: &[[u32; 3]]) -> Vec<Vec3> {
    let at = |i: usize| points.get(i).copied().unwrap_or(Vec3::ZERO);
    let mut shades: Vec<Vec3> = facets
        .iter()
        .map(|&[a, b, c]| (at(b) - at(a)).cross(at(c) - at(a)))
        .collect();
    for _ in 0..3 {
        shades = over
            .iter()
            .zip(&shades)
            .map(|(beside, &own)| {
                let around = beside.iter().filter_map(|&g| shades.get(g as usize));
                around.fold(own, |sum, &n| sum + n)
            })
            .collect();
    }
    shades.into_iter().map(unit).collect()
}

/// Numbers the sets of facets joined by `over`, in the order of their first facets.
fn patches_of(over: &[[u32; 3]]) -> Vec<usize> {
    let mut patch = vec![usize::MAX; over.len()];
    let mut count = 0;
    let mut reached = Vec::new();
    for first in 0..over.len() {
        if patch.get(first) != Some(&usize::MAX) {
            continue;
        }
        reached.push(first);
        while let Some(f) = reached.pop() {
            match patch.get_mut(f) {
                Some(slot) if *slot == usize::MAX => *slot = count,
                _ => continue,
            }
            let beside = over.get(f).copied().unwrap_or([NONE; 3]);
            reached.extend(beside.iter().filter(|&&g| g != NONE).map(|&g| g as usize));
        }
        count += 1;
    }
    patch
}

/// The facets around each of `points` points, one list after the other, and where each starts.
fn facets_around(facets: &[[usize; 3]], points: usize) -> (Vec<u32>, Vec<u32>) {
    let mut from = vec![0_u32; points + 1];
    for &corner in facets.iter().flatten() {
        if let Some(n) = from.get_mut(corner + 1) {
            *n += 1;
        }
    }
    let mut sum = 0;
    for n in &mut from {
        sum += *n;
        *n = sum;
    }
    let mut next = from.clone();
    let mut around = vec![0_u32; facets.len() * 3];
    for (f, facet) in facets.iter().enumerate() {
        for &corner in facet {
            if let Some(slot) = next.get_mut(corner) {
                if let Some(place) = around.get_mut(*slot as usize) {
                    *place = f as u32;
                }
                *slot += 1;
            }
        }
    }
    (around, from)
}
