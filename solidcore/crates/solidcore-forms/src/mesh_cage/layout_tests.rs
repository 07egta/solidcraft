//! Cages laid out over shapes whose parts, holes, creases and corners are known, each checked
//! for all a layout promises.

use std::collections::{BTreeMap, BTreeSet};

use cad_geom::random_shapes::Rng;
use solidcore_kernel::eval::vec::VecExt;
use solidcore_kernel::math::det;
use solidcore_kernel::Vec3;

use super::super::fit;
use super::*;

/// A mesh and what is known of it by hand.
struct Shape {
    name: &'static str,
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    /// Each part's Euler characteristic and number of boundary loops, sorted.
    parts: Vec<(i64, usize)>,
    /// The length of the creases inside the surface and of its boundaries, and how much less a
    /// cage's straight edges along them may add up to, as a part of it.
    creases: f64,
    boundaries: f64,
    chords: f64,
    /// How many corners there are.
    corners: usize,
    /// Whether the features need more faces than are asked.
    crowded: bool,
}

/// The crease angle of all the shapes: 40 degrees.
const CREASE: f64 = 0.7;

fn go() -> Result<()> {
    Ok(())
}

impl Shape {
    fn smooth(name: &'static str, mesh: (Vec<[f64; 3]>, Vec<[u32; 3]>), euler: i64) -> Self {
        Self {
            name,
            positions: mesh.0,
            triangles: mesh.1,
            parts: vec![(euler, 0)],
            creases: 0.0,
            boundaries: 0.0,
            chords: 0.0,
            corners: 0,
            crowded: false,
        }
    }

    fn source(&self) -> SourceMesh {
        SourceMesh::new(&self.positions, &self.triangles, CREASE, &go).unwrap()
    }
}

/// An icosahedron with each facet split in four `levels` times, on the unit sphere.
fn icosphere(levels: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let t = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let mut points: Vec<Vec3> = [
        (-1.0, t, 0.0),
        (1.0, t, 0.0),
        (-1.0, -t, 0.0),
        (1.0, -t, 0.0),
        (0.0, -1.0, t),
        (0.0, 1.0, t),
        (0.0, -1.0, -t),
        (0.0, 1.0, -t),
        (t, 0.0, -1.0),
        (t, 0.0, 1.0),
        (-t, 0.0, -1.0),
        (-t, 0.0, 1.0),
    ]
    .map(|(x, y, z)| Vec3::new(x, y, z).normalized().unwrap())
    .to_vec();
    let mut facets: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..levels {
        let mut middles: BTreeMap<[u32; 2], u32> = BTreeMap::new();
        let mut next = Vec::new();
        for [a, b, c] in facets {
            let mut middle = |a: u32, b: u32| {
                *middles.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                    let p = points[a as usize] + points[b as usize];
                    points.push(p.normalized().unwrap());
                    points.len() as u32 - 1
                })
            };
            let (ab, bc, ca) = (middle(a, b), middle(b, c), middle(c, a));
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        facets = next;
    }
    (points.iter().map(|p| p.to_array()).collect(), facets)
}

/// A grid of `across` by `along` quads, each split along one diagonal, closed on itself in
/// either way or not, its points at `at`.
fn grid(
    [across, along]: [usize; 2],
    [around, through]: [bool; 2],
    at: impl Fn(usize, usize) -> [f64; 3],
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let columns = if around { across } else { across + 1 };
    let rows = if through { along } else { along + 1 };
    let mut points = Vec::new();
    for j in 0..rows {
        points.extend((0..columns).map(|i| at(i, j)));
    }
    let id = |i: usize, j: usize| ((j % rows) * columns + i % columns) as u32;
    let mut facets = Vec::new();
    for j in 0..along {
        for i in 0..across {
            let quad = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            // the diagonals turn from quad to quad
            facets.extend(if (i * 7 + j * 3) % 5 < 2 {
                [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
            } else {
                [[quad[0], quad[1], quad[3]], [quad[1], quad[2], quad[3]]]
            });
        }
    }
    (points, facets)
}

fn turn(i: usize, n: usize) -> (f64, f64) {
    let angle = std::f64::consts::TAU * i as f64 / n as f64;
    (det::cos(angle), det::sin(angle))
}

/// A unit sphere of `across` meridians and `along` bands, a fan of triangles at each pole.
fn meridian_sphere(across: usize, along: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let (mut points, mut facets) = grid([across, along - 2], [true, false], |i, j| {
        let (x, y) = turn(i, across);
        let down = std::f64::consts::PI * (j + 1) as f64 / along as f64;
        let r = det::sin(down);
        // rows run from the south up, so the quads face out
        [r * x, r * y, -det::cos(down)]
    });
    let top = points.len() as u32;
    points.extend([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]);
    let last = ((along - 2) * across) as u32;
    let n = across as u32;
    for i in 0..n {
        facets.push([top, (i + 1) % n, i]);
        facets.push([top + 1, last + i, last + (i + 1) % n]);
    }
    (points, facets)
}

fn torus(across: usize, along: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    grid([across, along], [true, true], |i, j| {
        let ((x, y), (u, v)) = (turn(i, across), turn(j, along));
        let r = 3.0 + u;
        [r * x, r * y, v]
    })
}

/// The surface of the unit cells `solid` says are filled, among those from 0 to `size`, each
/// square split `fine` ways each way, stretched by `scale`.
fn cells(
    size: [i32; 3],
    fine: usize,
    scale: [f64; 3],
    solid: impl Fn(i32, i32, i32) -> bool,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let inside = |p: [i32; 3]| {
        p.iter().zip(size).all(|(&x, n)| (0..n).contains(&x)) && solid(p[0], p[1], p[2])
    };
    let mut ids: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut points = Vec::new();
    let mut facets = Vec::new();
    let k = fine as i64;
    for x in 0..size[0] {
        for y in 0..size[1] {
            for z in 0..size[2] {
                for axis in 0..3 {
                    for up in [false, true] {
                        let here = [x, y, z];
                        let mut over = here;
                        over[axis] += if up { 1 } else { -1 };
                        if !inside(here) || inside(over) {
                            continue;
                        }
                        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                        let mut corner = |i: i64, j: i64| {
                            let mut p = here.map(|c| i64::from(c) * k);
                            p[axis] += if up { k } else { 0 };
                            p[u] += i;
                            p[v] += j;
                            *ids.entry(p).or_insert_with(|| {
                                points.push([0, 1, 2].map(|a| p[a] as f64 / k as f64 * scale[a]));
                                points.len() as u32 - 1
                            })
                        };
                        for i in 0..k {
                            for j in 0..k {
                                let mut quad = [
                                    corner(i, j),
                                    corner(i + 1, j),
                                    corner(i + 1, j + 1),
                                    corner(i, j + 1),
                                ];
                                if !up {
                                    quad.reverse();
                                }
                                let [a, b, c, d] = quad;
                                facets.extend(if (i + 2 * j) % 3 == 0 {
                                    [[a, b, c], [a, c, d]]
                                } else {
                                    [[a, b, d], [b, c, d]]
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    (points, facets)
}

/// Each point moved to the mean of those around it, `rounds` times.
fn rounded(
    (mut points, facets): (Vec<[f64; 3]>, Vec<[u32; 3]>),
    rounds: usize,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let mut around = vec![BTreeSet::new(); points.len()];
    for f in &facets {
        for i in 0..3 {
            around[f[i] as usize].extend([f[(i + 1) % 3] as usize, f[(i + 2) % 3] as usize]);
        }
    }
    for _ in 0..rounds {
        points = around
            .iter()
            .map(|ring| {
                [0, 1, 2]
                    .map(|a| ring.iter().map(|&q| points[q][a]).sum::<f64>() / ring.len() as f64)
            })
            .collect();
    }
    (points, facets)
}

/// A cylinder of radius 1 and height `height`: `rows` rows of quads on its side; its ends fans
/// of slivers with no point but the middle one.
fn cylinder(around: usize, rows: usize, height: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let (mut points, mut facets) = grid([around, rows], [true, false], |i, j| {
        let (x, y) = turn(i, around);
        [x, y, height * j as f64 / rows as f64]
    });
    let first = points.len() as u32;
    points.extend([[0.0, 0.0, 0.0], [0.0, 0.0, height]]);
    let (n, last) = (around as u32, (rows * around) as u32);
    for i in 0..n {
        facets.push([first, (i + 1) % n, i]);
        facets.push([first + 1, last + i, last + (i + 1) % n]);
    }
    (points, facets)
}

/// A sphere with bumps that `seed` draws.
fn bumpy(seed: u64, levels: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let mut rng = Rng::new(seed);
    let mut draw = || (rng.next_u64() >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0;
    let waves: Vec<(Vec3, f64, f64)> = (0..6)
        .map(|_| {
            let way = Vec3::new(draw(), draw(), draw()) * 4.0;
            (way, draw() * 3.0, 0.09 * draw())
        })
        .collect();
    let (points, facets) = icosphere(levels);
    let points = points
        .iter()
        .map(|&[x, y, z]| {
            let p = Vec3::new(x, y, z);
            let bump: f64 = waves
                .iter()
                .map(|&(way, phase, high)| high * det::sin(way.dot(p) + phase))
                .sum();
            (p * (1.0 + bump)).to_array()
        })
        .collect();
    (points, facets)
}

/// Two meshes as one, the second moved by `by`.
fn both(
    (mut points, mut facets): (Vec<[f64; 3]>, Vec<[u32; 3]>),
    (more, others): (Vec<[f64; 3]>, Vec<[u32; 3]>),
    by: [f64; 3],
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let first = points.len() as u32;
    points.extend(
        more.iter()
            .map(|p| [p[0] + by[0], p[1] + by[1], p[2] + by[2]]),
    );
    facets.extend(others.iter().map(|f| f.map(|i| i + first)));
    (points, facets)
}

const ALL: fn(i32, i32, i32) -> bool = |_, _, _| true;

/// All the shapes.
fn shapes() -> Vec<Shape> {
    let tau = std::f64::consts::TAU;
    let two = |name, mesh| Shape {
        parts: vec![(2, 0), (2, 0)],
        ..Shape::smooth(name, mesh, 2)
    };
    // a block's 12 edges, four of each length, and its 8 corners
    let block = |name, size: [f64; 3], fine: usize, cuts: [i32; 3]| {
        let scale = [0, 1, 2].map(|a| size[a] / f64::from(cuts[a]));
        Shape {
            creases: 4.0 * (size[0] + size[1] + size[2]),
            corners: 8,
            ..Shape::smooth(name, cells(cuts, fine, scale, ALL), 2)
        }
    };
    // a plate of 9 x 5 x 1 cells with holes of one cell: the plate's edges, and at each hole
    // four edges of one cell above, below and through
    let holed = |x: i32, y: i32, _: i32| !(y == 2 && [2, 6].contains(&x));
    let many = |x: i32, y: i32, _: i32| !(x % 2 == 1 && y % 2 == 1);
    // an L of 4 x 4 x 2 cells less a quarter: its outline of 16 above and below, and 6 edges up
    let bent = |x: i32, y: i32, _: i32| x < 2 || y < 2;
    let (sheet, sheet_facets) = grid([60, 40], [false, false], |i, j| {
        let (x, y) = (i as f64 / 10.0, j as f64 / 10.0);
        [x, y, 0.4 * det::sin(1.3 * x) * det::cos(1.7 * y)]
    });
    let mut open = meridian_sphere(48, 24);
    // the upper half: the bands from the middle up, and the fan at the top
    open.1
        .retain(|f| f.iter().all(|&i| open.0[i as usize][2] > -1e-9));
    vec![
        Shape::smooth("icosphere", icosphere(4), 2),
        Shape::smooth("meridian sphere", meridian_sphere(96, 48), 2),
        Shape::smooth("torus", torus(120, 40), 0),
        block("cube", [1.0; 3], 24, [1; 3]),
        block("block", [10.0, 7.3, 4.1], 2, [20, 15, 8]),
        block("thin plate", [10.0, 10.0, 0.05], 1, [60, 60, 1]),
        Shape {
            creases: 2.0 * tau,
            // each edge turns an eighth of a round at most: its chord is less by
            // 1 - sin(pi / 8) / (pi / 8)
            chords: 0.0256,
            ..Shape::smooth("cylinder", cylinder(96, 30, 2.0), 2)
        },
        Shape {
            creases: 2.0 * tau,
            chords: 0.0256,
            ..Shape::smooth("cylinder of slivers", cylinder(400, 1, 6.0), 2)
        },
        Shape {
            parts: vec![(1, 1)],
            boundaries: tau,
            chords: 0.0256,
            ..Shape::smooth("hemisphere", open, 1)
        },
        Shape {
            parts: vec![(1, 1)],
            // measured along its own edges
            boundaries: border(&sheet, &sheet_facets),
            chords: 0.05,
            corners: 4,
            ..Shape::smooth("wavy sheet", (sheet, sheet_facets), 1)
        },
        two(
            "two spheres",
            both(icosphere(3), icosphere(3), [4.0, 0.0, 0.0]),
        ),
        // the second's south pole is the first's north pole
        two(
            "touching spheres",
            both(
                meridian_sphere(40, 20),
                meridian_sphere(40, 20),
                [0.0, 0.0, 2.0],
            ),
        ),
        Shape {
            // 28 around the plate above and below, 4 up; at each hole 4 above, 4 below, 4 up
            creases: 2.0 * 28.0 + 4.0 + 2.0 * 12.0,
            corners: 8 + 2 * 8,
            ..Shape::smooth(
                "plate with two holes",
                cells([9, 5, 1], 5, [1.0; 3], holed),
                -2,
            )
        },
        Shape {
            creases: 2.0 * 32.0 + 4.0 + 12.0 * 12.0,
            corners: 8 + 12 * 8,
            crowded: true,
            ..Shape::smooth(
                "plate with twelve holes",
                cells([9, 7, 1], 4, [1.0; 3], many),
                -22,
            )
        },
        Shape::smooth(
            "rounded plate of genus 2",
            rounded(cells([9, 5, 2], 6, [1.0; 3], holed), 40),
            -2,
        ),
        Shape {
            creases: 2.0 * 16.0 + 6.0 * 2.0,
            corners: 12,
            ..Shape::smooth("L-shaped block", cells([4, 4, 2], 6, [1.0; 3], bent), 2)
        },
        Shape::smooth("sphere of slivers", meridian_sphere(400, 12), 2),
        Shape::smooth("bumpy 1", bumpy(1, 5), 2),
        Shape::smooth("bumpy 2", bumpy(2, 5), 2),
        Shape::smooth("bumpy 3", bumpy(3, 4), 2),
    ]
}

/// The length of the sides that only one triangle has.
fn border(points: &[[f64; 3]], facets: &[[u32; 3]]) -> f64 {
    let mut sides: BTreeMap<[u32; 2], usize> = BTreeMap::new();
    for &[a, b, c] in facets {
        for (p, q) in [(a, b), (b, c), (c, a)] {
            *sides.entry([p.min(q), p.max(q)]).or_default() += 1;
        }
    }
    let at = |i: u32| Vec3::from(points[i as usize]);
    let open = sides.iter().filter(|(_, &n)| n == 1);
    open.map(|(&[a, b], _)| at(a).dist(at(b))).sum()
}

/// What was measured of a cage, and everything found wrong with it.
#[derive(Default)]
struct Findings {
    wrong: Vec<String>,
    faces: usize,
    /// How many points inside the surface and off its creases have each number of faces.
    valences: BTreeMap<usize, usize>,
    /// The narrowest and the widest corner of a face, degrees.
    corners: [f64; 2],
    /// The mean over all corners of how far each is from a right angle, degrees.
    skew: f64,
}

/// Checks `cage`, laid out over `source` for `asked` faces, for all a layout promises.
fn checked(shape: &Shape, source: &SourceMesh, cage: &ControlCage, asked: usize) -> Findings {
    let mut found = Findings {
        faces: cage.faces.len(),
        corners: [180.0, 0.0],
        ..Findings::default()
    };
    let mut wrong = Vec::new();
    let point = |p: usize| cage.points[p];
    let (count, faces_asked) = (cage.faces.len(), asked);

    // 1. a cage the subdivision takes, all quads
    if cage.faces.iter().any(|f| f.len() != 4) {
        wrong.push("a face is no quad".to_owned());
    }
    if cage
        .faces
        .iter()
        .any(|f| f.iter().collect::<BTreeSet<_>>().len() != f.len())
    {
        wrong.push("a face has a point twice".to_owned());
    }
    if count > MAX_CAGE_FACES {
        wrong.push(format!("{count} faces are more than there may be"));
    }
    match cage.links().and_then(|links| cage.step(&links)) {
        Ok(_) => {}
        Err(e) => wrong.push(format!("the subdivision refuses it: {e}")),
    }

    // 2. the same parts, holes and boundaries
    let mut sides: BTreeMap<[usize; 2], Vec<(usize, bool)>> = BTreeMap::new();
    let mut around: Vec<Vec<usize>> = vec![Vec::new(); cage.points.len()];
    for (f, face) in cage.faces.iter().enumerate() {
        for (i, &a) in face.iter().enumerate() {
            let b = face[(i + 1) % face.len()];
            sides
                .entry([a.min(b), a.max(b)])
                .or_default()
                .push((f, a < b));
            around[a].push(f);
        }
    }
    if sides
        .values()
        .any(|s| s.len() > 2 || (s.len() == 2 && s[0].1 == s[1].1))
    {
        wrong.push("an edge has three faces or two that run the same way along it".to_owned());
    }
    let mut part: Vec<usize> = (0..cage.points.len()).collect();
    let mut border: Vec<usize> = part.clone();
    fn root(of: &[usize], mut p: usize) -> usize {
        while of[p] != p {
            p = of[p];
        }
        p
    }
    for (&[a, b], faces) in &sides {
        let (a_root, b_root) = (root(&part, a), root(&part, b));
        part[a_root.max(b_root)] = a_root.min(b_root);
        if faces.len() == 1 {
            let (a_root, b_root) = (root(&border, a), root(&border, b));
            border[a_root.max(b_root)] = a_root.min(b_root);
        }
    }
    let on_border: BTreeSet<usize> = sides
        .iter()
        .filter(|(_, faces)| faces.len() == 1)
        .flat_map(|(ends, _)| *ends)
        .collect();
    let mut shapes: BTreeMap<usize, (i64, usize)> = BTreeMap::new();
    for p in 0..cage.points.len() {
        shapes.entry(root(&part, p)).or_default().0 += 1;
        if on_border.contains(&p) && root(&border, p) == p {
            shapes.entry(root(&part, p)).or_default().1 += 1;
        }
    }
    for &[a, _] in sides.keys() {
        shapes.entry(root(&part, a)).or_default().0 -= 1;
    }
    for face in &cage.faces {
        shapes.entry(root(&part, face[0])).or_default().0 += 1;
    }
    let mut parts: Vec<_> = shapes.into_values().collect();
    parts.sort_unstable();
    if parts != shape.parts {
        wrong.push(format!("its parts are {parts:?}, not {:?}", shape.parts));
    }

    // 3. the creases and boundaries along sharp edges, the corners in place
    let creases: Vec<[usize; 2]> = cage.edges.keys().copied().collect();
    if cage.edges.values().any(|&s| s != 10.0) || creases.iter().any(|e| sides[e].len() != 2) {
        wrong.push("a crease is not sharp for good, or lies on a boundary".to_owned());
    }
    let length =
        |edges: &[[usize; 2]]| -> f64 { edges.iter().map(|&[a, b]| point(a).dist(point(b))).sum() };
    let open: Vec<[usize; 2]> = sides
        .iter()
        .filter(|(_, faces)| faces.len() == 1)
        .map(|(&ends, _)| ends)
        .collect();
    for (what, edges, asked) in [
        ("creases", &creases, shape.creases),
        ("boundaries", &open, shape.boundaries),
    ] {
        let long = length(edges);
        // (few faces leave a round edge four sides: a chord of a quarter is less by a tenth)
        let chords = if faces_asked < 100 && shape.chords > 0.0 {
            0.1
        } else {
            shape.chords
        };
        if long > asked * (1.0 + 1e-9) || long < asked * (1.0 - chords - 1e-3) {
            wrong.push(format!("its {what} are {long} long, not {asked}"));
        }
    }
    let sharp: Vec<[Vec3; 2]> = source
        .edges
        .iter()
        .filter(|e| e.sharp)
        .map(|e| e.ends.map(|p| source.points[p]))
        .collect();
    let off_sharp = |p: Vec3| {
        let far = sharp.iter().map(|&[a, b]| {
            let t = ((p - a).dot(b - a) / (b - a).len2()).clamp(0.0, 1.0);
            p.dist(a + (b - a) * t)
        });
        far.fold(f64::INFINITY, f64::min)
    };
    let on_sharp: BTreeSet<usize> = creases.iter().chain(&open).flatten().copied().collect();
    if on_sharp
        .iter()
        .any(|&p| off_sharp(point(p)) > 1e-9 * source.diagonal)
    {
        wrong.push("a sharp edge ends off the mesh's".to_owned());
    }
    let corners: Vec<Vec3> = (0..source.points.len())
        .filter(|&p| source.corners[p])
        .map(|p| source.points[p])
        .collect();
    if corners.len() != shape.corners {
        wrong.push(format!("the mesh has {} corners", corners.len()));
    }
    let kept = |c: &&Vec3| cage.points.contains(c);
    if !corners.iter().all(|c| kept(&c)) {
        wrong.push("a corner is not a point of the cage".to_owned());
    }

    // 4. on the mesh, and about as many faces as asked
    let off = cage.points.iter().filter(|&&p| {
        let near = source.nearest(p, f64::INFINITY).unwrap();
        near.distance > 1e-9 * source.diagonal
    });
    if off.count() > 0 {
        wrong.push("a point is off the mesh".to_owned());
    }
    // (where that many quads would fold, more are tried: seldom more than one step of 1.6)
    if count * 2 < asked || (2 * count > asked * 5 && !shape.crowded) {
        wrong.push(format!("{count} faces are not about {asked}"));
    }

    // 5. shapes: no point with two faces, faces that face as the mesh does, near square
    let mut irregular = 0;
    let mut inside = 0;
    for (p, faces) in around.iter().enumerate() {
        if faces.is_empty() || faces.len() > 64 {
            wrong.push(format!("a point has {} faces", faces.len()));
        }
        if !on_sharp.contains(&p) {
            *found.valences.entry(faces.len()).or_default() += 1;
            inside += 1;
            irregular += usize::from(faces.len() != 4);
            if faces.len() < 3 {
                wrong.push(format!("a point inside has {} faces", faces.len()));
            }
        }
    }
    if irregular * 5 > inside * 2 + 80 {
        wrong.push(format!("{irregular} of {inside} points are irregular"));
    }
    let mut skews = 0.0;
    let mut folded = 0;
    for face in &cage.faces {
        let p = [0, 1, 2, 3].map(|i| point(face[i]));
        let normal = (p[2] - p[0]).cross(p[3] - p[1]);
        let centre = (p[0] + p[1] + p[2] + p[3]) * 0.25;
        let near = source.nearest(centre, f64::INFINITY).unwrap();
        let faces = normal.normalized().unwrap_or(Vec3::ZERO);
        folded += usize::from(faces.dot(source.normals[near.facet]) <= 0.2);
        for i in 0..4 {
            let (before, here, after) = (p[(i + 3) % 4], p[i], p[(i + 1) % 4]);
            let angle = pair::angle_at(here, after, before, normal).to_degrees();
            found.corners[0] = found.corners[0].min(angle);
            found.corners[1] = found.corners[1].max(angle);
            skews += (angle - 90.0).abs();
        }
    }
    found.skew = skews / (4 * count.max(1)) as f64;
    if folded > 0 {
        wrong.push(format!("{folded} faces do not face as the mesh does"));
    }
    if found.corners[1] >= 175.0 || found.corners[0] <= 5.0 {
        wrong.push(format!("a corner of a face is flat: {:?}", found.corners));
    }
    found.wrong = wrong;
    found
}

/// Lays `shape` out for each of `counts` and checks what comes back.
fn all_right(name: &str, counts: &[usize]) {
    let shape = shapes().into_iter().find(|s| s.name == name).unwrap();
    let source = shape.source();
    for &asked in counts {
        let cage = lay_out(&source, asked, &go).unwrap();
        let found = checked(&shape, &source, &cage, asked);
        assert_eq!(
            found.wrong,
            Vec::<String>::new(),
            "{name} for {asked} faces"
        );
    }
}

#[test]
fn spheres_are_laid_out() {
    all_right("icosphere", &[6, 24, 100, 400, 1000]);
    all_right("meridian sphere", &[6, 24, 100, 400, 1000]);
    all_right("sphere of slivers", &[6, 24, 100, 400, 1000]);
}

#[test]
fn a_torus_is_laid_out() {
    all_right("torus", &[100, 400, 1000]);
}

#[test]
fn blocks_keep_their_edges_and_corners() {
    all_right("cube", &[6, 24, 100, 400, 1000]);
    all_right("block", &[24, 100, 400, 1000]);
    all_right("L-shaped block", &[24, 100, 400, 1000]);
    all_right("thin plate", &[24, 100, 400, 1000]);
}

#[test]
fn cylinders_keep_their_round_edges() {
    all_right("cylinder", &[24, 100, 400, 1000]);
    all_right("cylinder of slivers", &[100, 400, 1000]);
}

#[test]
fn open_meshes_keep_their_boundaries() {
    all_right("hemisphere", &[24, 100, 400]);
    all_right("wavy sheet", &[24, 100, 400, 1000]);
}

#[test]
fn each_part_is_laid_out() {
    all_right("two spheres", &[24, 100, 400]);
    all_right("touching spheres", &[24, 100, 400]);
}

#[test]
fn holes_through_a_mesh_stay() {
    all_right("plate with two holes", &[100, 400, 1000]);
    all_right("plate with twelve holes", &[400, 1000]);
    all_right("rounded plate of genus 2", &[100, 400, 1000]);
}

#[test]
fn bumpy_shapes_are_laid_out() {
    for name in ["bumpy 1", "bumpy 2", "bumpy 3"] {
        all_right(name, &[24, 100, 400, 1000]);
    }
}

/// The corners of each face as places, each face from its smallest, the faces sorted.
fn faces_by_place(points: &[Vec3], faces: &[Vec<usize>]) -> Vec<Vec<[u64; 3]>> {
    let mut faces: Vec<Vec<[u64; 3]>> = faces
        .iter()
        .map(|face| {
            let mut face: Vec<_> = face
                .iter()
                .map(|&p| points[p].to_array().map(f64::to_bits))
                .collect();
            let first = (0..face.len()).min_by_key(|&i| face[i]).unwrap();
            face.rotate_left(first);
            face
        })
        .collect();
    faces.sort();
    faces
}

#[test]
fn a_quad_model_cut_into_triangles_comes_back_as_its_quads() {
    // the quads of a torus of 24 by 10, and of a cube's surface of 4 by 4 a side, rounded: each
    // cut along one diagonal or the other
    let ring = |i: usize, j: usize| {
        let ((x, y), (u, v)) = (turn(i, 24), turn(j, 10));
        [(3.0 + u) * x, (3.0 + u) * y, v]
    };
    let torus = grid([24, 10], [true, true], ring);
    let ball = rounded(cells([4, 4, 4], 1, [1.0; 3], ALL), 3);
    for (points, facets) in [torus, ball] {
        // the generators put the two halves of each quad one after the other
        let quads: Vec<Vec<usize>> = facets
            .chunks(2)
            .map(|pair| {
                let [one, other] = [pair[0], pair[1]];
                let own = one.iter().position(|p| !other.contains(p)).unwrap();
                let far = other.iter().find(|p| !one.contains(p)).unwrap();
                let at = |i: usize| one[(own + i) % 3] as usize;
                vec![at(0), at(1), *far as usize, at(2)]
            })
            .collect();
        let source = SourceMesh::new(&points, &facets, CREASE, &go).unwrap();
        for asked in [quads.len(), 2 * quads.len()] {
            let cage = lay_out(&source, asked, &go).unwrap();
            let own: Vec<Vec3> = points.iter().map(|&p| Vec3::from(p)).collect();
            assert_eq!(
                faces_by_place(&cage.points, &cage.faces),
                faces_by_place(&own, &quads)
            );
        }
    }
}

/// A cage of closed parts whose faces are all quads: twice as many edges as faces, so each part
/// has two more points than faces.
fn is_closed_ball(cage: &ControlCage) {
    let faces = cage.faces.iter().map(|f| f.iter().copied());
    assert_eq!(check::shapes(cage.points.len(), faces), Some(vec![(2, 0)]));
    assert!(cage.faces.iter().all(|f| f.len() == 4));
    assert_eq!(cage.points.len(), cage.faces.len() + 2);
    cage.step(&cage.links().unwrap()).unwrap();
}

#[test]
fn the_smallest_meshes_are_laid_out() {
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let solid = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    // Smooth, two pairs would share all four corners, which no cage may have; sharp, no pair
    // may cross an edge. Each facet cut in three is the fewest quads that keep the corners.
    for crease in [CREASE, std::f64::consts::PI] {
        let source = SourceMesh::new(&corners, &solid, crease, &go).unwrap();
        for asked in [6, 24, 100] {
            let cage = lay_out(&source, asked, &go).unwrap();
            is_closed_ball(&cage);
            assert!(
                (6..=250).contains(&cage.faces.len()),
                "{} for {asked}",
                cage.faces.len()
            );
            if crease == CREASE {
                // the edges: three of 1 and three of the square root of 2
                let long: f64 = cage
                    .edges
                    .keys()
                    .map(|&[a, b]| cage.points[a].dist(cage.points[b]))
                    .sum();
                assert!((long - 3.0 - 3.0 * 2.0_f64.sqrt()).abs() < 1e-9);
                assert!(corners
                    .iter()
                    .all(|&c| cage.points.contains(&Vec3::from(c))));
            }
        }
    }
    // one facet, and the same listed from both sides: one sheet
    for facets in [&[[0, 1, 2]][..], &[[0, 1, 2], [0, 2, 1]]] {
        let source = SourceMesh::new(&corners, facets, CREASE, &go).unwrap();
        let cage = lay_out(&source, 6, &go).unwrap();
        let faces = cage.faces.iter().map(|f| f.iter().copied());
        assert_eq!(check::shapes(cage.points.len(), faces), Some(vec![(1, 1)]));
        // a boundary is sharp as it is, but its corners are to be said
        assert!(cage.edges.is_empty());
        assert_eq!(cage.vertices.len(), 3);
    }
}

#[test]
fn fans_that_touch_at_a_point_get_a_point_each() {
    let (points, facets) = both(
        meridian_sphere(12, 6),
        meridian_sphere(12, 6),
        [0.0, 0.0, 2.0],
    );
    let source = SourceMesh::new(&points, &facets, CREASE, &go).unwrap();
    // two spheres of 12 points on each of 5 rings and 2 poles
    assert_eq!(source.points.len(), 2 * (12 * 5 + 2));
    let shared = source
        .points
        .iter()
        .filter(|p| p.dist(Vec3::new(0.0, 0.0, 1.0)) == 0.0);
    assert_eq!(shared.count(), 2);
}

#[test]
fn a_layout_is_the_same_each_time_and_can_be_stopped() {
    let shape = bumpy(1, 4);
    let source = SourceMesh::new(&shape.0, &shape.1, CREASE, &go).unwrap();
    let once = lay_out(&source, 200, &go).unwrap();
    assert_eq!(once, lay_out(&source, 200, &go).unwrap());
    let asked = std::cell::Cell::new(0);
    let stop = || {
        asked.set(asked.get() + 1);
        if asked.get() > 10 {
            Err(SolidError::cancelled("test"))
        } else {
            Ok(())
        }
    };
    assert!(lay_out(&source, 200, &stop).is_err());
    assert_eq!(asked.get(), 11);
}

/// The cages [`divided`] makes over `source` of about `target` large quads, `times` of them, with how often
/// those were divided.
fn large(source: &SourceMesh, target: usize, times: usize) -> Vec<(ControlCage, usize)> {
    let mut made = Vec::new();
    let mut take = |cage, steps| {
        made.push((cage, steps));
        Ok(made.len() == times)
    };
    divided(source, target, 200, &mut take, &go).unwrap();
    made
}

/// The cages over a ball are of the same few large quads, each divided in four a time, and a ball
/// as it is.
#[test]
fn a_smooth_shape_is_a_few_large_quads_divided_evenly() {
    let (points, facets) = bumpy(1, 4);
    let source = SourceMesh::new(&points, &facets, CREASE, &go).unwrap();
    let made = large(&source, 40, 2);
    let [(first, steps), (second, more)] = made.as_slice() else {
        panic!("{} cages", made.len());
    };
    assert_eq!(*more, steps + 1);
    assert_eq!(second.faces.len(), 4 * first.faces.len());
    let whole = first.faces.len() / 4_usize.pow(*steps as u32);
    assert!((6..=48).contains(&whole), "{whole} large quads");
    is_closed_ball(first);
    is_closed_ball(second);
    let sheets = fit::sheets(second, *more, &go).unwrap();
    assert_eq!(sheets.len(), whole);
}

/// The surface of a box of cells of 1, `n` of them each way, a quad a cell, cut in triangles;
/// each point moved by `place`.
fn box_of(n: i32, place: impl Fn([f64; 3]) -> [f64; 3]) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let mut ids = BTreeMap::new();
    let (mut points, mut facets) = (Vec::new(), Vec::new());
    for (axis, side) in (0..3).flat_map(|axis| [(axis, 0), (axis, n)]) {
        for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
            let mut quad = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].map(|(i, j)| {
                let mut at = [side; 3];
                at[(axis + 1) % 3] = i;
                at[(axis + 2) % 3] = j;
                *ids.entry(at).or_insert_with(|| {
                    points.push(place(at.map(f64::from)));
                    points.len() as u32 - 1
                })
            });
            if side == 0 {
                quad.reverse();
            }
            let [a, b, c, d] = quad;
            facets.extend([[a, b, c], [a, c, d]]);
        }
    }
    (points, facets)
}

/// The 24 quads of a box of 2 by 2 cells a side, its 26 points on a ball: they turn by a good 40
/// degrees, so the ball is meant. It is the box's six sides, each of four quads around its middle.
#[test]
fn a_ball_of_few_quads_is_the_six_sides_of_a_box() {
    let ball = |p: [f64; 3]| {
        let p = Vec3::new(p[0] - 1.0, p[1] - 1.0, p[2] - 1.0);
        (p / p.length()).to_array()
    };
    let (points, facets) = box_of(2, ball);
    let source = SourceMesh::new(&points, &facets, CREASE, &go).unwrap();
    let (cage, steps) = own_faces(&source, &go).unwrap().unwrap();
    assert_eq!((cage.faces.len(), steps), (24, 1));
    assert!(cage.edges.is_empty() && cage.vertices.is_empty());
    is_closed_ball(&cage);
    let (cage, _) = fit::through(&source, cage, &go).unwrap();
    let sheets = fit::sheets(&cage, steps, &go).unwrap();
    assert_eq!(sheets.len(), 6);
    // the surface goes through the points at the sheets' corners
    for sheet in &sheets {
        assert!((sheet.points[0].length() - 1.0).abs() < 0.01);
    }
}

/// The same quads as a box turn by a right angle or not at all: that is a box.
#[test]
fn a_box_is_not_meant_as_a_ball() {
    let (points, facets) = box_of(2, |p| p);
    let source = SourceMesh::new(&points, &facets, CREASE, &go).unwrap();
    assert!(own_faces(&source, &go).unwrap().is_none());
}

/// Around a torus of radii 3 and 1 quads can run without an odd point, and do: four at every point.
/// Asked for 48 they are about as many, and of about one size: sides 0.6 to 1.5 times as long as
/// those of a square of the mean area.
#[test]
fn quads_along_a_torus_are_even() {
    let (points, facets) = torus(64, 24);
    let source = SourceMesh::new(&points, &facets, CREASE, &go).unwrap();
    let (cage, steps) = large(&source, 48, 1).remove(0);
    assert_eq!(steps, 0);
    assert!(
        (36..=64).contains(&cage.faces.len()),
        "{}",
        cage.faces.len()
    );
    let mut around = vec![0; cage.points.len()];
    cage.faces.iter().flatten().for_each(|&p| around[p] += 1);
    assert!(around.iter().all(|&n| n == 4), "{around:?}");
    // the area of the torus is 4 pi^2 R r
    let side = (4.0 * 9.8696 * 3.0 / cage.faces.len() as f64).sqrt();
    for face in &cage.faces {
        for k in 0..4 {
            let long = (cage.points[face[k]] - cage.points[face[(k + 1) % 4]]).length() / side;
            assert!((0.6..1.5).contains(&long), "{long}");
        }
    }
}

/// A mesh of many triangles is first made one of fewer, whose creases are those of the mesh
/// whatever its larger triangles turn by: the two rims of a cylinder of radius 1 and height 3.
#[test]
fn large_quads_over_a_fine_mesh_keep_its_creases() {
    let (points, facets) = cylinder(80, 70, 3.0);
    assert!(facets.len() > ENOUGH_FACETS * 3 / 2);
    let source = SourceMesh::new(&points, &facets, CREASE, &go).unwrap();
    let coarse = coarser(&source, ENOUGH_FACETS, &go).unwrap().unwrap();
    assert!(coarse.facets.len() <= ENOUGH_FACETS);
    let (cage, _) = large(&source, 40, 1).remove(0);
    is_closed_ball(&cage);
    assert!(!cage.edges.is_empty());
    let mut rims = [0.0; 2];
    for &[a, b] in cage.edges.keys() {
        let (a, b) = (cage.points[a], cage.points[b]);
        for p in [a, b] {
            assert!((p.x.hypot(p.y) - 1.0).abs() < 0.01, "{p:?}");
            assert!(p.z.abs().min((p.z - 3.0).abs()) < 1e-9, "{p:?}");
        }
        rims[usize::from(a.z > 1.5)] += a.dist(b);
    }
    // chords of 32 to a circle are 0.2 % short of it
    let round = std::f64::consts::TAU;
    assert!(
        rims.iter().all(|r| (0.95 * round..=round).contains(r)),
        "{rims:?}"
    );
}

#[test]
fn more_parts_than_a_cage_has_faces_for_are_refused() {
    let mut mesh = (Vec::new(), Vec::new());
    for i in 0..1_100 {
        let mut one = icosphere(0);
        one.1.truncate(20);
        mesh = both(mesh, one, [3.0 * f64::from(i), 0.0, 0.0]);
    }
    let source = SourceMesh::new(&mesh.0, &mesh.1, CREASE, &go).unwrap();
    assert!(lay_out(&source, 1000, &go).is_err());
}

#[test]
fn more_faces_are_tried_first_where_the_mesh_curves_more_or_the_tolerance_is_less() {
    let ball = SourceMesh::new(&icosphere(4).0, &icosphere(4).1, CREASE, &go).unwrap();
    let (coarse, fine) = (first_faces(&ball, 0.01), first_faces(&ball, 0.0001));
    assert!(coarse < fine, "{coarse} {fine}");
    let (points, facets) = cells([1; 3], 24, [1.0; 3], ALL);
    let cube = SourceMesh::new(&points, &facets, CREASE, &go).unwrap();
    // flat faces need no more than the fewest
    assert_eq!(first_faces(&cube, 0.0001), FEWEST_FIRST);
}

/// Writes `cage` to a file in the folder that `DUMP` names, if it does.
fn dump(name: &str, cage: &ControlCage) {
    use std::fmt::Write as _;
    let Ok(folder) = std::env::var("DUMP") else {
        return;
    };
    let mut text = String::new();
    for p in &cage.points {
        writeln!(text, "v {} {} {}", p.x, p.y, p.z).unwrap();
    }
    for f in &cage.faces {
        let corners: Vec<String> = f.iter().map(|i| (i + 1).to_string()).collect();
        writeln!(text, "f {}", corners.join(" ")).unwrap();
    }
    for [a, b] in cage.edges.keys() {
        writeln!(text, "l {} {}", a + 1, b + 1).unwrap();
    }
    std::fs::write(format!("{folder}/{}.obj", name.replace(' ', "_")), text).unwrap();
}

/// Prints what each way to lay a cage out makes, and what is thought of it.
#[test]
#[ignore = "a measurement"]
fn compare() {
    let only = std::env::var("SHAPE").unwrap_or_default();
    for shape in shapes().iter().filter(|s| s.name.contains(&only)) {
        let source = shape.source();
        let curves = Curves::of(&source);
        for asked in [6, 24, 100, 400, 1000, 4000] {
            let direct = quads_of(&source, &curves, asked as f64, TURN, &go).unwrap();
            let coarse = quads_of(&source, &curves, asked as f64 / 4.0, 1.6 * TURN, &go).unwrap();
            let paired = coarse.is_ok();
            let mut line = format!("{:26} {asked:5}", shape.name);
            for (what, made) in [
                ("direct", direct.ok()),
                (
                    if paired { "halved" } else { "step" },
                    Some(refined(coarse, &go).unwrap()),
                ),
            ] {
                let Some(mut quads) = made else {
                    line += " | none";
                    continue;
                };
                quads.compact();
                let f = checked(shape, &source, &cage_of(&quads), asked);
                let odd: usize = f
                    .valences
                    .iter()
                    .filter(|(&n, _)| n != 4)
                    .map(|(_, n)| n)
                    .sum();
                line += &format!(
                    " | {what} {} cost {:.3} odd {odd} skew {:.1} corners {:.0} {:.0} wrong {}",
                    f.faces,
                    quads.cost(asked),
                    f.skew,
                    f.corners[0],
                    f.corners[1],
                    f.wrong.len()
                );
            }
            println!("{line}");
        }
    }
}

/// Prints, for each shape and count, what the layout made and how long it took.
#[test]
#[ignore = "a measurement"]
fn measure() {
    let only = std::env::var("SHAPE").unwrap_or_default();
    for shape in shapes().iter().filter(|s| s.name.contains(&only)) {
        let source = shape.source();
        for asked in [6, 24, 100, 400, 1000, 4000] {
            let start = std::time::Instant::now();
            let made = lay_out(&source, asked, &go);
            let time = start.elapsed().as_secs_f64();
            match made {
                Ok(cage) => {
                    let f = checked(shape, &source, &cage, asked);
                    dump(&format!("{} {asked}", shape.name), &cage);
                    println!(
                        "{:26} {:6} asked {:5} got {:5} {:5.2}s corners {:5.1} {:5.1} skew {:4.1} {:?} {}",
                        shape.name, source.facets.len(), asked, f.faces, time,
                        f.corners[0], f.corners[1], f.skew, f.valences, f.wrong.join("; ")
                    );
                }
                Err(e) => println!("{:26} asked {asked:5} refused: {e}", shape.name),
            }
        }
    }
}

/// A triangle alone is the three quads between its corners, the middles of its sides and its own
/// middle.
#[test]
fn a_few_flat_facets_are_their_own_quads() {
    let first = |points: &[[f64; 3]], facets: &[[u32; 3]]| {
        let source = SourceMesh::new(points, facets, 0.5, &go).unwrap();
        let mut made = None;
        let mut take = |cage: ControlCage, _| {
            made = Some(cage);
            Ok(true)
        };
        divided(&source, 48, 48, &mut take, &go).unwrap();
        made.unwrap()
    };
    let one = first(
        &[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        &[[0, 1, 2]],
    );
    assert_eq!((one.faces.len(), one.points.len()), (3, 7));
}
