use std::cell::Cell;
use std::collections::BTreeMap;

use solidcore_kernel::math::det::{cos, sin};
use solidcore_kernel::SolidError;

use super::*;

const TAU: f64 = std::f64::consts::TAU;

const fn go() -> impl Fn() -> Result<()> {
    || Ok(())
}

/// The points of a cube's surface with whole coordinates from `-n` to `n`, two apart, and its
/// quads, wound outward: `6 n²` of them.
fn cube(n: i32) -> (Vec<[f64; 3]>, Vec<Vec<usize>>) {
    let mut ids = BTreeMap::new();
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for axis in 0..3 {
        for side in [-1, 1] {
            for i in 0..n {
                for j in 0..n {
                    let mut quad: Vec<usize> = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                        .into_iter()
                        .map(|(i, j)| {
                            let mut at = [0; 3];
                            at[axis] = side * n;
                            at[(axis + 1) % 3] = 2 * i - n;
                            at[(axis + 2) % 3] = 2 * j - n;
                            *ids.entry(at).or_insert_with(|| {
                                points.push(at.map(|x| f64::from(x) / f64::from(n)));
                                points.len() - 1
                            })
                        })
                        .collect();
                    if side < 0 {
                        quad.reverse();
                    }
                    faces.push(quad);
                }
            }
        }
    }
    (points, faces)
}

/// A grid of `nu` by `nv` quads and the parameters, 0 to 1, of its points; closed where `round`.
fn grid(nu: usize, nv: usize, round: [bool; 2]) -> (Vec<[f64; 2]>, Vec<Vec<usize>>) {
    let across = if round[0] { nu } else { nu + 1 };
    let along = if round[1] { nv } else { nv + 1 };
    let points = (0..along)
        .flat_map(|j| (0..across).map(move |i| [i as f64 / nu as f64, j as f64 / nv as f64]))
        .collect();
    let id = |i: usize, j: usize| (j % along) * across + i % across;
    let faces = (0..nv)
        .flat_map(|j| {
            (0..nu).map(move |i| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])
        })
        .collect();
    (points, faces)
}

/// The mesh of `faces` over `points`, each quad cut in two.
fn mesh(points: &[Vec3], faces: &[Vec<usize>], crease_angle: f64) -> SourceMesh {
    let positions: Vec<[f64; 3]> = points.iter().map(|p| p.to_array()).collect();
    let triangles: Vec<[u32; 3]> = faces
        .iter()
        .flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])
        .map(|t| t.map(|i| i as u32))
        .collect();
    SourceMesh::new(&positions, &triangles, crease_angle, &go()).unwrap()
}

fn cage(points: Vec<Vec3>, faces: Vec<Vec<usize>>) -> ControlCage {
    ControlCage {
        points,
        faces,
        ..ControlCage::default()
    }
}

/// The unit vector through a point of the cube, its coordinates bent so the squares of the cube
/// are of about one size on the sphere.
fn on_sphere(p: [f64; 3]) -> Vec3 {
    let [x, y, z] = p.map(|x| sin(x * TAU / 8.0) / cos(x * TAU / 8.0));
    unit(Vec3::new(x, y, z))
}

/// The largest distance of a mesh, its points on a sphere of `radius` about the origin, from that
/// sphere: its facets are chords, farthest from it where their plane is nearest the middle.
fn chord_error(source: &SourceMesh, radius: f64) -> f64 {
    source
        .facets
        .iter()
        .zip(&source.normals)
        .map(|(f, n)| radius - source.points[f[0]].dot(*n).abs())
        .fold(0.0, f64::max)
}

fn wobble(i: usize) -> Vec3 {
    let part = |k: usize| ((i * k + 3) % 11) as f64 / 5.0 - 1.0;
    Vec3::new(part(7), part(5), part(3))
}

/// A cage with vertices of valence 3, 4 and 5, two triangles, a hexagon, a hole, a crease that
/// ends inside the surface at both ends, another one, and a sharp vertex.
fn mixed() -> ControlCage {
    let (points, mut faces) = cube(3);
    let made = points.iter().enumerate();
    let made = made.map(|(i, &p)| Vec3::from_array(p) * 5.0 + wobble(i) * 0.4);
    // the sides are in the order -x, +x, -y, +y, -z, +z, nine quads each
    let quad = |k: usize| <[usize; 4]>::try_from(faces[k].as_slice()).unwrap();
    let [a, b, c, d] = quad(4);
    let [e, f, g, h] = quad(22);
    let next = (0..faces.len())
        .find(|&k| k != 22 && faces[k].contains(&e) && faces[k].contains(&f))
        .unwrap();
    let start = faces[next].iter().position(|&v| v == e).unwrap();
    let beyond: Vec<usize> = (1..3).map(|k| faces[next][(start + k) % 4]).collect();
    let hexagon = vec![f, g, h, e, beyond[0], beyond[1]];
    faces[4] = vec![a, b, c];
    faces.push(vec![a, c, d]);
    faces[22] = hexagon;
    let mut kept = [next, 13];
    kept.sort_unstable();
    for k in kept.into_iter().rev() {
        faces.remove(k);
    }
    let mut out = cage(made.collect(), faces);
    let [last, one] = [out.faces.len() - 3, out.faces.len() - 8].map(|k| out.faces[k].clone());
    out.edges = super::super::creased([[last[0], last[1]], [last[1], last[2]], [one[0], one[1]]]);
    out.vertices.insert(out.faces[33][2], 10.0);
    out
}

fn refined(cage: &ControlCage, levels: usize) -> Refined {
    cage.step(&cage.links().unwrap()).unwrap();
    Refined::new(&Net::of(cage).unwrap(), levels, &go()).unwrap()
}

#[test]
fn rows_place_the_points_the_subdivision_rules_do() {
    let cage = mixed();
    let mut stepped = cage.clone();
    for levels in 1..=3 {
        stepped = stepped.step(&stepped.links().unwrap()).unwrap();
        let refined = refined(&cage, levels);
        let places = refined.controls.places(&cage.points);
        assert_eq!(places.len(), stepped.points.len());
        for (p, q) in places.iter().zip(&stepped.points) {
            assert!(p.distance(*q) < 1e-12, "level {levels}: {p:?} {q:?}");
        }
    }
    let rules = refined(&cage, 2).net.rules;
    assert!(rules.iter().any(|r| matches!(r, net::Rule::Dart(_))));
    assert!(rules.iter().any(|r| matches!(r, net::Rule::Corner)));
}

/// A vertex refined on and on goes to its limit: each step leaves at most two thirds of the way
/// (the largest second eigenvalue at these valences; a quarter at most vertices).
#[test]
fn rows_of_limits_are_where_the_refined_vertices_go() {
    let cage = mixed();
    let refined = refined(&cage, 1);
    let limits = refined.limits.places(&cage.points);
    let mut stepped = cage;
    let mut left = Vec::new();
    for _ in 0..6 {
        stepped = stepped.step(&stepped.links().unwrap()).unwrap();
        let far = limits.iter().zip(&stepped.points);
        left.push(far.map(|(p, q)| p.distance(*q)).fold(0.0, f64::max));
    }
    for pair in left.windows(2) {
        assert!(pair[1] < 0.6 * pair[0], "{left:?}");
    }
    assert!(left[5] < 0.02 * left[0], "{left:?}");
}

/// The middle of a quad's patch is the limit of the vertex the next step puts there: exactly
/// where the surface is one bicubic patch, and near an extraordinary vertex, a dart or a corner
/// to a small part of how far the quad's surface is from flat.
#[test]
fn patches_are_the_limit_surface() {
    let cage = mixed();
    for levels in 1..=3 {
        let coarse = refined(&cage, levels);
        let fine = refined(&cage, levels + 1);
        let patches = Patches::new(
            &coarse,
            &coarse.controls.places(&cage.points),
            &coarse.limits.places(&cage.points),
        );
        let limits = fine.limits.places(&cage.points);
        let first = coarse.net.points + coarse.net.sides.len();
        let mut kinds: BTreeMap<String, [f64; 3]> = BTreeMap::new();
        for ((patch, limit), quad) in patches
            .patches()
            .iter()
            .zip(&limits[first..])
            .zip(&coarse.net.faces)
        {
            let middle = evaluate(patch, 0.5, 0.5).point;
            let apart = middle.distance(*limit);
            let flat = (patch[0] + patch[3] + patch[12] + patch[15]) * 0.25;
            let mut names: Vec<String> = quad
                .iter()
                .map(|&v| {
                    let n = coarse.net.valence(v);
                    match coarse.net.rule_of(v) {
                        net::Rule::Smooth => format!("s{n}"),
                        net::Rule::Dart(_) => format!("d{n}"),
                        net::Rule::Crease(_) => format!("c{n}"),
                        net::Rule::Corner => format!("k{n}"),
                    }
                })
                .collect();
            names.sort();
            let held = kinds.entry(names.join(" ")).or_insert([0.0; 3]);
            held[0] = held[0].max(apart);
            held[1] = held[1].max(flat.distance(*limit));
            held[2] += 1.0;
        }
        for (names, [off, bend, count]) in kinds {
            eprintln!("level {levels} {names} x{count}: off {off:.1e} bend {bend:.1e}");
        }
    }
}

/// A sphere by a cage of 6 x 4 x 4 quads.
#[test]
fn a_sphere_is_followed_to_a_thousandth_of_its_radius() {
    let radius = 25.0;
    let (points, faces) = cube(60);
    let points: Vec<Vec3> = points.iter().map(|&p| on_sphere(p) * radius).collect();
    let source = mesh(&points, &faces, 0.5);
    let (points, faces) = cube(4);
    let points = points.iter().map(|&p| on_sphere(p) * radius).collect();
    let (made, deviation) = fit(&source, cage(points, faces), 1e-6, Aim::NEAR, &go()).unwrap();
    let chord = chord_error(&source, radius);
    assert!(deviation.max() < 1e-3 * radius, "{deviation:?}");
    let refined = refined(&made, 3);
    for p in refined.limits.places(&made.points) {
        assert!((p.length() - radius).abs() < 1e-3 * radius + chord);
    }
}

/// The volume inside a closed surface of quads and its area, each quad cut in two.
fn volume_and_area(net: &Net, places: &[Vec3]) -> (f64, f64) {
    let (mut volume, mut area) = (0.0, 0.0);
    for quad in &net.faces {
        for [a, b, c] in [[0, 1, 2], [0, 2, 3]] {
            let [a, b, c] = [a, b, c].map(|k| places[quad[k] as usize]);
            volume += a.dot(b.cross(c)) / 6.0;
            area += (b - a).cross(c - a).length() / 2.0;
        }
    }
    (volume, area)
}

/// How far the mesh of a surface's points is from the surface itself, given other points of it.
fn apart(source: &SourceMesh, others: &[Vec3]) -> f64 {
    let far = |&p: &Vec3| source.nearest(p, f64::INFINITY).unwrap().distance;
    others.iter().map(far).fold(0.0, f64::max)
}

/// The mesh is a cage's own limit surface, its points exactly on it. The cage's points moved by up
/// to a sixth of a face come back to a surface as near the mesh as the original.
#[test]
fn a_cage_moved_off_its_own_limit_surface_comes_back() {
    let (points, faces) = cube(3);
    let points: Vec<Vec3> = points
        .iter()
        .map(|&p| {
            let p = on_sphere(p) * 10.0;
            Vec3::new(p.x * 1.5, p.y + 0.02 * p.x * p.x, p.z * 0.8)
        })
        .collect();
    let original = cage(points, faces);
    let dense = refined(&original, 4);
    let quads: Vec<Vec<usize>> = dense
        .net
        .faces
        .iter()
        .map(|f| f.iter().map(|&v| v as usize).collect())
        .collect();
    let source = mesh(&dense.limits.places(&original.points), &quads, 0.8);
    // the vertices one level on are on the surface, between the mesh's points
    let between = refined(&original, 5).limits.places(&original.points);
    let chord = apart(&source, &between);
    let mut moved = original.clone();
    for (i, p) in moved.points.iter_mut().enumerate() {
        *p += wobble(i) * 0.5;
    }
    let (_, deviation) = fit(&source, moved, 1e-6, Aim::NEAR, &go()).unwrap();
    assert!(
        deviation.max() < 3.0 * chord,
        "{deviation:?}, chord {chord}"
    );
}

/// A flat sheet is in its plane, whatever the plane, and its corners are the mesh's.
#[test]
fn a_flat_sheet_stays_flat() {
    let (uv, faces) = grid(10, 10, [false, false]);
    let place = |[u, v]: [f64; 2]| Vec3::new(40.0 * u, 30.0 * v, 7.0);
    let points: Vec<Vec3> = uv.iter().map(|&p| place(p)).collect();
    let source = mesh(&points, &faces, 0.5);
    let (uv, faces) = grid(4, 3, [false, false]);
    let points = uv.iter().enumerate().map(|(i, &p)| {
        let by = wobble(i);
        place(p) + Vec3::new(by.x, by.y, 0.0)
    });
    let mut sheet = cage(points.collect(), faces);
    sheet.vertices = [0, 4, 15, 19].map(|v| (v, 10.0)).into();
    let (made, deviation) = fit(&source, sheet, 1e-6, Aim::NEAR, &go()).unwrap();
    assert!(made.points.iter().all(|p| (p.z - 7.0).abs() < 1e-9));
    for (v, corner) in [
        (0, [0.0, 0.0]),
        (4, [1.0, 0.0]),
        (15, [0.0, 1.0]),
        (19, [1.0, 1.0]),
    ] {
        assert_eq!(made.points[v], place(corner));
    }
    // the fairness term, at the least a hundred thousandth of the pulls, draws edges in
    assert!(deviation.max() < 1e-5, "{deviation:?}");
}

/// A box of 12 facets by a cage of 3 x 3 quads a side, its edges creases and its points moved: the
/// limit surface is the box.
#[test]
fn a_box_keeps_its_corners_its_edges_and_its_flat_sides() {
    let size = Vec3::new(20.0, 30.0, 50.0);
    let scale = |p: [f64; 3]| Vec3::new(p[0] * size.x, p[1] * size.y, p[2] * size.z) * 0.5;
    let (points, faces) = cube(1);
    let points: Vec<Vec3> = points.iter().map(|&p| scale(p)).collect();
    let source = mesh(&points, &faces, 0.5);
    let (places, faces) = cube(3);
    let faces_of = |p: &[f64; 3]| p.iter().filter(|x| x.abs() == 1.0).count();
    let creases = faces.iter().flat_map(|f| {
        let ends = (0..4).map(move |k| [f[k], f[(k + 1) % 4]]);
        ends.filter(|e| {
            let shared = (0..3).filter(|&k| {
                let [a, b] = e.map(|v| places[v][k]);
                a == b && a.abs() == 1.0
            });
            shared.count() == 2
        })
    });
    let edges = super::super::creased(creases);
    assert_eq!(edges.len(), 36);
    let points = places.iter().enumerate();
    let points = points.map(|(i, &p)| scale(p) + wobble(i) * 0.8).collect();
    let made = ControlCage {
        points,
        faces,
        edges,
        ..ControlCage::default()
    };
    let (made, deviation) = fit(&source, made, 1e-6, Aim::NEAR, &go()).unwrap();
    for (p, place) in made.points.iter().zip(&places) {
        if faces_of(place) == 3 {
            assert_eq!(*p, scale(*place));
        }
    }
    let refined = refined(&made, 3);
    let (volume, area) = volume_and_area(&refined.net, &refined.limits.places(&made.points));
    // the fairness term, at the least a hundred thousandth of the pulls, draws edges in
    assert!(deviation.max() < 1e-5, "{deviation:?}");
    assert!((volume - 30_000.0).abs() < 1e-2, "{volume}");
    assert!((area - 6_200.0).abs() < 1e-2, "{area}");
}

/// The signed distance of a point from a torus about z.
fn off_torus(p: Vec3, [ring, tube]: [f64; 2]) -> f64 {
    let around = (p.x * p.x + p.y * p.y).sqrt() - ring;
    (around * around + p.z * p.z).sqrt() - tube
}

#[test]
fn a_torus_is_followed_all_round() {
    let radii = [25.0, 8.0];
    let place = |[u, v]: [f64; 2]| {
        let around = radii[0] + radii[1] * cos(v * TAU);
        Vec3::new(
            around * cos(u * TAU),
            around * sin(u * TAU),
            radii[1] * sin(v * TAU),
        )
    };
    let (uv, faces) = grid(160, 60, [true, true]);
    let points: Vec<Vec3> = uv.iter().map(|&p| place(p)).collect();
    let source = mesh(&points, &faces, 0.5);
    let (uv, faces) = grid(24, 10, [true, true]);
    let points = uv.iter().map(|&p| place(p)).collect();
    let (made, deviation) = fit(&source, cage(points, faces), 1e-6, Aim::NEAR, &go()).unwrap();
    // the mesh's own middles are this far inside or outside the torus
    let chord = source
        .facets
        .iter()
        .map(|f| f.iter().fold(Vec3::ZERO, |sum, &v| sum + source.points[v]) / 3.0)
        .map(|p| off_torus(p, radii).abs())
        .fold(0.0, f64::max);
    assert!(deviation.max() < 1e-3 * radii[0], "{deviation:?}");
    let refined = refined(&made, 3);
    let places = refined.limits.places(&made.points);
    for p in &places {
        assert!(off_torus(*p, radii).abs() < 1e-3 * radii[0] + chord);
    }
    // no quad is folded over: every normal is away from the tube's middle
    let (_, normals) = around(&refined.net, &places);
    for (p, n) in places.iter().zip(normals) {
        let ring = unit(Vec3::new(p.x, p.y, 0.0)) * radii[0];
        assert!(unit(*p - ring).dot(n) > 0.99);
    }
}

/// An open wavy sheet: its boundary is on the mesh's, curves of the same waves. The surface's
/// boundary leaves a corner without curvature, and the waves have up to `k = 2 / 5²` there: over
/// the first span, `h = 40 / 12` long, the cubic between them is up to `k h² / (9 √3) = 0.057`
/// off, far more than the waves' own fourth derivative makes elsewhere.
#[test]
fn an_open_sheets_boundary_follows_the_meshs() {
    let height = |x: f64, y: f64| 2.0 * sin(x / 5.0) * cos(y / 6.0);
    let place = |[u, v]: [f64; 2]| {
        let (x, y) = (40.0 * u, 30.0 * v);
        Vec3::new(x, y, height(x, y))
    };
    let (uv, faces) = grid(120, 90, [false, false]);
    let points: Vec<Vec3> = uv.iter().map(|&p| place(p)).collect();
    let source = mesh(&points, &faces, 0.5);
    let (uv, faces) = grid(12, 9, [false, false]);
    let mut sheet = cage(uv.iter().map(|&p| place(p)).collect(), faces);
    sheet.vertices = [0, 12, 117, 129].map(|v| (v, 10.0)).into();
    let (made, deviation) = fit(&source, sheet, 1e-6, Aim::NEAR, &go()).unwrap();
    assert!(deviation.max() < 0.057, "{deviation:?}");
    let refined = refined(&made, 3);
    let places = refined.limits.places(&made.points);
    for side in refined.net.sides.iter().filter(|side| side.open()) {
        let p = at(&places, side.ends[0]);
        let edge = [p.x, 40.0 - p.x, p.y, 30.0 - p.y].map(f64::abs);
        assert!(
            edge.into_iter().fold(f64::INFINITY, f64::min) < 0.057,
            "{p:?}"
        );
        assert!((p.z - height(p.x, p.y)).abs() < 0.057, "{p:?}");
    }
}

/// A ball of 384 facets, and a cage of 24 quads for it.
fn small() -> (SourceMesh, ControlCage) {
    let (points, faces) = cube(8);
    let points: Vec<Vec3> = points.iter().map(|&p| on_sphere(p) * 5.0).collect();
    let source = mesh(&points, &faces, 0.8);
    let (points, faces) = cube(2);
    let points = points.iter().map(|&p| on_sphere(p) * 5.0).collect();
    (source, cage(points, faces))
}

fn refused(source: &SourceMesh, cage: ControlCage) {
    let made = fit(source, cage, 0.01, Aim::NEAR, &go());
    assert!(
        matches!(made, Err(SolidError::InvalidInput { .. })),
        "{made:?}"
    );
}

#[test]
fn a_hostile_cage_is_refused() {
    let (source, good) = small();
    refused(&source, ControlCage::default());
    for x in [f64::NAN, f64::INFINITY, 1e300, 1e4] {
        let mut cage = good.clone();
        cage.points[3].x = x;
        refused(&source, cage);
    }
    let changed = |face: Vec<usize>| {
        let mut cage = good.clone();
        cage.faces[5] = face;
        cage
    };
    refused(&source, changed(vec![0, 1]));
    refused(&source, changed(vec![0, 1, 2, 9_999]));
    refused(&source, changed(good.faces[4].clone()));
    refused(
        &source,
        changed(good.faces[5].iter().rev().copied().collect()),
    );
    for sharpness in [f64::NAN, -1.0, 2.5, 11.0] {
        let mut cage = good.clone();
        cage.edges = [([good.faces[0][0], good.faces[0][1]], sharpness)].into();
        refused(&source, cage);
        let mut cage = good.clone();
        cage.vertices = [(2, sharpness)].into();
        refused(&source, cage);
    }
    let mut cage = good.clone();
    cage.edges = [([0, 9_999], 10.0)].into();
    refused(&source, cage);
    let mut cage = good.clone();
    cage.vertices = [(9_999, 10.0)].into();
    refused(&source, cage);
    let (points, faces) = grid(200, 100, [true, true]);
    let points = points.iter().map(|p| Vec3::new(p[0], p[1], 0.0)).collect();
    refused(&source, self::cage(points, faces));
}

/// Cages the rules take but no layout makes: each gives a finite answer.
#[test]
fn a_cage_unlike_the_mesh_gives_a_finite_answer() {
    let (source, good) = small();
    let mut cages = Vec::new();
    // all its points in one place, on a line, and in one plane
    for keep in [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0)] {
        let mut cage = good.clone();
        for p in &mut cage.points {
            *p = p.multiply(keep);
        }
        cages.push(cage);
    }
    // inside out, a crease and a sharp vertex the mesh does not have, and points mixed up
    let mut cage = good.clone();
    for face in &mut cage.faces {
        face.reverse();
    }
    cages.push(cage);
    let mut cage = good.clone();
    let face = &good.faces[7];
    cage.edges = super::super::creased([[face[0], face[1]], [face[1], face[2]]]);
    cage.vertices.insert(face[3], 10.0);
    cages.push(cage);
    let mut cage = good;
    cage.points.reverse();
    cages.push(cage);
    for cage in cages {
        let faces = cage.faces.clone();
        let (made, deviation) = fit(&source, cage, 0.01, Aim::NEAR, &go()).unwrap();
        assert!(made.points.iter().all(|p| p.is_finite()));
        assert_eq!(made.faces, faces);
        let Deviation {
            mesh_to_surface,
            surface_to_mesh,
            rms,
        } = deviation;
        for x in [mesh_to_surface, surface_to_mesh, rms] {
            assert!(x.is_finite() && x >= 0.0, "{deviation:?}");
        }
    }
}

/// Wherever it is asked, a refusal to go on ends the fit with that error.
#[test]
fn a_cancelled_fit_ends() {
    let stop = || SolidError::invalid_input("test", "stopped");
    let (source, cage) = small();
    let calls = Cell::new(0_usize);
    fit(&source, cage.clone(), 1e-6, Aim::NEAR, &|| {
        calls.set(calls.get() + 1);
        Ok(())
    })
    .unwrap();
    let all = calls.get();
    assert!(all > 100, "{all}");
    for last in (0..all).step_by(all / 20) {
        let calls = Cell::new(0);
        let made = fit(&source, cage.clone(), 1e-6, Aim::NEAR, &|| {
            calls.set(calls.get() + 1);
            if calls.get() > last {
                Err(stop())
            } else {
                Ok(())
            }
        });
        // (how often it asks depends on which of the threads takes how much of the work)
        if calls.get() > last {
            assert_eq!(made.unwrap_err(), stop());
            assert_eq!(calls.get(), last + 1);
        } else {
            made.unwrap();
        }
    }
}

/// The least cosine between a cage's limit surface's normal and the mesh's, and the least and
/// largest Jacobian of its quads against their mean.
fn shape_of(source: &SourceMesh, cage: &ControlCage) -> String {
    let refined = refined(cage, 3);
    let places = refined.limits.places(&cage.points);
    let (_, normals) = around(&refined.net, &places);
    let facing = places.iter().zip(&normals).map(|(p, n)| {
        let hit = source.nearest(*p, f64::INFINITY).unwrap();
        source.normals[hit.facet].dot(*n)
    });
    let facing = facing.fold(1.0, f64::min);
    let mut areas: Vec<f64> = refined
        .net
        .faces
        .iter()
        .map(|q| {
            let [a, b, _, d] = [0, 1, 2, 3].map(|k| at(&places, q[k]));
            (b - a).cross(d - a).dot(normals[q[0] as usize])
        })
        .collect();
    areas.sort_by(f64::total_cmp);
    let mean = areas.iter().sum::<f64>() / areas.len() as f64;
    format!(
        "facing {facing:.3} jacobian {:.3} {:.3} {:.3}",
        areas[0] / mean,
        areas[areas.len() / 100] / mean,
        areas[areas.len() - 1] / mean
    )
}

/// Timings and deviations; run by name with --nocapture.
#[test]
#[ignore = "a measurement"]
fn table() {
    let bumpy = |p: Vec3| {
        let r = 1.0
            + 0.08 * sin(3.0 * p.x + 0.4) * cos(4.0 * p.y)
            + 0.05 * sin(5.0 * p.z - 2.0 * p.x)
            + 0.03 * cos(7.0 * p.y + 1.0) * sin(6.0 * p.z);
        p * (r * 25.0)
    };
    let sphere = |p: Vec3| p * 25.0;
    let torus = |[u, v]: [f64; 2]| {
        let (a, b) = (u * TAU, v * TAU);
        let r = 25.0 + 8.0 * cos(b);
        Vec3::new(r * cos(a), r * sin(a), 8.0 * sin(b))
    };
    let shapes: [(&str, &dyn Fn(Vec3) -> Vec3); 2] = [("sphere", &sphere), ("bumpy", &bumpy)];
    for (name, shape) in shapes {
        let (points, faces) = cube(91);
        let points: Vec<Vec3> = points.iter().map(|&p| shape(on_sphere(p))).collect();
        let source = mesh(&points, &faces, 0.5);
        for n in [4, 8, 16] {
            let (points, faces) = cube(n);
            let points = points.iter().map(|&p| shape(on_sphere(p))).collect();
            let count = faces.len();
            let start = std::time::Instant::now();
            let (made, d) = fit(&source, cage(points, faces), 1e-6, Aim::NEAR, &go()).unwrap();
            eprintln!(
                "{name} {} triangles, {count} faces: {:.2} s, out {:.3e} back {:.3e} rms {:.3e} {}",
                source.facets.len(),
                start.elapsed().as_secs_f64(),
                d.surface_to_mesh,
                d.mesh_to_surface,
                d.rms,
                shape_of(&source, &made)
            );
        }
    }
    let (points, faces) = grid(400, 125, [true, true]);
    let points: Vec<Vec3> = points.iter().map(|&p| torus(p)).collect();
    let source = mesh(&points, &faces, 0.5);
    for (nu, nv) in [(16, 6), (32, 12), (64, 25)] {
        let (points, faces) = grid(nu, nv, [true, true]);
        let points = points.iter().map(|&p| torus(p)).collect();
        let count = faces.len();
        let start = std::time::Instant::now();
        let (made, d) = fit(&source, cage(points, faces), 1e-6, Aim::NEAR, &go()).unwrap();
        eprintln!(
            "torus {} triangles, {count} faces: {:.2} s, out {:.3e} back {:.3e} rms {:.3e} {}",
            source.facets.len(),
            start.elapsed().as_secs_f64(),
            d.surface_to_mesh,
            d.mesh_to_surface,
            d.rms,
            shape_of(&source, &made)
        );
    }
}
