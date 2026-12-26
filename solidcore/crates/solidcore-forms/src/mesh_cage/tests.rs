use super::*;

const fn go() -> impl Fn() -> Result<()> {
    || Ok(())
}

/// The cage of `triangles`, and its edges with other than two faces.
fn made(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> (MeshCage, usize) {
    let options = Options {
        faces: Some(24),
        crease_angle: 0.5,
        tolerance: 0.1,
        flat: false,
        sheets: false,
    };
    let made = cage_of_mesh(positions, triangles, &options, &go()).unwrap();
    let mut edges: BTreeMap<[usize; 2], usize> = BTreeMap::new();
    for face in &made.cage.faces {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            let (a, b) = (a as usize, b as usize);
            *edges.entry([a.min(b), a.max(b)]).or_default() += 1;
        }
    }
    assert!(edges.values().all(|&n| n <= 2), "{edges:?}");
    let open = edges.values().filter(|&&n| n == 1).count();
    (made, open)
}

/// A cube of side 1 from `from`, its corners numbered from `first`.
fn cube(from: [f64; 3], first: u32) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let [x, y, z] = from;
    let corners = (0..8_u32).map(|i| {
        let up = |bit: u32| f64::from((i >> bit) & 1);
        [x + up(0), y + up(1), z + up(2)]
    });
    let quads = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let facets = quads
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
        .map(|f: [u32; 3]| f.map(|i| i + first));
    (corners.collect(), facets.collect())
}

/// The two cubes as one mesh, with their volume and closed parts as [`SourceMesh`] joins them.
fn two_cubes(second: [f64; 3]) -> SourceMesh {
    let (mut points, mut facets) = cube([0.0; 3], 0);
    let (more, others) = cube(second, 8);
    points.extend(more);
    facets.extend(others);
    let (_, open) = made(&points, &facets);
    assert_eq!(open, 0);
    SourceMesh::new(&points, &facets, 0.5, &go()).unwrap()
}

/// How many points of `mesh` lie at `place`.
fn at(mesh: &SourceMesh, place: [f64; 3]) -> usize {
    let [x, y, z] = place;
    mesh.points
        .iter()
        .filter(|p| p.x == x && p.y == y && p.z == z)
        .count()
}

/// Three triangles on one edge: two of them join, the third stands alone, and all are kept.
#[test]
fn an_edge_of_three_triangles_joins_two_of_them() {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ];
    let triangles = [[0, 1, 2], [1, 0, 3], [0, 1, 4]];
    let mesh = SourceMesh::new(&positions, &triangles, 0.5, &go()).unwrap();
    // three right triangles of legs 1, each cut in two at the middle of the shared edge
    assert!((mesh.area - 1.5).abs() < 1e-12);
    assert_eq!(mesh.facets.len(), 6);
    assert_eq!(at(&mesh, [0.5, 0.0, 0.0]), 2);
    let (_, open) = made(&positions, &triangles);
    assert!(open > 0);
}

/// Two cubes that touch along an edge stay two closed cubes: each has the edge's middle as a
/// point of its own.
#[test]
fn cubes_that_touch_along_an_edge_stay_two_closed_cubes() {
    let mesh = two_cubes([1.0, 1.0, 0.0]);
    assert!(mesh.closed());
    assert_eq!(at(&mesh, [1.0, 1.0, 0.5]), 2);
    assert_eq!(at(&mesh, [1.0, 1.0, 0.0]), 2);
}

/// Two cubes that share a whole side become one closed box of 1 by 1 by 2: area 10, the two
/// copies of the wall between them gone.
#[test]
fn cubes_that_share_a_side_become_one_box() {
    let mesh = two_cubes([0.0, 0.0, 1.0]);
    assert!(mesh.closed());
    assert!((mesh.area - 10.0).abs() < 1e-12);
}

/// A cube with some triangles turned over and one listed twice is the plain cube.
#[test]
fn turned_and_repeated_triangles_are_put_right() {
    let (points, facets) = cube([0.0; 3], 0);
    let mut damaged = facets.clone();
    for f in [1, 4, 9] {
        damaged[f].swap(1, 2);
    }
    damaged.push(facets[6]);
    let mesh = SourceMesh::new(&points, &damaged, 0.5, &go()).unwrap();
    assert!(mesh.closed());
    let volume: f64 = mesh
        .facets
        .iter()
        .map(|&[a, b, c]| mesh.points[a].dot(mesh.points[b].cross(mesh.points[c])) / 6.0)
        .sum();
    assert!((volume - 1.0).abs() < 1e-12, "{volume}");
    assert_eq!(made(&points, &damaged).1, 0);
}

/// A sheet listed from both sides is one sheet, and a Möbius band, which has only one side, is cut
/// open where its two ways of facing meet.
#[test]
fn a_two_sided_sheet_and_a_one_sided_band_are_taken() {
    let square = [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let both = [[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]];
    let sheet = SourceMesh::new(&square, &both, 0.5, &go()).unwrap();
    assert_eq!(sheet.facets.len(), 2);
    assert!(made(&square, &both).1 > 0);

    let n = 24_u32;
    let positions: Vec<[f64; 3]> = (0..n)
        .flat_map(|i| {
            let a = f64::from(i) / f64::from(n) * std::f64::consts::TAU;
            [-0.3, 0.3].map(|w: f64| {
                let r = 2.0 + w * (a / 2.0).cos();
                [r * a.cos(), r * a.sin(), w * (a / 2.0).sin()]
            })
        })
        .collect();
    let facets: Vec<[u32; 3]> = (0..n)
        .flat_map(|i| {
            let (a, b) = (2 * i, 2 * i + 1);
            // the last step meets the first one upside down
            let (c, d) = if i + 1 == n { (1, 0) } else { (a + 2, b + 2) };
            [[a, c, b], [b, c, d]]
        })
        .collect();
    assert!(made(&positions, &facets).1 > 0);
}

/// A ball of rings whose points at the poles are a rounding error apart, as a sine of pi leaves
/// them: closed, each pole one point, not a hole of that size.
#[test]
fn points_a_rounding_error_apart_are_one() {
    let (around, up) = (12_u32, 8_u32);
    let turn = |i: u32, n: u32| f64::from(i) / f64::from(n) * std::f64::consts::PI;
    let positions: Vec<[f64; 3]> = (0..around)
        .flat_map(|i| (0..=up).map(move |j| (2.0 * turn(i, around), turn(j, up))))
        .map(|(a, b)| {
            let r = 10.0 * b.sin();
            [r * a.cos(), r * a.sin(), 10.0 * b.cos()]
        })
        .collect();
    let at = |i: u32, j: u32| (i % around) * (up + 1) + j;
    let facets: Vec<[u32; 3]> = (0..around)
        .flat_map(|i| (0..up).map(move |j| (i, j)))
        .flat_map(|(i, j)| {
            let (a, b, c, d) = (at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j));
            [[a, b, c], [a, c, d]]
        })
        .collect();
    let mesh = SourceMesh::new(&positions, &facets, 0.8, &go()).unwrap();
    assert!(mesh.closed());
    // the rings between the poles, and the poles
    assert_eq!(mesh.points.len(), (around * (up - 1) + 2) as usize);
    assert_eq!(made(&positions, &facets).1, 0);
}
