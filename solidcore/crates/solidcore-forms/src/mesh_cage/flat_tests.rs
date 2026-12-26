use super::*;

const fn go() -> impl Fn() -> Result<()> {
    || Ok(())
}

/// A square of two triangles is one face, and all of it is sharp.
#[test]
fn two_facets_of_a_square_are_one_face() {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let mesh = SourceMesh::new(&positions, &[[0, 1, 2], [0, 2, 3]], 0.5, &go()).unwrap();
    let cage = flat(&mesh, 0.1, &go()).unwrap();
    assert_eq!(cage.faces, vec![vec![0, 1, 2, 3]]);
    assert!(cage.edges.is_empty());
    assert_eq!(cage.vertices.len(), 4);
}

/// A tetrahedron's points have three edges each, so none of its facets join.
#[test]
fn a_tetrahedron_keeps_its_facets() {
    let positions = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let facets = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let mesh = SourceMesh::new(&positions, &facets, 0.5, &go()).unwrap();
    let cage = flat(&mesh, 10.0, &go()).unwrap();
    assert_eq!((cage.faces.len(), cage.edges.len()), (4, 6));
    cage.step(&cage.links().unwrap()).unwrap();
}

/// A sheet of 100 by 100 squares has 20,000 facets: it is coarsened, and still covers the sheet.
#[test]
fn a_mesh_of_many_facets_is_coarsened() {
    let positions: Vec<[f64; 3]> = (0..101 * 101)
        .map(|i| [f64::from(i % 101), f64::from(i / 101), 0.0])
        .collect();
    let facets: Vec<[u32; 3]> = (0..100_u32 * 100)
        .map(|i| i / 100 * 101 + i % 100)
        .flat_map(|p| [[p, p + 1, p + 102], [p, p + 102, p + 101]])
        .collect();
    let mesh = SourceMesh::new(&positions, &facets, 0.5, &go()).unwrap();
    let cage = flat(&mesh, 0.1, &go()).unwrap();
    assert!(cage.faces.len() <= MOST_FACETS, "{}", cage.faces.len());
    let place = |v: usize| cage.points[v];
    let area = |f: &Vec<usize>| {
        let fan = (1..f.len() - 1).map(|i| {
            (place(f[i]) - place(f[0]))
                .cross(place(f[i + 1]) - place(f[0]))
                .z
        });
        0.5 * fan.sum::<f64>()
    };
    let whole: f64 = cage.faces.iter().map(area).sum();
    assert!((whole - 10_000.0).abs() < 1e-6, "{whole}");
}

/// A fan of 72 facets round one point has more there than the subdivision rules take: it is
/// coarsened until it has few enough, and the disc keeps its area within a hundredth.
#[test]
fn a_fan_of_many_facets_is_coarsened() {
    let rim = |i: u32| std::f64::consts::TAU * f64::from(i) / 72.0;
    let mut positions = vec![[0.0; 3]];
    for r in [1.0, 2.0, 3.0] {
        positions.extend((0..72).map(|i| [r * rim(i).cos(), r * rim(i).sin(), 0.0]));
    }
    let at = |ring: u32, i: u32| 1 + 72 * ring + i % 72;
    let mut facets: Vec<[u32; 3]> = (0..72).map(|i| [0, at(0, i), at(0, i + 1)]).collect();
    for ring in 0..2 {
        for i in 0..72 {
            let [a, b, c, d] = [
                at(ring, i),
                at(ring + 1, i),
                at(ring + 1, i + 1),
                at(ring, i + 1),
            ];
            facets.extend([[a, b, c], [a, c, d]]);
        }
    }
    let mesh = SourceMesh::new(&positions, &facets, 0.5, &go()).unwrap();
    let cage = flat(&mesh, 0.1, &go()).unwrap();
    cage.step(&cage.links().unwrap()).unwrap();
    let place = |v: usize| cage.points[v];
    let area = |f: &Vec<usize>| {
        let fan = (1..f.len() - 1).map(|i| {
            (place(f[i]) - place(f[0]))
                .cross(place(f[i + 1]) - place(f[0]))
                .z
        });
        0.5 * fan.sum::<f64>()
    };
    let whole: f64 = cage.faces.iter().map(area).sum();
    assert!(
        (whole / mesh.area - 1.0).abs() < 0.01,
        "{whole} of {}",
        mesh.area
    );
}
