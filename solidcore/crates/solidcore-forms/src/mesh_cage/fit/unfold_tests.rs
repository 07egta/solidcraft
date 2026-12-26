use super::*;

const fn go() -> impl Fn() -> Result<()> {
    || Ok(())
}

/// A cage of the one face through `points`.
fn one(points: &[[f64; 2]]) -> (SourceMesh, ControlCage) {
    let places: Vec<[f64; 3]> = points.iter().map(|&[x, y]| [x, y, 0.0]).collect();
    let mesh = SourceMesh::new(&places, &[[0, 1, 2], [0, 2, 3]], 0.5, &go()).unwrap();
    let cage = ControlCage {
        points: places.iter().map(|&[x, y, z]| Vec3::new(x, y, z)).collect(),
        faces: vec![vec![0, 1, 2, 3]],
        ..ControlCage::default()
    };
    (mesh, cage)
}

fn area(cage: &ControlCage) -> f64 {
    let place = |v: usize| cage.points[v];
    let halves = |f: &Vec<usize>| {
        let fan = (1..f.len() - 1).map(|i| {
            (place(f[i]) - place(f[0]))
                .cross(place(f[i + 1]) - place(f[0]))
                .z
        });
        0.5 * fan.sum::<f64>()
    };
    cage.faces.iter().map(halves).sum()
}

/// A square folds nowhere, and stays as it is.
#[test]
fn a_square_is_left_alone() {
    let (mesh, cage) = one(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    let (made, _) = unfolded(&mesh, cage.clone(), Deviation::default(), &go()).unwrap();
    assert_eq!(made, cage);
}

/// An arrowhead, the corner between its two longest sides' far ends pushed in to (1/2, 1/2): it is
/// not convex there, so it is cut from there to the corner across, into two triangles.
#[test]
fn an_arrowhead_is_cut_into_two_triangles_that_face_alike() {
    let (mesh, mut cage) = one(&[[0.0, 0.0], [4.0, 0.0], [0.5, 0.5], [0.0, 4.0]]);
    cage.vertices = (0..4).map(|v| (v, 10.0)).collect();
    let (made, apart) = unfolded(&mesh, cage, Deviation::default(), &go()).unwrap();
    assert_eq!(made.faces, vec![vec![0, 1, 2], vec![0, 2, 3]]);
    assert_eq!(made.edges.keys().copied().collect::<Vec<_>>(), vec![[0, 2]]);
    // two triangles of base 4 and height 1/2
    assert!((area(&made) - 2.0).abs() < 1e-12);
    assert!(apart.surface_to_mesh.is_finite());
}
