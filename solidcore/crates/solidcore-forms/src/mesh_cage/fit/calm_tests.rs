use super::*;

const fn go() -> impl Fn() -> Result<()> {
    || Ok(())
}

/// The square of side 3 as nine quads of a cage, and as a mesh. Point `(i, j)` is `4 j + i`.
fn nine() -> (SourceMesh, ControlCage) {
    let places: Vec<[f64; 3]> = (0..16)
        .map(|p| [f64::from(p % 4), f64::from(p / 4), 0.0])
        .collect();
    let squares = (0..9).map(|f| 4 * (f / 3) + f % 3);
    let quads: Vec<Vec<usize>> = squares.map(|p| vec![p, p + 1, p + 5, p + 4]).collect();
    let halves = |f: &Vec<usize>| {
        let at = |i: usize| f[i] as u32;
        [[at(0), at(1), at(2)], [at(0), at(2), at(3)]]
    };
    let triangles: Vec<[u32; 3]> = quads.iter().flat_map(halves).collect();
    let mesh = SourceMesh::new(&places, &triangles, 0.5, &go()).unwrap();
    let cage = ControlCage {
        points: places.iter().map(|&[x, y, z]| Vec3::new(x, y, z)).collect(),
        faces: quads,
        vertices: [0, 3, 12, 15].map(|v| (v, 10.0)).into(),
        ..ControlCage::default()
    };
    (mesh, cage)
}

#[test]
fn a_cage_with_nothing_wrong_stays() {
    let (mesh, cage) = nine();
    let (made, apart) = calmed(&mesh, cage.clone(), Deviation::default(), &go()).unwrap();
    assert_eq!((made, apart), (cage, Deviation::default()));
}

/// The rim's point (1, 0) drawn past (2, 0): after, the rim runs one way, and the rest stays.
#[test]
fn points_drawn_past_the_next_go_back_between() {
    let (mesh, mut cage) = nine();
    cage.points[1].x = 2.4;
    let (made, apart) = calmed(&mesh, cage, Deviation::default(), &go()).unwrap();
    for row in made.points.chunks(4) {
        assert!(row.windows(2).all(|w| w[0].x < w[1].x), "{row:?}");
    }
    // (they move in the square)
    assert!(apart.surface_to_mesh < 1e-9, "{apart:?}");
}

/// The corner (0, 0) put on the line between (1, 0) and (0, 1): it is drawn out to 160°, half the
/// line, 1/√2, times cot 80° from it.
#[test]
fn a_flat_corner_is_drawn_out() {
    let (mesh, mut cage) = nine();
    cage.vertices.remove(&0);
    cage.points[0] = Vec3::new(0.5, 0.5, 0.0);
    let (made, _) = calmed(&mesh, cage, Deviation::default(), &go()).unwrap();
    assert_eq!(made.vertices.get(&0), Some(&10.0));
    // 1/2 - cot 80° / 2 each way
    let each = 0.5 * (1.0 - HEIGHT);
    assert!((made.points[0] - Vec3::new(each, each, 0.0)).length() < 1e-12);
}

/// The corner (0, 0) not sharp: it is made so where the smooth rim passed it, at a sixth of (1, 0)
/// and (0, 1) together.
#[test]
fn a_lone_corner_is_made_sharp() {
    let (mesh, mut cage) = nine();
    cage.vertices.remove(&0);
    let (made, _) = calmed(&mesh, cage, Deviation::default(), &go()).unwrap();
    assert_eq!(made.vertices.get(&0), Some(&10.0));
    assert!((made.points[0] - Vec3::new(1.0 / 6.0, 1.0 / 6.0, 0.0)).length() < 1e-12);
}
