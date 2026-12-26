use super::*;

const fn go() -> impl Fn() -> Result<()> {
    || Ok(())
}

/// A flat sheet of `n` by `n` unit squares, each cut in two, but the facets `missing`.
fn sheet(n: u32, missing: &[usize]) -> SourceMesh {
    let side = n + 1;
    let positions: Vec<[f64; 3]> = (0..side * side)
        .map(|i| [f64::from(i % side), f64::from(i / side), 0.0])
        .collect();
    let facets: Vec<[u32; 3]> = (0..n * n)
        .map(|i| i / n * side + i % n)
        .flat_map(|p| [[p, p + 1, p + side + 1], [p, p + side + 1, p + side]])
        .enumerate()
        .filter(|(f, _)| !missing.contains(f))
        .map(|(_, f)| f)
        .collect();
    SourceMesh::new(&positions, &facets, 0.5, &go()).unwrap()
}

fn done(mesh: &SourceMesh) -> (SourceMesh, Tidied) {
    tidied(mesh.clone(), 0.5, &go()).unwrap()
}

/// Of a sheet of 400 mm² one facet, two that share a side, and two that touch at a point are
/// missing: four gaps, and the sheet is whole again when they are filled. The 80 sides of its own
/// rim stay.
#[test]
fn missing_facets_are_filled_and_the_rim_stays() {
    // facet 2(20 y + x) and the next are the square at x, y
    let square = |x: usize, y: usize| 2 * (20 * y + x);
    let missing = [
        square(3, 3),
        square(10, 5),
        square(10, 5) + 1,
        square(5, 12) + 1,
        square(6, 13),
    ];
    let holed = sheet(20, &missing);
    assert!((holed.area - 397.5).abs() < 1e-9);
    let (mesh, what) = done(&holed);
    // the last two touch at the point (6, 13)
    assert_eq!(
        what,
        Tidied {
            gaps: 4,
            ..Tidied::default()
        }
    );
    assert!((mesh.area - 400.0).abs() < 1e-9, "{}", mesh.area);
    let open = mesh.edges.iter().filter(|e| e.facets.contains(&None));
    assert_eq!(open.count(), 80);
}

/// An opening of 5 by 5 squares in the sheet of 20 is a quarter as wide as it: it was meant.
#[test]
fn a_large_opening_stays() {
    let missing: Vec<usize> = (5..10)
        .flat_map(|y| (5..10).map(move |x| 2 * (20 * y + x)))
        .flat_map(|f| [f, f + 1])
        .collect();
    let holed = sheet(20, &missing);
    let (mesh, what) = done(&holed);
    assert!(what.is_nothing());
    assert_eq!(mesh.facets, holed.facets);
}

/// A slot of 1 by 2 in a plate of 100 by 100 made of eight facets from its corners to the
/// plate's: the facets around it are as long as the plate, so it was cut there.
#[test]
fn a_small_slot_cut_into_a_plate_stays() {
    let (l, r) = (49.0, 51.0);
    let positions = [
        [0.0, 0.0, 0.0],
        [100.0, 0.0, 0.0],
        [100.0, 100.0, 0.0],
        [0.0, 100.0, 0.0],
        [l, 49.0, 0.0],
        [r, 49.0, 0.0],
        [r, 50.0, 0.0],
        [l, 50.0, 0.0],
    ];
    let facets: Vec<[u32; 3]> = (0..4_u32)
        .flat_map(|i| {
            let j = (i + 1) % 4;
            [[i, j, j + 4], [i, j + 4, i + 4]]
        })
        .collect();
    let mesh = SourceMesh::new(&positions, &facets, 0.5, &go()).unwrap();
    assert!(done(&mesh).1.is_nothing());
}

/// A sheet that ends in teeth, every other facet of its last row missing: they
/// go, which leaves 20 by 19 squares with nothing to even.
#[test]
fn a_rim_of_teeth_is_evened() {
    // of the last row's squares the upper facets are missing, and each second lower one
    let last = 2 * 20 * 19;
    let missing: Vec<usize> = (0..20)
        .flat_map(|x| [Some(last + 2 * x + 1), (x % 2 == 0).then_some(last + 2 * x)])
        .flatten()
        .collect();
    let toothed = sheet(20, &missing);
    let (mesh, what) = done(&toothed);
    assert_eq!(
        what,
        Tidied {
            rims: 1,
            ..Tidied::default()
        }
    );
    assert!((mesh.area - 380.0).abs() < 1e-9, "{}", mesh.area);
}

/// A sheet whose last row is squares and gaps in turn, from a gap at one corner to a square at the
/// other: the nine gaps between two squares are filled, and the one at the corner is cut across. That
/// leaves 399.5 of the 400 squares.
#[test]
fn a_rim_of_battlements_is_filled_up() {
    let last = 2 * 20 * 19;
    let missing: Vec<usize> = (0..20)
        .filter(|x| x % 2 == 0)
        .flat_map(|x| [last + 2 * x, last + 2 * x + 1])
        .collect();
    let (mesh, what) = done(&sheet(20, &missing));
    assert_eq!(
        what,
        Tidied {
            rims: 1,
            ..Tidied::default()
        }
    );
    assert!((mesh.area - 399.5).abs() < 1e-9, "{}", mesh.area);
    assert!(mesh.normals.iter().all(|n| n.z > 0.99));
}

/// A sheet whose last row goes up and down by 0.8 of one: a valley of two sides of 1.28 is 2 wide, too wide for a notch: its
/// points are moved to run evenly, no facet turned over.
#[test]
fn a_wavy_rim_is_evened() {
    let flat = sheet(20, &[]);
    let positions: Vec<[f64; 3]> = (0..441_u32)
        .map(|i| (i % 21, i / 21))
        .map(|(x, y)| {
            let up = if y == 20 && x % 2 == 0 { 0.8 } else { 0.0 };
            [f64::from(x), f64::from(y) + up, 0.0]
        })
        .collect();
    let facets: Vec<[u32; 3]> = flat.facets.iter().map(|f| f.map(|v| v as u32)).collect();
    // (the points of the flat sheet are in the order they are met)
    let facets = facets.iter().map(|f| {
        f.map(|v| {
            let p = flat.points[v as usize];
            (p.y * 21.0 + p.x) as u32
        })
    });
    let mesh = SourceMesh::new(&positions, &facets.collect::<Vec<_>>(), 0.5, &go()).unwrap();
    let turning = |mesh: &SourceMesh| {
        let rim = rims(mesh).remove(0);
        turns(mesh, &rim).iter().filter(|t| t.0 < TOOTH).count()
    };
    let (even, what) = done(&mesh);
    assert_eq!(
        what,
        Tidied {
            rims: 1,
            ..Tidied::default()
        }
    );
    let (before, after) = (turning(&mesh), turning(&even));
    assert!(after * 3 < before, "{after} of {before}");
    assert!(even.normals.iter().all(|n| n.z > 0.99));
}

/// A facet of 0.005 mm² beside a sheet of 400 is a speck; one of 2 is not.
#[test]
fn only_a_speck_is_left_out() {
    for (size, specks) in [(0.1, 1), (2.0, 0)] {
        let sheet = sheet(20, &[]);
        let mut positions: Vec<[f64; 3]> = sheet.points.iter().map(|p| [p.x, p.y, p.z]).collect();
        let mut facets: Vec<[u32; 3]> = sheet.facets.iter().map(|f| f.map(|v| v as u32)).collect();
        let first = positions.len() as u32;
        positions.extend([
            [5.0, 5.0, 3.0],
            [5.0 + size, 5.0, 3.0],
            [5.0, 5.0 + size, 3.0],
        ]);
        facets.push([first, first + 1, first + 2]);
        let mesh = SourceMesh::new(&positions, &facets, 0.5, &go()).unwrap();
        let (tidy, what) = done(&mesh);
        assert_eq!(
            what,
            Tidied {
                specks,
                ..Tidied::default()
            }
        );
        assert_eq!(tidy.facets.len() + specks, mesh.facets.len());
    }
}

/// A flat sheet of 20 by 20 squares with one inner point lifted by 0.4 of a square: its facets
/// turn by more than the crease angle there, the sheet does not, so nothing inside is sharp. A
/// sheet folded by 90 degrees along its middle keeps the 20 edges of the fold.
#[test]
fn noise_is_not_a_crease_and_a_fold_is() {
    let sharp = |place: &dyn Fn(u32, u32) -> [f64; 3]| {
        let at = |i: u32, j: u32| 21 * j + i;
        let positions: Vec<[f64; 3]> = (0..21)
            .flat_map(|j| (0..21).map(move |i| (i, j)))
            .map(|(i, j)| place(i, j))
            .collect();
        let facets: Vec<[u32; 3]> = (0..20)
            .flat_map(|j| (0..20).map(move |i| (i, j)))
            .flat_map(|(i, j)| {
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                [[a, b, c], [a, c, d]]
            })
            .collect();
        let mesh = SourceMesh::new(&positions, &facets, 0.5, &|| Ok(())).unwrap();
        let inside = mesh.edges.iter().filter(|e| !e.facets.contains(&None));
        inside.filter(|e| e.sharp).count()
    };
    let lifted = |i: u32, j: u32| {
        let z = if (i, j) == (8, 9) { 0.4 } else { 0.0 };
        [f64::from(i), f64::from(j), z]
    };
    assert_eq!(sharp(&lifted), 0);
    let folded = |i: u32, j: u32| {
        let i = f64::from(i);
        [i.min(10.0), f64::from(j), (i - 10.0).max(0.0)]
    };
    assert_eq!(sharp(&folded), 20);
    // Folded by less from one side to the other, from 45 degrees to none: the crease fades out in
    // the open, so it goes. Folded from 110 degrees to 70 it is a crease all along.
    let fading = |from: f64, to: f64| {
        move |i: u32, j: u32| {
            let turn = (from + (to - from) * f64::from(j) / 20.0).to_radians();
            let over = (f64::from(i) - 10.0).max(0.0);
            [
                f64::from(i).min(10.0) + over * turn.cos(),
                f64::from(j),
                over * turn.sin(),
            ]
        }
    };
    assert_eq!(sharp(&fading(45.0, 0.0)), 0);
    assert_eq!(sharp(&fading(110.0, 70.0)), 20);
}
