use std::collections::{BTreeMap, BTreeSet};

use solidcore_kernel::math::det::{cos, sin};

use super::super::net::at;
use super::*;

const fn go() -> impl Fn() -> Result<()> {
    || Ok(())
}

/// The spline `points` over `knots` at `t`, by de Boor's steps.
fn along(knots: &[f64], points: &[Vec3], t: f64) -> Vec3 {
    let last = points.len() - 1;
    let span = (3..=last).rfind(|&i| knots[i] <= t).unwrap();
    let mut d: Vec<Vec3> = (0..4).map(|i| points[span - 3 + i]).collect();
    for r in 1..4 {
        for j in (r..4).rev() {
            let (a, b) = (knots[span - 3 + j], knots[span + 1 + j - r]);
            let share = (t - a) / (b - a);
            d[j] = d[j - 1] * (1.0 - share) + d[j] * share;
        }
    }
    d[3]
}

fn on(sheet: &Sheet, [u, v]: [f64; 2]) -> Vec3 {
    let wide = sheet.knots[0].len() - 4;
    let rows = sheet.points.chunks(wide);
    let column: Vec<Vec3> = rows.map(|row| along(&sheet.knots[0], row, u)).collect();
    along(&sheet.knots[1], &column, v)
}

fn size(sheet: &Sheet) -> [f64; 2] {
    [0, 1].map(|c| *sheet.knots[c].last().unwrap())
}

fn cage(points: Vec<Vec3>, faces: Vec<Vec<usize>>) -> ControlCage {
    ControlCage {
        points,
        faces,
        ..ControlCage::default()
    }
}

/// `nu` by `nv` quads, the points `place` of whole numbers; joined round where `round`.
fn grid(n: [usize; 2], round: [bool; 2], place: impl Fn(f64, f64) -> Vec3) -> ControlCage {
    let [w, h] = [0, 1].map(|c| if round[c] { n[c] } else { n[c] + 1 });
    let points = (0..h).flat_map(|j| (0..w).map(move |i| (i, j)));
    let points = points.map(|(i, j)| place(i as f64, j as f64)).collect();
    let id = |i: usize, j: usize| (j % h) * w + i % w;
    let quads = (0..n[1]).flat_map(|j| (0..n[0]).map(move |i| (i, j)));
    let quads = quads.map(|(i, j)| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
    cage(points, quads.collect())
}

/// A box's surface in cells of 1, `n` of them each way, its points moved about a little.
fn cube(n: i32) -> ControlCage {
    let mut ids = BTreeMap::new();
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for (axis, side) in (0..3).flat_map(|axis| [(axis, 0), (axis, n)]) {
        for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
            let mut quad = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].map(|(i, j)| {
                let mut at = [0; 3];
                at[axis] = side;
                at[(axis + 1) % 3] = i;
                at[(axis + 2) % 3] = j;
                *ids.entry(at).or_insert_with(|| {
                    let by = 0.1 * sin(points.len() as f64);
                    let [x, y, z] = at.map(f64::from);
                    points.push(Vec3::new(x + by, y - by, z + 0.5 * by));
                    points.len() - 1
                })
            });
            if side == 0 {
                quad.reverse();
            }
            faces.push(quad.to_vec());
        }
    }
    cage(points, faces)
}

/// Every limit point of the refined cage is on a sheet at its place, each piece of a sheet's
/// boundary is one of another sheet's the other way round (or, `open` of them, of none), and the
/// sheets are as smooth as the surface: no knot more than twice.
fn right(cage: &ControlCage, open: usize) -> Vec<Sheet> {
    let made = sheets(cage, 0, &go()).unwrap();
    let net = Net::of(cage).unwrap();
    let refined = Refined::new(&net, 3, &go()).unwrap();
    let limits = refined.limits.places(&cage.points);
    let key = |p: Vec3| p.to_array().map(|x| (x * 1e6).round() as i64);
    let mut met = BTreeSet::new();
    for sheet in &made {
        let [w, h] = size(sheet).map(|s| (s * 8.0) as usize);
        for (i, j) in (0..=h).flat_map(|j| (0..=w).map(move |i| (i, j))) {
            let p = on(sheet, [i as f64 / 8.0, j as f64 / 8.0]);
            let near = limits.iter().map(|&q| (p - q).length());
            assert!(near.fold(f64::INFINITY, f64::min) < 1e-9);
            met.insert(key(p));
        }
        for knots in &sheet.knots {
            let inside = &knots[4..knots.len() - 4];
            assert!(inside.windows(3).all(|k| k[0] < k[2]), "{knots:?}");
        }
    }
    let all: BTreeSet<_> = (0..net.points as u32)
        .map(|v| key(at(&limits, v)))
        .collect();
    assert!(met.len() >= all.len());
    let faces: f64 = made.iter().map(|s| size(s)[0] * size(s)[1]).sum();
    assert_eq!(faces, cage.faces.len() as f64);
    // the pieces of boundary, each at five places
    let pieces: Vec<Vec<Vec3>> = made
        .iter()
        .flat_map(|s| {
            let ends = s.wire.iter().zip(s.wire.iter().cycle().skip(1));
            ends.map(move |(a, b)| {
                let at = |k: i32| f64::from(k) / 4.0;
                let place = |t: f64| [0, 1].map(|c| a[c] + (b[c] - a[c]) * t);
                (0..5).map(|k| on(s, place(at(k)))).collect()
            })
        })
        .collect();
    let alone = pieces.iter().filter(|piece| {
        !pieces.iter().any(|other| {
            let back = other.iter().rev().zip(*piece);
            back.into_iter().all(|(p, q)| (*p - *q).length() < 1e-9)
        })
    });
    assert_eq!(alone.count(), open);
    made
}

/// Each of the 54 cells of a box is a sheet. The middle one of a side has no uneven point: one
/// bicubic piece. One at a corner of the box has a line more at 1/8, 1/4 and 1/2 from there.
#[test]
fn each_quad_of_a_box_is_a_sheet() {
    let made = right(&cube(3), 0);
    assert_eq!(made.len(), 54);
    let plain = made.iter().filter(|sheet| sheet.points.len() == 16);
    assert_eq!(plain.count(), 6 * 5);
}

/// With no uneven point each quad of an open grid is one bicubic piece, 4 by 4 control points.
/// The boundary has 2 (4 + 2) pieces. Its corners are sharp.
#[test]
fn an_open_grid_is_plain_pieces() {
    let place = |i: f64, j: f64| Vec3::new(i, j, 0.3 * sin(i + 2.0 * j));
    let mut cage = grid([4, 2], [false, false], place);
    cage.vertices = [0, 4, 10, 14].map(|v| (v, 10.0)).into();
    let made = right(&cage, 12);
    assert_eq!(made.len(), 8);
    for sheet in &made {
        assert_eq!(sheet.points.len(), 16);
        assert_eq!(sheet.knots[0], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    }
}

/// The sheets of a torus close around it both ways, with a crease around it or none.
#[test]
fn a_ring_closes_with_and_without_a_crease() {
    let torus = |i: f64, j: f64| {
        let (a, b) = (
            i * std::f64::consts::TAU / 9.0,
            j * std::f64::consts::TAU / 6.0,
        );
        let r = 5.0 + 2.0 * cos(b);
        Vec3::new(r * cos(a), r * sin(a), 2.0 * sin(b))
    };
    let mut cage = grid([9, 6], [true, true], torus);
    assert_eq!(right(&cage, 0).len(), 54);
    let crease = (0..9).map(|i| ([i.min((i + 1) % 9), i.max((i + 1) % 9)], 10.0));
    cage.edges = crease.collect();
    assert_eq!(right(&cage, 0).len(), 54);
}

/// A box divided evenly has the six sheets of the box, a quad of it 1 long, with a knot at each
/// line of the division: whatever its points, the surface is as smooth there.
#[test]
fn a_divided_cage_has_the_sheets_of_its_large_quads() {
    let large = cube(1);
    let mut cage = large.step(&large.links().unwrap()).unwrap();
    cage = cage.step(&cage.links().unwrap()).unwrap();
    for (i, p) in cage.points.iter_mut().enumerate() {
        *p = *p + Vec3::new(0.01 * sin(i as f64), 0.02 * cos(i as f64), 0.0);
    }
    let made = sheets(&cage, 2, &go()).unwrap();
    assert_eq!(made.len(), 6);
    for sheet in &made {
        assert_eq!(size(sheet), [1.0, 1.0]);
        assert_eq!(sheet.wire.len(), 4);
        for knots in &sheet.knots {
            assert!(
                [0.25, 0.5, 0.75].iter().all(|k| knots.contains(k)),
                "{knots:?}"
            );
        }
    }
    let odd = sheets(&cube(3), 1, &go());
    assert!(odd.is_err());
}

/// Where sheets meet at a corner, three at the corners of a box and four elsewhere, they face the
/// same way: there is one tangent plane.
#[test]
fn sheets_face_alike_where_they_meet() {
    let made = sheets(&cube(3), 0, &go()).unwrap();
    let mut corners: Vec<(Vec3, Vec3)> = Vec::new();
    for sheet in &made {
        let (wide, count) = (sheet.knots[0].len() - 4, sheet.points.len());
        for (corner, u, v) in [
            (0, 1, wide),
            (wide - 1, 2 * wide - 1, wide - 2),
            (count - 1, count - 2, count - 1 - wide),
            (count - wide, count - 2 * wide, count - wide + 1),
        ] {
            let from = sheet.points[corner];
            let [u, v] = [u, v].map(|i| sheet.points[i] - from);
            let normal = u.cross(v);
            corners.push((from, normal * (1.0 / normal.length())));
        }
    }
    let (mut threes, mut fours) = (0, 0);
    for (p, normal) in &corners {
        let there = corners.iter().filter(|(q, _)| (*q - *p).length() < 1e-9);
        let facing: Vec<f64> = there.map(|(_, other)| other.dot(*normal)).collect();
        assert!(facing.iter().all(|f| *f > 1.0 - 1e-9), "{p:?} {facing:?}");
        match facing.len() {
            3 => threes += 1,
            4 => fours += 1,
            n => panic!("{n} sheets"),
        }
    }
    // 8 corners of three quads; the other 48 of the 56 points of four
    assert_eq!((threes, fours), (8 * 3, 48 * 4));
}
