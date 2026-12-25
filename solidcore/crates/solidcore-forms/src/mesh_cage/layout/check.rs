//! What a mesh is as a surface: its parts, and each one's Euler characteristic and boundary
//! loops. A cage is laid out right only where these are its source's.
//!
//! Upstream: none.

use std::collections::BTreeMap;

use super::list::{at, put};
use crate::form_limit::ControlCage;

/// The shape of one connected part: its Euler characteristic and how many boundary loops it has.
pub(super) type Shape = (i64, usize);

/// Joins things into groups.
struct Groups(Vec<usize>);

impl Groups {
    fn first(&mut self, mut i: usize) -> usize {
        for _ in 0..self.0.len() {
            let up = at(&self.0, i);
            if up == i {
                break;
            }
            let above = at(&self.0, up);
            put(&mut self.0, i, above);
            i = up;
        }
        i
    }

    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.first(a), self.first(b));
        put(&mut self.0, a.max(b), a.min(b));
    }
}

/// The shapes of the parts of a mesh of `points` points and `faces`, in order. `None` where an
/// edge has more than two faces or two along it the same way, or a point has no face.
pub(super) fn shapes(
    points: usize,
    faces: impl Iterator<Item = impl IntoIterator<Item = usize, IntoIter: Clone + ExactSizeIterator>>,
) -> Option<Vec<Shape>> {
    let mut groups = Groups((0..points).collect());
    // the sides, each by its edge and whether it runs back along it
    let mut sides: Vec<(usize, usize, bool)> = Vec::new();
    let mut first_of_faces = Vec::new();
    let mut used = vec![false; points];
    for face in faces {
        let face = face.into_iter();
        let count = face.len();
        let after = face.clone().cycle().skip(1);
        for (n, (a, b)) in face.zip(after).take(count).enumerate() {
            if a >= points || b >= points || a == b {
                return None;
            }
            if n == 0 {
                first_of_faces.push(a);
            }
            put(&mut used, a, true);
            groups.join(a, b);
            sides.push((a.min(b), a.max(b), a > b));
        }
    }
    if used.contains(&false) {
        return None;
    }
    sides.sort_unstable();
    let mut loops = Groups((0..points).collect());
    let mut open = vec![false; points];
    let mut edges = vec![0_i64; points];
    let mut sides = sides.into_iter().peekable();
    while let Some((a, b, back)) = sides.next() {
        if let Some(count) = edges.get_mut(a) {
            *count += 1;
        }
        match sides.next_if(|&(c, d, _)| (c, d) == (a, b)) {
            Some((.., other)) if other == back => return None,
            Some(_) => {}
            None => {
                loops.join(a, b);
                put(&mut open, a, true);
                put(&mut open, b, true);
            }
        }
        if sides.peek().is_some_and(|&(c, d, _)| (c, d) == (a, b)) {
            return None;
        }
    }
    let mut parts: BTreeMap<usize, Shape> = BTreeMap::new();
    for p in 0..points {
        let part = parts.entry(groups.first(p)).or_default();
        part.0 += 1 - at(&edges, p);
        if at(&open, p) && loops.first(p) == p {
            part.1 += 1;
        }
    }
    for p in first_of_faces {
        parts.entry(groups.first(p)).or_default().0 += 1;
    }
    let mut shapes: Vec<Shape> = parts.into_values().collect();
    shapes.sort_unstable();
    Some(shapes)
}

/// Whether `cage` can be subdivided and is a surface of the parts `asked`.
pub(super) fn is_right(cage: &ControlCage, asked: &[Shape]) -> bool {
    let faces = cage.faces.iter().map(|f| f.iter().copied());
    shapes(cage.points.len(), faces).as_deref() == Some(asked)
        && cage.links().and_then(|links| cage.step(&links)).is_ok()
}
