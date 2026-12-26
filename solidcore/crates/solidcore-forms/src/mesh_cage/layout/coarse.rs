//! The faces of a model of few large quads as a cage: such a model is drawn for the smooth surface
//! that follows its own lines, not for its flat facets.
//!
//! Upstream: none.

use std::collections::BTreeMap;

use solidcore_kernel::math::det;
use solidcore_kernel::{Result, Vec3};

use super::super::source::unit;
use super::super::{creased, Ask, SourceMesh};
use super::curves::Curves;
use super::list::{at, put};
use super::net::{normal_of, Net};
use super::pair::{score, Pairing};
use super::tri::{prev, NONE};
use super::WORST_OWN;
use crate::form_limit::ControlCage;

/// The most triangles such a model has: over a finer one larger quads are laid.
const MOST_FACETS: usize = 1_200;

/// Faces that turn by less than this over an edge (radians) are of one smooth surface, if most of
/// the model's do.
const SMOOTH: f64 = 1.4;
const MOST_SMOOTH: f64 = 0.75;

/// The least they turn by on the mean: below, the facets show the shape itself.
const COARSE: f64 = 0.17;

/// The part of the faces that are quads, at least.
const QUADS: f64 = 0.6;

/// The cage of the faces of `source`, and how often its large quads are divided, where it is a
/// model of few large quads: a few triangles among them may be left.
///
/// # Errors
/// `ask`'s.
pub fn own_faces(source: &SourceMesh, ask: Ask<'_>) -> Result<Option<(ControlCage, usize)>> {
    if source.facets.len() > MOST_FACETS {
        return Ok(None);
    }
    let source = &source.without_slight_creases(SMOOTH, ask)?;
    let curves = Curves::of(source);
    let net = Net::of(source, &curves, 1.0);
    let pairing = Pairing::most(&net, ask)?;
    let across = |f: usize| {
        let side = pairing.side(&net, f);
        side.filter(|&h| score(&net, h) >= WORST_OWN)
    };
    let mut faces = Vec::new();
    let mut quads = 0;
    // the way each facet's face looks
    let mut ways = vec![Vec3::ZERO; source.facets.len()];
    let normal = |f: usize| normal_of([0, 1, 2].map(|k| net.point(net.tri.from(3 * f + k))));
    for f in net.tri.facets() {
        let Some(h) = across(f) else {
            faces.push([0, 1, 2].map(|k| net.tri.from(3 * f + k)).to_vec());
            put(&mut ways, f, unit(normal(f)));
            continue;
        };
        let t = net.tri.twin(h);
        put(&mut ways, f, unit(normal(f) + normal(t / 3)));
        if t > h {
            quads += 1;
            faces.push([h, prev(t), t, prev(h)].map(|h| net.tri.from(h)).to_vec());
        }
    }
    let (mut sides, mut slight, mut turned) = (0.0, 0.0, 0.0);
    for h in 0..net.tri.sides() {
        let t = net.tri.twin(h);
        if t == NONE || t < h || across(h / 3) == Some(h) {
            continue;
        }
        let (a, b) = (at(&ways, h / 3), at(&ways, t / 3));
        let turn = det::atan2(a.cross(b).length(), a.dot(b));
        sides += 1.0;
        if turn < SMOOTH {
            slight += 1.0;
            turned += turn;
        }
    }
    let coarse = slight > MOST_SMOOTH * sides && turned > COARSE * slight;
    if !coarse || f64::from(quads) < QUADS * faces.len() as f64 {
        return Ok(None);
    }
    let sharp = source.edges.iter().filter(|e| e.sharp);
    let inside = sharp.clone().filter(|e| !e.facets.contains(&None));
    let mut meeting = vec![0_usize; source.points.len()];
    for p in sharp.flat_map(|e| e.ends) {
        let count = at(&meeting, p) + 1;
        put(&mut meeting, p, count);
    }
    let corner = |p: &usize| at(&source.corners, *p) && at(&meeting, *p) == 2;
    let cage = ControlCage {
        points: source.points.clone(),
        edges: creased(inside.map(|e| e.ends)),
        vertices: (0..source.points.len())
            .filter(corner)
            .map(|p| (p, 10.0))
            .collect(),
        faces,
        error: 0.0,
    };
    Ok(Some(match gathered(&cage) {
        Some(faces) => (ControlCage { faces, ..cage }, 1),
        None => (cage, 0),
    }))
}

/// The faces of `cage` in fours that each make a larger quad, in the order a step divides one in,
/// where all of them do: every point where other than four quads meet is a corner of larger ones.
fn gathered(cage: &ControlCage) -> Option<Vec<Vec<usize>>> {
    let mut around: Vec<Vec<usize>> = vec![Vec::new(); cage.points.len()];
    let mut sides: BTreeMap<[usize; 2], usize> = BTreeMap::new();
    for (f, face) in cage.faces.iter().enumerate() {
        let [a, b, c, d] = *face.as_slice() else {
            return None;
        };
        for (p, q) in [(a, b), (b, c), (c, d), (d, a)] {
            around.get_mut(p)?.push(f);
            *sides.entry([p.min(q), p.max(q)]).or_default() += 1;
        }
    }
    let count = |p: usize| around.get(p).map_or(0, Vec::len);
    let mut held = vec![false; cage.points.len()];
    for (&[a, b], &beside) in &sides {
        if beside == 1 || cage.edges.contains_key(&[a, b]) {
            put(&mut held, a, true);
            put(&mut held, b, true);
        }
    }
    // Which of its larger quad's points each is: 0 a corner, 1 the middle of a side, 2 the middle.
    let plain = |p: usize| count(p) == if at(&held, p) { 2 } else { 4 };
    let mut role: Vec<Option<usize>> = vec![None; cage.points.len()];
    let odd = (0..cage.points.len()).filter(|&p| count(p) > 0 && !plain(p));
    let mut list: Vec<usize> = Vec::new();
    for p in odd {
        put(&mut role, p, Some(0));
        list.push(p);
    }
    while let Some(p) = list.pop() {
        let own = at(&role, p)?;
        for &f in around.get(p)? {
            let mut face = cage.faces.get(f)?.clone();
            let from = face.iter().position(|&q| q == p)?;
            face.rotate_left(from);
            let across = *face.get(2)?;
            let mut say = vec![(across, 2 - own)];
            if own != 1 {
                say.extend([1, 3].into_iter().filter_map(|k| Some((*face.get(k)?, 1))));
            }
            for (q, is) in say {
                match at(&role, q) {
                    Some(held) if held != is => return None,
                    Some(_) => {}
                    None => {
                        put(&mut role, q, Some(is));
                        list.push(q);
                    }
                }
            }
        }
    }
    let mut made = Vec::with_capacity(cage.faces.len());
    for (middle, _) in role.iter().enumerate().filter(|(_, r)| **r == Some(2)) {
        if at(&held, middle) || count(middle) != 4 || cage.vertices.contains_key(&middle) {
            return None;
        }
        // from corner to corner around it, each part from its corner on
        let part = |f: usize| {
            let mut face = cage.faces.get(f)?.clone();
            let from = face.iter().position(|&q| q == middle)?;
            face.rotate_left((from + 2) % 4);
            Some(face)
        };
        let parts: Vec<Vec<usize>> = around
            .get(middle)?
            .iter()
            .filter_map(|&f| part(f))
            .collect();
        let mut on = parts.first()?;
        for _ in 0..4 {
            made.push(on.clone());
            on = parts.iter().find(|next| next.get(3) == on.get(1))?;
        }
    }
    (made.len() == cage.faces.len()).then_some(made)
}
