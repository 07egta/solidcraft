//! Takes the folds out of the boundary and the creases of a fitted cage: a kernel sews no sheet
//! whose control points double back along a side, or one flat at a corner.
//!
//! Along the ragged rim of a scan the points that follow each other can be drawn past one another.
//! Such a point is put between those beside it. Where a boundary point is a corner of one face
//! alone the smooth rules would run the face's two sides on into each other: it is made sharp, and
//! where the rim runs straight on it is drawn out a little, so that they meet at an angle.
//!
//! Upstream: none.

use solidcore_kernel::{Result, Vec3};

use super::net::{at, Net, Rule};
use super::{apart, unit, Ask, Deviation, SourceMesh};
use crate::form_limit::ControlCage;

/// The most rounds: a point put right can leave the next wrong.
const MOST_ROUNDS: usize = 60;

/// A corner of one face opens to 160° at most: the cosine of that, and the height of such a corner
/// over the line between its two neighbours, as a part of half that line (the cotangent of 80°).
const MOST_FLAT: f64 = -0.939_692_620_785_908;
const HEIGHT: f64 = 0.176_326_980_708_465;

/// `cage` with boundaries and creases that double back nowhere and with no flat corners, and its distance from `source` then:
/// `deviation` where there was nothing to do.
///
/// # Errors
/// `ask`'s, and [`super::fit`]'s for a cage the subdivision rules do not take.
pub(in super::super) fn calmed(
    source: &SourceMesh,
    mut cage: ControlCage,
    deviation: Deviation,
    ask: Ask<'_>,
) -> Result<(ControlCage, Deviation)> {
    let net = Net::of(&cage)?;
    let mut changed = false;
    for _ in 0..MOST_ROUNDS {
        ask()?;
        let moves = doubled(&net, &cage.points);
        if moves.is_empty() {
            break;
        }
        changed = true;
        for (v, to) in moves {
            if let Some(p) = cage.points.get_mut(v) {
                *p = to;
            }
        }
    }
    let before = (cage.points.clone(), cage.vertices.len());
    let cage = cornered(cage)?;
    changed |= before != (cage.points.clone(), cage.vertices.len());
    let deviation = if changed {
        apart(source, &cage, ask)?
    } else {
        deviation
    };
    Ok((cage, deviation))
}

/// Where the points of creases and boundaries go that these double back at.
fn doubled(net: &Net, points: &[Vec3]) -> Vec<(usize, Vec3)> {
    let mut moves = Vec::new();
    for (v, &p) in (0u32..).zip(points) {
        let Rule::Crease([a, b]) = net.rule_of(v) else {
            continue;
        };
        let (a, b) = (at(points, a), at(points, b));
        if (p - a).dot(b - p) < 0.0 {
            moves.push((v as usize, 0.5 * p + 0.25 * (a + b)));
        }
    }
    moves
}

/// `cage` with the boundary points that are corners of one face alone made sharp, where they were on
/// its limit surface, and drawn out where the boundary runs straight on.
///
/// # Errors
/// [`super::fit`]'s for a cage the subdivision rules do not take.
pub(in super::super) fn cornered(mut cage: ControlCage) -> Result<ControlCage> {
    let net = Net::of(&cage)?;
    let mut moves = Vec::new();
    for (v, &p) in (0u32..).zip(&cage.points) {
        let mut faces = net.faces_at(v);
        let (Some((_, face)), None) = (faces.next(), faces.next()) else {
            continue;
        };
        let mut beside = net.sides_at(v).map(|(_, side)| side.other(v));
        let (Some(a), Some(b)) = (beside.next(), beside.next()) else {
            continue;
        };
        let Some(&inside) = face.iter().find(|&&w| ![v, a, b].contains(&w)) else {
            continue;
        };
        let [a, b, inside] = [a, b, inside].map(|w| at(&cage.points, w));
        let there = match net.rule_of(v) {
            Rule::Corner => p,
            _ => (a + 4.0 * p + b) * (1.0 / 6.0),
        };
        if unit(a - there).dot(unit(b - there)) > MOST_FLAT {
            moves.push((v as usize, there));
            continue;
        }
        let middle = 0.5 * (a + b);
        let along = unit(b - a);
        let out = middle - inside;
        let out = unit(out - along * out.dot(along));
        moves.push((v as usize, middle + out * (HEIGHT * 0.5 * (b - a).length())));
    }
    for (v, to) in moves {
        cage.vertices.insert(v, 10.0);
        if let Some(p) = cage.points.get_mut(v) {
            *p = to;
        }
    }
    Ok(cage)
}

#[cfg(test)]
#[path = "calm_tests.rs"]
mod tests;
