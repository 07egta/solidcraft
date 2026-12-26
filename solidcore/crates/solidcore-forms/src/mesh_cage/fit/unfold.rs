//! Makes the faces of a cage whose patches fold over themselves flat.
//!
//! Where a cage face is squeezed into a mesh's sharp notch (the ragged rim of a hole), the limit
//! surface over it can run back over itself: no kernel sews such a patch. The edges and corners
//! of a face that folds are made sharp, its corners put where they were on the limit surface. Its
//! patch is then the one its four corners span with straight sides, and where that still folds
//! (the four are no convex quad) the face is cut into two triangles, which cannot.
//!
//! Upstream: none.

use solidcore_kernel::{Result, Vec3};

use super::net::{at, placed, Net, Refined};
use super::{apart, unit, Ask, Deviation, SourceMesh};
use crate::form_limit::ControlCage;

/// How often the cage is refined to look for folds: a quad's patch is looked at in 64 parts.
const LEVELS: usize = 3;

/// The most rounds: a face made flat can fold one beside it.
const MOST_ROUNDS: usize = 12;

/// The least cosine between a corner of a part of a patch and the part's middle.
const LEAST_FACING: f64 = 0.02;

/// `cage` with the faces whose patches fold made flat, and its distance from `source` then:
/// `deviation` where no face folds.
///
/// # Errors
/// `ask`'s, and [`super::fit`]'s for a cage the subdivision rules do not take.
pub(in super::super) fn unfolded(
    source: &SourceMesh,
    mut cage: ControlCage,
    deviation: Deviation,
    ask: Ask<'_>,
) -> Result<(ControlCage, Deviation)> {
    let mut changed = false;
    for _ in 0..MOST_ROUNDS {
        let net = Net::of(&cage)?;
        let refined = Refined::new(&net, LEVELS, ask)?;
        let limits = refined.limits.places(&cage.points);
        let faces = folded(&cage, &refined, &limits);
        let mut flat = false;
        for face in faces {
            flat |= flatten(&mut cage, &net, &refined, face);
        }
        if !flat {
            break;
        }
        changed = true;
    }
    let deviation = if changed {
        apart(source, &cage, ask)?
    } else {
        deviation
    };
    Ok((cage, deviation))
}

/// The faces of `cage` over which its limit surface, the points of `refined` at `limits`, folds.
fn folded(cage: &ControlCage, refined: &Refined, limits: &[Vec3]) -> Vec<usize> {
    // the parts of a face follow each other, those of its first corner first
    let mut parts = refined.net.faces.iter();
    let mut found = Vec::new();
    for (f, face) in cage.faces.iter().enumerate() {
        let mut before: Option<Vec3> = None;
        let mut folds = false;
        for part in parts.by_ref().take(face.len() << (2 * (LEVELS - 1))) {
            let corners: Vec<Vec3> = part.iter().map(|&v| at(limits, v)).collect();
            let (normal, facing) = facing(&corners);
            folds |= facing < LEAST_FACING || before.is_some_and(|b| b.dot(normal) < 0.0);
            before = Some(normal);
        }
        if folds {
            found.push(f);
        }
    }
    found
}

/// The unit normal of a polygon, and the least cosine between it and that of one of its corners:
/// not positive where the polygon is not convex, or a corner is none.
fn facing(corners: &[Vec3]) -> (Vec3, f64) {
    let next = corners.iter().cycle().skip(1);
    let before = corners.iter().cycle().skip(corners.len().saturating_sub(1));
    let crosses: Vec<Vec3> = corners
        .iter()
        .zip(next.zip(before))
        .map(|(&p, (&next, &before))| (next - p).cross(before - p))
        .collect();
    let normal = unit(crosses.iter().fold(Vec3::ZERO, |sum, &c| sum + c));
    let least = crosses.iter().map(|&c| unit(c).dot(normal));
    (normal, least.fold(1.0, f64::min))
}

/// Makes `face` flat, or cuts it in two where it is; whether anything was left to do.
fn flatten(cage: &mut ControlCage, net: &Net, refined: &Refined, face: usize) -> bool {
    let Some(corners) = cage.faces.get(face).cloned() else {
        return false;
    };
    let mut changed = false;
    // (where the corners go is read before any of them moves)
    let there: Vec<Vec3> = corners
        .iter()
        .map(|&v| placed(refined.limits.row(v), &cage.points))
        .collect();
    for (&v, to) in corners.iter().zip(there) {
        if cage.vertices.insert(v, 10.0) != Some(10.0) {
            if let Some(p) = cage.points.get_mut(v) {
                *p = to;
            }
            changed = true;
        }
    }
    for (&a, &b) in corners.iter().zip(corners.iter().cycle().skip(1)) {
        let ends = [a.min(b), a.max(b)];
        // (a boundary is sharp as it is)
        let open = net
            .sides_at(a as u32)
            .any(|(_, side)| side.other(a as u32) == b as u32 && side.open());
        if !open && cage.edges.insert(ends, 10.0) != Some(10.0) {
            changed = true;
        }
    }
    changed || cut(cage, face)
}

/// Cuts the quad `face` along the diagonal that leaves the two triangles facing most alike.
fn cut(cage: &mut ControlCage, face: usize) -> bool {
    let Some(&[a, b, c, d]) = cage.faces.get(face).map(Vec::as_slice) else {
        return false;
    };
    let place = |v: usize| cage.points.get(v).copied().unwrap_or(Vec3::ZERO);
    let normal = |[a, b, c]: [usize; 3]| unit((place(b) - place(a)).cross(place(c) - place(a)));
    let joined = |a: usize, b: usize| {
        cage.faces.iter().any(|f| {
            let after = f.iter().cycle().skip(1);
            f.iter()
                .zip(after)
                .any(|(&p, &q)| (p, q) == (a, b) || (q, p) == (a, b))
        })
    };
    let alike = |halves: [[usize; 3]; 2]| normal(halves[0]).dot(normal(halves[1]));
    let ways = [[[a, b, c], [a, c, d]], [[a, b, d], [b, c, d]]];
    let best = ways
        .into_iter()
        .zip([[a, c], [b, d]])
        .filter(|&(_, [p, q])| !joined(p, q))
        .max_by(|(p, _), (q, _)| alike(*p).total_cmp(&alike(*q)));
    let Some(([first, second], [p, q])) = best else {
        return false;
    };
    if let Some(slot) = cage.faces.get_mut(face) {
        *slot = first.to_vec();
    }
    cage.faces.push(second.to_vec());
    cage.edges.insert([p.min(q), p.max(q)], 10.0);
    true
}

#[cfg(test)]
#[path = "unfold_tests.rs"]
mod tests;
