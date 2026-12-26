//! The limit surface of a cage as bicubic B-spline sheets, one a large quad.
//!
//! The sheets have the quads' own sides, so they meet corner to corner and beside each other have
//! the same edges. Away from the vertices with other than four quads the surface over a quad is
//! one bicubic spline. A quad at such a vertex needs a few lines more: the surface has ever
//! smaller pieces towards it, and is taken as [`Patches`] gives it, the surface the fit measured.
//! A knot line is kept only as sharp as the surface is across it.

use solidcore_kernel::eval::vec::VecExt;
use solidcore_kernel::{Result, Vec3};

use super::super::{bad, Ask};
use super::net::{Net, Refined};
use super::patches::Patches;
use crate::form_limit::ControlCage;

/// How far apart, in parts of the largest coordinate, two sides of a knot line may be in a
/// derivative that counts as the same.
const SAME: f64 = 1e-11;

/// A bicubic B-spline surface over a large quad of a cage.
#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    /// The knots along U and along V, clamped at both ends, 1 long.
    pub knots: [Vec<f64>; 2],
    /// The control points, U fastest: along each way four fewer than its knots.
    pub points: Vec<Vec3>,
    /// The corners of its boundary in U and V, counter-clockwise.
    pub wire: Vec<[f64; 2]>,
}

/// The limit surface of `cage` as sheets, refined as [`super::fit`] refines it. The cage is one of
/// large quads divided evenly `steps` times, in the order [`ControlCage::step`] divides them: a
/// sheet is a whole one.
///
/// # Errors
/// `InvalidInput` for a cage the subdivision rules do not take, or not so divided; `ask`'s.
pub fn sheets(cage: &ControlCage, steps: usize, ask: Ask<'_>) -> Result<Vec<Sheet>> {
    let step = cage.step(&cage.links()?)?;
    let quads = cage.faces.iter().all(|f| f.len() == 4);
    let sides: usize = cage.faces.iter().map(Vec::len).sum();
    // (a cage with other faces is one of quads a step on)
    let (cage, steps, levels) = if quads {
        (cage, steps, super::levels(sides))
    } else {
        (&step, 0, super::levels(sides) - 1)
    };
    let mut large = cage.clone();
    for _ in 0..steps {
        large = undivided(&large).ok_or_else(|| bad("the cage is not divided evenly"))?;
    }
    let refined = Refined::new(&Net::of(cage)?, levels, ask)?;
    let controls = refined.controls.places(&cage.points);
    let limits = refined.limits.places(&cage.points);
    let surface = Patches::new(&refined, &controls, &limits);
    let mut out = Vec::new();
    for quad in 0..large.faces.len() {
        ask()?;
        let lattice = Lattice::of(quad, steps + levels, surface.patches())
            .ok_or_else(|| bad("a patch of the cage is missing"))?;
        out.push(lattice.sheet(steps, levels)?);
    }
    Ok(out)
}

/// The cage whose quads, each divided in four, are `cage`'s: its points stay, unused ones too.
fn undivided(cage: &ControlCage) -> Option<ControlCage> {
    let mut faces = Vec::new();
    let mut edges = std::collections::BTreeMap::new();
    for four in cage.faces.chunks(4) {
        let mut face = Vec::new();
        for (i, part) in four.iter().enumerate() {
            let (&[from, middle, centre, _], next) =
                (part.as_slice().first_chunk()?, four.get((i + 1) % 4)?);
            let to = *next.first()?;
            if next.get(2) != Some(&centre) || next.get(3) != Some(&middle) {
                return None;
            }
            if let Some(&sharp) = cage.edges.get(&[from.min(middle), from.max(middle)]) {
                edges.insert([from.min(to), from.max(to)], sharp);
            }
            face.push(from);
        }
        if face.len() != 4 {
            return None;
        }
        faces.push(face);
    }
    Some(ControlCage {
        points: cage.points.clone(),
        faces,
        edges,
        vertices: cage.vertices.clone(),
        error: cage.error,
    })
}

/// The surface over a quad as bicubic Bézier pieces, their control points in one net: every third
/// line of it is one that two pieces share.
struct Lattice {
    /// How many pieces it has along each side.
    pieces: usize,
    /// U fastest: three a piece and one more each way.
    points: Vec<Vec3>,
}

impl Lattice {
    /// The pieces of `quad` out of `patches`, those of the cage refined `levels` times.
    fn of(quad: usize, levels: usize, patches: &[[Vec3; 16]]) -> Option<Self> {
        let pieces = 1usize << levels;
        let row = 3 * pieces + 1;
        let mut points = vec![Vec3::ZERO; row * row];
        let (leaves, span) = (pieces * pieces, 3 * pieces);
        let around = [[0, 0], [span, 0], [span, span], [0, span]];
        let first = quad * leaves;
        for (leaf, patch) in patches.get(first..first + leaves)?.iter().enumerate() {
            let [from, next, _, last] = placed_leaf(around, leaf, levels);
            for (k, &point) in patch.iter().enumerate() {
                let (a, b) = (k & 3, k >> 2);
                // a thirds of the way to the next corner and b to the last
                let [x, y] = [0, 1].map(|c: usize| {
                    let [from, next, last] = [from, next, last].map(|p| of(p, c));
                    ((3 - a) * from + a * next + b * last - b * from) / 3
                });
                *points.get_mut(y * row + x)? = point;
            }
        }
        Some(Self { pieces, points })
    }

    /// The spline with the fewest knots: the large quad was divided `steps` times, and its parts
    /// then refined `levels` times.
    fn sheet(&self, steps: usize, levels: usize) -> Result<Sheet> {
        let (quad, whole) = (1 << levels, (1usize << (steps + levels)) as f64);
        let size = self.points.iter().fold(0.0, |size: f64, p| {
            size.max(p.x.abs()).max(p.y.abs()).max(p.z.abs())
        });
        let rows: Vec<Vec<Vec3>> = self
            .points
            .chunks(3 * self.pieces + 1)
            .map(<[Vec3]>::to_vec)
            .collect();
        let columns = turned(&rows);
        let across = Knots::of(&rows, self.pieces, quad, SAME * size);
        let up = Knots::of(&columns, self.pieces, quad, SAME * size);
        let rows: Vec<Vec<Vec3>> = rows.iter().map(|row| across.controls(row)).collect();
        let columns: Vec<Vec<Vec3>> = turned(&rows).iter().map(|c| up.controls(c)).collect();
        let points = turned(&columns).concat();
        if points.iter().any(|p| !p.is_finite()) {
            return Err(bad("a patch of the cage is not finite"));
        }
        Ok(Sheet {
            knots: [across, up].map(|k| k.values.iter().map(|&t| t as f64 / whole).collect()),
            points,
            wire: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        })
    }
}

fn of(p: [usize; 2], c: usize) -> usize {
    p.get(c).copied().unwrap_or(0)
}

/// Rows as columns.
fn turned(rows: &[Vec<Vec3>]) -> Vec<Vec<Vec3>> {
    let count = rows.first().map_or(0, Vec::len);
    (0..count)
        .map(|i| rows.iter().filter_map(|row| row.get(i).copied()).collect())
        .collect()
}

/// Where the corners of piece `leaf` of a quad refined `levels` times are, the quad's at `around`:
/// a step makes a quad of each corner, from it to the next side, the middle and the last side.
fn placed_leaf(around: [[usize; 2]; 4], leaf: usize, levels: usize) -> [[usize; 2]; 4] {
    let mut around = around;
    for level in (0..levels).rev() {
        around.rotate_left((leaf >> (2 * level)) & 3);
        let [from, next, far, last] = around;
        let half = |p: [usize; 2]| [0, 1].map(|c: usize| (of(from, c) + of(p, c)) / 2);
        around = [from, half(next), half(far), half(last)];
    }
    around
}

/// The knots of a cubic spline, in pieces.
struct Knots {
    values: Vec<usize>,
}

impl Knots {
    /// The fewest that hold the splines `lines`, each of `pieces` Bézier pieces. The lines of the
    /// cage, one in `fine`, stay.
    fn of(lines: &[Vec<Vec3>], pieces: usize, fine: usize, same: f64) -> Self {
        let mut values = vec![0; 4];
        for piece in 1..pieces {
            // the first derivative that jumps there, over all the lines
            let smooth = lines
                .iter()
                .filter_map(|line| line.get(3 * piece - 3..3 * piece + 4))
                .map(|around| smoothness(around, same))
                .min()
                .unwrap_or(0);
            let kept = if piece % fine == 0 { 1 } else { 0 };
            values.extend(std::iter::repeat_n(piece, (3 - smooth).max(kept)));
        }
        values.extend([pieces; 4]);
        Self { values }
    }

    /// The control points of the spline whose Bézier pieces are `line`: the polar form of a piece
    /// in each one's reach, at the three knots of it (Ramshaw, "Blossoms are polar forms", 1989).
    fn controls(&self, line: &[Vec3]) -> Vec<Vec3> {
        self.values
            .windows(5)
            .filter_map(|knots| {
                let [first, a, b, c, _] = *knots else {
                    return None;
                };
                let piece = if b > first { b - 1 } else { b };
                let mut left: [Vec3; 4] = line.get(3 * piece..3 * piece + 4)?.try_into().ok()?;
                for t in [a, b, c] {
                    let t = t as f64 - piece as f64;
                    let [p, q, r, s] = left;
                    let mix = |p: Vec3, q: Vec3| p * (1.0 - t) + q * t;
                    left = [mix(p, q), mix(q, r), mix(r, s), s];
                }
                Some(left[0])
            })
            .collect()
    }
}

/// How many derivatives two Bézier pieces have in common where they meet, up to 3.
fn smoothness(around: &[Vec3], same: f64) -> usize {
    let [a, b, c, d, e, f, g] = *around else {
        return 0;
    };
    let near = |v: Vec3| v.length() <= same;
    if !near(c + e - d * 2.0) {
        0
    } else if !near((b - c * 2.0) - (f - e * 2.0)) {
        1
    } else if !near((d - c * 3.0 + b * 3.0 - a) - (g - f * 3.0 + e * 3.0 - d)) {
        2
    } else {
        3
    }
}

#[cfg(test)]
#[path = "../sheets_tests.rs"]
mod tests;
