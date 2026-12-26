//! The limit surface of a cage as few bicubic B-spline sheets: the quads between the vertices
//! where the grid of the cage is uneven, merged into rectangles of as many as fit.
//!
//! Inside a rectangle every vertex has four quads and no crease, so the limit surface there is
//! one bicubic spline with a knot line along each line of the cage. Only a quad at an uneven
//! vertex, which is always at a rectangle's corner, needs a few lines more: the surface has ever
//! smaller pieces towards such a vertex, and is taken as [`Patches`] gives it, the surface the
//! fit measured. A knot line is kept only as sharp as the surface is across it.
//!
//! A sheet's sides are cut where another sheet's corner is on them, so sheets beside each other
//! have the same edges.

use std::collections::{BTreeSet, BinaryHeap};

use solidcore_kernel::eval::vec::VecExt;
use solidcore_kernel::{Result, Vec3};

use super::super::{bad, Ask};
use super::net::{Net, Refined, Rule, Side};
use super::patches::Patches;
use crate::form_limit::ControlCage;

/// How far apart, in parts of the largest coordinate, two sides of a knot line may be in a
/// derivative that counts as the same.
const SAME: f64 = 1e-11;

/// A bicubic B-spline surface over a rectangle of a cage's quads, cut nowhere.
#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    /// The knots along U and along V, clamped at both ends; a large quad of the cage is 1 long.
    pub knots: [Vec<f64>; 2],
    /// The control points, U fastest: along each way four fewer than its knots.
    pub points: Vec<Vec3>,
    /// The corners of its boundary in U and V, counter-clockwise: its own four, and those of the
    /// sheets beside it.
    pub wire: Vec<[f64; 2]>,
}

/// A quad and which of its corners is at the rectangle's low U and V.
type Cell = (u32, usize);

/// A rectangle of quads, row by row.
#[derive(Clone, Debug)]
struct Block {
    rows: Vec<Vec<Cell>>,
}

/// The limit surface of `cage` as sheets, refined as [`super::fit`] refines it. The cage is one of
/// large quads divided evenly `steps` times, in the order [`ControlCage::step`] divides them: a
/// sheet has whole ones.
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
    let net = Net::of(&large)?;
    let blocks = Grid::new(&net).blocks(ask)?;
    let mut corners = BTreeSet::new();
    for block in &blocks {
        corners.extend(block.corners(&net));
    }
    let mut out = Vec::new();
    for block in &blocks {
        ask()?;
        let lattice = Lattice::of(block, steps + levels, surface.patches())
            .ok_or_else(|| bad("a patch of the cage is missing"))?;
        out.push(lattice.sheet(steps, levels, block.wire(&net, &corners))?);
    }
    Ok(out)
}

/// How many sheets [`sheets`] makes of `cage`, a cage of quads not divided.
///
/// # Errors
/// [`sheets`]'s.
pub fn count(cage: &ControlCage, ask: Ask<'_>) -> Result<usize> {
    Ok(Grid::new(&Net::of(cage)?).blocks(ask)?.len())
}

/// The cage whose quads, each divided in four, are `cage`'s: its points stay, unused ones too.
fn undivided(cage: &ControlCage) -> Option<ControlCage> {
    let mut faces = Vec::new();
    let mut edges = std::collections::BTreeMap::new();
    for four in cage.faces.chunks(4) {
        let mut face = Vec::new();
        for (i, part) in four.iter().enumerate() {
            let (&[from, middle, centre, _], next) = (part.as_slice().first_chunk()?, four.get((i + 1) % 4)?);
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

/// The corner `k` places on from a cell's first.
fn corner(net: &Net, (quad, turn): Cell, k: usize) -> u32 {
    let quad = net.faces.get(quad as usize);
    quad.and_then(|q| q.get((turn + k) % 4))
        .copied()
        .unwrap_or(super::net::NONE)
}

impl Block {
    /// How good it is to have: many quads, and rather a broad sheet than a long strip.
    fn worth(&self) -> usize {
        let (wide, high) = (self.rows.first().map_or(0, Vec::len), self.rows.len());
        wide * high * wide.min(high)
    }

    fn cells(&self) -> impl Iterator<Item = u32> + '_ {
        self.rows.iter().flatten().map(|&(quad, _)| quad)
    }

    /// The cells along side `s` (low V, high U, high V, low U), from low to high.
    fn side(&self, s: usize) -> Vec<Cell> {
        match s {
            0 => self.rows.first().cloned().unwrap_or_default(),
            1 => self.rows.iter().filter_map(|r| r.last().copied()).collect(),
            2 => self.rows.last().cloned().unwrap_or_default(),
            _ => self
                .rows
                .iter()
                .filter_map(|r| r.first().copied())
                .collect(),
        }
    }

    fn put(&mut self, s: usize, cells: Vec<Cell>) {
        match s {
            0 => self.rows.insert(0, cells),
            2 => self.rows.push(cells),
            _ => {
                for (row, cell) in self.rows.iter_mut().zip(cells) {
                    row.insert(if s == 1 { row.len() } else { 0 }, cell);
                }
            }
        }
    }

    /// The vertices along its boundary, counter-clockwise from low U and V, with their places.
    fn boundary(&self, net: &Net) -> Vec<(u32, [f64; 2])> {
        let [mut out, up, back, down]: [Vec<(u32, [f64; 2])>; 4] = {
            let wide = self.rows.first().map_or(0, Vec::len) as f64;
            let high = self.rows.len() as f64;
            [0, 1, 2, 3].map(|s| {
                let along = (0u32..).map(f64::from).zip(self.side(s));
                along
                    .map(|(i, cell)| match s {
                        0 => (corner(net, cell, 0), [i, 0.0]),
                        1 => (corner(net, cell, 1), [wide, i]),
                        2 => (corner(net, cell, 2), [i + 1.0, high]),
                        _ => (corner(net, cell, 3), [0.0, i + 1.0]),
                    })
                    .collect()
            })
        };
        out.extend(up);
        out.extend(back.into_iter().rev());
        out.extend(down.into_iter().rev());
        out
    }

    fn corners(&self, net: &Net) -> [u32; 4] {
        let at = |row: Option<&Vec<Cell>>, last: bool, k: usize| {
            let cell = row.and_then(|r| if last { r.last() } else { r.first() });
            cell.map_or(super::net::NONE, |&cell| corner(net, cell, k))
        };
        let (low, high) = (self.rows.first(), self.rows.last());
        [
            at(low, false, 0),
            at(low, true, 1),
            at(high, true, 2),
            at(high, false, 3),
        ]
    }

    fn wire(&self, net: &Net, corners: &BTreeSet<u32>) -> Vec<[f64; 2]> {
        let around = self.boundary(net).into_iter();
        around
            .filter(|(v, _)| corners.contains(v))
            .map(|(_, place)| place)
            .collect()
    }
}

/// Which quads may be in one rectangle.
struct Grid<'a> {
    net: &'a Net,
    /// Whether the surface is one smooth spline across an edge that ends at each vertex.
    even: Vec<bool>,
}

impl<'a> Grid<'a> {
    fn new(net: &'a Net) -> Self {
        let even = (0u32..).zip(&net.rules).map(|(v, rule)| match rule {
            Rule::Smooth => net.valence(v) == 4,
            Rule::Crease(ends) => {
                let sides: Vec<(u32, &Side)> = net.sides_at(v).collect();
                let open = sides.iter().any(|(_, side)| side.open());
                // two quads on each side of the crease: one edge between them
                let halved = |inner: &Side| {
                    inner.faces.iter().all(|&f| {
                        sides
                            .iter()
                            .filter(|(_, side)| side.faces.contains(&f))
                            .any(|(_, side)| ends.contains(&side.other(v)))
                    })
                };
                let inner = || sides.iter().filter(|(_, side)| !side.sharp);
                inner().count() == if open { 1 } else { 2 } && inner().all(|(_, e)| halved(e))
            }
            Rule::Dart(_) | Rule::Corner => false,
        });
        Self {
            net,
            even: even.collect(),
        }
    }

    fn is_even(&self, v: u32) -> bool {
        self.even.get(v as usize).copied().unwrap_or(false)
    }

    /// The quads in rectangles: the best there is around any quad, then the best among those left,
    /// and so on.
    fn blocks(&self, ask: Ask<'_>) -> Result<Vec<Block>> {
        let mut used = vec![false; self.net.faces.len()];
        let mut found = Vec::new();
        for quad in 0..self.net.faces.len() as u32 {
            ask()?;
            found.push(self.grown(quad, &used));
        }
        let mut order: BinaryHeap<(usize, std::cmp::Reverse<u32>)> = (0u32..)
            .zip(&found)
            .map(|(quad, block)| (block.worth(), std::cmp::Reverse(quad)))
            .collect();
        let taken = |used: &[bool], f: u32| used.get(f as usize).copied().unwrap_or(true);
        let mut out = Vec::new();
        while let Some((_, std::cmp::Reverse(quad))) = order.pop() {
            if taken(&used, quad) {
                continue;
            }
            let Some(block) = found.get_mut(quad as usize) else {
                continue;
            };
            if block.cells().any(|f| taken(&used, f)) {
                ask()?;
                *block = self.grown(quad, &used);
                order.push((block.worth(), std::cmp::Reverse(quad)));
                continue;
            }
            for f in block.cells() {
                if let Some(slot) = used.get_mut(f as usize) {
                    *slot = true;
                }
            }
            out.push(block.clone());
        }
        Ok(out)
    }

    /// The rectangle grown from `quad`, each time by the side that adds the most.
    fn grown(&self, quad: u32, used: &[bool]) -> Block {
        let mut block = Block {
            rows: vec![vec![(quad, 0)]],
        };
        let mut held: BTreeSet<u32> = (0..4).map(|k| corner(self.net, (quad, 0), k)).collect();
        loop {
            let next = (0usize..4)
                .filter_map(|s| Some((s, self.beside(&block, s, used, &held)?)))
                .max_by_key(|(s, cells)| (cells.len(), std::cmp::Reverse(*s)));
            let Some((s, cells)) = next else {
                return block;
            };
            for &cell in &cells {
                held.extend((0..4).map(|k| corner(self.net, cell, k)));
            }
            block.put(s, cells);
        }
    }

    /// The cells past side `s` of `block`, where all are there, free, and smoothly joined to it
    /// and each other, and do not meet it again all the way round a part.
    fn beside(
        &self,
        block: &Block,
        s: usize,
        used: &[bool],
        held: &BTreeSet<u32>,
    ) -> Option<Vec<Cell>> {
        // the side's ends in a cell of the block, low then high, and the low one in the one past it
        let (low, high, past_low) = match s {
            0 => (0, 1, 3),
            1 => (1, 2, 0),
            2 => (3, 2, 0),
            _ => (0, 3, 1),
        };
        // the corners of the new cells away from the block
        let (far_low, far_high) = match s {
            0 => (0, 1),
            1 => (1, 2),
            2 => (3, 2),
            _ => (0, 3),
        };
        let mut out: Vec<Cell> = Vec::new();
        let mut far = Vec::new();
        for cell in block.side(s) {
            let [a, b] = [low, high].map(|k| corner(self.net, cell, k));
            let (_, side) = self.net.sides_at(a).find(|(_, side)| side.other(a) == b)?;
            if side.sharp || !(self.is_even(a) && self.is_even(b)) {
                return None;
            }
            let [f, g] = side.faces;
            let quad = if f == cell.0 { g } else { f };
            if used.get(quad as usize).copied().unwrap_or(true) {
                return None;
            }
            let at = self.net.faces.get(quad as usize)?;
            let at = at.iter().position(|&v| v == a)?;
            let cell = (quad, (at + 4 - past_low) % 4);
            let end = corner(self.net, cell, far_low);
            if let Some(&before) = out.last() {
                // the edge between it and the one before
                let between = self.net.sides_at(a).find(|(_, side)| side.other(a) == end)?;
                let shared = corner(self.net, before, far_high) == end;
                if !shared || between.1.sharp || !self.is_even(end) {
                    return None;
                }
            } else {
                far.push(end);
            }
            far.push(corner(self.net, cell, far_high));
            out.push(cell);
        }
        let apart: BTreeSet<u32> = far.iter().copied().collect();
        (apart.len() == far.len() && apart.is_disjoint(held)).then_some(out)
    }
}

/// The surface over a rectangle as bicubic Bézier pieces, their control points in one net: every
/// third line of it is one that two pieces share.
struct Lattice {
    /// How many pieces it has along U and along V.
    pieces: [usize; 2],
    /// U fastest: three a piece and one more each way.
    points: Vec<Vec3>,
}

impl Lattice {
    /// `block`'s pieces out of `patches`, the patches of the cage refined `levels` times.
    fn of(block: &Block, levels: usize, patches: &[[Vec3; 16]]) -> Option<Self> {
        let fine = 1usize << levels;
        let wide = block.rows.first()?.len() * fine;
        let high = block.rows.len() * fine;
        let row = 3 * wide + 1;
        let mut points = vec![Vec3::ZERO; row * (3 * high + 1)];
        let leaves = fine * fine;
        let span = 3 * fine;
        for (j, cells) in block.rows.iter().enumerate() {
            for (i, &(quad, turn)) in cells.iter().enumerate() {
                let (u, v) = (i * span, j * span);
                let mut around = [
                    [u, v],
                    [u + span, v],
                    [u + span, v + span],
                    [u, v + span],
                ];
                around.rotate_right(turn % 4);
                let first = quad as usize * leaves;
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
            }
        }
        Some(Self {
            pieces: [wide, high],
            points,
        })
    }

    /// The spline with the fewest knots, and `wire`: its large quads were divided `steps` times,
    /// and those then refined `levels` times.
    fn sheet(&self, steps: usize, levels: usize, wire: Vec<[f64; 2]>) -> Result<Sheet> {
        let (quad, whole) = (1 << levels, (1usize << (steps + levels)) as f64);
        let [wide, high] = self.pieces;
        let size = self.points.iter().fold(0.0, |size: f64, p| {
            size.max(p.x.abs()).max(p.y.abs()).max(p.z.abs())
        });
        let rows: Vec<Vec<Vec3>> = self
            .points
            .chunks(3 * wide + 1)
            .map(<[Vec3]>::to_vec)
            .collect();
        let columns = turned(&rows);
        let across = Knots::of(&rows, wide, quad, SAME * size);
        let up = Knots::of(&columns, high, quad, SAME * size);
        let rows: Vec<Vec<Vec3>> = rows.iter().map(|row| across.controls(row)).collect();
        let columns: Vec<Vec<Vec3>> = turned(&rows).iter().map(|c| up.controls(c)).collect();
        let points = turned(&columns).concat();
        if points.iter().any(|p| !p.is_finite()) {
            return Err(bad("a patch of the cage is not finite"));
        }
        Ok(Sheet {
            knots: [across, up].map(|k| k.values.iter().map(|&t| t as f64 / whole).collect()),
            points,
            wire,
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
