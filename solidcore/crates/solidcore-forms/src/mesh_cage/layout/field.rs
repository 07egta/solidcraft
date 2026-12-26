//! Where a grid of squares would lie over the mesh: at each point of a [`Net`] a direction the
//! grid's lines run in, and the grid's nearest corner.
//!
//! Both are found by evening them out between neighbours, on a stack of coarser and coarser
//! copies of the net from the coarsest down, after Jakob, Tarini, Panozzo and Sorkine-Hornung,
//! "Instant field-aligned meshes" (2015). A direction counts the same turned by a quarter, a
//! corner the same moved by whole squares. Directions are compared as they are in space, so they
//! follow the ways a surface curves. The feature curves are lines of the grid, with its corners
//! on them where their [`Spacing`] puts them.
//!
//! Upstream: none.

use solidcore_kernel::math::det;
use solidcore_kernel::{Result, Vec3};

use super::super::source::unit;
use super::super::Ask;
use super::list::{at, put};
use super::net::{normal_of, Net, Place};
use super::spacing::Spacing;

/// How often each level is evened out, for directions and for corners, at least: a level of few
/// nodes is evened out more often, for as many steps as one of `FEW_NODES`.
const WAY_ROUNDS: usize = 12;
const SPOT_ROUNDS: usize = 16;
const FEW_NODES: usize = 2_000;
const MOST_ROUNDS: usize = 60;

/// A level is even when no direction turns by more than this in a round (radians), or no corner
/// moves by more of a square.
const STILL: f64 = 1e-4;

/// The most levels.
const MAX_LEVELS: usize = 32;

/// What holds a node of a level.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
enum Held {
    /// Nothing: inside a patch.
    #[default]
    Free,
    /// It is on a curve, this far along it.
    Curve(usize, f64),
    /// It is a corner.
    Corner,
}

/// One copy of the net, coarser than the one before.
#[derive(Clone, Debug, Default)]
struct Level {
    points: Vec<Vec3>,
    normals: Vec<Vec3>,
    /// How large the squares are at each node.
    sizes: Vec<f64>,
    held: Vec<Held>,
    /// How many points of the net each node stands for.
    weights: Vec<f64>,
    /// Each node's neighbours, one list after the other, and where each list starts.
    beside: Vec<(u32, f64)>,
    from: Vec<u32>,
    /// The node of the next level each node is part of.
    up: Vec<u32>,
    ways: Vec<Vec3>,
    spots: Vec<Vec3>,
}

/// The grid at each point of a net.
#[derive(Clone, Debug, Default)]
pub(super) struct Field {
    /// The direction of the grid's lines, along the surface; zero at a corner of the source.
    pub(super) ways: Vec<Vec3>,
    /// The nearest corner of the grid.
    pub(super) spots: Vec<Vec3>,
}

/// `v` less its part along the unit vector `normal`.
fn along_plane(v: Vec3, normal: Vec3) -> Vec3 {
    v - normal * normal.dot(v)
}

/// Any direction square to `normal`.
fn any_across(normal: Vec3) -> Vec3 {
    let [x, y, z] = [normal.x.abs(), normal.y.abs(), normal.z.abs()];
    let axis = if x <= y && x <= z {
        Vec3::new(1.0, 0.0, 0.0)
    } else if y <= z {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    unit(along_plane(axis, normal))
}

/// The two of the four directions of each of two crosses that are nearest each other.
fn matched(way: Vec3, normal: Vec3, other: Vec3, other_normal: Vec3) -> (Vec3, Vec3) {
    let ones = [way, normal.cross(way)];
    let others = [other, other_normal.cross(other)];
    let mut best = (-1.0, way, other);
    for a in ones {
        for b in others {
            let d = a.dot(b);
            if d.abs() > best.0 {
                best = (d.abs(), a, if d < 0.0 { b * -1.0 } else { b });
            }
        }
    }
    (best.1, best.2)
}

/// A grid of squares in a plane.
#[derive(Clone, Copy)]
struct Grid {
    corner: Vec3,
    axes: [Vec3; 2],
    sizes: [f64; 2],
}

impl Grid {
    /// The corner of the grid nearest `p`.
    fn nearest(&self, p: Vec3) -> Vec3 {
        let d = p - self.corner;
        let mut out = self.corner;
        for (axis, size) in self.axes.into_iter().zip(self.sizes) {
            if size > 0.0 {
                out = out + axis * ((d.dot(axis) / size).round() * size);
            }
        }
        out
    }
}

/// The point on both of two planes that is nearest their two points together.
fn on_both(p: Vec3, normal: Vec3, q: Vec3, other: Vec3) -> Vec3 {
    let middle = (p + q) * 0.5;
    let (a, b) = (normal.dot(p - middle), other.dot(q - middle));
    let c = normal.dot(other);
    // (near-parallel planes meet far away: the small term keeps the point between the two)
    let share = 1.0 / (1.0 - c * c + 1e-4);
    middle + normal * ((a - c * b) * share) + other * ((b - c * a) * share)
}

impl Level {
    /// How often to even this level out, `least` times or more.
    fn rounds(&self, least: usize) -> usize {
        let share = FEW_NODES / self.points.len().max(1);
        least.saturating_mul(share.max(1)).min(MOST_ROUNDS)
    }

    /// The finest level: `net` itself, with squares of `sizes`.
    fn of(net: &Net<'_>, sizes: &[f64]) -> Self {
        let count = net.points.len();
        let mut level = Self {
            points: net.points.clone(),
            sizes: sizes.to_vec(),
            weights: vec![1.0; count],
            from: vec![0],
            ..Self::default()
        };
        let mut ring = Vec::new();
        for p in 0..count {
            level.held.push(match net.place(p) {
                Place::Facet(_) => Held::Free,
                Place::Curve(curve, u) => Held::Curve(curve, u),
                Place::Corner(_) => Held::Corner,
            });
            let mut normal = Vec3::ZERO;
            for h in net.tri.fan(p) {
                normal += normal_of(net.tri.corners(h / 3).map(|q| net.point(q)));
            }
            level.normals.push(unit(normal));
            net.tri.ring(p, &mut ring);
            level.beside.extend(ring.iter().map(|&q| (q as u32, 1.0)));
            level.from.push(level.beside.len() as u32);
        }
        level
    }

    fn neighbours(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let from = |i: usize| at(&self.from, i) as usize;
        let list = self.beside.get(from(i)..from(i + 1)).unwrap_or(&[]);
        list.iter().map(|&(j, w)| (j as usize, w))
    }

    /// The next coarser level, each of its nodes one or two of this one: two joined ones that
    /// face alike, or follow each other on a curve. `None` when hardly any are left to pair.
    fn coarser(&mut self) -> Option<Self> {
        let count = self.points.len();
        let mut pairs: Vec<(f64, u32, u32)> = Vec::new();
        for i in 0..count {
            for (j, _) in self.neighbours(i).filter(|&(j, _)| j > i) {
                let score = match (at(&self.held, i), at(&self.held, j)) {
                    (Held::Free, Held::Free) => at(&self.normals, i).dot(at(&self.normals, j)),
                    (Held::Curve(a, _), Held::Curve(b, _)) if a == b => 1.0,
                    _ => continue,
                };
                let (a, b) = (at(&self.weights, i), at(&self.weights, j));
                let score = score * (a / b).min(b / a);
                if score > 0.0 {
                    pairs.push((score, i as u32, j as u32));
                }
            }
        }
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        const ALONE: u32 = u32::MAX;
        let mut partner = vec![ALONE; count];
        let mut joined = 0;
        for (_, i, j) in pairs {
            if at(&partner, i as usize) == ALONE && at(&partner, j as usize) == ALONE {
                put(&mut partner, i as usize, j);
                put(&mut partner, j as usize, i);
                joined += 1;
            }
        }
        if joined * 20 < count || joined == 0 {
            return None;
        }
        let mut next = Self::default();
        self.up = vec![0; count];
        for i in 0..count {
            let j = at(&partner, i);
            if j != ALONE && (j as usize) < i {
                continue;
            }
            let id = next.points.len() as u32;
            put(&mut self.up, i, id);
            if j == ALONE {
                next.points.push(at(&self.points, i));
                next.normals.push(at(&self.normals, i));
                next.sizes.push(at(&self.sizes, i));
                next.held.push(at(&self.held, i));
                next.weights.push(at(&self.weights, i));
                continue;
            }
            let j = j as usize;
            put(&mut self.up, j, id);
            let (a, b) = (at(&self.weights, i), at(&self.weights, j));
            let share = 1.0 / (a + b);
            let mean = |of: &[Vec3]| (at(of, i) * a + at(of, j) * b) * share;
            // on a curve the node stays where the heavier of the two is
            let held = at(&self.held, if a >= b { i } else { j });
            next.points.push(if held == Held::Free {
                mean(&self.points)
            } else {
                at(&self.points, if a >= b { i } else { j })
            });
            next.normals.push(unit(mean(&self.normals)));
            next.sizes
                .push((at(&self.sizes, i) * a + at(&self.sizes, j) * b) * share);
            next.held.push(held);
            next.weights.push(a + b);
        }
        let mut links: Vec<(u32, u32, f64)> = Vec::new();
        for i in 0..count {
            let a = at(&self.up, i);
            let ends = self.neighbours(i).map(|(j, w)| (a, at(&self.up, j), w));
            links.extend(ends.filter(|&(a, b, _)| a != b));
        }
        links.sort_unstable_by_key(|&(a, b, _)| (a, b));
        next.from.push(0);
        let mut links = links.into_iter().peekable();
        for i in 0..next.points.len() as u32 {
            while let Some((_, b, mut weight)) = links.next_if(|&(a, _, _)| a == i) {
                while let Some((.., more)) = links.next_if(|&(a, c, _)| (a, c) == (i, b)) {
                    weight += more;
                }
                next.beside.push((b, weight));
            }
            next.from.push(next.beside.len() as u32);
        }
        Some(next)
    }

    /// Evens the directions out: each free node's becomes the mean of its neighbours', each
    /// turned by the quarters that bring it nearest.
    fn even_ways(&mut self, rounds: usize) {
        for round in 0..rounds {
            let count = self.points.len();
            let mut turning = false;
            for k in 0..count {
                // there and back, so nothing spreads faster one way
                let i = if round % 2 == 0 { k } else { count - 1 - k };
                if at(&self.held, i) != Held::Free {
                    continue;
                }
                let normal = at(&self.normals, i);
                let own = at(&self.ways, i);
                let mut sum = own;
                let mut total = 0.0;
                for (j, weight) in self.neighbours(i) {
                    let (way, other) = match at(&self.held, j) {
                        Held::Corner => continue,
                        Held::Free => (at(&self.ways, j), at(&self.normals, j)),
                        // a curve's own way, as seen from this side of it
                        Held::Curve(..) => (unit(along_plane(at(&self.ways, j), normal)), normal),
                    };
                    if way == Vec3::ZERO {
                        continue;
                    }
                    let (a, b) = matched(sum, normal, way, other);
                    let next = unit(along_plane(a * total + b * weight, normal));
                    if next != Vec3::ZERO {
                        sum = next;
                    }
                    total += weight;
                }
                // (a quarter of a turn is none)
                let turn = own.dot(sum).abs().max(normal.cross(own).dot(sum).abs());
                turning |= turn < 1.0 - 0.5 * STILL * STILL;
                put(&mut self.ways, i, sum);
            }
            if !turning {
                break;
            }
        }
    }

    /// The grid at node `i` as seen on a plane with `normal`.
    fn grid(&self, i: usize, normal: Vec3, way: Vec3, spacings: &[Spacing]) -> Grid {
        let size = at(&self.sizes, i);
        let along = match at(&self.held, i) {
            Held::Curve(curve, u) => spacings.get(curve).map_or(size, |s| s.size(u)),
            _ => size,
        };
        Grid {
            corner: at(&self.spots, i),
            axes: [way, normal.cross(way)],
            sizes: [along, size],
        }
    }

    /// Evens the corners out: each free node's becomes the mean of its neighbours', each moved
    /// by the squares that bring it nearest.
    fn even_spots(&mut self, rounds: usize, net: &Net<'_>, spacings: &mut [Spacing]) {
        for round in 0..rounds {
            let count = self.points.len();
            let mut moving = false;
            for k in 0..count {
                let i = if round % 2 == 0 { k } else { count - 1 - k };
                if at(&self.held, i) != Held::Free {
                    continue;
                }
                let (point, normal) = (at(&self.points, i), at(&self.normals, i));
                let way = at(&self.ways, i);
                let mut own = self.grid(i, normal, way, spacings);
                let mut total = 0.0;
                for (j, weight) in self.neighbours(i) {
                    let there = at(&self.points, j);
                    let (middle, other) = if at(&self.held, j) == Held::Free {
                        let other = at(&self.normals, j);
                        let grid = self.grid(j, other, at(&self.ways, j), spacings);
                        (on_both(point, normal, there, other), grid)
                    } else {
                        let middle = (point + there) * 0.5;
                        let middle = middle - normal * normal.dot(middle - point);
                        let seen = unit(along_plane(at(&self.ways, j), normal));
                        let seen = if seen == Vec3::ZERO { way } else { seen };
                        (middle, self.grid(j, normal, seen, spacings))
                    };
                    let mine = own.nearest(middle);
                    let theirs = other.nearest(mine);
                    let sum = (mine * total + theirs * weight) * (1.0 / (total + weight));
                    own.corner = sum - normal * normal.dot(sum - point);
                    total += weight;
                }
                let spot = own.nearest(point);
                let moved = (spot - at(&self.spots, i)).length();
                moving |= moved > STILL * at(&self.sizes, i);
                put(&mut self.spots, i, spot);
            }
            let turned = self.shift_loops(net, spacings);
            if !moving && !turned {
                break;
            }
        }
    }

    /// Turns the points of each loop to where the grids beside it would have them. Whether there
    /// are loops.
    fn shift_loops(&mut self, net: &Net<'_>, spacings: &mut [Spacing]) -> bool {
        let mut wanted = vec![(0.0, 0.0); spacings.len()];
        let mut any = false;
        for i in 0..self.points.len() {
            let Held::Curve(id, u) = at(&self.held, i) else {
                continue;
            };
            if !net.curves.all.get(id).is_some_and(|c| c.closed) {
                continue;
            }
            any = true;
            let (spot, way) = (at(&self.spots, i), at(&self.ways, i));
            let size = spacings.get(id).map_or(0.0, |s| s.size(u));
            for (j, weight) in self.neighbours(i) {
                if at(&self.held, j) != Held::Free || size <= 0.0 {
                    continue;
                }
                let normal = at(&self.normals, j);
                let there = self
                    .grid(j, normal, at(&self.ways, j), spacings)
                    .nearest(spot);
                let turn = std::f64::consts::TAU * (there - spot).dot(way) / size;
                if let Some((x, y)) = wanted.get_mut(id) {
                    *x += weight * det::cos(turn);
                    *y += weight * det::sin(turn);
                }
            }
        }
        if !any {
            return false;
        }
        for ((x, y), spacing) in wanted.into_iter().zip(spacings.iter_mut()) {
            if x != 0.0 || y != 0.0 {
                let shift = spacing.shift + det::atan2(y, x) / std::f64::consts::TAU;
                spacing.shift = shift.rem_euclid(1.0);
            }
        }
        self.pin(net, spacings);
        true
    }

    /// Puts the corners of the nodes on curves where the spacing has them.
    fn pin(&mut self, net: &Net<'_>, spacings: &[Spacing]) {
        for i in 0..self.points.len() {
            if let Held::Curve(id, u) = at(&self.held, i) {
                if let (Some(curve), Some(spacing)) = (net.curves.all.get(id), spacings.get(id)) {
                    let (_, _, spot) = spacing.pin(net.source, curve, u);
                    put(&mut self.spots, i, spot);
                }
            }
        }
    }

    /// The directions and corners the nodes start with where a curve or a corner holds them;
    /// zero elsewhere.
    fn hold(&mut self, net: &Net<'_>, spacings: &[Spacing]) {
        self.ways = vec![Vec3::ZERO; self.points.len()];
        self.spots.clone_from(&self.points);
        for i in 0..self.points.len() {
            if let Held::Curve(id, u) = at(&self.held, i) {
                if let Some(curve) = net.curves.all.get(id) {
                    put(&mut self.ways, i, curve.direction(net.source, u));
                }
            }
        }
        self.pin(net, spacings);
    }
}

/// The nodes of a level with what they hold taken from the level above.
fn taken(finer: &mut Level, coarser: &Level, spots: bool) {
    for i in 0..finer.points.len() {
        if at(&finer.held, i) != Held::Free {
            continue;
        }
        let up = at(&finer.up, i) as usize;
        let normal = at(&finer.normals, i);
        if spots {
            let (spot, point) = (at(&coarser.spots, up), at(&finer.points, i));
            let spot = spot - normal * normal.dot(spot - point);
            put(&mut finer.spots, i, spot);
        } else {
            let way = unit(along_plane(at(&coarser.ways, up), normal));
            let way = if way == Vec3::ZERO {
                any_across(normal)
            } else {
                way
            };
            put(&mut finer.ways, i, way);
        }
    }
}

/// The nodes of a level with the directions of the level below, the heavier of two where both
/// are free.
fn restricted(coarser: &mut Level, finer: &Level) {
    let mut heaviest = vec![0.0; coarser.points.len()];
    for i in 0..finer.points.len() {
        let up = at(&finer.up, i) as usize;
        let weight = at(&finer.weights, i);
        if at(&coarser.held, up) == Held::Free && weight > at(&heaviest, up) {
            put(&mut heaviest, up, weight);
            let normal = at(&coarser.normals, up);
            let way = unit(along_plane(at(&finer.ways, i), normal));
            let way = if way == Vec3::ZERO {
                any_across(normal)
            } else {
                way
            };
            put(&mut coarser.ways, up, way);
        }
    }
}

impl Field {
    /// The grid over `net` with squares of `sizes` at its points and the corners on its curves
    /// at `spacings`, whose loops are turned to fit.
    ///
    /// # Errors
    /// `ask`'s.
    pub(super) fn over(
        net: &Net<'_>,
        sizes: &[f64],
        spacings: &mut [Spacing],
        ask: Ask<'_>,
    ) -> Result<Self> {
        let mut levels = vec![Level::of(net, sizes)];
        while levels.len() < MAX_LEVELS {
            ask()?;
            let Some(next) = levels.last_mut().and_then(Level::coarser) else {
                break;
            };
            levels.push(next);
        }
        for level in &mut levels {
            level.hold(net, spacings);
        }
        // from the coarsest down, each starting from the one above
        let mut above: Option<Level> = None;
        let mut done = Vec::new();
        while let Some(mut level) = levels.pop() {
            ask()?;
            if let Some(above) = &above {
                taken(&mut level, above, false);
            } else {
                for i in 0..level.points.len() {
                    if at(&level.held, i) == Held::Free {
                        let way = any_across(at(&level.normals, i));
                        put(&mut level.ways, i, way);
                    }
                }
            }
            level.even_ways(level.rounds(WAY_ROUNDS));
            done.extend(above.replace(level));
        }
        done.extend(above);
        // `done` runs from the coarsest to the finest: up it with the finest's directions
        let mut levels = Vec::new();
        while let Some(mut level) = done.pop() {
            if let Some(finer) = levels.last() {
                restricted(&mut level, finer);
            }
            levels.push(level);
        }
        let mut above: Option<Level> = None;
        while let Some(mut level) = levels.pop() {
            ask()?;
            level.pin(net, spacings);
            if let Some(above) = &above {
                taken(&mut level, above, true);
            }
            level.even_spots(level.rounds(SPOT_ROUNDS), net, spacings);
            above = Some(level);
        }
        let finest = above.unwrap_or_default();
        Ok(Self {
            ways: finest.ways,
            spots: finest.spots,
        })
    }
}
