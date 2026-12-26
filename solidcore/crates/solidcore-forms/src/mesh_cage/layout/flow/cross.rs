//! The directions a grid's lines run in on each triangle of a [`Net`]: along the feature curves,
//! along the ways the surface curves most and least where these differ, and turning as little as
//! may be elsewhere. A direction counts the same turned by a quarter.
//!
//! The directions are complex numbers to the fourth power, made even over the net by steps of a
//! diffusion after each of which they are made one long again: with that, points the lines turn
//! around that need not be there meet and vanish.
//!
//! Upstream: none.

use std::f64::consts::{FRAC_PI_2, PI};

use solidcore_kernel::math::det;
use solidcore_kernel::{Result, Vec3};

use super::super::super::source::unit;
use super::super::super::Ask;
use super::super::list::at;
use super::super::net::{normal_of, Net};
use super::super::tri::{next, prev, NONE};
use super::skyline::{Factor, Rows};

/// A vector of the plane.
pub(super) type Flat = [f64; 2];

/// How far the ways the surface curves are evened out, and the directions in a step, in square
/// roots of the area.
const CURVING_REACH: f64 = 0.02;
const REACH: f64 = 0.02;

/// How strongly the directions follow the curving, against how much they are to be even.
const FOLLOW: f64 = 0.02;

/// How much less the surface may curve one way than across it and still be followed fully: this
/// many turns (radians) over the whole of it.
const CURVED: f64 = 3.0;

/// The steps, and those a tenth as long after them.
const STEPS: usize = 40;

/// How strongly triangles at a feature curve hold their direction.
const HELD: f64 = 1e4;

pub(super) fn times([a, b]: Flat, [c, d]: Flat) -> Flat {
    [a * c - b * d, a * d + b * c]
}

/// The unit vector at `angle`.
pub(super) fn turned(angle: f64) -> Flat {
    [det::cos(angle), det::sin(angle)]
}

fn angle_of([x, y]: Flat) -> f64 {
    det::atan2(y, x)
}

fn size([x, y]: Flat) -> f64 {
    x.hypot(y)
}

/// The directions over a net.
#[derive(Clone, Debug)]
pub(super) struct Cross {
    /// The direction of the grid's lines on each triangle, against its first side (radians).
    pub(super) angles: Vec<f64>,
    /// The corners of each triangle in its own plane, the first at 0 and the second along x.
    pub(super) flat: Vec<[Flat; 3]>,
}

/// The triangle of `corners` laid flat.
fn laid(corners: [Vec3; 3]) -> [Flat; 3] {
    let [a, b, c] = corners;
    let x = unit(b - a);
    let y = unit(normal_of(corners)).cross(x);
    let of = |v: Vec3| [v.dot(x), v.dot(y)];
    [[0.0, 0.0], of(b - a), of(c - a)]
}

impl Cross {
    /// The vector along side `h`, in the plane of its triangle.
    pub(super) fn side(&self, h: usize) -> Flat {
        let corners = self.flat.get(h / 3).copied().unwrap_or_default();
        let (a, b) = (at(&corners, h % 3), at(&corners, next(h) % 3));
        [b[0] - a[0], b[1] - a[1]]
    }

    fn area(&self, f: usize) -> f64 {
        let (a, b) = (self.side(3 * f), self.side(3 * f + 1));
        0.5 * (a[0] * b[1] - a[1] * b[0]).max(0.0)
    }

    /// What is added to an angle on the triangle of `h` to have it on the one across.
    pub(super) fn across(&self, net: &Net<'_>, h: usize) -> f64 {
        angle_of(self.side(net.tri.twin(h))) + PI - angle_of(self.side(h))
    }

    /// The even directions over `net`.
    ///
    /// # Errors
    /// `ask`'s; `InvalidInput` for a net too large.
    pub(super) fn over(net: &Net<'_>, ask: Ask<'_>) -> Result<Self> {
        let count = net.tri.sides() / 3;
        let flat = (0..count)
            .map(|f| laid(net.tri.corners(f).map(|p| net.point(p))))
            .collect();
        let mut made = Self {
            angles: vec![0.0; count],
            flat,
        };
        let areas: Vec<f64> = (0..count).map(|f| made.area(f)).collect();
        let whole: f64 = areas.iter().sum();
        // the ways it curves, which count the same turned by a half
        let bent = made.bent(net);
        let evened = made.system(net, &areas, 2, CURVING_REACH * CURVING_REACH * whole, &[]);
        let bent = solved(&Factor::of(&evened, ask)?, weighted(&areas, &bent));
        let wanted: Vec<Flat> = bent
            .iter()
            .map(|&way| {
                let much = (size(way) * whole.sqrt() / CURVED).min(1.0);
                let twice = turned(2.0 * angle_of(way));
                twice.map(|v| v * much * much)
            })
            .collect();
        let held = made.held(net);
        // first those nearest to what is wanted
        let follow: Vec<f64> = areas
            .iter()
            .zip(&wanted)
            .map(|(area, &want)| area * (size(want) + 1e-4))
            .collect();
        let first = made.system(net, &follow, 4, 0.01 * whole, &held);
        let start = made.pulled(net, &weighted(&areas, &wanted), &held, 0.01 * whole);
        let mut ways = solved(&Factor::of(&first, ask)?, start);
        for reach in [REACH * whole, 0.1 * REACH * whole] {
            let factor = Factor::of(&made.system(net, &areas, 4, reach, &held), ask)?;
            for _ in 0..STEPS {
                ask()?;
                let even = ways.iter().zip(&wanted).zip(&areas);
                let right: Vec<Flat> = even
                    .map(|((&way, want), area)| {
                        let long = size(way).max(1e-300);
                        [0, 1].map(|k| {
                            area * ((1.0 - FOLLOW) * at(&way, k) / long + FOLLOW * at(want, k))
                        })
                    })
                    .collect();
                ways = solved(&factor, made.pulled(net, &right, &held, reach));
            }
        }
        made.angles = ways
            .iter()
            .enumerate()
            .map(|(f, &way)| at(&held, f).unwrap_or_else(|| 0.25 * angle_of(way)))
            .collect();
        Ok(made)
    }

    /// The direction each triangle at a feature curve is held to: the curve's, or the middle of
    /// those of two or three.
    fn held(&self, net: &Net<'_>) -> Vec<Option<f64>> {
        (0..self.flat.len())
            .map(|f| {
                let sides = [0, 1, 2].map(|k| 3 * f + k);
                let sum = sides
                    .iter()
                    .filter(|&&h| net.tri.sharp(h))
                    .map(|&h| turned(4.0 * angle_of(self.side(h))))
                    .reduce(|a, b| [a[0] + b[0], a[1] + b[1]])?;
                Some(0.25 * angle_of(sum))
            })
            .collect()
    }

    /// How strongly the triangles beside side `h` are held to each other: not over a feature.
    fn tie(&self, net: &Net<'_>, h: usize) -> f64 {
        let t = net.tri.twin(h);
        if t == NONE || net.tri.sharp(h) {
            return 0.0;
        }
        let long = size(self.side(h));
        let far = 2.0 * (self.area(h / 3) + self.area(t / 3)) / (3.0 * long).max(1e-300);
        long / far.max(1e-3 * long)
    }

    /// The system that evens `turns`-fold directions out over `reach` (an area): two unknowns a
    /// triangle.
    fn system(
        &self,
        net: &Net<'_>,
        areas: &[f64],
        turns: usize,
        reach: f64,
        held: &[Option<f64>],
    ) -> Rows {
        let mut rows = Rows::new(2 * self.flat.len());
        for (f, &area) in areas.iter().enumerate() {
            let mut own = area + 1e-300;
            for h in [0, 1, 2].map(|k| 3 * f + k) {
                let tie = reach * self.tie(net, h);
                if tie <= 0.0 {
                    continue;
                }
                own += tie;
                // what the one across says here
                let g = net.tri.twin(h) / 3;
                let [c, s] = turned(turns as f64 * self.across(net, h));
                rows.add(2 * f, 2 * g, -tie * c);
                rows.add(2 * f, 2 * g + 1, -tie * s);
                rows.add(2 * f + 1, 2 * g, tie * s);
                rows.add(2 * f + 1, 2 * g + 1, -tie * c);
            }
            if held.get(f).is_some_and(Option::is_some) {
                own += HELD * self.weight(net, f, reach);
            }
            rows.add(2 * f, 2 * f, own);
            rows.add(2 * f + 1, 2 * f + 1, own);
        }
        rows.settle();
        rows
    }

    /// What a triangle weighs in [`Self::system`].
    fn weight(&self, net: &Net<'_>, f: usize, reach: f64) -> f64 {
        let ties = [0, 1, 2].map(|k| self.tie(net, 3 * f + k));
        self.area(f) + reach * ties.iter().sum::<f64>()
    }

    /// `right` with what holds the triangles that are.
    fn pulled(&self, net: &Net<'_>, right: &[Flat], held: &[Option<f64>], reach: f64) -> Vec<Flat> {
        let one = |(f, &[x, y]): (usize, &Flat)| match at(held, f) {
            Some(angle) => {
                let much = HELD * self.weight(net, f, reach);
                let [c, s] = turned(4.0 * angle);
                [x + much * c, y + much * s]
            }
            None => [x, y],
        };
        right.iter().enumerate().map(one).collect()
    }

    /// How much more the surface curves one way than across it on each triangle, as a vector at
    /// twice the angle of that way: from what the shades of its corners turn by.
    fn bent(&self, net: &Net<'_>) -> Vec<Flat> {
        // the way the net faces at each point, on each side of a feature curve
        let shade = |h: usize| {
            let facet = |h: usize| {
                let corners = net.tri.corners(h / 3).map(|p| net.point(p));
                normal_of(corners)
            };
            let mut sum = facet(h);
            let mut there = h;
            let mut round = false;
            for _ in 0..64 {
                if net.tri.sharp(there) || net.tri.twin(there) == NONE {
                    break;
                }
                there = next(net.tri.twin(there));
                if there == h {
                    round = true;
                    break;
                }
                sum = sum + facet(there);
            }
            there = h;
            for _ in 0..64 {
                let back = prev(there);
                if round || net.tri.sharp(back) || net.tri.twin(back) == NONE {
                    break;
                }
                there = net.tri.twin(back);
                sum = sum + facet(there);
            }
            unit(sum)
        };
        (0..self.flat.len())
            .map(|f| {
                let corners = net.tri.corners(f).map(|p| net.point(p));
                let x = unit(at(&corners, 1) - at(&corners, 0));
                let y = unit(normal_of(corners)).cross(x);
                let shades = [0, 1, 2].map(|k| shade(3 * f + k));
                // the least squares over the sides of [[a, b], [b, c]] times the side
                let (mut m, mut r) = ([[0.0; 3]; 3], [0.0; 3]);
                for k in 0..3 {
                    let [u, v] = self.side(3 * f + k);
                    let turn = at(&shades, (k + 1) % 3) - at(&shades, k);
                    for (row, value) in [([u, v, 0.0], turn.dot(x)), ([0.0, u, v], turn.dot(y))] {
                        for (i, a) in row.iter().enumerate() {
                            if let (Some(line), Some(slot)) = (m.get_mut(i), r.get_mut(i)) {
                                *slot += a * value;
                                for (slot, b) in line.iter_mut().zip(&row) {
                                    *slot += a * b;
                                }
                            }
                        }
                    }
                }
                let [a, b, c] = three(m, r).unwrap_or_default();
                [0.5 * (a - c), b]
            })
            .collect()
    }

    /// How many quarters the grid's lines turn by across side `h`, over the turn of the triangles.
    pub(super) fn quarters(&self, net: &Net<'_>, h: usize) -> i64 {
        let (f, g) = (h / 3, net.tri.twin(h) / 3);
        let turn = at(&self.angles, g) - at(&self.angles, f) - self.across(net, h);
        (turn / FRAC_PI_2).round() as i64
    }
}

/// The solution of three equations.
fn three(m: [[f64; 3]; 3], r: [f64; 3]) -> Option<[f64; 3]> {
    let [a, b, c] = m.map(|[x, y, z]| Vec3::new(x, y, z));
    let r = Vec3::new(r[0], r[1], r[2]);
    let whole = a.dot(b.cross(c));
    // (symmetric, so its rows are its columns)
    let made = [r.dot(b.cross(c)), a.dot(r.cross(c)), a.dot(b.cross(r))].map(|v| v / whole);
    made.iter().all(|v| v.is_finite()).then_some(made)
}

fn weighted(weights: &[f64], values: &[Flat]) -> Vec<Flat> {
    let one = |(w, &[x, y]): (&f64, &Flat)| [w * x, w * y];
    weights.iter().zip(values).map(one).collect()
}

fn solved(factor: &Factor, right: Vec<Flat>) -> Vec<Flat> {
    let right: Vec<f64> = right.into_iter().flatten().collect();
    let made = factor.solve(&right);
    made.chunks_exact(2)
        .map(|pair| [at(pair, 0), at(pair, 1)])
        .collect()
}
