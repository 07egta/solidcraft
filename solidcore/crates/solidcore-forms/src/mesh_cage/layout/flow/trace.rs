//! The squares of the plane a net is laid flat on, taken back to the net: around each point half
//! way between whole numbers the four corners of its square are walked to, over as many triangles
//! as lie between.
//!
//! Upstream: none.

use std::collections::BTreeMap;

use solidcore_kernel::{Result, Vec3};

use super::super::super::Ask;
use super::super::list::{at, put};
use super::super::net::{Net, Place};
use super::super::tri::{next, NONE};
use super::cross::Flat;
use super::quartered;

/// A point this near a side of a triangle, as a part of the triangle, is on it.
const ON: f64 = 1e-7;

/// The most triangles walked over for one corner.
const MOST_WALKED: usize = 2_000;

/// Triangles whose squares are looked for between two asks whether to go on.
const ASK_EVERY: usize = 512;

/// The quads found on a net.
#[derive(Clone, Debug, Default)]
pub(in super::super) struct Traced {
    /// The points and where they are on the source.
    pub(in super::super) points: Vec<(Vec3, Place)>,
    pub(in super::super) faces: Vec<[usize; 4]>,
    /// The patch of each quad.
    pub(in super::super) patches: Vec<usize>,
}

/// The area of a triangle of the plane, less than nought where it is turned over.
pub(super) fn area([a, b, c]: [Flat; 3]) -> f64 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
}

/// A point of the net by the triangle it is in, one of its sides or its corner, and twice its
/// numbers there.
type Key = (u8, usize, i64, i64);

struct Tracer<'n, 'a> {
    net: &'n Net<'a>,
    /// Where each corner of each triangle is on the plane.
    places: &'n [Flat],
}

impl Tracer<'_, '_> {
    fn corners(&self, f: usize) -> [Flat; 3] {
        [0, 1, 2].map(|k| at(self.places, 3 * f + k))
    }

    /// How much of each corner of `f` there is in `p`.
    fn shares(&self, f: usize, p: Flat) -> [f64; 3] {
        let [a, b, c] = self.corners(f);
        let whole = area([a, b, c]);
        [area([p, b, c]), area([a, p, c]), area([a, b, p])].map(|part| part / whole)
    }

    /// How the plane of the triangle of `h` lies on that of the one across: turned by quarters,
    /// then moved.
    fn across(&self, h: usize) -> (i64, Flat) {
        let t = self.net.tri.twin(h);
        let (a, b) = (at(self.places, h), at(self.places, next(h)));
        let (c, d) = (at(self.places, next(t)), at(self.places, t));
        let (v, w) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
        let along = |quarters: i64| {
            let v = quartered(v, quarters);
            v[0] * w[0] + v[1] * w[1]
        };
        let turn = (0..4).max_by(|&i, &j| along(i).total_cmp(&along(j)));
        let turn = turn.unwrap_or(0);
        let there = quartered(a, turn);
        (turn, [(c[0] - there[0]).round(), (c[1] - there[1]).round()])
    }

    /// The triangle that `to` is in, going straight there from `from` in triangle `f`, and where
    /// `to` is on its plane.
    fn walked(&self, mut f: usize, mut from: Flat, mut to: Flat) -> Option<(usize, Flat)> {
        let mut came = NONE;
        for _ in 0..MOST_WALKED {
            if self.shares(f, to).iter().all(|&share| share >= -ON) {
                return Some((f, to));
            }
            let way = [to[0] - from[0], to[1] - from[1]];
            let mut best: Option<(f64, usize)> = None;
            for h in [0, 1, 2]
                .map(|k| 3 * f + k)
                .into_iter()
                .filter(|&h| h != came)
            {
                let (a, b) = (at(self.places, h), at(self.places, next(h)));
                let side = [b[0] - a[0], b[1] - a[1]];
                let out = side[1] * way[0] - side[0] * way[1];
                if out <= 0.0 {
                    continue;
                }
                let gap = [a[0] - from[0], a[1] - from[1]];
                let t = (side[1] * gap[0] - side[0] * gap[1]) / out;
                let met = [from[0] + t * way[0] - a[0], from[1] + t * way[1] - a[1]];
                let long = side[0] * side[0] + side[1] * side[1];
                let along = (met[0] * side[0] + met[1] * side[1]) / long;
                let beside = (-along).max(along - 1.0).max(0.0);
                if best.is_none_or(|(held, _)| beside < held) {
                    best = Some((beside, h));
                }
            }
            let (_, h) = best.filter(|&(beside, _)| beside < 1e-3)?;
            let t = self.net.tri.twin(h);
            if t == NONE {
                return None;
            }
            let (turn, by) = self.across(h);
            [from, to] = [from, to].map(|p| {
                let p = quartered(p, turn);
                [p[0] + by[0], p[1] + by[1]]
            });
            (f, came) = (t / 3, t);
        }
        None
    }

    /// The one name of point `p` of triangle `f`, and where it is.
    fn named(&self, f: usize, p: Flat) -> (Key, Vec3, Place) {
        let net = self.net;
        let shares = self.shares(f, p);
        let whole = |v: f64| (2.0 * v).round() as i64;
        for (k, &share) in shares.iter().enumerate() {
            if share >= 1.0 - 2.0 * ON {
                let q = net.tri.from(3 * f + k);
                return ((0, q, 0, 0), net.point(q), net.place(q));
            }
        }
        let corners = net.tri.corners(f).map(|q| net.point(q));
        let there = corners
            .iter()
            .zip(shares)
            .fold(Vec3::ZERO, |sum, (&corner, share)| sum + corner * share);
        // (side k is across from corner k + 2)
        let side = [0, 1, 2]
            .into_iter()
            .find(|&k| at(&shares, (k + 2) % 3) <= ON);
        let mut key = (2, f, whole(p[0]), whole(p[1]));
        if let Some(k) = side {
            let h = 3 * f + k;
            let t = net.tri.twin(h);
            key = if t < h {
                let (turn, by) = self.across(h);
                let p = quartered(p, turn);
                (1, t, whole(p[0] + by[0]), whole(p[1] + by[1]))
            } else {
                (1, h, whole(p[0]), whole(p[1]))
            };
            if let Some((id, start, end)) = net.span(h) {
                let along = net.tri.rail(h).is_some_and(|(_, along)| along);
                let part = at(&shares, if along { (k + 1) % 3 } else { k });
                if let Some(curve) = net.curves.all.get(id) {
                    let u = curve.wrapped(start + part * (end - start));
                    return (key, curve.point(net.source, u), Place::Curve(id, u));
                }
            }
        }
        let from = [0, 1, 2].map(|k| net.tri.from(3 * f + k));
        let near = from
            .iter()
            .filter_map(|&q| net.settled(q, net.tri.patch(f), there))
            .min_by(|(p, _), (q, _)| {
                let far = |r: &Vec3| (*r - there).length_squared();
                far(p).total_cmp(&far(q))
            });
        let (point, place) = near.unwrap_or((there, Place::Facet(0)));
        (key, point, place)
    }
}

/// The quads of `net` laid flat with each corner of each triangle at its one of `places`; `None`
/// where the corner of a square is not found.
///
/// # Errors
/// `ask`'s.
pub(super) fn traced(net: &Net<'_>, places: &[Flat], ask: Ask<'_>) -> Result<Option<Traced>> {
    let tracer = Tracer { net, places };
    let mut made = Traced::default();
    let mut squares = std::collections::BTreeSet::new();
    let mut names: BTreeMap<Key, usize> = BTreeMap::new();
    for f in net.tri.facets() {
        if f % ASK_EVERY == 0 {
            ask()?;
        }
        let corners = tracer.corners(f);
        let range = |k: usize| {
            let of = corners.map(|p| at(&p, k));
            let low = of.iter().copied().fold(f64::INFINITY, f64::min);
            let high = of.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (low - 0.5).ceil() as i64..=(high - 0.5).floor() as i64
        };
        for x in range(0) {
            for y in range(1) {
                let centre = [x as f64 + 0.5, y as f64 + 0.5];
                if tracer.shares(f, centre).iter().any(|&share| share < -ON) {
                    continue;
                }
                let (key, ..) = tracer.named(f, centre);
                if !squares.insert(key) {
                    continue;
                }
                let mut quad = [0; 4];
                for (k, by) in [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
                    .into_iter()
                    .enumerate()
                {
                    let to = [centre[0] + by[0], centre[1] + by[1]];
                    let Some((g, p)) = tracer.walked(f, centre, to) else {
                        return Ok(None);
                    };
                    let (key, point, place) = tracer.named(g, p);
                    let i = *names.entry(key).or_insert_with(|| {
                        made.points.push((point, place));
                        made.points.len() - 1
                    });
                    put(&mut quad, k, i);
                }
                made.faces.push(quad);
                made.patches.push(net.tri.patch(f));
            }
        }
    }
    Ok(Some(made))
}
