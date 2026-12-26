//! A triangle mesh over the source, its points on it, and the steps that make its triangles even:
//! joining short edges, splitting long ones, turning edges, and evening out the points
//! (Botsch and Kobbelt, "A remeshing approach to multiresolution modeling", 2004).
//!
//! Upstream: none.

use solidcore_kernel::{Result, Vec3};

use super::super::source::unit;
use super::super::{Ask, SourceMesh};
use super::curves::Curves;
use super::list::{at, put};
use super::tri::{next, prev, Tri, NONE};

/// How often a loop over the mesh asks whether to go on.
pub(super) const ASK_EVERY: usize = 1 << 13;

/// The longest and shortest an edge may be, over the size asked where it is.
const LONG: f64 = 4.0 / 3.0;
const SHORT: f64 = 4.0 / 5.0;

/// The longest a split may leave the halves of an edge, over the edge.
const SHORTER: f64 = 0.9;

/// The most rounds of splitting edges at the length asked.
const SPLITTINGS: usize = 8;

/// The least part of a triangle's normal that lies along the way the mesh faces there.
const FACING: f64 = 0.3;

/// The flattest triangle a step makes, unless it was flatter before: its height over its longest
/// side.
const FLATTEST: f64 = 0.05;

/// The most facets joining edges may leave around a point.
const MOST_AROUND: usize = 14;

/// Where on the source a point of a [`Net`] is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Place {
    /// At a corner: the source's point.
    Corner(usize),
    /// On a feature curve, this far along it.
    Curve(usize, f64),
    /// On a facet.
    Facet(usize),
}

impl Default for Place {
    fn default() -> Self {
        Self::Facet(0)
    }
}

impl Place {
    /// How firmly a point there is held: the freer of an edge's ends is moved onto the other.
    const fn hold(self) -> u8 {
        match self {
            Self::Corner(_) => 2,
            Self::Curve(..) => 1,
            Self::Facet(_) => 0,
        }
    }
}

/// A triangle mesh over a source mesh.
#[derive(Clone, Debug)]
pub(super) struct Net<'a> {
    pub(super) source: &'a SourceMesh,
    pub(super) curves: &'a Curves,
    pub(super) tri: Tri,
    pub(super) points: Vec<Vec3>,
    pub(super) places: Vec<Place>,
    /// How long the edges around each point are to be.
    pub(super) sizes: Vec<f64>,
    /// The direction the grid laid over the net runs in at each point, once there is one.
    pub(super) ways: Vec<Vec3>,
}

/// The normal of a triangle, twice its area long.
pub(super) fn normal_of([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a)
}

/// A triangle's height over its longest side (at most 0.87, that of an equal-sided one).
fn height([a, b, c]: [Vec3; 3]) -> f64 {
    let longest = [b - a, c - b, a - c]
        .iter()
        .fold(0.0_f64, |m, e| m.max(e.length_squared()));
    if longest > 0.0 {
        normal_of([a, b, c]).length() / longest
    } else {
        0.0
    }
}

/// How well a triangle faces along `shade`: 1 along it, -1 against it. Where the source has no
/// area to face any way, every way is right.
pub(super) fn facing(corners: [Vec3; 3], shade: Vec3) -> f64 {
    if shade == Vec3::ZERO {
        return 1.0;
    }
    unit(normal_of(corners)).dot(shade)
}

/// Whether triangles at one place may change from `before` to `after`: each new one faces the
/// way the mesh does and is not flat, or the worst of them is better than it was.
fn better(before: [f64; 2], after: [f64; 2]) -> bool {
    let [faced, height] = before;
    let [faces, heights] = after;
    let turned = faces >= FACING || faces > faced;
    let flat = heights >= FLATTEST || heights >= height;
    turned && flat
}

impl<'a> Net<'a> {
    /// The source itself, its edges to be `size` long.
    pub(super) fn of(source: &'a SourceMesh, curves: &'a Curves, size: f64) -> Self {
        let places = (0..source.points.len())
            .map(|p| match at(&curves.on, p) {
                _ if at(&source.corners, p) => Place::Corner(p),
                Some((curve, u)) => Place::Curve(curve, u),
                None => Place::Facet(source.facets_at(p).next().unwrap_or(0)),
            })
            .collect();
        Self {
            source,
            curves,
            tri: Tri::of(source, &curves.of_edge),
            points: source.points.clone(),
            places,
            sizes: vec![size; source.points.len()],
            ways: vec![Vec3::ZERO; source.points.len()],
        }
    }

    pub(super) fn point(&self, p: usize) -> Vec3 {
        at(&self.points, p)
    }

    pub(super) fn place(&self, p: usize) -> Place {
        at(&self.places, p)
    }

    /// The points of side `h`'s facet, from `h`'s start.
    fn triangle(&self, h: usize) -> [Vec3; 3] {
        [h, next(h), prev(h)].map(|h| self.point(self.tri.from(h)))
    }

    pub(super) fn length(&self, h: usize) -> f64 {
        (self.point(self.tri.to(h)) - self.point(self.tri.from(h))).length()
    }

    /// How long side `h` is over how long it is to be.
    fn stretch(&self, h: usize) -> f64 {
        let size = |p: usize| at(&self.sizes, p);
        let wanted = 0.5 * (size(self.tri.from(h)) + size(self.tri.to(h)));
        self.length(h) / wanted
    }

    /// The source's facet of `patch` at point `p`.
    pub(super) fn facet_in(&self, p: usize, patch: usize) -> Option<usize> {
        let in_patch = |f: &usize| self.source.patches.get(*f) == Some(&patch);
        match self.place(p) {
            Place::Facet(f) => Some(f),
            Place::Curve(curve, u) => {
                let curve = self.curves.all.get(curve)?;
                curve.facet_at(self.source, u, patch)
            }
            Place::Corner(q) => self.source.facets_at(q).find(in_patch),
        }
    }

    /// The way the source faces at point `p` on the side of `patch`.
    pub(super) fn shade(&self, p: usize, patch: usize) -> Vec3 {
        let facet = self.facet_in(p, patch);
        facet.map_or(Vec3::ZERO, |f| at(&self.source.shades, f))
    }

    /// How far along its curve the sharp side `h` starts and ends, as the curve runs: the first
    /// is the smaller, and past a loop's length the second goes on. With the curve.
    pub(super) fn span(&self, h: usize) -> Option<(usize, f64, f64)> {
        let (id, along) = self.tri.rail(h)?;
        let curve = self.curves.all.get(id)?;
        let (from, to) = (self.tri.from(h), self.tri.to(h));
        let (first, last) = if along { (from, to) } else { (to, from) };
        let start = match self.place(first) {
            Place::Curve(on, u) if on == id => u,
            _ => 0.0,
        };
        let end = match self.place(last) {
            Place::Curve(on, u) if on == id => u,
            _ => curve.length(),
        };
        Some(if curve.closed && end <= start {
            (id, start, end + curve.length())
        } else {
            (id, start, end)
        })
    }

    /// The point of the source nearest `p` on a walk from where point `from` is in `patch`.
    pub(super) fn settled(&self, from: usize, patch: usize, p: Vec3) -> Option<(Vec3, Place)> {
        let near = self.source.settle(self.facet_in(from, patch)?, p);
        Some((near.point, Place::Facet(near.facet)))
    }

    /// The middle of side `h` on the source.
    pub(super) fn middle(&self, h: usize) -> (Vec3, Place) {
        if let Some((id, start, end)) = self.span(h) {
            if let Some(curve) = self.curves.all.get(id) {
                let u = curve.wrapped(0.5 * (start + end));
                return (curve.point(self.source, u), Place::Curve(id, u));
            }
        }
        let (a, b) = (self.tri.from(h), self.tri.to(h));
        let middle = (self.point(a) + self.point(b)) * 0.5;
        let patch = self.tri.patch(h / 3);
        let settled = self
            .settled(a, patch, middle)
            .into_iter()
            .chain(self.settled(b, patch, middle))
            .min_by(|(p, _), (q, _)| {
                let far = |r: &Vec3| (*r - middle).length_squared();
                far(p).total_cmp(&far(q))
            });
        settled.unwrap_or((self.point(a), self.place(a)))
    }

    /// Whether splitting side `h` at `point` leaves two shorter ones. Between two parts of the
    /// mesh that are close, the point of it nearest the middle can be at an end.
    fn shortens(&self, h: usize, point: Vec3) -> bool {
        let ends = [self.tri.from(h), self.tri.to(h)].map(|p| (point - self.point(p)).length());
        ends.iter().all(|&half| half <= SHORTER * self.length(h))
    }

    /// Splits side `h` at the point given, its middle.
    fn split(&mut self, h: usize, (point, place): (Vec3, Place)) -> usize {
        let size = |p: usize| at(&self.sizes, p);
        let size = 0.5 * (size(self.tri.from(h)) + size(self.tri.to(h)));
        self.points.push(point);
        self.places.push(place);
        self.sizes.push(size);
        self.ways.push(at(&self.ways, self.tri.from(h)));
        self.tri.split(h)
    }

    /// The worst facing and height of the facets around `p` with it at `there`, but for those
    /// that have `without` as a corner.
    fn worst_at(&self, p: usize, there: Vec3, without: usize) -> [f64; 2] {
        let mut worst = [1.0_f64, 1.0_f64];
        for h in self.tri.fan(p) {
            let (b, c) = (self.tri.to(h), self.tri.from(prev(h)));
            if b == without || c == without {
                continue;
            }
            let corners = [there, self.point(b), self.point(c)];
            let shade = self.shade(p, self.tri.patch(h / 3));
            let [faces, heights] = &mut worst;
            *faces = faces.min(facing(corners, shade));
            *heights = heights.min(height(corners));
        }
        worst
    }

    /// Whether `h`'s start may move onto its end as far as shapes go: `longest` is the longest
    /// edge that may leave.
    fn may_join(&self, h: usize, longest: f64) -> bool {
        let (a, b) = (self.tri.from(h), self.tri.to(h));
        let there = self.point(b);
        let around = |p: usize| self.tri.fan(p).map(|h| self.tri.to(h));
        let was = around(a).fold(0.0_f64, |m, q| {
            m.max((self.point(q) - self.point(a)).length())
        });
        let allowed = longest.max(was);
        let far = around(a).any(|q| (self.point(q) - there).length() > allowed);
        let count = self.tri.valence(a) + self.tri.valence(b);
        !far && count <= (MOST_AROUND + 4).max(self.tri.valence(b) + 3)
            && better(
                self.worst_at(a, self.point(a), NONE),
                self.worst_at(a, there, b),
            )
    }

    /// Whether the start of `h` is free to move onto its end.
    pub(super) fn free_along(&self, h: usize) -> bool {
        match self.place(self.tri.from(h)) {
            Place::Corner(_) => false,
            Place::Curve(..) => self.tri.sharp(h),
            Place::Facet(_) => true,
        }
    }

    /// Joins the ends of edges shorter than `short` of their size, but for joins that would leave
    /// an edge longer than `long` of it. How many were joined is returned.
    fn join_short(&mut self, short: f64, long: f64, ask: Ask<'_>) -> Result<usize> {
        let mut rings = [Vec::new(), Vec::new()];
        let mut joined = 0;
        for h in 0..self.tri.sides() {
            if h % ASK_EVERY == 0 {
                ask()?;
            }
            if !self.tri.stands(h) || self.stretch(h) >= short {
                continue;
            }
            let t = self.tri.twin(h);
            let hold = |h: usize| self.place(self.tri.from(h)).hold();
            let ways = if t == NONE {
                [h, NONE]
            } else if hold(t) < hold(h) {
                [t, h]
            } else {
                [h, t]
            };
            for way in ways {
                if way == NONE || !self.free_along(way) {
                    continue;
                }
                let size = at(&self.sizes, self.tri.to(way));
                if self.may_join(way, long * size) && self.tri.can_collapse(way, &mut rings) {
                    self.tri.collapse(way);
                    joined += 1;
                    break;
                }
            }
        }
        Ok(joined)
    }

    /// Joins short edges until the triangles are about as large as asked, from the smallest up,
    /// so what is left is even.
    pub(super) fn coarsen(&mut self, ask: Ask<'_>) -> Result<()> {
        let mut lengths = (0..self.tri.sides())
            .filter(|&h| self.tri.stands(h))
            .map(|h| self.stretch(h))
            .collect::<Vec<_>>();
        let quarter = lengths.len() / 4;
        if lengths.is_empty() {
            return Ok(());
        }
        let (_, &mut few, _) = lengths.select_nth_unstable_by(quarter, f64::total_cmp);
        let mut reach = (2.0 * few).max(1.0 / 1024.0);
        loop {
            let last = reach >= 1.0;
            let reached = reach.min(1.0);
            for _ in 0..4 {
                let joined = self.join_short(SHORT * reached, LONG * reached.max(0.5), ask)?;
                if joined * 50 <= self.tri.sides() / 3 {
                    break;
                }
            }
            if last {
                break;
            }
            reach *= 2.0;
        }
        self.compact();
        Ok(())
    }

    /// Splits the edges longer than asked, the longest first, turning edges between.
    pub(super) fn refine(&mut self, most: usize, ask: Ask<'_>) -> Result<()> {
        let mut long = (0..self.tri.sides())
            .filter(|&h| self.tri.stands(h))
            .map(|h| self.stretch(h))
            .filter(|stretch| stretch.is_finite())
            .fold(0.0_f64, f64::max);
        let mut rounds = 0;
        // Turning edges can make long ones again, so the rounds at the length asked are counted.
        while rounds < SPLITTINGS {
            long = LONG.max(0.6 * long);
            if long <= LONG {
                rounds += 1;
            }
            // A split gives sides beside it new numbers, so the new ones are gone through too: a
            // long edge between two others that are split first is not passed over. The edges of
            // points this round makes wait until some have been turned.
            let old = self.points.len();
            let mut h = 0;
            while h < self.tri.sides() {
                if h % ASK_EVERY == 0 {
                    ask()?;
                }
                if self.tri.sides() / 3 >= most {
                    return Ok(());
                }
                let here = self.tri.stands(h) && self.tri.from(h).max(self.tri.to(h)) < old;
                if here && self.stretch(h) > long {
                    let middle = self.middle(h);
                    if self.shortens(h, middle.0) {
                        self.split(h, middle);
                    }
                }
                h += 1;
            }
            if self.points.len() > old {
                self.turn_edges(ask)?;
            } else if long <= LONG {
                break;
            }
        }
        Ok(())
    }

    /// Turns edges whose two facets' corners across from it are together wider than half a turn
    /// (Delaunay's rule), until there are none or a few rounds are over.
    pub(super) fn turn_edges(&mut self, ask: Ask<'_>) -> Result<()> {
        for _ in 0..8 {
            let mut turned = 0;
            for h in 0..self.tri.sides() {
                if h % ASK_EVERY == 0 {
                    ask()?;
                }
                if self.tri.stands(h)
                    && self.wide_across(h)
                    && self.tri.can_flip(h)
                    && self.may_turn(h)
                {
                    self.tri.flip(h);
                    turned += 1;
                }
            }
            if turned * 200 <= self.tri.sides() / 3 {
                break;
            }
        }
        Ok(())
    }

    fn wide_across(&self, h: usize) -> bool {
        let t = self.tri.twin(h);
        if t == NONE || self.tri.sharp(h) {
            return false;
        }
        // the cotangents of the two corners add up to less than none
        let cot = |[a, b, c]: [Vec3; 3]| {
            let (u, v) = (a - c, b - c);
            (u.dot(v), u.cross(v).length())
        };
        let ((x, s), (y, r)) = (cot(self.triangle(h)), cot(self.triangle(t)));
        x * r + y * s < -1e-9 * (x.abs() * r + y.abs() * s)
    }

    /// Whether turning the edge of `h` leaves two facets that face as the mesh does, or better
    /// than the two there.
    pub(super) fn may_turn(&self, h: usize) -> bool {
        let t = self.tri.twin(h);
        let (now, over) = (self.triangle(h), self.triangle(t));
        let [a, b, c] = now;
        let d = over[2];
        let patch = self.tri.patch(h / 3);
        let ends = [h, t].map(|h| self.shade(self.tri.from(h), patch));
        let across = [prev(h), prev(t)].map(|h| self.shade(self.tri.from(h), patch));
        let shade = unit(ends[0] + ends[1] + across[0] + across[1]);
        let worst = |one: [Vec3; 3], other: [Vec3; 3]| {
            [
                facing(one, shade).min(facing(other, shade)),
                height(one).min(height(other)),
            ]
        };
        better(worst(now, over), worst([a, d, c], [b, c, d]))
    }

    /// Moves each point toward the middle of those around it, on the source: a corner stays, a
    /// point on a curve stays on it.
    pub(super) fn even_out(&mut self, ask: Ask<'_>) -> Result<()> {
        for p in 0..self.points.len() {
            if p % ASK_EVERY == 0 {
                ask()?;
            }
            let (sum, count) = self.tri.fan(p).fold((Vec3::ZERO, 0_usize), |(sum, n), h| {
                (sum + self.point(self.tri.to(h)), n + 1)
            });
            if count == 0 {
                continue;
            }
            let own = self.point(p);
            let moved = match self.place(p) {
                Place::Corner(_) => None,
                Place::Curve(..) => self.evened_on_curve(p),
                Place::Facet(facet) => {
                    let middle = sum * (1.0 / count as f64);
                    let near = self.source.settle(facet, own + (middle - own) * 0.7);
                    Some((near.point, Place::Facet(near.facet)))
                }
            };
            let Some((point, place)) = moved else {
                continue;
            };
            let before = self.worst_at(p, own, NONE);
            let after = self.worst_at(p, point, NONE);
            if better(before, after) {
                put(&mut self.points, p, point);
                put(&mut self.places, p, place);
            }
        }
        Ok(())
    }

    /// Halfway between the two points beside `p` on its curve, less a third of the way there.
    fn evened_on_curve(&self, p: usize) -> Option<(Vec3, Place)> {
        let Place::Curve(id, u) = self.place(p) else {
            return None;
        };
        let curve = self.curves.all.get(id)?;
        let sides = self.tri.fan(p).flat_map(|h| [h, prev(h)]);
        let (mut start, mut end) = (None, None);
        for (on, from, to) in sides.filter_map(|h| self.span(h)) {
            if on != id {
                continue;
            }
            // the edge after this point starts at it, the one before ends at it
            if from == u {
                end = Some(to);
            } else {
                start = Some(from);
            }
        }
        let (mut start, mut end) = (start?, end?);
        if curve.closed {
            if start > u {
                start -= curve.length();
            }
            if end < u {
                end += curve.length();
            }
        }
        let u = curve.wrapped(u + (0.5 * (start + end) - u) * 0.7);
        Some((curve.point(self.source, u), Place::Curve(id, u)))
    }

    /// Makes the triangles about the sizes asked, in `rounds` rounds.
    pub(super) fn remesh(&mut self, rounds: usize, most: usize, ask: Ask<'_>) -> Result<()> {
        for _ in 0..rounds {
            self.refine(most, ask)?;
            self.join_short(SHORT, LONG, ask)?;
            self.turn_edges(ask)?;
            self.even_out(ask)?;
        }
        self.turn_edges(ask)?;
        self.compact();
        Ok(())
    }

    /// Makes the edges of a net whose points are where the cage's will be near the lengths asked:
    /// joins short ones and turns those that run across a longer way than need be.
    pub(super) fn settle_edges(&mut self, ask: Ask<'_>) -> Result<()> {
        for _ in 0..4 {
            self.turn_edges(ask)?;
            if self.join_short(0.55, 1.6, ask)? == 0 {
                break;
            }
        }
        self.compact();
        Ok(())
    }

    /// Drops the points and facets that are gone.
    pub(super) fn compact(&mut self) {
        let kept = self.tri.compact();
        self.points = kept.iter().map(|&p| at(&self.points, p)).collect();
        self.places = kept.iter().map(|&p| at(&self.places, p)).collect();
        self.sizes = kept.iter().map(|&p| at(&self.sizes, p)).collect();
        self.ways = kept.iter().map(|&p| at(&self.ways, p)).collect();
    }
}
