//! Fewer and larger quads over the same mesh: strips of quads and single quads are closed, the
//! narrowest first and those rather that leave the points more regular, as long as the quads left
//! stay sound.
//!
//! A strip runs from side to opposite side through quad after quad until it is round or at a
//! boundary. Closing it brings its two long sides together: every quad beside it stays a quad, so
//! what is left is still a mesh of quads (Daniels et al., "Quadrilateral mesh simplification",
//! 2008). Closing one quad joins two corners across from each other (Tarini et al., "Practical quad
//! mesh simplification", 2010).
//!
//! Upstream: none.

use std::collections::{BTreeMap, BTreeSet};

use solidcore_kernel::{Result, Vec3};

use super::super::Ask;
use super::list::put;
use super::net::Place;
use super::quads::{edges, ends, turns_of, Closing, Quads};

/// The least soundness of the quads around a closed strip, unless it was less before: above the
/// 0.5 of three quads around a tube, so four stay, and below the 0.57 of six around a ball.
const SOUND: f64 = 0.52;

/// How near the source large quads stay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Limits {
    /// The least soundness.
    sound: f64,
    /// How far the middle of a side may be from the source, in its lengths.
    side: f64,
    /// How far that of a quad may be, in its diagonals.
    middle: f64,
}

/// Limits to keep to, each looser than the one before and used where that leaves too many quads.
/// Four quads around a tube are 0.21 off at their sides, six around a ball 0.26 in their middles,
/// three around a tube 0.29 at their sides; one across the stump of a tube is 0.5 off.
const LIMITS: [Limits; 3] = [
    Limits {
        sound: 0.35,
        side: 0.25,
        middle: 0.3,
    },
    Limits {
        sound: 0.25,
        side: 0.32,
        middle: 0.4,
    },
    Limits {
        sound: 0.2,
        side: 0.4,
        middle: 0.45,
    },
];

/// How quads are made fewer.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Way {
    /// What a change that leaves the points more regular by one is worth, in mean widths of a
    /// quad.
    regular: f64,
    /// The part of the quads closed at a time.
    part: usize,
}

/// Ways that each do best for some meshes: by chance, so all are tried.
pub(super) const WAYS: [Way; 4] = [
    Way {
        regular: 0.15,
        part: 8,
    },
    Way {
        regular: 0.4,
        part: 8,
    },
    Way {
        regular: 0.15,
        part: 16,
    },
    Way {
        regular: 0.4,
        part: 16,
    },
];

/// What may be lost by closing a quad: how much farther from what they ask the counts of quads
/// around its corners may be, squared.
const WORST: i64 = -7;

/// A quad with a diagonal shorter than this, in mean ones, is small: folds of the mesh hold many,
/// and none of them follows it well.
const SMALL: f64 = 0.8;

/// How often all strips and quads are looked at.
const PASSES: usize = 80;

/// A strip of quads: the ends of each side it crosses, on its one and its other long side.
struct Strip {
    faces: Vec<usize>,
    pairs: Vec<[usize; 2]>,
}

impl Quads<'_> {
    /// Closes strips and quads until about `target` quads are left or no more can be closed.
    pub(super) fn simplify(&mut self, target: usize, way: Way, ask: Ask<'_>) -> Result<()> {
        let mut looser = LIMITS.into_iter();
        self.limits = looser.next();
        for _ in 0..PASSES {
            let had = self.living();
            if had <= target {
                break;
            }
            self.close_strips(target, way, ask)?;
            let left = self.living();
            // a part at a time, so that what is left can even out
            self.close_quads(target.max(left - left / way.part.max(2)), way, ask)?;
            self.even_out(4, ask)?;
            self.tidy_followed(ask)?;
            self.even_out(2, ask)?;
            // (a few closed in a pass are not worth more like it)
            if self.living() + had / 50 >= had {
                let Some(limits) = looser.next() else {
                    break;
                };
                self.limits = Some(limits);
            }
        }
        self.even_out(30, ask)
    }

    /// Closes quads, those of the shortest diagonals first, until `target` are left.
    fn close_quads(&mut self, target: usize, way: Way, ask: Ask<'_>) -> Result<()> {
        let mut found = Vec::new();
        let (mut whole, mut count) = (0.0, 0.0);
        for f in (0..self.faces.len()).filter(|&f| self.alive(f)) {
            for corners in turns_of(self.face(f)) {
                let [from, _, to, _] = corners;
                let long = (self.point(from) - self.point(to)).length();
                whole += long;
                count += 1.0;
                if let Some((gain, _)) = self.closing(f, corners) {
                    found.push((long, gain.regular, f, corners));
                }
            }
        }
        let mean = f64::max(whole / f64::max(count, 1.0), f64::MIN_POSITIVE);
        let cost = |&(long, regular, ..): &(f64, i64, usize, [usize; 4])| {
            long / mean - way.regular * regular as f64
        };
        found.sort_by(|a, b| cost(a).total_cmp(&cost(b)));
        let mut left = self.living();
        for (i, (long, _, f, corners)) in found.into_iter().enumerate() {
            if left <= target {
                break;
            }
            if i % 64 == 0 {
                ask()?;
            }
            // (one closed since may have changed it)
            let same = |face: [usize; 4]| turns_of(face).contains(&corners);
            if !(self.alive(f) && same(self.face(f))) {
                continue;
            }
            let Some((gain, closing)) = self.closing(f, corners) else {
                continue;
            };
            if gain.regular <= WORST {
                continue;
            }
            let small = long < SMALL * mean;
            left -= usize::from(self.close_followed(&closing, corners, small));
        }
        Ok(())
    }

    /// Closes strips, the narrowest first, until about `target` quads are left.
    fn close_strips(&mut self, target: usize, way: Way, ask: Ask<'_>) -> Result<()> {
        let mut strips = self.strips(way);
        strips.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut left = self.living();
        for (_, face, side) in strips {
            // (one closed since may have changed it)
            let Some(strip) = self.strip(face, side) else {
                continue;
            };
            if left < strip.faces.len() + target {
                continue;
            }
            ask()?;
            if let Some(made) = self.without(&strip, ask)? {
                *self = made;
                left = self.living();
            }
        }
        Ok(())
    }

    /// Closes a quad with corners `corners`, unless that leaves quads around that do not follow
    /// the source, as many as before (or more, where the quad is `small`).
    fn close_followed(&mut self, closing: &Closing, corners: [usize; 4], small: bool) -> bool {
        let near = self.near(&corners);
        let bad = self.off(&near);
        let undo = self.shut(closing);
        let still = self.off(&near);
        let good = still == 0 || still < bad || (small && still == bad);
        if !good {
            self.open(undo);
        }
        good
    }

    /// The quads around `points`.
    fn near(&self, points: &[usize]) -> BTreeSet<usize> {
        let around = points.iter().flat_map(|&p| self.around(p));
        around.copied().collect()
    }

    /// How many of the quads `near` are there and do not follow the source.
    fn off(&self, near: &BTreeSet<usize>) -> usize {
        let near = near.iter().filter(|&&f| self.alive(f));
        near.filter(|&&f| !self.follows(f)).count()
    }

    /// [`Self::tidy`] for large quads: only changes that leave no more quads that do not follow
    /// the source than there were.
    fn tidy_followed(&mut self, ask: Ask<'_>) -> Result<()> {
        ask()?;
        for p in 0..self.points.len() {
            self.drop_doublet(p);
        }
        for f in 0..self.faces.len() {
            if !self.alive(f) {
                continue;
            }
            let best = turns_of(self.face(f))
                .into_iter()
                .filter_map(|corners| Some((self.closing(f, corners)?, corners)))
                .filter(|((gain, _), _)| gain.regular > 0)
                .max_by_key(|((gain, _), _)| gain.regular);
            if let Some(((_, closing), corners)) = best {
                self.close_followed(&closing, corners, false);
            }
        }
        for f in 0..self.faces.len() {
            if !self.alive(f) {
                continue;
            }
            for [a, b] in edges(self.face(f)) {
                let both: BTreeSet<usize> = self.beside(a, b).collect();
                let points: Vec<usize> = both.iter().flat_map(|&g| self.face(g)).collect();
                let near = self.near(&points);
                let bad = self.off(&near);
                let had: Vec<(usize, [usize; 4])> =
                    near.iter().map(|&g| (g, self.face(g))).collect();
                if !(self.drop_pair(a, b) || self.turn(a, b)) {
                    continue;
                }
                if self.off(&near) > bad {
                    for (g, face) in had {
                        self.replace(&[g], &[face]);
                    }
                }
                break;
            }
        }
        Ok(())
    }

    /// Whether quad `f` is sound and near the source all over: its middle and those of its sides
    /// are close to it for its size. One across the stump of a leg is not.
    pub(super) fn follows(&self, f: usize) -> bool {
        let limits = self.limits.unwrap_or(LIMITS[0]);
        if self.sound(f) < limits.sound {
            return false;
        }
        let face = self.face(f);
        let far = |from: [usize; 2], there: Vec3, most: f64| {
            let (near, _) = self.settled(&from, self.patch(f), there);
            (near - there).length() > most
        };
        let sides = edges(face).into_iter().any(|side| {
            let [p, q] = side.map(|p| self.point(p));
            !self.sharp.contains_key(&side)
                && far(side, (p + q) * 0.5, limits.side * (p - q).length())
        });
        let [a, b, c, d] = face.map(|p| self.point(p));
        let across = f64::max((a - c).length(), (b - d).length());
        !sides
            && !far(
                [face[0], face[2]],
                (a + b + c + d) * 0.25,
                limits.middle * across,
            )
    }

    fn living(&self) -> usize {
        (0..self.faces.len()).filter(|&f| self.alive(f)).count()
    }

    /// Every strip once, by one of its quads and the side it is entered by, with its cost: how
    /// wide it is against the mean, less what it makes regular.
    fn strips(&self, way: Way) -> Vec<(f64, usize, usize)> {
        let mut met: BTreeSet<[usize; 2]> = BTreeSet::new();
        let (mut whole, mut count) = (0.0, 0.0);
        let mut found = Vec::new();
        for f in (0..self.faces.len()).filter(|&f| self.alive(f)) {
            for side in 0..2 {
                let [a, b, ..] = self.from(f, side);
                whole += (self.point(a) - self.point(b)).length();
                count += 1.0;
                if met.contains(&ends(a, b)) {
                    continue;
                }
                let Some(strip) = self.strip(f, side) else {
                    continue;
                };
                met.extend(strip.pairs.iter().map(|&[a, b]| ends(a, b)));
                let wide: f64 = strip
                    .pairs
                    .iter()
                    .map(|&[a, b]| (self.point(a) - self.point(b)).length())
                    .sum();
                let change: i64 = strip
                    .pairs
                    .iter()
                    .map(|&pair| self.less_regular(pair))
                    .sum();
                found.push((wide / strip.pairs.len().max(1) as f64, change, f, side));
            }
        }
        let mean = f64::max(whole / f64::max(count, 1.0), f64::MIN_POSITIVE);
        found
            .into_iter()
            .map(|(wide, change, f, side)| (wide / mean + way.regular * change as f64, f, side))
            .collect()
    }

    /// How much farther from four quads each the one point is that the two of `pair` become.
    fn less_regular(&self, [a, b]: [usize; 2]) -> i64 {
        if !(self.free(a) && self.free(b)) {
            return 0;
        }
        let [a, b] = [a, b].map(|p| self.around(p).len() as i64 - 4);
        (a + b).abs() - a.abs() - b.abs()
    }

    /// Quad `f`'s corners from the start of its side `side` on.
    fn from(&self, f: usize, side: usize) -> [usize; 4] {
        let mut face = self.face(f);
        face.rotate_left(side % 4);
        face
    }

    /// The strip through quad `f` across its side `side`; `None` where it crosses or touches
    /// itself.
    fn strip(&self, f: usize, side: usize) -> Option<Strip> {
        if !self.alive(f) {
            return None;
        }
        let [a, b, c, d] = self.from(f, side);
        let mut strip = Strip {
            faces: vec![f],
            pairs: vec![[a, b]],
        };
        let mut met = BTreeSet::from([f]);
        // on past the far side, and unless that comes round, on past the near one
        for (mut quad, mut pair) in [(f, [d, c]), (f, [a, b])] {
            if pair != [a, b] {
                strip.pairs.push(pair);
            }
            loop {
                let [p, q] = pair;
                let Some(next) = self.beside(p, q).find(|&g| g != quad) else {
                    break;
                };
                if next == f {
                    // round: the first side was met again
                    let last = strip.pairs.pop()?;
                    return (last == [a, b]).then_some(strip).and_then(Strip::apart);
                }
                if !met.insert(next) {
                    return None;
                }
                let i = self.face(next).iter().position(|&r| r == p)?;
                let [_, s, t, u] = self.from(next, i);
                pair = if s == q { [u, t] } else { [s, t] };
                quad = next;
                strip.faces.push(next);
                strip.pairs.push(pair);
            }
        }
        strip.apart()
    }

    /// These with `strip` closed, or `None` where that is not a sound mesh of quads over the
    /// source.
    fn without(&self, strip: &Strip, ask: Ask<'_>) -> Result<Option<Self>> {
        let mut made = self.clone();
        let mut touched = Vec::new();
        for &pair in &strip.pairs {
            let Some((from, to, point, place)) = self.joined(pair) else {
                return Ok(None);
            };
            touched.push((from, to, point, place));
        }
        let near: BTreeSet<usize> = strip
            .pairs
            .iter()
            .flatten()
            .flat_map(|&p| self.around(p).iter().copied())
            .collect();
        let before = near
            .iter()
            .fold(1.0, |least, &f| f64::min(least, self.sound(f)));
        let had = near.iter().filter(|&&f| !self.follows(f)).count();
        made.replace(&strip.faces, &[]);
        let onto: BTreeMap<usize, usize> =
            touched.iter().map(|&(from, to, ..)| (from, to)).collect();
        for &(from, to, point, place) in &touched {
            for g in made.around(from).to_vec() {
                let face = made.face(g).map(|p| if p == from { to } else { p });
                made.replace(&[g], &[face]);
            }
            put(&mut made.points, to, point);
            put(&mut made.places, to, place);
        }
        if !made.join_sharp(&onto) {
            return Ok(None);
        }
        let ends = || touched.iter().map(|&(_, to, ..)| to);
        if !ends().all(|p| made.is_fan(p)) {
            return Ok(None);
        }
        let joined: Vec<usize> = ends().collect();
        let around: Vec<usize> = made.near(&joined).into_iter().collect();
        made.even_out_part(&around, &joined, 3, ask)?;
        let left = near.into_iter().filter(|&f| made.alive(f));
        let (mut after, mut bad) = (1.0, 0);
        for f in left {
            after = f64::min(after, made.sound(f));
            bad += usize::from(!made.follows(f));
        }
        Ok((bad <= had && (after >= SOUND || after >= before)).then_some(made))
    }

    /// Which of two joined points goes, which stays, and where that one is then. `None` for two
    /// that hold different features.
    fn joined(&self, [a, b]: [usize; 2]) -> Option<(usize, usize, Vec3, Place)> {
        match (self.place(a), self.place(b)) {
            (Place::Facet(facet), Place::Facet(_)) => {
                let near = self
                    .source
                    .settle(facet, (self.point(a) + self.point(b)) * 0.5);
                Some((a, b, near.point, Place::Facet(near.facet)))
            }
            (Place::Facet(_), held) => Some((a, b, self.point(b), held)),
            (held, Place::Facet(_)) => Some((b, a, self.point(a), held)),
            // two of one curve, next to each other on it
            _ if !self.sharp.contains_key(&ends(a, b)) => None,
            (Place::Corner(_), Place::Corner(_)) => None,
            (Place::Curve(..), held) => Some((a, b, self.point(b), held)),
            (held, Place::Curve(..)) => Some((b, a, self.point(a), held)),
        }
    }

    /// Joins the sharp edges at the points that went `onto` others; `false` where two curves
    /// would lie on each other.
    fn join_sharp(&mut self, onto: &BTreeMap<usize, usize>) -> bool {
        let now = |p: usize| onto.get(&p).copied().unwrap_or(p);
        // a sharp edge that goes leaves its length to the next one at the point that went
        let mut gone = BTreeMap::new();
        for (&[a, b], &(curve, start, end)) in &self.sharp {
            if now(a) == now(b) {
                gone.insert(
                    if onto.contains_key(&a) { a } else { b },
                    (curve, start, end),
                );
            }
        }
        let mut sharp = BTreeMap::new();
        for (&[a, b], &(curve, start, end)) in &self.sharp {
            if now(a) == now(b) {
                continue;
            }
            let (mut first, mut last) = (start, end);
            for p in [a, b] {
                if let Some(&(_, s, e)) = gone.get(&p).filter(|(id, ..)| *id == curve) {
                    if e == start {
                        first = s;
                    } else if s == end {
                        last = e;
                    } else {
                        // across the start of a closed curve
                        return false;
                    }
                }
            }
            if sharp
                .insert(ends(now(a), now(b)), (curve, first, last))
                .is_some()
            {
                return false;
            }
        }
        self.sharp = sharp;
        true
    }

    /// Whether the quads around `p` are quads and follow each other once around it, or from one
    /// boundary to the other.
    fn is_fan(&self, p: usize) -> bool {
        let around = self.around(p);
        let mut sides: BTreeMap<usize, usize> = BTreeMap::new();
        for &f in around {
            let face = self.face(f);
            let apart: BTreeSet<usize> = face.iter().copied().collect();
            if apart.len() < 4 || self.doubled(face, &[f]) {
                return false;
            }
            for [a, b] in edges(face) {
                if a == p || b == p {
                    *sides.entry(if a == p { b } else { a }).or_default() += 1;
                }
            }
        }
        let open = sides.values().filter(|&&n| n == 1).count();
        let least = if self.free(p) { 3 } else { 1 };
        if around.len() < least || sides.values().any(|&n| n > 2) || open > 2 {
            return false;
        }
        if self.free(p) && open > 0 {
            return false;
        }
        // one fan: from any quad on, all are met
        let mut met = BTreeSet::new();
        let mut todo: Vec<usize> = around.first().copied().into_iter().collect();
        while let Some(f) = todo.pop() {
            if met.insert(f) {
                for [a, b] in edges(self.face(f)) {
                    if a == p || b == p {
                        todo.extend(self.beside(a, b));
                    }
                }
            }
        }
        met.len() == around.len()
    }
}

impl Strip {
    /// Itself, if none of its points is at two of the sides it crosses.
    fn apart(self) -> Option<Self> {
        let points: BTreeSet<usize> = self.pairs.iter().flatten().copied().collect();
        (points.len() == 2 * self.pairs.len()).then_some(self)
    }
}
