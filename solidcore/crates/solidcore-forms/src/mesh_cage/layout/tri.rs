//! A triangle mesh whose connections can be edited: which corner each side starts at and which
//! side runs back along it. An edit that would change what the mesh is (its parts, holes and
//! boundaries) or its feature curves is refused.
//!
//! Side `h` is the side of facet `h / 3` from its corner `h % 3` to the next.
//!
//! Upstream: none.

use super::super::SourceMesh;
use super::list::{at, put};

/// No side, no point: an index past every table.
pub(super) const NONE: usize = u32::MAX as usize;

const EMPTY: u32 = u32::MAX;

/// The next side of the same facet.
#[inline]
pub(super) const fn next(h: usize) -> usize {
    if h % 3 == 2 {
        h - 2
    } else {
        h + 1
    }
}

/// The side before `h` in the same facet.
#[inline]
pub(super) const fn prev(h: usize) -> usize {
    if h % 3 == 0 {
        h + 2
    } else {
        h - 1
    }
}

/// An editable triangle mesh.
#[derive(Clone, Debug, Default)]
pub(super) struct Tri {
    /// The point each side starts at; `EMPTY` for the sides of a facet that is gone.
    from: Vec<u32>,
    /// The side that runs back along it; `EMPTY` on a boundary.
    twin: Vec<u32>,
    /// The feature curve each side lies on, from 1, negative against it; 0 for none.
    rail: Vec<i32>,
    /// The patch of each facet.
    patch: Vec<u32>,
    /// A side that starts at each point: at a boundary point the boundary side.
    out: Vec<u32>,
}

/// The sides that start at a point, counter-clockwise.
pub(super) struct Fan<'a> {
    tri: &'a Tri,
    first: usize,
    here: usize,
    left: usize,
}

impl Iterator for Fan<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.here == NONE || self.left == 0 {
            return None;
        }
        let side = self.here;
        self.left -= 1;
        self.here = self.tri.twin(prev(side));
        if self.here == self.first {
            self.here = NONE;
        }
        Some(side)
    }
}

impl Tri {
    /// The facets of `source`; `rails` gives the curve of each of its sharp edges.
    pub(super) fn of(source: &SourceMesh, rails: &[(usize, bool)]) -> Self {
        let mut tri = Self {
            from: source.facets.iter().flatten().map(|&p| p as u32).collect(),
            twin: vec![EMPTY; source.facets.len() * 3],
            rail: vec![0; source.facets.len() * 3],
            patch: source.patches.iter().map(|&p| p as u32).collect(),
            out: vec![EMPTY; source.points.len()],
        };
        let mut rails = rails.iter();
        for edge in &source.edges {
            let rail = if edge.sharp { rails.next() } else { None };
            let rail = rail.map_or(0, |&(curve, along)| {
                let number = curve as i32 + 1;
                if along {
                    number
                } else {
                    -number
                }
            });
            let [low, high] = edge.ends;
            let side = |facet: Option<usize>, start: usize| {
                let f = facet?;
                (0..3).map(|i| 3 * f + i).find(|&h| tri.from(h) == start)
            };
            let [Some(f), g] = [side(edge.facets[0], low), side(edge.facets[1], high)] else {
                if let Some(g) = side(edge.facets[1], high) {
                    put(&mut tri.rail, g, -rail);
                }
                continue;
            };
            put(&mut tri.rail, f, rail);
            if let Some(g) = g {
                put(&mut tri.rail, g, -rail);
                put(&mut tri.twin, f, g as u32);
                put(&mut tri.twin, g, f as u32);
            }
        }
        for h in 0..tri.from.len() {
            let p = tri.from(h);
            if tri.twin(h) == NONE || at(&tri.out, p) == EMPTY {
                put(&mut tri.out, p, h as u32);
            }
        }
        tri
    }

    /// The point `h` starts at, [`NONE`] where there is no such side.
    #[inline]
    pub(super) fn from(&self, h: usize) -> usize {
        self.from.get(h).map_or(NONE, |&p| p as usize)
    }

    /// The point `h` ends at.
    #[inline]
    pub(super) fn to(&self, h: usize) -> usize {
        self.from(next(h))
    }

    /// The side back along `h`, [`NONE`] on a boundary.
    #[inline]
    pub(super) fn twin(&self, h: usize) -> usize {
        self.twin.get(h).map_or(NONE, |&t| t as usize)
    }

    /// The feature curve `h` lies on and whether `h` runs along it.
    #[inline]
    pub(super) fn rail(&self, h: usize) -> Option<(usize, bool)> {
        let rail = at(&self.rail, h);
        (rail != 0).then(|| (rail.unsigned_abs() as usize - 1, rail > 0))
    }

    /// Whether `h` lies on a feature curve.
    #[inline]
    pub(super) fn sharp(&self, h: usize) -> bool {
        at(&self.rail, h) != 0
    }

    /// The patch of facet `f`.
    #[inline]
    pub(super) fn patch(&self, f: usize) -> usize {
        self.patch.get(f).map_or(NONE, |&p| p as usize)
    }

    /// How many sides there are, those of the facets that are gone among them.
    #[inline]
    pub(super) fn sides(&self) -> usize {
        self.from.len()
    }

    /// Whether `h` is there.
    #[inline]
    pub(super) fn alive(&self, h: usize) -> bool {
        at(&self.from, h) != EMPTY && h < self.from.len()
    }

    /// Whether `h` is there and the one of its edge's two sides that stands for the edge.
    #[inline]
    pub(super) fn stands(&self, h: usize) -> bool {
        self.alive(h) && self.twin(h) > h
    }

    /// The facets that are there.
    pub(super) fn facets(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.from.len() / 3).filter(|&f| self.alive(3 * f))
    }

    /// How many points there are, those no facet uses among them.
    pub(super) fn points(&self) -> usize {
        self.out.len()
    }

    /// The corners of facet `f`.
    #[inline]
    pub(super) fn corners(&self, f: usize) -> [usize; 3] {
        [self.from(3 * f), self.from(3 * f + 1), self.from(3 * f + 2)]
    }

    /// The sides that start at `p`.
    #[inline]
    pub(super) fn fan(&self, p: usize) -> Fan<'_> {
        let first = self.out.get(p).map_or(NONE, |&h| h as usize);
        Fan {
            tri: self,
            first,
            here: first,
            left: self.from.len(),
        }
    }

    /// Whether `p` is on the boundary.
    #[inline]
    pub(super) fn open(&self, p: usize) -> bool {
        self.out
            .get(p)
            .is_some_and(|&h| self.twin(h as usize) == NONE)
    }

    /// How many facets are around `p`.
    pub(super) fn valence(&self, p: usize) -> usize {
        self.fan(p).count()
    }

    /// Fills `ring` with the points joined to `p`, counter-clockwise.
    pub(super) fn ring(&self, p: usize, ring: &mut Vec<usize>) {
        ring.clear();
        let mut last = NONE;
        for h in self.fan(p) {
            ring.push(self.to(h));
            last = h;
        }
        if last != NONE && self.twin(prev(last)) == NONE {
            ring.push(self.from(prev(last)));
        }
    }

    /// The side from `a` to `b`, or the one from `b` to `a` where only that is there.
    pub(super) fn between(&self, a: usize, b: usize) -> Option<usize> {
        self.fan(a)
            .find(|&h| self.to(h) == b)
            .or_else(|| self.fan(b).find(|&h| self.to(h) == a))
    }

    /// Whether the start of `h` can be moved onto its end without changing what the mesh and its
    /// feature curves are: the two share no neighbour but the corners across their edge (the
    /// link condition), and no two feature curves fall together. Whether the start may move is
    /// the caller's to know.
    pub(super) fn can_collapse(&self, h: usize, rings: &mut [Vec<usize>; 2]) -> bool {
        let (a, b) = (self.from(h), self.to(h));
        let t = self.twin(h);
        if !self.alive(h) || a == b {
            return false;
        }
        for side in [h, t] {
            // the facet closes to an edge: not of two sharp ones
            if side != NONE && self.sharp(next(side)) && self.sharp(prev(side)) {
                return false;
            }
        }
        if t != NONE && self.open(a) && self.open(b) {
            return false;
        }
        let [of_a, of_b] = rings;
        self.ring(a, of_a);
        self.ring(b, of_b);
        let common = of_a.iter().filter(|p| of_b.contains(p)).count();
        if common != if t == NONE { 1 } else { 2 } {
            return false;
        }
        // A tetrahedron is left as it is, and so is the last facet of an open part.
        let ends = [of_a.len(), of_b.len()];
        if t == NONE {
            ends != [2, 2]
        } else {
            ends != [3, 3] || self.open(a) || self.open(b)
        }
    }

    /// Makes `a` and `b` twins on the rail `rail` of `a`; either can be [`NONE`].
    fn join(&mut self, a: usize, b: usize, rail: i32) {
        // (`put` past the end writes nothing)
        put(&mut self.twin, a, b as u32);
        put(&mut self.twin, b, a as u32);
        put(&mut self.rail, a, rail);
        put(&mut self.rail, b, -rail);
    }

    /// Takes any side that starts at `p` as its first, turned back to the boundary.
    fn lead(&mut self, p: usize, side: usize) {
        let mut first = side;
        for _ in 0..self.from.len() {
            let back = self.twin(first);
            if back == NONE {
                break;
            }
            let before = next(back);
            if before == side {
                break;
            }
            first = before;
        }
        put(&mut self.out, p, first as u32);
    }

    /// Moves the start of `h` onto its end, which closes the facets on either side of it.
    /// Whether that keeps the mesh what it is, [`Self::can_collapse`] says.
    pub(super) fn collapse(&mut self, h: usize) {
        let (a, b) = (self.from(h), self.to(h));
        let t = self.twin(h);
        let around: Vec<usize> = self.fan(a).collect();
        for &side in &around {
            put(&mut self.from, side, b as u32);
        }
        put(&mut self.out, a, EMPTY);
        let mut ends = Vec::new();
        for side in [h, t] {
            if side == NONE {
                continue;
            }
            let (on, back) = (next(side), prev(side));
            let across = self.from(back);
            let (one, other) = (self.twin(on), self.twin(back));
            // `one` runs from the corner across to the kept point, `other` the other way
            let (r, s) = (at(&self.rail, on), at(&self.rail, back));
            let rail = if r != 0 { -r } else { s };
            for gone in [side, on, back] {
                put(&mut self.from, gone, EMPTY);
                put(&mut self.twin, gone, EMPTY);
                put(&mut self.rail, gone, 0);
            }
            if one != NONE {
                self.join(one, other, rail);
                ends.push((across, one));
                ends.push((b, next(one)));
            } else if other != NONE {
                self.join(other, one, -rail);
                ends.push((across, next(other)));
                ends.push((b, other));
            }
        }
        for (p, side) in ends {
            self.lead(p, side);
        }
    }

    /// Whether the edge of `h` can be turned to join the corners across it.
    pub(super) fn can_flip(&self, h: usize) -> bool {
        let t = self.twin(h);
        if t == NONE || self.sharp(h) || !self.alive(h) {
            return false;
        }
        let (c, d) = (self.from(prev(h)), self.from(prev(t)));
        c != d && self.between(c, d).is_none()
    }

    /// Turns the edge of `h` to join the corners across it. Whether it can be,
    /// [`Self::can_flip`] says.
    pub(super) fn flip(&mut self, h: usize) {
        let t = self.twin(h);
        if t == NONE {
            return;
        }
        let (n, p) = (next(h), prev(h));
        let (tn, tp) = (next(t), prev(t));
        let (a, b, c, d) = (self.from(h), self.from(t), self.from(p), self.from(tp));
        let (first_a, first_b) = (at(&self.out, a) as usize, at(&self.out, b) as usize);
        let (over_n, over_tn) = (self.twin(n), self.twin(tn));
        let (rail_n, rail_tn) = (at(&self.rail, n), at(&self.rail, tn));
        // h: a to d, n: d to c, p: c to a as before; t: b to c, tn: c to d, tp: d to b as before
        put(&mut self.from, n, d as u32);
        put(&mut self.from, tn, c as u32);
        self.join(h, over_tn, rail_tn);
        self.join(t, over_n, rail_n);
        self.join(n, tn, 0);
        // the sides that no longer start where they did, on the boundary or not
        if first_a == tn {
            put(&mut self.out, a, h as u32);
        }
        if first_b == n {
            put(&mut self.out, b, t as u32);
        }
    }

    /// Puts a new point in the middle of the edge of `h` and joins it to the corners across.
    /// The new point's index is returned.
    pub(super) fn split(&mut self, h: usize) -> usize {
        let m = self.out.len();
        let t = self.twin(h);
        let (n, rail) = (next(h), at(&self.rail, h));
        let c = self.from(prev(h));
        let b = self.from(n);
        let (over_n, rail_n) = (self.twin(n), at(&self.rail, n));
        // h: a to m, n: m to c, and the new facet m, b, c
        let one = self.add([m, b, c], h / 3);
        put(&mut self.from, n, m as u32);
        self.join(one + 1, over_n, rail_n);
        self.join(n, one + 2, 0);
        self.out.push(one as u32);
        if t == NONE {
            put(&mut self.rail, one, rail);
        } else {
            // t: m to a, and the new facet b, m, d
            let tp = prev(t);
            let d = self.from(tp);
            let (over_tp, rail_tp) = (self.twin(tp), at(&self.rail, tp));
            let other = self.add([b, m, d], t / 3);
            put(&mut self.from, t, m as u32);
            self.join(other + 2, over_tp, rail_tp);
            self.join(tp, other + 1, 0);
            self.join(one, other, rail);
        }
        // the end's first side can have been one that now starts at the new point
        self.lead(b, one + 1);
        m
    }

    /// A new facet in the patch of facet `like`, joined to nothing.
    fn add(&mut self, corners: [usize; 3], like: usize) -> usize {
        let first = self.from.len();
        let patch = self.patch.get(like).copied().unwrap_or(0);
        self.from.extend(corners.iter().map(|&p| p as u32));
        self.twin.extend([EMPTY; 3]);
        self.rail.extend([0; 3]);
        self.patch.push(patch);
        first
    }

    /// Drops the facets and points that are gone. What each point that is kept was is returned.
    pub(super) fn compact(&mut self) -> Vec<usize> {
        let mut kept = Vec::new();
        let mut now = vec![EMPTY; self.out.len()];
        for (p, &side) in self.out.iter().enumerate() {
            if side != EMPTY {
                put(&mut now, p, kept.len() as u32);
                kept.push(p);
            }
        }
        let facets: Vec<usize> = self.facets().collect();
        let mut place = vec![EMPTY; self.patch.len()];
        for (i, &f) in facets.iter().enumerate() {
            put(&mut place, f, i as u32);
        }
        let moved = |h: u32| {
            if h == EMPTY {
                EMPTY
            } else {
                at(&place, h as usize / 3) * 3 + h % 3
            }
        };
        let sides = || facets.iter().flat_map(|&f| (0..3).map(move |i| 3 * f + i));
        let next = Self {
            from: sides().map(|h| at(&now, self.from(h))).collect(),
            twin: sides().map(|h| moved(at(&self.twin, h))).collect(),
            rail: sides().map(|h| at(&self.rail, h)).collect(),
            patch: facets.iter().map(|&f| at(&self.patch, f)).collect(),
            out: kept.iter().map(|&p| moved(at(&self.out, p))).collect(),
        };
        *self = next;
        kept
    }
}
