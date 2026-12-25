//! Pairs a net's triangles into quads: first the pairs that make the best quads, then the rest by
//! paths that swap pairs on their way from one triangle left over to another (Edmonds, "Paths,
//! trees, and flowers", 1965; for quads Remacle et al., "Blossom-Quad", 2012). No pair crosses a
//! feature curve.
//!
//! Upstream: none.

use std::collections::VecDeque;

use solidcore_kernel::math::det;
use solidcore_kernel::{Result, Vec3};

use super::super::source::unit;
use super::super::Ask;
use super::list::{at, put};
use super::net::{normal_of, Net, Place};
use super::tri::{prev, NONE};

/// The least score of a pair made before paths are looked for, and the least each search for
/// paths may use, one after the other.
const GOOD: f64 = 0.35;
const PASSES: [f64; 3] = [0.35, 0.15, -0.2];

/// The score of two triangles that make no quad.
const NEVER: f64 = -9.0;

/// The widest a quad's corner may be on a feature curve that runs through it (radians): one near
/// half a turn has no tangent plane.
const WIDEST_ON_CURVE: f64 = 2.7;

const ALONE: u32 = u32::MAX;

/// The angle at `p` from `to` around to `from` (radians, 0 to a whole turn), seen against
/// `normal`.
pub(super) fn angle_at(p: Vec3, to: Vec3, from: Vec3, normal: Vec3) -> f64 {
    let (u, v) = (to - p, from - p);
    let turn = u.cross(v);
    let angle = det::atan2(turn.length(), u.dot(v));
    if turn.dot(normal) < 0.0 {
        std::f64::consts::TAU - angle
    } else {
        angle
    }
}

/// How good a quad the two facets beside side `h` make: 1 for a flat square, 0 or less with a
/// corner of half a turn or more.
pub(super) fn score(net: &Net<'_>, h: usize) -> f64 {
    let t = net.tri.twin(h);
    if t == NONE || net.tri.sharp(h) {
        return NEVER;
    }
    let ring = [
        net.tri.from(h),
        net.tri.from(prev(t)),
        net.tri.from(t),
        net.tri.from(prev(h)),
    ];
    let [a, d, b, c] = ring;
    if c == d {
        return NEVER;
    }
    let point = |p: usize| net.point(p);
    let one = unit(normal_of([point(a), point(b), point(c)]));
    let other = unit(normal_of([point(b), point(a), point(d)]));
    let normal = one + other;
    let mut worst = 0.0_f64;
    for (corner, before, after) in [(a, c, d), (d, a, b), (b, d, c), (c, b, a)] {
        let angle = angle_at(point(corner), point(after), point(before), normal);
        let through = matches!(net.place(corner), Place::Curve(..));
        if through && angle > WIDEST_ON_CURVE {
            return NEVER;
        }
        worst = worst.max((angle - std::f64::consts::FRAC_PI_2).abs());
    }
    1.0 - worst / std::f64::consts::FRAC_PI_2 - (1.0 - one.dot(other))
}

/// Which facets are paired.
#[derive(Clone, Debug, Default)]
pub(super) struct Pairing {
    /// The facet each is paired with, `ALONE` where with none.
    mates: Vec<u32>,
    /// The score of the pair across each side.
    scores: Vec<f64>,
}

/// A search for paths that swap pairs.
struct Search<'p, 'n, 'a> {
    net: &'p Net<'n>,
    pairing: &'a mut Pairing,
    least: f64,
    /// The facet each was reached from, the first of the odd loop each is in, whether each is
    /// one an unpaired facet could be moved to.
    parents: Vec<u32>,
    bases: Vec<u32>,
    outer: Vec<bool>,
    /// Marks of one step, told apart by number.
    marks: Vec<u32>,
    mark: u32,
    reached: Vec<u32>,
}

impl Pairing {
    /// The score of every side of `net`, and no pairs.
    fn unpaired(net: &Net<'_>) -> Self {
        let mut scores = vec![NEVER; net.tri.sides()];
        for h in 0..net.tri.sides() {
            if net.tri.stands(h) {
                let score = score(net, h);
                put(&mut scores, h, score);
                put(&mut scores, net.tri.twin(h), score);
            }
        }
        Self {
            mates: vec![ALONE; net.tri.sides() / 3],
            scores,
        }
    }

    /// Takes the pairs that score more than `least`, the best first.
    fn take_best(&mut self, net: &Net<'_>, least: f64) {
        let mut sides: Vec<usize> = (0..net.tri.sides())
            .filter(|&h| net.tri.stands(h) && at(&self.scores, h) > least)
            .collect();
        sides.sort_by(|&g, &h| {
            let score = |h: usize| at(&self.scores, h);
            score(h).total_cmp(&score(g)).then(g.cmp(&h))
        });
        for h in sides {
            let (f, g) = (h / 3, net.tri.twin(h) / 3);
            if f != g && !self.paired(f) && !self.paired(g) {
                put(&mut self.mates, f, g as u32);
                put(&mut self.mates, g, f as u32);
            }
        }
    }

    /// The pairs of `net` that make good quads; the other facets are left alone.
    pub(super) fn good(net: &Net<'_>) -> Self {
        let mut pairing = Self::unpaired(net);
        pairing.take_best(net, GOOD);
        pairing
    }

    /// As many pairs of `net` as there can be, better ones where there is a choice.
    ///
    /// # Errors
    /// `ask`'s.
    pub(super) fn most(net: &Net<'_>, ask: Ask<'_>) -> Result<Self> {
        let mut pairing = Self::unpaired(net);
        pairing.take_best(net, GOOD);
        let count = net.tri.sides() / 3;
        for least in PASSES {
            let mut search = Search {
                net,
                pairing: &mut pairing,
                least,
                parents: vec![ALONE; count],
                bases: (0..count as u32).collect(),
                outer: vec![false; count],
                marks: vec![0; count],
                mark: 0,
                reached: Vec::new(),
            };
            for f in 0..count {
                if f % 256 == 0 {
                    ask()?;
                }
                if net.tri.alive(3 * f) && !search.pairing.paired(f) {
                    search.pair(f);
                }
            }
        }
        pairing.swap_around_points(net);
        Ok(pairing)
    }

    /// Where all the facets around a point are paired with each other, pairs them the other way
    /// around if that scores more.
    fn swap_around_points(&mut self, net: &Net<'_>) {
        for _ in 0..8 {
            let mut swapped = false;
            for p in 0..net.tri.points() {
                if net.tri.open(p) {
                    continue;
                }
                let spokes: Vec<usize> = net.tri.fan(p).collect();
                if spokes.len() % 2 == 1 || spokes.iter().any(|&h| net.tri.sharp(h)) {
                    continue;
                }
                // every second spoke is inside a pair
                let across = |h: usize| self.side(net, h / 3) == Some(h);
                let Some(first) = spokes.iter().position(|&h| across(h)) else {
                    continue;
                };
                let of = |second: usize| {
                    let from = (first + second) % 2;
                    spokes.iter().copied().skip(from).step_by(2)
                };
                if !of(0).all(across) {
                    continue;
                }
                let sum = |second: usize| of(second).map(|h| at(&self.scores, h)).sum::<f64>();
                if sum(1) <= sum(0) + 1e-9 {
                    continue;
                }
                let pairs: Vec<(usize, usize)> =
                    of(1).map(|h| (h / 3, net.tri.twin(h) / 3)).collect();
                for (f, g) in pairs {
                    put(&mut self.mates, f, g as u32);
                    put(&mut self.mates, g, f as u32);
                }
                swapped = true;
            }
            if !swapped {
                break;
            }
        }
    }

    /// The worst score of the pairs, 1 where there are none.
    pub(super) fn worst(&self, net: &Net<'_>) -> f64 {
        let sides = net.tri.facets().filter_map(|f| self.side(net, f));
        sides.fold(1.0, |worst, h| at(&self.scores, h).min(worst))
    }

    pub(super) fn paired(&self, f: usize) -> bool {
        self.mates.get(f).is_some_and(|&g| g != ALONE)
    }

    /// The side of `f` across which it is paired.
    pub(super) fn side(&self, net: &Net<'_>, f: usize) -> Option<usize> {
        let mate = at(&self.mates, f) as usize;
        if !self.paired(f) {
            return None;
        }
        (3 * f..3 * f + 3)
            .filter(|&h| net.tri.twin(h) != NONE && net.tri.twin(h) / 3 == mate)
            .max_by(|&g, &h| at(&self.scores, g).total_cmp(&at(&self.scores, h)))
    }
}

impl Search<'_, '_, '_> {
    fn base(&self, f: u32) -> u32 {
        at(&self.bases, f as usize)
    }

    fn mate(&self, f: u32) -> u32 {
        self.pairing.mates.get(f as usize).copied().unwrap_or(ALONE)
    }

    fn parent(&self, f: u32) -> u32 {
        self.parents.get(f as usize).copied().unwrap_or(ALONE)
    }

    /// Pairs `root`, if a path that swaps pairs leads from it to another unpaired facet.
    fn pair(&mut self, root: usize) {
        let end = self.path(root as u32);
        // each second pair along the path is dropped for the ones between
        let mut here = end.unwrap_or(ALONE);
        for _ in 0..self.parents.len() {
            if here == ALONE {
                break;
            }
            let before = self.parent(here);
            let next = self.mate(before);
            put(&mut self.pairing.mates, here as usize, before);
            put(&mut self.pairing.mates, before as usize, here);
            here = next;
        }
        for f in std::mem::take(&mut self.reached) {
            put(&mut self.parents, f as usize, ALONE);
            put(&mut self.bases, f as usize, f);
            put(&mut self.outer, f as usize, false);
        }
    }

    /// The unpaired facet at the end of a path from `root`, its way back in `parents`.
    fn path(&mut self, root: u32) -> Option<u32> {
        put(&mut self.outer, root as usize, true);
        self.reached.push(root);
        let mut queue = VecDeque::from([root]);
        while let Some(f) = queue.pop_front() {
            for h in 3 * f as usize..3 * f as usize + 3 {
                let t = self.net.tri.twin(h);
                if t == NONE || at(&self.pairing.scores, h) < self.least {
                    continue;
                }
                let g = (t / 3) as u32;
                if self.base(f) == self.base(g) || self.mate(f) == g {
                    continue;
                }
                let mate = self.mate(g);
                if g == root || (mate != ALONE && self.parent(mate) != ALONE) {
                    // the two are joined by an odd loop: any facet of it can be left over
                    let meet = self.meeting(f, g);
                    self.mark += 1;
                    self.mark_loop(f, meet, g);
                    self.mark_loop(g, meet, f);
                    for i in 0..self.reached.len() {
                        let one = at(&self.reached, i);
                        if at(&self.marks, self.base(one) as usize) == self.mark {
                            put(&mut self.bases, one as usize, meet);
                            if !at(&self.outer, one as usize) {
                                put(&mut self.outer, one as usize, true);
                                queue.push_back(one);
                            }
                        }
                    }
                } else if self.parent(g) == ALONE {
                    put(&mut self.parents, g as usize, f);
                    self.reached.push(g);
                    if mate == ALONE {
                        return Some(g);
                    }
                    self.reached.push(mate);
                    put(&mut self.outer, mate as usize, true);
                    queue.push_back(mate);
                }
            }
        }
        None
    }

    /// Where the ways back from `f` and `g` meet.
    fn meeting(&mut self, f: u32, g: u32) -> u32 {
        self.mark += 1;
        let mut here = f;
        for _ in 0..self.parents.len() {
            here = self.base(here);
            put(&mut self.marks, here as usize, self.mark);
            if self.mate(here) == ALONE {
                break;
            }
            here = self.parent(self.mate(here));
        }
        let mut there = g;
        for _ in 0..self.parents.len() {
            there = self.base(there);
            if at(&self.marks, there as usize) == self.mark {
                break;
            }
            there = self.parent(self.mate(there));
        }
        there
    }

    /// Marks the loop from `f` back to `meet`, and turns the ways back along it.
    fn mark_loop(&mut self, f: u32, meet: u32, from: u32) {
        let (mut here, mut child) = (f, from);
        for _ in 0..self.parents.len() {
            if self.base(here) == meet {
                break;
            }
            let mate = self.mate(here);
            for one in [here, mate] {
                let base = self.base(one);
                put(&mut self.marks, base as usize, self.mark);
            }
            put(&mut self.parents, here as usize, child);
            child = mate;
            here = self.parent(mate);
        }
    }
}
