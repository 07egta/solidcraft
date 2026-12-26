//! A mesh of quads over the source, and the steps that make its quads square and its points
//! regular: points with only two quads are dropped, quads are closed and edges turned where that
//! brings the number of quads around the points nearer to what their angles ask, and the points
//! are moved so each quad comes nearer to a rectangle.
//!
//! Upstream: none.

use std::collections::BTreeMap;

use solidcore_kernel::{Result, Vec3};

use super::super::source::unit;
use super::super::{Ask, SourceMesh};
use super::curves::Curves;
use super::flow::Traced;
use super::list::{at, put};
use super::net::{Net, Place};
use super::pair::{angle_at, Pairing};
use super::simple::Limits;
use super::tri::{next, prev, NONE};

/// The most rounds of changes to which points the quads join.
const TIDY_ROUNDS: usize = 12;

/// The least that a quad's flattest corner may be after a change, unless it was less before: the
/// sine of its angle, seen the way the mesh faces.
const SOUND: f64 = 0.2;

/// How much sounder a change makes the quads that leaves the points as regular as they were.
const SOUNDER: f64 = 0.1;

/// The most quads around a point.
const MOST_AROUND: usize = 12;

/// An edge by its ends, the smaller first.
type Ends = [usize; 2];

pub(super) const fn ends(a: usize, b: usize) -> Ends {
    if a < b {
        [a, b]
    } else {
        [b, a]
    }
}

/// A quad to be closed: the corner that goes, the one across that it goes onto, and where that
/// is then.
#[derive(Clone, Copy, Debug)]
pub(super) struct Closing {
    face: usize,
    from: usize,
    to: usize,
    point: Vec3,
    place: Place,
}

/// A closed quad and the ones around it as they were.
#[derive(Clone, Debug)]
pub(super) struct Undo {
    faces: Vec<(usize, [usize; 4])>,
    to: usize,
    point: Vec3,
    place: Place,
}

/// The corners of a quad from each of them on.
pub(super) fn turns_of([a, b, c, d]: [usize; 4]) -> [[usize; 4]; 4] {
    [[a, b, c, d], [c, d, a, b], [b, c, d, a], [d, a, b, c]]
}

/// How good a change is: how much more regular it makes the points, and the soundness of the
/// quads it touches before and after.
#[derive(Clone, Copy, Debug)]
pub(super) struct Gain {
    pub(super) regular: i64,
    pub(super) before: f64,
    pub(super) after: f64,
}

impl Gain {
    /// Whether the change is worth making.
    fn worth(self) -> bool {
        let sound = self.after >= SOUND || self.after > self.before;
        (self.regular > 0 && sound)
            || (self.regular == 0 && self.before < SOUND && self.after > self.before + SOUNDER)
    }

    /// Whether it is better than `other`.
    fn beats(self, other: Option<Self>) -> bool {
        other.is_none_or(|other| {
            self.regular > other.regular
                || (self.regular == other.regular && self.after > other.after)
        })
    }
}

/// A mesh of quads over a source mesh.
#[derive(Clone, Debug)]
pub(super) struct Quads<'a> {
    pub(super) source: &'a SourceMesh,
    pub(super) curves: &'a Curves,
    pub(super) points: Vec<Vec3>,
    pub(super) places: Vec<Place>,
    /// The quads; one that is gone has its first corner four times.
    pub(super) faces: Vec<[usize; 4]>,
    /// The patch each quad is in.
    patches: Vec<usize>,
    /// The edges that lie on feature curves: the curve, and how far along it the edge starts and
    /// ends.
    pub(super) sharp: BTreeMap<Ends, (usize, f64, f64)>,
    /// The quads around each point.
    around: Vec<Vec<usize>>,
    /// How many quads the angle at each corner of the source asks for, by its point here and
    /// the patch.
    asked: BTreeMap<(usize, usize), usize>,
    /// How near the source [`Self::even_out`] keeps the quads that are: large ones could slide off
    /// the end of a leg.
    pub(super) limits: Option<Limits>,
}

/// The corners of a quad in turn: each with the one before and the one after it.
fn turns([a, b, c, d]: [usize; 4]) -> [[usize; 3]; 4] {
    [[d, a, b], [a, b, c], [b, c, d], [c, d, a]]
}

/// The edges of a quad.
pub(super) fn edges([a, b, c, d]: [usize; 4]) -> [Ends; 4] {
    [ends(a, b), ends(b, c), ends(c, d), ends(d, a)]
}

impl<'a> Quads<'a> {
    fn empty(net: &Net<'a>) -> Self {
        Self {
            source: net.source,
            curves: net.curves,
            points: net.points.clone(),
            places: net.places.clone(),
            faces: Vec::new(),
            patches: Vec::new(),
            sharp: BTreeMap::new(),
            around: Vec::new(),
            asked: BTreeMap::new(),
            limits: None,
        }
    }

    /// The quads the pairs of `net` make, if every facet is paired.
    pub(super) fn of_pairs(net: &Net<'a>, pairing: &Pairing) -> Option<Self> {
        let mut quads = Self::empty(net);
        for f in net.tri.facets() {
            let h = pairing.side(net, f)?;
            let t = net.tri.twin(h);
            if t < h {
                continue;
            }
            let corners = [h, prev(t), t, prev(h)].map(|h| net.tri.from(h));
            quads.faces.push(corners);
            quads.patches.push(net.tri.patch(f));
        }
        for h in 0..net.tri.sides() {
            if let Some(span) = net.span(h).filter(|_| net.tri.alive(h)) {
                let edge = ends(net.tri.from(h), net.tri.to(h));
                quads.sharp.insert(edge, span);
            }
        }
        quads.link();
        Some(quads)
    }

    /// Quads found on `net` that run along its feature curves.
    pub(super) fn of_traced(net: &Net<'a>, traced: Traced) -> Self {
        let mut quads = Self::empty(net);
        (quads.points, quads.places) = traced.points.into_iter().unzip();
        quads.faces = traced.faces;
        quads.patches = traced.patches;
        // the points on each curve, from its start on
        let mut on: Vec<Vec<(f64, usize)>> = vec![Vec::new(); net.curves.all.len()];
        let mut at_corners = BTreeMap::new();
        for (p, place) in quads.places.iter().enumerate() {
            match *place {
                Place::Curve(id, u) => {
                    if let Some(list) = on.get_mut(id) {
                        list.push((u, p));
                    }
                }
                Place::Corner(q) => {
                    at_corners.insert(q, p);
                }
                Place::Facet(_) => {}
            }
        }
        for (id, (curve, mut list)) in net.curves.all.iter().zip(on).enumerate() {
            list.sort_by(|a, b| a.0.total_cmp(&b.0));
            let length = curve.length();
            if curve.closed {
                if let Some(&(u, p)) = list.first() {
                    list.push((u + length, p));
                }
            } else {
                let end = |q: Option<&usize>| q.and_then(|q| at_corners.get(q)).copied();
                if let Some(p) = end(curve.points.first()) {
                    list.insert(0, (0.0, p));
                }
                if let Some(p) = end(curve.points.last()) {
                    list.push((length, p));
                }
            }
            for (&(start, a), &(end, b)) in list.iter().zip(list.iter().skip(1)) {
                quads.sharp.insert(ends(a, b), (id, start, end));
            }
        }
        quads.link();
        quads
    }

    /// The quads of one step of subdivision of the pairs of `net` and the facets left alone: a
    /// quad at each corner of each, between the middles of its sides and its centre. Every face
    /// gives quads, so this never fails to make some.
    pub(super) fn of_step(net: &Net<'a>, pairing: &Pairing) -> Self {
        let mut quads = Self::empty(net);
        // the middle of each side that is still a side of a face
        let mut middles = vec![NONE; net.tri.sides()];
        let inner = |h: usize| pairing.side(net, h / 3) == Some(h);
        for h in 0..net.tri.sides() {
            if !net.tri.stands(h) || inner(h) {
                continue;
            }
            let (point, place) = net.middle(h);
            let middle = quads.points.len();
            quads.points.push(point);
            quads.places.push(place);
            put(&mut middles, h, middle);
            put(&mut middles, net.tri.twin(h), middle);
            if let Some((curve, start, end)) = net.span(h) {
                let half = 0.5 * (start + end);
                let along = net.tri.rail(h).is_some_and(|(_, along)| along);
                let (a, b) = (net.tri.from(h), net.tri.to(h));
                let (first, last) = if along { (a, b) } else { (b, a) };
                quads
                    .sharp
                    .insert(ends(first, middle), (curve, start, half));
                quads.sharp.insert(ends(last, middle), (curve, half, end));
            }
        }
        for f in net.tri.facets() {
            let patch = net.tri.patch(f);
            let sides = match pairing.side(net, f) {
                None => vec![3 * f, 3 * f + 1, 3 * f + 2],
                Some(h) => {
                    let t = net.tri.twin(h);
                    if t < h {
                        continue;
                    }
                    vec![next(t), prev(t), next(h), prev(h)]
                }
            };
            let sum = sides
                .iter()
                .fold(Vec3::ZERO, |sum, &h| sum + net.point(net.tri.from(h)));
            let middle = sum * (1.0 / sides.len().max(1) as f64);
            let near = sides
                .iter()
                .filter_map(|&h| net.settled(net.tri.from(h), patch, middle))
                .min_by(|(p, _), (q, _)| {
                    let far = |r: &Vec3| (*r - middle).length_squared();
                    far(p).total_cmp(&far(q))
                });
            let (point, place) = near.unwrap_or((middle, Place::Facet(0)));
            let centre = quads.points.len();
            quads.points.push(point);
            quads.places.push(place);
            let before = sides.iter().cycle().skip(sides.len().max(1) - 1);
            for (&h, &last) in sides.iter().zip(before) {
                let quad = [net.tri.from(h), at(&middles, h), centre, at(&middles, last)];
                quads.faces.push(quad);
                quads.patches.push(patch);
            }
        }
        quads.link();
        quads
    }

    /// The quads of one step of subdivision of these: four of each, its new points on the source.
    pub(super) fn refined(&self) -> Self {
        let mut quads = Self {
            source: self.source,
            curves: self.curves,
            points: self.points.clone(),
            places: self.places.clone(),
            faces: Vec::new(),
            patches: Vec::new(),
            sharp: BTreeMap::new(),
            around: Vec::new(),
            asked: BTreeMap::new(),
            limits: self.limits,
        };
        let mut middles: BTreeMap<Ends, usize> = BTreeMap::new();
        for f in 0..self.faces.len() {
            if !self.alive(f) {
                continue;
            }
            let (face, patch) = (self.face(f), at(&self.patches, f));
            let corners = face.map(|p| self.point(p));
            let [a, b, c, d] = corners;
            let sides = edges(face).map(|edge| {
                if let Some(&middle) = middles.get(&edge) {
                    return middle;
                }
                let middle = quads.points.len();
                middles.insert(edge, middle);
                let [p, q] = edge;
                let (point, place) = match self.sharp.get(&edge) {
                    Some(&(id, start, end)) => {
                        let half = 0.5 * (start + end);
                        let curve = self.curves.all.get(id);
                        let u = curve.map_or(half, |c| c.wrapped(half));
                        // (the start is the end whose place it is, or the corner the curve
                        // starts at)
                        let starts = |p: usize| match self.place(p) {
                            Place::Curve(_, u) => (u - start).abs() <= 0.0,
                            Place::Corner(q) => {
                                start <= 0.0 && curve.and_then(|c| c.points.first()) == Some(&q)
                            }
                            Place::Facet(_) => false,
                        };
                        let (first, last) = if starts(p) { (p, q) } else { (q, p) };
                        quads.sharp.insert(ends(first, middle), (id, start, half));
                        quads.sharp.insert(ends(last, middle), (id, half, end));
                        let point = curve.map_or(self.point(p), |c| c.point(self.source, u));
                        (point, Place::Curve(id, u))
                    }
                    None => self.settled(&edge, patch, (self.point(p) + self.point(q)) * 0.5),
                };
                quads.points.push(point);
                quads.places.push(place);
                middle
            });
            let (point, place) = self.settled(&face, patch, (a + b + c + d) * 0.25);
            let centre = quads.points.len();
            quads.points.push(point);
            quads.places.push(place);
            let [ab, bc, cd, da] = sides;
            let [a, b, c, d] = face;
            for quad in [
                [a, ab, centre, da],
                [b, bc, centre, ab],
                [c, cd, centre, bc],
                [d, da, centre, cd],
            ] {
                quads.faces.push(quad);
                quads.patches.push(patch);
            }
        }
        quads.link();
        quads
    }

    /// The source's facet of `patch` at point `p`.
    fn facet_in(&self, p: usize, patch: usize) -> Option<usize> {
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

    /// The point of `patch` nearest `there`, on walks from the points `from`.
    pub(super) fn settled(&self, from: &[usize], patch: usize, there: Vec3) -> (Vec3, Place) {
        let near = from
            .iter()
            .filter_map(|&p| self.facet_in(p, patch))
            .map(|facet| self.source.settle(facet, there))
            .min_by(|a, b| a.distance.total_cmp(&b.distance));
        near.map_or((there, Place::Facet(0)), |near| {
            (near.point, Place::Facet(near.facet))
        })
    }

    /// Fills in the quads around each point and what the corners ask for.
    fn link(&mut self) {
        self.around = vec![Vec::new(); self.points.len()];
        for (f, face) in self.faces.iter().enumerate() {
            for &p in face {
                if let Some(list) = self.around.get_mut(p) {
                    list.push(f);
                }
            }
        }
        self.asked.clear();
        for (p, place) in self.places.iter().enumerate() {
            let &Place::Corner(q) = place else {
                continue;
            };
            let mut angles: BTreeMap<usize, f64> = BTreeMap::new();
            for f in self.source.facets_at(q) {
                let corners = at(&self.source.facets, f);
                let Some(i) = corners.iter().position(|&c| c == q) else {
                    continue;
                };
                let point = |k: usize| {
                    let c = corners.get((i + k) % 3).copied().unwrap_or(q);
                    at(&self.source.points, c)
                };
                let normal = at(&self.source.normals, f);
                let angle = angle_at(point(0), point(1), point(2), normal);
                if angle.is_finite() {
                    *angles.entry(at(&self.source.patches, f)).or_default() += angle;
                }
            }
            for (patch, angle) in angles {
                let quarters = (angle / std::f64::consts::FRAC_PI_2).round();
                self.asked
                    .insert((p, patch), quarters.max(1.0).min(12.0) as usize);
            }
        }
    }

    pub(super) fn point(&self, p: usize) -> Vec3 {
        at(&self.points, p)
    }

    pub(super) fn place(&self, p: usize) -> Place {
        at(&self.places, p)
    }

    pub(super) fn face(&self, f: usize) -> [usize; 4] {
        at(&self.faces, f)
    }

    pub(super) fn around(&self, p: usize) -> &[usize] {
        self.around.get(p).map_or(&[], Vec::as_slice)
    }

    pub(super) fn alive(&self, f: usize) -> bool {
        let [a, _, c, _] = self.face(f);
        a != c
    }

    pub(super) fn free(&self, p: usize) -> bool {
        matches!(self.place(p), Place::Facet(_))
    }

    /// The one or two quads beside an edge.
    pub(super) fn beside(&self, a: usize, b: usize) -> impl Iterator<Item = usize> + '_ {
        let around = self.around(a).iter().copied();
        around.filter(move |&f| edges(self.face(f)).contains(&ends(a, b)))
    }

    /// The points joined to `p` by edges.
    fn ring(&self, p: usize) -> Vec<usize> {
        let mut ring = Vec::new();
        for &f in self.around(p) {
            for [before, here, after] in turns(self.face(f)) {
                if here == p {
                    ring.extend([before, after]);
                }
            }
        }
        ring.sort_unstable();
        ring.dedup();
        ring
    }

    /// The way the source faces at `p` on the side of `patch`.
    fn shade(&self, p: usize, patch: usize) -> Vec3 {
        let facet = self.facet_in(p, patch);
        facet.map_or(Vec3::ZERO, |f| at(&self.source.shades, f))
    }

    /// The flattest corner of a quad with corner points `p`: the least sine of its angles, seen
    /// the way the source faces there; below 0 where it folds over.
    fn soundness(&self, face: [usize; 4], points: [Vec3; 4], patch: usize) -> f64 {
        let [a, b, c, d] = points;
        let mut least = 1.0_f64;
        let corners = [[d, a, b], [a, b, c], [b, c, d], [c, d, a]];
        for (&p, [before, here, after]) in face.iter().zip(corners) {
            let shade = self.shade(p, patch);
            if shade == Vec3::ZERO {
                continue;
            }
            let (u, v) = (unit(after - here), unit(before - here));
            least = least.min(u.cross(v).dot(shade));
        }
        least
    }

    /// The soundness of quad `f` as it is.
    pub(super) fn sound(&self, f: usize) -> f64 {
        let face = self.face(f);
        self.soundness(face, face.map(|p| self.point(p)), at(&self.patches, f))
    }

    /// The least soundness of the quads around `p` with it at `there`.
    fn sound_around(&self, p: usize, there: Vec3) -> f64 {
        self.around(p).iter().fold(1.0_f64, |least, &f| {
            let face = self.face(f);
            let points = face.map(|q| if q == p { there } else { self.point(q) });
            least.min(self.soundness(face, points, at(&self.patches, f)))
        })
    }

    /// How far the number of quads around `p` in `patch` is from what its angle there asks,
    /// squared, with `more` of them more than there are.
    fn excess(&self, p: usize, patch: usize, more: i64) -> i64 {
        let around = self.around(p).iter();
        let (count, asked) = match self.place(p) {
            Place::Facet(_) => (around.count(), 4),
            Place::Curve(id, _) => {
                let curve = self.curves.all.get(id);
                let sides = curve.map_or([None; 2], |c| c.patches(self.source));
                let both = sides == [Some(patch); 2];
                let here = around.filter(|&&f| at(&self.patches, f) == patch);
                (here.count(), if both { 4 } else { 2 })
            }
            Place::Corner(_) => {
                let here = around.filter(|&&f| at(&self.patches, f) == patch);
                let asked = self.asked.get(&(p, patch)).copied();
                (here.count(), asked.unwrap_or(1))
            }
        };
        let off = count as i64 + more - asked as i64;
        // Fewer than there can be is no shape at all; too few inside a patch folds the limit.
        let count = count as i64 + more;
        if count < 1 || (self.free(p) && count < 3) {
            return 1_000;
        }
        off * off
    }

    /// Replaces the quads `gone` with `faces`, of the same patch.
    pub(super) fn replace(&mut self, gone: &[usize], faces: &[[usize; 4]]) {
        for (i, &f) in gone.iter().enumerate() {
            for p in self.face(f) {
                if let Some(list) = self.around.get_mut(p) {
                    list.retain(|&g| g != f);
                }
            }
            let first = self.face(f)[0];
            let face = faces.get(i).copied().unwrap_or([first; 4]);
            put(&mut self.faces, f, face);
            if faces.get(i).is_some() {
                for p in face {
                    if let Some(list) = self.around.get_mut(p) {
                        list.push(f);
                    }
                }
            }
        }
    }

    /// Whether `face` has the corners of another quad than those `but`.
    pub(super) fn doubled(&self, face: [usize; 4], but: &[usize]) -> bool {
        self.around(face[0])
            .iter()
            .any(|f| !but.contains(f) && face.iter().all(|p| self.face(*f).contains(p)))
    }

    /// Drops `p`, inside a patch with only two quads around it, and makes them one.
    pub(super) fn drop_doublet(&mut self, p: usize) -> bool {
        let &[f, g] = self.around(p) else {
            return false;
        };
        if !self.free(p) {
            return false;
        }
        let across = |f: usize| {
            turns(self.face(f))
                .into_iter()
                .find(|t| t[1] == p)
                .and_then(|[before, _, after]| {
                    let far = self.face(f).into_iter();
                    let far = far.filter(|q| ![before, p, after].contains(q)).last()?;
                    Some([before, after, far])
                })
        };
        let (Some([a, c, x]), Some([other_c, other_a, y])) = (across(f), across(g)) else {
            return false;
        };
        // f is p, c, x, a and g is p, a, y, c
        let quad = [c, x, a, y];
        if a != other_a || c != other_c || x == y || self.doubled(quad, &[f, g]) {
            return false;
        }
        self.replace(&[f, g], &[quad]);
        true
    }

    /// Whether `a` can be moved onto `c` across their quad `f`, whose other corners are `b` and
    /// `d`.
    fn can_close(&self, f: usize, [a, b, c, d]: [usize; 4]) -> bool {
        if !self.free(a) {
            return false;
        }
        let ring = self.ring(a);
        let other = self.ring(c);
        if ring.contains(&c)
            || ring
                .iter()
                .any(|q| ![b, d].contains(q) && other.contains(q))
        {
            return false;
        }
        // (the two share the quad between them and no other)
        if self
            .around(a)
            .iter()
            .any(|g| *g != f && self.around(c).contains(g))
        {
            return false;
        }
        self.around(a).len() + self.around(c).len() <= MOST_AROUND + 2
    }

    /// Closes quad `f` by moving one of two corners across from each other onto the other, if
    /// that makes the quads around it better.
    fn close(&mut self, f: usize) -> bool {
        let mut best: Option<(Gain, Closing)> = None;
        for corners in turns_of(self.face(f)) {
            let Some((gain, closing)) = self.closing(f, corners) else {
                continue;
            };
            if gain.worth() && gain.beats(best.as_ref().map(|&(gain, _)| gain)) {
                best = Some((gain, closing));
            }
        }
        let Some((_, closing)) = best else {
            return false;
        };
        self.shut(&closing);
        true
    }

    /// What it is to close quad `f`, its corners from the one that moves on `corners`, and what
    /// is won by it; `None` where it cannot be.
    pub(super) fn closing(&self, f: usize, corners: [usize; 4]) -> Option<(Gain, Closing)> {
        let patch = at(&self.patches, f);
        let [from, side, to, other] = corners;
        if !self.can_close(f, corners) {
            return None;
        }
        let more = self.around(from).len() as i64 - 2;
        let before = corners.map(|p| self.excess(p, patch, 0));
        let after = [
            self.excess(to, patch, more),
            self.excess(side, patch, -1),
            self.excess(other, patch, -1),
        ];
        let (point, place) = match self.place(to) {
            Place::Facet(facet) => {
                let middle = (self.point(from) + self.point(to)) * 0.5;
                let near = self.source.settle(facet, middle);
                (near.point, Place::Facet(near.facet))
            }
            held => (self.point(to), held),
        };
        let [was, is] = self.closed_sound(f, from, to, point);
        let gain = Gain {
            regular: before.iter().sum::<i64>() - after.iter().sum::<i64>(),
            before: was,
            after: is,
        };
        let closing = Closing {
            face: f,
            from,
            to,
            point,
            place,
        };
        Some((gain, closing))
    }

    /// Closes a quad; what it was is returned, for [`Self::open`].
    pub(super) fn shut(&mut self, closing: &Closing) -> Undo {
        let &Closing {
            face,
            from,
            to,
            point,
            place,
        } = closing;
        let mut faces = vec![(face, self.face(face))];
        self.replace(&[face], &[]);
        for g in self.around(from).to_vec() {
            let face = self.face(g);
            faces.push((g, face));
            self.replace(&[g], &[face.map(|p| if p == from { to } else { p })]);
        }
        let undo = Undo {
            faces,
            to,
            point: self.point(to),
            place: self.place(to),
        };
        put(&mut self.points, to, point);
        put(&mut self.places, to, place);
        undo
    }

    /// Undoes the last [`Self::shut`].
    pub(super) fn open(&mut self, undo: Undo) {
        for (f, face) in undo.faces {
            self.replace(&[f], &[face]);
        }
        put(&mut self.points, undo.to, undo.point);
        put(&mut self.places, undo.to, undo.place);
    }

    pub(super) fn patch(&self, f: usize) -> usize {
        at(&self.patches, f)
    }

    /// The least soundness of the quads around `from` and `to`, `f` among them, and of those
    /// but `f` with both at `there`.
    fn closed_sound(&self, f: usize, from: usize, to: usize, there: Vec3) -> [f64; 2] {
        let around = self.around(from).iter().chain(self.around(to));
        let (mut before, mut after) = (self.sound(f), 1.0_f64);
        for &g in around.filter(|&&g| g != f) {
            let face = self.face(g);
            let patch = at(&self.patches, g);
            before = before.min(self.sound(g));
            let points = face.map(|p| {
                if p == from || p == to {
                    there
                } else {
                    self.point(p)
                }
            });
            after = after.min(self.soundness(face, points, patch));
        }
        [before, after]
    }

    /// The best way to fill a ring of six corners with two quads of `patch`, in place of the
    /// quads `gone`, which had `had` quads at each corner of the ring and points inside it that
    /// were off by `inside`.
    fn halves(
        &self,
        ring: [usize; 6],
        had: [i64; 6],
        inside: i64,
        gone: &[usize],
    ) -> Option<[[usize; 4]; 2]> {
        let patch = gone.first().map_or(0, |&f| at(&self.patches, f));
        let [a, b, c, d, e, f] = ring;
        let was: i64 = ring.iter().map(|&p| self.excess(p, patch, 0)).sum();
        let before = gone.iter().fold(1.0_f64, |m, &g| m.min(self.sound(g)));
        let mut best: Option<(Gain, [[usize; 4]; 2])> = None;
        for (cut, quads) in [
            ([a, d], [[a, b, c, d], [d, e, f, a]]),
            ([b, e], [[b, c, d, e], [e, f, a, b]]),
            ([c, f], [[c, d, e, f], [f, a, b, c]]),
        ] {
            let [one, other] = cut;
            let near = |f: &&usize| !gone.contains(f);
            let joined = one == other
                || self
                    .around(one)
                    .iter()
                    .filter(near)
                    .any(|&g| edges(self.face(g)).contains(&ends(one, other)));
            if joined || quads.iter().any(|&q| self.doubled(q, gone)) {
                continue;
            }
            let is: i64 = ring
                .iter()
                .zip(had)
                .map(|(&p, had)| {
                    let has = if cut.contains(&p) { 2 } else { 1 };
                    self.excess(p, patch, has - had)
                })
                .sum();
            let sound = |q: [usize; 4]| self.soundness(q, q.map(|p| self.point(p)), patch);
            let gain = Gain {
                regular: was + inside - is,
                before,
                after: quads.iter().fold(1.0_f64, |m, &q| m.min(sound(q))),
            };
            if gain.worth() && gain.beats(best.map(|(gain, _)| gain)) {
                best = Some((gain, quads));
            }
        }
        best.map(|(_, quads)| quads)
    }

    /// The corners of `face` in turn from the side that starts with `first`, `second`.
    fn turned_to(&self, face: usize, first: usize, second: usize) -> Option<[usize; 4]> {
        let [p, q, r, s] = self.face(face);
        [[p, q, r, s], [q, r, s, p], [r, s, p, q], [s, p, q, r]]
            .into_iter()
            .find(|t| t[0] == first && t[1] == second)
    }

    /// The two quads beside the edge from `a` to `b` where it is not sharp: the one that runs
    /// along it first.
    fn across(&self, a: usize, b: usize) -> Option<[usize; 2]> {
        if self.sharp.contains_key(&ends(a, b)) {
            return None;
        }
        let sides: Vec<usize> = self.beside(a, b).collect();
        let &[f, g] = sides.as_slice() else {
            return None;
        };
        if self.turned_to(f, a, b).is_some() {
            Some([f, g])
        } else {
            Some([g, f])
        }
    }

    /// Turns the edge from `a` to `b` one corner on around its two quads, one way or the other,
    /// if that makes them better.
    pub(super) fn turn(&mut self, a: usize, b: usize) -> bool {
        let Some([f, g]) = self.across(a, b) else {
            return false;
        };
        let (Some([_, _, c, d]), Some([_, _, e, h])) =
            (self.turned_to(f, a, b), self.turned_to(g, b, a))
        else {
            return false;
        };
        let ring = [a, e, h, b, c, d];
        match self.halves(ring, [2, 1, 1, 2, 1, 1], 0, &[f, g]) {
            Some(quads) => {
                self.replace(&[f, g], &quads);
                true
            }
            None => false,
        }
    }

    /// Drops two joined points inside a patch with three quads around each, and fills the ring
    /// around them with two quads in place of four, if that makes them better.
    pub(super) fn drop_pair(&mut self, u: usize, v: usize) -> bool {
        if [u, v]
            .iter()
            .any(|&p| !self.free(p) || self.around(p).len() != 3)
        {
            return false;
        }
        let Some([f, g]) = self.across(u, v) else {
            return false;
        };
        let third = |p: usize| {
            let mut around = self.around(p).iter().copied();
            around.find(|&k| k != f && k != g)
        };
        let (Some(at_u), Some(at_v)) = (third(u), third(v)) else {
            return false;
        };
        let (Some([_, _, a, b]), Some([_, _, c, d])) =
            (self.turned_to(f, u, v), self.turned_to(g, v, u))
        else {
            return false;
        };
        // u's third quad runs from b past u to c, v's from d past v to a
        let (Some([_, _, x, _]), Some([_, _, y, _])) =
            (self.turned_to(at_u, u, b), self.turned_to(at_v, v, d))
        else {
            return false;
        };
        if at_u == at_v || x == y {
            return false;
        }
        let ring = [a, b, x, c, d, y];
        let gone = [f, g, at_u, at_v];
        match self.halves(ring, [2, 2, 1, 2, 2, 1], 2, &gone) {
            Some(quads) => {
                self.replace(&gone, &quads);
                true
            }
            None => false,
        }
    }

    /// Makes the points more regular, evening the quads out between rounds.
    pub(super) fn tidy(&mut self, ask: Ask<'_>) -> Result<()> {
        for _ in 0..TIDY_ROUNDS {
            ask()?;
            let mut changed = 0;
            for p in 0..self.points.len() {
                changed += usize::from(self.drop_doublet(p));
            }
            for f in 0..self.faces.len() {
                if self.alive(f) {
                    changed += usize::from(self.close(f));
                }
            }
            for f in 0..self.faces.len() {
                if self.alive(f) {
                    for [a, b] in edges(self.face(f)) {
                        if self.drop_pair(a, b) || self.turn(a, b) {
                            changed += 1;
                            break;
                        }
                    }
                }
            }
            self.even_out(4, ask)?;
            if changed == 0 {
                break;
            }
        }
        Ok(())
    }

    /// Where quad `f`'s corners would be if it were the rectangle nearest to it.
    fn rectangle(&self, f: usize) -> Option<[Vec3; 4]> {
        let [a, b, c, d] = self.face(f).map(|p| self.point(p));
        let centre = (a + b + c + d) * 0.25;
        let u = (b - a + c - d) * 0.5;
        let v = (d - a + c - b) * 0.5;
        let normal = unit(u.cross(v));
        if normal == Vec3::ZERO {
            return None;
        }
        // the two ways turned to be square to each other, each by as much
        let (x, y) = (unit(u), unit(v));
        let along = unit(x + y.cross(normal));
        let across = normal.cross(along);
        // part of the way from the rectangle to the square of the same size
        let (wide, high) = (u.length(), v.length());
        let side = (wide * high).sqrt();
        let half = |length: f64| 0.5 * (0.7 * length + 0.3 * side);
        let (s, t) = (along * half(wide), across * half(high));
        Some([
            centre - s - t,
            centre + s - t,
            centre + s + t,
            centre - s + t,
        ])
    }

    /// Moves each free point toward where the quads around it would have it to be rectangles,
    /// on the source.
    pub(super) fn even_out(&mut self, rounds: usize, ask: Ask<'_>) -> Result<()> {
        let faces: Vec<usize> = (0..self.faces.len()).filter(|&f| self.alive(f)).collect();
        let points: Vec<usize> = (0..self.points.len()).collect();
        self.even_out_part(&faces, &points, rounds, ask)
    }

    /// [`Self::even_out`] of `points` alone, `faces` those around them.
    pub(super) fn even_out_part(
        &mut self,
        faces: &[usize],
        points: &[usize],
        rounds: usize,
        ask: Ask<'_>,
    ) -> Result<()> {
        let mut wanted: Vec<Option<[Vec3; 4]>> = vec![None; self.faces.len()];
        let mut followed = vec![false; self.faces.len()];
        for _ in 0..rounds {
            ask()?;
            for &f in faces {
                put(&mut wanted, f, self.rectangle(f));
                if self.limits.is_some() {
                    put(&mut followed, f, self.follows(f));
                }
            }
            for &p in points {
                let Place::Facet(facet) = self.place(p) else {
                    continue;
                };
                let (mut sum, mut count) = (Vec3::ZERO, 0_usize);
                for &f in self.around(p) {
                    let corners = wanted.get(f).copied().flatten();
                    let i = self.face(f).iter().position(|&q| q == p);
                    if let Some(there) = i.and_then(|i| corners?.get(i).copied()) {
                        sum += there;
                        count += 1;
                    }
                }
                if count == 0 {
                    continue;
                }
                let own = self.point(p);
                let there = own + (sum * (1.0 / count as f64) - own) * 0.8;
                let near = self.source.settle(facet, there);
                let after = self.sound_around(p, near.point);
                if after >= SOUND || after >= self.sound_around(p, own) {
                    put(&mut self.points, p, near.point);
                    put(&mut self.places, p, Place::Facet(near.facet));
                    let lost = |&f: &usize| at(&followed, f) && !self.follows(f);
                    if self.around(p).iter().any(lost) {
                        put(&mut self.points, p, own);
                        put(&mut self.places, p, Place::Facet(facet));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether every point inside a patch has three quads or more.
    pub(super) fn regular(&self) -> bool {
        (0..self.points.len()).all(|p| !self.free(p) || self.around(p).len() >= 3)
    }

    /// How many quads are folded over or nearly flat at a corner, and points inside patches that
    /// only two quads meet at: those two lie on each other or are flat there.
    pub(super) fn unsound(&self) -> usize {
        let there = (0..self.faces.len()).filter(|&f| self.alive(f));
        let bad = there.filter(|&f| self.sound(f) < 0.5 * SOUND).count();
        let points = (0..self.points.len()).filter(|&p| self.free(p));
        bad + points
            .filter(|&p| (1..3).contains(&self.around(p).len()))
            .count()
    }

    /// How many quads have two sides that run on into each other along a curve of the shape.
    pub(super) fn flat_corners(&self) -> usize {
        let flat = |&p: &usize| {
            let (&[f], false) = (self.around(p), self.free(p)) else {
                return false;
            };
            let turn = turns(self.face(f))
                .into_iter()
                .find(|&[_, here, _]| here == p);
            turn.is_some_and(|[before, here, after]| {
                let way = |q: usize| unit(self.point(q) - self.point(here));
                way(before).dot(way(after)) < -0.85
            })
        };
        (0..self.points.len()).filter(flat).count()
    }

    /// How far these are from good quads, about `asked` of them: the part of the points inside
    /// patches that have other than four quads, how skew the quads' corners are, as a part of a
    /// right angle, and much for each quad that is folded or nearly and for a count far off.
    pub(super) fn cost(&self, asked: usize) -> f64 {
        let (mut skew, mut count) = (0.0, 0.0);
        for f in (0..self.faces.len()).filter(|&f| self.alive(f)) {
            let points = self.face(f).map(|p| self.point(p));
            for [before, here, after] in turns([0, 1, 2, 3]) {
                let corner = |i: usize| points.get(i).copied().unwrap_or(Vec3::ZERO);
                let way = |i: usize| unit(corner(i) - corner(here));
                let cosine = way(before).dot(way(after));
                skew += 0.25 * cosine * cosine;
            }
            count += 1.0;
        }
        if count == 0.0 {
            return f64::INFINITY;
        }
        let odd = (0..self.points.len())
            .filter(|&p| self.free(p) && ![0, 4].contains(&self.around(p).len()))
            .count();
        let off = (count / asked.max(1) as f64).max(asked as f64 / count);
        // (within a factor of 1.5 every count will do)
        let off = (off - 1.5).max(0.0);
        odd as f64 / count + (skew / count).sqrt() + self.unsound() as f64 + off
    }

    /// The quads that are there and the points they use, each point's place with it.
    pub(super) fn compact(&mut self) {
        let mut now = vec![NONE; self.points.len()];
        let (mut points, mut places) = (Vec::new(), Vec::new());
        let (mut faces, mut patches) = (Vec::new(), Vec::new());
        for f in 0..self.faces.len() {
            if !self.alive(f) {
                continue;
            }
            let face = self.face(f).map(|p| {
                if at(&now, p) == NONE {
                    put(&mut now, p, points.len());
                    points.push(self.point(p));
                    places.push(self.place(p));
                }
                at(&now, p)
            });
            faces.push(face);
            patches.push(at(&self.patches, f));
        }
        self.sharp = self
            .sharp
            .iter()
            .map(|(&[a, b], &span)| (ends(at(&now, a), at(&now, b)), span))
            .filter(|&([a, b], _)| a != NONE && b != NONE)
            .collect();
        self.points = points;
        self.places = places;
        self.faces = faces;
        self.patches = patches;
        self.link();
    }
}
