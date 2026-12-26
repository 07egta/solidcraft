//! A cage refined by the rules of [`crate::form_subdivision::step_points`], its points as sparse
//! rows of weights on the cage's own: rows hold however the cage's points move, so the cage is
//! refined once and a fit moves its points as often as it likes.
//!
//! Creases here are sharp for good or not there at all, so a vertex has one of four rules
//! ([`Rule`]) at every level. [`Net::limits`] gives the rows of every vertex's place on the limit
//! surface: the closed forms of [`crate::form_subdivision::smooth_limit`] and
//! [`crate::form_subdivision::crease_limit`], and at the end of a crease inside the surface (a
//! dart; Hoppe et al., "Piecewise smooth surface reconstruction", 1994) the left eigenvector of
//! its fan's own step, found by repeating the step.

use std::collections::BTreeMap;

use solidcore_kernel::{Result, Vec3};

use super::super::{bad, Ask};
use crate::form_limit::ControlCage;

/// No face: the open side of a boundary edge.
pub(super) const NONE: u32 = u32::MAX;

/// How often a loop over rows asks whether to go on.
const ASK_EVERY: usize = 1 << 14;

/// How often a dart's step is repeated: its second eigenvalue is below 0.66 at any valence, and
/// `0.66^96 < 1e-17`.
const DART_STEPS: usize = 96;

/// `points` at `i`, the origin past their end.
pub(super) fn at(points: &[Vec3], i: u32) -> Vec3 {
    points.get(i as usize).copied().unwrap_or(Vec3::ZERO)
}

/// Adds `v` times `share` to `sum`: the one step of every product of rows with points, and most
/// of a fit's time.
#[inline]
pub(super) fn add(sum: &mut Vec3, v: Vec3, share: f64) {
    sum.x += v.x * share;
    sum.y += v.y * share;
    sum.z += v.z * share;
}

/// Rows of weights on a cage's control points: control point and share.
#[derive(Clone, Debug, Default)]
pub(super) struct Rows {
    ends: Vec<usize>,
    entries: Vec<(u32, f64)>,
}

impl Rows {
    /// The control points' own rows.
    fn identity(count: usize) -> Self {
        Self {
            ends: (1..=count).collect(),
            entries: (0..count).map(|i| (i as u32, 1.0)).collect(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.ends.len()
    }

    /// Row `i`, empty past the end.
    pub(super) fn row(&self, i: usize) -> &[(u32, f64)] {
        let start = i.checked_sub(1).and_then(|i| self.ends.get(i));
        let start = start.copied().unwrap_or(0);
        self.ends
            .get(i)
            .and_then(|&end| self.entries.get(start..end))
            .unwrap_or(&[])
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &[(u32, f64)]> {
        (0..self.len()).map(|i| self.row(i))
    }

    /// Adds a row.
    pub(super) fn push(&mut self, row: impl IntoIterator<Item = (u32, f64)>) {
        self.entries.extend(row);
        self.ends.push(self.entries.len());
    }

    /// Each row's place when the control points are at `points`.
    pub(super) fn places(&self, points: &[Vec3]) -> Vec<Vec3> {
        self.iter().map(|row| placed(row, points)).collect()
    }

    /// Adds to each control point the sum over the rows of its share times the row's `value`.
    pub(super) fn gather(&self, values: &[Vec3], out: &mut [Vec3]) {
        for (row, &value) in self.iter().zip(values) {
            for &(id, weight) in row {
                if let Some(sum) = out.get_mut(id as usize) {
                    add(sum, value, weight);
                }
            }
        }
    }
}

/// The place of a row when the control points are at `points`.
pub(super) fn placed(row: &[(u32, f64)], points: &[Vec3]) -> Vec3 {
    let mut sum = Vec3::ZERO;
    for &(id, weight) in row {
        add(&mut sum, at(points, id), weight);
    }
    sum
}

/// Sums rows into one.
struct Mixer {
    sums: Vec<f64>,
    met: Vec<bool>,
    ids: Vec<u32>,
}

impl Mixer {
    fn new(count: usize) -> Self {
        Self {
            sums: vec![0.0; count],
            met: vec![false; count],
            ids: Vec::new(),
        }
    }

    fn add(&mut self, row: &[(u32, f64)], share: f64) {
        for &(id, weight) in row {
            let i = id as usize;
            if let (Some(sum), Some(met)) = (self.sums.get_mut(i), self.met.get_mut(i)) {
                if !*met {
                    *met = true;
                    self.ids.push(id);
                }
                *sum += weight * share;
            }
        }
    }

    /// Ends the row and starts the next.
    fn finish(&mut self, into: &mut Rows) {
        self.ids.sort_unstable();
        for &id in &self.ids {
            let i = id as usize;
            if let (Some(sum), Some(met)) = (self.sums.get_mut(i), self.met.get_mut(i)) {
                if *sum != 0.0 {
                    into.entries.push((id, *sum));
                }
                *sum = 0.0;
                *met = false;
            }
        }
        self.ids.clear();
        into.ends.push(into.entries.len());
    }
}

/// An edge of a [`Net`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Side {
    /// Its ends, the smaller first.
    pub(super) ends: [u32; 2],
    /// The faces beside it, the second [`NONE`] on a boundary.
    pub(super) faces: [u32; 2],
    /// Whether it is a crease or a boundary.
    pub(super) sharp: bool,
}

impl Side {
    /// The end that is not `v`.
    pub(super) const fn other(&self, v: u32) -> u32 {
        let [a, b] = self.ends;
        if a == v {
            b
        } else {
            a
        }
    }

    /// Whether only one face is beside it.
    pub(super) const fn open(&self) -> bool {
        self.faces[1] == NONE
    }
}

/// Which rule moves a vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rule {
    /// The smooth one, with no crease there.
    Smooth,
    /// The smooth one, at the end of the one crease there, this edge.
    Dart(u32),
    /// The curve's, along a crease or boundary from the one vertex to the other.
    Crease([u32; 2]),
    /// None: it stays.
    Corner,
}

/// Lists of indices, one list a vertex.
#[derive(Clone, Debug, Default)]
struct Lists {
    ends: Vec<usize>,
    items: Vec<u32>,
}

impl Lists {
    /// `pairs` of list and item, the items of a list in their order.
    fn new(count: usize, mut pairs: Vec<(u32, u32)>) -> Self {
        pairs.sort_unstable();
        let mut lists = Self::default();
        let mut rest = pairs.iter().peekable();
        for list in 0..count {
            while let Some(&(_, item)) = rest.next_if(|&&(l, _)| l as usize <= list) {
                lists.items.push(item);
            }
            lists.ends.push(lists.items.len());
        }
        lists
    }

    fn list(&self, i: u32) -> &[u32] {
        let i = i as usize;
        let start = i.checked_sub(1).and_then(|i| self.ends.get(i));
        let start = start.copied().unwrap_or(0);
        self.ends
            .get(i)
            .and_then(|&end| self.items.get(start..end))
            .unwrap_or(&[])
    }
}

/// Faces, edges and rules of a cage at one level of its refinement.
#[derive(Clone, Debug)]
pub(super) struct Net {
    /// How many vertices it has.
    pub(super) points: usize,
    /// The faces, as cycles of vertices.
    pub(super) faces: Vec<Vec<u32>>,
    /// The edges, in the order the faces name them.
    pub(super) sides: Vec<Side>,
    /// The edge from each corner of each face to the next, face by face.
    pub(super) sides_of: Vec<u32>,
    /// Each vertex's rule.
    pub(super) rules: Vec<Rule>,
    /// Which vertices are corners whatever their edges.
    fixed: Vec<bool>,
    sides_at: Lists,
    faces_at: Lists,
}

impl Net {
    /// The net of a cage [`ControlCage::step`] takes: its rules need the fans that checks.
    ///
    /// # Errors
    /// `InvalidInput` for a sharpness that is neither 0 nor 10.
    pub(super) fn of(cage: &ControlCage) -> Result<Self> {
        let sharp = |s: f64| {
            if s == 0.0 {
                Ok(false)
            } else if s == 10.0 {
                Ok(true)
            } else {
                Err(bad(
                    "a crease of the cage is neither smooth nor sharp for good",
                ))
            }
        };
        let mut fixed = vec![false; cage.points.len()];
        for (&v, &s) in &cage.vertices {
            let slot = fixed
                .get_mut(v)
                .ok_or_else(|| bad("a sharp vertex is not a point of the cage"))?;
            *slot = sharp(s)?;
        }
        let mut creases = BTreeMap::new();
        for (&[a, b], &s) in &cage.edges {
            creases.insert([a as u32, b as u32], sharp(s)?);
        }
        let faces = cage
            .faces
            .iter()
            .map(|f| f.iter().map(|&v| v as u32).collect())
            .collect();
        let crease = |ends: [u32; 2]| creases.get(&ends).copied().unwrap_or(false);
        Ok(Self::made(fixed, faces, crease))
    }

    fn made(fixed: Vec<bool>, faces: Vec<Vec<u32>>, crease: impl Fn([u32; 2]) -> bool) -> Self {
        // each side of each face, by its ends, then by when it is named
        let mut named = Vec::new();
        for (f, face) in (0u32..).zip(&faces) {
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                named.push(([a.min(b), a.max(b)], named.len(), f));
            }
        }
        let mut sides_of = vec![NONE; named.len()];
        named.sort_unstable();
        let mut found: Vec<([usize; 2], Side)> = Vec::new();
        for (ends, name, face) in named {
            match found.last_mut() {
                Some((names, side)) if side.ends == ends => {
                    names[1] = name;
                    side.faces[1] = face;
                }
                _ => found.push((
                    [name; 2],
                    Side {
                        ends,
                        faces: [face, NONE],
                        sharp: false,
                    },
                )),
            }
        }
        found.sort_unstable_by_key(|&([first, _], _)| first);
        let mut sides = Vec::new();
        for (names, mut side) in found {
            side.sharp = side.open() || crease(side.ends);
            for name in names {
                if let Some(slot) = sides_of.get_mut(name) {
                    *slot = sides.len() as u32;
                }
            }
            sides.push(side);
        }
        let points = fixed.len();
        let beside = (0u32..)
            .zip(&sides)
            .flat_map(|(e, side)| side.ends.map(|v| (v, e)));
        let sides_at = Lists::new(points, beside.collect());
        let around = (0u32..)
            .zip(&faces)
            .flat_map(|(f, face)| face.iter().map(move |&v| (v, f)));
        let faces_at = Lists::new(points, around.collect());
        let mut net = Self {
            points,
            faces,
            sides,
            sides_of,
            rules: Vec::new(),
            fixed,
            sides_at,
            faces_at,
        };
        net.rules = (0u32..)
            .zip(&net.fixed)
            .map(|(v, &fixed)| net.rule(v, fixed))
            .collect();
        net
    }

    fn rule(&self, v: u32, fixed: bool) -> Rule {
        if fixed {
            return Rule::Corner;
        }
        let mut sharp = self
            .sides_at(v)
            .filter(|(_, side)| side.sharp)
            .map(|(e, side)| (e, side.other(v)));
        match (sharp.next(), sharp.next(), sharp.next()) {
            (None, ..) => Rule::Smooth,
            (Some((e, _)), None, _) => Rule::Dart(e),
            (Some((_, a)), Some((_, b)), None) => Rule::Crease([a, b]),
            _ => Rule::Corner,
        }
    }

    pub(super) fn rule_of(&self, v: u32) -> Rule {
        self.rules.get(v as usize).copied().unwrap_or(Rule::Corner)
    }

    /// The edges at a vertex, each with its index.
    pub(super) fn sides_at(&self, v: u32) -> impl Iterator<Item = (u32, &Side)> {
        let list = self.sides_at.list(v).iter();
        list.filter_map(|&e| Some((e, self.sides.get(e as usize)?)))
    }

    /// The faces at a vertex, each with its index.
    pub(super) fn faces_at(&self, v: u32) -> impl Iterator<Item = (u32, &[u32])> {
        let list = self.faces_at.list(v).iter();
        list.filter_map(|&f| Some((f, self.faces.get(f as usize)?.as_slice())))
    }

    pub(super) fn valence(&self, v: u32) -> usize {
        self.sides_at.list(v).len()
    }

    /// The net refined once and its vertices' rows, from this net's: the old vertices, then one
    /// an edge, then one a face.
    ///
    /// # Errors
    /// `ask`'s.
    pub(super) fn refined(
        &self,
        rows: &Rows,
        controls: usize,
        ask: Ask<'_>,
    ) -> Result<(Self, Rows)> {
        ask()?;
        let mut mixer = Mixer::new(controls);
        let mut centres = Rows::default();
        for face in &self.faces {
            for &v in face {
                mixer.add(rows.row(v as usize), 1.0 / face.len() as f64);
            }
            mixer.finish(&mut centres);
        }
        ask()?;
        let mut out = Rows::default();
        for (v, &rule) in (0u32..).zip(&self.rules) {
            if v as usize % ASK_EVERY == 0 {
                ask()?;
            }
            let own = rows.row(v as usize);
            match rule {
                Rule::Smooth | Rule::Dart(_) => {
                    let n = self.valence(v) as f64;
                    mixer.add(own, (n - 2.0) / n);
                    for (_, side) in self.sides_at(v) {
                        mixer.add(rows.row(side.other(v) as usize), 1.0 / (n * n));
                    }
                    for (f, _) in self.faces_at(v) {
                        mixer.add(centres.row(f as usize), 1.0 / (n * n));
                    }
                }
                Rule::Crease(ends) => {
                    mixer.add(own, 0.75);
                    for end in ends {
                        mixer.add(rows.row(end as usize), 0.125);
                    }
                }
                Rule::Corner => mixer.add(own, 1.0),
            }
            mixer.finish(&mut out);
        }
        for (e, side) in self.sides.iter().enumerate() {
            if e % ASK_EVERY == 0 {
                ask()?;
            }
            let share = if side.sharp { 0.5 } else { 0.25 };
            for v in side.ends {
                mixer.add(rows.row(v as usize), share);
            }
            if !side.sharp {
                for f in side.faces {
                    mixer.add(centres.row(f as usize), share);
                }
            }
            mixer.finish(&mut out);
        }
        for row in centres.iter() {
            out.push(row.iter().copied());
        }
        ask()?;
        Ok((self.stepped(), out))
    }

    /// The faces and rules of the refined net.
    fn stepped(&self) -> Self {
        let edges = self.points;
        let centres = edges + self.sides.len();
        let mut sides_of = self.sides_of.iter();
        let mut faces = Vec::new();
        for (f, face) in self.faces.iter().enumerate() {
            let sides: Vec<u32> = sides_of
                .by_ref()
                .take(face.len())
                .map(|&e| (edges as u32).saturating_add(e))
                .collect();
            let before = sides.last().into_iter().chain(&sides);
            for ((&v, &next), &previous) in face.iter().zip(&sides).zip(before) {
                faces.push(vec![v, next, (centres + f) as u32, previous]);
            }
        }
        let mut fixed = self.fixed.clone();
        fixed.resize(centres + self.faces.len(), false);
        // an edge from an old vertex is half of the edge its other end is the middle of
        let crease = |[a, b]: [u32; 2]| {
            (a as usize) < edges
                && (b as usize)
                    .checked_sub(edges)
                    .and_then(|e| self.sides.get(e))
                    .is_some_and(|side| side.sharp)
        };
        Self::made(fixed, faces, crease)
    }

    /// The rows of the vertices' places on the limit surface, the net refined at least once.
    ///
    /// # Errors
    /// `ask`'s.
    pub(super) fn limits(&self, rows: &Rows, controls: usize, ask: Ask<'_>) -> Result<Rows> {
        let mut mixer = Mixer::new(controls);
        let mut darts = Darts::default();
        let mut out = Rows::default();
        for (v, &rule) in (0u32..).zip(&self.rules) {
            if v as usize % ASK_EVERY == 0 {
                ask()?;
            }
            let mut add = |v: u32, share: f64| mixer.add(rows.row(v as usize), share);
            match rule {
                Rule::Smooth => {
                    let n = self.valence(v) as f64;
                    let whole = n * (n + 5.0);
                    add(v, n / (n + 5.0));
                    for (_, side) in self.sides_at(v) {
                        add(side.other(v), 4.0 / whole);
                    }
                    for (_, face) in self.faces_at(v) {
                        add(across(face, v), 1.0 / whole);
                    }
                }
                Rule::Dart(first) => {
                    let fan = self.fan(v, first);
                    let weights = darts.weights(fan.len());
                    add(v, weights.own);
                    for (&(side, diagonal), &[to_side, to_diagonal]) in fan.iter().zip(&weights.fan)
                    {
                        add(side, to_side);
                        add(diagonal, to_diagonal);
                    }
                }
                Rule::Crease(ends) => {
                    add(v, 2.0 / 3.0);
                    for end in ends {
                        add(end, 1.0 / 6.0);
                    }
                }
                Rule::Corner => add(v, 1.0),
            }
            mixer.finish(&mut out);
        }
        Ok(out)
    }

    /// Around the smooth vertex `v` of quads, from edge `first` on: each edge's other end and the
    /// far corner of the quad after it.
    pub(super) fn fan(&self, v: u32, first: u32) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        let mut next = self.sides.get(first as usize).map(|side| side.other(v));
        for _ in 0..self.valence(v) {
            let Some(from) = next else {
                break;
            };
            // the quad that runs from v to that end: its corner before v is the next end
            let quad = self.faces_at(v).find_map(|(_, face)| {
                let (_, along, far, last) = turned(face, v)?;
                (along == from).then_some((far, last))
            });
            let Some((far, last)) = quad else {
                break;
            };
            out.push((from, far));
            next = Some(last);
        }
        out
    }
}

/// A quad's corners from `v` on.
pub(super) fn turned(face: &[u32], v: u32) -> Option<(u32, u32, u32, u32)> {
    match *face {
        [a, b, c, d] => [(a, b, c, d), (b, c, d, a), (c, d, a, b), (d, a, b, c)]
            .into_iter()
            .find(|q| q.0 == v),
        _ => None,
    }
}

/// The corner of a quad across from `v`.
fn across(face: &[u32], v: u32) -> u32 {
    turned(face, v).map_or(v, |q| q.2)
}

/// The weights of a dart's limit on its own fan, from its crease on: the vertex's, and each edge
/// end's with the far corner's after it.
#[derive(Clone, Debug)]
struct DartWeights {
    own: f64,
    fan: Vec<[f64; 2]>,
}

/// The weights met so far, by valence.
#[derive(Debug, Default)]
struct Darts(BTreeMap<usize, DartWeights>);

impl Darts {
    fn weights(&mut self, valence: usize) -> &DartWeights {
        self.0.entry(valence).or_insert_with(|| dart(valence))
    }
}

/// The left eigenvector to eigenvalue 1 of the step of a dart's fan. A row of weights `w` on the
/// refined fan is `w M` on the fan itself; the limit is what the vertex's own row tends to.
fn dart(valence: usize) -> DartWeights {
    let n = valence as f64;
    let mut held = DartWeights {
        own: 1.0,
        fan: vec![[0.0; 2]; valence],
    };
    for _ in 0..DART_STEPS {
        // the smooth rule: (n-2)/n of itself, 1/n² of each end and centroid, each of which has a
        // quarter of four corners
        let own = held.own;
        let mut next = DartWeights {
            own: own * ((n - 2.0) / n + 0.25 / n),
            fan: vec![[own * 1.5 / (n * n), own * 0.25 / (n * n)]; valence],
        };
        for (i, &[side, diagonal]) in held.fan.iter().enumerate() {
            let before = i.checked_sub(1).unwrap_or(valence.saturating_sub(1));
            let after = if i + 1 == valence { 0 } else { i + 1 };
            let mut add = |at: usize, part: usize, share: f64| {
                if let Some(slot) = next.fan.get_mut(at).and_then(|f| f.get_mut(part)) {
                    *slot += share;
                }
            };
            if i == 0 {
                // the crease's middle
                next.own += side * 0.5;
                add(0, 0, side * 0.5);
            } else {
                next.own += side * 0.375;
                add(i, 0, side * 0.375);
                for (beside, diagonal) in [(before, before), (after, i)] {
                    add(beside, 0, side * 0.0625);
                    add(diagonal, 1, side * 0.0625);
                }
            }
            next.own += diagonal * 0.25;
            add(i, 0, diagonal * 0.25);
            add(after, 0, diagonal * 0.25);
            add(i, 1, diagonal * 0.25);
        }
        held = next;
    }
    held
}

/// A cage refined `levels` times (at least once), with the rows of its vertices and of their
/// places on the limit surface.
#[derive(Clone, Debug)]
pub(super) struct Refined {
    /// The faces, quads all.
    pub(super) net: Net,
    /// The refined control points' rows.
    pub(super) controls: Rows,
    /// The limit points' rows, one a vertex. The cage's own vertices come first.
    pub(super) limits: Rows,
}

impl Refined {
    pub(super) fn new(cage: &Net, levels: usize, ask: Ask<'_>) -> Result<Self> {
        let count = cage.points;
        let (mut net, mut controls) = cage.refined(&Rows::identity(count), count, ask)?;
        for _ in 1..levels {
            (net, controls) = net.refined(&controls, count, ask)?;
        }
        let limits = net.limits(&controls, count, ask)?;
        Ok(Self {
            net,
            controls,
            limits,
        })
    }
}
