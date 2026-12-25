//! The feature curves of a mesh: its sharp edges joined into chains that run from corner to
//! corner, or around a loop with no corner.
//!
//! Upstream: none.

use solidcore_kernel::math::det;
use solidcore_kernel::Vec3;

use super::super::source::unit;
use super::super::SourceMesh;
use super::list;

/// A chain of sharp edges.
#[derive(Clone, Debug, Default)]
pub(super) struct Curve {
    /// The source points it runs through, a loop's first again at its end.
    pub(super) points: Vec<usize>,
    /// How far along it each of them is.
    along: Vec<f64>,
    /// How far it has turned up to each of them (radians), each turn half on either side.
    turned: Vec<f64>,
    /// The facets beside each of its edges: the one that runs along it, the one that runs
    /// against it.
    sides: Vec<[Option<usize>; 2]>,
    /// Whether it is a loop with no corner.
    pub(super) closed: bool,
}

/// The feature curves of a mesh.
#[derive(Clone, Debug, Default)]
pub(super) struct Curves {
    /// The curves.
    pub(super) all: Vec<Curve>,
    /// Which curve each source point is inside of, and how far along; corners are on none.
    pub(super) on: Vec<Option<(usize, f64)>>,
    /// The curve of each sharp edge, in the order of the source's sharp edges, and whether the
    /// edge runs along it from its smaller end.
    pub(super) of_edge: Vec<(usize, bool)>,
}

impl Curve {
    /// Its length.
    pub(super) fn length(&self) -> f64 {
        self.along.last().copied().unwrap_or(0.0)
    }

    /// `u` on a loop taken into one round of it, on a chain between its ends.
    pub(super) fn wrapped(&self, u: f64) -> f64 {
        let length = self.length();
        if self.closed && length > 0.0 {
            let u = u.rem_euclid(length);
            if u < length {
                u
            } else {
                0.0
            }
        } else {
            u.min(length).max(0.0)
        }
    }

    /// The edge that `u` lies on and how much of it is before `u`.
    fn edge_at(&self, u: f64) -> (usize, f64) {
        let u = self.wrapped(u);
        let after = self.along.partition_point(|&a| a <= u);
        let last = self.along.len().saturating_sub(2);
        let i = after.saturating_sub(1).min(last);
        let (a, b) = (list::at(&self.along, i), list::at(&self.along, i + 1));
        let t = if b > a { (u - a) / (b - a) } else { 0.0 };
        (i, t.min(1.0))
    }

    /// Its point at `u`.
    pub(super) fn point(&self, source: &SourceMesh, u: f64) -> Vec3 {
        let (i, t) = self.edge_at(u);
        let at = |k: usize| list::at(&source.points, list::at(&self.points, k));
        let (a, b) = (at(i), at(i + 1));
        // (its own points exactly)
        if t <= 0.0 {
            a
        } else if t >= 1.0 {
            b
        } else {
            a + (b - a) * t
        }
    }

    /// Its unit direction at `u`.
    pub(super) fn direction(&self, source: &SourceMesh, u: f64) -> Vec3 {
        let (i, _) = self.edge_at(u);
        let at = |k: usize| list::at(&source.points, list::at(&self.points, k));
        unit(at(i + 1) - at(i))
    }

    /// The facet of `patch` beside it at `u`.
    pub(super) fn facet_at(&self, source: &SourceMesh, u: f64, patch: usize) -> Option<usize> {
        let (i, _) = self.edge_at(u);
        let sides = self.sides.get(i)?;
        sides
            .iter()
            .flatten()
            .copied()
            .find(|&f| source.patches.get(f) == Some(&patch))
    }

    /// The patches on its two sides.
    pub(super) fn patches(&self, source: &SourceMesh) -> [Option<usize>; 2] {
        let sides = self.sides.first().copied().unwrap_or([None; 2]);
        sides.map(|f| f.and_then(|f| source.patches.get(f).copied()))
    }

    /// How far it turns from its start to `u`, over a whole number of rounds of a loop too.
    fn turned_to(&self, u: f64) -> f64 {
        let length = self.length();
        let whole = self.turned.last().copied().unwrap_or(0.0);
        let rounds = if self.closed && length > 0.0 {
            (u / length).floor()
        } else {
            0.0
        };
        let (i, t) = self.edge_at(u);
        let (a, b) = (list::at(&self.turned, i), list::at(&self.turned, i + 1));
        rounds * whole + a + (b - a) * t
    }

    /// How far it turns within `reach` of `u`, both ways together.
    pub(super) fn turning(&self, u: f64, reach: f64) -> f64 {
        let (from, to) = if self.closed {
            (u - reach, u + reach)
        } else {
            ((u - reach).max(0.0), (u + reach).min(self.length()))
        };
        self.turned_to(to) - self.turned_to(from)
    }
}

impl Curves {
    /// The feature curves of `source`.
    pub(super) fn of(source: &SourceMesh) -> Self {
        let sharp: Vec<_> = source.edges.iter().filter(|e| e.sharp).collect();
        // the sharp edges at each end, ordered by it
        let mut ends: Vec<(usize, usize)> = Vec::new();
        for (i, edge) in sharp.iter().enumerate() {
            ends.extend(edge.ends.iter().map(|&p| (p, i)));
        }
        ends.sort_unstable();
        let at_point = |p: usize| {
            let from = ends.partition_point(|&(q, _)| q < p);
            ends.iter()
                .skip(from)
                .take_while(move |&&(q, _)| q == p)
                .map(|&(_, e)| e)
        };
        let corner = |p: usize| list::at(&source.corners, p);
        let mut curves = Self {
            all: Vec::new(),
            on: vec![None; source.points.len()],
            of_edge: vec![(usize::MAX, true); sharp.len()],
        };
        // Chains from the corners first; what is left is loops without one.
        let from_corners = ends.iter().filter(|&&(p, _)| corner(p)).copied();
        let from_loops = ends.iter().filter(|&&(p, _)| !corner(p)).copied();
        for (start, first) in from_corners.chain(from_loops) {
            let id = curves.all.len();
            let mut curve = Curve {
                points: vec![start],
                along: vec![0.0],
                ..Curve::default()
            };
            let (mut here, mut edge) = (start, first);
            // (every round takes an edge no curve has yet)
            while let (Some(of), Some(taken)) = (sharp.get(edge), curves.of_edge.get_mut(edge)) {
                if taken.0 != usize::MAX {
                    break;
                }
                let [a, b] = of.ends;
                let along = here == a;
                *taken = (id, along);
                let there = if along { b } else { a };
                let step = list::at(&source.points, there) - list::at(&source.points, here);
                curve.along.push(curve.length() + step.length());
                curve.points.push(there);
                let [f, g] = of.facets;
                curve.sides.push(if along { [f, g] } else { [g, f] });
                here = there;
                if corner(here) || here == start {
                    break;
                }
                let Some(next) = at_point(here).find(|&e| e != edge) else {
                    break;
                };
                edge = next;
            }
            if curve.sides.is_empty() {
                continue;
            }
            curve.closed = here == start && !corner(start);
            curve.measure_turns(source);
            for (&p, &u) in curve.points.iter().zip(&curve.along) {
                if !corner(p) {
                    if let Some(slot) = curves.on.get_mut(p) {
                        // (a loop's first point again at its end keeps its place at the start)
                        slot.get_or_insert((id, u));
                    }
                }
            }
            curves.all.push(curve);
        }
        curves
    }
}

impl Curve {
    /// Fills in how far it has turned up to each of its points.
    fn measure_turns(&mut self, source: &SourceMesh) {
        let at = |k: usize| list::at(&source.points, list::at(&self.points, k));
        let edges = self.points.len().saturating_sub(1);
        let ways: Vec<Vec3> = (0..edges).map(|i| unit(at(i + 1) - at(i))).collect();
        let turn = |i: usize, j: usize| {
            let (a, b) = (list::at(&ways, i), list::at(&ways, j));
            det::atan2(a.cross(b).length(), a.dot(b))
        };
        // the turn at each point; none at the ends of an open chain
        let mut turns = vec![0.0; self.points.len()];
        for (i, slot) in turns.iter_mut().enumerate() {
            if i > 0 && i < edges {
                *slot = turn(i - 1, i);
            } else if self.closed && edges > 0 {
                *slot = turn(edges - 1, 0);
            }
        }
        let mut sum = 0.0;
        self.turned = vec![0.0];
        for (a, b) in turns.iter().zip(turns.iter().skip(1)) {
            sum += 0.5 * (a + b);
            self.turned.push(sum);
        }
    }
}
