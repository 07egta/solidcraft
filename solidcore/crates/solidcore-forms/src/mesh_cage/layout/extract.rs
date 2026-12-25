//! Joins the points of a net that share a corner of the grid laid over it, so what is left has
//! a point at each corner of the grid and edges along its lines and across its squares.
//!
//! Only edges are joined, and only where [`super::tri::Tri::can_collapse`] allows it, so the
//! net stays the surface it was whatever the grid is like. Where the grid does not fit
//! together, uneven triangles are left; they are evened out after.
//!
//! Upstream: none.

use solidcore_kernel::Result;

use super::super::Ask;
use super::field::Field;
use super::list::{at, put};
use super::net::{Net, Place};
use super::spacing::Spacing;
use super::tri::NONE;

/// The most rounds of joining.
const ROUNDS: usize = 24;

/// The net with its points joined, and what each stands for.
struct Joining<'n, 'a> {
    net: &'n mut Net<'a>,
    field: Field,
    /// The number of the nearest point of its curve for each point on one.
    numbers: Vec<usize>,
    /// How many points each has taken in, itself among them.
    weights: Vec<f64>,
    spacings: &'n [Spacing],
}

impl Joining<'_, '_> {
    /// How far apart the corners of the grid at the ends of side `h` are, over the size of a
    /// square, or `None` where they are not one.
    fn apart(&self, h: usize) -> Option<f64> {
        let tri = &self.net.tri;
        let (a, b) = (tri.from(h), tri.to(h));
        if let Some((curve, along)) = tri.rail(h) {
            let count = self.spacings.get(curve).map_or(1, |s| s.count);
            let number = |p: usize, start: bool| match self.net.place(p) {
                Place::Curve(..) => at(&self.numbers, p),
                _ if start => 0,
                _ => count,
            };
            return (number(a, along) == number(b, !along)).then_some(0.0);
        }
        let free = |p: usize| matches!(self.net.place(p), Place::Facet(_));
        let frame = if free(a) {
            a
        } else if free(b) {
            b
        } else {
            return None;
        };
        let spot = |p: usize| at(&self.field.spots, p);
        let apart = spot(b) - spot(a);
        let size = 0.5 * (at(&self.net.sizes, a) + at(&self.net.sizes, b));
        let far = apart.length() / size;
        let along = apart.dot(at(&self.field.ways, frame)).abs() / size;
        // within half a square both ways
        let across = (far * far - along * along).max(0.0).sqrt();
        (along < 0.5 && across < 0.5).then_some(far)
    }

    /// Joins the ends of every side whose ends share a corner of the grid. How many were joined
    /// is returned.
    fn round(&mut self, rings: &mut [Vec<usize>; 2]) -> usize {
        let sides = 0..self.net.tri.sides();
        let mut near: Vec<(f64, usize)> = sides
            .filter(|&h| self.net.tri.stands(h))
            .filter_map(|h| Some((self.apart(h)?, h)))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut joined = 0;
        for (_, h) in near {
            if !self.net.tri.alive(h) || self.apart(h).is_none() {
                continue;
            }
            let t = self.net.tri.twin(h);
            let weight = |h: usize| at(&self.weights, self.net.tri.from(h));
            // the lighter end moves, where both may
            let ways = if t != NONE && weight(t) < weight(h) {
                [t, h]
            } else {
                [h, t]
            };
            for way in ways {
                if way != NONE && self.net.free_along(way) && self.net.tri.can_collapse(way, rings)
                {
                    self.join(way);
                    joined += 1;
                    break;
                }
            }
        }
        joined
    }

    /// Moves the start of `h` onto its end, whose corner of the grid becomes the mean of both.
    fn join(&mut self, h: usize) {
        let (a, b) = (self.net.tri.from(h), self.net.tri.to(h));
        let (light, heavy) = (at(&self.weights, a), at(&self.weights, b));
        if matches!(self.net.place(b), Place::Facet(_)) {
            let spot = |p: usize| at(&self.field.spots, p);
            let mean = (spot(a) * light + spot(b) * heavy) * (1.0 / (light + heavy));
            put(&mut self.field.spots, b, mean);
        }
        put(&mut self.weights, b, light + heavy);
        self.net.tri.collapse(h);
    }

    /// Moves each point to its corner of the grid. Of points on a curve that share one, the
    /// nearest takes it and the others stay.
    fn place(&mut self) {
        let mut taken: Vec<(usize, usize, f64, usize)> = Vec::new();
        for p in 0..self.net.points.len() {
            if self.net.tri.fan(p).next().is_none() {
                continue;
            }
            match self.net.place(p) {
                Place::Corner(_) => {}
                Place::Curve(id, _) => {
                    let far = (self.net.point(p) - at(&self.field.spots, p)).length_squared();
                    taken.push((id, at(&self.numbers, p), far, p));
                }
                Place::Facet(facet) => {
                    let near = self.net.source.settle(facet, at(&self.field.spots, p));
                    put(&mut self.net.points, p, near.point);
                    put(&mut self.net.places, p, Place::Facet(near.facet));
                }
            }
        }
        taken.sort_by(|a, b| {
            let order = (a.0, a.1).cmp(&(b.0, b.1));
            order.then(a.2.total_cmp(&b.2)).then(a.3.cmp(&b.3))
        });
        taken.dedup_by_key(|&mut (id, number, ..)| (id, number));
        for (id, number, _, p) in taken {
            let (Some(curve), Some(spacing)) = (self.net.curves.all.get(id), self.spacings.get(id))
            else {
                continue;
            };
            // (a chain's end is its corner's)
            if !curve.closed && (number == 0 || number >= spacing.count) {
                continue;
            }
            if let Place::Curve(_, u) = self.net.place(p) {
                let (_, u, point) = spacing.pin(self.net.source, curve, u);
                put(&mut self.net.points, p, point);
                put(&mut self.net.places, p, Place::Curve(id, u));
            }
        }
    }
}

/// Joins the points of `net` that share a corner of the grid of `field`, whose squares are as
/// large as the net's sizes say, and moves each to its corner.
///
/// # Errors
/// `ask`'s.
pub(super) fn onto_grid(
    net: &mut Net<'_>,
    field: Field,
    spacings: &[Spacing],
    ask: Ask<'_>,
) -> Result<()> {
    let numbers = (0..net.points.len())
        .map(|p| match net.place(p) {
            Place::Curve(id, u) => match (net.curves.all.get(id), spacings.get(id)) {
                (Some(curve), Some(spacing)) => spacing.nearest(curve, u).0,
                _ => 0,
            },
            _ => 0,
        })
        .collect();
    net.ways.clone_from(&field.ways);
    let mut joining = Joining {
        weights: vec![1.0; net.points.len()],
        net,
        field,
        numbers,
        spacings,
    };
    let mut rings = [Vec::new(), Vec::new()];
    for _ in 0..ROUNDS {
        ask()?;
        if joining.round(&mut rings) == 0 {
            break;
        }
    }
    joining.place();
    net.compact();
    Ok(())
}
