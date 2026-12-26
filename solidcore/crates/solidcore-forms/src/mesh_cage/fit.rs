//! Moves a cage's points until its limit surface follows a mesh, and measures how far the two are
//! apart.
//!
//! The limit surface is linear in the control points, so the cage is refined once, with every
//! refined vertex and its place on the limit surface as a row of weights on the cage's points
//! ([`net`]). Then, a round at a time, samples of the surface are drawn to the mesh, its creases
//! and its boundary, and samples of the mesh to the surface ([`targets`], [`patches`]), and the
//! control points move to where the squares of those distances and a small fairness term are
//! least ([`solve`]; Hoppe et al., "Piecewise smooth surface reconstruction", 1994; Marinov and
//! Kobbelt, "Optimization methods for scattered data approximation with subdivision surfaces",
//! 2005). A corner of the cage is on its own limit surface and is pinned to the mesh's corner.
//!
//! The distances returned are measured at samples ([`measure`]), not certified bounds.
//!
//! Upstream: none.

use solidcore_kernel::eval::vec::VecExt;
use solidcore_kernel::{Result, Vec3};

use super::{bad, share, Ask, Deviation, SourceMesh};
use crate::form_limit::ControlCage;

mod calm;
mod measure;
mod net;
mod patches;
mod sheets;
mod solve;
mod targets;
mod unfold;

use net::{at, Net, Refined};
use patches::{evaluate, hinted, Patches};
use solve::{Between, Fairness, Problem};
use targets::{facet_samples, unit, FacetSample, Features, Follows, Pull};

pub(super) use calm::{calmed, cornered};
pub use sheets::{sheets, Sheet};
pub(super) use unfold::unfolded;

/// The most sides the faces of a cage have together: twice what a cage of quads of
/// [`super::MAX_CAGE_FACES`] has.
const MOST_SIDES: usize = 8 * super::MAX_CAGE_FACES;

/// The most quads a cage is refined to a third time for: a small cage's samples are few.
const FINE_QUADS: usize = 40_000;

/// How far a point of the cage may be from the mesh, in diagonals of the mesh.
const FARTHEST: f64 = 10.0;

/// The samples of the mesh drawn to the surface: a face's share, and the least together.
const SAMPLES_A_FACE: f64 = 24.0;
const LEAST_SAMPLES: f64 = 10_000.0;

/// The most rounds.
const MOST_ROUNDS: usize = 16;

/// The fairness term's weight in the first round, and its share in each next one.
const FAIR_FIRST: f64 = 1e-2;
const FAIR_FALL: f64 = 0.25;

/// What a fit is for, and so where it ends.
#[derive(Clone, Copy, Debug)]
pub struct Aim {
    /// The part of the tolerance that is near enough: the rounds end there.
    enough: f64,
    /// How many rounds may pass without the largest distance falling by a hundredth.
    stale: usize,
    /// The least weight of the fairness term.
    fair: f64,
}

impl Aim {
    /// As near to the mesh as the cage can be.
    pub const NEAR: Self = Self {
        enough: 0.3,
        stale: 3,
        fair: 1e-5,
    };
    /// Within the tolerance, and else smooth: small dents and facets of the mesh do not show.
    pub const SMOOTH: Self = Self {
        enough: 0.7,
        stale: 1,
        fair: 1e-3,
    };
}

/// The share of a sample's move along the mesh in what is made small.
const SLIDE: f64 = 0.05;

/// The weight of a crease's samples: that of a strip of the surface this many faces wide.
const CURVE_WIDTH: f64 = 2.0;

/// Below this cosine between the surface's normal and the mesh's a sample's nearest point is on
/// another side of the part, and does not draw it.
const FACING: f64 = -0.2;

/// Steps from the cage's points to those whose limit points they are.
const START_STEPS: usize = 5;

/// Those for a surface through a model's own points: what they leave is not to be seen.
const THROUGH_STEPS: usize = 12;

/// `cage` with its points moved so its limit surface follows `source`, and how far they are apart:
/// at the refined cage's vertices, sides and quads on the limit surface, each to its nearest
/// point of the mesh, and at the mesh's points and the middles of parts of its facets, each to
/// its nearest point of the limit surface. Every distance is that to a point of the other one, so
/// none is reported less than it is at the samples; between them it may be more. Of a mesh with
/// very many points or facets an even part is measured.
///
/// The faces, creases and sharp vertices stay. The cage's points should be near the mesh, on the
/// side of a thin wall they belong to: the first round starts from the surface through them
/// where that is nearer than the cage's own. The rounds end when the largest distance stops
/// falling, or is a third of the `tolerance`; the best round's cage is returned.
///
/// # Errors
/// `InvalidInput` for a cage the subdivision rules do not take ([`ControlCage::links`],
/// [`ControlCage::step`]), of too many faces, with a crease neither smooth nor sharp for good,
/// or with a point far from the mesh; `ask`'s.
pub fn fit(
    source: &SourceMesh,
    mut cage: ControlCage,
    tolerance: f64,
    aim: Aim,
    ask: Ask<'_>,
) -> Result<(ControlCage, Deviation)> {
    ask()?;
    let sides: usize = cage.faces.iter().map(Vec::len).sum();
    if sides > MOST_SIDES {
        return Err(bad("the cage has too many faces"));
    }
    let origin = at(&source.points, 0);
    let far = |p: &Vec3| !(p.dist(origin) <= FARTHEST * source.diagonal);
    if cage.points.iter().any(far) {
        return Err(bad("a point of the cage is far from the mesh"));
    }
    // the rules' own checks of the cage: its fans, its winding and its creases
    cage.step(&cage.links()?)?;
    let net = Net::of(&cage)?;
    let refined = Refined::new(&net, levels(sides), ask)?;
    let work = Work::new(source, &cage, &net, &refined, ask)?;
    cage.points = work.rounds(&cage.points, tolerance, aim, ask)?;
    let deviation = measure::measure(source, &refined, &cage.points, ask)?;
    Ok((cage, deviation))
}

/// `cage` with its points moved so that its limit surface goes through where they were, about, and
/// how far that is from `source`.
///
/// # Errors
/// [`fit`]'s.
pub fn through(
    source: &SourceMesh,
    mut cage: ControlCage,
    ask: Ask<'_>,
) -> Result<(ControlCage, Deviation)> {
    ask()?;
    let sides: usize = cage.faces.iter().map(Vec::len).sum();
    if sides > MOST_SIDES {
        return Err(bad("the cage has too many faces"));
    }
    cage.step(&cage.links()?)?;
    let refined = Refined::new(&Net::of(&cage)?, levels(sides), ask)?;
    cage.points = moved(&refined, &cage.points, THROUGH_STEPS);
    let deviation = measure::measure(source, &refined, &cage.points, ask)?;
    Ok((cage, deviation))
}

/// About the control points whose limit points are at `places`: some `steps` of adding what each
/// limit point is off by. The weights of a limit point on its own control point are the largest,
/// so each step leaves less.
fn moved(refined: &Refined, places: &[Vec3], steps: usize) -> Vec<Vec3> {
    let mut points = places.to_vec();
    for _ in 0..steps {
        let reached: Vec<Vec3> = (0..places.len())
            .map(|v| net::placed(refined.limits.row(v), &points))
            .collect();
        for ((p, &place), at) in points.iter_mut().zip(places).zip(reached) {
            *p += place - at;
        }
    }
    points
}

/// How often a cage whose faces have `sides` sides together is refined.
const fn levels(sides: usize) -> usize {
    if sides * 16 <= FINE_QUADS {
        3
    } else {
        2
    }
}

/// How far the limit surface of `cage`, its points where they are, and `source` are apart, as
/// [`fit`] measures it.
///
/// # Errors
/// [`fit`]'s for a cage the subdivision rules do not take; `ask`'s.
pub(super) fn apart(source: &SourceMesh, cage: &ControlCage, ask: Ask<'_>) -> Result<Deviation> {
    cage.step(&cage.links()?)?;
    let refined = Refined::new(&Net::of(cage)?, 2, ask)?;
    measure::measure(source, &refined, &cage.points, ask)
}

/// What stays the same from round to round.
struct Work<'a> {
    source: &'a SourceMesh,
    refined: &'a Refined,
    features: Features,
    /// What each refined vertex follows.
    follows: Vec<Follows>,
    samples: Vec<FacetSample>,
    fairness: Fairness,
    pins: Vec<Option<Vec3>>,
    pinned: Vec<bool>,
    /// The length of a face's side, about.
    face: f64,
}

/// The pulls on the samples at one place of the control points.
struct Drawn {
    own: Vec<Pull>,
    between: Vec<Between>,
    /// The facet each sample of the surface was nearest to.
    hits: Vec<usize>,
    /// The quad each sample of the mesh was nearest to, and where on it.
    feet: Vec<(u32, [f64; 2])>,
    /// The largest distance of a sample.
    worst: f64,
    /// The mean of their squares.
    mean: f64,
}

/// A sample's pull before it is known which way the cage faces.
struct Met {
    distance: f64,
    /// The cosine between the surface's normal and the mesh's.
    facing: f64,
    share: f64,
}

impl<'a> Work<'a> {
    fn new(
        source: &'a SourceMesh,
        cage: &ControlCage,
        net: &Net,
        refined: &'a Refined,
        ask: Ask<'_>,
    ) -> Result<Self> {
        let features = Features::new(source);
        let follows = features.followed(&refined.net);
        let faces = cage.faces.len() as f64;
        let samples = facet_samples(source, (SAMPLES_A_FACE * faces).max(LEAST_SAMPLES), ask)?;
        let pins = features.pins(source, net, &cage.points);
        Ok(Self {
            source,
            refined,
            follows,
            samples,
            fairness: Fairness::new(net, &cage.points),
            pinned: pins.iter().map(Option::is_some).collect(),
            pins,
            features,
            face: (source.area / faces).sqrt(),
        })
    }

    /// The control points of the best round.
    fn rounds(&self, cage: &[Vec3], tolerance: f64, aim: Aim, ask: Ask<'_>) -> Result<Vec<Vec3>> {
        let own: Vec<Vec3> = cage
            .iter()
            .zip(&self.pins)
            .map(|(&p, pin)| pin.unwrap_or(p))
            .collect();
        let through = moved(self.refined, &own, START_STEPS);
        let (mut points, mut drawn) = (own, None);
        for start in [points.clone(), through] {
            let met = self.draw(&start, drawn.as_ref(), ask)?;
            if drawn
                .as_ref()
                .is_none_or(|held: &Drawn| met.mean < held.mean)
            {
                (points, drawn) = (start, Some(met));
            }
        }
        let Some(mut drawn) = drawn else {
            return Ok(points);
        };
        let mut best = (points.clone(), drawn.worst);
        let mut fair = FAIR_FIRST;
        let mut stale = 0;
        for _ in 0..MOST_ROUNDS {
            if best.1 <= aim.enough * tolerance || stale >= aim.stale {
                break;
            }
            let problem = Problem {
                rows: &self.refined.limits,
                own: &drawn.own,
                between: &drawn.between,
                fairness: &self.fairness,
                fair,
                pinned: &self.pinned,
            };
            let moves = problem.solve(&points, ask)?;
            for (p, by) in points.iter_mut().zip(moves) {
                *p += by;
            }
            if points.iter().any(|p| !p.is_finite()) {
                break;
            }
            drawn = self.draw(&points, Some(&drawn), ask)?;
            stale = if drawn.worst < 0.99 * best.1 {
                0
            } else {
                stale + 1
            };
            if drawn.worst < best.1 {
                best = (points.clone(), drawn.worst);
            }
            fair = f64::max(fair * FAIR_FALL, aim.fair);
        }
        Ok(best.0)
    }

    /// Finds what draws each sample when the control points are at `points`. What drew them
    /// `before` is looked at first, which finds the same sooner.
    fn draw(&self, points: &[Vec3], before: Option<&Drawn>, ask: Ask<'_>) -> Result<Drawn> {
        ask()?;
        let controls = self.refined.controls.places(points);
        let limits = self.refined.limits.places(points);
        let patches = Patches::new(self.refined, &controls, &limits);
        let near = 1e-9 * self.source.diagonal;
        let slide = SLIDE;
        let (areas, normals) = around(&self.refined.net, &limits);
        let whole: f64 = areas.iter().sum();
        let hits = share::blocks(limits.len(), ask, |these| {
            let mut hint = None;
            let hit = |i: usize| {
                let p = at(&limits, i as u32);
                if let Some(&facet) = before.and_then(|b| b.hits.get(i)) {
                    hint = Some(self.source.settle(facet, p).point);
                }
                let hit = hinted(p, hint, |within| self.source.nearest(p, within));
                hint = hit.map(|hit| hit.point).or(hint);
                hit
            };
            these.map(hit).collect()
        })?;
        let feet = share::blocks(self.samples.len(), ask, |these| {
            let mut hint = None;
            let foot = |i: usize| {
                if let Some(&(quad, uv)) = before.and_then(|b| b.feet.get(i)) {
                    hint = patches.flat(quad, uv).or(hint);
                }
                patches.nearest(self.samples.get(i)?.point, &mut hint)
            };
            these.map(foot).collect()
        })?;
        let mut met = Vec::new();
        let mut own = Vec::new();
        let on_mesh = hits;
        let mut hits = Vec::new();
        let mut on_surface = Vec::new();
        for (hit, ((&p, &follows), (&area, &normal))) in on_mesh.into_iter().zip(
            limits
                .iter()
                .zip(&self.follows)
                .zip(areas.iter().zip(&normals)),
        ) {
            let hit = hit.ok_or_else(|| bad("the mesh has no nearest point"))?;
            hits.push(hit.facet);
            let share = area / whole;
            let facet = self.source.normals.get(hit.facet).copied();
            let facet = facet.unwrap_or(Vec3::ZERO);
            own.push(match follows {
                Follows::Surface => Pull::to_surface(p - hit.point, facet, near, share, slide),
                _ => Pull::NONE,
            });
            met.push(Met {
                distance: hit.distance,
                facing: facet.dot(normal),
                share,
            });
        }
        self.draw_curves(&limits, whole, near, &mut own);
        let mut between = Vec::new();
        for (sample, foot) in self.samples.iter().zip(feet) {
            let foot = foot.ok_or_else(|| bad("the limit surface has no nearest point"))?;
            on_surface.push((foot.quad, foot.uv));
            let quad = self.refined.net.faces.get(foot.quad as usize);
            let Some(&[a, b, c, d]) = quad.map(Vec::as_slice) else {
                continue;
            };
            let [u, v] = foot.uv;
            let normal = patches
                .patches()
                .get(foot.quad as usize)
                .map_or(Vec3::ZERO, |patch| {
                    let local = evaluate(patch, u, v);
                    unit(local.du.cross(local.dv))
                });
            between.push(Between {
                samples: [a, b, c, d],
                shares: [(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v],
                pull: Pull::to_surface(
                    foot.point - sample.point,
                    sample.normal,
                    near,
                    sample.share,
                    slide,
                ),
            });
            met.push(Met {
                distance: foot.distance,
                facing: normal.dot(sample.normal),
                share: sample.share,
            });
        }
        // a cage wound against the mesh faces the other way everywhere
        let side: f64 = met.iter().map(|m| m.facing * m.share).sum();
        let side = if side < 0.0 { -1.0 } else { 1.0 };
        let pulls = own.iter_mut().zip(&self.follows).map(|(pull, follows)| {
            // (a crease has a facet of the mesh on each side)
            (pull, *follows == Follows::Surface)
        });
        let pulls = pulls.chain(between.iter_mut().map(|among| (&mut among.pull, true)));
        let mut drawn = Drawn {
            hits,
            feet: on_surface,
            worst: 0.0,
            mean: 0.0,
            own: Vec::new(),
            between: Vec::new(),
        };
        for ((pull, sided), met) in pulls.zip(&met) {
            if sided && met.facing * side < FACING {
                *pull = Pull::NONE;
            }
            drawn.worst = drawn.worst.max(met.distance);
            drawn.mean += 0.5 * met.share * met.distance * met.distance;
        }
        drawn.own = own;
        drawn.between = between;
        Ok(drawn)
    }

    /// The pulls of the samples on creases and boundaries, each weighted by its part of their
    /// length.
    fn draw_curves(&self, limits: &[Vec3], whole: f64, near: f64, own: &mut [Pull]) {
        let net = &self.refined.net;
        let mut hints = [None; 2];
        for (((v, pull), &follows), &p) in (0u32..).zip(own).zip(&self.follows).zip(limits) {
            let hint = match follows {
                Follows::Crease => &mut hints[0],
                Follows::Boundary => &mut hints[1],
                Follows::Surface | Follows::Nothing => continue,
            };
            let length: f64 = net
                .sides_at(v)
                .filter(|(_, side)| side.sharp)
                .map(|(_, side)| 0.5 * (at(limits, side.other(v)) - p).length())
                .sum();
            let weight = CURVE_WIDTH * self.face * length / whole;
            if let Some(found) = self.features.pull(follows, p, [near, weight, SLIDE], hint) {
                *pull = found;
            }
        }
    }
}

/// Each vertex's part of the area of the quads around it, and its normal, the net's vertices at
/// `places`.
fn around(net: &Net, places: &[Vec3]) -> (Vec<f64>, Vec<Vec3>) {
    let mut areas = vec![0.0; places.len()];
    let mut normals = vec![Vec3::ZERO; places.len()];
    for quad in &net.faces {
        let &[a, b, c, d] = quad.as_slice() else {
            continue;
        };
        let across = (at(places, c) - at(places, a)).cross(at(places, d) - at(places, b));
        let area = 0.125 * across.length();
        for v in [a, b, c, d] {
            if let (Some(sum), Some(normal)) =
                (areas.get_mut(v as usize), normals.get_mut(v as usize))
            {
                *sum += area;
                *normal += across;
            }
        }
    }
    (areas, normals.into_iter().map(unit).collect())
}

#[cfg(test)]
#[path = "fit_tests.rs"]
mod tests;
