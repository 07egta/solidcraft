//! How far a limit surface and a mesh are apart, at samples of both.

use solidcore_kernel::{Result, Vec3};

use super::super::{bad, share, Ask, Deviation, SourceMesh};
use super::net::Refined;
use super::patches::{evaluate, hinted, Patches};
use super::targets::{facet_samples, point_samples};

/// About how many samples of the mesh are taken inside its facets, and the most of its points.
const FACET_SAMPLES: f64 = 40_000.0;
const POINT_SAMPLES: f64 = 100_000.0;

/// The squares of distances, and the largest.
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    worst: f64,
    squares: f64,
    count: f64,
}

impl Tally {
    fn add(&mut self, distance: f64) {
        self.worst = self.worst.max(distance);
        self.squares += distance * distance;
        self.count += 1.0;
    }

    fn mean(&self) -> f64 {
        self.squares / self.count.max(1.0)
    }
}

/// How far the limit surface of the cage `refined` was made from, its points at `points`, and
/// `source` are apart. The samples of the surface are the refined cage's vertices, a point on
/// each of its sides and one on each of its quads: four times those a fit draws to the mesh.
/// Those of the mesh are its points and the middles of its facets, a large facet in as many
/// parts as its area is worth. The root mean square is that of the two ways' mean squares.
///
/// # Errors
/// `ask`'s.
pub(super) fn measure(
    source: &SourceMesh,
    refined: &Refined,
    points: &[Vec3],
    ask: Ask<'_>,
) -> Result<Deviation> {
    ask()?;
    let limits = refined.limits.places(points);
    let patches = Patches::new(refined, &refined.controls.places(points), &limits);
    let mut out = Tally::default();
    let vertices = limits.iter().copied().map(Some);
    let all: Vec<Option<Vec3>> = vertices.chain(inside(refined, &patches)).collect();
    let hits = share::blocks(all.len(), ask, |these| {
        let mut hint = None;
        let hit = |p: &Option<Vec3>| {
            let p = (*p)?;
            let hit = hinted(p, hint, |within| source.nearest(p, within))?;
            hint = Some(hit.point);
            Some(hit.distance)
        };
        all.get(these).unwrap_or(&[]).iter().map(hit).collect()
    })?;
    for hit in hits {
        out.add(hit.ok_or_else(|| bad("the mesh has no nearest point"))?);
    }
    let mut back = Tally::default();
    let facets = facet_samples(source, FACET_SAMPLES, ask)?;
    let all = point_samples(source, POINT_SAMPLES).chain(facets.iter().map(|s| s.point));
    let all: Vec<Vec3> = all.collect();
    let feet = share::blocks(all.len(), ask, |these| {
        let mut hint = None;
        let foot = |&p: &Vec3| Some(patches.nearest(p, &mut hint)?.distance);
        all.get(these).unwrap_or(&[]).iter().map(foot).collect()
    })?;
    for foot in feet {
        back.add(foot.ok_or_else(|| bad("the limit surface has no nearest point"))?);
    }
    Ok(Deviation {
        mesh_to_surface: back.worst,
        surface_to_mesh: out.worst,
        rms: (0.5 * (out.mean() + back.mean())).sqrt(),
    })
}

/// A point in the middle of each of the refined cage's sides and of each of its quads.
fn inside<'a>(
    refined: &'a Refined,
    patches: &'a Patches<'_>,
) -> impl Iterator<Item = Option<Vec3>> + 'a {
    let net = &refined.net;
    let sides = net.sides.iter().map(|side| {
        let [f, _] = side.faces;
        let quad = net.faces.get(f as usize)?;
        let ends = quad
            .iter()
            .copied()
            .zip(quad.iter().copied().cycle().skip(1));
        let middles = [[0.5, 0.0], [1.0, 0.5], [0.5, 1.0], [0.0, 0.5]];
        let (_, [u, v]) = ends
            .zip(middles)
            .find(|&((a, b), _)| side.ends == [a.min(b), a.max(b)])?;
        Some(evaluate(patches.patches().get(f as usize)?, u, v).point)
    });
    let quads = patches.patches().iter();
    sides.chain(quads.map(|patch| Some(evaluate(patch, 0.5, 0.5).point)))
}
