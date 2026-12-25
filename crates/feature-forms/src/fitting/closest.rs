//! The patches of a cage made from a mesh: fitted as close as the sampling budget reaches, never
//! refused for the distance. [`Cage::fit_patches`] keeps every root's samples of the refined cage
//! at once and refuses a cage too fine for that; here a regular root is its exact patch, and only
//! the others are sampled, a few at a time on the part of the cage around them.
use super::*;

/// The most samples of the limit surface held at once, over the roots that are not regular.
const MAX_SAMPLES: usize = 4_000_000;

/// About the most faces a part of the cage is refined to.
const PART_FACES: usize = 100_000;

/// The finest sampling level fitted. A fit is checked on the level after it.
const FINEST: usize = 6;

/// A root and the corners of a face descended from it, in the root's sample grid.
type Tag = (usize, [[usize; 2]; 4]);

impl Cage {
    /// One bicubic tensor patch for each quad root, sewable along their common edges, as
    /// [`Self::fit_patches`] fits them. Where the samples it may take do not reach `tolerance`, the
    /// closest fit found is given: [`Fit::sampled_deviation`] says how far it is. `stop` is asked
    /// between the parts of the work.
    ///
    /// # Errors
    /// A tolerance out of range, a cage that is not a surface or is past the editable budget, and
    /// work stopped.
    pub fn fit_patches_closest(&self, tolerance: f64, stop: &dyn Fn() -> bool) -> Result<Fit> {
        if !tolerance.is_finite() || !(1e-6..=1.0).contains(&tolerance) {
            return Err(bad("CAD fit tolerance must be 0.000001..1 mm"));
        }
        self.validate()?;
        if self.faces.iter().any(|f| f.len() != 4) {
            return self.fit_quadrangulated(|quads| quads.closest_roots(tolerance, stop));
        }
        self.closest_roots(tolerance, stop)
    }

    /// [`Self::fit_patches_closest`] of a cage of quads.
    fn closest_roots(&self, tolerance: f64, stop: &dyn Fn() -> bool) -> Result<Fit> {
        let exact = regular::patches(self)?;
        let order = self.beside_each_other(&exact);
        let mut best: Option<Fit> = None;
        for level in 2..=FINEST {
            let fine = 1_usize << (level + 1);
            if order.is_empty() || best.is_some() && order.len().saturating_mul((fine + 1) * (fine + 1)) > MAX_SAMPLES {
                break;
            }
            let part = (PART_FACES >> (2 * (level + 1))).max(1);
            let mut reference = Vec::with_capacity(order.len());
            for roots in order.chunks(part) {
                if stop() {
                    return Err(stopped());
                }
                reference.extend(self.part_grids(roots, level + 1)?);
            }
            // The coarser grid's samples are every other one of the finer grid's.
            let grids = reference.iter().map(|grid| every_other(grid, fine + 1)).collect::<Result<Vec<_>>>()?;
            let fit = root_grid::closest(&grids, &reference, level, tolerance, stop)?;
            if best.as_ref().is_none_or(|held| fit.sampled_deviation < held.sampled_deviation) {
                best = Some(fit);
            }
            if best.as_ref().is_some_and(|held| held.sampled_deviation <= tolerance) {
                break;
            }
        }
        let (sampled_deviation, subdivision_level, fitted) =
            best.map_or((0.0, 0, Vec::new()), |fit| (fit.sampled_deviation, fit.subdivision_level, fit.patches));
        let mut fitted: BTreeMap<usize, NurbsSurface> = order.into_iter().zip(fitted).collect();
        let patches = exact
            .into_iter()
            .enumerate()
            .map(|(root, patch)| patch.or_else(|| fitted.remove(&root)).ok_or_else(|| bad("missing patch of a cage face")))
            .collect::<Result<Vec<_>>>()?;
        Ok(Fit {
            root_basis: None,
            patch_roots: (0..patches.len()).collect(),
            charts: (0..patches.len()).map(PatchChart::whole).collect(),
            patches,
            sampled_deviation,
            subdivision_level,
        })
    }

    /// The faces with no exact patch, each after one it shares a corner with where there is one,
    /// so that a run of them is a compact part of the cage.
    fn beside_each_other(&self, exact: &[Option<NurbsSurface>]) -> Vec<usize> {
        let mut at: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut left: BTreeSet<usize> = exact.iter().enumerate().filter(|(_, patch)| patch.is_none()).map(|(root, _)| root).collect();
        for &root in &left {
            for &v in self.faces.get(root).into_iter().flatten() {
                at.entry(v).or_default().push(root);
            }
        }
        let mut order = Vec::with_capacity(left.len());
        while let Some(first) = left.pop_first() {
            let mut next = order.len();
            order.push(first);
            while let Some(&root) = order.get(next) {
                next += 1;
                let touching = self.faces.get(root).into_iter().flatten().filter_map(|v| at.get(v)).flatten();
                order.extend(touching.copied().filter(|other| left.remove(other)));
            }
        }
        order
    }

    /// The limit points over each of `roots` on a grid of `2^steps` intervals each way.
    ///
    /// Only the faces around the roots are refined. A step keeps the whole star of every corner a
    /// target face has: an old corner's from its own star, an edge point's from the two faces
    /// beside the edge and a face point's from the face. So the samples are those of the whole
    /// cage, whatever the rules do at the border the crop leaves.
    fn part_grids(&self, roots: &[usize], steps: usize) -> Result<Vec<Vec<Vec3>>> {
        let span = 1_usize << steps;
        let width = span + 1;
        let slots: BTreeMap<usize, usize> = roots.iter().enumerate().map(|(slot, &root)| (root, slot)).collect();
        let whole = [[0, 0], [span, 0], [span, span], [0, span]];
        let tags: Vec<Option<Tag>> = (0..self.faces.len()).map(|f| slots.get(&f).map(|&slot| (slot, whole))).collect();
        let (mut part, mut tags) = self.around(&tags)?;
        for _ in 0..steps {
            let children: Vec<Option<Tag>> = tags
                .iter()
                .flat_map(|tag| match tag {
                    Some((slot, uv)) => quarters(*uv).map(|uv| Some((*slot, uv))),
                    None => [None; 4],
                })
                .collect();
            (part, tags) = part.step()?.around(&children)?;
        }
        let limit = part.limit_vertices()?;
        let mut grids = vec![vec![None; width * width]; roots.len()];
        for (face, tag) in part.faces.iter().zip(&tags) {
            let Some((slot, uv)) = tag else { continue };
            let grid = grids.get_mut(*slot).ok_or_else(|| bad("invalid root patch"))?;
            for (&vertex, &[u, v]) in face.iter().zip(uv) {
                let sample = grid.get_mut(u * width + v).ok_or_else(|| bad("patch parameter outside its grid"))?;
                *sample = Some(*limit.get(vertex).ok_or_else(|| bad("invalid limit vertex"))?);
            }
        }
        grids.into_iter().map(|g| g.into_iter().map(|p| p.ok_or_else(|| bad("incomplete patch sample grid"))).collect()).collect()
    }

    /// The faces that touch a tagged one, with their tags. A point where the kept faces meet as
    /// more than one fan is made one point for each fan: it is no corner of a tagged face, whose
    /// star is kept whole.
    fn around(&self, tags: &[Option<Tag>]) -> Result<(Self, Vec<Option<Tag>>)> {
        let targets = || self.faces.iter().zip(tags).filter(|(_, tag)| tag.is_some());
        let corners: BTreeSet<usize> = targets().flat_map(|(face, _)| face.iter().copied()).collect();
        let kept = || self.faces.iter().zip(tags).filter(|(face, _)| face.iter().any(|v| corners.contains(v)));
        let mut faces: Vec<Vec<usize>> = kept().map(|(face, _)| face.clone()).collect();
        let mut incident: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (f, face) in faces.iter().enumerate() {
            for &v in face {
                incident.entry(v).or_default().push(f);
            }
        }
        let mut points = Vec::with_capacity(incident.len());
        // Each new point's index in this cage.
        let mut source = Vec::with_capacity(incident.len());
        for (&v, around) in &incident {
            let point = self.point(v)?;
            for fan in fans(&faces, v, around) {
                for f in fan {
                    // New indices count from the end of the old ones, so the two never mix.
                    let corner = faces.get_mut(f).and_then(|face| face.iter_mut().find(|i| **i == v)).ok_or_else(|| bad("invalid vertex fan"))?;
                    *corner = self.points.len() + points.len();
                }
                points.push(point);
                source.push(v);
            }
        }
        for corner in faces.iter_mut().flatten() {
            *corner -= self.points.len();
        }
        let sharp_edges: BTreeMap<_, _> = self.edge_creases.iter().map(|c| (super::super::key(c.edge[0], c.edge[1]), c.sharpness)).collect();
        let sharp_points: BTreeMap<_, _> = self.vertex_creases.iter().map(|c| (c.vertex, c.sharpness)).collect();
        let edges: BTreeSet<_> = faces.iter().flat_map(|f| sides(f)).map(|[a, b]| super::super::key(a, b)).collect();
        let edge_creases = edges
            .into_iter()
            .filter_map(|(a, b)| {
                let sharpness = *sharp_edges.get(&super::super::key(*source.get(a)?, *source.get(b)?))?;
                Some(super::super::EdgeCrease { edge: [a, b], sharpness })
            })
            .collect();
        let vertex_creases = source
            .iter()
            .enumerate()
            .filter_map(|(vertex, v)| sharp_points.get(v).map(|&sharpness| super::super::VertexCrease { vertex, sharpness }))
            .collect();
        Ok((Self { points, faces, edge_creases, vertex_creases }, kept().map(|(_, tag)| *tag).collect()))
    }
}

/// The error of a fit that was asked to stop.
pub(super) fn stopped() -> super::super::SubdivisionError {
    bad("the patch fit was cancelled")
}

/// The directed sides of a face.
fn sides(face: &[usize]) -> impl Iterator<Item = [usize; 2]> + '_ {
    face.iter().zip(face.iter().cycle().skip(1)).take(face.len()).map(|(&a, &b)| [a, b])
}

/// The faces `around` point `v`, grouped into those joined by edges at it.
fn fans(faces: &[Vec<usize>], v: usize, around: &[usize]) -> Vec<Vec<usize>> {
    let mut groups: Vec<(BTreeSet<usize>, Vec<usize>)> = Vec::new();
    for &f in around {
        let mut ends: BTreeSet<usize> =
            faces.get(f).into_iter().flat_map(|face| sides(face)).filter(|side| side.contains(&v)).flatten().filter(|&end| end != v).collect();
        let mut fan = Vec::new();
        groups.retain_mut(|(others, joined)| {
            let apart = others.is_disjoint(&ends);
            if !apart {
                ends.append(others);
                fan.append(joined);
            }
            apart
        });
        fan.push(f);
        groups.push((ends, fan));
    }
    groups.into_iter().map(|(_, fan)| fan).collect()
}

/// The corners in the root's grid of the four children a step makes of a face, in its order.
fn quarters(uv: [[usize; 2]; 4]) -> [[[usize; 2]; 4]; 4] {
    let [a, b, c, d] = uv;
    let middle = |p: [usize; 2], q: [usize; 2]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
    let centre = middle(a, c);
    let child = |corner, next, previous| [corner, middle(corner, next), centre, middle(corner, previous)];
    [child(a, b, d), child(b, c, a), child(c, d, b), child(d, a, c)]
}

/// Every other sample of a square grid `width` wide, along both sides.
fn every_other(grid: &[Vec3], width: usize) -> Result<Vec<Vec3>> {
    let half = width / 2 + 1;
    (0..half * half).map(|k| grid.get(2 * (k / half) * width + 2 * (k % half)).copied().ok_or_else(|| bad("invalid root sample grid"))).collect()
}

#[cfg(test)]
mod tests {
    use super::super::super::{Cage, EdgeCrease};
    use super::*;

    /// A square sheet of `n` by `n` faces, not flat, with an edge crease inside it.
    fn sheet(n: usize) -> Cage {
        let height = |i: usize, j: usize| ((i * 7 + j * 5) % 4) as f64;
        let points = (0..=n).flat_map(|i| (0..=n).map(move |j| Vec3::new(i as f64 * 10.0, j as f64 * 10.0, height(i, j)))).collect();
        let at = |i: usize, j: usize| i * (n + 1) + j;
        let faces = (0..n).flat_map(|i| (0..n).map(move |j| vec![at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)])).collect();
        let edge_creases =
            vec![EdgeCrease { edge: [at(2, 2), at(2, 3)], sharpness: 10.0 }, EdgeCrease { edge: [at(2, 2), at(2, 1)], sharpness: 2.5 }];
        Cage { points, faces, edge_creases, vertex_creases: Vec::new() }
    }

    /// The part of a cage around some of its faces gives the samples of the whole cage there, also
    /// where the kept faces meet only at a point.
    #[test]
    fn a_part_of_the_cage_gives_the_whole_cages_samples() {
        let ridged = super::super::super::primitive("box", 40.0, 2).unwrap().extrude_faces(&[0], Vec3::Z * 8.0).unwrap();
        // Faces (1, 1) and (4, 4) of the sheet: the faces around them share the point (3, 3) alone.
        for (cage, roots) in [(sheet(6), vec![7, 28]), (ridged.clone(), vec![3]), (ridged, vec![0, 5, 9])] {
            let whole = cage.patch_grids(3).unwrap();
            for (&root, grid) in roots.iter().zip(cage.part_grids(&roots, 3).unwrap()) {
                assert_eq!(grid.len(), 81);
                assert!(grid.iter().zip(&whole[root]).all(|(a, b)| a.dist(*b) < 1e-12), "face {root}");
            }
        }
    }

    /// Within reach the fit is within the tolerance, as [`Cage::fit_patches`]'s is; past it, it is
    /// given with the distance it has, where that one refuses.
    #[test]
    fn a_tolerance_out_of_reach_gives_the_closest_fit() {
        let cube = super::super::super::primitive("box", 40.0, 1).unwrap();
        let near = cube.fit_patches_closest(0.02, &|| false).unwrap();
        assert!(near.patches.len() == 6 && near.sampled_deviation <= 0.02);
        assert!(cube.fit_patches(1e-6).is_err());
        let closest = cube.fit_patches_closest(1e-6, &|| false).unwrap();
        assert_eq!(closest.patches.len(), 6);
        assert!(closest.sampled_deviation > 1e-6 && closest.sampled_deviation < near.sampled_deviation, "{}", closest.sampled_deviation);
        // The distance is the one from the limit surface, at the samples of the finer grid.
        let grids = cube.patch_grids(5).unwrap();
        let far = closest.patches.iter().zip(&grids).flat_map(|(patch, grid)| {
            grid.iter().enumerate().map(|(k, p)| patch.eval((k / 33) as f64 / 32.0, (k % 33) as f64 / 32.0).unwrap().dist(*p))
        });
        assert!(far.fold(0.0, f64::max) <= closest.sampled_deviation + 1e-12);
    }

    /// A cage of more faces than the whole-cage fit may sample, half of them beside a crease.
    #[test]
    fn a_cage_past_the_whole_cage_budget_is_fitted() {
        let n = 45;
        let mut cage = sheet(n);
        cage.edge_creases = (0..n)
            .flat_map(|i| (1..n).step_by(4).map(move |j| [i * (n + 1) + j, (i + 1) * (n + 1) + j]))
            .map(|edge| EdgeCrease { edge, sharpness: 10.0 })
            .collect();
        let fit = cage.fit_patches_closest(0.05, &|| false).unwrap();
        assert_eq!(fit.patches.len(), n * n);
        assert!(fit.sampled_deviation <= 0.05, "{}", fit.sampled_deviation);
    }

    #[test]
    fn a_fit_stops_when_asked() {
        let cube = super::super::super::primitive("box", 40.0, 1).unwrap();
        let asked = std::cell::Cell::new(0);
        let stop = || asked.replace(asked.get() + 1) == 2;
        assert!(cube.fit_patches_closest(1e-6, &stop).unwrap_err().to_string().contains("cancelled"));
        assert_eq!(asked.get(), 3);
    }
}
