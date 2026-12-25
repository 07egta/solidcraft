//! Common symmetric parameters keep reversed neighboring boundary curves identical.
use super::*;

impl Cage {
    /// One fitted tensor surface per quad source face. Validation uses the next
    /// subdivision grid, including samples between interpolation parameters.
    pub fn fit_root_patches(&self, tolerance: f64) -> Result<Fit> {
        self.fit_root_patches_at(tolerance, 2)
    }
    /// Keep at least the requested sampling level for derivative-sensitive fitting.
    pub fn fit_root_patches_at(&self, tolerance: f64, minimum_level: usize) -> Result<Fit> {
        self.fit_root_patches_with(tolerance, minimum_level, StarFit::Independent)
    }
    pub(super) fn fit_root_patches_with(&self, tolerance: f64, minimum_level: usize, stars: StarFit) -> Result<Fit> {
        if !tolerance.is_finite() || !(1e-6..=1.0).contains(&tolerance) {
            return Err(bad("CAD fit tolerance must be 0.000001..1 mm"));
        }
        if self.faces.iter().any(|f| f.len() != 4) {
            return Err(bad("root surface fitting requires quads"));
        }
        if !(2..=6).contains(&minimum_level) {
            return Err(bad("root fitting requires a sampling level in 2..6"));
        }
        let mut last = f64::INFINITY;
        let exact = super::regular::patches(self)?;
        let rings = if stars == StarFit::SharedTangentPlane { self.star_rings()? } else { Vec::new() };
        let start = if rings.is_empty() { minimum_level } else { minimum_level.max(STAR_LEVEL) };
        let mut over_budget = None;
        for level in (start..=6).chain((minimum_level..start).rev()) {
            // A coarser level than the stars' only where the sampling budget allows no finer one.
            if level < start && over_budget.is_none() {
                break;
            }
            let fitted = self
                .patch_grids(level)
                .and_then(|grids| fit(&grids, &self.patch_grids(level + 1)?, level, tolerance, &mut last, Some(&exact), &rings));
            match fitted {
                Ok(Some(fit)) => return Ok(fit),
                Ok(None) => {}
                Err(error) if rings.is_empty() => return Err(error),
                Err(error) => over_budget = over_budget.or(Some(error)),
            }
        }
        Err(over_budget.unwrap_or_else(|| bad(&format!("root surface sampled deviation {last:.6} mm exceeds {tolerance:.6} mm"))))
    }
}

/// The sampling level of roots at a star point, at least. Inside the first station interval their
/// seams kink by up to 0.25° at level 4 and 0.11° at level 5 (the unedited Box): the kernel offsets
/// a seam within 0.5° as one edge of both faces.
const STAR_LEVEL: usize = 5;

/// The first fit of `grids` within `tolerance`, or `None`; `last` is the last one's distance.
pub(crate) fn fit(
    grids: &[Vec<Vec3>],
    fine: &[Vec<Vec3>],
    level: usize,
    tolerance: f64,
    last: &mut f64,
    exact: Option<&[Option<NurbsSurface>]>,
    rings: &[StarRing],
) -> Result<Option<Fit>> {
    let mut within = None;
    fits(grids, fine, level, exact, rings, &mut |fit| {
        *last = fit.sampled_deviation;
        if *last <= tolerance {
            within = Some(fit);
        }
        Ok(*last <= tolerance)
    })?;
    Ok(within)
}

/// The closest fit of `grids`, looked for until one is within `tolerance`. `stop` is asked at each.
pub(super) fn closest(grids: &[Vec<Vec3>], fine: &[Vec<Vec3>], level: usize, tolerance: f64, stop: &dyn Fn() -> bool) -> Result<Fit> {
    let mut best: Option<Fit> = None;
    fits(grids, fine, level, None, &[], &mut |fit| {
        if stop() {
            return Err(super::stopped());
        }
        let reached = fit.sampled_deviation <= tolerance;
        if best.as_ref().is_none_or(|held| fit.sampled_deviation < held.sampled_deviation) {
            best = Some(fit);
        }
        Ok(reached)
    })?;
    best.ok_or_else(|| bad("the patch fit gave no patches"))
}

/// Fits of `grids` at more and more of their stations, each given to `take` until it answers true
/// or the stations run out.
fn fits(
    grids: &[Vec<Vec3>],
    fine: &[Vec<Vec3>],
    level: usize,
    exact: Option<&[Option<NurbsSurface>]>,
    rings: &[StarRing],
    take: &mut dyn FnMut(Fit) -> Result<bool>,
) -> Result<()> {
    let span = 1_usize << level;
    let width = span + 1;
    let check = 2 * span + 1;
    let mut indices: BTreeSet<usize> = (0..=span.min(8)).map(|i| i * span / span.min(8)).collect();
    // Two more stations at each end beside a star point, where the roots' parameters are singular
    // (the unedited Box: seam kinks of 0.10° with them, 0.26° without).
    let star = if rings.is_empty() { Vec::new() } else { vec![3, 3 * span / 16] };
    for i in [1, 2, 4].into_iter().chain(star) {
        if i < span / 2 {
            indices.extend([i, span - i]);
        }
    }
    loop {
        let parameters: Vec<_> = indices.iter().map(|&i| i as f64 / span as f64).collect();
        let tangents = corner_tangents(rings, grids, span, &indices, &parameters)?;
        let mut patches = Vec::with_capacity(grids.len());
        let mut worst = 0.0;
        let mut at = [0, 0];
        for (root, ((grid, reference), tangents)) in grids.iter().zip(fine).zip(&tangents).enumerate() {
            let mut samples = Vec::with_capacity(indices.len() * indices.len());
            for &i in &indices {
                for &j in &indices {
                    samples.push(*grid.get(i * width + j).ok_or_else(|| bad("invalid root sample grid"))?);
                }
            }
            let patch = if let Some(Some(patch)) = exact.and_then(|p| p.get(root)) {
                patch.clone()
            } else {
                fit_grid_parameters(&samples, &parameters, tangents)?
            };
            for i in 0..check {
                for j in 0..check {
                    let p = patch.eval(i as f64 / (check - 1) as f64, j as f64 / (check - 1) as f64).map_err(|e| bad(&e.to_string()))?;
                    let deviation = p.dist(*reference.get(i * check + j).ok_or_else(|| bad("invalid root validation grid"))?);
                    if deviation > worst {
                        worst = deviation;
                        at = [i, j];
                    }
                }
            }
            patches.push(patch);
        }
        let fit = Fit {
            root_basis: Some(RootBasis { level, indices: indices.iter().copied().collect() }),
            patch_roots: (0..patches.len()).collect(),
            charts: (0..patches.len()).map(PatchChart::whole).collect(),
            patches,
            sampled_deviation: worst,
            subdivision_level: level,
        };
        if take(fit)? {
            return Ok(());
        }
        let previous = indices.len();
        for i in at {
            // A worst sample between source nodes may need both adjacent knots.
            for k in [i / 2, i.div_ceil(2)] {
                indices.extend([k, span - k]);
            }
        }
        if indices.len() == previous
            && let Some(next) =
                (1..span).filter(|i| !indices.contains(i)).min_by_key(|&i| at.iter().map(|&x| (2 * i).abs_diff(x)).min().unwrap_or(usize::MAX))
        {
            // The error may lie between two existing samples. Add nearby
            // constraints that can still change that first/last cubic span.
            indices.extend([next, span - next]);
        }
        if indices.len() == previous || indices.len() > 33 {
            return Ok(());
        }
    }
}
