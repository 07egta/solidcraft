//! Convert Mesh's NURBS method, and Form from Mesh's cage: the kernel turns any triangle mesh into
//! a control cage whose Catmull-Clark limit surface follows it
//! ([`solidcraft_kernel::mesh_fit::cage_mesh`]), and the limit surface is sewn as a few large
//! bicubic B-spline sheets, or, where those make no body, as the patches the Forms fit makes of the
//! cage. Watched work (OK computing beside the window) sees its progress as one bar and
//! stops on Cancel at the next step of either.

use solidcraft_feature_forms::{Cage, EdgeCrease, VertexCrease};
pub use solidcraft_feature_mesh_fit::ops::mesh::{CageOptions, CageSheet, MAX_CAGE_FACES, MIN_CAGE_FACES, MeshCage, Tidied};
use solidcraft_geom::bspline::NurbsSurface;
use solidcraft_kernel::api::Vec3;
use solidcraft_kernel::{Body, KernelError};

use crate::forms::Definition;
use crate::{DocError, Result};

/// The crease angle of a feature that names none (radians): 30°.
pub const DEFAULT_CREASE_ANGLE: f64 = std::f64::consts::FRAC_PI_6;

/// The tolerances the cage and its patches are fitted to (mm).
pub const TOLERANCE: std::ops::RangeInclusive<f64> = 1e-6..=1.0;

/// The part of the tolerance the cage's limit surface may be from the mesh. The patches are then
/// fitted to that surface within what it left.
const CAGE_SHARE: f64 = 0.75;

/// What Convert Mesh's NURBS method made of a mesh. The distances (mm) are the largest measured at
/// samples of the mesh and of the surfaces, not bounds.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshPatches {
    /// Faces of the body.
    pub patches: usize,
    /// Faces of the cage the patches were made from.
    pub cage_faces: usize,
    /// From the mesh to the cage's limit surface.
    pub mesh_to_surface: f64,
    /// From the cage's limit surface to the mesh.
    pub surface_to_mesh: f64,
    /// From the cage's limit surface to the patches.
    pub patch_fit: f64,
    /// The tolerance asked.
    pub tolerance: f64,
    /// The patches are the mesh's own facets: no smooth ones could be laid over it or sewn.
    pub flat: bool,
    /// The small damage of the mesh that was put right first. The distances are those from the mesh
    /// so tidied.
    pub tidied: Tidied,
}

impl MeshPatches {
    /// The distance between the mesh and the patches: the larger of the two between the mesh and
    /// the limit surface, and the patches' from that surface.
    #[must_use]
    pub fn deviation(&self) -> f64 {
        self.mesh_to_surface.max(self.surface_to_mesh) + self.patch_fit
    }

    /// Whether [`Self::deviation`] is within the tolerance asked.
    #[must_use]
    pub fn within_tolerance(&self) -> bool {
        self.deviation() <= self.tolerance
    }

    /// What the feature says when the mesh was tidied, the patches are flat or the tolerance was not reached: how far
    /// they are, and what to change. `faces` is the number of patches asked for.
    pub(crate) fn warning(&self, faces: Option<usize>) -> Option<String> {
        let flat = self.flat.then(|| {
            "no smooth patches could be sewn over this mesh, so its own facets were made into flat ones: repair the mesh first (`repair`), or ask for another number of patches (`faces`)"
                .to_owned()
        });
        let all: Vec<String> = tidied_words(self.tidied).into_iter().chain(flat).chain(self.too_far(faces)).collect();
        (!all.is_empty()).then(|| all.join("; "))
    }

    /// What [`Self::warning`] says when the tolerance was not reached.
    fn too_far(&self, faces: Option<usize>) -> Option<String> {
        if self.within_tolerance() {
            return None;
        }
        let change = match faces {
            _ if self.flat => "set a larger tolerance",
            Some(n) if n < MAX_CAGE_FACES => "ask for more patches (`faces`) or leave their number out, or set a larger tolerance",
            _ => "set a larger tolerance, or split the mesh and convert its parts",
        };
        Some(format!(
            "the patches are {} mm from the mesh, measured at samples, more than the tolerance of {} mm: {change}",
            rounded_up(self.deviation()),
            self.tolerance
        ))
    }
}

/// What was put right in a mesh before it was covered, in words.
fn tidied_words(Tidied { specks, gaps, rims }: Tidied) -> Option<String> {
    let counted = |n: usize, one: &str, many: &str| (n > 0).then(|| if n == 1 { format!("1 {one}") } else { format!("{n} {many}") });
    let done: Vec<String> = [
        counted(gaps, "small gap filled", "small gaps filled"),
        counted(rims, "ragged edge evened", "ragged edges evened"),
        counted(specks, "loose speck left out", "loose specks left out"),
    ]
    .into_iter()
    .flatten()
    .collect();
    (!done.is_empty()).then(|| format!("the mesh was tidied for smooth patches: {}", done.join(", ")))
}

/// `length` (mm) to three figures, rounded up so that the number shown is never too small.
fn rounded_up(length: f64) -> String {
    let places = (1..=6).find(|&places| length * 10_f64.powi(places) >= 100.0).unwrap_or(6);
    let scale = 10_f64.powi(places);
    let shown = (length * scale).ceil() / scale;
    format!("{shown}")
}

/// The stages of the work, one after another on one progress bar.
#[derive(Clone, Copy)]
enum Stage {
    Cage,
    Patches,
    Body,
}

/// The name the watch gets for all of them.
const STAGE: &str = "making patches";

/// The steps of the progress bar.
const OVERALL: usize = 1000;

/// How far the bar is after `asked` steps of `stage`, of [`OVERALL`]. How many steps a stage has is
/// not known before it ends, so its share fills ever more slowly and is full only when it ends.
fn overall(stage: Stage, asked: usize) -> usize {
    let (start, share): (usize, usize) = match stage {
        Stage::Cage => (0, 600),
        Stage::Patches => (600, 200),
        Stage::Body => (800, 200),
    };
    // (from what is left of the share, so that no number of steps is too many to multiply)
    start + share - (share * 200).checked_div(asked.saturating_add(200)).unwrap_or(0)
}

/// The watch over the work of one call: each `ask` moves the bar and answers whether to stop.
struct Steps {
    watch: Option<std::sync::Arc<dyn solidcraft_kernel::watch::Watch>>,
    asked: std::cell::Cell<usize>,
}

impl Steps {
    fn new() -> Self {
        Self { watch: solidcraft_kernel::watch::current(), asked: std::cell::Cell::new(0) }
    }

    /// The first step of `stage`.
    fn begin(&self, stage: Stage) -> bool {
        self.asked.set(0);
        self.ask(stage)
    }

    /// Whether the work is to stop, with the bar moved on.
    fn ask(&self, stage: Stage) -> bool {
        let asked = self.asked.get();
        self.asked.set(asked.saturating_add(1));
        if let Some(watch) = &self.watch {
            watch.progress(STAGE, overall(stage, asked), OVERALL);
        }
        stopped()
    }
}

/// Whether this thread's work was asked to stop.
fn stopped() -> bool {
    solidcraft_kernel::stop_token().is_some_and(|token| token.is_cancelled()) || solidcraft_kernel::watch::cancelled() || crate::progress::cancelled()
}

/// `error`, or, when the work was asked to stop, that it was: a cancelled kernel step, not a
/// refusal of the mesh.
fn unless_stopped(error: DocError) -> DocError {
    if stopped() { DocError::Kernel(KernelError::Failed("mesh conversion cancelled".into())) } else { error }
}

/// The control cage of the mesh `triangles` over `positions`, closed or open and of any number of
/// parts, under this thread's watch and Cancel. A cage that is not within the tolerance is given
/// with its measured distance.
///
/// # Errors
/// A malformed or too large mesh, options out of range, and cancellation.
pub fn cage(positions: &[Vec3], triangles: &[[u32; 3]], options: &CageOptions) -> Result<MeshCage> {
    let steps = Steps::new();
    cage_mesh(positions, triangles, options, &|| steps.ask(Stage::Cage)).map_err(unless_stopped)
}

#[cfg(feature = "mesh-convert")]
fn cage_mesh(positions: &[Vec3], triangles: &[[u32; 3]], options: &CageOptions, stop: &dyn Fn() -> bool) -> Result<MeshCage> {
    solidcraft_kernel::guard("mesh cage", || Ok(solidcraft_feature_mesh_fit::ops::mesh::cage_mesh(positions, triangles, options, stop)))?
        .map_err(|error| DocError::Invalid(error.to_string()))
}

/// A build without `mesh-convert` (the kernel stub build) makes no cage of a mesh.
#[cfg(not(feature = "mesh-convert"))]
fn cage_mesh(_: &[Vec3], _: &[[u32; 3]], _: &CageOptions, _: &dyn Fn() -> bool) -> Result<MeshCage> {
    Err(DocError::Invalid("making a control cage of a mesh is not available in this build".into()))
}

/// `cage` as an editable Form, placed at the middle of its bounds.
#[must_use]
pub fn form(cage: &MeshCage) -> Definition {
    Definition::of_cage(Cage {
        points: cage.points.clone(),
        faces: cage.faces.clone(),
        edge_creases: cage.edge_creases.iter().map(|&(edge, sharpness)| EdgeCrease { edge, sharpness }).collect(),
        vertex_creases: cage.vertex_creases.iter().map(|&(vertex, sharpness)| VertexCrease { vertex, sharpness }).collect(),
    })
}

/// The mesh `triangles` over `positions` as sewn NURBS patches: a solid (of as many lumps as the
/// mesh has parts) where it is closed, else a surface body. Where the smooth patches make no body,
/// the mesh's own facets are the patches.
///
/// With [`CageOptions::sheets`] the patches are first few large ones, about [`CageOptions::faces`]
/// of them, each of as many control points as it needs.
///
/// # Errors
/// [`cage`]'s, a tolerance out of [`TOLERANCE`], and patches that sew into no valid body.
pub(crate) fn convert(positions: &[Vec3], triangles: &[[u32; 3]], options: &CageOptions) -> Result<(Body, MeshPatches)> {
    let tolerance = options.tolerance;
    if !TOLERANCE.contains(&tolerance) {
        return Err(DocError::Invalid(format!("the NURBS method takes a tolerance of 0.000001 to 1 mm, not {tolerance} mm")));
    }
    if options.sheets {
        let large = cage(positions, triangles, options)?;
        // (what makes no body of large ones is covered with small ones)
        if let Some(made) = sewn_large(&large, tolerance)? {
            return Ok(made);
        }
    }
    let options = CageOptions { tolerance: tolerance * CAGE_SHARE, sheets: false, ..*options };
    match sewn(cage(positions, triangles, &options)?, tolerance) {
        Err(_) if !options.flat && !stopped() => sewn(cage(positions, triangles, &CageOptions { flat: true, ..options })?, tolerance),
        made => made.map_err(unless_stopped),
    }
}

/// The large sheets of the cage `made`, sewn; `None` where it has none or they make no valid body.
///
/// # Errors
/// Cancellation.
fn sewn_large(made: &MeshCage, tolerance: f64) -> Result<Option<(Body, MeshPatches)>> {
    let steps = Steps::new();
    let mut sheets = Vec::with_capacity(made.sheets.len());
    for sheet in &made.sheets {
        if steps.ask(Stage::Patches) {
            return Err(unless_stopped(DocError::Invalid("the mesh conversion was stopped".into())));
        }
        let Some(sheet) = trimmed(sheet) else { return Ok(None) };
        sheets.push(sheet);
    }
    if sheets.is_empty() {
        return Ok(None);
    }
    steps.begin(Stage::Body);
    let body = solidcraft_kernel::stitch(&sheets.iter().collect::<Vec<_>>(), SEAM);
    if stopped() {
        return Err(unless_stopped(DocError::Invalid("the mesh conversion was stopped".into())));
    }
    let Ok(body) = body else { return Ok(None) };
    let open = open_sides(&made.faces);
    let whole = if open == 0 {
        !body.is_surface() && body.validity().is_empty()
    } else {
        // (the sides of a sheet are each of as many of the cage's as it has faces along it)
        let along = (made.faces.len() / sheets.len()).max(1).isqrt();
        let topology = body.topology();
        let free = (0..topology.edge_count()).filter(|&edge| topology.edge_uses(edge).into_iter().flatten().count() == 1).count();
        body.is_surface() && free * along <= open
    };
    let sound = !body.is_mesh() && body.face_count() == sheets.len() && whole && solidcraft_kernel::check_kept(&body).is_ok();
    let patches = report(made, body.face_count(), 0.0, tolerance);
    Ok(sound.then_some((body, patches)))
}

/// How far the edges of neighbouring sheets may be apart (mm): they are the same curves.
const SEAM: f64 = 1e-7;

/// One sheet as a surface body.
fn trimmed(CageSheet { knots, points, wire }: &CageSheet) -> Option<Body> {
    let surface = NurbsSurface::new([3, 3], knots.clone(), points, &vec![1.0; points.len()]).ok()?;
    solidcraft_kernel::nurbs_region_sheet(&surface, std::slice::from_ref(wire)).ok()
}

/// How many edges of `faces` are of one of them alone.
fn open_sides(faces: &[Vec<usize>]) -> usize {
    let mut sides = std::collections::BTreeMap::<[usize; 2], usize>::new();
    for face in faces {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            *sides.entry([a.min(b), a.max(b)]).or_default() += 1;
        }
    }
    sides.values().filter(|&&n| n == 1).count()
}

/// What is said of `patches` faces made of the cage `made`, `patch_fit` from its limit surface.
fn report(made: &MeshCage, patches: usize, patch_fit: f64, tolerance: f64) -> MeshPatches {
    MeshPatches {
        patches,
        cage_faces: made.faces.len(),
        mesh_to_surface: made.deviation.mesh_to_surface,
        surface_to_mesh: made.deviation.surface_to_mesh,
        patch_fit,
        tolerance,
        flat: made.flat,
        tidied: made.tidied,
    }
}

/// The patches of the cage `made`, sewn.
fn sewn(made: MeshCage, tolerance: f64) -> Result<(Body, MeshPatches)> {
    let from_mesh = made.deviation.mesh_to_surface.max(made.deviation.surface_to_mesh);
    // What the cage left of the tolerance; at least the patches' own share, so that a cage past
    // it does not ask for patches closer than its own distance is worth.
    let left = (tolerance - from_mesh).max(tolerance * (1.0 - CAGE_SHARE)).max(*TOLERANCE.start());
    let steps = Steps::new();
    let (body, report) =
        crate::forms::convert_closest(&form(&made), left, &|| steps.ask(Stage::Patches), &|| steps.begin(Stage::Body)).map_err(|error| {
            unless_stopped(match error {
                DocError::Invalid(why) => DocError::Invalid(format!("the mesh's patches make no body: {why}")),
                other => other,
            })
        })?;
    let patches = self::report(&made, body.face_count(), report.sampled_deviation_mm, tolerance);
    Ok((body, patches))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bar only moves forward through the stages and never passes its end.
    #[test]
    fn the_bar_runs_through_the_stages_in_order() {
        let bar: Vec<usize> = [Stage::Cage, Stage::Patches, Stage::Body]
            .into_iter()
            .flat_map(|stage| [0, 1, 50, 5_000, usize::MAX].map(|asked| overall(stage, asked)))
            .collect();
        assert!(bar.windows(2).all(|w| w[0] <= w[1]), "{bar:?}");
        assert!(bar.iter().all(|&step| step <= OVERALL), "{bar:?}");
    }

    /// 0.04 mm to the surface and 0.03 mm back, with patches 0.02 mm from it: 0.06 mm.
    #[test]
    fn the_whole_distance_is_judged_against_the_tolerance_and_the_warning_says_what_to_change() {
        let made = MeshPatches {
            patches: 6,
            cage_faces: 6,
            mesh_to_surface: 0.04,
            surface_to_mesh: 0.03,
            patch_fit: 0.02,
            tolerance: 0.05,
            flat: false,
            tidied: Tidied::default(),
        };
        assert!((made.deviation() - 0.06).abs() < 1e-15);
        assert!(!made.within_tolerance());
        let few = made.warning(Some(6)).unwrap();
        assert!(few.contains("measured at samples") && few.contains("0.05 mm") && few.contains("`faces`"), "{few}");
        let most = made.warning(None).unwrap();
        assert!(!most.contains("`faces`") && most.contains("larger tolerance"), "{most}");
        assert_eq!(MeshPatches { tolerance: 0.07, ..made.clone() }.warning(Some(6)), None);
        let tidy = MeshPatches { tolerance: 0.07, tidied: Tidied { specks: 0, gaps: 2, rims: 1 }, ..made.clone() }.warning(None).unwrap();
        assert_eq!(tidy, "the mesh was tidied for smooth patches: 2 small gaps filled, 1 ragged edge evened");
        // Flat patches are said to be flat even where they are close enough.
        let flat = MeshPatches { tolerance: 0.07, flat: true, ..made }.warning(None).unwrap();
        assert!(flat.contains("its own facets") && !flat.contains("measured"), "{flat}");
    }

    /// A 10 mm cube of twelve triangles, as patches of it with every edge sharp.
    #[cfg(feature = "mesh-convert")]
    fn cube() -> Result<(Body, MeshPatches)> {
        let positions = [[0., 0., 0.], [10., 0., 0.], [10., 10., 0.], [0., 10., 0.], [0., 0., 10.], [10., 0., 10.], [10., 10., 10.], [0., 10., 10.]]
            .map(|[x, y, z]| Vec3::new(x, y, z));
        let triangles =
            [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]];
        convert(
            &positions,
            &triangles,
            &CageOptions { faces: Some(12), crease_angle: DEFAULT_CREASE_ANGLE, tolerance: 0.05, flat: false, sheets: true },
        )
    }

    /// Cancel stops the work in each of its stages, and what comes back is a cancelled kernel step,
    /// not a refusal of the mesh.
    #[cfg(feature = "mesh-convert")]
    #[test]
    fn a_conversion_stopped_at_any_step_is_a_cancelled_kernel_step() {
        let (made, stopped) = solidcraft_kernel::within_polls(1_000_000, cube);
        assert!(!stopped);
        assert!(made.unwrap().0.validity().is_empty());
        for polls in [1, 5, 20, 40] {
            match solidcraft_kernel::within_polls(polls, cube) {
                (Err(DocError::Kernel(KernelError::Failed(why))), true) => assert!(why.contains("cancelled"), "{polls}: {why}"),
                (other, stopped) => panic!("{polls}: expected a cancelled kernel step, got {other:?} ({stopped})"),
            }
        }
    }

    /// The watch sees one bar that only moves forward, into its last stage, and its Cancel is asked.
    #[cfg(feature = "mesh-convert")]
    #[test]
    fn a_watched_conversion_moves_one_bar_and_hears_cancel() {
        #[derive(Default)]
        struct Seen {
            bar: std::sync::Mutex<Vec<(usize, usize)>>,
            cancelled: std::sync::atomic::AtomicBool,
        }
        impl solidcraft_kernel::watch::Watch for Seen {
            fn cancelled(&self) -> bool {
                self.cancelled.load(std::sync::atomic::Ordering::Relaxed)
            }
            fn progress(&self, stage: &'static str, done: usize, total: usize) {
                if stage == STAGE {
                    self.bar.lock().unwrap().push((done, total));
                }
            }
        }
        let seen = std::sync::Arc::new(Seen::default());
        solidcraft_kernel::watch::watching(seen.clone(), cube).unwrap();
        let bar = seen.bar.lock().unwrap().clone();
        assert!(bar.windows(2).all(|w| w[0].0 <= w[1].0), "{bar:?}");
        assert!(bar.iter().all(|(done, total)| done <= total && *total == OVERALL), "{bar:?}");
        assert!(bar.first().is_some_and(|(done, _)| *done == 0) && bar.last().is_some_and(|(done, _)| *done >= 800), "{bar:?}");
        seen.cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(matches!(solidcraft_kernel::watch::watching(seen, cube), Err(DocError::Kernel(KernelError::Failed(_)))));
    }

    #[test]
    fn a_length_is_shown_to_three_figures_rounded_up() {
        assert_eq!(rounded_up(0.012_341), "0.0124");
        assert_eq!(rounded_up(12.301), "12.4");
        assert_eq!(rounded_up(0.000_000_4), "0.000001");
    }
}
