//! Meshes fitted and repaired ([`MeshFit`]): a closed source triangle mesh rebuilt as a solid,
//! of certified planes and cylinders or of its own facets, and a damaged source mesh repaired
//! toward a closed one. Also the Forms cage of any triangle mesh, closed or open, whose limit
//! surface follows it. General to any kernel: which method a feature asks for, and what it says
//! when a mesh is refused, is the application's.

use std::borrow::Cow;

use cad_values::Vec3;
use solidcore_record::brep::Brep;

use crate::Backend;

/// Version of the kernel's face, edge and vertex construction order for a fitted mesh. A kernel
/// that answers [`MeshFit::reconstruct_mesh`] builds in this order; applications include the
/// version in source-bound geometry identities rather than assuming an unstated order.
pub const FACE_ORDER_VERSION: u32 = 1;

/// How the kernel represented a fitted source mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReconstructionKind {
    /// Certified planes and circular cylinders, including planar shoulders.
    Analytic,
    /// The source mesh's planar facets, with adjacent coplanar triangles joined.
    Faceted,
}

/// A fitted source mesh as a record ([`MeshFit::reconstruct_mesh`]).
#[derive(Clone, Debug)]
pub struct MeshReconstruction {
    /// The reconstructed solid as a geometry record.
    pub body: Brep,
    /// The representation the kernel certified.
    pub kind: ReconstructionKind,
}

/// What a mesh repair did, and what it could not put right ([`MeshFit::repair_mesh`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshRepairReport {
    /// Triangles of the mesh given.
    pub triangles_before: usize,
    /// Triangles of the repaired mesh.
    pub triangles_after: usize,
    /// Facets given more than once taken out.
    pub facets_doubled: usize,
    /// Open edges split at a corner of another face that lies on them.
    pub edges_split: usize,
    /// Facets taken off edges of more than two facets.
    pub facets_unhooked: usize,
    /// Holes filled.
    pub holes_filled: usize,
    /// Triangles those fills added.
    pub triangles_added: usize,
    /// Loose open pieces taken out.
    pub pieces_removed: usize,
    /// Triangles of the mesh taken out.
    pub triangles_removed: usize,
    /// Slivers taken out.
    pub slivers_removed: usize,
    /// Places where the surface folded back on itself in one plane, laid flat.
    pub folds_laid_flat: usize,
    /// Corners merged where the surface still folded over itself.
    pub corners_merged: usize,
    /// Edges that still have one triangle: 0 when the repaired mesh is closed.
    pub open_edges: usize,
    /// Edges that still have more than two triangles.
    pub crowded_edges: usize,
    /// Holes left open as the rim of a part flat to within the rounding of its coordinates, which
    /// may be a lone sheet or a solid too thin to tell.
    pub sheets_left_open: usize,
    /// The mesh can be split into closed, consistently wound shells that share edges. Only set
    /// when the repair could not close the mesh; the shells are not separated.
    pub shells_sharing_edges: bool,
    /// The mesh is one closed surface that touches itself along this many edges, each of four
    /// triangles (#33929): the repair cannot close it. Only set when the repair could not close
    /// the mesh, and the shells do not share edges.
    pub pinched_edges: usize,
    /// The ends (mm) of the first edge the surface touches itself along.
    pub first_pinched_edge: Option<[Vec3; 2]>,
}

impl MeshRepairReport {
    /// Whether the repaired mesh is closed: every edge has two triangles.
    #[must_use]
    pub fn closed(&self) -> bool {
        self.open_edges == 0 && self.crowded_edges == 0
    }
}

/// A source mesh repaired toward the closed boundary of a solid, with what was done to it
/// ([`MeshFit::repair_mesh`]).
#[derive(Clone, Debug)]
pub struct MeshRepair {
    /// The repaired mesh's corners (mm).
    pub positions: Vec<Vec3>,
    /// Its triangles over them.
    pub triangles: Vec<[u32; 3]>,
    /// What the repair did, and the edges it left open or crowded.
    pub report: MeshRepairReport,
}

/// The fewest faces [`CageOptions::faces`] may ask for.
pub const MIN_CAGE_FACES: usize = 6;

/// The most faces a cage made from a mesh has.
pub const MAX_CAGE_FACES: usize = 6_000;

/// The small damage of a mesh put right before a cage is laid over it, that would show in smooth
/// patches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tidied {
    /// Loose open pieces too small to be a part, left out.
    pub specks: usize,
    /// Gaps of a few missing triangles, filled.
    pub gaps: usize,
    /// Ragged boundaries, evened.
    pub rims: usize,
}

/// What a cage made from a mesh ([`MeshFit::cage_mesh`]) is made to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CageOptions {
    /// About how many faces the cage has, [`MIN_CAGE_FACES`] to [`MAX_CAGE_FACES`]. `None`: as few
    /// as bring its limit surface within the tolerance.
    pub faces: Option<usize>,
    /// An edge whose two triangles turn by more than this (radians, 0 to π) stays sharp.
    pub crease_angle: f64,
    /// How far the limit surface and the mesh may be apart (mm).
    pub tolerance: f64,
    /// The cage is the mesh's own facets, its limit surface flat faces: for a mesh whose smooth
    /// patches make no body.
    pub flat: bool,
    /// The limit surface is wanted as few large sheets of about one size ([`MeshCage::sheets`]): [`Self::faces`] is
    /// then about how many, and the cage has more faces than that.
    pub sheets: bool,
}

/// How far a cage's limit surface and its mesh are apart (mm), at the samples measured.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CageDeviation {
    /// The farthest a sample of the mesh is from the limit surface.
    pub mesh_to_surface: f64,
    /// The farthest a sample of the limit surface is from the mesh.
    pub surface_to_mesh: f64,
    /// The root mean square over both.
    pub rms: f64,
}

/// A Catmull-Clark control cage made from a mesh ([`MeshFit::cage_mesh`]).
#[derive(Clone, Debug)]
pub struct MeshCage {
    /// Its control points (mm).
    pub points: Vec<Vec3>,
    /// Its faces as cycles of point indices, wound as the mesh is: quads, and a few of other
    /// sides.
    pub faces: Vec<Vec<usize>>,
    /// The sharpness (0 to 10) of its creased edges, by their ends, the smaller index first.
    pub edge_creases: Vec<([usize; 2], f64)>,
    /// The sharpness (0 to 10) of its creased points.
    pub vertex_creases: Vec<(usize, f64)>,
    /// How far its limit surface and the mesh are apart, measured at samples.
    pub deviation: CageDeviation,
    /// Whether that is within the tolerance asked.
    pub within: bool,
    /// How many cages were laid out and fitted.
    pub rounds: usize,
    /// Whether it is the mesh's own facets, asked for ([`CageOptions::flat`]) or because no cage
    /// could be laid over the mesh.
    pub flat: bool,
    /// The small damage of the mesh that was put right first: the deviation is that from the mesh
    /// so tidied.
    pub tidied: Tidied,
    /// Its limit surface as B-spline sheets, where [`CageOptions::sheets`] asked for them and it
    /// could be made of large ones.
    pub sheets: Vec<CageSheet>,
}

/// A part of a cage's limit surface: a bicubic B-spline surface, trimmed.
#[derive(Clone, Debug, PartialEq)]
pub struct CageSheet {
    /// Its knots along u and v, the end ones four times over.
    pub knots: [Vec<f64>; 2],
    /// Its control points (mm), u fastest.
    pub points: Vec<Vec3>,
    /// Its closed boundary in (u, v).
    pub wire: Vec<[f64; 2]>,
}

/// Why a kernel gave no fitted or repaired mesh ([`MeshFit`]), in the kernel's own words.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MeshFitError {
    /// The work was cancelled.
    #[error("{0}")]
    Cancelled(Cow<'static, str>),
    /// The mesh was refused, or the kernel failed while fitting or repairing it.
    #[error("{0}")]
    Failed(Cow<'static, str>),
}

/// A kernel's mesh fitting and repair ([`crate::OpKind::MeshFit`]).
pub trait MeshFit: Backend {
    /// The closed source mesh `triangles` over `positions` fitted within the length `tolerance`,
    /// keeping its facets where no analytic fit is certified. Source normals and display settings
    /// are unused.
    ///
    /// # Errors
    /// [`MeshFitError`]: a malformed or too large mesh, an invalid tolerance, a failure while
    /// building or exporting the solid, and cancellation.
    fn reconstruct_mesh(&self, positions: &[Vec3], triangles: &[[u32; 3]], tolerance: f64) -> Result<MeshReconstruction, MeshFitError>;

    /// The damaged source mesh `triangles` over `positions` repaired keeping its shape, under the
    /// kernel's cancellation and `stop`, the stop of the work it runs under. A mesh it cannot
    /// close comes back as far as it got; its report counts what is still open.
    ///
    /// # Errors
    /// [`MeshFitError`]: a malformed or too large mesh, and cancellation.
    fn repair_mesh(&self, positions: &[Vec3], triangles: &[[u32; 3]], stop: &dyn Fn() -> bool) -> Result<MeshRepair, MeshFitError>;

    /// The Forms cage of the source mesh `triangles` over `positions`, closed or open and of any
    /// number of parts, under the kernel's cancellation and `stop`, the stop of the work it runs
    /// under, asked between the steps of the work. The cage is given with its measured distance
    /// from the mesh also where that is past the tolerance.
    ///
    /// # Errors
    /// [`MeshFitError`]: a malformed or too large mesh, options out of range, and cancellation.
    fn cage_mesh(&self, positions: &[Vec3], triangles: &[[u32; 3]], options: &CageOptions, stop: &dyn Fn() -> bool)
    -> Result<MeshCage, MeshFitError>;
}
