//! Convert Mesh's Standard method and its Repair option: the kernel's mesh fitting and mesh
//! repair (`solidcraft_kernel::mesh_fit`), which convert at the record boundary. Its NURBS method:
//! the kernel's cage of a mesh, which the Forms fit turns into patches.
//!
//! The calls need the `mesh-convert` feature (on by default); without it only the
//! representation kinds, the face order version, which designs' names keep using, and the plain
//! types of a cage are here.

#[cfg(feature = "mesh-convert")]
use solidcraft_kernel::api::record::Vec3;
pub use solidcraft_kernel::mesh_fit::{
    CageDeviation, CageOptions, CageSheet, FACE_ORDER_VERSION, MAX_CAGE_FACES, MIN_CAGE_FACES, MeshCage, ReconstructionKind, Tidied,
};
#[cfg(feature = "mesh-convert")]
pub use solidcraft_kernel::mesh_fit::{MeshFitError, MeshReconstruction, MeshRepair, MeshRepairReport as RepairReport};

#[cfg(feature = "mesh-convert")]
/// Convert a source triangle mesh within the length tolerance, retaining its facets when
/// analytic reconstruction is inapplicable. Source normals and display settings are unused.
///
/// # Errors
/// Malformed source meshes, invalid tolerances and failures during construction or record export.
pub fn reconstruct_mesh(positions: &[Vec3], triangles: &[[u32; 3]], tolerance: f64) -> Result<MeshReconstruction, MeshFitError> {
    solidcraft_kernel::mesh_fit::reconstruct_mesh(positions, triangles, tolerance)
}

#[cfg(feature = "mesh-convert")]
/// Repair a damaged source mesh keeping its shape, under the current cooperative cancellation
/// context and the stop of the work it runs under (Cancel in the app). A mesh it cannot close
/// comes back as far as it got; its report counts what is still open.
///
/// # Errors
/// A malformed or too large mesh, and cancellation.
pub fn repair_mesh(positions: &[Vec3], triangles: &[[u32; 3]]) -> Result<MeshRepair, MeshFitError> {
    solidcraft_kernel::mesh_fit::repair_mesh(positions, triangles)
}

#[cfg(feature = "mesh-convert")]
/// The Forms cage of a source mesh, closed or open, whose limit surface follows it, under the
/// current cooperative cancellation context, the stop of the work it runs under (Cancel in the
/// app) and `stop`, which is asked between the steps of the work. A cage past the tolerance is
/// given with its measured distance from the mesh.
///
/// # Errors
/// A mesh that is not a surface along one of its edges, a malformed or too large one, options out
/// of range, and cancellation.
pub fn cage_mesh(positions: &[Vec3], triangles: &[[u32; 3]], options: &CageOptions, stop: &dyn Fn() -> bool) -> Result<MeshCage, MeshFitError> {
    solidcraft_kernel::mesh_fit::cage_mesh(positions, triangles, options, stop)
}
