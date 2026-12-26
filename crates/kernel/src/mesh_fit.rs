//! The router's mesh fitting and repair ([`solidcraft_kernel_api::MeshFit`]), as
//! `solidcraft_kernel::mesh_fit`: a closed source triangle mesh fitted as a solid, and a damaged
//! source mesh repaired toward a closed one, by the kernel that runs the call. Convert Mesh's
//! Standard method and its Repair option call them. Its NURBS method calls [`cage_mesh`], the
//! Forms cage of a mesh. The stub build refuses all three.
// The stub build answers without reading the arguments.
#![cfg_attr(not(feature = "solidcore"), allow(unused_variables))]

#[cfg(feature = "solidcore")]
use solidcraft_kernel_api::MeshFit;
use solidcraft_kernel_api::OpKind;
use solidcraft_kernel_api::record::Vec3;

pub use solidcraft_kernel_api::mesh_fit::{
    CageDeviation, CageOptions, CageSheet, FACE_ORDER_VERSION, MAX_CAGE_FACES, MIN_CAGE_FACES, MeshCage, MeshFitError, MeshReconstruction, MeshRepair,
    MeshRepairReport, ReconstructionKind, Tidied,
};

#[cfg(not(feature = "solidcore"))]
use crate::stub::NO_KERNEL;
use crate::{Which, which};
#[cfg(feature = "solidcore")]
use solidcraft_kernel_solidcore::backend::Solidcore;

/// The closed source mesh `triangles` over `positions` fitted within the length `tolerance`, as
/// the kernel that runs the call fits it: certified planes and cylinders, or its own facets where
/// no analytic fit is certified.
///
/// # Errors
/// [`MeshFitError`]: a malformed or too large mesh, an invalid tolerance, a failure while building
/// or exporting the solid, and cancellation; always in the stub build.
pub fn reconstruct_mesh(positions: &[Vec3], triangles: &[[u32; 3]], tolerance: f64) -> Result<MeshReconstruction, MeshFitError> {
    match which(OpKind::MeshFit) {
        #[cfg(feature = "solidcore")]
        Which::Solidcore => Solidcore.reconstruct_mesh(positions, triangles, tolerance),
        #[cfg(not(feature = "solidcore"))]
        Which::Stub => Err(MeshFitError::Failed(format!("fitting a mesh: {NO_KERNEL}").into())),
    }
}

/// The damaged source mesh `triangles` over `positions` repaired keeping its shape, under the
/// kernel's cancellation and the stop of the work it runs under ([`crate::stop_token`], Cancel in
/// the app). A mesh it cannot close comes back as far as it got; its report counts what is still
/// open.
///
/// # Errors
/// [`MeshFitError`]: a malformed or too large mesh, and cancellation; always in the stub build.
pub fn repair_mesh(positions: &[Vec3], triangles: &[[u32; 3]]) -> Result<MeshRepair, MeshFitError> {
    match which(OpKind::MeshFit) {
        #[cfg(feature = "solidcore")]
        Which::Solidcore => Solidcore.repair_mesh(positions, triangles, &|| crate::stop_token().is_some_and(|token| token.is_cancelled())),
        #[cfg(not(feature = "solidcore"))]
        Which::Stub => Err(MeshFitError::Failed(format!("repairing a mesh: {NO_KERNEL}").into())),
    }
}

/// The Forms cage of the source mesh `triangles` over `positions`, closed or open and of any
/// number of parts, whose limit surface follows the mesh. `stop` is asked between the steps of the
/// work, beside the kernel's cancellation and the stop of the work it runs under
/// ([`crate::stop_token`], Cancel in the app). A cage past the tolerance is given with its measured
/// distance.
///
/// # Errors
/// [`MeshFitError`]: a mesh that is not a surface along one of its edges, a malformed or too large
/// one, options out of range, and cancellation; always in the stub build.
pub fn cage_mesh(positions: &[Vec3], triangles: &[[u32; 3]], options: &CageOptions, stop: &dyn Fn() -> bool) -> Result<MeshCage, MeshFitError> {
    match which(OpKind::MeshFit) {
        #[cfg(feature = "solidcore")]
        Which::Solidcore => {
            Solidcore.cage_mesh(positions, triangles, options, &|| crate::stop_token().is_some_and(|token| token.is_cancelled()) || stop())
        }
        #[cfg(not(feature = "solidcore"))]
        Which::Stub => Err(MeshFitError::Failed(format!("making a cage of a mesh: {NO_KERNEL}").into())),
    }
}
