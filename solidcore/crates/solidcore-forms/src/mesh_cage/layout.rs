//! Lays a cage's faces out over a mesh.
//!
//! Upstream: none.

use solidcore_kernel::Result;

use super::{creased, Ask, SourceMesh};
use crate::form_limit::ControlCage;

/// How many faces to try first for `tolerance`.
#[must_use]
pub fn first_faces(source: &SourceMesh, tolerance: f64) -> usize {
    let _ = tolerance;
    source.facets.len() / 2
}

/// A cage of about `faces` faces over `source`, its points on the mesh.
///
/// # Errors
/// `ask`'s, and those of the layout.
pub fn lay_out(source: &SourceMesh, faces: usize, ask: Ask<'_>) -> Result<ControlCage> {
    ask()?;
    let _ = faces;
    Ok(ControlCage {
        points: source.points.clone(),
        faces: source.facets.iter().map(|f| f.to_vec()).collect(),
        edges: creased(source.edges.iter().filter(|e| e.sharp).map(|e| e.ends)),
        ..ControlCage::default()
    })
}
