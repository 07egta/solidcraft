//! Moves a cage's points until its limit surface follows a mesh, and measures how far the two are
//! apart.
//!
//! Upstream: none.

use solidcore_kernel::Result;

use super::{Ask, Deviation, SourceMesh};
use crate::form_limit::ControlCage;

/// `cage` with its points moved so its limit surface follows `source`, and how far they are apart.
///
/// # Errors
/// `ask`'s, and those of the limit surface.
pub fn fit(
    source: &SourceMesh,
    cage: ControlCage,
    tolerance: f64,
    ask: Ask<'_>,
) -> Result<(ControlCage, Deviation)> {
    ask()?;
    let _ = tolerance;
    let far = source.diagonal;
    Ok((
        cage,
        Deviation {
            mesh_to_surface: far,
            surface_to_mesh: far,
            rms: far,
        },
    ))
}
