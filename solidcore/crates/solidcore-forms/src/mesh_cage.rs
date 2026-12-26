//! A quad control cage made from any triangle mesh, whose Catmull–Clark limit surface follows the
//! mesh: the first half of turning a mesh into NURBS patches (the Forms fit turns the limit
//! surface into them).
//!
//! 1. [`source`] welds the mesh, joins its facets ([`pairing`]) and finds its parts, open boundaries and creases (an edge whose
//!    two facets turn by more than the crease angle).
//!    Small damage that would show in the patches is put right ([`tidy`]).
//! 2. [`layout`] lays out about the asked number of faces over it, mostly quads, with the creases
//!    and boundaries along cage edges.
//! 3. [`fit`] moves the cage's points until its limit surface follows the mesh, makes faces whose
//!    patches fold flat, and measures how far the two are apart, both ways.
//!
//! [`cage_of_mesh`] runs them, with more faces each round, until the limit surface is within the
//! tolerance or the cage has as many faces as it may. A mesh no cage can be laid over gets one of
//! its own facets ([`flat`]). The distances are measured at samples of
//! both surfaces: they are not certified bounds.
//!
//! Upstream: none.

use std::collections::BTreeMap;

use solidcore_kernel::{Result, SolidError};

use crate::form_limit::ControlCage;

pub mod fit;
mod flat;
pub mod layout;
mod pairing;
mod share;
pub mod source;
mod tidy;

pub use source::SourceMesh;
pub use tidy::Tidied;

const OPERATION: &str = "form mesh cage";

fn bad(reason: &'static str) -> SolidError {
    SolidError::invalid_input(OPERATION, reason)
}

/// Asked between steps of the work: an error (a cancellation) ends it.
pub type Ask<'a> = &'a dyn Fn() -> Result<()>;

/// The most faces a cage made from a mesh may have.
pub const MAX_CAGE_FACES: usize = 6_000;

/// The fewest faces a caller may ask for.
pub const MIN_CAGE_FACES: usize = 6;

/// The most triangles taken.
pub const MAX_SOURCE_TRIANGLES: usize = 2_000_000;

/// What a cage made from a mesh is made to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// About how many faces the cage has. `None`: as few as reach the tolerance, by the rounds of
    /// [`cage_of_mesh`].
    pub faces: Option<usize>,
    /// An edge whose two facets turn by more than this (radians, 0 to π) stays sharp.
    pub crease_angle: f64,
    /// How far the limit surface and the mesh may be apart, model units.
    pub tolerance: f64,
    /// The cage is the mesh's own facets, its limit surface flat faces: for a mesh whose smooth
    /// patches make no body.
    pub flat: bool,
}

/// How far a cage's limit surface and its mesh are apart, model units, at the samples measured.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Deviation {
    /// The farthest a sample of the mesh is from the limit surface.
    pub mesh_to_surface: f64,
    /// The farthest a sample of the limit surface is from the mesh.
    pub surface_to_mesh: f64,
    /// The root mean square over both.
    pub rms: f64,
}

impl Deviation {
    /// The larger of the two ways.
    #[must_use]
    pub fn max(&self) -> f64 {
        self.mesh_to_surface.max(self.surface_to_mesh)
    }
}

/// A cage made from a mesh.
#[derive(Clone, Debug)]
pub struct MeshCage {
    /// The cage: quads, and a few faces of three or five sides where no quad fits. An edge of
    /// sharpness 10 is a crease of the mesh.
    pub cage: ControlCage,
    /// How far its limit surface is from the mesh.
    pub deviation: Deviation,
    /// Whether that is within the tolerance asked.
    pub within: bool,
    /// How many cages were laid out and fitted.
    pub rounds: usize,
    /// Whether it is the mesh's own facets, asked for ([`Options::flat`]) or because no cage could
    /// be laid over the mesh.
    pub flat: bool,
    /// The small damage of the mesh that was put right first. The deviation is that from the mesh
    /// so tidied.
    pub tidied: Tidied,
}

/// The cage of `positions` and `triangles` (each three indices of `positions`) made to
/// `options`. A mesh of several parts gives one cage of as many parts; an open mesh an open cage,
/// its boundary along the mesh's. Facets wound against each other, listed twice or more than two on
/// an edge are taken as they are: which of them join is chosen. Small damage is put right first
/// ([`Tidied`]): gaps of a few missing facets, ragged boundaries, loose specks.
///
/// # Errors
/// `InvalidInput` for a mesh with no triangles or more than [`MAX_SOURCE_TRIANGLES`], an index past
/// the positions, a position not finite, and options out of range; `ask`'s error.
pub fn cage_of_mesh(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    options: &Options,
    ask: Ask<'_>,
) -> Result<MeshCage> {
    options.check()?;
    let source = SourceMesh::new(positions, triangles, options.crease_angle, ask)?;
    let (source, tidied) = tidy::tidied(source, options.crease_angle, ask)?;
    if options.flat {
        return flat_cage(&source, options, tidied, ask);
    }
    let mut faces = options
        .faces
        .unwrap_or_else(|| layout::first_faces(&source, options.tolerance))
        .clamp(MIN_CAGE_FACES, MAX_CAGE_FACES);
    let mut best: Option<MeshCage> = None;
    let mut rounds = 0;
    loop {
        ask()?;
        rounds += 1;
        let fitted = layout::lay_out(&source, faces, ask).and_then(|laid| {
            let count = laid.faces.len();
            let (cage, deviation) = fit::fit(&source, laid, options.tolerance, ask)?;
            Ok((count, fit::unfolded(&source, cage, deviation, ask)?))
        });
        let (count, (cage, deviation)) = match fitted {
            Ok(fitted) => fitted,
            Err(SolidError::InvalidInput { .. }) => break,
            Err(error) => return Err(error),
        };
        let within = deviation.max() <= options.tolerance;
        let over = deviation.max() / options.tolerance;
        if best
            .as_ref()
            .is_none_or(|held| deviation.max() < held.deviation.max())
        {
            best = Some(MeshCage {
                cage,
                deviation,
                within,
                rounds,
                flat: false,
                tidied,
            });
        }
        let more = more_faces(faces, over).min(MAX_CAGE_FACES);
        // A layout that did not grow (a mesh with no more facets to follow) will not grow again.
        if within || options.faces.is_some() || more <= faces || count >= MAX_CAGE_FACES {
            break;
        }
        faces = more;
    }
    let Some(mut made) = best else {
        return flat_cage(&source, options, tidied, ask);
    };
    made.rounds = rounds;
    Ok(made)
}

/// How many faces to try after `faces` left the surface `over` tolerances from the mesh: a cubic
/// comes nearer with the fourth power of its length, so with the square of their number. A few
/// more are asked for than that, so that one more round is mostly the last.
fn more_faces(faces: usize, over: f64) -> usize {
    let share = 1.15 * over.max(1.0).sqrt();
    (faces as f64 * share.clamp(1.5, 4.0)).ceil() as usize
}

/// The cage of the source's own facets.
fn flat_cage(
    source: &SourceMesh,
    options: &Options,
    tidied: Tidied,
    ask: Ask<'_>,
) -> Result<MeshCage> {
    let cage = flat::flat(source, options.tolerance, ask)?;
    let deviation = fit::apart(source, &cage, ask)?;
    Ok(MeshCage {
        cage,
        deviation,
        within: deviation.max() <= options.tolerance,
        rounds: 1,
        flat: true,
        tidied,
    })
}

impl Options {
    fn check(&self) -> Result<()> {
        if !(self.tolerance.is_finite() && self.tolerance > 0.0) {
            return Err(bad("the tolerance is not a positive length"));
        }
        if !(0.0..=std::f64::consts::PI).contains(&self.crease_angle) {
            return Err(bad("the crease angle is not between 0 and 180 degrees"));
        }
        if self
            .faces
            .is_some_and(|n| !(MIN_CAGE_FACES..=MAX_CAGE_FACES).contains(&n))
        {
            return Err(bad("the number of faces is out of range"));
        }
        Ok(())
    }
}

/// `edges` of a cage as sharp for good.
fn creased(edges: impl IntoIterator<Item = [usize; 2]>) -> BTreeMap<[usize; 2], f64> {
    edges
        .into_iter()
        .map(|[a, b]| ([a.min(b), a.max(b)], 10.0))
        .collect()
}

#[cfg(test)]
mod tests;
