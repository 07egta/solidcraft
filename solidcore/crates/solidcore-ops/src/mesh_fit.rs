//! Convert Mesh's rebuild at the record boundary: a source triangle mesh fitted by the kernel
//! ([`solidcore::mesh_reconstruction`]) and its solid written as a record, and a damaged source
//! mesh repaired toward a closed one ([`crate::faceted_exchange::repair`]). Also the Forms cage of
//! a mesh ([`solidcore::mesh_cage`]), closed or open, whose limit surface follows it. This module
//! converts positions on the way in and the solid or the cage on the way out; the fitting and
//! certification are the kernel's.

use solidcore::mesh_cage;
pub use solidcore::mesh_cage::{
    Deviation as CageDeviation, Options as CageOptions, Tidied, MAX_CAGE_FACES, MIN_CAGE_FACES,
};
use solidcore::mesh_reconstruction::{
    reconstruct_with_diagnostics, ReconstructionError, MAX_TRIANGLES,
};
pub use solidcore::mesh_reconstruction::{ReconstructionKind, FACE_ORDER_VERSION};
use solidcore::SolidError;
use solidcore_convert::{record_vec3, vec3};
use solidcore_record::{brep::Brep, Vec3};

use crate::body::Body;
pub use crate::faceted_exchange::repair::RepairReport;
use crate::faceted_exchange::repair::{self, RepairError};
use crate::session::run;
use crate::{Error, Result};

/// A converted source mesh at the record boundary.
#[derive(Clone, Debug)]
pub struct MeshReconstruction {
    /// The reconstructed solid as a geometry record.
    pub body: Brep,
    /// The representation certified by the kernel.
    pub kind: ReconstructionKind,
}

/// Convert a source triangle mesh within the length tolerance, retaining its facets when
/// analytic reconstruction is inapplicable. Source normals and display settings are unused.
///
/// # Errors
/// Malformed source meshes, invalid tolerances and failures during construction or record export.
pub fn reconstruct_mesh(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    tolerance: f64,
) -> Result<MeshReconstruction> {
    if triangles.len() > MAX_TRIANGLES {
        return Err(Error::Mesh(
            format!(
                "the mesh has {} triangles, more than the {MAX_TRIANGLES} conversion can take; reduce the mesh to {MAX_TRIANGLES} triangles or fewer before converting",
                triangles.len()
            )
            .into(),
        ));
    }
    let max_vertices = MAX_TRIANGLES * 3;
    if positions.len() > max_vertices {
        return Err(Error::Mesh(
            format!(
                "the mesh has {} vertices, more than the {max_vertices} conversion can take",
                positions.len()
            )
            .into(),
        ));
    }
    let native = positions.iter().copied().map(vec3).collect::<Vec<_>>();
    let body = run("reconstruct mesh", |k| {
        match reconstruct_with_diagnostics(k, &native, triangles, tolerance) {
            Err(ReconstructionError::FacetedValidity { check, detail }) => {
                let reason = detail.map_or_else(
                    || check.into(),
                    |detail| format!("{check}: {detail}").into(),
                );
                Ok(Err(Error::Mesh(reason)))
            }
            Err(ReconstructionError::Kernel(SolidError::InvalidInput {
                operation: "reconstruct mesh",
                reason,
            })) => Ok(Err(Error::Mesh(reason.into()))),
            Err(ReconstructionError::Kernel(error)) => Err(error),
            Ok(body) => Ok(Ok(body)),
        }
    })??;
    let kind = body.kind;
    let (body, _) = Body::new(body.body).to_record()?;
    Ok(MeshReconstruction { body, kind })
}

/// A source mesh repaired toward the closed boundary of a solid, with what was done to it.
#[derive(Clone, Debug)]
pub struct MeshRepair {
    /// The repaired mesh's corners (mm).
    pub positions: Vec<Vec3>,
    /// Its triangles over them.
    pub triangles: Vec<[u32; 3]>,
    /// What the repair did, and the edges it left open or crowded.
    pub report: RepairReport,
}

/// Repair a damaged source mesh (holes, flipped, doubled and stray facets, corners a hair apart,
/// edges of more than two facets, slivers, folds) keeping its shape (no triangle uses a corner
/// more than 10 µm from where its own was), under the current cooperative
/// cancellation context and `stop`, the stop of the work it runs under (Cancel in an app):
/// [`repair::repair`]. A mesh it cannot close comes back as far as it got;
/// its report counts what is still open.
///
/// # Errors
/// A malformed or too large mesh, and cancellation.
pub fn repair_mesh(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    stop: &dyn Fn() -> bool,
) -> Result<MeshRepair> {
    let points: Vec<[f64; 3]> = positions.iter().map(|p| [p.x, p.y, p.z]).collect();
    let stopped = || crate::cancel::is_cancelled() || stop();
    let repaired = repair::repair(&points, triangles, &stopped).map_err(|error| match error {
        RepairError::Cancelled => Error::Cancelled,
        other => Error::Mesh(other.to_string().into()),
    })?;
    let (points, triangles) = repaired.mesh.into_parts();
    Ok(MeshRepair {
        positions: points
            .into_iter()
            .map(|[x, y, z]| Vec3::new(x, y, z))
            .collect(),
        triangles,
        report: repaired.report,
    })
}

/// A Forms control cage made from a mesh, whose Catmull-Clark limit surface follows it.
#[derive(Clone, Debug)]
pub struct MeshCage {
    /// Its control points (mm).
    pub points: Vec<Vec3>,
    /// Its faces as cycles of point indices, wound as the mesh is.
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
    /// Whether it is the mesh's own facets, asked for or because no cage could be laid over the
    /// mesh.
    pub flat: bool,
    /// The small damage of the mesh that was put right first.
    pub tidied: Tidied,
    /// Its limit surface as B-spline sheets, where [`CageOptions::sheets`] asked for them.
    pub sheets: Vec<CageSheet>,
}

/// A part of a cage's limit surface: a bicubic B-spline surface, trimmed.
#[derive(Clone, Debug, PartialEq)]
pub struct CageSheet {
    /// Its knots along u and v, the end ones four times over.
    pub knots: [Vec<f64>; 2],
    /// Its control points (mm), u fastest.
    pub points: Vec<Vec3>,
    /// Its closed boundary in (u, v), counter-clockwise.
    pub wire: Vec<[f64; 2]>,
}

/// A quad control cage whose limit surface follows the mesh `triangles` over `positions`, closed
/// or open and of any number of parts ([`mesh_cage::cage_of_mesh`]). It runs under the current
/// cooperative cancellation context and `stop`, which is asked between the steps of the work.
///
/// # Errors
/// A malformed or too large mesh, options out of range, and cancellation.
pub fn cage_mesh(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    options: &CageOptions,
    stop: &dyn Fn() -> bool,
) -> Result<MeshCage> {
    let points: Vec<[f64; 3]> = positions.iter().map(|p| [p.x, p.y, p.z]).collect();
    let ask = || {
        if crate::cancel::is_cancelled() || stop() {
            return Err(SolidError::Cancelled {
                operation: "mesh cage",
            });
        }
        Ok(())
    };
    let made =
        mesh_cage::cage_of_mesh(&points, triangles, options, &ask).map_err(
            |error| match error {
                SolidError::InvalidInput { reason, .. } => Error::Mesh(reason.into()),
                other => crate::error::status(other),
            },
        )?;
    Ok(MeshCage {
        points: made.cage.points.into_iter().map(record_vec3).collect(),
        faces: made.cage.faces,
        edge_creases: made.cage.edges.into_iter().collect(),
        vertex_creases: made.cage.vertices.into_iter().collect(),
        deviation: made.deviation,
        within: made.within,
        rounds: made.rounds,
        flat: made.flat,
        tidied: made.tidied,
        sheets: made
            .sheets
            .into_iter()
            .map(|sheet| CageSheet {
                knots: sheet.knots,
                points: sheet.points.into_iter().map(record_vec3).collect(),
                wire: sheet.wire,
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mesh_cage_stops_when_asked_and_takes_a_crowded_edge() {
        // A tetrahedron, and three facets on one edge.
        let positions = [
            Vec3::ZERO,
            Vec3::new(1., 0., 0.),
            Vec3::new(0., 1., 0.),
            Vec3::new(0., 0., 1.),
            Vec3::new(0., -1., 0.),
        ];
        let closed = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        let crowded = [[0, 1, 2], [1, 0, 3], [0, 1, 4]];
        let options = CageOptions {
            faces: Some(MIN_CAGE_FACES),
            crease_angle: 0.5,
            tolerance: 0.1,
            flat: false,
            sheets: false,
        };
        let run = |triangles: &[[u32; 3]], options: &CageOptions, stop: bool| {
            cage_mesh(&positions, triangles, options, &|| stop)
        };
        assert!(run(&closed, &options, false).is_ok());
        assert_eq!(run(&closed, &options, true).unwrap_err(), Error::Cancelled);
        assert!(run(&crowded, &options, false).is_ok());
        let too_many = CageOptions {
            faces: Some(MAX_CAGE_FACES + 1),
            ..options
        };
        assert!(matches!(
            run(&closed, &too_many, false),
            Err(Error::Mesh(_))
        ));
    }

    #[test]
    fn source_meshes_export_analytic_and_faceted_records() {
        let positions = [
            [0., 0., 0.],
            [2., 0., 0.],
            [2., 3., 0.],
            [0., 3., 0.],
            [0., 0., 4.],
            [2., 0., 4.],
            [2., 3., 4.],
            [0., 3., 4.],
        ]
        .map(|[x, y, z]| Vec3::new(x, y, z));
        let triangles = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        let analytic = reconstruct_mesh(&positions, &triangles, 0.05).unwrap();
        assert_eq!(analytic.kind, ReconstructionKind::Analytic);
        assert_eq!(analytic.body.faces.len(), 6);
        analytic.body.validate_built().unwrap();
        let (body, _) = Body::from_record(&analytic.body, true).unwrap();
        assert!((body.mass_properties(1e-7).unwrap().volume - 24.).abs() < 1e-7);
        let points = [
            [1., 0., 0.],
            [0., 1., 0.],
            [-1., 0., 0.],
            [0., -1., 0.],
            [0., 0., 1.],
            [0., 0., -1.],
        ]
        .map(|[x, y, z]| Vec3::new(x, y, z));
        let triangles = [
            [4, 0, 1],
            [4, 1, 2],
            [4, 2, 3],
            [4, 3, 0],
            [5, 1, 0],
            [5, 2, 1],
            [5, 3, 2],
            [5, 0, 3],
        ];
        let faceted = reconstruct_mesh(&points, &triangles, 0.05).unwrap();
        assert_eq!(faceted.kind, ReconstructionKind::Faceted);
        assert_eq!(faceted.body.faces.len(), 8);
        faceted.body.validate_built().unwrap();
        assert!(
            (crate::faceted::faceted_volume(&faceted.body)
                .unwrap()
                .unwrap()
                - 4. / 3.)
                .abs()
                < 1e-10
        );
        let (body, _) = Body::from_record(&faceted.body, true).unwrap();
        assert!((body.mass_properties(1e-7).unwrap().volume - 4. / 3.).abs() < 1e-7);
    }

    #[test]
    fn oversized_mesh_refusal_names_the_reduction_target() {
        let error = reconstruct_mesh(&[], &vec![[0, 0, 0]; MAX_TRIANGLES + 1], 0.05)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("{} triangles", MAX_TRIANGLES + 1)),
            "{error}"
        );
        assert!(
            error.contains(&format!(
                "reduce the mesh to {MAX_TRIANGLES} triangles or fewer before converting"
            )),
            "{error}"
        );
    }

    #[test]
    fn a_folded_sliver_refusal_names_the_failed_check() {
        // A closed pyramid with a base folded over a narrow triangle on the base plane.
        let positions = [
            [0., 0., 0.],
            [5., 8., 0.],
            [10., 0., 0.],
            [5., 1e-5, 0.],
            [5., 4., 6.],
        ]
        .map(|[x, y, z]| Vec3::new(x, y, z));
        let triangles = [
            [0, 2, 3],
            [0, 1, 2],
            [1, 0, 4],
            [2, 1, 4],
            [3, 2, 4],
            [0, 3, 4],
        ];
        let Err(Error::Mesh(reason)) = reconstruct_mesh(&positions, &triangles, 0.05) else {
            panic!("the sliver must be refused by the faceted validity check");
        };
        assert!(
            reason.starts_with("faceted solid failed geometry validation: "),
            "{reason}"
        );
        assert!(
            reason.contains("Open surface has partially coincident boundaries"),
            "{reason}"
        );
        assert!(!reason.contains("rebuilt face"), "{reason}");
    }

    #[test]
    fn public_mesh_conversion_preserves_malformed_and_current_budget_refusals() {
        let positions = [Vec3::ZERO, Vec3::new(1., 0., 0.), Vec3::new(0., 1., 0.)];
        assert!(matches!(
            reconstruct_mesh(&positions, &[[0, 1, 2]], 0.05),
            Err(Error::Mesh(_))
        ));
        assert!(matches!(
            reconstruct_mesh(&positions, &[[0, 1, u32::MAX]], 0.05),
            Err(Error::Mesh(_))
        ));
        let triangles = reconstruct_mesh(&[], &vec![[0, 0, 0]; MAX_TRIANGLES + 1], 0.05)
            .unwrap_err()
            .to_string();
        assert!(
            triangles.contains(&format!("{} triangles", MAX_TRIANGLES + 1)),
            "{triangles}"
        );
        assert!(
            triangles.contains(&format!(
                "reduce the mesh to {MAX_TRIANGLES} triangles or fewer"
            )),
            "{triangles}"
        );
        let vertices = reconstruct_mesh(&vec![Vec3::ZERO; MAX_TRIANGLES * 3 + 1], &[], 0.05)
            .unwrap_err()
            .to_string();
        let max_vertices = MAX_TRIANGLES * 3;
        assert!(
            vertices.contains(&format!("{} vertices", max_vertices + 1)),
            "{vertices}"
        );
        assert!(
            vertices.contains(&format!("more than the {max_vertices} conversion can take")),
            "{vertices}"
        );
        for tolerance in [f64::NAN, f64::INFINITY, 0., -1., 2.] {
            assert!(matches!(
                reconstruct_mesh(&positions, &[[0, 1, 2]], tolerance),
                Err(Error::Mesh(_))
            ));
        }
    }
}
