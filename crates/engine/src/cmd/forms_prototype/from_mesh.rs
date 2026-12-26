//! Form from Mesh: the control cage Convert Mesh's NURBS method makes of a mesh, opened in the Form
//! editor to be shaped by hand instead of made into a body.
use super::*;
use crate::cmd::mesh::{cage_options, source_mesh};
use crate::doc::expr::Kind;
use crate::doc::mesh_patches::{self, CageOptions, DEFAULT_CREASE_ANGLE, TOLERANCE};
use crate::params::{bad, expr};

/// How often the editor's preview steps the cage, where its faces allow as many steps.
const PREVIEW_LEVELS: usize = 2;

/// Refuses to replace a Form that is being worked on, or a sketch, with one that comes `doing`.
pub(super) fn no_form_at_work(s: &Session, doing: &str) -> Result<()> {
    if s.active_sketch.is_some() {
        return Err(EngineError::Other(format!("finish the sketch before {doing}")));
    }
    let at_work = |f: &crate::forms_prototype::Form| {
        f.has_tool_preview() || f.editing_feature.is_some() || !f.parts.is_empty() || f.consumed_features().next().is_some()
    };
    if s.forms_prototype.as_ref().is_some_and(|f| at_work(f)) {
        return Err(EngineError::Other(format!("finish or cancel the current Form and staged objects before {doing}")));
    }
    Ok(())
}

/// Opens `next` in the editor, in the active component: in place of the Form there, which its undo
/// brings back.
pub(super) fn open(s: &mut Session, mut next: crate::forms_prototype::Form) {
    next.authoring_component = s.active_component;
    next.authoring_path = s.active_occurrence_path.clone();
    if let Some(current) = &mut s.forms_prototype {
        current.replace_import(next);
    } else {
        s.forms_prototype = Some(Box::new(next));
    }
}

pub(super) fn from_mesh(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "form.from_mesh";
    no_form_at_work(s, "making a Form from a mesh")?;
    let (body, owner) = source_mesh(s, p, cmd)?;
    if owner != s.active_component {
        let name = s.doc.components.iter().find(|c| c.id == owner).map(|c| c.name.as_str()).unwrap_or(s.doc.name.as_str());
        return Err(bad(cmd, format!("activate component '{name}' first")));
    }
    let tolerance = s.doc.eval(&expr(p, "tolerance").unwrap_or_else(|| "0.05 mm".into()), Kind::Length)?;
    if !TOLERANCE.contains(&tolerance) {
        return Err(bad(cmd, format!("the tolerance must be 0.000001 to 1 mm, not {tolerance} mm")));
    }
    let (faces, crease_angle) = cage_options(s, p, cmd)?;
    let crease_angle = crease_angle.map_or(Ok(DEFAULT_CREASE_ANGLE), |angle| s.doc.eval(&angle, Kind::Angle))?;
    let state = s.model.state();
    let state = crate::doc::state_in_frame(&s.doc, &state, owner)?;
    let source = state.body(&body).ok_or_else(|| bad(cmd, format!("no body `{body}`")))?;
    let (positions, triangles) = source.body.triangle_mesh().ok_or_else(|| bad(cmd, "select a mesh body"))?;
    let made = mesh_patches::cage(positions, triangles, &CageOptions { faces, crease_angle, tolerance, flat: false, sheets: false })?;
    let deviation = made.deviation.mesh_to_surface.max(made.deviation.surface_to_mesh);
    let reply = params::FromMeshReply {
        active: true,
        points: made.points.len(),
        faces: made.faces.len(),
        mesh_to_surface: made.deviation.mesh_to_surface,
        surface_to_mesh: made.deviation.surface_to_mesh,
        deviation,
        within_tolerance: made.within,
    };
    let next = crate::forms_prototype::Form::from_import(vec![(body, mesh_patches::form(&made), PREVIEW_LEVELS)])?;
    open(s, next);
    serde_json::to_value(reply).map_err(|e| EngineError::Other(e.to_string()))
}
