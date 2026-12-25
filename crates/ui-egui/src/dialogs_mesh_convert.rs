//! Convert Mesh's dialog: how the faces are found, the rows only its NURBS method has, and what the
//! status line says of the patches it made.

use serde_json::{Value, json};
use solidcraft_engine::doc::mesh_patches::{MAX_CAGE_FACES, MIN_CAGE_FACES};

use crate::SolveApp;

/// The methods: each label's message id and the command's `method`.
pub(crate) const METHODS: [(&str, &str); 3] =
    [("ui.mesh_convert.method.standard", "standard"), ("ui.mesh_convert.method.reconstruct", "reconstruct"), ("ui.mesh_convert.method.nurbs", NURBS)];
/// The labels of [`METHODS`], in its order, for the dialog's choice.
pub(crate) const METHOD_LABELS: [&str; 3] = [METHODS[0].0, METHODS[1].0, METHODS[2].0];
const NURBS: &str = "nurbs";

/// What only the NURBS method takes. Both stay in the dialog while another method is chosen, so
/// switching back finds them.
#[derive(Clone, Debug)]
pub struct NurbsOpts {
    /// About how many patches; empty for as few as reach the tolerance.
    pub faces: String,
    /// The mesh edges that turn by more than this stay sharp.
    pub crease_angle: String,
}

impl Default for NurbsOpts {
    fn default() -> Self {
        NurbsOpts { faces: String::new(), crease_angle: "30 deg".into() }
    }
}

/// Whether `method`, an index in [`METHODS`], makes NURBS patches.
pub(crate) fn makes_patches(method: usize) -> bool {
    METHODS.get(method).is_some_and(|(_, word)| *word == NURBS)
}

/// `mesh.convert`'s parameters from the dialog. A value at its default is left out, so the call
/// says only what was asked.
pub(crate) fn params(body: &str, tolerance: &str, method: usize, repair: bool, nurbs: &NurbsOpts) -> Result<Value, String> {
    let word = METHODS.get(method).map_or("standard", |(_, word)| word);
    let mut params = json!({"body": body, "tolerance": tolerance, "method": word});
    if repair {
        params["repair"] = json!(true);
    }
    if makes_patches(method) {
        let faces = nurbs.faces.trim();
        if !faces.is_empty() {
            let count = faces.parse::<usize>().ok().filter(|n| (MIN_CAGE_FACES..=MAX_CAGE_FACES).contains(n));
            let count =
                count.ok_or_else(|| tr!("ui.mesh_convert.faces_range", max = &MAX_CAGE_FACES.to_string(), min = &MIN_CAGE_FACES.to_string()))?;
            params["faces"] = json!(count);
        }
        let angle = nurbs.crease_angle.trim();
        if !angle.is_empty() {
            params["crease_angle"] = json!(angle);
        }
    }
    Ok(params)
}

/// What the status line says after OK made NURBS patches: how many, how far they are from the mesh
/// where it was measured, and what to change when that is past the tolerance.
pub(crate) fn status(app: &SolveApp, reply: &Value) -> Option<String> {
    let made = reply.get("nurbs")?;
    let patches = made.get("patches")?.as_u64()?.to_string();
    // Rounded up to a nanometre: never less than what was measured.
    let mm = (made.get("deviation")?.as_f64()? * 1e6).ceil() / 1e6;
    let deviation = crate::length_input::shown(&app.session.doc, mm);
    Some(if made.get("within_tolerance").and_then(Value::as_bool) == Some(false) {
        tr!("ui.mesh_convert.patches_past", deviation = &deviation, patches = &patches)
    } else {
        tr!("ui.mesh_convert.patches_made", deviation = &deviation, patches = &patches)
    })
}
