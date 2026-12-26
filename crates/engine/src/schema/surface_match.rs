//! Contract for `surface.match` in `cmd/surface_match.rs` (#10981). It returns `add_feature`'s
//! reply, a [`super::features::FeatureResult`], and for a match that moves control points how well
//! each moved face met its target before and after ([`MatchResult`]).

use std::borrow::Cow;

use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use solidcraft_doc::MatchSpan;
use solidcraft_kernel::api::record::Vec3;
use solidcraft_kernel::{Construction, Continuity};

use super::check::whole;
use super::control_net::Uv;
use super::features::FeatureResult;
use super::types::{Point3, StringList, present};
use crate::params;

/// The most rows of control points a match moves.
pub const MAX_ROWS: u32 = 8;

pub(crate) const METHOD: &str = "`method` must be \"rebuild\" or \"move_points\"";
pub(crate) const SIDE: &str = "`side` must be a point [x, y, z] on the edge that moves";
pub(crate) const ROWS: &str = "`rows` must be a whole number from 1 to 8";
pub(crate) const SPAN: &str = "`span` must be \"whole\", \"beside\" or two different shares [from, to] of the edges' length, each 0 to 1";
pub(crate) const BOTH: &str = "`both` must be true or false";

/// How a match changes the face.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatchMethod {
    /// The face is built again between the seam and the boundary opposite it.
    #[default]
    Rebuild,
    /// The face stays the surface it is: its own control points beside the seam move onto the
    /// target, and no others.
    MovePoints,
}

/// `v` as a match's method, as both the contract and the handler read it.
pub(crate) fn match_method(v: Option<&Value>) -> Option<MatchMethod> {
    match v {
        None | Some(Value::Null) => Some(MatchMethod::Rebuild),
        Some(v) => match v.as_str()? {
            "rebuild" => Some(MatchMethod::Rebuild),
            "move_points" => Some(MatchMethod::MovePoints),
            _ => None,
        },
    }
}

/// `v` as a number of rows (`None` inside: as many as the order needs).
pub(crate) fn match_rows(v: Option<&Value>) -> Option<Option<u32>> {
    match v {
        None | Some(Value::Null) => Some(None),
        Some(v) => v.as_u64().and_then(|n| u32::try_from(n).ok()).filter(|n| (1..=MAX_ROWS).contains(n)).map(Some),
    }
}

/// `v` as how much of the target's edges is matched.
pub(crate) fn match_span(v: Option<&Value>) -> Option<MatchSpan> {
    match v {
        None | Some(Value::Null) => Some(MatchSpan::Whole),
        Some(Value::String(word)) => match word.as_str() {
            "whole" => Some(MatchSpan::Whole),
            "beside" => Some(MatchSpan::Beside),
            _ => None,
        },
        Some(Value::Array(a)) => {
            let [from, to] = a.as_slice() else { return None };
            let (from, to) = (from.as_f64()?, to.as_f64()?);
            let share = |x: f64| (0.0..=1.0).contains(&x);
            (share(from) && share(to) && from != to).then_some(MatchSpan::Part([from, to]))
        }
        _ => None,
    }
}

fn method<'de, D: Deserializer<'de>>(d: D) -> Result<Option<MatchMethod>, D::Error> {
    let v = Value::deserialize(d)?;
    match_method(Some(&v)).map(Some).ok_or_else(|| D::Error::custom(whole(METHOD)))
}

fn method_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"enum": ["rebuild", "move_points", null], "default": "rebuild"})
}

fn side<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec3>, D::Error> {
    let v = Value::deserialize(d)?;
    if v.is_null() {
        return Ok(None);
    }
    params::vec3(&v).map(Some).ok_or_else(|| D::Error::custom(whole(SIDE)))
}

fn rows<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
    let v = Value::deserialize(d)?;
    match_rows(Some(&v)).ok_or_else(|| D::Error::custom(whole(ROWS)))
}

fn rows_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": ["integer", "null"], "minimum": 1, "maximum": MAX_ROWS})
}

fn span<'de, D: Deserializer<'de>>(d: D) -> Result<Option<MatchSpan>, D::Error> {
    let v = Value::deserialize(d)?;
    match_span(Some(&v)).map(Some).ok_or_else(|| D::Error::custom(whole(SPAN)))
}

fn span_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({
        "oneOf": [
            {"enum": ["whole", "beside", null]},
            {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 2, "maxItems": 2}
        ],
        "default": "whole"
    })
}

/// Match (align) one face of a body so that its boundary nearest a picked edge chain of another
/// body lies on that chain and repeats that body's shape there up to `order`. By default the face
/// is built again and the opposite boundary keeps its place; `method: "move_points"` keeps the
/// face as it is and moves only its own control points beside the seam. The body keeps its name: a
/// match changes it rather than making one.
#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MatchSurfaceParams {
    /// The surface body whose face is rebuilt, by name.
    #[serde(deserialize_with = "body")]
    pub body: String,
    #[serde(default)]
    pub faces: Option<MatchFaces>,
    /// The body the seam must meet, by name. With `move_points`, `body` itself for an edge of
    /// another of its faces.
    #[serde(deserialize_with = "target")]
    pub target: String,
    pub edges: MatchEdges,
    /// How closely the seam follows the target: `g1` (tangent), `g2` (curvature, the default) or
    /// `g3`, in any case; with `move_points` also `g0` (position only).
    #[serde(default, deserialize_with = "present")]
    #[schemars(with = "MatchOrder")]
    pub order: Option<MatchOrder>,
    /// `rebuild` (default): the face is built again between the seam and the boundary opposite
    /// it. `move_points`: the face keeps its surface, and only its control points beside the seam
    /// move, more of them added where the target needs them.
    #[serde(default, deserialize_with = "method")]
    #[schemars(schema_with = "method_schema")]
    pub method: Option<MatchMethod>,
    /// With `move_points`: a point on the edge of the face that moves. Default: the edge that
    /// runs nearest the target's.
    #[serde(default, deserialize_with = "side")]
    #[schemars(with = "Option<Point3>")]
    pub side: Option<Vec3>,
    /// With `move_points`: how many rows of control points from the seam may move, at least one
    /// more than the order's number. Rows past those the order needs each move half as far as
    /// the one before, which spreads the change. Default: just those the order needs.
    #[serde(default, deserialize_with = "rows")]
    #[schemars(schema_with = "rows_schema")]
    pub rows: Option<u32>,
    /// With `move_points`: how much of the target's edges the seam runs along. `whole` (default):
    /// all of them, end to end. `beside`: the part between the places nearest the moved edge's
    /// two ends. `[from, to]`: between two shares (0 to 1) of their length.
    #[serde(default, deserialize_with = "span")]
    #[schemars(schema_with = "span_schema")]
    pub span: Option<MatchSpan>,
    /// With `move_points`: true moves the target's face as well, and the two meet half way; the
    /// target is one edge then. Default: false.
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "bool")]
    pub both: Option<bool>,
    // Not `FeatureCommon`: a match makes no body, so `body_name` and `body_names` would do
    // nothing. `participants` stays because `timeline.redefine` passes a feature's own back.
    /// The feature's name in the timeline.
    #[serde(default)]
    pub name: Option<String>,
    /// The bodies taking part, which every feature records; each an existing body or `*`. A match
    /// changes only `body`, whatever this lists.
    #[serde(default)]
    pub participants: Option<StringList>,
}

/// A body name, with the handler's message for anything that isn't text.
fn body<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    match Value::deserialize(d)? {
        Value::String(s) => Ok(s),
        _ => Err(D::Error::custom(whole("`body` is required"))),
    }
}

/// The target's name, with the handler's message for anything that isn't text.
fn target<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    match Value::deserialize(d)? {
        Value::String(s) => Ok(s),
        _ => Err(D::Error::custom(whole("`target` is required"))),
    }
}

/// Points `params::vec3` reads, or none if any isn't one.
fn points(v: &[Value]) -> Option<Vec<Vec3>> {
    v.iter().map(params::vec3).collect()
}

/// Points on the face to rebuild, at most 64 (default: the body's first face).
#[derive(Clone, Debug, PartialEq)]
pub struct MatchFaces(pub Vec<Vec3>);

impl<'de> Deserialize<'de> for MatchFaces {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let faces =
            Value::deserialize(d)?.as_array().and_then(|a| points(a)).ok_or_else(|| D::Error::custom("must be a list of points [x, y, z]"))?;
        if faces.len() > 64 {
            return Err(D::Error::custom(whole("too many points on the face to rebuild")));
        }
        Ok(MatchFaces(faces))
    }
}

impl JsonSchema for MatchFaces {
    fn schema_name() -> Cow<'static, str> {
        "MatchFaces".into()
    }
    fn inline_schema() -> bool {
        true
    }
    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let point = generator.subschema_for::<Point3>();
        json_schema!({
            "description": "Points on the face to rebuild, at most 64 (default: the body's first face).",
            "type": "array",
            "items": point,
            "maxItems": 64
        })
    }
}

/// Points on one edge chain of the target: the rebuilt boundary takes its place. 1 to 10 000,
/// with the handler's message for anything else.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchEdges(pub Vec<Vec3>);

impl<'de> Deserialize<'de> for MatchEdges {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Value::deserialize(d)?
            .as_array()
            .and_then(|a| points(a))
            .filter(|edges| !edges.is_empty() && edges.len() <= 10_000)
            .map(MatchEdges)
            .ok_or_else(|| D::Error::custom(whole("`edges` must list 1 to 10000 points on the target's edge chain")))
    }
}

impl JsonSchema for MatchEdges {
    fn schema_name() -> Cow<'static, str> {
        "MatchEdges".into()
    }
    fn inline_schema() -> bool {
        true
    }
    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let point = generator.subschema_for::<Point3>();
        json_schema!({
            "description": "Points on one edge chain of the target: the rebuilt boundary takes its place.",
            "type": "array",
            "items": point,
            "minItems": 1,
            "maxItems": 10000
        })
    }
}

/// A match's continuity, as `params::continuity` reads it for a match (g1 to g3), with its
/// messages, and g0, which the handler refuses for a face built again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchOrder(pub Continuity);

impl<'de> Deserialize<'de> for MatchOrder {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = Value::deserialize(d)?;
        if v.as_str().and_then(Continuity::parse) == Some(Continuity::G0) {
            return Ok(MatchOrder(Continuity::G0));
        }
        params::continuity("surface.match", Some(&v), "`order`", Construction::Match).map(MatchOrder).map_err(|e| match e {
            crate::EngineError::BadParams { msg, .. } => D::Error::custom(whole(msg)),
            other => D::Error::custom(whole(other.to_string())),
        })
    }
}

impl JsonSchema for MatchOrder {
    fn schema_name() -> Cow<'static, str> {
        "MatchOrder".into()
    }
    fn inline_schema() -> bool {
        true
    }
    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({"type": "string", "pattern": "^[gG][0123]$"})
    }
}

/// How far two surfaces part along a seam, each number the largest found.
#[derive(Clone, Debug, PartialEq, Serialize, JsonSchema)]
pub struct MatchSeam {
    /// The distance between them, in mm.
    pub gap_mm: f64,
    /// The angle between their tangent planes, in degrees.
    pub angle_deg: f64,
    /// The difference of their curvatures across the seam, 1/mm; null where the face leaves square
    /// to the target, so none can be read.
    pub curvature_per_mm: Option<f64>,
    /// The difference of how those curvatures change across the seam, 1/mm²; null as above.
    pub curvature_change_per_mm2: Option<f64>,
}

/// A face's control net.
#[derive(Clone, Debug, PartialEq, Serialize, JsonSchema)]
pub struct MatchNet {
    pub degree: Uv<usize>,
    /// The control points along u and v.
    pub count: Uv<usize>,
}

/// One face whose control points a match moved.
#[derive(Clone, Debug, PartialEq, Serialize, JsonSchema)]
pub struct MatchedFace {
    pub body: String,
    /// The face's index in the body (the same before and after).
    pub face: usize,
    /// The seam before and after.
    pub before: MatchSeam,
    pub after: MatchSeam,
    /// Whether the seam holds the order asked for all along it.
    pub holds: bool,
    pub net_before: MatchNet,
    pub net_after: MatchNet,
    /// The largest move of a control point in each row from the seam, in mm.
    pub moved_mm: Vec<f64>,
    /// Whether the face now lies folded back over the target; null where that can't be told.
    pub folds: Option<bool>,
}

/// What `surface.match` returns: [`FeatureResult`]'s fields, and with `move_points` each moved
/// face.
#[derive(Debug, Serialize, JsonSchema)]
pub struct MatchResult {
    #[serde(flatten)]
    pub feature: FeatureResult,
    /// With `move_points`: the faces moved, the target's last where both move.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched: Option<Vec<MatchedFace>>,
}
