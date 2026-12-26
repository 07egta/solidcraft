//! `sketch.spline.align`: the end of a sketch curve made to meet another curve at G0 to G3.

use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use solidcraft_kernel::Continuity;
use solidcraft_kernel::curves::LeaveWay;

use super::check::whole;
use super::sketch_ends::SketchTarget;
use super::sketch_rebuild::{MAX_POINTS, SplineCounts};
use super::surface_match::MatchSeam;

pub const DEFAULT_ORDER: Continuity = Continuity::G2;

pub const CURVE: &str = "`curve` must be a curve id";
pub const TARGET: &str = "`target` must be a curve id";
pub const END: &str = "`end` must be start, end or a point [x, y]";
pub const AT: &str = "`at` must be start, end, nearest or a point [x, y]";
pub const ORDER: &str = "`order` must be g0, g1, g2 or g3";
pub const LEAVE: &str = "`leave` must be onward, along or against";
pub const POINTS: &str = "`points` must be a whole number from 1 to 500";

/// A place on a curve: one of its ends, or the place nearest a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CurvePlace {
    Start,
    End,
    /// The place nearest the end that moves (`at` only).
    Nearest,
    Near([f64; 2]),
}

fn place<E: serde::de::Error>(v: &Value, message: &str) -> Result<CurvePlace, E> {
    match (v.as_str(), v.as_array().map(Vec::as_slice)) {
        (Some("start"), _) => Some(CurvePlace::Start),
        (Some("end"), _) => Some(CurvePlace::End),
        (_, Some([x, y])) => x.as_f64().zip(y.as_f64()).map(|(x, y)| CurvePlace::Near([x, y])),
        _ => None,
    }
    .ok_or_else(|| E::custom(whole(message)))
}

fn end<'de, D: Deserializer<'de>>(d: D) -> Result<Option<CurvePlace>, D::Error> {
    place(&Value::deserialize(d)?, END).map(Some)
}

fn at<'de, D: Deserializer<'de>>(d: D) -> Result<Option<CurvePlace>, D::Error> {
    let v = Value::deserialize(d)?;
    if v.as_str() == Some("nearest") {
        return Ok(Some(CurvePlace::Nearest));
    }
    place(&v, AT).map(Some)
}

fn at_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"anyOf": [
        {"type": "string", "enum": ["start", "end", "nearest"]},
        {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
    ]})
}

fn place_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"anyOf": [
        {"type": "string", "enum": ["start", "end"]},
        {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
    ]})
}

fn text<'de, D: Deserializer<'de>>(d: D, message: &str) -> Result<String, D::Error> {
    match Value::deserialize(d)? {
        Value::String(s) => Ok(s),
        _ => Err(D::Error::custom(whole(message))),
    }
}

fn curve<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    text(d, CURVE)
}

fn target<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    text(d, TARGET)
}

fn order<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Continuity>, D::Error> {
    let v = Value::deserialize(d)?;
    v.as_str().and_then(Continuity::parse).filter(|g| g.order() <= 3).map(Some).ok_or_else(|| D::Error::custom(whole(ORDER)))
}

fn order_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": "string", "pattern": "^[gG][0123]$", "default": "g2"})
}

fn leave<'de, D: Deserializer<'de>>(d: D) -> Result<Option<LeaveWay>, D::Error> {
    match Value::deserialize(d)?.as_str() {
        Some("onward") => Ok(Some(LeaveWay::Onward)),
        Some("along") => Ok(Some(LeaveWay::Along)),
        Some("against") => Ok(Some(LeaveWay::Against)),
        _ => Err(D::Error::custom(whole(LEAVE))),
    }
}

fn leave_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": "string", "enum": ["onward", "along", "against"], "default": "onward"})
}

fn points<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    let v = Value::deserialize(d)?;
    v.as_u64().filter(|n| (1..=MAX_POINTS).contains(n)).map(Some).ok_or_else(|| D::Error::custom(whole(POINTS)))
}

fn points_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": "integer", "minimum": 1, "maximum": MAX_POINTS})
}

/// Move an end of a sketch curve onto another curve, so the two meet by position (g0), tangent
/// (g1), curvature (g2) or the change of curvature (g3). Only the control points near the end
/// move, as little as they can; the curve's other end keeps its place, direction and curvature
/// where the curve has the control points for it. Any open curve can be aligned: it becomes a
/// control point spline of the same shape first. The target can be any curve and does not change.
#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SplineAlignParams {
    /// The id of the curve to move.
    #[serde(deserialize_with = "curve")]
    pub curve: String,
    /// Which of its ends moves: `start`, `end`, or a point: the end nearest it. Default: the end
    /// nearest the target.
    #[serde(default, deserialize_with = "end", skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "place_schema")]
    pub end: Option<CurvePlace>,
    /// The id of the curve to meet.
    #[serde(deserialize_with = "target")]
    pub target: String,
    /// Where on the target: `start`, `end`, `nearest` (its place nearest the moved end) or a
    /// point (its place nearest that). Default: its end nearest the moved end, or `nearest` for a
    /// closed curve.
    #[serde(default, deserialize_with = "at", skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "at_schema")]
    pub at: Option<CurvePlace>,
    /// g0 (position), g1 (tangent), g2 (curvature) or g3 (change of curvature). Default: g2.
    #[serde(default, deserialize_with = "order", skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "order_schema")]
    pub order: Option<Continuity>,
    /// Which way the curve leaves the target: `onward` as if the target ran on (at a place inside
    /// it, the way nearer the curve's own direction), `along` the target's direction or `against`
    /// it. Default: onward.
    #[serde(default, deserialize_with = "leave", skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "leave_schema")]
    pub leave: Option<LeaveWay>,
    /// How many control points from the end may move, at least the order plus one. More spread the
    /// change along the curve. Default: all but those the other end's order needs.
    #[serde(default, deserialize_with = "points", skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "points_schema")]
    pub points: Option<u64>,
    /// The sketch (default: the one being edited).
    #[serde(default)]
    pub sketch: Option<SketchTarget>,
}

/// What `sketch.spline.align` returns.
#[derive(Debug, Serialize, JsonSchema)]
pub struct SplineAlignResult {
    /// The curve's id, as before.
    pub curve: String,
    /// The end that moved, as the curve is drawn: `start` or `end`.
    pub end: &'static str,
    /// Where on the target it is now.
    pub at: [f64; 2],
    /// The point of the target the end now shares; null where it meets the target between its
    /// ends.
    pub joined: Option<String>,
    /// How the two met before and meet after, before the sketch's constraints are solved again.
    pub before: MatchSeam,
    pub after: MatchSeam,
    /// The largest move of a control point, in mm: no point of the curve moved further.
    pub moved_mm: f64,
    /// The curve's degree and control points now.
    pub size: SplineCounts,
    /// The ids of the constraints that went: those on points the curve no longer uses, those a
    /// spline cannot hold, and those that held the end to a curve it has left.
    pub constraints_removed: Vec<String>,
    /// The sketch's solve: `{solved, dof}`.
    pub sketch: Value,
    /// What it added: `{points, curves, constraints, dimensions}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created: Option<Value>,
    /// In the warn parameter-check mode: what the call's parameters got wrong.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_warnings: Vec<String>,
}
