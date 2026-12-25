//! `sketch.spline.rebuild`: a sketch curve made again as a clean control point spline.

use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use super::check::whole;
use super::sketch_ends::SketchTarget;
use super::types::present;

pub const MAX_DEGREE: u64 = cad_values::MAX_BEZIER_DEGREE as u64;
pub const MAX_POINTS: u64 = solidcraft_sketch::MAX_SPLINE_POINTS as u64;
/// The tolerances a rebuild takes, mm.
pub const TOLERANCES: std::ops::RangeInclusive<f64> = 1e-6..=100.0;
pub const DEFAULT_DEGREE: u64 = 3;
pub const DEFAULT_TOLERANCE: f64 = 0.01;

pub const CURVE: &str = "`curve` must be a curve id";
pub const DEGREE: &str = "`degree` must be a whole number from 1 to 9";
pub const POINTS: &str = "`points` must be a whole number from 2 to 500";
pub const TOLERANCE: &str = "`tolerance` must be a number of mm from 0.000001 to 100";

fn curve<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    match Value::deserialize(d)? {
        Value::String(s) => Ok(s),
        _ => Err(D::Error::custom(whole(CURVE))),
    }
}

fn degree<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    let v = Value::deserialize(d)?;
    v.as_u64().filter(|d| (1..=MAX_DEGREE).contains(d)).map(Some).ok_or_else(|| D::Error::custom(whole(DEGREE)))
}

fn degree_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": "integer", "minimum": 1, "maximum": MAX_DEGREE, "default": DEFAULT_DEGREE})
}

fn points<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    let v = Value::deserialize(d)?;
    v.as_u64().filter(|n| (2..=MAX_POINTS).contains(n)).map(Some).ok_or_else(|| D::Error::custom(whole(POINTS)))
}

fn points_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": "integer", "minimum": 2, "maximum": MAX_POINTS})
}

fn tolerance<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    let v = Value::deserialize(d)?;
    v.as_f64().filter(|t| TOLERANCES.contains(t)).map(Some).ok_or_else(|| D::Error::custom(whole(TOLERANCE)))
}

fn tolerance_schema(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": "number", "minimum": TOLERANCES.start(), "maximum": TOLERANCES.end(), "default": DEFAULT_TOLERANCE})
}

/// Make a sketch curve again as a clean control point spline: with a number of control points, or
/// with as few as keep it within a tolerance. Takes any curve: a line, an arc, a circle, an
/// ellipse, a conic and every spline. The new curve takes the old one's place, with its id and its
/// end points; `copy` leaves the old one and adds the new one beside it. Refused in place for a
/// projected, offset, patterned or grouped curve, which `copy` takes.
#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SplineRebuildParams {
    /// The curve's id.
    #[serde(deserialize_with = "curve")]
    pub curve: String,
    /// The new spline's degree. Default: 3. A closed smooth curve stays a closed spline from
    /// degree 3.
    #[serde(default, deserialize_with = "degree", skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "degree_schema")]
    pub degree: Option<u64>,
    /// The number of control points, on even knots: at least the degree and one. Not with
    /// `tolerance`.
    #[serde(default, deserialize_with = "points", skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "points_schema")]
    pub points: Option<u64>,
    /// How far (mm) the new curve may be from the old one, at most; it takes the fewest control
    /// points found. The default way, at 0.01 mm. Not with `points`.
    #[serde(default, deserialize_with = "tolerance", skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "tolerance_schema")]
    pub tolerance: Option<f64>,
    /// Keep the curve's directions at its ends (its end points always stay). Default: true.
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "bool")]
    pub keep_directions: Option<bool>,
    /// Leave the old curve and add the new one beside it. Default: false.
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "bool")]
    pub copy: Option<bool>,
    /// The sketch (default: the one being edited).
    #[serde(default)]
    pub sketch: Option<SketchTarget>,
}

/// A spline's degree and control points.
#[derive(Debug, Serialize, JsonSchema)]
pub struct SplineCounts {
    pub degree: usize,
    pub points: usize,
}

/// Where the new curve was found farthest from the old one.
#[derive(Debug, Serialize, JsonSchema)]
pub struct FarthestPlace {
    /// The old curve's point there.
    pub at: [f64; 2],
    /// The distance (mm) there.
    pub distance: f64,
}

/// What `sketch.spline.rebuild` returns.
#[derive(Debug, Serialize, JsonSchema)]
pub struct SplineRebuildResult {
    /// The new curve's id: the old one's, or a new one for a copy.
    pub curve: String,
    /// The old curve's degree and control points; null for a circle, an arc and an ellipse, which
    /// have none.
    pub before: Option<SplineCounts>,
    /// The new curve's; those of a closed one counted once.
    pub after: SplineCounts,
    /// The new curve is a closed spline, smooth all round.
    pub closed: bool,
    /// How far (mm) the new curve is from the old one at most, certified by the kernel, before the
    /// sketch's constraints are solved again.
    pub bound: f64,
    pub farthest: FarthestPlace,
    /// Whether the start and the end keep the old curve's direction.
    pub directions_kept: [bool; 2],
    /// The ids of the constraints that went with the old curve's points, and those a spline
    /// cannot hold (a radius, a length).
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
