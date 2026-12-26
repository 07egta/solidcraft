//! Align's values: the end of a curve ([`crate::Curves::align_end`]) or a side of a face
//! (`align_surface`) made to meet another by position (G0), tangent (G1),
//! curvature (G2) or its change (G3), its own control points moved and no others; how well the
//! two met before and after ([`SeamJump`]); and how much of the target is taken.

use solidcore_record::Vec3;
use solidcore_record::brep::Curve;

use crate::continuity::Continuity;
use crate::nets::NetShape;

/// How far two curves or two surfaces part where they meet, each number the largest found: zero
/// throughout for a seam that is G3. The curvatures are infinite where a surface leaves square to
/// the other's tangent plane, so none can be read across the seam.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SeamJump {
    /// The distance between them, in mm.
    pub gap_mm: f64,
    /// The angle between their directions (curves) or their tangent planes (surfaces), in degrees.
    pub angle_deg: f64,
    /// The difference of their curvatures, 1/mm.
    #[serde(with = "or_infinite")]
    pub curvature: f64,
    /// The difference of how their curvatures change along the arc length, 1/mm².
    #[serde(with = "or_infinite")]
    pub curvature_change: f64,
}

/// A number that can be infinite, stored as null then: JSON has no infinity.
mod or_infinite {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
        Some(*x).filter(|x| x.is_finite()).serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Ok(Option::deserialize(d)?.unwrap_or(f64::INFINITY))
    }
}

/// An end of a curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveSide {
    Start,
    End,
}

/// Which way the moved curve leaves the target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LeaveWay {
    /// On past the end of the target the point is at, as if the target ran on; at a point inside
    /// it, the way nearer the moved curve's own direction.
    #[default]
    Onward,
    /// Along the target's own direction.
    Along,
    /// Against it.
    Against,
}

/// A curve over an interval of its own parameter; `None` is its natural one.
#[derive(Clone, Copy, Debug)]
pub struct CurveSpan<'a> {
    pub curve: &'a Curve,
    pub interval: Option<[f64; 2]>,
}

/// What [`crate::Curves::align_end`] is asked: end `side` of `curve` onto `target` at its
/// parameter `at`.
#[derive(Clone, Copy, Debug)]
pub struct CurveAlign<'a> {
    pub curve: CurveSpan<'a>,
    pub side: CurveSide,
    pub target: CurveSpan<'a>,
    /// The target's parameter, within its interval.
    pub at: f64,
    pub leave: LeaveWay,
    /// G0 to G3.
    pub order: Continuity,
    /// How many control points from the end may move; `None` for as many as the curve has short
    /// of those its other end's own order needs.
    pub points: Option<usize>,
}

/// A curve with one end aligned.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveAligned {
    /// The curve, a spline over the same parameters as before.
    pub curve: Curve,
    pub before: SeamJump,
    pub after: SeamJump,
    /// The largest move of a control point, in mm: no point of the curve moved further.
    pub moved_mm: f64,
}

/// How much of the target's edges a side is aligned to.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AlignSpan {
    /// All of them, end to end: the side is stretched or shortened to their length.
    #[default]
    Whole,
    /// The part beside the side, between the places nearest its two ends.
    Beside,
    /// Between two shares (0 to 1) of their length, at the side's start and at its end.
    Part([f64; 2]),
}

/// Which side of a face is moved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SidePick {
    /// The face's index in its body.
    pub face: usize,
    /// A point on or near the edge along the side; `None` for the side nearest the target's
    /// edges.
    pub edge: Option<Vec3>,
}

/// How `align_surface` aligns a side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceAlign {
    /// G0 to G3.
    pub order: Continuity,
    /// How many rows of control points from the side may move, at least one more than the
    /// order's number; `None` for just those.
    pub rows: Option<usize>,
    pub span: AlignSpan,
    /// The target's face moves as well, its own side to the mean of the two: they meet half way.
    /// The target is one edge then, and `span` says nothing.
    pub both: bool,
}

/// What an alignment did to one face.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SurfaceAligned {
    /// The face's index in its body, the same before and after.
    pub face: usize,
    pub before: SeamJump,
    pub after: SeamJump,
    /// Whether the seam now holds the order asked for, by the kernel's measure along it.
    pub holds: bool,
    /// The face's control net before and after: more points only where the target needs them.
    pub net_before: NetShape,
    pub net_after: NetShape,
    /// The largest move of a control point in each row from the side, in mm.
    pub moved_mm: Vec<f64>,
    /// Whether the face now lies folded back onto its target, on the same side of the seam;
    /// `None` where that could not be told.
    pub folds: Option<bool>,
}
