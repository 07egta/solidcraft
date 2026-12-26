//! `sketch.spline.align`: an end of a sketch curve moved onto another curve, which it then meets
//! at G0 to G3 (`kernel::curves::align_end`).

use serde::Deserialize;
use serde_json::Value;
use solidcraft_kernel::api::record::brep::Curve as Record;
use solidcraft_kernel::curves::{Closing, CurveAlign, CurveSide, CurveSpan, SeamJump, align_end, closest_point, curve_point};
use solidcraft_sketch::{MAX_SPLINE_POINTS, RebuiltSpline, Sketch};

use super::sketch::edit;
use super::{CommandSpec, in_sketch};
use crate::params::bad;
use crate::schema::sketch_align::{CurvePlace, DEFAULT_ORDER, SplineAlignParams, SplineAlignResult};
use crate::schema::sketch_rebuild::SplineCounts;
use crate::schema::surface_match::MatchSeam;
use crate::schema::{TypedContract, output_schema_for};
use crate::{EngineError, Result, Session};

const CMD: &str = "sketch.spline.align";
const ALIGN_CONTRACT: TypedContract<SplineAlignParams> = TypedContract::new();
/// How near (mm) a place on the target must be to one of its ends to be that end.
const AT_END: f64 = 1e-6;

pub static COMMANDS: &[CommandSpec] = &[CommandSpec::new(CMD, "Align Curve", crate::checked!("sketch.spline.align", align))
    .in_sketch_part()
    .at("SKETCH", "MODIFY")
    .icon("blend")
    .enabled(in_sketch)
    .contract(&ALIGN_CONTRACT)
    .output(output_schema_for::<SplineAlignResult>)
    .params(concat!(
        "curve: id of an open sketch curve: moves one of its ends onto another curve, so the two meet smoothly; only its control points near that end move. A curve that is no control point spline becomes one of the same shape. ",
        "end?: start | end | [x, y] (the end nearest it); default: the end nearest the target. target: id of the curve to meet (any curve; it does not change). ",
        "at?: start | end | nearest (its place nearest the moved end) | [x, y] (its place nearest that); default: the target's end nearest the moved end. ",
        "order?: g0 (position) | g1 (tangent) | g2 (curvature, default) | g3 (change of curvature). ",
        "leave?: onward (default: as if the target ran on) | along | against the target's direction. points?: how many control points may move (at least order + 1; default: all but those the other end needs). ",
        "At an end of the target the curve shares that end's point from then on. Refused for a projected, offset, patterned or grouped curve. ",
        "Returns curve, end, at, joined, before and after {gap_mm, angle_deg, curvature_per_mm, curvature_change_per_mm2}, moved_mm, size {degree, points}, constraints_removed: ids",
        sketch_target_doc!(),
        created_doc!()
    ))];

/// A curve of the sketch as the kernel takes it.
struct Exact {
    curve: Record,
    over: [f64; 2],
}

impl Exact {
    fn of(sk: &Sketch, id: &str) -> Result<(usize, Exact)> {
        let at = sk.curve_index(id).ok_or_else(|| bad(CMD, format!("unknown curve `{id}`")))?;
        let (curve, over) = sk.exact_record(at).ok_or_else(|| bad(CMD, format!("the curve `{id}` has no length")))?;
        Ok((at, Exact { curve, over }))
    }

    fn span(&self) -> CurveSpan<'_> {
        CurveSpan { curve: &self.curve, interval: Some(self.over) }
    }

    fn point(&self, t: f64) -> Result<[f64; 2]> {
        curve_point(&self.curve, t).map(|p| [p.x, p.y]).ok_or_else(|| bad(CMD, "a curve has no point at one of its ends"))
    }

    /// The curve's parameter nearest `p`: the kernel's, where the curve runs over it, else the
    /// nearer end's.
    fn nearest(&self, p: [f64; 2]) -> Result<f64> {
        let [lo, hi] = self.over;
        let (start, end) = (gap(self.point(lo)?, p), gap(self.point(hi)?, p));
        let ends = if end < start { (hi, end) } else { (lo, start) };
        let found = closest_point(&self.curve, [p[0], p[1], 0.0], AT_END).map_err(|e| bad(CMD, e.to_string()))?;
        let inside = found.and_then(|f| {
            let turn = std::f64::consts::TAU;
            let round = matches!(self.curve, Record::Circle { .. } | Record::Ellipse { .. });
            let t = if round { f.parameter + ((lo - f.parameter) / turn).ceil() * turn } else { f.parameter };
            (t >= lo && t <= hi).then_some((t, f.distance))
        });
        Ok(match inside {
            Some((t, distance)) if distance + AT_END < ends.1 => t,
            _ => ends.0,
        })
    }
}

fn gap(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn seam(j: SeamJump) -> MatchSeam {
    MatchSeam {
        gap_mm: j.gap_mm,
        angle_deg: j.angle_deg,
        curvature_per_mm: Some(j.curvature).filter(|x| x.is_finite()),
        curvature_change_per_mm2: Some(j.curvature_change).filter(|x| x.is_finite()),
    }
}

/// What the edit made, before the sketch is solved again.
struct Made {
    end: &'static str,
    at: [f64; 2],
    joined: Option<String>,
    before: SeamJump,
    after: SeamJump,
    moved_mm: f64,
    size: SplineCounts,
    constraints_removed: Vec<String>,
}

fn aligned(sk: &mut Sketch, asked: &SplineAlignParams) -> Result<Made> {
    let (own, curve) = Exact::of(sk, &asked.curve)?;
    let (onto, target) = Exact::of(sk, &asked.target)?;
    if sk.curves.get(own).and_then(|c| c.kind.ends()).is_none() {
        return Err(bad(CMD, format!("`{}` is closed: it has no end to move", asked.curve)));
    }
    let (start, stop) = (curve.point(curve.over[0])?, curve.point(curve.over[1])?);
    let stops = sk.curves.get(onto).and_then(|c| c.kind.ends());
    let target_ends = [target.point(target.over[0])?, target.point(target.over[1])?];
    // How far a place is from what the target offers by default: its ends, or all of a closed one.
    let away = |p: [f64; 2]| -> Result<f64> {
        Ok(match stops {
            Some(_) => gap(p, target_ends[0]).min(gap(p, target_ends[1])),
            None => gap(p, target.point(target.nearest(p)?)?),
        })
    };
    // Everything from here on is as the curves are stored.
    let at_end = match asked.end {
        Some(CurvePlace::Start) => sk.stored_side(own, false),
        Some(CurvePlace::End) => sk.stored_side(own, true),
        Some(CurvePlace::Near(p)) => gap(stop, p) < gap(start, p),
        Some(CurvePlace::Nearest) | None => away(stop)? < away(start)?,
    };
    let moved = if at_end { stop } else { start };
    let place = match (asked.at, stops) {
        (Some(CurvePlace::Start | CurvePlace::End), None) => {
            return Err(bad(CMD, format!("`{}` is closed: give `at` as a point [x, y]", asked.target)));
        }
        (Some(CurvePlace::Start), _) => target.over[usize::from(sk.stored_side(onto, false))],
        (Some(CurvePlace::End), _) => target.over[usize::from(sk.stored_side(onto, true))],
        (Some(CurvePlace::Near(p)), _) => target.nearest(p)?,
        (Some(CurvePlace::Nearest), _) | (None, None) => target.nearest(moved)?,
        (None, Some(_)) => target.over[usize::from(gap(target_ends[1], moved) < gap(target_ends[0], moved))],
    };
    let shared = stops.and_then(|(a, b)| match place {
        t if t <= target.over[0] => Some(a),
        t if t >= target.over[1] => Some(b),
        _ => None,
    });
    let made = align_end(&CurveAlign {
        curve: curve.span(),
        side: if at_end { CurveSide::End } else { CurveSide::Start },
        target: target.span(),
        at: place,
        leave: asked.leave.unwrap_or_default(),
        order: asked.order.unwrap_or(DEFAULT_ORDER),
        points: asked.points.map(usize::try_from).transpose().map_err(|e| bad(CMD, e.to_string()))?,
    })
    .map_err(|e| bad(CMD, e.to_string()))?;
    let spline = RebuiltSpline::from_record(&made.curve, Closing::Open)
        .ok_or_else(|| bad(CMD, format!("the curve needs more control points than a sketch's spline takes ({MAX_SPLINE_POINTS})")))?;
    let size = SplineCounts { degree: usize::from(spline.degree), points: spline.points.len() };
    let end = if sk.stored_side(own, true) == at_end { "end" } else { "start" };
    let joined = shared.and_then(|p| sk.points.get(p)).map(|p| p.id.clone());
    let (_, constraints_removed) = sk.place_aligned(own, spline, at_end, shared).map_err(|e| bad(CMD, e.to_string()))?;
    Ok(Made { end, at: target.point(place)?, joined, before: made.before, after: made.after, moved_mm: made.moved_mm, size, constraints_removed })
}

fn align(s: &mut Session, p: &Value) -> Result<Value> {
    let asked = SplineAlignParams::deserialize(p).map_err(|e| bad(CMD, e.to_string()))?;
    let (made, info) = edit(s, p, CMD, false, |sk, _| aligned(sk, &asked))?;
    let reply = SplineAlignResult {
        curve: asked.curve,
        end: made.end,
        at: made.at,
        joined: made.joined,
        before: seam(made.before),
        after: seam(made.after),
        moved_mm: made.moved_mm,
        size: made.size,
        constraints_removed: made.constraints_removed,
        sketch: info,
        created: None,
        param_warnings: Vec::new(),
    };
    serde_json::to_value(reply).map_err(|e| EngineError::Other(e.to_string()))
}
