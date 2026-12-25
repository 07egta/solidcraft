//! `sketch.spline.rebuild`: a sketch curve made again as a clean control point spline, by number
//! of control points or by tolerance (`kernel::curves::rebuild_curve`). It takes the old curve's
//! place, or stands beside it as a copy.

use serde::Deserialize;
use serde_json::Value;
use solidcraft_kernel::curves::{Closing, RebuildAsk, RebuildEnds, Rebuilt, SplineSize, rebuild_curve};
use solidcraft_sketch::{MAX_SPLINE_POINTS, RebuiltSpline, Sketch};

use super::sketch::edit;
use super::{CommandSpec, in_sketch};
use crate::params::bad;
use crate::schema::sketch_rebuild::{DEFAULT_DEGREE, DEFAULT_TOLERANCE, FarthestPlace, SplineCounts, SplineRebuildParams, SplineRebuildResult};
use crate::schema::{TypedContract, output_schema_for};
use crate::{EngineError, Result, Session};

const REBUILD_CONTRACT: TypedContract<SplineRebuildParams> = TypedContract::new();

pub static COMMANDS: &[CommandSpec] =
    &[CommandSpec::new("sketch.spline.rebuild", "Rebuild Curve", crate::checked!("sketch.spline.rebuild", rebuild))
        .in_sketch_part()
        .at("SKETCH", "MODIFY")
        .icon("spline_cv")
        .enabled(in_sketch)
        .contract(&REBUILD_CONTRACT)
        .output(output_schema_for::<SplineRebuildResult>)
        .params(concat!(
            "curve: id of any sketch curve (line, arc, circle, ellipse, conic or spline): makes it again as a clean control point spline. ",
            "degree?: whole number 1…9 (default 3). points?: how many control points (2…500, at least degree + 1), on even knots; or tolerance?: mm (default 0.01, from 0.000001 to 100): as few control points as found that keep the new curve that near the old one everywhere. ",
            "keep_directions?: bool (default true): the ends keep the old curve's directions (the end points always stay). copy?: bool (default false): leave the old curve and add the new one beside it. ",
            "In place, the curve keeps its id, its end points and the constraints a spline can hold; its other points go, unless another curve uses them, with the constraints on them. Refused in place for a projected, offset, patterned or grouped curve: rebuild a copy. ",
            "Returns curve, before and after {degree, points}, closed, bound: how far the new curve is from the old one at most (mm, certified), farthest {at, distance}, directions_kept [start, end], constraints_removed: ids",
            sketch_target_doc!(),
            created_doc!()
        ))];

/// The kernel's rebuilt curve and the same as a sketch holds it. A closed smooth curve within a
/// tolerance is asked for again on even knots where the kernel put them unevenly: only on even
/// ones does a sketch hold a closed spline, which stays smooth however its points are moved. The
/// answer with uneven knots stands where no count up to a sketch's most reaches the tolerance.
fn rebuilt(sk: &Sketch, curve: usize, ask: RebuildAsk, ends: RebuildEnds, cmd: &str) -> Result<(Rebuilt, RebuiltSpline)> {
    let (source, over) = sk.exact_record(curve).ok_or_else(|| bad(cmd, "the curve has no length to rebuild"))?;
    let run = |ask| rebuild_curve(&source, over, ask, ends).map_err(|e| bad(cmd, e.to_string()));
    let made = run(ask)?;
    let held = RebuiltSpline::from_record(&made.curve, made.closing);
    if let (RebuildAsk::ByTolerance { degree, tolerance }, Closing::Smooth) = (ask, made.closing)
        && degree >= 3
        && !held.as_ref().is_some_and(|h| h.periodic)
    {
        let within = |points: usize| run(RebuildAsk::ByCount { degree, points }).ok().filter(|r| r.bound <= tolerance);
        // Doubled until it is within the tolerance, then closed in on by halves.
        let mut short = made.after.points.saturating_sub(1).max(degree);
        let mut most = short.saturating_mul(2).min(MAX_SPLINE_POINTS);
        let mut found = within(most);
        while found.is_none() && most < MAX_SPLINE_POINTS {
            short = most;
            most = most.saturating_mul(2).min(MAX_SPLINE_POINTS);
            found = within(most);
        }
        while found.is_some() && most.saturating_sub(short) > 1 {
            let middle = short + (most - short) / 2;
            match within(middle) {
                Some(r) => (most, found) = (middle, Some(r)),
                None => short = middle,
            }
        }
        if let Some(r) = found
            && let Some(h) = RebuiltSpline::from_record(&r.curve, r.closing).filter(|h| h.periodic)
        {
            return Ok((r, h));
        }
    }
    let held = held.ok_or_else(|| {
        bad(cmd, format!("the new curve needs {} control points and a sketch's spline takes at most {MAX_SPLINE_POINTS}: allow a larger tolerance or a higher degree", made.after.points))
    })?;
    Ok((made, held))
}

fn rebuild(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "sketch.spline.rebuild";
    let asked = SplineRebuildParams::deserialize(p).map_err(|e| bad(cmd, e.to_string()))?;
    let degree = usize::try_from(asked.degree.unwrap_or(DEFAULT_DEGREE)).map_err(|e| bad(cmd, e.to_string()))?;
    let ask = match (asked.points, asked.tolerance) {
        (Some(_), Some(_)) => return Err(bad(cmd, "give `points` or `tolerance`, not both")),
        (Some(points), None) => {
            let points = usize::try_from(points).map_err(|e| bad(cmd, e.to_string()))?;
            if points <= degree {
                return Err(bad(cmd, format!("a spline of degree {degree} needs at least {} control points", degree + 1)));
            }
            RebuildAsk::ByCount { degree, points }
        }
        (None, tolerance) => RebuildAsk::ByTolerance { degree, tolerance: tolerance.unwrap_or(DEFAULT_TOLERANCE) },
    };
    // A curve of degree 1 is straight at its ends: it has no direction of its own to choose.
    let ends = if asked.keep_directions.unwrap_or(true) && degree > 1 { RebuildEnds::Kept } else { RebuildEnds::Free };
    let copy = asked.copy.unwrap_or(false);
    let ((curve, made, closed, constraints_removed), info) = edit(s, p, cmd, false, |sk, _| {
        let at = sk.curve_index(&asked.curve).ok_or_else(|| bad(cmd, format!("unknown curve `{}`", asked.curve)))?;
        let (made, spline) = rebuilt(sk, at, ask, ends, cmd)?;
        let closed = spline.periodic;
        let (index, gone) = sk.place_rebuilt(at, spline, copy).map_err(|e| bad(cmd, e.to_string()))?;
        let id = sk.curves.get(index).map(|c| c.id.clone()).unwrap_or_default();
        Ok((id, made, closed, gone))
    })?;
    let counts = |size: SplineSize| SplineCounts { degree: size.degree, points: size.points };
    let [x, y, _] = made.farthest.place;
    let reply = SplineRebuildResult {
        curve,
        before: made.before.map(counts),
        after: counts(made.after),
        closed,
        bound: made.bound,
        farthest: FarthestPlace { at: [x, y], distance: made.farthest.distance },
        directions_kept: made.held,
        constraints_removed,
        sketch: info,
        created: None,
        param_warnings: Vec::new(),
    };
    serde_json::to_value(reply).map_err(|e| EngineError::Other(e.to_string()))
}
