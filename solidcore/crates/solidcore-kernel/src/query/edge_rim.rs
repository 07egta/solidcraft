//! Edges of a body as the target a surface's boundary is matched to
//! ([`crate::nurbs::srf_match::match_rim`]): a run of edges, each with the surface of the face it
//! is read on, whatever kinds of curve and surface they are and however the faces are trimmed.
//!
//! Not upstream. The run is measured by its arc length. A place on the boundary being matched is
//! paired with the place the same share of the way along the run, both shares by arc length, so
//! that a boundary whose parameter bunches up is not dragged along the target. At each place the
//! point is the edge's own and the surface's partial derivatives are the exact ones at that
//! point's foot ([`super::continuity`]'s): nothing is sampled or fitted.
//!
//! A run that closes on itself has no two ends to pair with the boundary's: it is matched over a
//! part of it, which may pass its start (shares below 0 or past 1 go round again).
//!
//! **Refused**, naming why: no edges, an edge without length, the whole of a run that closes on
//! itself, a part outside `0..=1` of one that does not, of no length or of more than the run.

#![allow(clippy::neg_cmp_op_on_partial_ord)] // NaN-refusing tests

use std::cell::Cell;

use crate::curve::curve::Curve;
use crate::error::{Result, SolidError};
use crate::geom::extent1d::Extent1d;
use crate::geom::global_solver::SolverOperation;
use crate::kernel::Kernel;
use crate::math::{Point2, Vec3, EFF_ZERO};
use crate::nurbs::b_spline_curve::BSplineCurve;
use crate::nurbs::crv_basic::Curve as NurbCurve;
use crate::nurbs::srf_match::{Rim, RimPoint};
use crate::surface::surface::Surface;

const OP: &str = "query::edge_rim";
/// The accuracy of the run's lengths, model units.
const ACCURACY: f64 = 1e-9;
/// The degree a boundary takes to follow edges of any kind.
const DEGREE: usize = 3;

fn invalid(reason: &'static str) -> SolidError {
    SolidError::invalid_input(OP, reason)
}

/// One edge of the run.
#[derive(Clone, Copy)]
pub struct EdgePiece<'a> {
    /// The edge's curve.
    pub curve: &'a Curve,
    /// Its parameters where the run enters and leaves it (the first may be the larger).
    pub ends: [f64; 2],
    /// The surface of the face the edge is read on.
    pub surface: &'a Surface,
    /// Whether the face lies on the left of the run, seen from the side `S_u x S_v` points to;
    /// `None` where that is not known.
    pub face_on_left: Option<bool>,
}

/// A run of edges as a target; see the module notes.
pub struct EdgeRim<'a> {
    k: &'a Kernel,
    pieces: Vec<EdgePiece<'a>>,
    /// The run's length up to the end of each piece.
    ends: Vec<f64>,
    /// The shares of the run's length matched, from the boundary's start to its end; past `0..=1`
    /// round a run that closes.
    part: [f64; 2],
    closed: bool,
    /// The boundary being matched, whose own arc length paces the run.
    pace: Curve,
    pace_length: f64,
    /// The piece and the surface parameters of the last place read: the next drop's guess.
    last: Cell<Option<(usize, Point2)>>,
}

impl<'a> EdgeRim<'a> {
    /// The run `pieces`, in order, as the target of the boundary `boundary`. `part` are the
    /// shares of the run's arc length (0 to 1) the boundary's start and end are matched to; `None`
    /// is the whole run, the way round that pairs its ends with the nearer ends of the boundary
    /// (a run that closes needs a part, or [`EdgeRim::beside`]).
    ///
    /// # Errors
    /// `InvalidInput` for the refusals the module names; those of the evaluations and lengths.
    pub fn new(
        k: &'a Kernel,
        pieces: Vec<EdgePiece<'a>>,
        boundary: &NurbCurve,
        part: Option<[f64; 2]>,
    ) -> Result<Self> {
        let mut ends = Vec::with_capacity(pieces.len());
        let mut total = 0.0;
        for p in &pieces {
            let [a, b] = p.ends;
            let length =
                p.curve
                    .length(k, &Extent1d::from_min_max(a.min(b), a.max(b)), ACCURACY)?;
            if !(length > EFF_ZERO && length.is_finite()) {
                return Err(invalid("an edge without length"));
            }
            total += length;
            ends.push(total);
        }
        if pieces.is_empty() {
            return Err(invalid("no edges to match to"));
        }
        let pace = Curve::from(BSplineCurve::from_gw_nurb(3, boundary));
        let pace_length = pace.length(k, &pace.natural_interval(), ACCURACY)?;
        if !(pace_length > EFF_ZERO && pace_length.is_finite()) {
            return Err(invalid("a boundary without length"));
        }
        let mut rim = Self {
            k,
            pieces,
            ends,
            part: [0.0, 1.0],
            closed: false,
            pace,
            pace_length,
            last: Cell::new(None),
        };
        let (t0, t1) = (rim.point_at(0.0)?, rim.point_at(1.0)?);
        rim.closed = !((t1 - t0).length() > EFF_ZERO.sqrt() * total);
        rim.part = match part {
            Some([a, b]) => {
                let holds = |x: f64| rim.closed || (0.0..=1.0).contains(&x);
                let run = (b - a).abs();
                if !(holds(a) && holds(b) && run > EFF_ZERO && run <= 1.0) {
                    return Err(invalid("a part outside the edges"));
                }
                [a, b]
            }
            // to be set by `beside`, or refused at the first point asked for
            None if rim.closed => [0.0, 0.0],
            None => {
                let (s0, s1) = rim.pace_ends()?;
                let turned = (s0 - t1).length() + (s1 - t0).length()
                    < (s0 - t0).length() + (s1 - t1).length();
                if turned {
                    [1.0, 0.0]
                } else {
                    [0.0, 1.0]
                }
            }
        };
        Ok(rim)
    }

    /// The part of the run beside the boundary: from the place nearest the boundary's start to the
    /// place nearest its end, for a boundary that meets part of a longer edge.
    ///
    /// # Errors
    /// `InvalidInput` where both ends are nearest one place; those of the drops.
    pub fn beside(mut self) -> Result<Self> {
        let (s0, s1) = self.pace_ends()?;
        let (a, mut b) = (self.nearest(s0)?, self.nearest(s1)?);
        if self.closed {
            // round the run the way that passes the place nearest the boundary's middle
            let all = self.pace.natural_interval();
            let mid = first(
                &self
                    .pace
                    .evaluate(self.k, all.evaluate(0.5), 0, false, false)?,
            )?;
            let on = |x: f64| (x - a).rem_euclid(1.0);
            let (to_mid, to_end) = (on(self.nearest(mid)?), on(b));
            b = if to_mid <= to_end {
                a + to_end
            } else {
                a + to_end - 1.0
            };
        }
        if !((b - a).abs() > EFF_ZERO) {
            return Err(invalid("a boundary beside no length of the edges"));
        }
        self.part = [a, b];
        Ok(self)
    }

    /// The shares of the run's length the boundary's start and end are matched to.
    #[must_use]
    pub fn part(&self) -> [f64; 2] {
        self.part
    }

    fn total(&self) -> f64 {
        self.ends.last().copied().unwrap_or(0.0)
    }

    /// The boundary's first and last points.
    fn pace_ends(&self) -> Result<(Vec3, Vec3)> {
        let all = self.pace.natural_interval();
        Ok((
            first(&self.pace.evaluate(self.k, all.min(), 0, false, false)?)?,
            first(&self.pace.evaluate(self.k, all.max(), 0, true, false)?)?,
        ))
    }

    /// The share of the run's length nearest `p`.
    fn nearest(&self, p: Vec3) -> Result<f64> {
        let mut best: Option<(f64, f64)> = None;
        let mut before = 0.0;
        for (piece, end) in self.pieces.iter().zip(&self.ends) {
            let [a, b] = piece.ends;
            let range = Extent1d::from_min_max(a.min(b), a.max(b));
            let mut near = vec![a, b];
            let drop = piece.curve.drop_point(
                self.k,
                &range,
                p,
                None,
                EFF_ZERO,
                None,
                SolverOperation::Minimize,
            )?;
            if drop.success {
                near.push(drop.parameter);
            }
            for t in near {
                let q = first(&piece.curve.evaluate(self.k, t, 0, t > a.min(b), false)?)?;
                let d = (q - p).length();
                if best.is_none_or(|(x, _)| d < x) {
                    let to = Extent1d::from_min_max(a.min(t), a.max(t));
                    let along = if t == a {
                        0.0
                    } else {
                        piece.curve.length(self.k, &to, ACCURACY)?
                    };
                    best = Some((d, (before + along).min(*end)));
                }
            }
            before = *end;
        }
        let (_, s) = best.ok_or_else(|| invalid("no edges to match to"))?;
        Ok((s / self.total()).clamp(0.0, 1.0))
    }

    /// The piece and its parameter at share `x` of the run's length.
    fn place(&self, x: f64) -> Result<(usize, f64)> {
        let x = if self.closed && !(0.0..=1.0).contains(&x) {
            x.rem_euclid(1.0)
        } else {
            x
        };
        let s = x * self.total();
        let last = self.pieces.len().saturating_sub(1);
        let i = self.ends.partition_point(|e| *e < s).min(last);
        let piece = self.pieces.get(i).ok_or_else(|| invalid("no edges"))?;
        let start = i
            .checked_sub(1)
            .and_then(|j| self.ends.get(j))
            .copied()
            .unwrap_or(0.0);
        let end = self.ends.get(i).copied().unwrap_or(start);
        let [a, b] = piece.ends;
        // the ends exactly: the search along the curve is to its accuracy only
        if s <= start {
            return Ok((i, a));
        }
        if s >= end {
            return Ok((i, b));
        }
        let along = if b < a { start - s } else { s - start };
        let t = piece
            .curve
            .find_parameter_at_arc_length(self.k, a, along)?
            .end_param;
        Ok((i, t.max(a.min(b)).min(a.max(b))))
    }

    fn point_at(&self, x: f64) -> Result<Vec3> {
        let (i, t) = self.place(x)?;
        let piece = self.pieces.get(i).ok_or_else(|| invalid("no edges"))?;
        let [a, b] = piece.ends;
        first(&piece.curve.evaluate(self.k, t, 0, t >= a.max(b), false)?)
    }

    /// The share of the run at fraction `f` of the boundary's parameter range.
    fn share(&self, f: f64) -> Result<f64> {
        let [a, b] = self.part;
        if a == b {
            return Err(invalid(
                "the whole of a run of edges that closes on itself (name the part of it)",
            ));
        }
        if !(f > 0.0) {
            return Ok(a);
        }
        if f >= 1.0 {
            return Ok(b);
        }
        let all = self.pace.natural_interval();
        let to = Extent1d::from_min_max(all.min(), all.evaluate(f));
        let along = self.pace.length(self.k, &to, ACCURACY)? / self.pace_length;
        Ok(a + (b - a) * along.min(1.0))
    }
}

/// The point an evaluation starts with.
fn first(d: &[Vec3]) -> Result<Vec3> {
    d.first()
        .copied()
        .ok_or_else(|| invalid("a curve that gave no point"))
}

impl Rim for EdgeRim<'_> {
    fn at(&self, f: f64) -> Result<RimPoint> {
        let (i, t) = self.place(self.share(f)?)?;
        let piece = self.pieces.get(i).ok_or_else(|| invalid("no edges"))?;
        let [a, b] = piece.ends;
        let d = piece.curve.evaluate(self.k, t, 1, t >= a.max(b), false)?;
        let point = first(&d)?;
        let guess = self.last.get().filter(|(at, _)| *at == i).map(|(_, uv)| uv);
        let (uv, mut partials) =
            super::continuity::foot_partials(self.k, piece.surface, point, guess)?
                .ok_or_else(|| invalid("an edge that is not on its face's surface"))?;
        self.last.set(Some((i, uv)));
        // the edge's own point: the surface's foot is within the edge's tolerance of it
        if let Some(p) = partials.first_mut().and_then(|r| r.first_mut()) {
            *p = point;
        }
        let into = piece.face_on_left.and_then(|left| {
            let [[_, sv, ..], [su, ..], ..] = partials;
            let run = d.get(1).copied()? * if b < a { -1.0 } else { 1.0 };
            let across = su.cross(sv).cross(run);
            Some(if left { across } else { -across })
        });
        RimPoint::of(partials, into)
    }

    fn breaks(&self) -> Vec<f64> {
        // where two edges join, by the boundary's parameter: found by halving, as the share runs
        // one way
        let [a, b] = self.part;
        let total = self.total();
        let mut out = Vec::new();
        let (lo, hi) = (a.min(b), a.max(b));
        let joints = self
            .ends
            .iter()
            .rev()
            .skip(1)
            .map(|joint| joint / total)
            // where a run that closes starts, it may turn a corner as well
            .chain(self.closed.then_some(0.0));
        let rounds: &[f64] = if self.closed {
            &[-1.0, 0.0, 1.0]
        } else {
            &[0.0]
        };
        for x in joints.flat_map(|x| rounds.iter().map(move |by| x + by)) {
            if !(x > lo && x < hi) {
                continue;
            }
            let (mut before, mut after) = (0.0, 1.0);
            for _ in 0..40 {
                let mid = 0.5 * (before + after);
                let Ok(at) = self.share(mid) else {
                    return Vec::new();
                };
                if (at < x) == (a < b) {
                    before = mid;
                } else {
                    after = mid;
                }
            }
            out.push(0.5 * (before + after));
        }
        out.sort_by(f64::total_cmp);
        out
    }

    fn degree(&self) -> usize {
        DEGREE
    }
}

#[cfg(test)]
mod tests;
