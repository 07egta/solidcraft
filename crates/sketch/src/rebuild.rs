//! Any curve of a sketch as one exact curve of the kernel, and a curve made again as a control
//! point spline in its place: a clean one (`sketch.spline.rebuild`), or the same one with an end
//! moved (`sketch.spline.align`).

use cad_values::{Seg2, Vec2};
use solidcraft_geom::prelude::*;
use solidcraft_kernel::api::record::brep::{Curve as Record, Frame};
use solidcraft_kernel::curves::Closing;

use crate::model::{ConstraintKind, CurveKind, Result, Sketch, SketchError};
use crate::{MAX_SPLINE_POINTS, Nurbs};

/// A control point spline to put in a curve's place: its control points in the curve's own
/// direction, its degree and its knots.
#[derive(Clone, Debug, PartialEq)]
pub struct RebuiltSpline {
    /// The control points; those of a closed spline each once.
    pub points: Vec<Vec2>,
    pub degree: u8,
    /// The knots of an open spline; `None` for even ones and for a closed one.
    pub nurbs: Option<Nurbs>,
    /// Closed smoothly over its control polygon.
    pub periodic: bool,
}

impl RebuiltSpline {
    /// The kernel's rebuilt spline as a sketch holds one. A smooth closed one on even knots is
    /// the sketch's closed control point spline; on others (or of a degree below the sketch's
    /// least for closed splines) it is the same curve cut open at its seam, which ends where it
    /// starts. `None` for a curve that is no spline, a closed one with weights, or one of more
    /// points than a sketch's may have.
    pub fn from_record(curve: &Record, closing: Closing) -> Option<RebuiltSpline> {
        if let Record::RationalSpline { knots, homogeneous } = curve
            && closing != Closing::Smooth
        {
            let weights: Vec<f64> = homogeneous.iter().map(|h| h[3]).collect();
            let points = homogeneous.iter().map(|[x, y, _, w]| (*w > 0.0).then(|| Vec2::new(x / w, y / w))).collect::<Option<Vec<_>>>()?;
            let degree = knots.len().checked_sub(points.len().checked_add(1)?)?;
            let degree = u8::try_from(degree).ok().filter(|d| (1..=cad_values::MAX_BEZIER_DEGREE as u8).contains(d))?;
            let nurbs = Some(Nurbs { knots: knots.clone(), weights });
            return (points.len() <= MAX_SPLINE_POINTS).then_some(RebuiltSpline { points, degree, nurbs, periodic: false });
        }
        let Record::Spline { knots, points } = curve else { return None };
        let degree = knots.len().checked_sub(points.len().checked_add(1)?)?;
        let flat: Vec<Vec2> = points.iter().map(|p| Vec2::new(p[0], p[1])).collect();
        let small = u8::try_from(degree).ok().filter(|d| (1..=cad_values::MAX_BEZIER_DEGREE as u8).contains(d))?;
        if closing != Closing::Smooth {
            let nurbs = if even(knots) { None } else { Some(Nurbs { knots: knots.clone(), weights: Vec::new() }) };
            return (flat.len() <= MAX_SPLINE_POINTS).then_some(RebuiltSpline { points: flat, degree: small, nurbs, periodic: false });
        }
        let distinct = flat.len().checked_sub(degree)?;
        if even(knots) && crate::validate_closed_control(distinct, small).is_ok() {
            return Some(RebuiltSpline { points: flat.get(..distinct)?.to_vec(), degree: small, nurbs: None, periodic: true });
        }
        let control: Vec<[f64; 2]> = flat.iter().map(|p| [p.x, p.y]).collect();
        let open = solidcraft_kernel::curves::spline(degree, knots, &control).ok()?;
        let open = solidcraft_kernel::curves::spline_clamped(&open, [0.0, 1.0]).ok()?;
        let mut points: Vec<Vec2> = solidcraft_kernel::curves::spline_control(&open).iter().map(|p| Vec2::new(p[0], p[1])).collect();
        // One point of the curve, reached from its two sides by different roundings.
        let first = *points.first()?;
        *points.last_mut()? = first;
        let nurbs = Some(Nurbs { knots: solidcraft_kernel::curves::spline_knots(&open), weights: Vec::new() });
        (points.len() <= MAX_SPLINE_POINTS).then_some(RebuiltSpline { points, degree: small, nurbs, periodic: false })
    }

    /// The same curve run the other way.
    fn reversed(mut self) -> RebuiltSpline {
        self.points.reverse();
        self.nurbs = self.nurbs.map(|n| n.reversed());
        self
    }
}

/// Whether the knots step evenly, those repeated at the ends apart.
fn even(knots: &[f64]) -> bool {
    let mut inner = knots.to_vec();
    inner.dedup();
    let (Some(first), Some(last)) = (inner.first(), inner.last()) else { return false };
    let step = (last - first) / inner.len().saturating_sub(1).max(1) as f64;
    // An interior knot twice makes a corner in what even knots would keep smooth.
    let repeated = knots.windows(2).filter(|w| matches!(w, [a, b] if a == b && a != first && a != last)).count();
    repeated == 0 && inner.windows(2).all(|w| matches!(w, [a, b] if ((b - a) - step).abs() <= 1e-9 * step.abs()))
}

impl Sketch {
    /// The whole of curve `ci` as one exact curve in the sketch's plane (z = 0) and the interval
    /// of its parameter it runs over, in the curve's stored direction. `None` for a curve whose
    /// points make none (no length, no radius).
    pub fn exact_record(&self, ci: usize) -> Option<(Record, [f64; 2])> {
        let kind = &self.curves.get(ci)?.kind;
        let flat = |p: Vec2| [p.x, p.y, 0.0];
        let turn = [0.0, std::f64::consts::TAU];
        match kind {
            CurveKind::Line { a, b } => {
                let (a, b) = (self.point(*a)?, self.point(*b)?);
                (a.dist(b) > 0.0).then_some((Record::Line { start: flat(a), end: flat(b) }, [0.0, 1.0]))
            }
            CurveKind::Circle { c, r } => {
                let frame = Frame { origin: flat(self.point(*c)?), x_axis: [1.0, 0.0, 0.0], y_axis: [0.0, 1.0, 0.0] };
                Some((Record::Circle { frame, radius: *r }, turn))
            }
            CurveKind::Arc { .. } => match self.line_or_arc_seg(ci)? {
                Seg2::Arc { center, radius, start, sweep } if radius > 0.0 && sweep > 0.0 => {
                    let frame = Frame { origin: flat(center), x_axis: [1.0, 0.0, 0.0], y_axis: [0.0, 1.0, 0.0] };
                    Some((Record::Circle { frame, radius }, [start, start + sweep]))
                }
                _ => None,
            },
            CurveKind::Ellipse { c, m, r } => {
                let c = self.point(*c)?;
                let major = self.point(*m)? - c;
                let x = major.normalized()?;
                let y = x.perp();
                let frame = Frame { origin: flat(c), x_axis: flat(x), y_axis: flat(y) };
                Some((Record::Ellipse { frame, radii: [major.len(), *r] }, turn))
            }
            CurveKind::Conic { a, b, apex, rho } => {
                let w = rho / (1.0 - rho).max(1e-9);
                let (a, x, b) = (self.point(*a)?, self.point(*apex)?, self.point(*b)?);
                let homogeneous = vec![[a.x, a.y, 0.0, 1.0], [x.x * w, x.y * w, 0.0, w], [b.x, b.y, 0.0, 1.0]];
                Some((Record::RationalSpline { knots: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], homogeneous }, [0.0, 1.0]))
            }
            CurveKind::Spline { pts, control: true, degree, periodic: false, nurbs, .. } => {
                let p: Vec<Vec2> = pts.iter().map(|i| self.point(*i)).collect::<Option<_>>()?;
                let least = p.len().checked_sub(1).filter(|n| *n > 0)?;
                let k = usize::from(*degree).clamp(1, least);
                let knots = match nurbs {
                    Some(n) => n.knots.clone(),
                    None => {
                        let spans = p.len() - k;
                        let inner = (1..spans).map(|i| i as f64 / spans as f64);
                        std::iter::repeat_n(0.0, k + 1).chain(inner).chain(std::iter::repeat_n(1.0, k + 1)).collect()
                    }
                };
                let over = [*knots.get(k)?, *knots.get(p.len())?];
                let weights = nurbs.as_ref().map(|n| n.weights.as_slice()).unwrap_or_default();
                if weights.is_empty() {
                    return Some((Record::Spline { knots, points: p.into_iter().map(flat).collect() }, over));
                }
                let homogeneous = p.iter().zip(weights).map(|(p, w)| [p.x * w, p.y * w, 0.0, *w]).collect();
                Some((Record::RationalSpline { knots, homogeneous }, over))
            }
            CurveKind::Spline { .. } => {
                let pieces: Vec<Vec<[f64; 2]>> = self
                    .exact_segs(ci)?
                    .iter()
                    .map(|seg| match seg {
                        Seg2::Line { a, b } => Some(vec![[a.x, a.y], [b.x, b.y]]),
                        Seg2::Cubic { p0, p1, p2, p3 } => Some([p0, p1, p2, p3].iter().map(|p| [p.x, p.y]).collect()),
                        Seg2::Bezier { n, p } => Some(p.get(..=usize::from(*n))?.iter().map(|p| [p.x, p.y]).collect()),
                        _ => None,
                    })
                    .collect::<Option<_>>()?;
                let record = solidcraft_kernel::curves::join_bezier_pieces(&pieces, 1e-9).ok()?;
                let (Record::Spline { knots, .. } | Record::RationalSpline { knots, .. }) = &record else { return None };
                let over = [*knots.first()?, *knots.last()?];
                Some((record, over))
            }
        }
    }

    /// Why curve `ci` cannot be made again in its place, when it cannot: something else makes it
    /// or follows it, and would undo or lose the change.
    fn rebuild_refusal(&self, ci: usize) -> Option<String> {
        let curve = self.curves.get(ci)?;
        let id = curve.id.as_str();
        let offset = self.is_freeform_offset_output(id)
            || self.is_linked_freeform_offset_source(id)
            || self.freeform_chain_offsets.iter().any(|o| o.sources.iter().any(|(source, _)| source == id))
            || self.offsets.iter().any(|o| o.sources.iter().any(|(source, _)| source == id) || o.owns_output(id));
        let why = if curve.link.is_some() {
            "a projected curve follows its source"
        } else if offset {
            "the curve is part of an offset"
        } else if self.patterns.iter().any(|p| p.contains(id)) {
            "the curve is part of a pattern"
        } else if curve.infinite {
            "an infinite line has no ends to rebuild between"
        } else if curve.spline_guide_owner().is_some() {
            "the line belongs to a spline, which it shapes"
        } else {
            return self.group_refusal(id);
        };
        Some(format!("{why}: rebuild a copy of it instead"))
    }

    /// Put `spline` in the place of curve `ci`, or beside it for `copy`. In its place it keeps the
    /// curve's id, its construction mark, its end points (and so what is joined there) and every
    /// constraint that a spline can hold; the curve's other points go, unless another curve uses
    /// them, with the constraints on them. A copy has points of its own and leaves the curve as it
    /// is.
    ///
    /// Returns the new curve's index and the ids of the constraints that went.
    pub fn place_rebuilt(&mut self, ci: usize, spline: RebuiltSpline, copy: bool) -> Result<(usize, Vec<String>)> {
        let curve = self.curves.get(ci).ok_or_else(|| SketchError::Unknown(format!("curve {ci}")))?;
        let (construction, turned) = (curve.construction, curve.reversed);
        if !copy && let Some(why) = self.rebuild_refusal(ci) {
            return Err(SketchError::Invalid(why));
        }
        // An arc drawn clockwise is stored the other way; a spline runs as it is drawn.
        let ends = curve.kind.ends().map(|(a, b)| if turned { (b, a) } else { (a, b) });
        let spline = if turned { spline.reversed() } else { spline };
        let last = spline.points.len().saturating_sub(1);
        let mut kept = vec![None; spline.points.len()];
        if let (false, false, Some((a, b))) = (copy, spline.periodic, ends) {
            // Of a closed curve's one end point, both are the same.
            for (at, p) in [(last, b), (0, a)] {
                if let Some(k) = kept.get_mut(at) {
                    *k = Some(p);
                }
            }
        }
        let made = self.add_spline_through(spline, &kept)?;
        if copy {
            if let Some(c) = self.curves.get_mut(made) {
                c.construction = construction;
            }
            return Ok((made, Vec::new()));
        }
        self.take_place(ci, made)
    }

    /// The side of curve `ci`, as it is stored, that is its `end` (its start, without) as drawn:
    /// an arc drawn clockwise is stored the other way.
    pub fn stored_side(&self, ci: usize, end: bool) -> bool {
        end != self.curves.get(ci).is_some_and(|c| c.reversed)
    }

    /// Put `spline`, curve `ci` with one end moved (its end with `at_end`, else its start; the
    /// spline and the end as the curve is stored), in the curve's place. The moved end joins the
    /// point `onto`, or gets a point of its own where none is given; the old one stays where
    /// another curve uses it. A control point that has not moved keeps its point, with what is
    /// constrained there. The Tangent and Curvature constraints that held the end to a curve it no
    /// longer meets go.
    ///
    /// Returns the curve's index and the ids of the constraints that went.
    pub fn place_aligned(&mut self, ci: usize, spline: RebuiltSpline, at_end: bool, onto: Option<usize>) -> Result<(usize, Vec<String>)> {
        /// How far (mm) a control point the move left alone may be from its point, by rounding.
        const STILL: f64 = 1e-9;
        let curve = self.curves.get(ci).ok_or_else(|| SketchError::Unknown(format!("curve {ci}")))?;
        if let Some(why) = self.rebuild_refusal(ci) {
            return Err(SketchError::Invalid(why));
        }
        let (a, b) = curve.kind.ends().ok_or_else(|| SketchError::Invalid("a closed curve has no end to move".into()))?;
        let mut kept: Vec<Option<usize>> = match &curve.kind {
            CurveKind::Spline { pts, control: true, .. } if pts.len() == spline.points.len() => {
                let still = |(p, at): (&usize, &Vec2)| self.point(*p).filter(|q| q.dist(*at) <= STILL).map(|_| *p);
                pts.iter().zip(&spline.points).map(still).collect()
            }
            _ => vec![None; spline.points.len()],
        };
        let last = kept.len().saturating_sub(1);
        let (moved, left, held, stays) = if at_end { (last, b, 0, a) } else { (0, a, last, b) };
        for (at, p) in [(held, Some(stays)), (moved, onto)] {
            if let Some(k) = kept.get_mut(at) {
                *k = p;
            }
        }
        let spline = if curve.reversed {
            kept.reverse();
            spline.reversed()
        } else {
            spline
        };
        // The curves the end was tangent to or had the curvature of, by constraint.
        let met: Vec<(String, usize)> = self
            .constraints
            .iter()
            .filter_map(|c| match c.kind {
                ConstraintKind::Tangent { a, b } | ConstraintKind::Smooth { a, b } if a == ci || b == ci => {
                    let other = if a == ci { b } else { a };
                    self.smooth_ends(ci, other).filter(|(own, _)| *own == left).map(|_| (c.id.clone(), other))
                }
                _ => None,
            })
            .collect();
        let made = self.add_spline_through(spline, &kept)?;
        let apart: Vec<String> =
            met.into_iter().filter(|(_, other)| self.smooth_ends(made, *other).is_none()).map(|(constraint, _)| constraint).collect();
        self.constraints.retain(|c| !apart.contains(&c.id));
        let (made, mut gone) = self.take_place(ci, made)?;
        gone.extend(apart);
        Ok((made, gone))
    }

    /// A new control point spline whose control points are the sketch's points `kept` where one is
    /// given, and new points elsewhere; one that ends where it starts ends on its first point.
    fn add_spline_through(&mut self, spline: RebuiltSpline, kept: &[Option<usize>]) -> Result<usize> {
        let RebuiltSpline { points, degree, nurbs, periodic } = spline;
        let last = points.len().saturating_sub(1);
        let shut = !periodic && points.first() == points.last();
        let mut pts: Vec<usize> = Vec::with_capacity(points.len());
        for (i, at) in points.iter().enumerate() {
            let shared = pts.first().copied().filter(|_| i == last && shut);
            pts.push(match kept.get(i).copied().flatten().or(shared) {
                Some(p) => p,
                None => self.add_point(*at, None)?,
            });
        }
        self.add_curve(CurveKind::Spline { pts, control: true, degree, periodic, nurbs, handles: Vec::new() }, None)
    }

    /// The shape of curve `made`, the sketch's last, put in the place of curve `ci`, which keeps
    /// its id and its construction mark. The points only the old shape used go with the
    /// constraints on them, and so do the constraints a spline cannot hold.
    fn take_place(&mut self, ci: usize, made: usize) -> Result<(usize, Vec<String>)> {
        let curve = self.curves.get(ci).ok_or_else(|| SketchError::Unknown(format!("curve {ci}")))?;
        let (id, old) = (curve.id.clone(), curve.kind.point_ids());
        // The new curve's shape goes into the old one's place, so what names the curve still does.
        let kind = self.curves.pop().map(|c| c.kind).ok_or_else(|| SketchError::Unknown(format!("curve {made}")))?;
        let before: Vec<String> = self.constraints.iter().map(|c| c.id.clone()).collect();
        if let Some(c) = self.curves.get_mut(ci) {
            c.kind = kind;
            c.reversed = false;
        }
        self.prune_equations(&std::collections::BTreeSet::from([id.clone()]));
        let gone: Vec<bool> = self.constraints.iter().map(|c| c.kind.indices().1.contains(&ci) && !self.holds_on_spline(&c.kind)).collect();
        let mut at = 0;
        self.constraints.retain(|_| {
            at += 1;
            !gone.get(at - 1).copied().unwrap_or(false)
        });
        let guides: Vec<usize> =
            self.curves.iter().enumerate().filter(|(_, c)| c.spline_guide_owner() == Some(id.as_str())).map(|(i, _)| i).collect();
        if !guides.is_empty() {
            self.drop_curves(&guides);
        }
        // The origin (point 0) is never removed.
        let mut loose: Vec<usize> = old.into_iter().filter(|p| *p != 0 && !self.point_used_by_curve(*p)).collect();
        loose.sort_unstable();
        loose.dedup();
        if !loose.is_empty() {
            self.keep_ties_through(&loose);
            self.remove_points(&loose);
        }
        let left: std::collections::BTreeSet<&str> = self.constraints.iter().map(|c| c.id.as_str()).collect();
        let lost = before.into_iter().filter(|c| !left.contains(c.as_str())).collect();
        let made = self.curve_index(&id).ok_or(SketchError::Unknown(id))?;
        Ok((made, lost))
    }

    /// Whether a constraint that names a curve that is now a spline still means something.
    fn holds_on_spline(&self, kind: &ConstraintKind) -> bool {
        // Equal compares lengths of lines or radii: a spline has neither.
        !matches!(kind, ConstraintKind::Equal { .. }) && self.validate(kind).is_ok()
    }
}
