//! The limit surface as bicubic patches, one a quad of the refined cage, and the nearest point of
//! it.
//!
//! A quad's patch has the control points of Loop and Schaefer, "Approximating Catmull–Clark
//! subdivision surfaces with bicubic patches" (2008): where the surface is one bicubic patch (four
//! quads at each corner, and beside a crease or boundary with two a side or a square corner) it is
//! that patch, and elsewhere it meets the limit surface at the quad's corners, facing as it does
//! there, and its neighbours' patches along its sides. The cage is refined first, so such quads are a small part of a face
//! and the difference there is small against the face's own bend.

use cad_geom::simplify::MeshDistance;
use solidcore_kernel::math::det;
use solidcore_kernel::Vec3;

use super::net::{add, at, turned, Net, Refined, Rule, NONE};
use super::unit;

/// Newton steps to a foot point on one patch.
const FOOT_STEPS: usize = 12;

/// Patches a foot point may move on to from the first.
const FOOT_HOPS: usize = 8;

/// A bicubic Bézier patch's control points, U fastest.
type Patch = [Vec3; 16];

/// The limit surface of a refined cage with its control points in one place.
#[derive(Clone, Debug)]
pub(super) struct Patches<'a> {
    net: &'a Net,
    patches: Vec<Patch>,
    /// The quads' corners on the surface, two triangles a quad.
    facets: MeshDistance,
}

/// A point of the limit surface: a quad of the refined cage and where on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Foot {
    pub(super) quad: u32,
    /// From the quad's first corner towards its second, and towards its last.
    pub(super) uv: [f64; 2],
    pub(super) point: Vec3,
    pub(super) distance: f64,
}

fn values(p: Vec3) -> cad_values::Vec3 {
    cad_values::Vec3::new(p.x, p.y, p.z)
}

/// What `nearest` finds for `p` no farther than `hint`, a point of what it searches: the search
/// ends sooner with a bound, and finds the same.
pub(super) fn hinted<T>(
    p: Vec3,
    hint: Option<Vec3>,
    nearest: impl Fn(f64) -> Option<T>,
) -> Option<T> {
    // (a little past the hint: the search wants a point closer than its bound)
    let bound = hint.map(|q| (q - p).length() * (1.0 + 1e-9));
    bound.and_then(&nearest).or_else(|| nearest(f64::INFINITY))
}

/// The control point at each corner of a patch, the ones next to it along the sides to the next
/// and to the previous corner, and the one inside.
const CORNERS: [[usize; 4]; 4] = [[0, 1, 4, 5], [3, 7, 2, 6], [15, 14, 11, 10], [12, 8, 13, 9]];

impl<'a> Patches<'a> {
    /// The patches of `refined` with its own control points at `controls` and their limits at
    /// `limits`.
    pub(super) fn new(refined: &'a Refined, controls: &[Vec3], limits: &[Vec3]) -> Self {
        let net = &refined.net;
        // the point inside at each corner of each quad
        let mut inside: Vec<[Vec3; 4]> = net
            .faces
            .iter()
            .map(|quad| {
                let mut out = [Vec3::ZERO; 4];
                for (slot, &v) in out.iter_mut().zip(quad) {
                    if let Some((_, next, far, last)) = turned(quad, v) {
                        let n = match net.rule_of(v) {
                            Rule::Smooth | Rule::Dart(_) => net.valence(v) as f64,
                            Rule::Crease(_) | Rule::Corner => 4.0,
                        };
                        let ends = (at(controls, next) + at(controls, last)) * 2.0;
                        *slot = (at(controls, v) * n + ends + at(controls, far)) / (n + 5.0);
                    }
                }
                out
            })
            .collect();
        let normals = level(net, controls, limits, &mut inside);
        // a dart's limit is not the mean of the points inside around it: they move with it
        let shifts: Vec<Vec3> = (0u32..)
            .zip(&net.rules)
            .map(|(v, rule)| {
                if !matches!(rule, Rule::Dart(_)) {
                    return Vec3::ZERO;
                }
                let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                for (f, quad) in net.faces_at(v) {
                    sum += inside_at(&inside, f, quad, v);
                    count += 1.0;
                }
                at(limits, v) - sum / f64::max(count, 1.0)
            })
            .collect();
        // the points of each edge next to its two ends
        let along: Vec<[Vec3; 2]> = net
            .sides
            .iter()
            .map(|side| {
                side.ends.map(|v| {
                    let curve = matches!(net.rule_of(v), Rule::Crease(_) | Rule::Corner);
                    if side.sharp && curve {
                        return (at(controls, v) * 2.0 + at(controls, side.other(v))) / 3.0;
                    }
                    let [f, g] = side.faces.map(|f| {
                        let quad = net.faces.get(f as usize).map_or(&[][..], Vec::as_slice);
                        inside_at(&inside, f, quad, v)
                    });
                    let point = (f + g) * 0.5 + at(&shifts, v);
                    let normal = at(&normals, v);
                    point - normal * normal.dot(point - at(limits, v))
                })
            })
            .collect();
        let mut sides_of = net.sides_of.iter();
        let mut patches = Vec::new();
        for (quad, inside) in net.faces.iter().zip(&inside) {
            let mut sides = [NONE; 4];
            for (slot, &side) in sides.iter_mut().zip(sides_of.by_ref()) {
                *slot = side;
            }
            let near = |side: u32, v: u32| -> Vec3 {
                let ends = net.sides.get(side as usize).map(|s| s.ends);
                let points = along.get(side as usize).copied().unwrap_or([Vec3::ZERO; 2]);
                if ends.is_some_and(|[a, _]| a == v) {
                    points[0]
                } else {
                    points[1]
                }
            };
            let [a, b, c, d] = sides;
            let mut patch = [Vec3::ZERO; 16];
            for (((&v, places), next), (previous, &inside)) in quad
                .iter()
                .zip(CORNERS)
                .zip([a, b, c, d])
                .zip([d, a, b, c].into_iter().zip(inside))
            {
                let points = [
                    at(limits, v),
                    near(next, v),
                    near(previous, v),
                    inside + at(&shifts, v),
                ];
                for (place, point) in places.into_iter().zip(points) {
                    if let Some(slot) = patch.get_mut(place) {
                        *slot = point;
                    }
                }
            }
            patches.push(patch);
        }
        let mut triangles = Vec::new();
        for quad in &net.faces {
            if let [a, b, c, d] = *quad.as_slice() {
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            }
        }
        let corners = limits.iter().map(|&p| values(p)).collect();
        Self {
            net,
            patches,
            facets: MeshDistance::over(corners, triangles),
        }
    }

    /// The patches, in the order of the refined cage's quads.
    pub(super) fn patches(&self) -> &[Patch] {
        &self.patches
    }

    /// The point of a quad's two flat triangles at `uv`.
    pub(super) fn flat(&self, quad: u32, [u, v]: [f64; 2]) -> Option<Vec3> {
        let patch = self.patches.get(quad as usize)?;
        let (a, far) = (patch[0], patch[15] - patch[0]);
        Some(if v <= u {
            a + (patch[3] - a) * (u - v) + far * v
        } else {
            a + (patch[12] - a) * (v - u) + far * u
        })
    }

    /// The point of the surface nearest `p`, from the nearest of the quads' flat triangles: a
    /// point of the surface in any case, so its distance is never less than the surface's.
    /// `hint` is a point of those triangles, to look no farther than; the nearest one replaces it.
    pub(super) fn nearest(&self, p: Vec3, hint: &mut Option<Vec3>) -> Option<Foot> {
        let hit = hinted(p, *hint, |within| self.facets.nearest(values(p), within))?;
        let quad = (hit.triangle >> 1) as u32;
        let near = Vec3::new(hit.point.x, hit.point.y, hit.point.z);
        *hint = Some(near);
        let mut best = self.foot(quad, self.place(quad, hit.triangle & 1 == 1, near)?, p)?;
        let mut from = best;
        for _ in 0..FOOT_HOPS {
            // a foot on a side the surface goes on past: look there
            let Some(next) = self
                .beyond(&from, p)
                .and_then(|(quad, uv)| self.foot(quad, uv, p))
            else {
                break;
            };
            if next.distance >= best.distance {
                break;
            }
            best = next;
            from = next;
        }
        Some(best)
    }

    /// Where on a quad the point `near` of one of its two flat triangles is.
    fn place(&self, quad: u32, second: bool, near: Vec3) -> Option<[f64; 2]> {
        let patch = self.patches.get(quad as usize)?;
        let (a, far) = (patch[0], patch[15] - patch[0]);
        let side = if second { patch[12] } else { patch[3] } - a;
        let offset = near - a;
        // offset = s side + t far
        let (ss, sf, ff) = (side.dot(side), side.dot(far), far.dot(far));
        let (os, of) = (offset.dot(side), offset.dot(far));
        let whole = ss * ff - sf * sf;
        let (s, t) = if whole > 0.0 {
            ((os * ff - of * sf) / whole, (of * ss - os * sf) / whole)
        } else {
            (0.0, 0.0)
        };
        let [along, both] = [s + t, t].map(|x| {
            if x.is_finite() {
                x.clamp(0.0, 1.0)
            } else {
                0.5
            }
        });
        Some(if second { [both, along] } else { [along, both] })
    }

    /// The nearest point of a quad's patch to `p` that Newton's steps from `uv` find, the best
    /// of those met.
    fn foot(&self, quad: u32, uv: [f64; 2], p: Vec3) -> Option<Foot> {
        let patch = self.patches.get(quad as usize)?;
        let [mut u, mut v] = uv;
        let mut best: Option<Foot> = None;
        for _ in 0..FOOT_STEPS {
            let at = evaluate(patch, u, v);
            let away = at.point - p;
            let distance = away.length();
            if best.is_none_or(|held| distance < held.distance) {
                best = Some(Foot {
                    quad,
                    uv: [u, v],
                    point: at.point,
                    distance,
                });
            } else {
                break;
            }
            let Some([du, dv]) = step(&at, away, [u, v]) else {
                break;
            };
            let next = [(u + du).clamp(0.0, 1.0), (v + dv).clamp(0.0, 1.0)];
            if (next[0] - u).abs().max((next[1] - v).abs()) < 1e-9 {
                break;
            }
            [u, v] = next;
        }
        best.filter(|foot| foot.distance.is_finite())
    }

    /// The quad across the side a foot is on, and the foot's place there, when the distance falls
    /// that way.
    fn beyond(&self, foot: &Foot, p: Vec3) -> Option<(u32, [f64; 2])> {
        let patch = self.patches.get(foot.quad as usize)?;
        let [u, v] = foot.uv;
        let at = evaluate(patch, u, v);
        let away = at.point - p;
        let (gu, gv) = (at.du.dot(away), at.dv.dot(away));
        // each side: how the distance falls past it, and how far along the side the foot is
        let sides = [
            (v == 0.0, gv, u),
            (u == 1.0, -gu, v),
            (v == 1.0, -gv, 1.0 - u),
            (u == 0.0, gu, 1.0 - v),
        ];
        let (side, along) = (0usize..)
            .zip(sides)
            .filter(|&(_, (on, falls, _))| on && falls > 0.0)
            .max_by(|(_, (_, a, _)), (_, (_, b, _))| a.total_cmp(b))
            .map(|(side, (.., along))| (side, along))?;
        let edge = *self.net.sides_of.get(foot.quad as usize * 4 + side)?;
        let edge = self.net.sides.get(edge as usize)?;
        let [f, g] = edge.faces;
        let other = if f == foot.quad { g } else { f };
        let quad = self.net.faces.get(other as usize)?;
        // the neighbour runs along it the other way, from this quad's next corner
        let own = self.net.faces.get(foot.quad as usize)?;
        let end = *own.get(if side == 3 { 0 } else { side + 1 })?;
        let t = 1.0 - along;
        let uv = match quad.iter().position(|&w| w == end)? {
            0 => [t, 0.0],
            1 => [1.0, t],
            2 => [1.0 - t, 1.0],
            _ => [0.0, 1.0 - t],
        };
        Some((other, uv))
    }
}

/// The point inside patch `f` at its corner `v`.
/// How often the points around a vertex are drawn to the tangent plane: more pulls them far apart
/// where an even number of quads meet.
const LEVELLED: usize = 3;

/// The normal of the limit surface at each smooth vertex with other than four quads, zero at the
/// others. The points `inside` the quads around such a vertex are moved so that the middles between
/// neighbours lie about in its tangent plane, as they do where four quads meet.
fn level(net: &Net, controls: &[Vec3], limits: &[Vec3], inside: &mut [[Vec3; 4]]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; limits.len()];
    for ((v, &limit), slot) in (0u32..).zip(limits).zip(&mut normals) {
        let n = net.valence(v);
        if net.rule_of(v) != Rule::Smooth || n == 4 || n < 3 {
            continue;
        }
        let Some((first, _)) = net.sides_at(v).next() else {
            continue;
        };
        let fan = net.fan(v, first);
        let normal = normal_of(&fan, controls);
        *slot = normal;
        // the quads in the order of the fan, and which of their corners is at the vertex
        let quad = |&(side, _): &(u32, u32)| {
            net.faces_at(v).find_map(|(f, quad)| {
                let (_, next, ..) = turned(quad, v)?;
                let corner = quad.iter().position(|&w| w == v)?;
                (next == side).then_some((f as usize, corner))
            })
        };
        let around: Vec<(usize, usize)> = fan.iter().filter_map(quad).collect();
        let place = |&(f, c): &(usize, usize)| inside.get(f)?.get(c).copied();
        let places = around.iter().filter_map(place);
        let mut heights: Vec<f64> = places.map(|p| normal.dot(p - limit)).collect();
        for _ in 0..LEVELLED {
            let next = heights.iter().cycle().skip(1);
            let middles: Vec<f64> = heights
                .iter()
                .zip(next)
                .map(|(a, b)| 0.5 * (a + b))
                .collect();
            let before = middles.iter().cycle().skip(n - 1);
            for ((height, a), b) in heights.iter_mut().zip(&middles).zip(before) {
                *height -= 0.5 * (a + b);
            }
        }
        for (&(f, c), height) in around.iter().zip(heights) {
            if let Some(p) = inside.get_mut(f).and_then(|four| four.get_mut(c)) {
                *p += normal * (height - normal.dot(*p - limit));
            }
        }
    }
    normals
}

/// The normal of the limit surface at a smooth vertex with the edge ends and far corners `fan`
/// around it: the subdivision's own tangents there.
fn normal_of(fan: &[(u32, u32)], controls: &[Vec3]) -> Vec3 {
    let turn = std::f64::consts::TAU / fan.len() as f64;
    let c = det::cos(turn);
    let share = 1.0 + c + det::cos(0.5 * turn) * (2.0 * (9.0 + c)).sqrt();
    let (mut one, mut two) = (Vec3::ZERO, Vec3::ZERO);
    for (i, &(side, far)) in fan.iter().enumerate() {
        let (here, next) = (i as f64 * turn, (i + 1) as f64 * turn);
        let (side, far) = (at(controls, side), at(controls, far));
        one += side * (share * det::cos(here)) + far * (det::cos(here) + det::cos(next));
        two += side * (share * det::sin(here)) + far * (det::sin(here) + det::sin(next));
    }
    unit(one.cross(two))
}

fn inside_at(inside: &[[Vec3; 4]], f: u32, quad: &[u32], v: u32) -> Vec3 {
    let corner = quad.iter().position(|&w| w == v);
    let points = inside.get(f as usize);
    corner
        .and_then(|c| points?.get(c).copied())
        .unwrap_or(Vec3::ZERO)
}

/// A point of a patch with its first and second derivatives.
#[derive(Clone, Copy, Debug)]
pub(super) struct Local {
    pub(super) point: Vec3,
    pub(super) du: Vec3,
    pub(super) dv: Vec3,
    duu: Vec3,
    duv: Vec3,
    dvv: Vec3,
}

/// The cubic Bernstein polynomials at `t`, and their first and second derivatives.
fn bernstein(t: f64) -> [[f64; 4]; 3] {
    let s = 1.0 - t;
    [
        [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t],
        [
            -3.0 * s * s,
            3.0 * s * (s - 2.0 * t),
            3.0 * t * (2.0 * s - t),
            3.0 * t * t,
        ],
        [6.0 * s, 6.0 * (t - 2.0 * s), 6.0 * (s - 2.0 * t), 6.0 * t],
    ]
}

/// A patch at `(u, v)`.
pub(super) fn evaluate(patch: &Patch, u: f64, v: f64) -> Local {
    let ([bu, bu1, bu2], [bv, bv1, bv2]) = (bernstein(u), bernstein(v));
    let mut out = Local {
        point: Vec3::ZERO,
        du: Vec3::ZERO,
        dv: Vec3::ZERO,
        duu: Vec3::ZERO,
        duv: Vec3::ZERO,
        dvv: Vec3::ZERO,
    };
    let mut points = patch.iter();
    for ((b, b1), b2) in bv.into_iter().zip(bv1).zip(bv2) {
        let (mut row, mut row1, mut row2) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        for (((&p, a), a1), a2) in points.by_ref().take(4).zip(bu).zip(bu1).zip(bu2) {
            add(&mut row, p, a);
            add(&mut row1, p, a1);
            add(&mut row2, p, a2);
        }
        add(&mut out.point, row, b);
        add(&mut out.du, row1, b);
        add(&mut out.dv, row, b1);
        add(&mut out.duu, row2, b);
        add(&mut out.duv, row1, b1);
        add(&mut out.dvv, row, b2);
    }
    out
}

/// The step in `(u, v)` from `uv` to where the distance's square, by its value, slope and bend
/// there, is least on the unit square. The bend of the surface is left out where the square with
/// it has no least point.
fn step(at: &Local, away: Vec3, [u, v]: [f64; 2]) -> Option<[f64; 2]> {
    let (gu, gv) = (at.du.dot(away), at.dv.dot(away));
    // a side the distance falls past holds the foot on it
    let held = |x: f64, g: f64| (x <= 0.0 && g > 0.0) || (x >= 1.0 && g < 0.0);
    let (uu, uv, vv) = (at.du.dot(at.du), at.du.dot(at.dv), at.dv.dot(at.dv));
    let bent = (
        uu + at.duu.dot(away),
        uv + at.duv.dot(away),
        vv + at.dvv.dot(away),
    );
    let one = |g: f64, bent: f64, flat: f64| {
        let by = if bent > 0.1 * flat { bent } else { flat };
        (by > 0.0).then(|| -g / by)
    };
    let step = match (held(u, gu), held(v, gv)) {
        (true, true) => return None,
        (true, false) => [0.0, one(gv, bent.2, vv)?],
        (false, true) => [one(gu, bent.0, uu)?, 0.0],
        (false, false) => {
            let solve = |(a, b, c): (f64, f64, f64)| {
                let whole = a * c - b * b;
                (a > 0.0 && whole > 1e-9 * uu * vv)
                    .then(|| [(b * gv - c * gu) / whole, (b * gu - a * gv) / whole])
            };
            solve(bent).or_else(|| solve((uu, uv, vv)))?
        }
    };
    step.iter().all(|x| x.is_finite()).then_some(step)
}
