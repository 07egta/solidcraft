//! What a mesh asks of the limit surface: its creases, boundaries and corners, samples of its
//! facets, and which point of the mesh each sample of the surface is drawn to.
//!
//! A sample is drawn to its nearest point by the distance to the mesh's plane there, so the
//! surface may slide along the mesh (tangent distance minimisation; Marinov and Kobbelt,
//! "Optimization methods for scattered data approximation with subdivision surfaces", 2005), and
//! by a small share of its move along the plane, which bounds one round's slide and costs
//! nothing once the samples rest. A sample on a crease is drawn to the mesh's nearest crease,
//! along which it may slide in the same way.

use cad_geom::simplify::MeshDistance;
use solidcore_kernel::{Result, Vec3};

use super::super::{Ask, SourceMesh};
use super::net::{add, at, Net, Rule};
use super::patches::hinted;

/// How often a loop over samples asks whether to go on.
pub(super) const ASK_EVERY: usize = 1 << 12;

/// The cosine of the turn at which a crease of the mesh has a corner: 30 degrees.
const CORNER_COSINE: f64 = 0.866_025_403_784_438_6;

/// The most samples across a facet.
const MOST_ACROSS: f64 = 200.0;

/// A quadratic form `y ↦ even |y|² + along (way · y)²`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Form {
    pub(super) even: f64,
    pub(super) along: f64,
    pub(super) way: Vec3,
}

impl Form {
    pub(super) const NONE: Self = Self {
        even: 0.0,
        along: 0.0,
        way: Vec3::ZERO,
    };

    /// Half its gradient at `y`.
    pub(super) fn of(&self, y: Vec3) -> Vec3 {
        let way = self.way;
        let along = self.along * (way.x * y.x + way.y * y.y + way.z * y.z);
        let mut out = Vec3::ZERO;
        add(&mut out, y, self.even);
        add(&mut out, way, along);
        out
    }
}

/// How a sample is drawn: the form of its move, and half the gradient where it is now.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pull {
    pub(super) form: Form,
    pub(super) force: Vec3,
}

impl Pull {
    pub(super) const NONE: Self = Self {
        form: Form::NONE,
        force: Vec3::ZERO,
    };

    /// To a surface, `away` the way from its nearest point, `normal` the surface's there (zero:
    /// not known). Off the surface the distance grows along `away`, which at an edge of the mesh
    /// is neither facet's normal.
    pub(super) fn to_surface(away: Vec3, normal: Vec3, near: f64, weight: f64, slide: f64) -> Self {
        let way = away
            .length_and_unit()
            .filter(|&(distance, _)| distance > near)
            .map_or(normal, |(_, way)| way);
        let form = if way == Vec3::ZERO {
            Form {
                even: weight,
                along: 0.0,
                way,
            }
        } else {
            Form {
                even: weight * slide,
                along: weight,
                way,
            }
        };
        let across = if way == Vec3::ZERO {
            away
        } else {
            way * way.dot(away)
        };
        Self {
            form,
            force: across * weight,
        }
    }

    /// To a curve of unit direction `along` at the nearest point; `away` has a part along it
    /// where the curve ends or turns, and there the distance is the one to that point.
    fn to_curve(away: Vec3, along: Vec3, near: f64, weight: f64, slide: f64) -> Self {
        let part = along.dot(away);
        if part.abs() > near {
            return Self {
                form: Form {
                    even: weight,
                    along: 0.0,
                    way: Vec3::ZERO,
                },
                force: away * weight,
            };
        }
        Self {
            form: Form {
                even: weight * (1.0 + slide),
                along: -weight,
                way: along,
            },
            force: (away - along * part) * weight,
        }
    }
}

/// Straight edges of a mesh, and the nearest point of them.
#[derive(Clone, Debug)]
struct Edges {
    nearest: MeshDistance,
    ways: Vec<Vec3>,
}

impl Edges {
    /// None without an edge.
    fn new(source: &SourceMesh, open: bool) -> Option<Self> {
        let ends: Vec<[usize; 2]> = source
            .edges
            .iter()
            .filter(|e| e.sharp && open == e.facets.iter().any(Option::is_none))
            .map(|e| e.ends)
            .collect();
        if ends.is_empty() {
            return None;
        }
        let point = |i: usize| source.points.get(i).copied().unwrap_or(Vec3::ZERO);
        let ways = ends
            .iter()
            .map(|&[a, b]| unit(point(b) - point(a)))
            .collect();
        // an edge is a triangle with one corner twice
        let triangles = ends
            .iter()
            .map(|&[a, b]| [a as u32, b as u32, b as u32])
            .collect();
        let points = source.points.iter().map(|&p| p.into()).collect();
        Some(Self {
            nearest: MeshDistance::over(points, triangles),
            ways,
        })
    }

    /// The nearest point and the direction of its edge.
    fn nearest(&self, p: Vec3, hint: &mut Option<Vec3>) -> Option<(Vec3, Vec3)> {
        let hit = hinted(p, *hint, |within| self.nearest.nearest(p.into(), within))?;
        let point = Vec3::from(hit.point);
        *hint = Some(point);
        Some((point, self.ways.get(hit.triangle).copied()?))
    }
}

/// The unit vector along `v`, zero for none.
pub(super) fn unit(v: Vec3) -> Vec3 {
    v.length_and_unit().map_or(Vec3::ZERO, |(_, way)| way)
}

/// The creases, boundaries and corners of a mesh.
#[derive(Clone, Debug)]
pub(super) struct Features {
    open: Option<Edges>,
    inner: Option<Edges>,
    /// The points where they end, branch or turn, each a triangle of no size.
    corners: MeshDistance,
}

/// What a vertex of the refined cage follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Follows {
    /// The mesh's facets.
    Surface,
    /// Its creases.
    Crease,
    /// Its boundary.
    Boundary,
    /// Nothing: a pinned corner.
    Nothing,
}

impl Features {
    pub(super) fn new(source: &SourceMesh) -> Self {
        Self {
            open: Edges::new(source, true),
            inner: Edges::new(source, false),
            corners: corners(source),
        }
    }

    /// What each vertex of `net` follows. A crease the mesh has no counterpart of follows its
    /// facets.
    pub(super) fn followed(&self, net: &Net) -> Vec<Follows> {
        (0u32..)
            .zip(&net.rules)
            .map(|(v, rule)| match rule {
                Rule::Smooth | Rule::Dart(_) => Follows::Surface,
                Rule::Corner => Follows::Nothing,
                Rule::Crease(_) => {
                    let open = net.sides_at(v).any(|(_, side)| side.open());
                    match (open, &self.open, &self.inner) {
                        (true, Some(_), _) => Follows::Boundary,
                        (false, _, Some(_)) => Follows::Crease,
                        _ => Follows::Surface,
                    }
                }
            })
            .collect()
    }

    /// The pull of a sample at `p` on a crease or boundary.
    pub(super) fn pull(
        &self,
        follows: Follows,
        p: Vec3,
        [near, weight, slide]: [f64; 3],
        hint: &mut Option<Vec3>,
    ) -> Option<Pull> {
        let edges = match follows {
            Follows::Crease => self.inner.as_ref(),
            Follows::Boundary => self.open.as_ref(),
            Follows::Surface | Follows::Nothing => None,
        }?;
        let (q, way) = edges.nearest(p, hint)?;
        Some(Pull::to_curve(p - q, way, near, weight, slide))
    }

    /// Where the corners of a cage are pinned: each to the nearest corner of the mesh, no
    /// farther than half its shortest edge, and of several with the same one the nearest. One
    /// with no such corner is pinned to the nearest point of the mesh's boundary, creases or
    /// facets, whichever its edges follow.
    pub(super) fn pins(
        &self,
        source: &SourceMesh,
        net: &Net,
        points: &[Vec3],
    ) -> Vec<Option<Vec3>> {
        let mut pins = vec![None; points.len()];
        let ids: Vec<u32> = (0u32..)
            .zip(&net.rules)
            .filter(|(_, rule)| **rule == Rule::Corner)
            .map(|(v, _)| v)
            .collect();
        let mut pairs: Vec<(usize, f64, u32, Vec3)> = Vec::new();
        for &v in &ids {
            let p = at(points, v);
            let reach = net
                .sides_at(v)
                .map(|(_, side)| 0.5 * (at(points, side.other(v)) - p).length())
                .fold(f64::INFINITY, f64::min);
            if let Some(hit) = self.corners.nearest(p.into(), reach) {
                pairs.push((hit.triangle, hit.distance, v, hit.point.into()));
            }
        }
        pairs.sort_by(|a, b| (a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))).then(a.2.cmp(&b.2)));
        pairs.dedup_by_key(|pair| pair.0);
        for (_, _, v, corner) in pairs {
            if let Some(pin) = pins.get_mut(v as usize) {
                *pin = Some(corner);
            }
        }
        for v in ids {
            let p = at(points, v);
            let open = net.sides_at(v).any(|(_, side)| side.open());
            let sharp = net.sides_at(v).any(|(_, side)| side.sharp);
            let edges = match (open, sharp) {
                (true, _) => self.open.as_ref(),
                (false, true) => self.inner.as_ref(),
                (false, false) => None,
            };
            if let Some(pin) = pins.get_mut(v as usize) {
                if pin.is_none() {
                    let on_edge = edges.and_then(|e| e.nearest(p, &mut None));
                    let on_facet = || source.nearest(p, f64::INFINITY).map(|hit| hit.point);
                    *pin = Some(on_edge.map(|(q, _)| q).or_else(on_facet).unwrap_or(p));
                }
            }
        }
        pins
    }
}

/// The points where a mesh's creases end, branch or turn.
fn corners(source: &SourceMesh) -> MeshDistance {
    let mut ends: Vec<(usize, usize)> = source
        .edges
        .iter()
        .filter(|e| e.sharp)
        .flat_map(|e| [(e.ends[0], e.ends[1]), (e.ends[1], e.ends[0])])
        .collect();
    ends.sort_unstable();
    let point = |i: usize| source.points.get(i).copied().unwrap_or(Vec3::ZERO);
    let mut out: Vec<cad_values::Vec3> = Vec::new();
    for group in ends.chunk_by(|a, b| a.0 == b.0) {
        let straight = match *group {
            [(v, a), (_, b)] => {
                let (before, after) = (point(v) - point(a), point(b) - point(v));
                unit(before).dot(unit(after)) >= CORNER_COSINE
            }
            _ => false,
        };
        if let (false, Some(&(v, _))) = (straight, group.first()) {
            out.push(point(v).into());
        }
    }
    let each = (0u32..).zip(&out).map(|(i, _)| [i; 3]).collect();
    MeshDistance::over(out, each)
}

/// A sample of a mesh's facets.
#[derive(Clone, Copy, Debug)]
pub(super) struct FacetSample {
    pub(super) point: Vec3,
    pub(super) normal: Vec3,
    /// Its part of the mesh's area.
    pub(super) share: f64,
}

/// About `count` samples spread over the area of the mesh: the middles of equal parts of each
/// facet, or of each so many facets where there are more than `count`.
pub(super) fn facet_samples(
    source: &SourceMesh,
    count: f64,
    ask: Ask<'_>,
) -> Result<Vec<FacetSample>> {
    let taken = (count / source.facets.len() as f64).min(1.0);
    let point = |i: usize| source.points.get(i).copied().unwrap_or(Vec3::ZERO);
    let mut owed = 0.5;
    let mut out = Vec::new();
    for (i, (&[a, b, c], &normal)) in source.facets.iter().zip(&source.normals).enumerate() {
        if i % ASK_EVERY == 0 {
            ask()?;
        }
        owed += taken;
        if owed < 1.0 {
            continue;
        }
        owed -= 1.0;
        let (a, ab, ac) = (point(a), point(b) - point(a), point(c) - point(a));
        let share = 0.5 * ab.cross(ac).length() / source.area;
        if !(share > 0.0) {
            continue;
        }
        let across = (share * count).sqrt().ceil().clamp(1.0, MOST_ACROSS);
        let part = share / (across * across) / taken;
        let mut row = 0.0;
        while row < across {
            let mut column = 0.0;
            while row + column < across {
                for inner in [1.0, 2.0] {
                    if row + column + inner <= across {
                        let (s, t) = (column + inner / 3.0, row + inner / 3.0);
                        out.push(FacetSample {
                            point: a + ab * (s / across) + ac * (t / across),
                            normal,
                            share: part,
                        });
                    }
                }
                column += 1.0;
            }
            row += 1.0;
        }
    }
    Ok(out)
}

/// At most about `count` of the mesh's points, evenly by their order.
pub(super) fn point_samples(source: &SourceMesh, count: f64) -> impl Iterator<Item = Vec3> + '_ {
    let taken = (count / source.points.len() as f64).min(1.0);
    let mut owed = 0.5;
    source.points.iter().copied().filter(move |_| {
        owed += taken;
        let take = owed >= 1.0;
        if take {
            owed -= 1.0;
        }
        take
    })
}
