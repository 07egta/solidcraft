//! The least-squares move of a cage's control points: the pulls on samples of its limit surface
//! and a small fairness term, solved by conjugate gradients without forming the matrix.
//!
//! The unknown is each control point's move `d`. A sample's place moves by its row of weights
//! times `d`; a facet sample's foot by the bilinear mean of its quad's four corners, as the
//! quad is a small part of a face and the rest of the surface's bend moves with it. The fairness
//! term is the squared Laplacian of the cage (along a crease, the second difference), so on a
//! smooth surface what it costs falls with the fourth power of the faces' size.

use solidcore_kernel::{Result, Vec3};

use super::super::Ask;
use super::net::{add, at, placed, Net, Rows, Rule};
use super::targets::{Form, Pull};

/// The most steps of conjugate gradients.
const MOST_STEPS: usize = 200;

/// The residual, against the first one, at which the solve ends: the pulls are found anew after
/// each solve, so what is left is made up for then.
const RESIDUAL: f64 = 1e-4;

/// The pull on a point of the surface among four samples.
#[derive(Clone, Copy, Debug)]
pub(super) struct Between {
    pub(super) samples: [u32; 4],
    pub(super) shares: [f64; 4],
    pub(super) pull: Pull,
}

/// The fairness term's rows on the control points, and each one's weight.
#[derive(Clone, Debug)]
pub(super) struct Fairness {
    rows: Rows,
    weights: Vec<f64>,
}

impl Fairness {
    /// Over `net`, each vertex weighted by the area around it at `points` as a part of the whole.
    pub(super) fn new(net: &Net, points: &[Vec3]) -> Self {
        let mut areas = vec![0.0; net.points];
        let mut whole = 0.0;
        for face in &net.faces {
            let origin = face.first().map_or(Vec3::ZERO, |&v| at(points, v));
            let area = face
                .iter()
                .zip(face.iter().skip(1))
                .fold(Vec3::ZERO, |sum, (&a, &b)| {
                    sum + (at(points, a) - origin).cross(at(points, b) - origin)
                })
                .length()
                * 0.5;
            whole += area;
            for &v in face {
                if let Some(sum) = areas.get_mut(v as usize) {
                    *sum += area / face.len() as f64;
                }
            }
        }
        let mut rows = Rows::default();
        let mut weights = Vec::new();
        for ((v, &rule), area) in (0u32..).zip(&net.rules).zip(areas) {
            match rule {
                Rule::Smooth | Rule::Dart(_) => {
                    let share = 1.0 / net.valence(v) as f64;
                    let around = net.sides_at(v).map(|(_, side)| (side.other(v), share));
                    rows.push(around.chain([(v, -1.0)]));
                }
                Rule::Crease([a, b]) => rows.push([(a, 0.5), (b, 0.5), (v, -1.0)]),
                Rule::Corner => continue,
            }
            weights.push(if whole > 0.0 { area / whole } else { 0.0 });
        }
        Self { rows, weights }
    }

    /// Adds half the term's gradient at `points`, times `share`.
    fn gather(&self, points: &[Vec3], share: f64, out: &mut [Vec3]) {
        for (row, weight) in self.rows.iter().zip(&self.weights) {
            let bend = placed(row, points) * (weight * share);
            for &(id, w) in row {
                if let Some(sum) = out.get_mut(id as usize) {
                    add(sum, bend, w);
                }
            }
        }
    }
}

/// The squares to make least together.
#[derive(Clone, Copy, Debug)]
pub(super) struct Problem<'a> {
    /// The samples' rows on the control points.
    pub(super) rows: &'a Rows,
    /// The pull on each sample.
    pub(super) own: &'a [Pull],
    /// The pulls on points among them.
    pub(super) between: &'a [Between],
    pub(super) fairness: &'a Fairness,
    /// The fairness term's weight against the pulls'.
    pub(super) fair: f64,
    /// The control points that do not move.
    pub(super) pinned: &'a [bool],
}

/// A symmetric 3 x 3 matrix, `xx, xy, xz, yy, yz, zz`.
type Symmetric = [f64; 6];

fn add_form(to: &mut Symmetric, form: &Form, share: f64) {
    let [x, y, z] = form.way.to_array();
    let along = form.along * share;
    let even = form.even * share;
    let terms = [
        along * x * x + even,
        along * x * y,
        along * x * z,
        along * y * y + even,
        along * y * z,
        along * z * z + even,
    ];
    for (sum, term) in to.iter_mut().zip(terms) {
        *sum += term;
    }
}

/// The inverse of a positive definite matrix, zero for one that is not.
fn inverse([xx, xy, xz, yy, yz, zz]: Symmetric) -> Symmetric {
    let (a, b, c) = (yy * zz - yz * yz, xz * yz - xy * zz, xy * yz - xz * yy);
    let whole = xx * a + xy * b + xz * c;
    if !(whole > 0.0 && whole.is_finite()) {
        return [0.0; 6];
    }
    [
        a,
        b,
        c,
        xx * zz - xz * xz,
        xy * xz - xx * yz,
        xx * yy - xy * xy,
    ]
    .map(|m| m / whole)
}

fn times([xx, xy, xz, yy, yz, zz]: Symmetric, v: Vec3) -> Vec3 {
    let [x, y, z] = v.to_array();
    Vec3::new(
        xx * x + xy * y + xz * z,
        xy * x + yy * y + yz * z,
        xz * x + yz * y + zz * z,
    )
}

fn product(a: &[Vec3], b: &[Vec3]) -> f64 {
    let each = a.iter().zip(b);
    each.map(|(a, b)| a.x * b.x + a.y * b.y + a.z * b.z).sum()
}

impl Problem<'_> {
    /// Half the gradient of the squares without their constant part: the matrix times `moves`.
    fn apply(&self, moves: &[Vec3]) -> Vec<Vec3> {
        let places = self.rows.places(moves);
        let mut drawn: Vec<Vec3> = places
            .iter()
            .zip(self.own)
            .map(|(&y, pull)| pull.form.of(y))
            .collect();
        for among in self.between {
            let mut y = Vec3::ZERO;
            for (&s, share) in among.samples.iter().zip(among.shares) {
                add(&mut y, at(&places, s), share);
            }
            spread(among, among.pull.form.of(y), &mut drawn);
        }
        let mut out = vec![Vec3::ZERO; moves.len()];
        self.rows.gather(&drawn, &mut out);
        self.fairness.gather(moves, self.fair, &mut out);
        self.hold(&mut out);
        out
    }

    fn hold(&self, values: &mut [Vec3]) {
        for (value, &pinned) in values.iter_mut().zip(self.pinned) {
            if pinned {
                *value = Vec3::ZERO;
            }
        }
    }

    /// Half the gradient at no move, the control points at `points`.
    fn gradient(&self, points: &[Vec3]) -> Vec<Vec3> {
        let mut drawn: Vec<Vec3> = self.own.iter().map(|pull| pull.force).collect();
        for among in self.between {
            spread(among, among.pull.force, &mut drawn);
        }
        let mut out = vec![Vec3::ZERO; points.len()];
        self.rows.gather(&drawn, &mut out);
        self.fairness.gather(points, self.fair, &mut out);
        self.hold(&mut out);
        out
    }

    /// The inverses of the matrix's 3 x 3 blocks on its diagonal, each no less than the block's:
    /// the pull on a point among samples counts as its shares of the pull on each.
    fn blocks(&self, count: usize) -> Vec<Symmetric> {
        let mut forms: Vec<Symmetric> = vec![[0.0; 6]; self.rows.len()];
        for (sum, pull) in forms.iter_mut().zip(self.own) {
            add_form(sum, &pull.form, 1.0);
        }
        for among in self.between {
            for (&s, share) in among.samples.iter().zip(among.shares) {
                if let Some(sum) = forms.get_mut(s as usize) {
                    add_form(sum, &among.pull.form, share);
                }
            }
        }
        let mut blocks: Vec<Symmetric> = vec![[0.0; 6]; count];
        for (row, form) in self.rows.iter().zip(&forms) {
            for &(id, weight) in row {
                if let Some(block) = blocks.get_mut(id as usize) {
                    for (sum, term) in block.iter_mut().zip(form) {
                        *sum += term * weight * weight;
                    }
                }
            }
        }
        for (row, area) in self.fairness.rows.iter().zip(&self.fairness.weights) {
            for &(id, weight) in row {
                if let Some([xx, _, _, yy, _, zz]) = blocks.get_mut(id as usize) {
                    for sum in [xx, yy, zz] {
                        *sum += self.fair * area * weight * weight;
                    }
                }
            }
        }
        blocks.into_iter().map(inverse).collect()
    }

    /// The moves of the control points from `points` that make the squares least, by conjugate
    /// gradients with the blocks as their preconditioner.
    ///
    /// # Errors
    /// `ask`'s.
    pub(super) fn solve(&self, points: &[Vec3], ask: Ask<'_>) -> Result<Vec<Vec3>> {
        let mut moves = vec![Vec3::ZERO; points.len()];
        let mut left: Vec<Vec3> = self.gradient(points).into_iter().map(|g| -g).collect();
        let blocks = self.blocks(points.len());
        let eased = |left: &[Vec3]| -> Vec<Vec3> {
            left.iter()
                .zip(&blocks)
                .map(|(&r, &m)| times(m, r))
                .collect()
        };
        let mut way = eased(&left);
        let mut energy = product(&left, &way);
        let enough = energy * RESIDUAL * RESIDUAL;
        for _ in 0..MOST_STEPS {
            ask()?;
            if !(energy > enough && energy.is_finite()) {
                break;
            }
            let drawn = self.apply(&way);
            let bend = product(&way, &drawn);
            if !(bend > 0.0) {
                break;
            }
            let along = energy / bend;
            for ((x, r), (&p, &q)) in moves.iter_mut().zip(&mut left).zip(way.iter().zip(&drawn)) {
                add(x, p, along);
                add(r, q, -along);
            }
            let next = eased(&left);
            let after = product(&left, &next);
            let keep = after / energy;
            energy = after;
            for (p, z) in way.iter_mut().zip(next) {
                *p = z + *p * keep;
            }
        }
        Ok(moves)
    }
}

/// Adds a point's drawn value to the four samples it is among.
fn spread(among: &Between, value: Vec3, drawn: &mut [Vec3]) {
    for (&s, share) in among.samples.iter().zip(among.shares) {
        if let Some(sum) = drawn.get_mut(s as usize) {
            add(sum, value, share);
        }
    }
}
