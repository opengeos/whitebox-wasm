//! Delaunay triangulation utilities.
//!
//! The implementation uses an incremental Bowyer-Watson strategy with cached
//! circumcircles and in-place cavity updates.

use std::collections::{HashMap, HashSet};

use crate::algorithms::orientation::orient2d_sign;
use crate::error::{Result, TopologyError};
use crate::geom::Coord;
use crate::precision::PrecisionModel;

const TRI_INDEX_GRID_SIZE: usize = 64;
const TRI_INDEX_MAX_CELLS_PER_TRI: usize = 128;

/// Configuration options for Delaunay triangulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangulationOptions {
    /// Epsilon used for deduplication and robust predicate tolerance.
    pub epsilon: f64,
    /// Optional precision snapping applied before triangulation.
    pub precision: Option<PrecisionModel>,
}

impl Default for TriangulationOptions {
    fn default() -> Self {
        Self {
            epsilon: 1.0e-12,
            precision: None,
        }
    }
}

/// Delaunay triangulation result over a unique point set.
#[derive(Debug, Clone, PartialEq)]
pub struct DelaunayTriangulation {
    /// Unique points used by triangulation, after epsilon-based deduplication.
    pub points: Vec<Coord>,
    /// Triangle vertex indices into [`Self::points`].
    pub triangles: Vec<[usize; 3]>,
}

impl DelaunayTriangulation {
    /// Triangles with vertex indices into `input`, the slice the triangulation
    /// was built from, instead of into [`Self::points`].
    ///
    /// [`Self::points`] is deduplicated and reordered (sorted by x then y, and
    /// spatially ordered for larger inputs), so its indices do not line up with
    /// the caller's points. Callers that keep per-point data alongside their
    /// input (heights, attributes) must map through this before indexing it.
    /// Each unique point maps to the first input point with the same
    /// coordinates; near-duplicates dropped by deduplication are not referenced.
    ///
    /// # Panics
    ///
    /// If a triangulation point has no bit-identical point in `input`, which
    /// happens when `input` is not the slice this triangulation was built from.
    ///
    /// [`delaunay_triangulation_with_precision`], and
    /// [`delaunay_triangulation_with_options`] with a precision model, build
    /// from snapped copies of the input, so pass the snapped coordinates (or
    /// work from [`Self::points`]). Passing the original, unsnapped input is
    /// wrong even when it does not panic: a snapped point can land exactly on
    /// another original point, and the lookup then returns that point's index,
    /// silently attaching the wrong per-point data.
    pub fn triangles_in_input_order(&self, input: &[Coord]) -> Vec<[usize; 3]> {
        let mut first_index = HashMap::<(u64, u64), usize>::with_capacity(input.len());
        for (i, p) in input.iter().enumerate() {
            first_index.entry((p.x.to_bits(), p.y.to_bits())).or_insert(i);
        }
        let to_input: Vec<usize> = self
            .points
            .iter()
            .map(|p| {
                *first_index
                    .get(&(p.x.to_bits(), p.y.to_bits()))
                    .expect("triangulation point missing from input: wrong input slice")
            })
            .collect();
        self.triangles
            .iter()
            .map(|t| [to_input[t[0]], to_input[t[1]], to_input[t[2]]])
            .collect()
    }
}

#[derive(Debug, Clone)]
struct Triangle {
    v: [usize; 3],
    center: Coord,
    radius2: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

struct TriangleCandidateIndex {
    min_x: f64,
    min_y: f64,
    inv_dx: f64,
    inv_dy: f64,
    nx: usize,
    ny: usize,
    bins: Vec<Vec<usize>>,
    global: Vec<usize>,
}

impl TriangleCandidateIndex {
    fn new(points: &[Coord]) -> Self {
        let mut min_x = points[0].x;
        let mut min_y = points[0].y;
        let mut max_x = points[0].x;
        let mut max_y = points[0].y;

        for &p in &points[1..] {
            if p.x < min_x {
                min_x = p.x;
            }
            if p.x > max_x {
                max_x = p.x;
            }
            if p.y < min_y {
                min_y = p.y;
            }
            if p.y > max_y {
                max_y = p.y;
            }
        }

        let dx = (max_x - min_x).max(1.0e-9);
        let dy = (max_y - min_y).max(1.0e-9);
        let nx = TRI_INDEX_GRID_SIZE;
        let ny = TRI_INDEX_GRID_SIZE;

        Self {
            min_x,
            min_y,
            inv_dx: 1.0 / dx,
            inv_dy: 1.0 / dy,
            nx,
            ny,
            bins: vec![Vec::new(); nx * ny],
            global: Vec::new(),
        }
    }

    fn clear(&mut self) {
        for b in &mut self.bins {
            b.clear();
        }
        self.global.clear();
    }

    fn rebuild(&mut self, triangles: &[Triangle], alive: &[bool]) {
        self.clear();
        for (tri_id, tri) in triangles.iter().enumerate() {
            if alive[tri_id] {
                self.insert_triangle(tri_id, tri);
            }
        }
    }

    fn insert_triangle(&mut self, tri_id: usize, tri: &Triangle) {
        let Some((ix0, ix1, iy0, iy1)) =
            self.bbox_range(tri.min_x, tri.max_x, tri.min_y, tri.max_y)
        else {
            self.global.push(tri_id);
            return;
        };

        let nx = ix1 - ix0 + 1;
        let ny = iy1 - iy0 + 1;
        if nx * ny > TRI_INDEX_MAX_CELLS_PER_TRI {
            self.global.push(tri_id);
            return;
        }

        for iy in iy0..=iy1 {
            let row = iy * self.nx;
            for ix in ix0..=ix1 {
                self.bins[row + ix].push(tri_id);
            }
        }
    }

    fn collect_candidates(&self, p: Coord, seen: &mut [u32], stamp: u32, out: &mut Vec<usize>) {
        out.clear();

        for &tri_id in &self.global {
            if seen[tri_id] != stamp {
                seen[tri_id] = stamp;
                out.push(tri_id);
            }
        }

        let Some((ix, iy)) = self.point_cell(p) else {
            return;
        };
        let cell = iy * self.nx + ix;
        for &tri_id in &self.bins[cell] {
            if seen[tri_id] != stamp {
                seen[tri_id] = stamp;
                out.push(tri_id);
            }
        }
    }

    fn bbox_range(
        &self,
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
    ) -> Option<(usize, usize, usize, usize)> {
        if max_x < self.min_x || max_y < self.min_y {
            return None;
        }

        let fx0 = ((min_x - self.min_x) * self.inv_dx).clamp(0.0, 1.0);
        let fx1 = ((max_x - self.min_x) * self.inv_dx).clamp(0.0, 1.0);
        let fy0 = ((min_y - self.min_y) * self.inv_dy).clamp(0.0, 1.0);
        let fy1 = ((max_y - self.min_y) * self.inv_dy).clamp(0.0, 1.0);

        let ix0 = ((fx0 * (self.nx as f64 - 1.0)).floor() as usize).min(self.nx - 1);
        let ix1 = ((fx1 * (self.nx as f64 - 1.0)).floor() as usize).min(self.nx - 1);
        let iy0 = ((fy0 * (self.ny as f64 - 1.0)).floor() as usize).min(self.ny - 1);
        let iy1 = ((fy1 * (self.ny as f64 - 1.0)).floor() as usize).min(self.ny - 1);
        Some((ix0.min(ix1), ix0.max(ix1), iy0.min(iy1), iy0.max(iy1)))
    }

    fn point_cell(&self, p: Coord) -> Option<(usize, usize)> {
        let fx = ((p.x - self.min_x) * self.inv_dx).clamp(0.0, 1.0);
        let fy = ((p.y - self.min_y) * self.inv_dy).clamp(0.0, 1.0);
        if !fx.is_finite() || !fy.is_finite() {
            return None;
        }
        let ix = ((fx * (self.nx as f64 - 1.0)).floor() as usize).min(self.nx - 1);
        let iy = ((fy * (self.ny as f64 - 1.0)).floor() as usize).min(self.ny - 1);
        Some((ix, iy))
    }
}

/// Build a 2D Delaunay triangulation from input points.
///
/// Duplicate/near-duplicate points are collapsed using `epsilon` to improve
/// robustness and avoid zero-area triangles.
pub fn delaunay_triangulation(points: &[Coord], epsilon: f64) -> DelaunayTriangulation {
    let eps = normalized_eps(epsilon);
    let mut unique = dedup_points(points, eps);
    spatially_order_points(&mut unique);

    if unique.len() < 3 {
        return DelaunayTriangulation {
            points: unique,
            triangles: vec![],
        };
    }

    let mut all_points = unique.clone();
    let super_start = all_points.len();
    let [s0, s1, s2] = build_super_triangle(&unique);
    all_points.push(s0);
    all_points.push(s1);
    all_points.push(s2);

    let mut triangles = Vec::<Triangle>::with_capacity(unique.len() * 2 + 8);
    let mut alive = Vec::<bool>::with_capacity(unique.len() * 2 + 8);
    if let Some(t) = make_triangle(super_start, super_start + 1, super_start + 2, &all_points, eps)
    {
        triangles.push(t);
        alive.push(true);
    }

    let mut tri_index = TriangleCandidateIndex::new(&unique);
    if !triangles.is_empty() {
        tri_index.insert_triangle(0, &triangles[0]);
    }

    let mut bad = Vec::<usize>::new();
    let mut cavity_edges = Vec::<u128>::new();
    let mut candidates = Vec::<usize>::new();
    let mut seen_stamp = vec![0u32; triangles.len().max(1)];
    let mut stamp = 1u32;
    let mut live_count = triangles.len();
    let mut dead_since_rebuild = 0usize;

    for p_idx in 0..unique.len() {
        let p = all_points[p_idx];
        bad.clear();

        if stamp == u32::MAX {
            seen_stamp.fill(0);
            stamp = 1;
        }

        tri_index.collect_candidates(p, &mut seen_stamp, stamp, &mut candidates);
        stamp = stamp.wrapping_add(1);

        for &tri_idx in &candidates {
            if tri_idx >= triangles.len() || !alive[tri_idx] {
                continue;
            }
            if point_in_circumcircle(p, &triangles[tri_idx], eps) {
                bad.push(tri_idx);
            }
        }

        if bad.is_empty() {
            continue;
        }

        cavity_edges.clear();
        cavity_edges.reserve(bad.len() * 3);
        for &tri_idx in &bad {
            let tri = &triangles[tri_idx];
            for (a, b) in tri_edges(tri.v) {
                cavity_edges.push(pack_edge(a, b));
            }
        }
        cavity_edges.sort_unstable();

        bad.sort_unstable();
        for &tri_idx in &bad {
            if alive[tri_idx] {
                alive[tri_idx] = false;
                dead_since_rebuild += 1;
                live_count = live_count.saturating_sub(1);
            }
        }

        let mut i = 0usize;
        while i < cavity_edges.len() {
            let edge = cavity_edges[i];
            let mut j = i + 1;
            while j < cavity_edges.len() && cavity_edges[j] == edge {
                j += 1;
            }
            if j == i + 1 {
                let (a, b) = unpack_edge(edge);
                if let Some(new_tri) = make_triangle(a, b, p_idx, &all_points, eps) {
                    let tri_id = triangles.len();
                    triangles.push(new_tri);
                    alive.push(true);
                    seen_stamp.push(0);
                    tri_index.insert_triangle(tri_id, &triangles[tri_id]);
                    live_count += 1;
                }
            }
            i = j;
        }

        // Bowyer-Watson replaces every triangle whose circumcircle holds the new
        // point, and the replaced ones only go dead. Kept forever, they outgrow
        // the live mesh several times over: a 3.5M-point LiDAR tile pushed this
        // vector past wasm32's 2 GB allocation limit ("capacity overflow").
        // Compact them out whenever the index is rebuilt anyway; no triangle id
        // outlives an iteration except through `tri_index` and `seen_stamp`,
        // which are rebuilt and reset here.
        if dead_since_rebuild * 2 > live_count && dead_since_rebuild > 1024 {
            compact_live_triangles(&mut triangles, &mut alive);
            seen_stamp.clear();
            seen_stamp.resize(triangles.len().max(1), 0);
            stamp = 1;
            tri_index.rebuild(&triangles, &alive);
            dead_since_rebuild = 0;
        }
    }

    let triangles = triangles
        .into_iter()
        .enumerate()
        .filter_map(|(idx, t)| {
            if !alive[idx] {
                return None;
            }
            if t.v[0] >= super_start || t.v[1] >= super_start || t.v[2] >= super_start {
                None
            } else {
                Some(t.v)
            }
        })
        .collect();

    DelaunayTriangulation {
        points: unique,
        triangles,
    }
}

/// Drop dead triangles in place, keeping live ones in their original order.
fn compact_live_triangles(triangles: &mut Vec<Triangle>, alive: &mut Vec<bool>) {
    let mut keep = alive.iter();
    triangles.retain(|_| *keep.next().unwrap_or(&false));
    alive.clear();
    alive.resize(triangles.len(), true);
}

/// Build a Delaunay triangulation after snapping points to a precision model.
pub fn delaunay_triangulation_with_precision(
    points: &[Coord],
    precision: PrecisionModel,
) -> DelaunayTriangulation {
    let mut snapped = points.to_vec();
    precision.apply_coords_in_place(&mut snapped);
    delaunay_triangulation(&snapped, precision.epsilon())
}

/// Build a Delaunay triangulation using advanced options.
pub fn delaunay_triangulation_with_options(
    points: &[Coord],
    options: TriangulationOptions,
) -> DelaunayTriangulation {
    if let Some(pm) = options.precision {
        let mut snapped = points.to_vec();
        pm.apply_coords_in_place(&mut snapped);
        return delaunay_triangulation(&snapped, options.epsilon.max(pm.epsilon()));
    }
    delaunay_triangulation(points, options.epsilon)
}

/// Build a Delaunay triangulation and enforce that constraint edges exist.
///
/// Constraint edges are provided as coordinate pairs and validated against the
/// undirected edge set of the resulting triangulation under `epsilon`.
pub fn delaunay_triangulation_with_constraints(
    points: &[Coord],
    constraints: &[(Coord, Coord)],
    epsilon: f64,
) -> Result<DelaunayTriangulation> {
    let tri = delaunay_triangulation(points, epsilon);
    let missing = find_missing_constraints(&tri, constraints, normalized_eps(epsilon));
    if missing.is_empty() {
        Ok(tri)
    } else {
        Err(TopologyError::InvalidGeometry(format!(
            "{} constraint edge(s) are not present in triangulation",
            missing.len()
        )))
    }
}

/// Options-based constrained triangulation variant with enforcement checks.
pub fn delaunay_triangulation_with_options_checked(
    points: &[Coord],
    options: TriangulationOptions,
    constraints: &[(Coord, Coord)],
) -> Result<DelaunayTriangulation> {
    let tri = delaunay_triangulation_with_options(points, options);
    let eps = if let Some(pm) = options.precision {
        options.epsilon.max(pm.epsilon())
    } else {
        options.epsilon
    };
    let missing = find_missing_constraints(&tri, constraints, normalized_eps(eps));
    if missing.is_empty() {
        Ok(tri)
    } else {
        Err(TopologyError::InvalidGeometry(format!(
            "{} constraint edge(s) are not present in triangulation",
            missing.len()
        )))
    }
}

#[inline]
fn tri_edges(v: [usize; 3]) -> [(usize, usize); 3] {
    [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])]
}

#[inline]
fn pack_edge(a: usize, b: usize) -> u128 {
    let (lo, hi) = if a < b {
        (a as u128, b as u128)
    } else {
        (b as u128, a as u128)
    };
    (hi << 64) | lo
}

#[inline]
fn unpack_edge(key: u128) -> (usize, usize) {
    let lo = (key & 0xFFFF_FFFF_FFFF_FFFF) as usize;
    let hi = (key >> 64) as usize;
    (lo, hi)
}

#[inline]
fn pack_cell_key(x: i64, y: i64) -> u128 {
    ((x as u64 as u128) << 64) | (y as u64 as u128)
}

fn edge_key_from_coords(a: Coord, b: Coord, eps: f64) -> ((i64, i64), (i64, i64)) {
    let inv = 1.0 / eps;
    let qa = ((a.x * inv).round() as i64, (a.y * inv).round() as i64);
    let qb = ((b.x * inv).round() as i64, (b.y * inv).round() as i64);
    if qa <= qb {
        (qa, qb)
    } else {
        (qb, qa)
    }
}

fn find_missing_constraints(
    tri: &DelaunayTriangulation,
    constraints: &[(Coord, Coord)],
    eps: f64,
) -> Vec<(Coord, Coord)> {
    let mut edge_set = HashSet::<((i64, i64), (i64, i64))>::new();
    for t in &tri.triangles {
        let a = tri.points[t[0]];
        let b = tri.points[t[1]];
        let c = tri.points[t[2]];
        edge_set.insert(edge_key_from_coords(a, b, eps));
        edge_set.insert(edge_key_from_coords(b, c, eps));
        edge_set.insert(edge_key_from_coords(c, a, eps));
    }

    let mut missing = Vec::<(Coord, Coord)>::new();
    for &(a, b) in constraints {
        if !edge_set.contains(&edge_key_from_coords(a, b, eps)) {
            missing.push((a, b));
        }
    }
    missing
}

#[inline]
fn normalized_eps(epsilon: f64) -> f64 {
    if epsilon.is_finite() {
        epsilon.abs().max(1.0e-12)
    } else {
        1.0e-12
    }
}

fn dedup_points(points: &[Coord], eps: f64) -> Vec<Coord> {
    if points.is_empty() {
        return vec![];
    }

    // Shift to a local origin before quantizing so large projected coordinates
    // (UTM, Web Mercator) do not overflow i64 or lose bucket precision.
    let origin = points[0];
    let max_span = points.iter().fold(0.0_f64, |acc, p| {
        acc.max((p.x - origin.x).abs()).max((p.y - origin.y).abs())
    });
    let bucket_step = eps.max(max_span / (i64::MAX as f64 * 0.25)).max(1.0e-15);
    let inv = 1.0 / bucket_step;

    let mut buckets = HashMap::<u128, Vec<Coord>>::with_capacity(points.len());
    let mut out = Vec::<Coord>::with_capacity(points.len());

    for &p in points {
        let qx = ((p.x - origin.x) * inv).round() as i64;
        let qy = ((p.y - origin.y) * inv).round() as i64;

        let mut duplicate = false;
        for dx in -1..=1 {
            for dy in -1..=1 {
                let key = pack_cell_key(qx.wrapping_add(dx), qy.wrapping_add(dy));
                if let Some(candidates) = buckets.get(&key) {
                    for &c in candidates {
                        if (p.x - c.x).abs() <= eps && (p.y - c.y).abs() <= eps {
                            duplicate = true;
                            break;
                        }
                    }
                }
                if duplicate {
                    break;
                }
            }
            if duplicate {
                break;
            }
        }

        if duplicate {
            continue;
        }

        out.push(p);
        buckets.entry(pack_cell_key(qx, qy)).or_default().push(p);
    }

    out.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    out
}

fn spatially_order_points(points: &mut [Coord]) {
    if points.len() < 128 {
        return;
    }

    let first = points[0];
    let mut min_x = first.x;
    let mut min_y = first.y;
    let mut max_x = first.x;
    let mut max_y = first.y;

    for &p in &points[1..] {
        if p.x < min_x {
            min_x = p.x;
        }
        if p.x > max_x {
            max_x = p.x;
        }
        if p.y < min_y {
            min_y = p.y;
        }
        if p.y > max_y {
            max_y = p.y;
        }
    }

    let sx = 1.0 / (max_x - min_x).max(1.0e-12);
    let sy = 1.0 / (max_y - min_y).max(1.0e-12);

    points.sort_by(|a, b| {
        let ka = morton_code(*a, min_x, min_y, sx, sy);
        let kb = morton_code(*b, min_x, min_y, sx, sy);
        ka.cmp(&kb)
            .then(a.x.total_cmp(&b.x))
            .then(a.y.total_cmp(&b.y))
    });
}

#[inline]
fn morton_code(p: Coord, min_x: f64, min_y: f64, sx: f64, sy: f64) -> u64 {
    let xi = (((p.x - min_x) * sx).clamp(0.0, 1.0) * 65_535.0).round() as u32;
    let yi = (((p.y - min_y) * sy).clamp(0.0, 1.0) * 65_535.0).round() as u32;
    interleave16(xi) | (interleave16(yi) << 1)
}

#[inline]
fn interleave16(mut v: u32) -> u64 {
    v &= 0x0000_FFFF;
    v = (v | (v << 8)) & 0x00FF_00FF;
    v = (v | (v << 4)) & 0x0F0F_0F0F;
    v = (v | (v << 2)) & 0x3333_3333;
    v = (v | (v << 1)) & 0x5555_5555;
    v as u64
}

fn build_super_triangle(points: &[Coord]) -> [Coord; 3] {
    let mut min_x = points[0].x;
    let mut min_y = points[0].y;
    let mut max_x = points[0].x;
    let mut max_y = points[0].y;

    for &p in &points[1..] {
        if p.x < min_x {
            min_x = p.x;
        }
        if p.x > max_x {
            max_x = p.x;
        }
        if p.y < min_y {
            min_y = p.y;
        }
        if p.y > max_y {
            max_y = p.y;
        }
    }

    let dx = max_x - min_x;
    let dy = max_y - min_y;
    let d = dx.max(dy).max(1.0);
    let cx = (min_x + max_x) * 0.5;
    let cy = (min_y + max_y) * 0.5;

    [
        Coord::xy(cx - 20.0 * d, cy - d),
        Coord::xy(cx, cy + 20.0 * d),
        Coord::xy(cx + 20.0 * d, cy - d),
    ]
}

fn make_triangle(a: usize, b: usize, c: usize, points: &[Coord], eps: f64) -> Option<Triangle> {
    let pa = points[a];
    let pb = points[b];
    let pc = points[c];

    let sign = orient2d_sign(pa, pb, pc, Some(eps));
    if sign == 0 {
        return None;
    }

    let v = if sign > 0 { [a, b, c] } else { [a, c, b] };
    let (center, radius2) = circumcircle(points[v[0]], points[v[1]], points[v[2]], eps)?;
    let radius = radius2.sqrt();

    Some(Triangle {
        v,
        center,
        radius2,
        min_x: center.x - radius,
        max_x: center.x + radius,
        min_y: center.y - radius,
        max_y: center.y + radius,
    })
}

fn circumcircle(a: Coord, b: Coord, c: Coord, eps: f64) -> Option<(Coord, f64)> {
    // Shift to vertex `a` as local origin to avoid catastrophic cancellation
    // on large projected coordinates (UTM / Web Mercator).
    let bx = b.x - a.x;
    let by = b.y - a.y;
    let cx = c.x - a.x;
    let cy = c.y - a.y;

    let d = 2.0 * (bx * cy - by * cx);
    if d.abs() <= eps {
        return None;
    }

    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;

    let ux = (cy * b2 - by * c2) / d;
    let uy = (bx * c2 - cx * b2) / d;
    let center = Coord::xy(a.x + ux, a.y + uy);
    let radius2 = ux * ux + uy * uy;

    Some((center, radius2))
}

#[inline]
fn point_in_circumcircle(p: Coord, tri: &Triangle, eps: f64) -> bool {
    let dx = p.x - tri.center.x;
    let dy = p.y - tri.center.y;
    let dist2 = dx * dx + dy * dy;
    dist2 <= tri.radius2 + eps * tri.radius2.max(1.0)
}

#[cfg(test)]
mod compaction_tests {
    use super::*;

    /// Deterministic pseudo-random points in the unit square.
    fn scattered_points(n: usize) -> Vec<Coord> {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| Coord {
                x: next(),
                y: next(),
                z: None,
            })
            .collect()
    }

    #[test]
    fn large_triangulation_stays_a_valid_delaunay_mesh_after_compaction() {
        // Large enough that dead triangles are compacted out many times over.
        let input = scattered_points(30_000);
        let tri = delaunay_triangulation(&input, 1.0e-12);
        let n = tri.points.len();
        assert_eq!(n, input.len(), "no duplicates in the input");

        // Every edge borders one triangle (hull) or two (interior); none more.
        let mut edge_uses: HashMap<(usize, usize), u8> = HashMap::new();
        for t in &tri.triangles {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edge_uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(edge_uses.values().all(|&uses| uses == 1 || uses == 2));
        let hull_edges = edge_uses.values().filter(|&&uses| uses == 1).count();
        // Euler: a triangulation of n points with h on the hull has 2n - h - 2
        // triangles, so a dropped or duplicated triangle shows up here.
        assert_eq!(tri.triangles.len(), 2 * n - hull_edges - 2);

        // Empty circumcircle on a sample of triangles, checked against every point.
        for t in tri.triangles.iter().step_by(97) {
            let circle = make_triangle(t[0], t[1], t[2], &tri.points, 1.0e-12)
                .expect("mesh triangles are non-degenerate");
            for (idx, p) in tri.points.iter().enumerate() {
                if t.contains(&idx) {
                    continue;
                }
                assert!(
                    !point_in_circumcircle(*p, &circle, 1.0e-12),
                    "point {idx} lies inside a circumcircle"
                );
            }
        }
    }

    #[test]
    fn triangles_in_input_order_index_the_callers_points() {
        // Below and above the 128-point threshold for spatial ordering, plus a
        // repeated point that deduplication drops.
        for n in [30, 500] {
            let mut input = scattered_points(n);
            input.push(input[3]);
            let tri = delaunay_triangulation(&input, 1.0e-12);
            let mapped = tri.triangles_in_input_order(&input);
            assert_eq!(mapped.len(), tri.triangles.len());
            for (t, m) in tri.triangles.iter().zip(&mapped) {
                for k in 0..3 {
                    let (a, b) = (tri.points[t[k]], input[m[k]]);
                    assert_eq!((a.x, a.y), (b.x, b.y), "n={n}: vertex maps to a different point");
                }
                assert!(m.iter().all(|&i| i < n), "n={n}: duplicate maps to its first occurrence");
            }
            // The raw indices do not line up with the input for these sizes,
            // which is what the mapping is for.
            assert!(
                tri.triangles.iter().any(|t| t
                    .iter()
                    .any(|&i| (tri.points[i].x, tri.points[i].y) != (input[i].x, input[i].y))),
                "n={n}: expected the triangulation to reorder its points"
            );
        }
    }
}
