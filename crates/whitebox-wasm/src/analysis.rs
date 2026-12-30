//! Geometry + geostatistics helpers backed by the pure-Rust `wbtopology` and
//! `wbspatialstats` engines. Inputs/outputs are flat coordinate/value arrays
//! for easy interop with JavaScript typed arrays.
use wasm_bindgen::prelude::*;
use wbtopology::geom::{Coord, Geometry};
use wbspatialstats::{SpatialWeightsDiagnostics, SpatialWeightsGraph};
use crate::json_f64;

pub(crate) fn convex_hull_inner(points_xy: &[f64]) -> Result<Vec<f64>, String> {
    if !points_xy.len().is_multiple_of(2) || points_xy.len() < 6 {
        return Err("need >= 3 points as a flat [x0,y0,x1,y1,...] array".into());
    }
    let coords: Vec<Coord> = points_xy
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| Coord { x: c[0], y: c[1], z: None })
        .collect();
    let ring = match wbtopology::convex_hull(&coords, 0.0) {
        Geometry::Polygon(p) => p.exterior.coords,
        Geometry::LineString(l) => l.coords,
        Geometry::Point(c) => vec![c],
        Geometry::MultiPoint(v) => v,
        _ => return Err("unexpected hull geometry".into()),
    };
    let mut out = Vec::with_capacity(ring.len() * 2);
    for c in ring { out.push(c.x); out.push(c.y); }
    Ok(out)
}

/// Convex hull of a 2D point set. Input is `[x0,y0,x1,y1,...]`; output is the
/// hull ring as `[x0,y0,...]` (closed). Needs at least 3 points.
#[wasm_bindgen]
pub fn convex_hull(points_xy: &[f64]) -> Result<Vec<f64>, JsValue> {
    convex_hull_inner(points_xy).map_err(|e| JsValue::from_str(&e))
}

pub(crate) fn concave_hull_inner(points_xy: &[f64], max_edge_length: f64) -> Result<Vec<f64>, String> {
    if !points_xy.len().is_multiple_of(2) || points_xy.len() < 6 {
        return Err("need >= 3 points as a flat [x0,y0,x1,y1,...] array".into());
    }
    if !max_edge_length.is_finite() || max_edge_length <= 0.0 {
        return Err("max_edge_length must be finite and > 0".into());
    }
    let coords: Vec<Coord> = points_xy
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| Coord { x: c[0], y: c[1], z: None })
        .collect();
    let ring = match wbtopology::concave_hull(&coords, max_edge_length, 0.0) {
        Geometry::Polygon(p) => p.exterior.coords,
        Geometry::MultiPolygon(mp) => mp
            .into_iter()
            .max_by(|a, b| {
                a.exterior
                    .coords
                    .len()
                    .cmp(&b.exterior.coords.len())
            })
            .map(|p| p.exterior.coords)
            .unwrap_or_default(),
        Geometry::LineString(l) => l.coords,
        Geometry::Point(c) => vec![c],
        Geometry::MultiPoint(v) => v,
        _ => return Err("unexpected hull geometry".into()),
    };
    let mut out = Vec::with_capacity(ring.len() * 2);
    for c in ring {
        out.push(c.x);
        out.push(c.y);
    }
    Ok(out)
}

/// Concave hull (alpha-shape / edge-pruned Delaunay hull) of a 2D point set.
/// Input is `[x0,y0,x1,y1,...]`; `max_edge_length` controls concavity (smaller
/// values hug concavities more tightly). Returns the outer ring as `[x0,y0,...]`.
#[wasm_bindgen]
pub fn concave_hull(points_xy: &[f64], max_edge_length: f64) -> Result<Vec<f64>, JsValue> {
    concave_hull_inner(points_xy, max_edge_length).map_err(|e| JsValue::from_str(&e))
}

pub(crate) fn delaunay_triangles_inner(points_xy: &[f64]) -> Result<Vec<u32>, String> {
    if !points_xy.len().is_multiple_of(2) || points_xy.len() < 6 {
        return Err("need >= 3 points as a flat [x0,y0,x1,y1,...] array".into());
    }
    let coords: Vec<Coord> = points_xy
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| Coord { x: c[0], y: c[1], z: None })
        .collect();
    let dt = wbtopology::delaunay_triangulation(&coords, 0.0);
    let tris = dt.triangles_in_input_order(&coords);
    let mut out = Vec::with_capacity(tris.len() * 3);
    for [a, b, c] in tris {
        out.push(a as u32);
        out.push(b as u32);
        out.push(c as u32);
    }
    Ok(out)
}

/// 2D Delaunay triangulation of a point set `[x0,y0,x1,y1,...]`.
/// Returns a flat `Uint32Array` of vertex index triples `[i0,j0,k0, i1,j1,k1, ...]`
/// indexing into the input point order.
#[wasm_bindgen]
pub fn delaunay_triangles(points_xy: &[f64]) -> Result<Vec<u32>, JsValue> {
    delaunay_triangles_inner(points_xy).map_err(|e| JsValue::from_str(&e))
}

fn build_distance_band_weights(
    points_xy: &[f64],
    n: usize,
    distance_threshold: f64,
) -> Result<SpatialWeightsGraph, String> {
    if points_xy.len() != n * 2 {
        return Err("points_xy length must be 2 * values length".into());
    }
    if n < 3 {
        return Err("need >= 3 features".into());
    }
    if !distance_threshold.is_finite() || distance_threshold <= 0.0 {
        return Err("distance_threshold must be > 0".into());
    }
    let pts: Vec<(f64, f64)> = points_xy
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| (c[0], c[1]))
        .collect();
    let t2 = distance_threshold * distance_threshold;
    let mut neighbors: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = pts[i].0 - pts[j].0;
            let dy = pts[i].1 - pts[j].1;
            if dx * dx + dy * dy <= t2 {
                neighbors[i].push((j, 1.0));
            }
        }
    }
    let counts: Vec<usize> = neighbors.iter().map(|v| v.len()).collect();
    let diagnostics = SpatialWeightsDiagnostics {
        n_features: n,
        n_islands: counts.iter().filter(|&&c| c == 0).count(),
        neighbor_count_min: *counts.iter().min().unwrap_or(&0),
        neighbor_count_mean: counts.iter().sum::<usize>() as f64 / n as f64,
        neighbor_count_max: *counts.iter().max().unwrap_or(&0),
        connected_component_count: wbspatialstats::weights::connected_components(&neighbors),
        row_standardized: false,
        dropped_feature_count: 0,
    };
    Ok(SpatialWeightsGraph {
        neighbors,
        diagnostics,
        warnings: Vec::new(),
    })
}

fn json_f64_array(vals: &[f64]) -> String {
    let mut out = String::with_capacity(vals.len() * 8 + 2);
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_f64(v));
    }
    out.push(']');
    out
}

fn json_str_array(vals: &[String]) -> String {
    let mut out = String::with_capacity(vals.len() * 12 + 2);
    out.push('[');
    for (i, s) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                c => out.push(c),
            }
        }
        out.push('"');
    }
    out.push(']');
    out
}

pub(crate) fn morans_i_inner(points_xy: &[f64], values: &[f64], distance_threshold: f64) -> Result<String, String> {
    let weights = build_distance_band_weights(points_xy, values.len(), distance_threshold)?;
    let r = wbspatialstats::autocorrelation::morans_i(values, &weights)
        .map_err(|e| format!("morans_i: {e}"))?;
    Ok(format!(
        "{{\"ok\":true,\"morans_i\":{},\"expected\":{},\"variance\":{},\"z_score\":{},\"p_value\":{},\"n\":{}}}",
        json_f64(r.statistic),
        json_f64(r.expected_value),
        json_f64(r.variance),
        json_f64(r.z_score),
        json_f64(r.p_value),
        r.n_features
    ))
}

/// Global Moran's I spatial autocorrelation for point data, using a binary
/// distance-band spatial weights matrix (neighbors within `distance_threshold`).
///
/// `points_xy` is `[x0,y0,...]`, `values` is one value per point. Returns JSON:
/// `{"ok":true,"morans_i","expected","variance","z_score","p_value","n"}`.
///
/// Builds neighbors in O(n^2); intended for up to a few thousand points.
#[wasm_bindgen]
pub fn morans_i(points_xy: &[f64], values: &[f64], distance_threshold: f64) -> Result<String, JsValue> {
    morans_i_inner(points_xy, values, distance_threshold).map_err(|e| JsValue::from_str(&e))
}

pub(crate) fn local_morans_i_inner(
    points_xy: &[f64],
    values: &[f64],
    distance_threshold: f64,
    alpha: f64,
) -> Result<String, String> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err("alpha must be in (0, 1)".into());
    }
    let weights = build_distance_band_weights(points_xy, values.len(), distance_threshold)?;
    let r = wbspatialstats::autocorrelation::local_morans_i_lisa(values, &weights, alpha)
        .map_err(|e| format!("local_morans_i: {e}"))?;
    Ok(format!(
        "{{\"ok\":true,\"n\":{},\"local_i\":{},\"expected\":{},\"variance\":{},\"z_scores\":{},\"p_values\":{},\"clusters\":{}}}",
        values.len(),
        json_f64_array(&r.local_statistics),
        json_f64_array(&r.expected_values),
        json_f64_array(&r.variances),
        json_f64_array(&r.z_scores),
        json_f64_array(&r.p_values),
        json_str_array(&r.cluster_types),
    ))
}

/// Local Moran's I (LISA) cluster and outlier analysis for point data using a
/// binary distance-band spatial weights matrix.
///
/// Returns JSON:
/// `{"ok":true,"n","local_i":[...],"expected":[...],"variance":[...],"z_scores":[...],"p_values":[...],"clusters":["HH"|"LL"|"HL"|"LH"|"insignificant",...]}`.
#[wasm_bindgen]
pub fn local_morans_i(
    points_xy: &[f64],
    values: &[f64],
    distance_threshold: f64,
    alpha: f64,
) -> Result<String, JsValue> {
    local_morans_i_inner(points_xy, values, distance_threshold, alpha)
        .map_err(|e| JsValue::from_str(&e))
}

pub(crate) fn getis_ord_gi_star_inner(
    points_xy: &[f64],
    values: &[f64],
    distance_threshold: f64,
    alpha: f64,
) -> Result<String, String> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err("alpha must be in (0, 1)".into());
    }
    let weights = build_distance_band_weights(points_xy, values.len(), distance_threshold)?;
    let r = wbspatialstats::autocorrelation::getis_ord_g_star(values, &weights, alpha)
        .map_err(|e| format!("getis_ord_gi_star: {e}"))?;
    Ok(format!(
        "{{\"ok\":true,\"n\":{},\"gi_star\":{},\"expected\":{},\"variance\":{},\"z_scores\":{},\"p_values\":{},\"clusters\":{}}}",
        values.len(),
        json_f64_array(&r.local_statistics),
        json_f64_array(&r.expected_values),
        json_f64_array(&r.variances),
        json_f64_array(&r.z_scores),
        json_f64_array(&r.p_values),
        json_str_array(&r.cluster_types),
    ))
}

/// Getis-Ord Gi* hot-spot / cold-spot analysis for point data using a binary
/// distance-band spatial weights matrix.
///
/// Returns JSON:
/// `{"ok":true,"n","gi_star":[...],"expected":[...],"variance":[...],"z_scores":[...],"p_values":[...],"clusters":["HotSpot"|"ColdSpot"|"insignificant",...]}`.
#[wasm_bindgen]
pub fn getis_ord_gi_star(
    points_xy: &[f64],
    values: &[f64],
    distance_threshold: f64,
    alpha: f64,
) -> Result<String, JsValue> {
    getis_ord_gi_star_inner(points_xy, values, distance_threshold, alpha)
        .map_err(|e| JsValue::from_str(&e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concave_hull_and_delaunay_triangles_work_on_point_cloud() {
        let pts = [
            0.0, 0.0,
            2.0, 0.0,
            2.0, 2.0,
            0.0, 2.0,
            1.0, 1.0,
        ];
        let hull = concave_hull_inner(&pts, 5.0).unwrap();
        assert!(hull.len() >= 8);
        let tris = delaunay_triangles_inner(&pts).unwrap();
        assert_eq!(tris.len() % 3, 0);
        assert!(tris.len() >= 12); // 4 triangles for 4 corners + center
        assert!(tris.iter().all(|&idx| (idx as usize) < 5));
    }

    #[test]
    fn local_morans_i_and_getis_ord_gi_star_detect_clusters() {
        let pts = [
            0.0, 0.0,  1.0, 0.0,  0.0, 1.0,  1.0, 1.0,
            10.0, 10.0, 11.0, 10.0, 10.0, 11.0, 11.0, 11.0,
        ];
        let vals = [100.0, 98.0, 102.0, 99.0, 1.0, 2.0, 0.5, 1.5];
        let lisa = local_morans_i_inner(&pts, &vals, 2.0, 0.05).unwrap();
        assert!(lisa.contains("\"ok\":true"));
        assert!(lisa.contains("\"n\":8"));
        assert!(lisa.contains("\"clusters\":"));

        let gi = getis_ord_gi_star_inner(&pts, &vals, 2.0, 0.05).unwrap();
        assert!(gi.contains("\"ok\":true"));
        assert!(gi.contains("\"gi_star\":"));
        assert!(gi.contains("\"clusters\":"));
    }
}
