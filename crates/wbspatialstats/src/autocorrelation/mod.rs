// Spatial autocorrelation measures (Phase A & Phase A+: Permutation Testing)
//
// Provides global and local indicators of spatial association:
// - Global Moran's I: Overall spatial autocorrelation
// - Local Moran's I (LISA): Local clustering indicators
// - Getis-Ord G and G*: Hot/cold spot analysis
// - Nearest Neighbor Index (NNI): CSR hypothesis testing
// - Quadrat Analysis: Count-based spatial pattern analysis
//
// Phase A+ adds permutation-based inference (robust, distribution-free):
// - Permutation testing for Moran's I (global and local)
// - Permutation testing for Getis-Ord statistics
// - FDR-BH multiple testing correction

pub mod permutation;

use crate::weights::SpatialWeightsGraph;
use rayon::prelude::*;

// Re-export key permutation testing types for convenience
pub use permutation::{
    apply_fdr_bh_correction, getis_ord_gi_star_permutation, local_morans_i_permutation,
    morans_i_permutation, LocalPermutationTestResult, PermutationTestResult,
};

/// Result of global spatial autocorrelation analysis
#[derive(Debug, Clone)]
pub struct GlobalAutocorrelationResult {
    /// Statistic value (e.g., Moran's I)
    pub statistic: f64,
    /// Expected value under null hypothesis
    pub expected_value: f64,
    /// Variance of the statistic
    pub variance: f64,
    /// Standardized z-score
    pub z_score: f64,
    /// Two-tailed p-value
    pub p_value: f64,
    /// Number of features used in computation
    pub n_features: usize,
}

/// Result of local spatial association analysis (LISA)
#[derive(Debug, Clone)]
pub struct LocalAssociationResult {
    /// Local statistic value for each feature
    pub local_statistics: Vec<f64>,
    /// Expected value for each feature
    pub expected_values: Vec<f64>,
    /// Variance for each feature
    pub variances: Vec<f64>,
    /// Z-scores for each feature
    pub z_scores: Vec<f64>,
    /// P-values for each feature
    pub p_values: Vec<f64>,
    /// Cluster classification: "HH", "LL", "HL", "LH", "insignificant"
    pub cluster_types: Vec<String>,
}

/// Result of Getis-Ord G statistic analysis
#[derive(Debug, Clone)]
pub struct GetisOrdResult {
    /// G or G* statistic value
    pub statistic: f64,
    /// Expected value under null hypothesis
    pub expected_value: f64,
    /// Variance of the statistic
    pub variance: f64,
    /// Z-score
    pub z_score: f64,
    /// Two-tailed p-value
    pub p_value: f64,
}

/// Result of local Getis-Ord G* analysis (per-feature)
#[derive(Debug, Clone)]
pub struct LocalGetisOrdResult {
    /// Local G* statistic for each feature
    pub local_statistics: Vec<f64>,
    /// Expected values for each feature
    pub expected_values: Vec<f64>,
    /// Variances for each feature
    pub variances: Vec<f64>,
    /// Z-scores for each feature
    pub z_scores: Vec<f64>,
    /// P-values for each feature
    pub p_values: Vec<f64>,
    /// Cluster type: "HotSpot", "ColdSpot", "insignificant"
    pub cluster_types: Vec<String>,
}

/// Result of Nearest Neighbor Index analysis
#[derive(Debug, Clone)]
pub struct NearestNeighborIndexResult {
    /// Observed mean nearest neighbor distance
    pub observed_distance: f64,
    /// Expected mean nearest neighbor distance under CSR
    pub expected_distance: f64,
    /// Nearest Neighbor Index (ratio of observed to expected)
    pub nni: f64,
    /// Z-score for spatial clustering test
    pub z_score: f64,
    /// Two-tailed p-value
    pub p_value: f64,
    /// Interpretation: "Clustered", "Random", "Dispersed"
    pub interpretation: String,
}

/// Result of Quadrat analysis
#[derive(Debug, Clone)]
pub struct QuadratAnalysisResult {
    /// Chi-square test statistic
    pub chi_square: f64,
    /// Degrees of freedom
    pub degrees_of_freedom: usize,
    /// P-value
    pub p_value: f64,
    /// Variance-to-mean ratio (dispersion index)
    pub variance_mean_ratio: f64,
    /// Number of quadrats
    pub n_quadrats: usize,
}

/// Compute Global Moran's I with asymptotic inference
///
/// # Arguments
/// - `values`: Data values at features
/// - `weights`: Spatial weights graph
///
/// # Returns
/// Global Moran's I statistic and inference results
pub fn morans_i(values: &[f64], weights: &SpatialWeightsGraph) -> Result<GlobalAutocorrelationResult, String> {
    if values.len() != weights.n_features() {
        return Err("Values and weights must have same number of features".to_string());
    }

    if values.len() < 3 {
        return Err("At least 3 features required for Moran's I".to_string());
    }

    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let deviations: Vec<f64> = values.iter().map(|v| v - mean).collect();

    // Numerator: sum of cross-products of neighboring deviations
    let mut numerator = 0.0;
    let mut neighbor_count = 0usize;
    
    for (i, neighbors) in weights.neighbors.iter().enumerate() {
        for (j, weight) in neighbors {
            numerator += weight * deviations[i] * deviations[*j];
            neighbor_count += 1;
        }
    }

    // Denominator: sum of squared deviations
    let denominator: f64 = deviations.iter().map(|d| d * d).sum();

    if denominator == 0.0 {
        return Err("Deviations are zero; cannot compute Moran's I".to_string());
    }

    // Moran's I and Cliff & Ord (1981) randomization variance.
    let s0: f64 = weights.neighbors.iter().flatten().map(|(_, w)| w).sum();
    let expected_i = -1.0 / (n - 1.0);
    if s0 == 0.0 {
        return Ok(GlobalAutocorrelationResult {
            statistic: f64::NAN,
            expected_value: expected_i,
            variance: 0.0,
            z_score: f64::NAN,
            p_value: f64::NAN,
            n_features: values.len(),
        });
    }
    let i_stat = (n / s0) * (numerator / denominator);

    // Compute S1 = 0.5 * sum_{i,j} (w_ij + w_ji)^2 and S2 = sum_i (w_{i.} + w_{.i})^2
    let n_usize = values.len();
    let mut row_sums = vec![0.0; n_usize];
    let mut col_sums = vec![0.0; n_usize];
    let mut weight_map = std::collections::HashMap::<(usize, usize), f64>::new();
    for (i, neighbors) in weights.neighbors.iter().enumerate() {
        for &(j, w) in neighbors {
            row_sums[i] += w;
            col_sums[j] += w;
            *weight_map.entry((i, j)).or_insert(0.0) += w;
        }
    }
    let mut s1_double = 0.0;
    for (&(i, j), &wij) in &weight_map {
        let wji = weight_map.get(&(j, i)).copied().unwrap_or(0.0);
        if i <= j {
            let sum_pair = wij + wji;
            if i == j {
                s1_double += sum_pair * sum_pair;
            } else {
                s1_double += 2.0 * sum_pair * sum_pair;
            }
        } else if !weight_map.contains_key(&(j, i)) {
            s1_double += wij * wij;
        }
    }
    let s1 = 0.5 * s1_double;
    let s2: f64 = (0..n_usize)
        .map(|i| (row_sums[i] + col_sums[i]).powi(2))
        .sum();

    let variance = if neighbor_count > 0 && n > 3.0 {
        let m2 = denominator / n;
        let m4 = deviations.iter().map(|d| d.powi(4)).sum::<f64>() / n;
        let b2 = m4 / (m2 * m2);
        let a = n * ((n * n - 3.0 * n + 3.0) * s1 - n * s2 + 3.0 * s0 * s0);
        let b = b2 * ((n * n - n) * s1 - 2.0 * n * s2 + 6.0 * s0 * s0);
        let c = (n - 1.0) * (n - 2.0) * (n - 3.0) * s0 * s0;
        ((a - b) / c - expected_i * expected_i).max(0.0)
    } else if neighbor_count > 0 {
        // Normality fallback for n == 3 (where randomization denominator n-3 == 0).
        let e_i2 = (n * n * s1 - n * s2 + 3.0 * s0 * s0) / ((n * n - 1.0) * s0 * s0);
        (e_i2 - expected_i * expected_i).max(0.0)
    } else {
        0.0
    };

    let z_score = if variance > 0.0 {
        (i_stat - expected_i) / variance.sqrt()
    } else {
        0.0
    };
    let p_value = crate::weights::two_tailed_normal_p(z_score);

    Ok(GlobalAutocorrelationResult {
        statistic: i_stat,
        expected_value: expected_i,
        variance: variance.max(0.0),
        z_score,
        p_value,
        n_features: values.len(),
    })
}

/// Compute Local Moran's I (LISA) with cluster classification
///
/// # Arguments
/// - `values`: Data values at features
/// - `weights`: Spatial weights graph
/// - `alpha`: Significance threshold (e.g., 0.05)
///
/// # Returns
/// Per-feature LISA statistics with cluster types ("HH", "LL", "HL", "LH", "insignificant")
pub fn local_morans_i_lisa(values: &[f64], weights: &SpatialWeightsGraph, alpha: f64) -> Result<LocalAssociationResult, String> {
    if values.len() != weights.n_features() {
        return Err("Values and weights must have same number of features".to_string());
    }

    if values.len() < 3 {
        return Err("At least 3 features required".to_string());
    }

    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let centered: Vec<f64> = values.iter().map(|v| v - mean).collect();
    let s2: f64 = centered.iter().map(|z| z * z).sum::<f64>() / n;
    
    if s2 <= 0.0 {
        return Err("Data variance is zero; LISA is undefined".to_string());
    }

    let s = s2.sqrt();
    let z: Vec<f64> = centered.iter().map(|c| c / s).collect();
    let b2 = z.iter().map(|zi| zi.powi(4)).sum::<f64>() / n;

    let mut local_i = vec![0.0; values.len()];
    let mut expected_vals = vec![0.0; values.len()];
    let mut variances = vec![0.0; values.len()];
    let mut z_scores = vec![0.0; values.len()];
    let mut p_values = vec![0.0; values.len()];
    let mut cluster_types = vec!["insignificant".to_string(); values.len()];

    // Parallel computation of per-feature LISA statistics
    let results: Vec<_> = (0..values.len())
        .into_par_iter()
        .map(|i| {
            let mut lag_z = 0.0;
            let mut wi = 0.0;
            let mut wi2 = 0.0;

            for (j, w) in &weights.neighbors[i] {
                lag_z += w * z[*j];
                wi += w;
                wi2 += w * w;
            }

            if wi == 0.0 {
                return (
                    0.0, 0.0, 0.0, 0.0, 1.0, "insignificant".to_string(),
                );
            }

            let i_stat = z[i] * lag_z;
            let expected = -wi / (n - 1.0);
            let var_raw = ((n - b2) / (n - 1.0)) * wi2 + ((2.0 * b2 - n) / ((n - 1.0) * (n - 2.0))) * (wi * wi - wi2) - expected * expected;
            
            if var_raw.is_finite() && var_raw > 1.0e-12 {
                let zscore = (i_stat - expected) / var_raw.sqrt();
                let p = crate::weights::two_tailed_normal_p(zscore);
                let cluster = if p <= alpha {
                    if z[i] >= 0.0 && lag_z >= 0.0 {
                        "HH".to_string()
                    } else if z[i] < 0.0 && lag_z < 0.0 {
                        "LL".to_string()
                    } else if z[i] >= 0.0 && lag_z < 0.0 {
                        "HL".to_string()
                    } else {
                        "LH".to_string()
                    }
                } else {
                    "insignificant".to_string()
                };
                (i_stat, expected, var_raw, zscore, p, cluster)
            } else {
                (i_stat, expected, 0.0, 0.0, 1.0, "insignificant".to_string())
            }
        })
        .collect();

    // Unpack parallel results into output vectors
    for (i, (i_stat, expected, var_raw, zscore, p, cluster)) in results.into_iter().enumerate() {
        local_i[i] = i_stat;
        expected_vals[i] = expected;
        variances[i] = var_raw;
        z_scores[i] = zscore;
        p_values[i] = p;
        cluster_types[i] = cluster;
    }

    Ok(LocalAssociationResult {
        local_statistics: local_i,
        expected_values: expected_vals,
        variances,
        z_scores,
        p_values,
        cluster_types,
    })
}

/// Compute Getis-Ord G statistic for global hot/cold spot analysis
///
/// # Arguments
/// - `values`: Data values at features
/// - `weights`: Spatial weights graph (usually distance-based, symmetric)
///
/// # Returns
/// Global G statistic with inference
pub fn getis_ord_g(values: &[f64], weights: &SpatialWeightsGraph) -> Result<GetisOrdResult, String> {
    if values.len() != weights.n_features() {
        return Err("Values and weights must have same number of features".to_string());
    }

    if values.len() < 3 {
        return Err("At least 3 features required".to_string());
    }

    let n = values.len() as f64;
    let n_usize = values.len();
    let mut numerator = 0.0;
    let mut s0 = 0.0;
    let mut row_sums = vec![0.0; n_usize];
    let mut col_sums = vec![0.0; n_usize];
    let mut weight_map = std::collections::HashMap::<(usize, usize), f64>::new();

    for (i, neighbors) in weights.neighbors.iter().enumerate() {
        for &(j, weight) in neighbors {
            if i != j {
                numerator += weight * values[i] * values[j];
                s0 += weight;
                row_sums[i] += weight;
                col_sums[j] += weight;
                *weight_map.entry((i, j)).or_insert(0.0) += weight;
            }
        }
    }

    let d1: f64 = values.iter().sum();
    let d2: f64 = values.iter().map(|v| v * v).sum();
    let denom_x = d1 * d1 - d2;

    if denom_x == 0.0 || s0 == 0.0 {
        return Err("Cannot compute G: zero sum or weights".to_string());
    }

    let g = numerator / denom_x;
    let expected_g = s0 / (n * (n - 1.0));

    let mut s1_double = 0.0;
    for (&(i, j), &wij) in &weight_map {
        let wji = weight_map.get(&(j, i)).copied().unwrap_or(0.0);
        if i < j {
            let sum_pair = wij + wji;
            s1_double += 2.0 * sum_pair * sum_pair;
        } else if !weight_map.contains_key(&(j, i)) {
            s1_double += wij * wij;
        }
    }
    let s1 = 0.5 * s1_double;
    let s2: f64 = (0..n_usize)
        .map(|i| (row_sums[i] + col_sums[i]).powi(2))
        .sum();

    let variance = if n > 3.0 {
        let d3: f64 = values.iter().map(|v| v.powi(3)).sum();
        let d4: f64 = values.iter().map(|v| v.powi(4)).sum();
        let b0 = (n * n - 3.0 * n + 3.0) * s1 - n * s2 + 3.0 * s0 * s0;
        let b1 = -((n * n - n) * s1 - 2.0 * n * s2 + 6.0 * s0 * s0);
        let b2 = -(2.0 * n * s1 - (n + 3.0) * s2 + 6.0 * s0 * s0);
        let b3 = 4.0 * (n - 1.0) * s1 - 2.0 * (n + 1.0) * s2 + 8.0 * s0 * s0;
        let b4 = s1 - s2 + s0 * s0;
        let e_g2_num = b0 * d2 * d2
            + b1 * d4
            + b2 * d1 * d1 * d2
            + b3 * d1 * d3
            + b4 * d1.powi(4);
        let e_g2_den = denom_x * denom_x * n * (n - 1.0) * (n - 2.0) * (n - 3.0);
        if e_g2_den > 0.0 {
            (e_g2_num / e_g2_den - expected_g * expected_g).max(0.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let z_score = if variance > 0.0 { (g - expected_g) / variance.sqrt() } else { 0.0 };
    let p_value = crate::weights::two_tailed_normal_p(z_score);

    Ok(GetisOrdResult {
        statistic: g,
        expected_value: expected_g,
        variance,
        z_score,
        p_value,
    })
}

/// Compute local Getis-Ord G* statistic (includes self, Ord & Getis 1995)
///
/// # Arguments
/// - `values`: Data values at features
/// - `weights`: Spatial weights graph (if a row omits self-weight `i`, `w_ii = 1.0` is included)
/// - `alpha`: Significance threshold
///
/// # Returns
/// Per-feature G* statistics with cluster types ("HotSpot", "ColdSpot", "insignificant")
pub fn getis_ord_g_star(values: &[f64], weights: &SpatialWeightsGraph, alpha: f64) -> Result<LocalGetisOrdResult, String> {
    compute_local_getis_ord(values, weights, alpha, true)
}

/// Compute local Getis-Ord Gi statistic (excludes self, Ord & Getis 1995)
pub fn getis_ord_g_local(values: &[f64], weights: &SpatialWeightsGraph, alpha: f64) -> Result<LocalGetisOrdResult, String> {
    compute_local_getis_ord(values, weights, alpha, false)
}

fn compute_local_getis_ord(
    values: &[f64],
    weights: &SpatialWeightsGraph,
    alpha: f64,
    include_self: bool,
) -> Result<LocalGetisOrdResult, String> {
    if values.len() != weights.n_features() {
        return Err("Values and weights must have same number of features".to_string());
    }

    if values.len() < 3 {
        return Err("At least 3 features required".to_string());
    }

    let n = values.len() as f64;
    let sum_val: f64 = values.iter().sum();
    let sum_sq: f64 = values.iter().map(|v| v * v).sum();
    let mean_all = sum_val / n;
    let var_all = (sum_sq / n - mean_all * mean_all).max(0.0);
    let s_all = var_all.sqrt();

    let results: Vec<_> = (0..values.len())
        .into_par_iter()
        .map(|i| {
            let mut sum_wx = 0.0;
            let mut wi = 0.0;
            let mut wi2 = 0.0;
            let mut has_self = false;

            for &(j, w) in &weights.neighbors[i] {
                if j == i {
                    if !include_self {
                        continue;
                    }
                    has_self = true;
                }
                sum_wx += w * values[j];
                wi += w;
                wi2 += w * w;
            }

            if include_self && !has_self {
                sum_wx += values[i];
                wi += 1.0;
                wi2 += 1.0;
            }

            if wi == 0.0 {
                return (0.0, 0.0, 0.0, 0.0, 1.0, "insignificant".to_string());
            }

            let (n_eff, x_bar, s_val) = if include_self {
                (n, mean_all, s_all)
            } else {
                let n_m1 = n - 1.0;
                let mean_ex = (sum_val - values[i]) / n_m1;
                let sq_ex = (sum_sq - values[i] * values[i]) / n_m1;
                (n_m1, mean_ex, (sq_ex - mean_ex * mean_ex).max(0.0).sqrt())
            };

            let expected = x_bar * wi;
            let denom_inner = if n_eff > 1.0 {
                ((n_eff * wi2 - wi * wi) / (n_eff - 1.0)).max(0.0)
            } else {
                0.0
            };
            let variance = s_val * s_val * denom_inner;
            let denom = s_val * denom_inner.sqrt();

            if denom > 0.0 && denom.is_finite() {
                let zscore = (sum_wx - expected) / denom;
                let p = crate::weights::two_tailed_normal_p(zscore);
                let cluster = if p <= alpha {
                    if zscore > 0.0 {
                        "HotSpot".to_string()
                    } else {
                        "ColdSpot".to_string()
                    }
                } else {
                    "insignificant".to_string()
                };
                (sum_wx, expected, variance, zscore, p, cluster)
            } else {
                (sum_wx, expected, 0.0, 0.0, 1.0, "insignificant".to_string())
            }
        })
        .collect();

    let mut local_g = vec![0.0; values.len()];
    let mut expected_vals = vec![0.0; values.len()];
    let mut variances = vec![0.0; values.len()];
    let mut z_scores = vec![0.0; values.len()];
    let mut p_values = vec![0.0; values.len()];
    let mut cluster_types = vec!["insignificant".to_string(); values.len()];

    for (i, (g, exp, var, z, p, cluster)) in results.into_iter().enumerate() {
        local_g[i] = g;
        expected_vals[i] = exp;
        variances[i] = var;
        z_scores[i] = z;
        p_values[i] = p;
        cluster_types[i] = cluster;
    }

    Ok(LocalGetisOrdResult {
        local_statistics: local_g,
        expected_values: expected_vals,
        variances,
        z_scores,
        p_values,
        cluster_types,
    })
}

/// Compute Nearest Neighbor Index for spatial point pattern analysis
///
/// # Arguments
/// - `coordinates`: (x, y) coordinates of points
///
/// # Returns
/// NNI statistic with interpretation ("Clustered", "Random", "Dispersed")
pub fn nearest_neighbor_index(coordinates: &[(f64, f64)]) -> Result<NearestNeighborIndexResult, String> {
    if coordinates.len() < 2 {
        return Err("At least 2 points required for NNI".to_string());
    }

    let n = coordinates.len();
    let mut sum_nn_dist = 0.0;

    // Find nearest neighbor distance for each point
    for i in 0..n {
        let mut min_dist = f64::INFINITY;
        for j in 0..n {
            if i != j {
                let dx = coordinates[i].0 - coordinates[j].0;
                let dy = coordinates[i].1 - coordinates[j].1;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < min_dist {
                    min_dist = dist;
                }
            }
        }
        sum_nn_dist += min_dist;
    }

    let observed = sum_nn_dist / n as f64;

    // Compute study area bounds
    let min_x = coordinates.iter().map(|(x, _)| x).copied().fold(f64::INFINITY, f64::min);
    let max_x = coordinates.iter().map(|(x, _)| x).copied().fold(f64::NEG_INFINITY, f64::max);
    let min_y = coordinates.iter().map(|(_, y)| y).copied().fold(f64::INFINITY, f64::min);
    let max_y = coordinates.iter().map(|(_, y)| y).copied().fold(f64::NEG_INFINITY, f64::max);

    let area = (max_x - min_x) * (max_y - min_y);
    if area <= 0.0 {
        return Err("Study area has zero or negative area".to_string());
    }

    // Expected NNI under complete spatial randomness (CSR)
    let density = n as f64 / area;
    let expected = 0.5 / density.sqrt();

    let nni = observed / expected;

    // Clark & Evans (1954) variance of mean nearest-neighbor distance under CSR:
    // Var(r_obs) = ((4 - pi) / (4 * pi)) * A / n^2, SE = 0.26136 * sqrt(A) / n.
    let var_nni = ((4.0 - std::f64::consts::PI) / (4.0 * std::f64::consts::PI))
        * area
        / (n as f64).powi(2);
    let se_nni = var_nni.sqrt();

    let z_score = (observed - expected) / se_nni;
    let p_value = crate::weights::two_tailed_normal_p(z_score);

    let interpretation = if nni < 0.5 {
        "Clustered".to_string()
    } else if nni > 1.5 {
        "Dispersed".to_string()
    } else {
        "Random".to_string()
    };

    Ok(NearestNeighborIndexResult {
        observed_distance: observed,
        expected_distance: expected,
        nni,
        z_score,
        p_value,
        interpretation,
    })
}

/// Perform Quadrat Analysis for testing spatial randomness
///
/// # Arguments
/// - `coordinates`: (x, y) coordinates of points
/// - `rows`: Number of rows in quadrat grid
/// - `cols`: Number of columns in quadrat grid
///
/// # Returns
/// Chi-square test statistic with variance-to-mean ratio
pub fn quadrat_analysis(coordinates: &[(f64, f64)], rows: usize, cols: usize) -> Result<QuadratAnalysisResult, String> {
    if coordinates.is_empty() {
        return Err("At least one point required".to_string());
    }

    if rows == 0 || cols == 0 {
        return Err("rows and cols must be > 0".to_string());
    }

    let n_points = coordinates.len();
    let min_x = coordinates.iter().map(|(x, _)| x).copied().fold(f64::INFINITY, f64::min);
    let max_x = coordinates.iter().map(|(x, _)| x).copied().fold(f64::NEG_INFINITY, f64::max);
    let min_y = coordinates.iter().map(|(_, y)| y).copied().fold(f64::INFINITY, f64::min);
    let max_y = coordinates.iter().map(|(_, y)| y).copied().fold(f64::NEG_INFINITY, f64::max);

    let dx = (max_x - min_x) / cols as f64;
    let dy = (max_y - min_y) / rows as f64;

    if !dx.is_finite() || !dy.is_finite() || dx <= 0.0 || dy <= 0.0 {
        return Err("Study area bounds invalid".to_string());
    }

    let mut counts = vec![0usize; rows * cols];
    for (x, y) in coordinates {
        let col = ((x - min_x) / dx) as usize;
        let row = ((y - min_y) / dy) as usize;
        let col_clamped = col.min(cols - 1);
        let row_clamped = row.min(rows - 1);
        counts[row_clamped * cols + col_clamped] += 1;
    }

    let expected = n_points as f64 / (rows * cols) as f64;
    let mut chi_square = 0.0;
    let mut sum_sq = 0.0;

    for count in &counts {
        let diff = *count as f64 - expected;
        chi_square += diff * diff / expected;
        sum_sq += (*count as f64) * (*count as f64);
    }

    let variance = sum_sq / (rows * cols) as f64 - expected * expected;
    let vmr = variance / expected;

    let df = (rows * cols - 1) as usize;
    let p_value = chi_square_cdf(chi_square, df as f64);

    Ok(QuadratAnalysisResult {
        chi_square,
        degrees_of_freedom: df,
        p_value: 1.0 - p_value,
        variance_mean_ratio: vmr,
        n_quadrats: rows * cols,
    })
}

/// Approximate chi-square CDF using Cornish-Fisher expansion
fn chi_square_cdf(x: f64, k: f64) -> f64 {
    if x < 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        return 0.0;
    }

    // Approximate: for large k, χ²(k) ≈ N(k, 2k)
    let mean = k;
    let std = (2.0 * k).sqrt();
    let z = (x - mean) / std;
    crate::weights::normal_cdf(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_weights() -> SpatialWeightsGraph {
        SpatialWeightsGraph {
            neighbors: vec![
                vec![(1, 1.0)],
                vec![(0, 1.0), (2, 1.0)],
                vec![(1, 1.0)],
            ],
            diagnostics: crate::weights::SpatialWeightsDiagnostics {
                n_features: 3,
                n_islands: 0,
                neighbor_count_min: 1,
                neighbor_count_mean: 1.33,
                neighbor_count_max: 2,
                connected_component_count: 1,
                row_standardized: false,
                dropped_feature_count: 0,
            },
            warnings: vec![],
        }
    }

    #[test]
    fn test_morans_i_requires_enough_features() {
        let weights = SpatialWeightsGraph {
            neighbors: vec![vec![(1, 1.0)], vec![(0, 1.0)]],
            diagnostics: crate::weights::SpatialWeightsDiagnostics {
                n_features: 2,
                n_islands: 0,
                neighbor_count_min: 1,
                neighbor_count_mean: 1.0,
                neighbor_count_max: 1,
                connected_component_count: 1,
                row_standardized: false,
                dropped_feature_count: 0,
            },
            warnings: vec![],
        };
        let values = vec![1.0, 2.0];
        assert!(morans_i(&values, &weights).is_err());
    }

    #[test]
    fn test_morans_i_basic() {
        let weights = simple_weights();
        let values = vec![1.0, 2.0, 3.0];
        let result = morans_i(&values, &weights);
        assert!(result.is_ok());
        let r = result.unwrap();
        assert!(r.statistic.is_finite());
        assert!(r.z_score.is_finite());
        assert!(r.p_value > 0.0 && r.p_value <= 1.0);
    }

    #[test]
    fn test_lisa_basic() {
        let weights = simple_weights();
        let values = vec![1.0, 2.0, 1.0];
        let result = local_morans_i_lisa(&values, &weights, 0.05);
        assert!(result.is_ok());
        let r = result.unwrap();
        assert_eq!(r.local_statistics.len(), 3);
        assert_eq!(r.cluster_types.len(), 3);
        for p in &r.p_values {
            assert!(*p > 0.0 && *p <= 1.0 || !p.is_finite());
        }
    }

    #[test]
    fn test_lisa_zero_variance() {
        let weights = simple_weights();
        let values = vec![5.0, 5.0, 5.0];  // constant
        let result = local_morans_i_lisa(&values, &weights, 0.05);
        assert!(result.is_err());
    }

    #[test]
    fn test_getis_ord_g_basic() {
        let weights = simple_weights();
        let values = vec![1.0, 5.0, 2.0];
        let result = getis_ord_g(&values, &weights);
        assert!(result.is_ok());
        let r = result.unwrap();
        assert!(r.statistic.is_finite());
        assert!(r.z_score.is_finite());
    }

    #[test]
    fn test_getis_ord_g_star_basic() {
        let weights = simple_weights();
        let values = vec![1.0, 5.0, 2.0];
        let result = getis_ord_g_star(&values, &weights, 0.05);
        assert!(result.is_ok());
        let r = result.unwrap();
        assert_eq!(r.local_statistics.len(), 3);
        assert_eq!(r.cluster_types.len(), 3);
    }

    #[test]
    fn test_nni_basic() {
        let coords = vec![(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)];
        let result = nearest_neighbor_index(&coords);
        assert!(result.is_ok());
        let r = result.unwrap();
        assert!(r.observed_distance > 0.0);
        assert!(r.expected_distance > 0.0);
        assert!(r.nni.is_finite());
        assert!(!r.interpretation.is_empty());
    }

    #[test]
    fn test_nni_insufficient_points() {
        let coords = vec![(0.0, 0.0)];
        let result = nearest_neighbor_index(&coords);
        assert!(result.is_err());
    }

    #[test]
    fn test_quadrat_basic() {
        let coords = vec![(0.1, 0.1), (0.5, 0.5), (0.9, 0.9), (0.2, 0.8), (0.7, 0.3)];
        let result = quadrat_analysis(&coords, 2, 2);
        assert!(result.is_ok());
        let r = result.unwrap();
        assert!(r.chi_square >= 0.0);
        assert!(r.variance_mean_ratio >= 0.0);
        assert_eq!(r.n_quadrats, 4);
    }

    #[test]
    fn test_quadrat_empty() {
        let coords: Vec<(f64, f64)> = vec![];
        let result = quadrat_analysis(&coords, 2, 2);
        assert!(result.is_err());
    }

    #[test]
    fn test_getis_ord_gi_star_vs_gi_hotspot_and_lisa_island_p() {
        // 16 points in a 4x4 grid with a strong hot spot cluster in the top-left corner.
        let mut coords = Vec::new();
        let mut values = Vec::new();
        for r in 0..4 {
            for c in 0..4 {
                coords.push((c as f64 * 100.0, r as f64 * 100.0));
                let v = if r <= 1 && c <= 1 { 50.0 } else { 10.0 };
                values.push(v);
            }
        }
        // Binary distance band (radius 150 m, excluding self).
        let mut neighbors = vec![Vec::new(); coords.len()];
        for i in 0..coords.len() {
            for j in 0..coords.len() {
                if i == j {
                    continue;
                }
                let dx = coords[i].0 - coords[j].0;
                let dy = coords[i].1 - coords[j].1;
                if (dx * dx + dy * dy).sqrt() <= 150.0 {
                    neighbors[i].push((j, 1.0));
                }
            }
        }
        let weights = SpatialWeightsGraph {
            neighbors,
            diagnostics: crate::weights::SpatialWeightsDiagnostics {
                n_features: coords.len(),
                n_islands: 0,
                neighbor_count_min: 3,
                neighbor_count_mean: 5.0,
                neighbor_count_max: 8,
                connected_component_count: 1,
                row_standardized: false,
                dropped_feature_count: 0,
            },
            warnings: vec![],
        };

        let g_star = getis_ord_g_star(&values, &weights, 0.05).unwrap();
        let g_local = getis_ord_g_local(&values, &weights, 0.05).unwrap();
        // Corner hot spot (index 0) must have strongly positive z-score > 1.96
        assert!(g_star.z_scores[0] > 1.96, "expected hot spot z > 1.96, got {}", g_star.z_scores[0]);
        assert_eq!(g_star.cluster_types[0], "HotSpot");
        // Gi* and Gi must differ because Gi* includes self.
        assert!((g_star.z_scores[0] - g_local.z_scores[0]).abs() > 1e-3);

        // LISA island must report p = 1.0, not 0.0.
        let mut island_w = simple_weights();
        island_w.neighbors[2].clear();
        let lisa = local_morans_i_lisa(&[1.0, 5.0, 2.0], &island_w, 0.05).unwrap();
        assert_eq!(lisa.p_values[2], 1.0);

        // Clark-Evans NNI z-score must be invariant to uniform coordinate scaling (m vs km).
        let nni_m = nearest_neighbor_index(&coords).unwrap();
        let coords_km: Vec<(f64, f64)> = coords.iter().map(|&(x, y)| (x * 0.001, y * 0.001)).collect();
        let nni_km = nearest_neighbor_index(&coords_km).unwrap();
        assert!((nni_m.z_score - nni_km.z_score).abs() < 1e-10);
    }
}
