//! Haseman–Elston regression for variance-component estimation.
//!
//! ## Model
//!
//! Given adjusted phenotypes $\hat{y}_i$ (residuals from fixed effects),
//! HE regresses pairwise products on entries of the relationship matrices:
//!
//! ```text
//! ŷ_i · ŷ_j = μ + Σ_k K_k[i,j] · h²_k + e_ij
//! ```
//!
//! where $K_k$ is the $k$-th relationship matrix (additive G, dominance D,
//! pedigree A, etc.) and $h^2_k$ is the corresponding heritability
//! component. The off-diagonal regression is closed form (one OLS solve)
//! and yields unbiased starting values for AI/EM-REML.
//!
//! ## When to use
//!
//! - **Starting values** for AI / EM iterations (default in
//!   [`super::adaptive`]).
//! - **Quick check** on a new dataset to see whether the variance
//!   structure is identifiable before committing to slow iterative REML.
//! - **Sanity baseline** when AI/EM produce suspicious estimates.
//!
//! ## Limitations
//!
//! HE assumes the residuals are well-modelled by additive variance
//! components, and the closed-form OLS step does not account for
//! correlation between pairwise products. The resulting estimates are
//! consistent but inefficient (higher variance than ML/REML).
//!
//! ## Numerical details
//!
//! Pairwise products are accumulated in parallel via rayon.

use ndarray::{Array1, Array2};
use ndarray_linalg::Solve;
use rayon::prelude::*;

use super::{RemlData, RemlError, RemlState, VarianceComponents, StdResult};

/// Haseman-Elston (HE) regression for variance component estimation
///
/// Model: y_hat_i * y_hat_j = mu + sum_k( K_k[i,j] * h2_k ) + e_ij
/// where y_hat = adjusted phenotype (residuals from fixed effects)
///
/// Solves via OLS: beta = (Z'Z)^-1 Z'r
/// where Z = [1, K1_ij, K2_ij, ...] and r = y_hat_i * y_hat_j
///
/// Returns starting values for AI-REML or final estimates if n >= 50k
pub fn run_he_regression(
    data: &RemlData,
    _tol: f64,
) -> StdResult<VarianceComponents, RemlError>  {
    let n = data.n;
    let n_random = data.n_random;

    // ============================================================
    // Step 1 — Project out fixed effects.
    //
    //     y_hat = M · y,    M = I − X (X'X)⁻¹ X'
    //
    // M is the orthogonal projector onto the null space of X', so
    // y_hat lives in the (n − rank(X))-dimensional residual space.
    // All subsequent computation uses y_hat in place of y; this is what
    // makes HE a *restricted* maximum-likelihood-style method.
    // ============================================================
    let y_hat = adjust_fixed_effects(&data.y, &data.x)?;

    // ============================================================
    // Step 2 — Build the HE pairwise design.
    //
    // For every distinct pair (i, j) with i < j, the HE model says
    //     E[ y_hat_i · y_hat_j ] = μ + Σ_k K_k[i, j] · h²_k
    // where K_k is the k-th relationship matrix and h²_k is its
    // heritability contribution. Stack these over all n(n−1)/2 pairs:
    //
    //     r ∈ ℝ^{n(n−1)/2},   r_{ij} = y_hat_i · y_hat_j
    //     Z ∈ ℝ^{n(n−1)/2 × (n_random+1)}
    //     Z[(i,j), :] = [1,  K_1[i,j],  K_2[i,j],  ...,  K_K[i,j]]
    //
    // The intercept column absorbs μ; columns 1..K give the per-
    // component slopes that OLS will return as h² estimates. Only
    // Z'Z and Z'r are needed, so Z and r are never stored.
    // ============================================================
    let (ztz, ztr) = he_normal_equations(&data.g_list, &y_hat);

    // ============================================================
    // Step 3 — Closed-form OLS solution.
    //
    //     β = (Z'Z)⁻¹ Z'r
    //
    // β[0] is the estimate of μ (HE intercept) and β[1..] are the
    // heritability estimates ĥ²_k, one per relationship matrix. We
    // surface a SingularAI error if Z'Z is rank-deficient — this
    // happens when two K_k matrices are collinear (e.g. requesting
    // both an additive and a pedigree component when the pedigree is
    // saturated) and signals an identifiability problem upstream.
    // ============================================================
    let beta = ztz.solve(&ztr)
        .map_err(|_| RemlError::SingularAI)?;

    // ============================================================
    // Step 4 — Rescale heritabilities to variance components.
    //
    //     σ²_k = Var(y_hat) · h²_k        (k = 1..K)
    //     σ²_e = Var(y_hat) · (1 − Σ_k h²_k)
    //
    // Var(y_hat) is the sample variance of the residual phenotype,
    // estimated with the standard n−1 denominator. We constrain
    // each h²_k ∈ [0.01, 0.99] and h²_e ≥ 0.01 to avoid degenerate
    // starting values for downstream AI / EM iterations — HE itself
    // is unbiased but can produce negative h² estimates on noisy
    // data; clipping yields valid σ² that AI can then refine.
    // ============================================================
    let var_yhat: f64 = {
        let mean = y_hat.mean().unwrap_or(0.0);
        y_hat.iter().map(|&v| (v - mean).powi(2)).sum::<f64>()
            / (n - 1) as f64
    };

    // beta[0] = intercept (mu), beta[1..] = h2 estimates
    let mut sigma2 = Vec::with_capacity(n_random + 1);
    let mut h2_sum = 0.0f64;

    for k in 1..=n_random {
        // Constrain h2 to [0.01, 0.99] to avoid degenerate starting values
        let h2_k = beta[k].max(0.01).min(0.99);
        sigma2.push(var_yhat * h2_k);
        h2_sum += h2_k;
    }

    // sigma2_e = var(y_hat) * (1 - sum(h2_k))
    let h2_e = (1.0 - h2_sum).max(0.01);
    sigma2.push(var_yhat * h2_e);

    // Compute approximate log-likelihood at HE estimates
    let loglik = RemlState::new(data, &sigma2)?.loglik()?;

    Ok(VarianceComponents::new(
        sigma2,
        loglik,
        1,
        "HE",
        true,
    ))
}

/// `Z'Z` and `Z'r` of the HE regression, summed over all pairs `i < j`
/// without storing them (they would take `(K + 2) / 2` matrices of n × n).
///
/// One partial sum per column `j` (the G matrices from R are
/// column-major), added up in order: the digits do not depend on the
/// number of threads.
fn he_normal_equations(
    g_list: &[(Array2<f64>, String)],
    y_hat: &Array1<f64>,
) -> (Array2<f64>, Array1<f64>) {
    let c = g_list.len() + 1; // intercept + one per G matrix

    // upper triangle of [Z'Z | Z'r]
    let parts: Vec<Array2<f64>> = (0..y_hat.len())
        .into_par_iter()
        .map(|j| {
            let g_j: Vec<_> = g_list.iter().map(|(g, _)| g.column(j)).collect();
            let mut sums = Array2::<f64>::zeros((c, c + 1));
            let mut row = vec![1.0f64; c + 1]; // [1, K1_ij, K2_ij, ..., r_ij]
            for i in 0..j {
                for (z, g) in row[1..c].iter_mut().zip(&g_j) {
                    *z = g[i];
                }
                row[c] = y_hat[i] * y_hat[j];
                for a in 0..c {
                    for b in a..=c {
                        sums[[a, b]] += row[a] * row[b];
                    }
                }
            }
            sums
        })
        .collect();
    let sums = parts.iter().fold(Array2::<f64>::zeros((c, c + 1)), |acc, p| acc + p);

    let ztz = Array2::from_shape_fn((c, c), |(a, b)| sums[[a.min(b), a.max(b)]]);
    (ztz, sums.column(c).to_owned())
}

/// Adjust phenotype for fixed effects via OLS projection
/// y_hat = y - X(X'X)^-1 X'y
fn adjust_fixed_effects(
    y: &Array1<f64>,
    x: &Array2<f64>,
) -> StdResult<Array1<f64>, RemlError> {
    let xtx = x.t().dot(x);
    let xty = x.t().dot(y);

    let b_hat = xtx.solve(&xty)
        .map_err(|_| RemlError::LinAlgError(
            "X'X is singular — check fixed effects matrix".to_string()
        ))?;

    // y_hat = y - X * b_hat
    Ok(y - &x.dot(&b_hat))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_equations_match_the_explicit_design() {
        let n = 7;
        let g = |a: f64| Array2::from_shape_fn((n, n), |(i, j)| {
            ((i.min(j) as f64 + 1.0) * a + i.max(j) as f64).sin()
        });
        let g_list = vec![(g(0.7), "a".to_string()), (g(1.9), "b".to_string())];
        let y = Array1::from_shape_fn(n, |i| (i as f64 * 1.3).cos());

        // Z and r written out pair by pair
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
        let z = Array2::from_shape_fn((pairs.len(), 3), |(p, k)| {
            if k == 0 { 1.0 } else { g_list[k - 1].0[[pairs[p].0, pairs[p].1]] }
        });
        let r = Array1::from_shape_fn(pairs.len(), |p| y[pairs[p].0] * y[pairs[p].1]);

        let (ztz, ztr) = he_normal_equations(&g_list, &y);
        assert!((&ztz - &z.t().dot(&z)).iter().all(|e| e.abs() < 1e-12));
        assert!((&ztr - &z.t().dot(&r)).iter().all(|e| e.abs() < 1e-12));
    }
}
