// src/rust/src/gwas/emmax.rs

//! EMMAX — efficient single-marker mixed-model association.
//!
//! Implements the EMMAX algorithm of Kang et al. (2010): instead of
//! re-estimating variance components for every marker, factor the
//! null-model $V = G \sigma^2_g + I \sigma^2_e$ **once** and reuse the
//! factorisation to compute Wald/likelihood-ratio tests for every marker
//! in turn.
//!
//! ## Algorithm
//!
//! 1. Fit the null mixed model $y = X\beta + u + \varepsilon$ via REML
//!    (handled upstream by [`crate::reml`]).
//! 2. Cholesky-factor $V$ once — encapsulated in
//!    [`crate::solver::factorized::FactorizedV`] for reuse.
//! 3. For each marker $j$:
//!    - Whiten the marker with the cached factor and project out the fixed
//!      effects, for all markers at once ([`FactorizedV::whiten`]).
//!    - Compute $\hat\beta_j$, its standard error, and the LR statistic.
//!    - Derive a $\chi^2$ $p$-value (df=1 for SNP, df=$h-1$ for MH).
//! 4. Loop over markers in parallel via rayon.
//!
//! ## Multi-allelic extension
//!
//! For MH blocks, the alleles are tested jointly, with a single per-block
//! LR with df=$h-1$ (fewer if an allele does not occur in the data). Effect-size aggregation follows the
//! weighted average used elsewhere in the package, keeping the output
//! shape consistent with the SNP path.
//!
//! ## Reference
//!
//! Kang, H. M., Sul, J. H., Service, S. K., et al. (2010). Variance
//! component model to account for sample structure in genome-wide
//! association studies. *Nat. Genet.*, 42:348–354.

use ndarray::{s, Array1, Array2, ArrayView1};
use rayon::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use super::{GwasError, GwasResult, StdResult};
use crate::solver::factorized::FactorizedV;

/// Compute the EMMAX Wald/LR statistic for a single SNP column.
///
/// # Model
///
/// Under the null mixed model
///     y = X·β + u + ε,   u ~ N(0, σ²_g · K),   ε ~ N(0, σ²_e · I)
/// already fit by REML, the per-marker working model adds a single
/// candidate fixed-effect column x_j:
///     y = X·β + x_j · b_j + u + ε.
///
/// # Test statistic
///
/// With `P = V⁻¹ − V⁻¹ X (X' V⁻¹ X)⁻¹ X' V⁻¹`, which takes out the fixed
/// effects (the intercept included, so the marker need not be centred),
///
///     I_j  =  x_j' P x_j,
///     b̂_j  =  x_j' P y / I_j,
///     SE_j =  I_j⁻¹/²,
///     LR_j =  ½ · I_j · b̂_j²  =  ½ · (b̂_j / SE_j)²,
///     p_j  =  P( χ²₁ > 2 · LR_j ).
///
/// `info` is `I_j`, `score` is `x_j' P y`, and `raw_info` is
/// `x_j' V⁻¹ x_j`, the scale for the guard below.
///
/// # Degenerate guard
///
/// A marker that the fixed effects explain completely (e.g. a monomorphic
/// locus) returns `(0, 0, 0, 1)`: no evidence against the null.
fn wald_snp(info: f64, raw_info: f64, score: f64) -> (f64, f64, f64, f64) {
    if info <= DEPENDENT * raw_info {
        return (0.0, 0.0, 0.0, 1.0);
    }
    let beta = score / info;
    let se = (1.0 / info).sqrt();
    let lr = 0.5 * (beta / se).powi(2);
    (beta, se, lr, compute_pval_chi2(2.0 * lr, 1))
}

/// Joint EMMAX test of the `h − 1` allele columns of one MH block.
///
/// ```text
/// A   = W_b' P W_b,          s = W_b' P y,
/// b̂   = A⁻¹ s,
/// LR  = ½ s' A⁻¹ s,          p = P(χ²_r > 2 LR),   r = rank(A).
/// ```
///
/// `info` is `A`, `score` is `s`, and `raw_info` holds the diagonal of
/// `W_b' V⁻¹ W_b`. A column that adds nothing to the ones before it (an
/// allele that does not occur in the data, or a duplicate) is left out: its
/// effect is 0 and it does not count in the degrees of freedom.
///
/// Returns `(‖b̂‖, SE summary, LR, p)`; the SE summary comes from the norm of
/// the diagonal of `A`.
fn wald_block(
    info: &Array2<f64>,
    raw_info: &[f64],
    score: ArrayView1<f64>,
) -> (f64, f64, f64, f64) {
    let k = info.ncols();

    // Cholesky A = L L' that skips dependent columns, with t = L⁻¹ s.
    let mut l = Array2::<f64>::zeros((k, k));
    let mut t = vec![0.0; k];
    let mut rank = 0;
    for j in 0..k {
        let row_j = l.row(j).to_owned();
        let pivot = info[[j, j]] - row_j.dot(&row_j);
        if pivot <= DEPENDENT * raw_info[j] {
            continue;
        }
        rank += 1;
        let d = pivot.sqrt();
        for i in j..k {
            l[[i, j]] = (info[[i, j]] - l.row(i).dot(&row_j)) / d;
        }
        t[j] = (score[j] - (0..j).map(|c| row_j[c] * t[c]).sum::<f64>()) / d;
    }
    if rank == 0 {
        return (0.0, 0.0, 0.0, 1.0);
    }

    // Back substitution L' b = t.
    let mut beta = vec![0.0; k];
    for j in (0..k).rev().filter(|&j| l[[j, j]] > 0.0) {
        let rest: f64 = (j + 1..k)
            .filter(|&i| l[[i, i]] > 0.0)
            .map(|i| l[[i, j]] * beta[i])
            .sum();
        beta[j] = (t[j] - rest) / l[[j, j]];
    }

    let lr = 0.5 * t.iter().map(|v| v * v).sum::<f64>();
    let beta_norm = beta.iter().map(|v| v * v).sum::<f64>().sqrt();
    let info_norm = info.diag().iter().map(|v| v * v).sum::<f64>().sqrt();
    (beta_norm, (1.0 / info_norm).sqrt(), lr, compute_pval_chi2(2.0 * lr, rank))
}

/// Run a full EMMAX GWAS scan over biallelic SNP markers.
///
/// # Arguments
///
/// - `w`: `(n, m)` SNP genotypes. Centering makes no difference as long as
///   `x` holds an intercept, because the fixed effects are projected out.
/// - `y`: length-`n` phenotype vector.
/// - `x`: `(n, c)` fixed-effects design.
/// - `v_factor`: pre-computed Cholesky factor of V, produced once
///   from the null-model REML fit.
///
/// # Algorithm
///
/// 1. Compute `P y = V⁻¹ y − V⁻¹ X (X' V⁻¹ X)⁻¹ X' V⁻¹ y` once
///    via the cached Cholesky factor — this is the residual phenotype
///    after accounting for fixed effects.
/// 2. Whiten all SNPs and project out the fixed effects
///    ([`FactorizedV::whiten`]).
/// 3. Compute the statistic of each SNP per [`wald_snp`].
/// 4. Collect the per-marker `(β̂, SE, LR, p)` tuples into a
///    [`GwasResult`].
///
/// # Performance
///
/// Total cost ≈ `O(n³)` for the one-time Cholesky + `m · O(n²)` for
/// the per-marker solves. Compared with re-fitting REML per marker
/// (which would be `m · O(n³)` plus the iteration count), EMMAX is
/// approximately `m`× cheaper — the entire reason the method exists.
///
/// # Errors
///
/// `GwasError::DimensionMismatch` if `y` and `w` have
/// incompatible shapes; `GwasError::LinAlgError` on a failed solve.
pub fn run_emmax_snp(
    w: &Array2<f64>,
    y: &Array1<f64>,
    x: &Array2<f64>,
    v_factor: &FactorizedV,
) -> StdResult<GwasResult, GwasError> {
    let n = w.nrows();
    let m = w.ncols();

    if y.len() != n {
        return Err(GwasError::DimensionMismatch(
            format!("y length {} != W nrows {}", y.len(), n)
        ));
    }

    // Pre-compute Py = V⁻¹y - V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹y
    // The projection removes the fixed effects from y
    let vinv_y = v_factor.compute_py(y, x)
        .map_err(|e| GwasError::LinAlgError(e.to_string()))?;

    let (z, raw) = v_factor.whiten(w, x)
        .map_err(|e| GwasError::LinAlgError(e.to_string()))?;
    let score = w.t().dot(&vinv_y);

    Ok(collect((0..m)
        .into_par_iter()
        .map(|j| {
            let zj = z.column(j);
            wald_snp(zj.dot(&zj), raw[j], score[j])
        })
        .collect()))
}

/// Run a full EMMAX GWAS scan over multi-allelic microhaplotype
/// blocks.
///
/// # Arguments
///
/// - `w_mh`: `(n, total_alleles)` W_αh matrix in column-major
///   block-stacked layout — block 1's `h_1 − 1` columns first, then
///   block 2's `h_2 − 1` columns, etc.
/// - `block_sizes`: length-`n_blocks` vector with `h_b − 1`, the
///   number of non-baseline columns per block. Used to slice
///   `w_mh` into per-block sub-matrices for the joint test.
/// - `y`, `x`, `v_factor`: same role as in [`run_emmax_snp`].
///
/// # Algorithm
///
/// 1. Compute `P y` once via the cached Cholesky factor.
/// 2. Whiten all columns and project out the fixed effects.
/// 3. For each block (parallel over blocks):
///    - Slice the corresponding columns out of the whitened markers.
///    - Run [`wald_block`] to obtain the joint
///      `(‖β̂‖, SE-summary, LR, χ²_{h_b − 1} p-value)`.
/// 4. Assemble the per-block tuples into a [`GwasResult`].
///
/// # Why a joint test per block
///
/// Testing each non-baseline column individually is statistically
/// inefficient because alleles within a block share information.
/// The joint test gains power proportional to `h_b − 1` whenever
/// the block carries any association at all. The price is a
/// (k − 1)-dimensional null distribution rather than scalar χ²_1.
///
/// # Errors
///
/// `GwasError::DimensionMismatch` for shape mismatches between
/// `w_mh`, `block_sizes`, and `y`. `GwasError::LinAlgError` on
/// a failed solve.
pub fn run_emmax_mh(
    w_mh: &Array2<f64>,
    block_sizes: &[usize],
    y: &Array1<f64>,
    x: &Array2<f64>,
    v_factor: &FactorizedV,
) -> StdResult<GwasResult, GwasError> {
    let n = w_mh.nrows();
    let n_blocks = block_sizes.len();

    if y.len() != n {
        return Err(GwasError::DimensionMismatch(
            format!("y length {} != W nrows {}", y.len(), n)
        ));
    }

    // Validate total columns
    let total_cols: usize = block_sizes.iter().sum();
    if w_mh.ncols() != total_cols {
        return Err(GwasError::DimensionMismatch(
            format!(
                "W ncols {} != sum(block_sizes) {}",
                w_mh.ncols(), total_cols
            )
        ));
    }

    // Pre-compute Py: y without the fixed effects
    let vinv_y = v_factor.compute_py(y, x)
        .map_err(|e| GwasError::LinAlgError(e.to_string()))?;

    // Build block column offsets
    let offsets: Vec<usize> = block_sizes
        .iter()
        .scan(0usize, |acc, &s| {
            let start = *acc;
            *acc += s;
            Some(start)
        })
        .collect();

    let (z, raw) = v_factor.whiten(w_mh, x)
        .map_err(|e| GwasError::LinAlgError(e.to_string()))?;
    let score = w_mh.t().dot(&vinv_y);

    Ok(collect((0..n_blocks)
        .into_par_iter()
        .map(|b| {
            let (from, to) = (offsets[b], offsets[b] + block_sizes[b]);
            let zb = z.slice(s![.., from..to]);
            wald_block(&zb.t().dot(&zb), &raw[from..to], score.slice(s![from..to]))
        })
        .collect()))
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Share of `x' V⁻¹ x` below which a column counts as explained by the fixed
/// effects or by the other columns of its block.
const DEPENDENT: f64 = 1e-10;

/// Turn the per-test `(beta, se, lr, p)` tuples into a [`GwasResult`].
fn collect(tests: Vec<(f64, f64, f64, f64)>) -> GwasResult {
    GwasResult::new(
        tests.iter().map(|t| t.2).collect(),
        tests.iter().map(|t| t.0).collect(),
        tests.iter().map(|t| t.1).collect(),
        tests.iter().map(|t| t.3).collect(),
    )
}

/// Chi-squared p-value: P(X > stat) where X ~ χ²(df)
fn compute_pval_chi2(stat: f64, df: usize) -> f64 {
    if stat <= 0.0 {
        return 1.0;
    }
    let chi2 = ChiSquared::new(df as f64)
        .expect("Invalid chi2 df");
    1.0 - chi2.cdf(stat)
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// V = I: P is then the projection off the columns of `x`.
    fn identity_v(n: usize) -> FactorizedV {
        FactorizedV::new(&[], &[1.0], n).unwrap()
    }

    #[test]
    fn snp_test_is_the_regression_and_ignores_centering() {
        // y on an intercept and w: Sxy / Sxx = 4 / 5, LR = 0.5 * 4² / 5.
        let (y, x) = (array![1.0, 0.0, 2.0, 3.0], Array2::ones((4, 1)));
        let w = array![[0.0, 10.0], [1.0, 11.0], [2.0, 12.0], [3.0, 13.0]];
        let r = run_emmax_snp(&w, &y, &x, &identity_v(4)).unwrap();
        for j in 0..2 {
            assert!((r.beta[j] - 0.8).abs() < 1e-10);
            assert!((r.lr[j] - 1.6).abs() < 1e-10);
            assert!((r.se[j] - 0.2f64.sqrt()).abs() < 1e-10);
        }
    }

    #[test]
    fn monomorphic_marker_is_null() {
        let (y, x) = (array![1.0, 0.0, 2.0, 0.5], Array2::ones((4, 1)));
        let w = array![[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [2.0, 0.0]];
        let r = run_emmax_snp(&w, &y, &x, &identity_v(4)).unwrap();
        assert_eq!((r.lr, r.pval), (vec![0.0; 2], vec![1.0; 2]));
    }

    #[test]
    fn block_of_one_column_equals_the_snp_test() {
        let (y, x) = (array![1.0, 0.0, 2.0, 3.0], Array2::ones((4, 1)));
        let w = array![[0.0], [1.0], [2.0], [1.0]];
        let v = identity_v(4);
        let a = run_emmax_snp(&w, &y, &x, &v).unwrap();
        let b = run_emmax_mh(&w, &[1], &y, &x, &v).unwrap();
        assert!((a.lr[0] - b.lr[0]).abs() < 1e-12);
        assert!((a.pval[0] - b.pval[0]).abs() < 1e-12);
    }

    #[test]
    fn dependent_columns_do_not_change_the_block_test() {
        // Block 1: two alleles. Block 2: the same with a column of zeros in
        // front and a duplicate behind. Block 3: no column.
        let y = array![1.0, 0.0, 2.0, 0.5, 1.7];
        let w = array![
            [0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            [0.0, 2.0, 0.0, 0.0, 2.0, 2.0],
        ];
        let r = run_emmax_mh(&w, &[2, 4, 0], &y, &Array2::ones((5, 1)), &identity_v(5)).unwrap();
        assert!(r.lr[0] > 0.0);
        assert!((r.lr[0] - r.lr[1]).abs() < 1e-12);
        assert!((r.pval[0] - r.pval[1]).abs() < 1e-12);
        assert!((r.beta[0] - r.beta[1]).abs() < 1e-12);
        assert_eq!((r.lr[2], r.pval[2]), (0.0, 1.0));
    }
}
