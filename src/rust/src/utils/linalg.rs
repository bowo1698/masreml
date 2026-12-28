// src/utils/linalg.rs

//! Shared linear algebra primitives.
//!
//! Thin wrappers around `ndarray_linalg` LAPACK bindings plus a few
//! REML-specific helpers that appear in more than one place:
//!
//! - `log_det_cholesky(L)` — log-determinant via Cholesky factor, used to
//!   evaluate the REML log-likelihood.
//! - `set_num_threads(n)` — global rayon thread-pool configuration. Called
//!   once at the top of [`crate::reml::adaptive`] so all parallel sections
//!   honour the same thread count.
//!
//! Functions are deliberately small and unit-testable in isolation; they
//! exist here rather than inlined into their callers so all REML
//! algorithms share the same numerically tested implementations.

use ndarray::Array2;
use rayon::ThreadPoolBuilder;
use crate::matrix::MatrixError;

/// Compute `log |V|` via Cholesky.
///
/// # Identity
///
/// If `V = L · L'` is the Cholesky factorisation, then
///
/// ```text
/// |V| = |L · L'| = |L|² = (Π_i L_{ii})²,
/// log |V| = 2 · Σ_i log(L_{ii}).
/// ```
///
/// This is more numerically stable than computing `|V|` from the
/// product of diagonal entries: summing logs avoids overflow /
/// underflow for the determinants of large or near-singular V that
/// appear in REML log-likelihood evaluations.
///
/// # Errors
///
/// `MatrixError::NotPositiveDefinite` if `V` is not positive
/// definite (Cholesky requires PD; a near-zero pivot here usually
/// signals a degenerate variance-component combination).
pub fn log_det_cholesky(v: &Array2<f64>) -> std::result::Result<f64, MatrixError> {
    use ndarray_linalg::{Cholesky, UPLO};
    let l = v.cholesky(UPLO::Lower)
        .map_err(|_| MatrixError::NotPositiveDefinite)?;
    let log_det = l.diag()
        .iter()
        .map(|&x: &f64| x.ln())
        .sum::<f64>() * 2.0;
    Ok(log_det)
}

/// Configure the global thread count for both Rayon and the BLAS
/// backend used by `ndarray_linalg`.
///
/// # Why both
///
/// - **Rayon** parallelises the high-level loops in `masreml`
///   (pairwise products in HE regression, per-marker EMMAX,
///   per-column linear solves). Without an explicit setting, Rayon
///   uses all available CPU cores.
/// - **OpenBLAS** parallelises every dense matrix operation
///   underneath `ndarray_linalg`. Without an explicit setting, it
///   also defaults to all cores.
///
/// If both default to "all cores", the two thread pools end up
/// competing for cores (oversubscription), which on macOS can drop
/// throughput by 5–20 % and on Linux can cause severe contention
/// for the BLAS lock. Calling this once at the top of the REML
/// dispatcher pins both pools to the same explicit count so they
/// cooperate rather than compete.
///
/// # Mechanism for OpenBLAS
///
/// OpenBLAS reads `OPENBLAS_NUM_THREADS` from the process
/// environment at runtime; we set the env var so subsequent BLAS
/// calls honour it. This is a global per-process setting — no way
/// to set it per-call without rebuilding OpenBLAS.
pub fn set_num_threads(n_threads: usize) {
    // Rayon global thread pool (idempotent: errors silently if
    // already built, which happens after the first call).
    let _ = ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build_global();

    // OpenBLAS picks this up at runtime via the env variable.
    std::env::set_var("OPENBLAS_NUM_THREADS", n_threads.to_string());
}

// ============================================================================
// Unit tests
// ============================================================================
//
// Deterministic checks of the linear-algebra primitives that drive
// REML scoring and the BLUP solve. Run with `cargo test`.

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn log_det_matches_direct_for_identity() {
        // log |I| = 0.
        let v = Array2::<f64>::eye(4);
        let ld = log_det_cholesky(&v).expect("log det");
        assert!(ld.abs() < 1e-12, "log|I| should be 0, got {}", ld);
    }

    #[test]
    fn log_det_matches_direct_for_diagonal() {
        // V = diag(d) ⇒ log|V| = Σ log d_i.
        let d = [2.0_f64, 3.0, 5.0, 7.0];
        let mut v = Array2::<f64>::zeros((4, 4));
        for i in 0..4 {
            v[[i, i]] = d[i];
        }
        let ld = log_det_cholesky(&v).expect("log det");
        let expected: f64 = d.iter().map(|x| x.ln()).sum();
        assert!((ld - expected).abs() < 1e-12,
            "log|diag| = {} (expected {})", ld, expected);
    }

    #[test]
    fn log_det_rejects_non_pd() {
        // Indefinite matrix: Cholesky fails.
        let v = array![
            [1.0, 0.0],
            [0.0, -1.0],
        ];
        let result = log_det_cholesky(&v);
        assert!(result.is_err(), "expected NotPositiveDefinite error");
    }
}
