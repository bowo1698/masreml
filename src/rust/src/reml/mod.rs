//! Variance-component estimation via REML.
//!
//! Implements three REML algorithms and an adaptive dispatcher:
//!
//! - [`he_regression`] — Haseman–Elston regression on phenotype products.
//!   Closed-form, single-shot, used for starting values and sanity checks.
//! - [`ai_reml`] — Average-Information REML (Johnson & Thompson, 1995).
//!   Newton-style updates with the AI matrix; fast but can diverge or hit
//!   negative variances on ill-conditioned problems.
//! - [`em_reml`] — Expectation-Maximization REML (Dempster et al., 1977;
//!   Meyer, 1989). Always produces non-negative variance components but
//!   converges slowly.
//! - [`adaptive`] — auto-selector that runs HE first for starting values,
//!   tries AI, and falls back to EM if AI fails to converge or produces
//!   negative components.
//!
//! ## Common interfaces
//!
//! - [`RemlData`] — bundles the response, fixed-effect design $X$, and the
//!   list of random-effect $G$ matrices. Constructed once by the
//!   adaptive entry point.
//! - [`VarianceComponents`] — return type containing $\sigma^2$ per
//!   component plus convergence diagnostics (iterations, log-likelihood).
//! - [`RemlError`] — structured error type bridged to
//!   `extendr_api::Error` for clean R-side reporting.
//!
//! ## Numerical infrastructure
//!
//! [`RemlState`] inverts the working matrix
//! $V = \sum_i G_i \sigma^2_i + I \sigma^2_e$ once per candidate $\sigma^2$
//! and supplies everything HE, AI and EM need from it. Threading is
//! controlled by `set_num_threads` in [`crate::utils::linalg`].

pub mod he_regression;
pub mod ai_reml;
pub mod em_reml;
pub mod adaptive;

use ndarray::{Array1, Array2, ShapeBuilder, Zip};
use ndarray_linalg::{Inverse, InverseInto};
use thiserror::Error;

use crate::utils::linalg::log_det_cholesky;

pub type StdResult<T, E> = std::result::Result<T, E>;

/// Error types for REML estimation
#[derive(Error, Debug)]
pub enum RemlError {
    #[error("REML failed to converge after {0} iterations")]
    NotConverged(usize),

    #[error("AI matrix is singular or not positive definite")]
    SingularAI,

    #[error("Variance components became negative during iteration")]
    NegativeVariance,

    #[error("Linear algebra error: {0}")]
    LinAlgError(String),

    #[error("Invalid input: {0}")]
    InvalidInput(String),
}

impl From<RemlError> for extendr_api::Error {
    fn from(e: RemlError) -> Self {
        extendr_api::Error::from(e.to_string())
    }
}

/// Output of a REML fit.
///
/// Carries the fitted variance components and derived heritabilities
/// together with convergence diagnostics. Returned by every REML
/// algorithm in this module (HE, AI, EM, adaptive) so the
/// downstream R wrapper sees a uniform shape regardless of which
/// path actually ran.
///
/// # Fields
///
/// - `sigma2`: variance components in order
///   `(σ²_1, …, σ²_K, σ²_e)`. Length `n_random + 1`.
/// - `h2`: per-component narrow-sense heritability,
///   `σ²_k / σ²_phenotype` where `σ²_phenotype = Σ σ²`.
///   Length `n_random`.
/// - `loglik`: restricted log-likelihood at the returned `sigma2`.
/// - `n_iter`: iteration count for AI / EM; `1` for HE (single-shot).
/// - `algorithm`: which algorithm actually ran. Useful for
///   diagnostics; values include `"AI"`, `"EM"`, `"HE"`, `"HI"`,
///   `"HI+EM"`, `"HE+EM"`.
/// - `converged`: `true` if AI/EM hit the tolerance, `false`
///   otherwise. HE always returns `true` because it is closed-form.
#[derive(Debug, Clone)]
pub struct VarianceComponents {
    /// Estimated variance components `[σ²_1, …, σ²_K, σ²_e]`.
    pub sigma2: Vec<f64>,
    /// Per-component heritability `σ²_i / σ²_p`. Length `n_random`.
    pub h2: Vec<f64>,
    /// Restricted log-likelihood at the returned σ².
    pub loglik: f64,
    /// Iterations to converge (`1` for closed-form HE).
    pub n_iter: usize,
    /// Algorithm label: `"HE"`, `"AI"`, `"EM"`, `"HI"`, `"HI+EM"`,
    /// or `"HE+EM"`.
    pub algorithm: String,
    /// `true` if convergence tolerance was met.
    pub converged: bool,
}

impl VarianceComponents {
    /// Construct from variance components plus diagnostics.
    ///
    /// Heritabilities are derived from `sigma2` here so callers
    /// cannot accidentally pass an inconsistent `h2` vector. The
    /// definition is `h²_k = σ²_k / Σ σ²` (all components including
    /// residual go into the denominator), which matches the standard
    /// narrow-sense heritability used in animal breeding.
    pub fn new(
        sigma2: Vec<f64>,
        loglik: f64,
        n_iter: usize,
        algorithm: &str,
        converged: bool,
    ) -> Self {
        let n_genetic = sigma2.len() - 1; // exclude σ²_e
        let sigma2_p: f64 = sigma2.iter().sum();
        let h2 = (0..n_genetic)
            .map(|i| sigma2[i] / sigma2_p)
            .collect();
        Self {
            sigma2,
            h2,
            loglik,
            n_iter,
            algorithm: algorithm.to_string(),
            converged,
        }
    }
}

/// Bundle of inputs shared across every REML algorithm in this
/// module.
///
/// Constructed once by the adaptive dispatcher and passed by
/// reference to HE, AI, and EM. Owning the data here (rather than
/// re-parsing it inside each algorithm) keeps the algorithm
/// implementations focused on the math and lets us swap algorithms
/// (HE → AI → EM fallback) without re-reading R inputs.
///
/// # Fields
///
/// - `y`: length-`n` phenotype vector.
/// - `x`: `(n, c)` fixed-effects design.
/// - `g_list`: per-component relationship matrices, each tagged with
///   the R-side component label so it can be propagated through to
///   the BLUP output.
/// - `n`, `n_random`: cached counts derived from `y` and `g_list`,
///   stored once so every algorithm sees the same values.
pub struct RemlData {
    /// Phenotype vector (length `n`).
    pub y: Array1<f64>,
    /// Fixed-effects design `(n × c)`.
    pub x: Array2<f64>,
    /// `(G_i, label)` tuples, one per random-effect component.
    pub g_list: Vec<(Array2<f64>, String)>,
    /// Number of individuals (matches `y.len()`).
    pub n: usize,
    /// Number of genetic random-effect components (matches `g_list.len()`).
    pub n_random: usize,
}

impl RemlData {
    /// Build a `RemlData` and cache the derived counts.
    ///
    /// `n` and `n_random` are computed once at construction; the
    /// algorithm code can then read them as plain fields without
    /// re-deriving from `y` or `g_list`.
    pub fn new(
        y: Array1<f64>,
        x: Array2<f64>,
        g_list: Vec<(Array2<f64>, String)>,
    ) -> Self {
        let n = y.len();
        let n_random = g_list.len();
        Self { y, x, g_list, n, n_random }
    }

    /// Build the mixed-model variance matrix V from a candidate
    /// variance-component vector.
    ///
    /// # Formula
    ///
    /// ```text
    /// V = Σ_i σ²_i · G_i + σ²_e · I,
    /// ```
    ///
    /// where the σ²_i are the random-effect variances (one per
    /// `G_i` in `g_list`) and σ²_e is the residual variance (the
    /// last entry of `sigma2`).
    ///
    /// # When V is rebuilt
    ///
    /// Every REML iteration that changes σ² rebuilds V via this
    /// method. AI- and EM-REML re-evaluate the gradient / EM update
    /// at the new σ² using the new V; HE regression calls `build_v`
    /// only once, after its closed-form OLS has produced σ²_HE, to
    /// compute the final log-likelihood for reporting.
    ///
    /// # Performance
    ///
    /// `O(K · n²)` where `K = n_random`. V is column-major like the G
    /// matrices that come from R, so the sums run along memory.
    pub fn build_v(&self, sigma2: &[f64]) -> Array2<f64> {
        let sigma2_e = sigma2[self.n_random];
        let mut v = Array2::<f64>::zeros((self.n, self.n).f());
        for (i, (g, _)) in self.g_list.iter().enumerate() {
            v.scaled_add(sigma2[i], g);
        }
        v.diag_mut().iter_mut().for_each(|d| *d += sigma2_e);
        v
    }
}

/// Everything the REML algorithms need at one candidate σ².
///
/// `V` is inverted **once** here; the score, the AI
/// matrix and the log-likelihood then cost only `O(n²)` each. The
/// inverse is formed explicitly because the score needs `tr(V⁻¹ G_k)`
/// and `tr(V⁻¹)`: with `V⁻¹` at hand these are elementwise sums, while
/// solving `V X = G_k` column by column for the same trace is an order
/// of magnitude slower (LAPACK blocks the inversion, not single
/// right-hand sides).
pub struct RemlState {
    vinv: Array2<f64>,
    vinv_x: Array2<f64>,
    /// `V⁻¹ X (X' V⁻¹ X)⁻¹`
    vinv_x_c: Array2<f64>,
    /// `P y` with `P = V⁻¹ − V⁻¹X (X'V⁻¹X)⁻¹ X'V⁻¹`.
    pub py: Array1<f64>,
    /// `−½ (log|V| + log|X'V⁻¹X| + y'Py)`; `None` if `V` or
    /// `X'V⁻¹X` is not positive definite.
    loglik: Option<f64>,
}

impl RemlState {
    pub fn new(data: &RemlData, sigma2: &[f64]) -> StdResult<Self, RemlError> {
        let lin = |e: ndarray_linalg::error::LinalgError| RemlError::LinAlgError(e.to_string());

        let v = data.build_v(sigma2);
        // An indefinite V (G matrices need not be PSD) has no
        // log-likelihood, but EM can still move on from it.
        let log_det_v = log_det_cholesky(&v).ok();
        // LU, not the cheaper inverse from the Cholesky factor: `dpotri` of
        // Apple's Accelerate (macOS 27.2) returns wrong digits in about one
        // of 1000 multithreaded calls; `dgetri` does not.
        let vinv = v.inv_into().map_err(lin)?;

        let vinv_x = vinv.dot(&data.x);
        let xtvinvx = data.x.t().dot(&vinv_x);
        let c = xtvinvx.inv().map_err(|_| RemlError::LinAlgError(
            "X'V^-1 X is singular — check fixed effects matrix".to_string()
        ))?;
        let vinv_x_c = vinv_x.dot(&c);
        let py = vinv.dot(&data.y) - vinv_x_c.dot(&vinv_x.t().dot(&data.y));

        let loglik = match (log_det_v, log_det_cholesky(&xtvinvx)) {
            (Some(a), Ok(b)) => Some(-0.5 * (a + b + data.y.dot(&py))),
            _ => None,
        };
        Ok(Self { vinv, vinv_x, vinv_x_c, py, loglik })
    }

    /// Restricted log-likelihood, or an error where it does not exist.
    pub fn loglik(&self) -> StdResult<f64, RemlError> {
        self.loglik.ok_or_else(|| RemlError::LinAlgError(
            "Matrix is not positive definite".to_string()
        ))
    }

    /// `V⁻¹ b`.
    pub fn vinv_dot(&self, b: &Array1<f64>) -> Array1<f64> {
        self.vinv.dot(b)
    }

    /// `y'P G_k P y − tr(P G_k)` for every component, and
    /// `y'P P y − tr(P)` for the residual (last entry): twice the REML
    /// score. AI-REML and EM-REML both step along it.
    ///
    /// `tr(P G) = Σ_ij V⁻¹_ij G_ij − Σ_ij (G V⁻¹X)_ij (V⁻¹X (X'V⁻¹X)⁻¹)_ij`.
    pub fn twice_score(&self, g_list: &[(Array2<f64>, String)]) -> Vec<f64> {
        let sum_prod = |a: &Array2<f64>, b: &Array2<f64>|
            Zip::from(a).and(b).fold(0.0, |s, &x, &y| s + x * y);

        let mut out: Vec<f64> = g_list.iter().map(|(g, _)| {
            let tr_pg = sum_prod(&self.vinv, g) - sum_prod(&g.dot(&self.vinv_x), &self.vinv_x_c);
            self.py.dot(&g.dot(&self.py)) - tr_pg
        }).collect();

        let tr_p = self.vinv.diag().sum() - sum_prod(&self.vinv_x, &self.vinv_x_c);
        out.push(self.py.dot(&self.py) - tr_p);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn data() -> RemlData {
        let g1 = array![
            [1.0, 0.5, 0.2, 0.0, 0.1],
            [0.5, 1.1, 0.3, 0.1, 0.0],
            [0.2, 0.3, 0.9, 0.4, 0.2],
            [0.0, 0.1, 0.4, 1.0, 0.3],
            [0.1, 0.0, 0.2, 0.3, 1.2],
        ];
        let g2 = Array2::from_diag(&array![1.0, 0.5, 1.5, 0.8, 1.2]);
        // column-major, as the matrices that come from R
        let f_order = |g: Array2<f64>| g.reversed_axes();
        RemlData::new(
            array![1.0, -0.5, 2.0, 0.3, 1.1],
            array![[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0]],
            vec![(f_order(g1), "a".into()), (f_order(g2), "b".into())],
        )
    }

    #[test]
    fn state_matches_definition_of_p() {
        let d = data();
        let s2 = [0.6, 0.3, 0.8];
        let st = RemlState::new(&d, &s2).expect("state");

        // P formed from its definition with a general inverse
        let vi = d.build_v(&s2).inv().unwrap();
        let c = d.x.t().dot(&vi).dot(&d.x).inv().unwrap();
        let p = &vi - &vi.dot(&d.x).dot(&c).dot(&d.x.t()).dot(&vi);
        let py = p.dot(&d.y);
        assert!((&st.py - &py).iter().all(|e| e.abs() < 1e-12));

        let score = st.twice_score(&d.g_list);
        for (k, (g, _)) in d.g_list.iter().enumerate() {
            let want = py.dot(&g.dot(&py)) - p.dot(g).diag().sum();
            assert!((score[k] - want).abs() < 1e-12, "component {}: {} vs {}", k, score[k], want);
        }
        assert!((score[2] - (py.dot(&py) - p.diag().sum())).abs() < 1e-12);
        assert_eq!(score.len(), 3);
    }

    #[test]
    fn score_is_the_slope_of_the_loglik() {
        let d = data();
        let s2 = [0.6, 0.3, 0.8];
        let score = RemlState::new(&d, &s2).unwrap().twice_score(&d.g_list);
        for k in 0..3 {
            let at = |h: f64| { let mut s = s2; s[k] += h; RemlState::new(&d, &s).unwrap().loglik().unwrap() };
            let slope = (at(1e-5) - at(-1e-5)) / 2e-5;
            assert!((0.5 * score[k] - slope).abs() < 1e-7, "{}: {} vs {}", k, 0.5 * score[k], slope);
        }
    }

    #[test]
    fn indefinite_v_has_no_loglik_but_a_state() {
        let mut d = data();
        d.g_list[1].0 = Array2::from_diag(&array![-9.0, 0.5, 1.5, 0.8, 1.2]);
        let st = RemlState::new(&d, &[0.6, 0.3, 0.8]).expect("state");
        assert!(st.loglik().is_err());
        assert!(st.py.iter().all(|v| v.is_finite()));
    }
}
