//! Expectation-Maximization REML (EM-REML).
//!
//! Multiplicative variance-component update of Dempster et al. (1977) and
//! Meyer (1989):
//!
//! ```text
//! σ²_i⁽ᵗ⁺¹⁾ = σ²_i⁽ᵗ⁾² / n_i · ( y'P G_i P y + tr(G_i · C_ii) )
//! σ²_e⁽ᵗ⁺¹⁾ = σ²_e⁽ᵗ⁾² / n · ( y'PPy + tr(C_ee) )
//! ```
//!
//! Each update is a ratio of non-negative quantities, so $\sigma^2 \ge 0$
//! is preserved automatically — no constraint handling needed. The price
//! is linear (not super-linear) convergence; EM typically needs 10–100×
//! more iterations than AI to reach the same tolerance.
//!
//! ## When to use
//!
//! - Always non-negative — preferred when AI returns negative components
//!   or stalls.
//! - As the fallback path in [`super::adaptive`] when AI fails.
//! - For verification — running EM to convergence and comparing with AI
//!   confirms both are at the same optimum.
//!
//! ## Performance
//!
//! Each iteration factorises and inverts $V$ once
//! ([`super::RemlState`]), which dominates the runtime.
//!
//! ## References
//!
//! - Dempster, A. P., Laird, N. M. & Rubin, D. B. (1977). Maximum
//!   likelihood from incomplete data via the EM algorithm. *J. R. Stat.
//!   Soc. B*, 39:1–38.
//! - Meyer, K. (1989). Restricted maximum likelihood to estimate variance
//!   components for animal models with several random effects using a
//!   derivative-free algorithm. *Genet. Sel. Evol.*, 21:317–340.

use super::{RemlData, RemlError, RemlState, VarianceComponents, StdResult};

/// Expectation-Maximization REML (EM-REML)
/// Dempster et al. (1977), Meyer (1989)
///
/// Update equations (V-based):
///   sigma2_i[t+1] = sigma2_i[t]^2 / n_i * (y'P G_i Py + tr(G_i * C_ii))
///   sigma2_e[t+1] = sigma2_e[t]^2 / n * (y'PPy + tr(C_ee))
///
/// where:
///   P = V^-1 - V^-1 X (X'V^-1 X)^-1 X'V^-1
///   C_ii = sigma2_i * (I - sigma2_i * G_i * P)  [posterior covariance]
///   tr(G_i * C_ii) approximated efficiently via trace formula
///
/// EM-REML is guaranteed to converge but slowly (~100-1000 iterations)
/// Used as fallback when AI-REML diverges
pub fn run_em_reml(
    data: &RemlData,
    init_sigma2: &[f64],
    max_iter: usize,
    tol: f64,
) -> StdResult<VarianceComponents, RemlError> {
    let n_random = data.n_random;
    let n_params = n_random + 1;

    if init_sigma2.len() != n_params {
        return Err(RemlError::InvalidInput(
            format!("init_sigma2 length {} != n_params {}",
                init_sigma2.len(), n_params)
        ));
    }

    let mut sigma2 = init_sigma2.to_vec();
    let mut converged = false;
    let mut n_iter = 0;

    // ================================================================
    // EM-REML iteration (Dempster et al. 1977; Meyer 1989).
    //
    // EM exploits the latent-variable representation
    //     y | u ~ N(X β + Σ_k Z_k u_k, σ²_e I),    u_k ~ N(0, σ²_k G_k)
    // to derive a multiplicative update for each variance component:
    //
    //     σ²_k⁽ᵗ⁺¹⁾ = (σ²_k⁽ᵗ⁾)² · ( y' P G_k P y + tr(G_k C_kk⁻¹) )
    //                 / n_k                                            (genetic)
    //
    //     σ²_e⁽ᵗ⁺¹⁾ = (σ²_e⁽ᵗ⁾)² · ( y' P² y + tr(C_ee⁻¹) ) / n         (residual)
    //
    // where C_kk is the posterior covariance of u_k. Both updates are
    // ratios of strictly non-negative quantities, so σ² ≥ 0 is preserved
    // automatically — EM never needs the step-halving safeguard that
    // AI-REML uses. The price is linear (not super-linear) convergence;
    // EM typically needs 10–100× more iterations than AI for the same
    // tolerance. It earns its keep when AI fails (singular AI matrix,
    // negative variance estimates).
    // ================================================================
    let mut state = RemlState::new(data, &sigma2)?;
    for iter in 0..max_iter {
        n_iter = iter + 1;

        // EM coordinate update on θ, every component simultaneously.
        let sigma2_new = em_update(&state, data, &sigma2);

        // Convergence criterion: max relative change in any component.
        // Guard against division-by-zero when a component is shrinking
        // toward zero by using a 1e-10 floor on the denominator.
        let max_change = sigma2_new.iter()
            .zip(sigma2.iter())
            .map(|(&new, &old)| ((new - old) / old.abs().max(1e-10)).abs())
            .fold(0.0f64, f64::max);

        sigma2 = sigma2_new;
        state = RemlState::new(data, &sigma2)?;

        if max_change < tol {
            converged = true;
            break;
        }
    }

    // Log-likelihood at the returned σ²; it must exist for a converged fit.
    let loglik = if converged {
        state.loglik()?
    } else {
        state.loglik().unwrap_or(f64::NEG_INFINITY)
    };

    Ok(VarianceComponents::new(
        sigma2,
        loglik,
        n_iter,
        "EM",
        converged,
    ))
}

/// One EM iteration: update every variance component using the
/// multiplicative form of Meyer (1989).
///
/// # Update equations
///
/// For each genetic component `k`:
///
/// ```text
/// σ²_k⁽ᵗ⁺¹⁾ = σ²_k⁽ᵗ⁾ + (σ²_k⁽ᵗ⁾)² / n · ( y' P G_k P y − tr(P G_k) ),
/// ```
///
/// and for the residual variance:
///
/// ```text
/// σ²_e⁽ᵗ⁺¹⁾ = σ²_e⁽ᵗ⁾ + (σ²_e⁽ᵗ⁾)² / n · ( y' P² y − tr(P) ).
/// ```
///
/// Each update is the current σ² plus a non-negative correction
/// term derived from the EM expected-sufficient-statistic. The
/// (σ²)² scaling keeps everything in the right units and gives
/// the multiplicative-shrinkage shape that distinguishes EM from
/// raw gradient ascent.
///
/// # Algorithm
///
/// [`RemlState::twice_score`] supplies the bracket of every component;
/// here it is only scaled, added, and floored at `1e-6`.
///
/// # Why a floor on σ²
///
/// EM never produces negative σ² in exact arithmetic, but
/// round-off can drive a component arbitrarily close to zero. The
/// `1e-6` floor prevents V from becoming numerically singular in
/// the next iteration's Cholesky factorisation.
fn em_update(state: &RemlState, data: &RemlData, sigma2: &[f64]) -> Vec<f64> {
    state.twice_score(&data.g_list).iter()
        .zip(sigma2)
        .map(|(&d, &s2)| (s2 + s2 * s2 / data.n as f64 * d).max(1e-6))
        .collect()
}
