#' Predict GEBV for New Individuals Using a Fitted masreml Model
#'
#' Computes genomic estimated breeding values (GEBV) for test individuals
#' using the relationship between test and training sets. Two modes are
#' supported: pre-built G matrix (full or cross-block) and raw marker data.
#'
#' @param object fitted \code{masreml} object from \code{masreml()}
#' @param G_full numeric matrix (n_total x n_total), pre-built genomic
#'   relationship matrix including both training and test individuals.
#'   Row/column names must include all training IDs and test IDs.
#'   Either \code{G_full} or \code{markers_new} must be provided.
#'   For multi-component models, provide a named list of G matrices,
#'   one per component (names must match \code{names(object$gebv)}).
#' @param markers_new list of raw marker data for test individuals only.
#'   Used to compute cross-G matrix \code{G[test, train]} directly
#'   from marker data. Supported elements:
#'   \itemize{
#'     \item \code{snp_add}: integer matrix (n_test x m), raw genotype 0/1/2
#'     \item \code{mh_add}: list of data.frames in same format as
#'       \code{build_G_mh()} input (one per chromosome, first col = ID)
#'   }
#'   Allele frequencies and scaling factors are computed from training
#'   markers stored via \code{markers_train} argument.
#' @param markers_train list of raw marker data for training individuals,
#'   required when \code{markers_new} is provided. Same format as
#'   \code{markers_new}. Used to compute consistent allele frequencies
#'   and scaling (k) for cross-G computation.
#' @param train_ids character vector of training individual IDs, in the
#'   same order as used when fitting \code{object}. Required when using
#'   \code{G_full} mode to subset the training block.
#' @param test_ids character vector of test individual IDs. Required for
#'   \code{G_full} mode. Inferred from \code{markers_new} row names if
#'   not provided.
#' @param y_new optional numeric vector of observed phenotypes for test
#'   individuals. When supplied, prediction metrics (R2, RMSE, accuracy
#'   or AUC, bias) are computed automatically and stored in
#'   \code{$metrics}. For binary, metrics are on the observed
#'   (probability) scale so \code{bias} is the calibration slope.
#'   Length must match the number of test individuals.
#' @param X_new optional numeric matrix of fixed-effects design for test
#'   individuals (n_test x c). Required only if the original fit used
#'   non-intercept fixed effects. Defaults to an intercept column of 1s.
#' @param link character, link function for binary trait prediction:
#'   \code{"logit"} (default) or \code{"probit"}. Inherited from
#'   \code{object$binary$link} if available.
#' @param ... ignored
#'
#' @return list of class \code{"masreml_pred"}. Field names are aligned
#'   with \code{masbayes::predict.masbayes_*()} for cross-package
#'   workflows. Backward-compatibility aliases (\code{total_gebv},
#'   \code{fitted}) are retained.
#'   \itemize{
#'     \item \code{GEBV}: named numeric vector of total GEBV for test
#'       individuals (sum across components). Liability scale for binary.
#'     \item \code{total_gebv}: alias for \code{GEBV} (back-compat).
#'     \item \code{gebv}: named list of per-component GEBV vectors.
#'     \item \code{prob}: fitted probabilities \code{P(y=1)} for binary
#'       trait via inverse-link, \code{NULL} for continuous.
#'     \item \code{fitted}: alias for \code{prob} (back-compat).
#'     \item \code{metrics}: list of test-set metrics if \code{y_new}
#'       supplied (R2, RMSE, accuracy/AUC, bias), else \code{NULL}.
#'     \item \code{h2, sigma2}: heritability and variance components
#'       carried over from the fit.
#'     \item \code{response_type}: \code{"continuous"} or \code{"binary"}.
#'     \item \code{algorithm}: REML algorithm from the fit.
#'     \item \code{eval_scope}: \code{"in-sample (training)"},
#'       \code{"test set (G_full)"}, or \code{"test set (markers_new)"}.
#'     \item \code{has_truth}: \code{TRUE} if metrics were computed.
#'     \item \code{train_ids, test_ids}: ID vectors.
#'     \item \code{n_train, n_test}: sample sizes.
#'   }
#'
#' @details
#' New individuals get their BLUP. Per component k:
#' \deqn{\hat{u}_{test,k} = \sigma^2_{g,k} \, G_{te,tr,k} \, V^{-1} (y - X\hat{b})
#'   = \frac{\sigma^2_{g,k}}{\sigma^2_e} \, G_{te,tr,k} \, \hat{e}}
#' where \eqn{\hat{e} = y - X\hat{b} - \sum_k \hat{u}_{train,k}} are the
#' residuals stored in the fit (working-response scale for a binary trait).
#' The training block of the relationship matrix must be the one used in the
#' fit; a warning is given when it does not reproduce the training GEBV.
#'
#' For \code{markers_new} mode (SNP), the cross-G is:
#' \deqn{G_{te,tr} = \frac{W_{te} W_{tr}'}{k}}
#' where \eqn{W} matrices are centered using training allele frequencies
#' and \eqn{k = \sum 2p_j(1-p_j)} computed from training data.
#'
#' For binary trait, prediction is on the liability scale. Fitted
#' probabilities are obtained by applying the inverse link function
#' to \eqn{\eta_{test} = \mu_{fixed} + \hat{u}_{test}}.
#'
#' @seealso \code{\link{masreml}}, \code{\link{build_G_snp}},
#'   \code{\link{build_G_mh}}
#'
#' @examples
#' \dontrun{
#' d       <- load_data("small")
#' W       <- d$snp
#' y       <- d$pheno$y_cont_qtl_snp; names(y) <- d$pheno$id
#' W_train <- W[d$train_idx, ]
#' W_test  <- W[d$test_idx, ]
#' y_train <- y[d$train_idx]
#' y_test  <- y[d$test_idx]
#'
#' # ── In-sample mode: shortcut to training metrics ──────────
#' fit  <- masreml(y_train, markers = list(snp_add = W_train))
#' pred <- predict(fit)               # no test data → returns training info
#' pred$metrics                       # = fit$training_metrics
#'
#' # ── G_full pre-built, with auto-metrics ───────────────────
#' G_full <- build_G_snp(W, ref_W = W_train)
#' G_tr   <- G_full[rownames(W_train), rownames(W_train)]
#' fit_g  <- masreml(y_train, G = list(snp_add = G_tr))
#' pred_g <- predict(fit_g,
#'   G_full    = list(snp_add = G_full),
#'   train_ids = rownames(W_train),
#'   test_ids  = rownames(W_test),
#'   y_new     = y_test)
#' pred_g$metrics$accuracy
#'
#' # ── markers_new + auto-metrics ────────────────────────────
#' pred_m <- predict(fit,
#'   markers_new   = list(snp_add = W_test),
#'   markers_train = list(snp_add = W_train),
#'   y_new         = y_test)
#' pred_m$metrics$bias
#'
#' # ── Forecast only (no y_new) ──────────────────────────────
#' fc <- predict(fit, markers_new = list(snp_add = W_test),
#'                    markers_train = list(snp_add = W_train))
#' head(fc$GEBV)                      # metrics is NULL
#' }
#'
#' @export
predict.masreml <- function(
    object,
    G_full        = NULL,
    markers_new   = NULL,
    markers_train = NULL,
    train_ids     = NULL,
    test_ids      = NULL,
    y_new         = NULL,
    X_new         = NULL,
    link          = NULL,
    ...
) {
  # ── Inherit link from binary fit ──────────────────────────
  if (is.null(link)) {
    link <- if (!is.null(object$binary)) object$binary$link else "logit"
  }
  link <- match.arg(link, c("logit", "probit"))

  is_binary     <- !is.null(object$binary)
  response_type <- if (is_binary) "binary" else "continuous"

  # ── Extract training info from fitted object ──────────────
  u_train_list  <- object$gebv             # named list per component
  g_names       <- names(u_train_list)
  sigma2        <- object$varcomp$sigma2   # named: g1,...,gk, residual
  sigma2_e      <- sigma2["residual"]
  sigma2_g_list <- sigma2[g_names]        # per component

  mu_fixed <- object$fixed_effects[1]     # intercept (mu_hat)
  resid    <- object$residuals            # y - Xb - sum(u), order of the fit

  # ── Determine mode ────────────────────────────────────────
  use_G_full      <- !is.null(G_full)
  use_markers_new <- !is.null(markers_new)
  in_sample       <- !use_G_full && !use_markers_new

  if (use_G_full && use_markers_new) {
    stop("Provide only one of 'G_full' or 'markers_new', not both.")
  }
  if (use_markers_new && is.null(markers_train)) {
    stop("'markers_train' is required when using 'markers_new' mode.")
  }

  # ── In-sample mode: return training info (parallels masbayes) ──
  if (in_sample) {
    if (!is.null(y_new)) {
      warning("'y_new' ignored in in-sample mode; using fit$training_metrics.")
    }
    train_ids <- names(object$total_gebv)
    if (is.null(train_ids)) train_ids <- paste0("ind", seq_len(object$n))
    return(structure(
      list(
        GEBV          = object$total_gebv,
        total_gebv    = object$total_gebv,
        gebv          = object$gebv,
        prob          = if (is_binary) object$binary$fitted else NULL,
        fitted        = if (is_binary) object$binary$fitted else NULL,
        metrics       = object$training_metrics,
        h2            = object$varcomp$h2,
        sigma2        = object$varcomp$sigma2,
        response_type = response_type,
        algorithm     = object$algorithm,
        eval_scope    = "in-sample (training)",
        has_truth     = !is.null(object$training_metrics),
        train_ids     = train_ids,
        test_ids      = train_ids,
        n_train       = object$n,
        n_test        = object$n
      ),
      class = "masreml_pred"
    ))
  }

  if (is.null(resid)) {
    stop("This fit has no 'residuals' (made by an older masreml). ",
         "Refit the model to predict new individuals.")
  }

  # ── Validate train_ids ────────────────────────────────────
  if (use_G_full && is.null(train_ids)) {
    # Try to infer from fitted object GEBV names
    train_ids <- names(u_train_list[[1]])
    if (is.null(train_ids)) {
      stop("'train_ids' must be provided when using G_full mode.")
    }
  }

  # ── Mode A: G_full pre-built ──────────────────────────────
  if (use_G_full) {

    # Normalise: accept single matrix or named list
    if (is.matrix(G_full)) {
      # single matrix: replicate for all components
      G_full <- setNames(
        rep(list(G_full), length(g_names)),
        g_names
      )
    }
    if (!is.list(G_full)) {
      stop("'G_full' must be a matrix or named list of matrices.")
    }
    if (!all(g_names %in% names(G_full))) {
      stop(sprintf(
        "'G_full' must have entries for all components: %s",
        paste(g_names, collapse = ", ")
      ))
    }

    # Infer test_ids from G_full if not provided
    if (is.null(test_ids)) {
      all_ids  <- rownames(G_full[[g_names[1]]])
      test_ids <- setdiff(all_ids, train_ids)
      if (length(test_ids) == 0) {
        stop("Cannot infer test_ids from G_full: all IDs match train_ids.")
      }
    }

    # Validate IDs present in G_full
    for (nm in g_names) {
      g_ids <- rownames(G_full[[nm]])
      if (is.null(g_ids)) {
        stop(sprintf("G_full[['%s']] has no rownames.", nm))
      }
      missing_tr <- train_ids[!train_ids %in% g_ids]
      missing_te <- test_ids[!test_ids %in% g_ids]
      if (length(missing_tr) > 0) {
        stop(sprintf(
          "G_full[['%s']]: missing train_ids: %s",
          nm, paste(head(missing_tr, 5), collapse = ", ")
        ))
      }
      if (length(missing_te) > 0) {
        stop(sprintf(
          "G_full[['%s']]: missing test_ids: %s",
          nm, paste(head(missing_te, 5), collapse = ", ")
        ))
      }
    }

    # Predict per component
    gebv_test_list <- .predict_from_G_full(
      G_full        = G_full,
      g_names       = g_names,
      u_train_list  = u_train_list,
      resid         = resid,
      train_ids     = train_ids,
      test_ids      = test_ids,
      sigma2_g_list = sigma2_g_list,
      sigma2_e      = sigma2_e
    )
  }

  # ── Mode B: markers_new ───────────────────────────────────
  if (use_markers_new) {
    gebv_test_list <- .predict_from_markers(
      markers_new   = markers_new,
      markers_train = markers_train,
      g_names       = g_names,
      u_train_list  = u_train_list,
      resid         = resid,
      sigma2_g_list = sigma2_g_list,
      sigma2_e      = sigma2_e
    )
    # Infer test_ids
    test_ids <- names(gebv_test_list[[g_names[1]]])
  }

  # ── Total GEBV (sum across components) ───────────────────
  total_gebv_test <- Reduce("+", gebv_test_list)
  names(total_gebv_test) <- test_ids

  # ── Binary: fitted probabilities ─────────────────────────
  fitted_prob <- NULL
  if (is_binary) {
    lf      <- .link_functions(link)
    eta_te  <- mu_fixed + total_gebv_test
    fitted_prob <- pmax(pmin(lf$inv(eta_te), 1 - 1e-6), 1e-6)
    names(fitted_prob) <- test_ids
  }

  # ── Auto-compute test-set metrics if y_new supplied ──────
  metrics    <- NULL
  eval_scope <- if (use_G_full) "test set (G_full)"
                else            "test set (markers_new)"

  if (!is.null(y_new)) {
    if (length(y_new) != length(total_gebv_test)) {
      stop(sprintf(
        "length(y_new) = %d does not match number of test individuals = %d",
        length(y_new), length(total_gebv_test)
      ))
    }
    # Use first random component's h2 if available; multi-component models
    # need explicit h2 from the user via evaluate_prediction() helper.
    h2_for_rmg <- if (length(object$varcomp$h2) >= 1L)
      sum(object$varcomp$h2) else NA_real_
    ev_df <- evaluate_prediction(
      gebv        = total_gebv_test,
      y           = as.numeric(y_new),
      h2          = h2_for_rmg,
      tbv         = NULL,
      fitted_prob = fitted_prob
    )
    metrics <- list(
      R2       = if (!is.na(ev_df$r_test_y)) ev_df$r_test_y^2 else NA_real_,
      RMSE     = ev_df$RMSE,
      accuracy = ev_df$r_test_y,
      bias     = ev_df$bias,
      AUC      = ev_df$AUC,
      r_MG     = ev_df$r_MG
    )
  }

  structure(
    list(
      GEBV          = total_gebv_test,
      total_gebv    = total_gebv_test,    # alias (back-compat)
      gebv          = gebv_test_list,
      prob          = fitted_prob,
      fitted        = fitted_prob,        # alias (back-compat)
      metrics       = metrics,
      h2            = object$varcomp$h2,
      sigma2        = object$varcomp$sigma2,
      response_type = response_type,
      algorithm     = object$algorithm,
      eval_scope    = eval_scope,
      has_truth     = !is.null(metrics),
      train_ids     = train_ids,
      test_ids      = test_ids,
      n_train       = length(train_ids),
      n_test        = length(test_ids)
    ),
    class = "masreml_pred"
  )
}

#' Evaluate Out-of-Sample Genomic Prediction
#'
#' Computes prediction accuracy metrics for test individuals. Designed
#' to complement \code{predict.masreml()} for out-of-sample evaluation.
#'
#' @param gebv numeric vector of predicted GEBV for test individuals
#' @param y numeric vector of observed phenotypes for test individuals
#' @param h2 numeric, heritability from fitted model for r_MG computation.
#'   Typically \code{fit$varcomp$h2} (single component) or a specific
#'   component. If NULL, r_MG is returned as NA.
#' @param tbv numeric vector of true breeding values (simulation only).
#'   If provided, \code{r_MG_true = cor(gebv, tbv)} is computed directly
#'   without requiring h2. If NULL, r_MG_true is NA.
#' @param fitted_prob numeric vector of fitted probabilities P(y=1) for
#'   binary trait, typically \code{pred$fitted} from \code{predict.masreml()}.
#'   If NULL, AUC is returned as NA.
#'
#' @return data.frame with columns:
#'   \itemize{
#'     \item \code{r_test_y}: predictive ability. Continuous: \code{cor(gebv, y)}.
#'       Binary: \code{cor(fitted_prob, y)} on the observed (probability) scale.
#'     \item \code{r_test_g}: \code{cor(gebv, tbv)} — accuracy vs true BV
#'       on the genetic-value scale (uses \code{gebv} for both continuous
#'       and binary). NA if \code{tbv} NULL.
#'     \item \code{bias}: regression slope. Continuous: \code{lm(y ~ gebv)};
#'       binary: \code{lm(y ~ fitted_prob)} = \emph{calibration slope}.
#'       Both interpret 1.0 = unbiased / well-calibrated, <1 over-dispersion,
#'       >1 under-dispersion.
#'     \item \code{r_MG}: \code{cor(gebv, y) / sqrt(h2)} — heritability-adjusted
#'       accuracy on the GEBV scale (uses \code{gebv} not \code{fitted_prob}
#'       even for binary, so \code{h2} is on the same scale). NA if \code{h2}
#'       NULL.
#'     \item \code{AUC}: area under ROC curve, computed from \code{fitted_prob}.
#'       Rank-invariant so unaffected by inverse-link transformation. NA if
#'       \code{fitted_prob} NULL.
#'     \item \code{RMSE}: continuous: \code{sqrt(mean((gebv - y)^2))}; binary:
#'       \code{sqrt(mean((fitted_prob - y)^2))} \eqn{\approx} \code{sqrt(Brier)}.
#'   }
#'
#' @seealso \code{\link{predict.masreml}}, \code{\link{compute_accuracy}}
#'
#' @examples
#' \dontrun{
#' d   <- load_data("small")
#' y   <- d$pheno$y_cont_qtl_snp; names(y) <- d$pheno$id
#' fit <- masreml(y[d$train_idx],
#'                markers = list(snp_add = d$snp[d$train_idx, ]))
#' pred <- predict(fit,
#'   markers_new   = list(snp_add = d$snp[d$test_idx, ]),
#'   markers_train = list(snp_add = d$snp[d$train_idx, ]))
#'
#' # Continuous trait — pass TBV for the standard breeding-value accuracy
#' tbv_te <- d$pheno$tbv_qtl_snp[d$test_idx]; names(tbv_te) <- names(pred$GEBV)
#' evaluate_prediction(
#'   gebv = pred$GEBV,
#'   y    = y[d$test_idx],
#'   h2   = fit$varcomp$h2["snp_add"],
#'   tbv  = tbv_te
#' )
#' }
#'
#' @export
evaluate_prediction <- function(gebv, y, h2 = NULL, tbv = NULL,
                                fitted_prob = NULL) {
  if (length(gebv) != length(y)) {
    stop("'gebv' and 'y' must have same length.")
  }
  if (!is.null(tbv) && length(tbv) != length(gebv)) {
    stop("'tbv' must have same length as 'gebv'.")
  }
  if (!is.null(fitted_prob) && length(fitted_prob) != length(gebv)) {
    stop("'fitted_prob' must have same length as 'gebv'.")
  }

  is_binary <- !is.null(fitted_prob)

  # For binary, score on the observed (probability) scale: r/bias/RMSE use
  # fitted_prob (= P(y=1)) so bias is the calibration slope and RMSE^2 is
  # the Brier score. r_test_g (vs TBV) and r_MG remain on the GEBV scale
  # because TBV and h2 are defined at the genetic-value level.
  y_pred_obs <- if (is_binary) fitted_prob else gebv

  r_test_y <- cor(y_pred_obs, y, use = "complete.obs")
  r_test_g <- if (!is.null(tbv)) cor(gebv, tbv, use = "complete.obs") else NA_real_
  bias     <- tryCatch(coef(lm(y ~ y_pred_obs))[2], error = function(e) NA_real_)
  r_MG     <- if (!is.null(h2) && !is.na(h2) && h2 > 0) {
    r_y_for_rmg <- if (is_binary) cor(gebv, y, use = "complete.obs") else r_test_y
    r_y_for_rmg / sqrt(h2)
  } else {
    NA_real_
  }
  auc      <- if (is_binary) {
    tryCatch({
      n1 <- sum(y == 1)
      n0 <- sum(y == 0)
      if (n1 == 0 || n0 == 0) {
        NA_real_
      } else {
        s1 <- fitted_prob[y == 1]
        s0 <- fitted_prob[y == 0]
        mean(outer(s1, s0, ">")) + 0.5 * mean(outer(s1, s0, "=="))
      }
    }, error = function(e) NA_real_)
  } else {
    NA_real_
  }
  rmse     <- sqrt(mean((y_pred_obs - y)^2, na.rm = TRUE))

  data.frame(
    r_test_y = round(r_test_y, 4),
    r_test_g = round(r_test_g, 4),
    bias     = round(bias, 4),
    r_MG     = round(r_MG, 4),
    AUC      = round(auc, 4),
    RMSE     = round(rmse, 4),
    row.names = NULL
  )
}

# ============================================================
# Internal helpers
# ============================================================

#' BLUP of new individuals for one component: s2g * G_te,tr * V^-1 (y - Xb).
#' V^-1 (y - Xb) = resid / s2e, so no system has to be solved here. (Solving
#' (G_tr,tr + lambda I) x = u_train instead would shrink u_train a second time.)
#' @noRd
.blup_new <- function(G_tr_tr, G_te_tr, u_train, resid, s2g, s2e, label) {
  alpha <- as.numeric(resid) * as.numeric(s2g) / as.numeric(s2e)
  .check_train_gebv(G_tr_tr %*% alpha, u_train, label)
  drop(G_te_tr %*% alpha)
}

#' Warn if the training GEBV recomputed here are not those of the fit.
#' @noRd
.check_train_gebv <- function(u, u_train, label) {
  u_train <- as.numeric(u_train)
  if (max(abs(drop(u) - u_train)) > 1e-3 * max(abs(u_train), 1e-8)) {
    warning(sprintf(paste0(
      "[%s] The training block of the relationship matrix does not reproduce the ",
      "training GEBV: it is not the matrix used in the fit (other scale, marker ",
      "weights or allele frequencies). Predictions are not the BLUP of this fit."),
      label), call. = FALSE)
  }
}

#' Positions of the fit's training individuals in `ids`. Without names on
#' either side the order is taken to be that of the fit.
#' @noRd
.match_train <- function(fit_ids, ids, n_fit, label) {
  if (length(ids) != n_fit) {
    stop(sprintf("[%s] %d training individuals given, the fit used %d.",
                 label, length(ids), n_fit))
  }
  if (is.null(fit_ids) || anyNA(ids)) return(seq_len(n_fit))
  idx <- match(fit_ids, ids)
  if (anyNA(idx)) {
    stop(sprintf("[%s] Training individuals of the fit not found: %s",
                 label, paste(head(fit_ids[is.na(idx)], 5), collapse = ", ")))
  }
  idx
}

#' @noRd
.predict_from_G_full <- function(
    G_full, g_names, u_train_list, resid, train_ids, test_ids,
    sigma2_g_list, sigma2_e
) {
  # training IDs in the order of the fit
  tr <- train_ids[.match_train(names(resid), train_ids, length(resid), "train_ids")]
  lapply(setNames(g_names, g_names), function(nm) {
    G    <- G_full[[nm]]
    u_te <- .blup_new(G[tr, tr, drop = FALSE], G[test_ids, tr, drop = FALSE],
                      u_train_list[[nm]], resid, sigma2_g_list[nm], sigma2_e, nm)
    setNames(as.numeric(u_te), test_ids)
  })
}

#' @noRd
.predict_from_markers <- function(
    markers_new, markers_train, g_names,
    u_train_list, resid, sigma2_g_list, sigma2_e
) {
  unsupported <- setdiff(g_names, c("snp_add", "mh_add"))
  if (length(unsupported) > 0) {
    stop(sprintf("'markers_new' does not support component(s) %s. Use 'G_full'.",
                 paste(unsupported, collapse = ", ")))
  }

  result <- list()
  or_na  <- function(ids, n) if (is.null(ids)) rep(NA_character_, n) else ids

  # ── SNP additive ──────────────────────────────────────────
  if ("snp_add" %in% g_names) {
    if (is.null(markers_new$snp_add) || is.null(markers_train$snp_add)) {
      stop("'markers_new$snp_add' and 'markers_train$snp_add' required for snp_add component.")
    }

    # A data.frame holds the ID in its first column
    to_matrix <- function(w) {
      if (is.data.frame(w)) {
        ids <- as.character(w[[1]])
        w   <- as.matrix(w[, -1, drop = FALSE])
        rownames(w) <- ids
      }
      storage.mode(w) <- "double"
      w
    }
    W_tr <- to_matrix(markers_train$snp_add)
    W_te <- to_matrix(markers_new$snp_add)

    if (ncol(W_tr) != ncol(W_te)) {
      stop(sprintf(
        "snp_add: markers_train has %d SNPs, markers_new has %d SNPs.",
        ncol(W_tr), ncol(W_te)
      ))
    }
    W_tr <- W_tr[.match_train(names(resid), or_na(rownames(W_tr), nrow(W_tr)),
                              length(resid), "snp_add"), , drop = FALSE]

    test_ids_snp <- rownames(W_te)
    if (is.null(test_ids_snp)) {
      test_ids_snp <- paste0("test_", seq_len(nrow(W_te)))
    }

    # Same BLUP as .blup_new(), through the marker effects b = Z_tr' alpha / k
    # with Z = W - 2p (p from training), so G is never formed.
    q     <- colMeans(W_tr)
    k     <- sum(q * (1 - q / 2))
    alpha <- as.numeric(resid) * as.numeric(sigma2_g_list["snp_add"]) / as.numeric(sigma2_e)
    b     <- (drop(crossprod(W_tr, alpha)) - q * sum(alpha)) / k
    gebv  <- function(W) drop(W %*% b) - sum(q * b)
    .check_train_gebv(gebv(W_tr), u_train_list[["snp_add"]], "snp_add")
    u_te  <- gebv(W_te)
    result[["snp_add"]] <- setNames(as.numeric(u_te), test_ids_snp)
  }

  # ── MH additive ──────────────────────────────────────────
  if ("mh_add" %in% g_names) {
    if (is.null(markers_new$mh_add) || is.null(markers_train$mh_add)) {
      stop("'markers_new$mh_add' and 'markers_train$mh_add' required for mh_add component.")
    }

    # Stack training and new individuals and call the builder of the fit, with
    # allele frequencies from training, so coding and scale are the same.
    # ponytail: builds the full (n_train + n_test)^2 matrix; a cross-block
    # builder in Rust if n_test becomes large.
    tr <- markers_train$mh_add
    te <- markers_new$mh_add
    if (is.matrix(tr) || is.data.frame(tr)) {
      tr     <- as.matrix(tr)
      te     <- as.matrix(te)
      ids_tr <- or_na(rownames(tr), nrow(tr))
      ids_te <- or_na(rownames(te), nrow(te))
      if (ncol(tr) != ncol(te)) {
        stop("mh_add: markers_train and markers_new have different numbers of blocks.")
      }
      both   <- rbind(unname(tr), unname(te))
    } else {
      if (length(tr) != length(te) ||
          !identical(unname(lengths(tr)), unname(lengths(te)))) {
        stop("mh_add: markers_train and markers_new have different numbers of blocks.")
      }
      ids_tr <- as.character(tr[[1]][[1]])
      ids_te <- as.character(te[[1]][[1]])
      both   <- Map(function(a, b) rbind(a, setNames(b, names(a))), tr, te)
    }
    if (anyNA(ids_te)) ids_te <- paste0("test_", seq_along(ids_te))

    n_tr <- length(ids_tr)
    G    <- .build_g_mh(both, ref_mh = tr)
    G    <- G / mean(diag(G)[seq_len(n_tr)])   # the fit scales on the training trace
    i_tr <- .match_train(names(resid), ids_tr, length(resid), "mh_add")
    i_te <- n_tr + seq_along(ids_te)

    u_te <- .blup_new(G[i_tr, i_tr, drop = FALSE], G[i_te, i_tr, drop = FALSE],
                      u_train_list[["mh_add"]], resid,
                      sigma2_g_list["mh_add"], sigma2_e, "mh_add")
    result[["mh_add"]] <- setNames(as.numeric(u_te), ids_te)
  }

  result
}

#' Print method for masreml_pred
#' @export
print.masreml_pred <- function(x, ...) {
  is_binary <- identical(x$response_type, "binary")

  fmt <- function(v) {
    if (is.null(v) || !is.finite(v)) "NA"
    else formatC(v, digits = 4, format = "g")
  }

  cat("\n── masreml Prediction ────────────────────────────────\n")
  if (!is.null(x$algorithm))
    cat(sprintf("  Algorithm   : %s\n", x$algorithm))
  if (!is.null(x$response_type))
    cat(sprintf("  Response    : %s\n", x$response_type))
  if (!is.null(x$eval_scope))
    cat(sprintf("  Evaluation  : %s\n", x$eval_scope))
  cat(sprintf("  n_train     : %d\n", x$n_train))
  cat(sprintf("  n_test      : %d\n", x$n_test))
  cat(sprintf("  Components  : %s\n", paste(names(x$gebv), collapse = ", ")))

  g <- x$GEBV
  if (is.null(g)) g <- x$total_gebv  # back-compat fallback
  cat(sprintf(
    "  GEBV (n=%d) : min=%.4f  median=%.4f  max=%.4f  sd=%.4f\n",
    length(g), min(g), stats::median(g), max(g), sd(g)
  ))

  prob <- x$prob
  if (is.null(prob)) prob <- x$fitted
  if (!is.null(prob)) {
    cat(sprintf(
      "  Prob (P=1)  : min=%.4f  median=%.4f  max=%.4f\n",
      min(prob), stats::median(prob), max(prob)
    ))
  }

  if (!is.null(x$metrics)) {
    m <- x$metrics
    cat(if (is_binary)
          "  Metrics (observed/probability scale)\n"
        else
          "  Metrics\n")
    if (is_binary) {
      cat(sprintf("    AUC          : %s\n", fmt(m$AUC)))
    } else {
      cat(sprintf("    accuracy (r) : %s\n", fmt(m$accuracy)))
    }
    cat(sprintf("    R^2          : %s\n", fmt(m$R2)))
    cat(sprintf("    RMSE         : %s\n", fmt(m$RMSE)))
    cat(sprintf("    bias (slope) : %s\n", fmt(m$bias)))
    if (!is.null(m$r_MG) && !is.na(m$r_MG))
      cat(sprintf("    r_MG (h2-adj): %s\n", fmt(m$r_MG)))
  } else {
    cat("  (no y_new supplied — metrics not computed)\n")
  }
  cat("──────────────────────────────────────────────────────\n\n")
  invisible(x)
}