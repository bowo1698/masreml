# GEBV of new individuals must be the BLUP s2g * G_te,tr * V^-1 (y - Xb).
d  <- load_data("small")
tr <- d$train_idx; te <- d$test_idx
fit_quiet <- function(...) suppressMessages(masreml(..., verbose = FALSE, n_threads = 1))
trait <- function(col) setNames(d$pheno[[col]], d$pheno$id)[tr]

# the definition, with V formed and solved directly
blup <- function(fit, y, G, X = matrix(1, length(y))) {
  s2 <- fit$varcomp$sigma2; k <- names(G)
  V  <- Reduce(`+`, lapply(k, function(i) s2[[i]] * G[[i]][tr, tr])) + diag(s2[["residual"]], length(tr))
  Py <- solve(V, y - drop(X %*% fit$fixed_effects))
  Reduce(`+`, lapply(k, function(i) s2[[i]] * drop(G[[i]][te, tr] %*% Py)))
}
G_snp <- build_G_snp(d$snp, ref_W = d$snp[tr, ])
G_dom <- build_D_snp(d$snp)

test_that("G_full mode gives the BLUP, also with covariates and two components", {
  y <- trait("y_cont_qtl_snp"); X <- cbind(1, d$pheno$sex[tr] == d$pheno$sex[1])
  for (G in list(list(snp_add = G_snp), list(snp_add = G_snp, snp_dom = G_dom))) {
    f <- fit_quiet(y, X = X, G = lapply(G, function(g) g[tr, tr]))
    expect_no_warning(p <- predict(f, G_full = G, test_ids = d$pheno$id[te]))
    expect_equal(unname(p$GEBV), unname(blup(f, y, G, X)), tolerance = 1e-8)
    # the order of train_ids does not matter
    q <- predict(f, G_full = G, train_ids = rev(names(y)), test_ids = d$pheno$id[te])
    expect_equal(q$GEBV, p$GEBV)
  }
})

test_that("training individuals predicted as new get their training GEBV", {
  f <- fit_quiet(trait("y_cont_qtl_snp"), markers = list(snp_add = d$snp[tr, ]))
  p <- predict(f, markers_new = list(snp_add = d$snp[tr, ]), markers_train = list(snp_add = d$snp[rev(tr), ]))
  expect_equal(p$GEBV, f$total_gebv, tolerance = 1e-6)
})

test_that("SNP and microhaplotype marker modes give the BLUP", {
  f <- fit_quiet(trait("y_cont_qtl_snp"), markers = list(snp_add = d$snp[tr, ]))
  expect_no_warning(p <- predict(f, markers_new = list(snp_add = d$snp[te, ]), markers_train = list(snp_add = d$snp[tr, ])))
  expect_equal(unname(p$GEBV), unname(blup(f, trait("y_cont_qtl_snp"), list(snp_add = G_snp))), tolerance = 1e-8)

  y <- trait("y_cont_qtl_mh"); G <- build_G_mh(d$mh, ref_mh = d$mh[tr, ])
  G <- G / mean(diag(G)[tr])
  as_list <- function(m) list(chr1 = data.frame(id = rownames(m), m - min(d$mh)))
  for (form in list(identity, as_list)) {
    f <- fit_quiet(y, markers = list(mh_add = form(d$mh[tr, ])))
    expect_no_warning(p <- predict(f, markers_new = list(mh_add = form(d$mh[te, ])), markers_train = list(mh_add = form(d$mh[tr, ]))))
    expect_equal(unname(p$GEBV), unname(blup(f, y, list(mh_add = G))), tolerance = 1e-8)
    expect_named(p$GEBV, d$pheno$id[te])
  }
})

test_that("binary traits predict on the working-response scale", {
  f <- fit_quiet(trait("y_bin_qtl_snp"), markers = list(snp_add = d$snp[tr, ]), trait = "binary")
  p <- predict(f, markers_new = list(snp_add = d$snp[tr, ]), markers_train = list(snp_add = d$snp[tr, ]))
  expect_equal(p$GEBV, f$total_gebv, tolerance = 1e-6)
})

test_that("a matrix that is not the one of the fit, or an old fit, is reported", {
  y <- trait("y_cont_qtl_snp"); f <- fit_quiet(y, G = list(snp_add = G_snp[tr, tr]))
  expect_warning(predict(f, G_full = list(snp_add = 2 * G_snp)), "does not reproduce")
  expect_error(predict(f, G_full = list(snp_add = G_snp), train_ids = names(y)[-1]), "the fit used")
  f$residuals <- NULL
  expect_error(predict(f, G_full = list(snp_add = G_snp)), "Refit")
  f <- fit_quiet(y, markers = list(snp_add = d$snp[tr, ], snp_dom = d$snp[tr, ]))
  expect_error(predict(f, markers_new = list(snp_add = d$snp[te, ]), markers_train = list(snp_add = d$snp[tr, ])), "snp_dom")
})
