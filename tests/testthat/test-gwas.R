# The GWAS statistics must equal the definition, written out in plain R:
# LR = 1/2 s' A^-1 s with s = W'Py and A = W'PW.
set.seed(11)
n <- 120; nb <- 25
ids <- paste0("i", seq_len(n))
hap <- do.call(cbind, lapply(seq_len(nb), function(b)
  matrix(sample(1:4, 2 * n, TRUE, c(4, 3, 2, 1)), n)))
storage.mode(hap) <- "integer"; rownames(hap) <- ids
snp <- matrix(as.numeric(rbinom(n * 40, 2, rep(runif(40, 0.1, 0.9), each = n))), n, dimnames = list(ids, NULL))
snp[, 7] <- 2                                  # monomorphic
count <- function(b, a) (hap[, 2 * b - 1] == a) + (hap[, 2 * b] == a)
X <- cbind(1, rnorm(n))
y <- setNames(1.5 * count(9, 2) + snp[, 20] + X[, 2] + rnorm(n), ids)

fit_quiet <- function(...) suppressMessages(masreml(..., verbose = FALSE, n_threads = 1))
gwas <- function(...) suppressMessages(run_gwas(...))
proj <- function(fit, G) {
  s2 <- fit$varcomp$sigma2
  Vi <- solve(G * s2[[1]] + diag(n) * s2[[2]])
  Vi - Vi %*% X %*% solve(t(X) %*% Vi %*% X, t(X) %*% Vi)
}
lr_def <- function(W, P) { s <- crossprod(W, P %*% y); sum(s * solve(crossprod(W, P %*% W), s)) / 2 }

test_that("SNP GWAS gives the Wald test with raw genotypes and a covariate", {
  m <- list(snp_add = snp); f <- fit_quiet(y, X = X, markers = m); g <- gwas(m, y, f, X = X)
  P <- proj(f, build_G_snp(snp))
  lr <- sapply(seq_len(40)[-7], function(j) lr_def(snp[, j, drop = FALSE], P))
  expect_equal(g$lr[-7], lr, tolerance = 1e-8)
  expect_equal(g$pval[-7], pchisq(2 * lr, 1, lower.tail = FALSE), tolerance = 1e-8)
  expect_equal(c(g$lr[7], g$pval[7]), c(0, 1))
  # counting the other allele changes the sign of the effect only
  h <- gwas(list(snp_add = 2 - snp), y, f, X = X)
  expect_equal(h$lr, g$lr, tolerance = 1e-8); expect_equal(h$beta, -g$beta, tolerance = 1e-8)
})

test_that("microhaplotype GWAS gives the joint test of the alleles of a block", {
  m <- list(mh_add = hap); f <- fit_quiet(y, X = X, markers = m); g <- gwas(m, y, f, X = X)
  P <- proj(f, build_G_mh(hap))
  lr <- sapply(seq_len(nb), function(b) lr_def(sapply(2:4, function(a) count(b, a)), P))
  expect_equal(g$lr, lr, tolerance = 1e-8)
  expect_equal(g$pval, pchisq(2 * lr, 3, lower.tail = FALSE), tolerance = 1e-8)
  expect_equal(which.max(g$lr), 9)
})

test_that("an allele code that does not occur changes nothing", {
  # list input takes the codes as they are: 0-based without and with a gap
  as_list <- function(h) list(chr1 = data.frame(id = ids, h))
  gap <- hap; gap[gap == 4L] <- 6L
  f <- fit_quiet(y, X = X, markers = list(mh_add = hap))
  a <- gwas(list(mh_add = as_list(hap - 1L)), y, f, X = X)
  b <- gwas(list(mh_add = as_list(gap - 1L)), y, f, X = X)
  expect_equal(b$lr, a$lr, tolerance = 1e-8)
  expect_equal(b$pval, a$pval, tolerance = 1e-8)
})
