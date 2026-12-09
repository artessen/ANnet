test_that("normalisation round-trips and tolerates constant columns", {
  X = cbind(a = c(1, 5, 9, 3), b = c(2, 2, 2, 2))
  st = ANnet:::fColStats(X)
  for (m in c("Feature scaling [0:1]", "Feature scaling [-1:1]", "Standard Score")) {
    Z = ANnet:::fNorm(X, m, st)
    expect_true(all(is.finite(Z)))
    expect_equal(ANnet:::fNormInv(Z, m, st), X, ignore_attr = TRUE)
  }
})

test_that("pattern delay has no look-ahead for any lead time", {
  X  = data.frame(x = 1:20)
  Ot = data.frame(y = 101:120)
  for (lt in 0:3) {
    d = ANnet:::fPatternDelayData(X, Ot, "NARX", 2, lt)
    t = d$X$x.0                       # issue time
    expect_equal(d$Ot$y, 100 + t + lt)
    expect_true(all(d$X$y.1 - 100 < t + lt))
    expect_equal(d$X$y.1 - 100, if (lt == 0) t - 1 else t)
  }
})

test_that("cross-validation and split sizes agree", {
  for (k in c(10, 101, 333)) {
    sf = c(0.7, 0.15, 0.15)
    n  = ANnet:::fSplitSizes(k, sf)
    expect_equal(sum(n), k)
    s = ANnet:::fSplitDataset(matrix(seq_len(k)), sf)
    expect_equal(unname(sapply(s, NROW)), n)
  }
  cv = ANnet:::fCrossValidation(50, c(0.7, 0.15, 0.15), "k-fold", 5)
  expect_length(cv, 5)
  expect_true(all(sapply(cv, function(x) setequal(x, 1:50))))
  expect_error(ANnet:::fCrossValidation(10, c(0.7, 0.15, 0.15), "leave-k-out", 20))
})

test_that("efficiency criteria are correct and NA on empty sets", {
  o = c(1, 2, 3, 4); s = c(1.5, 2, 2.5, 4)
  expect_equal(fRMSE(o, s), sqrt(mean((o - s)^2)))
  expect_equal(fNSE(o, o), 1)
  expect_equal(fPBIAS(o, s), 100 * sum(o - s) / sum(o))
  expect_equal(fR2(o, s), cor(o, s)^2)
  expect_true(is.na(fNSE(matrix(numeric(0), 0, 1), matrix(numeric(0), 0, 1))))
})
