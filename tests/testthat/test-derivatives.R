skip_if_not_installed("numDeriv")

setup_net = function(act, h = c(4, 3), seed = 1) {
  set.seed(seed)
  k = 25; i = 3; j = 2
  sf = c(1, 0, 0)
  X  = ANnet:::fSplitDataset(matrix(rnorm(k*i), k, i), sf)
  Ot = ANnet:::fSplitDataset(matrix(rnorm(k*j), k, j), sf)
  B  = ANnet:::fSplitDataset(matrix(1, k, 1), sf)
  W  = ANnet:::fRandomiseWeights(i, h, j)
  a  = ifelse(act == "tanh", 1.7159, 1); b = ifelse(act == "tanh", 0.6667, 1)
  list(X=X, Ot=Ot, B=B, W=W, a=a, b=b, sf=sf, act=act, i=i, h=h, j=j, k=k)
}

for (act in list(c("tanh","tanh","linear"), c("tanh","logsig","tanh"),
                 c("Swish","ReLU","linear"), c("tanh","linear"))) {
  test_that(paste("Steepest-Descent step equals minus the SSE gradient:", paste(act, collapse="/")), {
    h = if (length(act) == 2) 4 else c(4, 3)
    s = setup_net(act, h)
    sse = function(Wv) {
      Ff = ANnet:::fFeedforward(s$X, s$sf, s$act, s$a, s$b, wRebuild(Wv, s$W), s$B)
      0.5 * sum((s$Ot$cal - Ff$Y$o$cal)^2)
    }
    g  = numDeriv::grad(sse, wFlat(s$W))
    Ff = ANnet:::fFeedforward(s$X, s$sf, s$act, s$a, s$b, s$W, s$B)
    dW = ANnet:::fdeltaSD(s$X, Ff, s$W, s$B, s$Ot$cal - Ff$Y$o$cal, 1)
    expect_equal(wFlat(dW), -g, tolerance = 1e-6)
  })

  test_that(paste("Levenberg-Marquardt Jacobian matches numerical Jacobian:", paste(act, collapse="/")), {
    h = if (length(act) == 2) 4 else c(4, 3)
    s = setup_net(act, h)
    resid = function(Wv) {
      Ff = ANnet:::fFeedforward(s$X, s$sf, s$act, s$a, s$b, wRebuild(Wv, s$W), s$B)
      as.vector(s$Ot$cal - Ff$Y$o$cal)
    }
    Jn = numDeriv::jacobian(resid, wFlat(s$W))
    Ff = ANnet:::fFeedforward(s$X, s$sf, s$act, s$a, s$b, s$W, s$B)
    J  = ANnet:::fJacobian(s$i, s$h, s$j, s$k, s$X, Ff, s$W, s$B)
    n  = sapply(s$W, length); starts = cumsum(c(0, n[-length(n)]))
    ord = unlist(lapply(rev(seq_along(n)), function(l) starts[l] + seq_len(n[l])))
    expect_equal(J, Jn[, ord], tolerance = 1e-6)
  })
}

test_that("fConvertdW inverts the Jacobian column order", {
  W  = ANnet:::fRandomiseWeights(3, c(4, 2), 2)
  v  = unlist(lapply(rev(W), as.vector))
  expect_equal(ANnet:::fConvertdW(3, c(4, 2), 2, v), W)
})

test_that("activation derivatives match numerical derivatives", {
  x = seq(-2.5, 2.5, by = 0.37)
  for (fn in c("linear", "logsig", "tanh", "Swish", "ReLU")) {
    for (a in c(1, 2)) {
      b = 0.6667
      y  = ANnet:::f(x, fn, a, b)
      dn = numDeriv::grad(function(z) ANnet:::f(z, fn, a, b), x)
      expect_equal(ANnet:::fd(y, fn, a, b, x), dn, tolerance = 1e-6, info = paste(fn, a))
    }
  }
})
