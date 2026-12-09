test_that("KGE is 1 for a perfect fit and matches its definition", {
  o = c(1, 3, 2, 5, 4); s = c(1.2, 2.7, 2.4, 4.6, 4.3)
  expect_equal(fKGE(o, o), 1)
  r = cor(o, s); a = sd(s)/sd(o); b = mean(s)/mean(o)
  expect_equal(fKGE(o, s), 1 - sqrt((r-1)^2 + (a-1)^2 + (b-1)^2))
  expect_true(is.na(fKGE(1, 1)))
})

test_that("regularised Steepest-Descent step equals minus the penalised gradient", {
  skip_if_not_installed("numDeriv")
  set.seed(2); k = 20; i = 2; h = 3; j = 1; sf = c(1, 0, 0); lambda = 0.7
  X  = ANnet:::fSplitDataset(matrix(rnorm(k*i), k, i), sf)
  Ot = ANnet:::fSplitDataset(matrix(rnorm(k*j), k, j), sf)
  B  = ANnet:::fSplitDataset(matrix(1, k, 1), sf)
  W  = ANnet:::fRandomiseWeights(i, h, j); act = c("tanh", "linear")
  obj = function(Wv) {
    Wl = wRebuild(Wv, W)
    Ff = ANnet:::fFeedforward(X, sf, act, c(1.7159, 1), c(0.6667, 1), Wl, B)
    0.5 * sum((Ot$cal - Ff$Y$o$cal)^2) + 0.5 * lambda * sum(Wv^2)
  }
  g  = numDeriv::grad(obj, wFlat(W))
  Ff = ANnet:::fFeedforward(X, sf, act, c(1.7159, 1), c(0.6667, 1), W, B)
  dW = ANnet:::fdeltaSD(X, Ff, W, B, Ot$cal - Ff$Y$o$cal, 1, lambda)
  expect_equal(wFlat(dW), -g, tolerance = 1e-6)
})

test_that("weight decay shrinks the weights and 0 reproduces the unregularised fit", {
  d = ANnetSyntheticData("regression", n = 150, seed = 8)
  run = function(g) quiet(ANnet(d$Input, d$Target, Hidden.Layer.Neurons = 8,
                                Max.Training.Epochs = 60, Weight.Decay = g,
                                Print.Results = FALSE, Seed = 4))$ens1$net1
  w0 = sum(unlist(run(0)@Weights$W)^2)
  w1 = sum(unlist(run(0.2)@Weights$W)^2)
  expect_lt(w1, w0)
  expect_error(quiet(ANnet(d$Input, d$Target, Weight.Decay = 1, Print.Results = FALSE)), "Weight.Decay")
})

for (lt in 0:2) {
  test_that(paste("closed-loop forecast is consistent with open-loop simulation, lead time", lt), {
    d = ANnetSyntheticData("timeseries", n = 260, seed = 10)
    net = quiet(ANnet(d$Input[1:200, , drop = FALSE], d$Target[1:200, , drop = FALSE],
                      Model.Type = "NARX", Pattern.Delay = 2, Lead.Time = lt,
                      Hidden.Layer.Neurons = 4, Max.Training.Epochs = 40,
                      Print.Results = FALSE, Seed = 5))
    T0 = 220; H = 5
    fc = fANnetForecast(net, d$Target[1:T0, , drop = FALSE], d$Input, Horizon = H)$ens1$net1
    expect_equal(rownames(fc), as.character((T0+1):(T0+H)))
    # Rebuild the trajectory step by step with open-loop simulation
    y = d$Target$y[1:T0]
    for (hh in 1:H) {
      tg = T0 + hh; n = tg - lt
      sim = fANnetSim(net, d$Input[1:n, , drop = FALSE], data.frame(y = y[1:n]))$ens1$net1
      expect_equal(unname(sim[as.character(tg), 1]), unname(fc[hh, 1]), tolerance = 1e-10)
      y = c(y, fc[hh, 1])
    }
    expect_error(fANnetForecast(net, d$Target[1:T0, , drop = FALSE], d$Input[1:T0, , drop = FALSE], H), "rows")
  })
}

test_that("NAR forecast works without Input and IO models are refused", {
  d = ANnetSyntheticData("timeseries", n = 200, seed = 11)
  nar = quiet(ANnet(Target = d$Target, Model.Type = "NAR", Pattern.Delay = 3,
                    Hidden.Layer.Neurons = 3, Max.Training.Epochs = 20,
                    Print.Results = FALSE, Seed = 1))
  expect_equal(dim(fANnetForecast(nar, d$Target, Horizon = 7)$ens1$net1), c(7L, 1L))
  io = quiet(ANnet(d$Input, d$Target, Max.Training.Epochs = 5, Print.Results = FALSE))
  expect_error(fANnetForecast(io, d$Target, d$Input, 3), "NAR or NARX")
})

test_that("permutation importance ranks informative inputs above noise", {
  d = ANnetSyntheticData("regression", n = 300, seed = 12)
  set.seed(1); d$Input$noise = rnorm(300)
  net = quiet(ANnet(d$Input, d$Target, Hidden.Layer.Neurons = 6, Max.Training.Epochs = 80,
                    Ensemble.Objects = 2, Print.Results = FALSE, Seed = 3))
  imp = fANnetImportance(net, n.Repeats = 5, Seed = 1)
  expect_setequal(unique(imp$Feature), c("x1", "x2", "noise"))
  m = tapply(imp$Importance, imp$Feature, mean)
  expect_true(all(m[c("x1", "x2")] > 10 * abs(m["noise"])))
  expect_s3_class(fPlotImportance(imp), "ggplot")
  imp2 = fANnetImportance(net, Metric = "KGE", n.Repeats = 2, Seed = 1)
  expect_true(all(imp2$Baseline <= 1))
})

test_that("importance groups the lags of delayed variables", {
  d = ANnetSyntheticData("timeseries", n = 200, seed = 13)
  net = quiet(ANnet(d$Input, d$Target, Model.Type = "NARX", Pattern.Delay = 2,
                    Hidden.Layer.Neurons = 3, Max.Training.Epochs = 20,
                    Print.Results = FALSE, Seed = 1))
  expect_setequal(fANnetImportance(net, n.Repeats = 2)$Feature, c("x", "y"))
  expect_setequal(fANnetImportance(net, n.Repeats = 2, Group = FALSE)$Feature,
                  c("x.0", "x.1", "x.2", "y.1", "y.2"))
})
