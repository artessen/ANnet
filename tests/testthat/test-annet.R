test_that("IO model fits a smooth function and simulation reproduces it", {
  d = ANnetSyntheticData("regression", n = 300, seed = 42)
  net = quiet(ANnet(d$Input, d$Target, Hidden.Layer.Neurons = 6,
                    ActFun.Names = c("tanh", "linear"), Max.Training.Attempts = 2,
                    Max.Training.Epochs = 150, Print.Results = FALSE, Seed = 1))
  tr = net$ens1$net1@TrainingResults
  expect_gt(tr$NSE["Test", 1], 0.98)
  sim = fANnetSim(net, d$Input)
  expect_equal(unname(sim$ens1$net1), unname(net$ens1$net1@Database$Output), tolerance = 1e-10)
})

test_that("results are reproducible with a seed", {
  d = ANnetSyntheticData("regression", n = 100, seed = 1)
  run = function() quiet(ANnet(d$Input, d$Target, Hidden.Layer.Neurons = 3,
                               Max.Training.Epochs = 10, Print.Results = FALSE, Seed = 7))
  expect_identical(run()$ens1$net1@Weights, run()$ens1$net1@Weights)
})

test_that("Steepest-Descent now reduces the error", {
  d = ANnetSyntheticData("regression", n = 200, seed = 3)
  net = quiet(ANnet(d$Input, d$Target, Hidden.Layer.Neurons = 6,
                    Training.Function = "Steepest-Descent", Max.Training.Epochs = 100,
                    Print.Results = FALSE, Seed = 2))
  R = net$ens1$net1@TrainingResults$RMSEepoch
  expect_lt(R[1, ncol(R)], R[1, 1])
})

test_that("NARX simulation uses the supplied Target", {
  d = ANnetSyntheticData("timeseries", n = 300, seed = 5)
  net = quiet(ANnet(d$Input, d$Target, Model.Type = "NARX", Pattern.Delay = 2,
                    Hidden.Layer.Neurons = 4, Max.Training.Epochs = 80,
                    Print.Results = FALSE, Seed = 3))
  sim = fANnetSim(net, d$Input, d$Target)$ens1$net1
  expect_equal(unname(sim), unname(net$ens1$net1@Database$Output), tolerance = 1e-10)
  expect_gt(net$ens1$net1@TrainingResults$NSE["Test", 1], 0.9)
  expect_error(fANnetSim(net, d$Input), "Target")
})

test_that("simulation forecasts beyond the data with a lead time", {
  d = ANnetSyntheticData("timeseries", n = 200, seed = 6)
  net = quiet(ANnet(d$Input, d$Target, Pattern.Delay = 3, Lead.Time = 2,
                    Hidden.Layer.Neurons = 4, Max.Training.Epochs = 30,
                    Print.Results = FALSE, Seed = 3))
  sim = fANnetSim(net, d$Input)$ens1$net1
  expect_equal(as.integer(rownames(sim)), (3 + 1 + 2):(200 + 2))
  expect_equal(unname(sim[seq_len(200 - 2 - 3), , drop = FALSE]),
               unname(net$ens1$net1@Database$Output), tolerance = 1e-10)
})

test_that("edge cases from the review are handled", {
  d = ANnetSyntheticData("regression", n = 120, seed = 9)
  run = function(...) quiet(ANnet(d$Input, d$Target, Max.Training.Epochs = 15,
                                  Print.Results = FALSE, Seed = 1, ...))
  expect_s4_class(run(Dataset.Split.Factor = c(1, 0, 0))$ens1$net1, "ANnet")
  expect_s4_class(run(Dataset.Split.Factor = c(0.6, 0.2, 0.2))$ens1$net1, "ANnet")
  expect_equal(run(Hidden.Layer.Neurons = c(5, 3))$ens1$net1@ModelSpecifications$HiddenLayers, 2)
  expect_s4_class(run(Data.Normalisation = FALSE)$ens1$net1, "ANnet")
  expect_length(run(Cross.Validation = "k-random", k.Cross.Validation = 3)$ens1, 3)
  nn = run(Data.Normalisation = FALSE)
  expect_equal(unname(fANnetSim(nn, d$Input)$ens1$net1), unname(nn$ens1$net1@Database$Output), tolerance = 1e-10)
  m = as.matrix(d$Input)
  expect_s4_class(quiet(ANnet(m, d$Target, Max.Training.Epochs = 5, Print.Results = FALSE))$ens1$net1, "ANnet")
  expect_error(run(Autoencode.Input = TRUE), "not implemented")
})

test_that("best attempt is selected on validation, not test", {
  d = ANnetSyntheticData("regression", n = 150, seed = 4)
  net = quiet(ANnet(d$Input, d$Target, Hidden.Layer.Neurons = 2, Max.Training.Epochs = 5,
                    Max.Training.Attempts = 1, Print.Results = FALSE, Seed = 1))
  a = net$ens1$net1; b = a
  a@TrainingResults$RMSEepoch[, a@TrainingResults$epoch] = c(9, 1, 9)
  b@TrainingResults$RMSEepoch[, b@TrainingResults$epoch] = c(0, 2, 0)
  expect_identical(ANnet:::fGetBestANnet(list(a, b)), a)
})
