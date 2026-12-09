# NARX model on a synthetic time series: training, one-step-ahead simulation,
# closed-loop multi-step forecast and permutation importance
library(ANnet)
d = ANnetSyntheticData("timeseries", n = 600, seed = 1)
train = 1:550
net = ANnet(Input = d$Input[train, , drop = FALSE], Target = d$Target[train, , drop = FALSE],
            Model.Type = "NARX", Pattern.Delay = 3, Lead.Time = 1,
            Hidden.Layer.Neurons = 6, ActFun.Names = c("tanh", "linear"),
            Weight.Decay = 0.01, Ensemble.Objects = 4, Max.Training.Attempts = 4,
            Max.Training.Epochs = 200, Seed = 1)

# Closed-loop forecast of the 20 steps after row 550, using the exogenous input
fc  = fANnetForecast(net, d$Target[train, , drop = FALSE], d$Input, Horizon = 20)
ens = sapply(fc, function(e) e$net1[, 1])
res = data.frame(observed = d$Target$y[551:570], mean = rowMeans(ens),
                 min = apply(ens, 1, min), max = apply(ens, 1, max))
print(res)
fKGE(res$observed, res$mean)

# Which inputs does the network rely on?
imp = fANnetImportance(net, n.Repeats = 10, Seed = 1)
print(fPlotImportance(imp))
