# NARX forecasting model with a lead time of 1 step on a synthetic time series
library(ANnet)
d = ANnetSyntheticData("timeseries", n = 600, seed = 1)
net = ANnet(Input = d$Input, Target = d$Target,
            Model.Type = "NARX", Pattern.Delay = 3, Lead.Time = 1,
            Hidden.Layer.Neurons = 6, ActFun.Names = c("tanh", "linear"),
            Ensemble.Objects = 4, Max.Training.Attempts = 4,
            Max.Training.Epochs = 200, Seed = 1)
# One-step-ahead simulation with observed lags; the last row is a forecast
# beyond the end of the data (its row name is NROW(d$Input) + 1)
sim = fANnetSim(net, d$Input, d$Target)
ens = sapply(sim, function(e) e$net1[, 1])
tail(cbind(mean = rowMeans(ens), min = apply(ens, 1, min), max = apply(ens, 1, max)))
