# Input-output model on synthetic regression data
library(ANnet)
d = ANnetSyntheticData("regression", n = 500, seed = 1)
net = ANnet(Input = d$Input, Target = d$Target,
            Hidden.Layer.Neurons = 8,
            ActFun.Names = c("tanh", "linear"),
            Cross.Validation = "k-random", k.Cross.Validation = 4,
            Max.Training.Attempts = 4, Max.Training.Epochs = 200,
            Plot.Results = TRUE, Seed = 1)
sim = fANnetSim(net, d$Input)
ens = simplify2array(lapply(sim$ens1, function(x) x[, 1]))
fNSE(d$Target, rowMeans(ens))
