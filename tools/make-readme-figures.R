# Regenerates the figures in man/figures used by README.md.
# Run from the package root with the package installed: Rscript tools/make-readme-figures.R
library(ANnet)
out = normalizePath("man/figures")
old = setwd(tempdir()); on.exit(setwd(old))

# NARX one-step-ahead model on the synthetic time series
d = ANnetSyntheticData("timeseries", n = 400, seed = 1)
net = ANnet(d$Input, d$Target, Model.Type = "NARX", Pattern.Delay = 2,
            Hidden.Layer.Neurons = 5, ActFun.Names = c("tanh", "linear"),
            Max.Training.Attempts = 4, Max.Training.Epochs = 100,
            Print.Results = FALSE, Seed = 1)
size = list(Plot.Width = 900, Plot.Height = 650)
do.call(fPlotScatter,        c(list(net, TRUE, file.path(out, "plot-scatter")), size))
do.call(fPlotPattern,        c(list(net, TRUE, file.path(out, "plot-pattern")), size))
do.call(fPlotErrorHistogram, c(list(net, TRUE, file.path(out, "plot-errorhist")), size))

# RMSE evolution: k-random cross-validation gives a range over 6 networks
cv = ANnet(d$Input, d$Target, Model.Type = "NARX", Pattern.Delay = 2,
           Hidden.Layer.Neurons = 5, ActFun.Names = c("tanh", "linear"),
           Cross.Validation = "k-random", k.Cross.Validation = 6,
           Max.Training.Epochs = 100, Print.Results = FALSE, Seed = 2)
fPlotRMSE(cv, TRUE, file.path(out, "plot-rmse"), 900, 500)

# Permutation importance with an uninformative input added
r = ANnetSyntheticData("regression", n = 400, seed = 3)
set.seed(3); r$Input$noise = rnorm(400)
ens = ANnet(r$Input, r$Target, Hidden.Layer.Neurons = 6, ActFun.Names = c("tanh", "linear"),
            Ensemble.Objects = 5, Max.Training.Epochs = 100, Print.Results = FALSE, Seed = 3)
png(file.path(out, "plot-importance.png"), width = 900, height = 400)
print(fPlotImportance(fANnetImportance(ens, Seed = 1)))
dev.off()

# Drop the "-Ensemble-1-Output-1" suffixes
for (f in list.files(out, pattern = "-Ensemble-1.*\\.png$", full.names = TRUE)) {
  file.rename(f, sub("-Ensemble-1(-Output-1)?\\.png$", ".png", f))
}
