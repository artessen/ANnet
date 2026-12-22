# ANnet

[![R-CMD-check](https://github.com/artessen/ANnet/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/artessen/ANnet/actions/workflows/R-CMD-check.yaml) [![DOI](https://zenodo.org/badge/github/1489836585.svg)](https://doi.org/10.5281/zenodo.25011111)

ANnet is a from-scratch implementation of feed-forward multilayer perceptron (MLP) neural networks in base R. Networks are trained by back-propagation with the Levenberg-Marquardt algorithm (exact Jacobian) or Steepest-Descent, with validation-based early stopping, repeated training attempts from random initial weights, cross-validation schemes and ensembles. It was written for streamflow forecasting and supports the model types common in hydrological applications.

| Model type | Inputs for a forecast issued at time t of the target at t + lead time |
|---|---|
| `IO` | Exogenous inputs at t, t-1, ..., t-d |
| `NAR` | The d most recent observed target values |
| `NARX` | Both of the above |
| `AE` | Autoencoder (target = input) |

The code was developed during my PhD at Ca' Foscari University of Venice and used in the thesis *Climate Change and Watershed Planning: Understanding the Related Impacts and Risks* (2017), where it is described in Chapter 2 and Appendices 2 and 3.

## Installation

```r
# install.packages("remotes")
remotes::install_github("artessen/ANnet")
```

Dependencies: `ggplot2` and `gridExtra` (plots). Everything else is base R.

## Quick start

```r
library(ANnet)
d = ANnetSyntheticData("regression", n = 500, seed = 1)

net = ANnet(Input = d$Input, Target = d$Target,
            Hidden.Layer.Neurons = 8,                 # one hidden layer
            ActFun.Names = c("tanh", "linear"),       # hidden, output
            Dataset.Split.Factor = c(0.70, 0.15, 0.15),
            Max.Training.Attempts = 4,                # best of 4 on validation
            Max.Training.Epochs = 200,
            Plot.Results = TRUE, Seed = 1)

net$ens1$net1@TrainingResults$NSE                    # rows: Training, Validation, Test
sim = fANnetSim(net, d$Input)                        # simulate with new data
```

A complete worked example, from data to forecasts, is the [rainfall-runoff notebook](examples/rainfall-runoff/rainfall_runoff.md). Shorter scripts are in [`inst/examples/`](inst/examples/). See `?ANnet` for every argument.

## Main functions

| Function | Purpose |
|---|---|
| `ANnet()` | Train networks (optionally with `Weight.Decay` L2 regularisation) |
| `fANnetSim()` | One-step-ahead (open-loop) simulation on new data |
| `fANnetForecast()` | Closed-loop multi-step forecast for NAR/NARX models |
| `fANnetImportance()`, `fPlotImportance()` | Permutation feature importance |
| `fR()`, `fR2()`, `fNSE()`, `fKGE()`, `fPBIAS()`, `fRMSE()`, `fMAE()`, `fMBE()` | Efficiency criteria |
| `fWriteResults()`, `fPlotScatter()`, `fPlotPattern()`, `fPlotErrorHistogram()`, `fPlotRMSE()` | Reporting |

## Plots

All plot functions take the list returned by `ANnet()`, draw one figure per ensemble member and per output, and write PNG files to the working directory when `Save.To.File = TRUE`. Within an ensemble member, results are summarised over its cross-validation networks (mean, minimum and maximum of the outputs). `ANnet(..., Plot.Results = TRUE)` draws the first four after training. The figures below come from a NARX model on the synthetic time series of `ANnetSyntheticData("timeseries")` and are produced by [`tools/make-readme-figures.R`](tools/make-readme-figures.R).

### `fPlotScatter()`: simulated against observed

One panel per dataset (training, validation, test) plus all data together. The red line is the 1:1 line and the dashed line is the linear regression of simulated on observed values, so a gap between the two shows a systematic bias or a compressed range (typically under-predicted peaks).

![Scatter plot](man/figures/plot-scatter.png)

### `fPlotPattern()`: observed and simulated series

Observed values (red points) and the mean simulated values (dashed line) in pattern order, with the range over the cross-validation networks as a grey band. With the default sequential split, the panels are contiguous periods, which makes it easy to see where in time the model fails (e.g. on peaks or recessions).

![Pattern plot](man/figures/plot-pattern.png)

### `fPlotErrorHistogram()`: error distribution

Histogram of the errors (simulated minus observed) per dataset. A distribution centred on zero and similar across datasets indicates no bias and no over-fitting; a shift shows bias, and a long tail shows a few large errors, which in hydrology are usually the peaks.

![Error histogram](man/figures/plot-errorhist.png)

### `fPlotRMSE()`: training evolution

Normalised RMSE per epoch for the training, validation and test sets: the mean as a line and the range over the cross-validation networks as a band, on a logarithmic axis by default. Each network stops at its own best epoch, chosen on the validation curve. A validation curve that rises while the training curve keeps falling is the signature of over-fitting that early stopping prevents.

![RMSE evolution](man/figures/plot-rmse.png)

### `fPlotImportance()`: permutation importance

Mean permutation importance of each input over the networks of the ensemble, with the range as error bars, from `fANnetImportance()`. In this example a pure noise input was added to the two informative inputs and is correctly found to be irrelevant.

![Permutation importance](man/figures/plot-importance.png)

## Structure of the result

`ANnet()` returns a list of ensemble members (`ens1`, `ens2`, ...). Each member is a list of trained networks, one per cross-validation run (`net1`, `net2`, ...), and each network is an S4 object of class `ANnet` with slots:

| Slot | Content |
|---|---|
| `Database` | `Indices` (row ID and dataset label), `Input`, `Target`, `Output` in original units |
| `ModelSpecifications` | model type, layers, neurons, activation functions, delays, lead time, split, bias factor |
| `DataNormalisation` | method and the input and target statistics |
| `Weights` | `W`, one matrix per layer, bias weights in the last row |
| `TrainingResults` | best epoch, per-epoch normalised RMSE, and MAE, MBE, R, R2, NSE, KGE, PBIAS, RMSE |

## Methodological notes

- **Data split.** With `Cross.Validation = "NA"` (default) the split is sequential: the first 70 % of rows for training, the next 15 % for validation, the last 15 % for testing, which suits time series. Use `"k-random"` for random splits.
- **Early stopping and selection.** Training stops after 6 consecutive epochs without improvement of the validation RMSE, and the best of `Max.Training.Attempts` attempts is chosen on validation RMSE. The test set is never used for any choice.
- **Normalisation** statistics are computed on the training subset only.
- **Scaling.** Levenberg-Marquardt builds a dense Jacobian of size (samples × outputs) × weights, so it is best suited to networks with up to a few hundred weights and datasets up to some tens of thousands of rows.
- **Closed loop.** Training is always open loop (observed lags as inputs). Closed-loop operation is available at forecast time through `fANnetForecast()`, where errors accumulate along the horizon.
- **Permutation importance** underestimates the importance of inputs that are strongly correlated with other inputs (successive lags, for instance). Lags of a variable are therefore permuted together by default.
- **Not implemented** (arguments are reserved and raise an error or a warning): closed-loop training, online training, and input reduction by autoencoder.

## Differences from the thesis version

Version 1.1.0 is a corrected and packaged version of the 2019 code, which had evolved from the version printed in the thesis. The corrections are listed in [NEWS.md](NEWS.md). The thesis results used Levenberg-Marquardt only and selected networks on validation error, so they are not affected by the Steepest-Descent gradient error or by the test-set selection error that the 2019 code had introduced.

## Citation

```r
citation("ANnet")
```

## Acknowledgements

The development of `ANnet` was assisted by Claude (Anthropic), see [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md).

## Licence

GPL (>= 3). See [LICENSE.md](LICENSE.md).
