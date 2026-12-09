# ANnet (development version)

- `fPlotRMSE()` draws the mean RMSE per dataset as a line over the range band, on a logarithmic axis by default (`Log.Scale`).
- `fPlotErrorHistogram()` chooses the number of bins from the number of points instead of a fixed 64.
- README documents the plot functions with example figures, and `examples/` holds a worked rainfall-runoff forecasting notebook.

# ANnet 1.2.0

## New features

- `fANnetForecast()`: closed-loop (recursive) multi-step forecasting for NAR and NARX models, for any lead time. Each ensemble member produces its own trajectory from its own predictions.
- `fANnetImportance()` and `fPlotImportance()`: permutation feature importance (Breiman, 2001) on the test, validation or training set, with RMSE, NSE or KGE as the loss, and the lags of each variable grouped by default.
- `fKGE()`: Kling-Gupta efficiency (Gupta et al., 2009), now also reported in `TrainingResults` and by `fWriteResults()`.
- `Weight.Decay` argument of `ANnet()`: L2 regularisation in both Levenberg-Marquardt and Steepest-Descent, minimising `(1 - g) * mean(e^2) + g * mean(w^2)`. The default 0 reproduces version 1.1.0 exactly.

# ANnet 1.1.0

First public release: the 2019 code, reviewed, corrected and packaged as an installable R package with tests.

## Bug fixes

- The code no longer depends on `fBasics`, whose `colStdevs()` was removed upstream and broke every run.
- Steepest-Descent: the gradient omitted the activation derivative of hidden layers (and of non-linear output layers). It is now exact, checked against numerical derivatives. This also affects `Training.Function = "Adaptive"` when the damping factor exceeds 1000.
- `fANnetSim()` overwrote a supplied `Target` with zeros, so NAR/NARX simulations used zero lags. It also failed when `Data.Normalisation = FALSE`.
- The best training attempt was selected on validation and test error. It is now selected on validation error only.
- The per-epoch error used for early stopping, the Levenberg-Marquardt step acceptance and the training plot was the mean absolute error, labelled RMSE. It is now the RMSE.
- NAR/NARX inputs with `Lead.Time >= 2` included target values from after the forecast issue time (look-ahead). Autoregressive inputs are now the most recent values known at issue time.
- Cross-validation and dataset splitting used different rounding, so some rows moved between training, validation and test sets.
- `Dataset.Split.Factor` without a validation set crashed, and the sum-to-one check used exact floating-point equality.
- Swish derivative was wrong for `a != 1`, and the linear derivative was 0 when the output was exactly 0.
- `Hidden.Layer.Neurons = c(5, 3)` without `Hidden.Layers` was rejected.
- `Preload.ANnetAE.Object` referred to an undefined variable, and an invalid `k.Cross.Validation` called `break` outside a loop.
- Constant input columns produced division by zero in the normalisation.

## Changes

- Normalisation statistics are computed on the training subset rather than the full dataset.
- `fANnetSim()` with a lead time also forecasts beyond the end of the data. Result row names give the predicted row of the original series.
- New `Seed` argument for reproducible runs, including on parallel workers.
- `Input` and `Target` can be matrices or tibbles.
- Defaults: `Plot.Results = FALSE` and `Save.Results = FALSE`, so nothing is written to the working directory unless requested.
- Packages are no longer installed automatically at run time.
- Unimplemented options (`Autoencode.Input`, `Training.Mode = "Online"`) now raise an error instead of running silently. `"Close-Loop"` warns and trains in open loop.
- Plot functions rewritten on `ggplot2` (>= 3.4) without `ggplotify`. File names say "Ensemble".
- New `ANnetSyntheticData()` for examples. Metrics of an empty dataset are `NA` rather than 0.
