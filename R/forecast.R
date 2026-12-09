################################################################################
#################### ANnet - CLOSED-LOOP MULTI-STEP FORECAST ###################
################################################################################
# Author: Arthur Hrast Essenfelder
################################################################################

#' Closed-loop multi-step forecast with a NAR or NARX model
#'
#' Forecasts `Horizon` steps beyond the forecast origin by feeding each
#' prediction back as an autoregressive input for the following steps (closed
#' loop, also called recursive or iterated forecasting). Each network of the
#' ensemble produces its own trajectory from its own predictions.
#'
#' For a model trained with `Lead.Time = L`, the prediction of step `T + h`
#' uses the target values up to `T + h - L` (observed up to the origin `T`,
#' predicted afterwards) and, for NARX, the exogenous inputs up to `T + h - L`.
#' Future exogenous inputs must therefore be supplied (for example from a
#' weather forecast). Errors accumulate along the trajectory, so the spread of
#' the ensemble members is a useful, if partial, indication of uncertainty.
#'
#' @param ANnet list returned by [ANnet()] for a `"NAR"` or `"NARX"` model.
#' @param Target data.frame of observed targets, rows 1 to `T` (the origin is
#'   the last row).
#' @param Input data.frame of exogenous inputs for NARX models, with at least
#'   `NROW(Target) + Horizon - Lead.Time` rows. Ignored for NAR models.
#' @param Horizon number of steps to forecast.
#' @return A list with the structure of `ANnet` (`ens1$net1`, ...), each
#'   element a `Horizon` x outputs matrix whose row names are the forecast
#'   rows `T + 1`, ..., `T + Horizon`.
#' @seealso [fANnetSim()] for one-step-ahead (open-loop) simulation.
#' @examples
#' d = ANnetSyntheticData("timeseries", n = 300, seed = 1)
#' net = ANnet(d$Input[1:250, , drop = FALSE], d$Target[1:250, , drop = FALSE],
#'             Model.Type = "NARX", Pattern.Delay = 2, Hidden.Layer.Neurons = 4,
#'             Max.Training.Epochs = 50, Print.Results = FALSE, Seed = 1)
#' fc = fANnetForecast(net, d$Target[1:250, , drop = FALSE],
#'                     d$Input[1:260, , drop = FALSE], Horizon = 10)
#' cbind(forecast = fc$ens1$net1[, 1], observed = d$Target$y[251:260])
#' @export
fANnetForecast = function(ANnet, Target, Input = NULL, Horizon = 1) {
  net1  = ANnet[[1]][[1]];
  spec  = slot(net1, "ModelSpecifications");
  mType = spec$ModelType;
  d     = spec$PatternDelay;
  lt    = spec$LeadTime;
  if (!(mType %in% c("NAR", "NARX"))) {
    stop("fANnetForecast() needs a NAR or NARX model; use fANnetSim() for IO models");
  }
  Horizon = as.integer(Horizon);
  if (Horizon < 1) { stop("Horizon must be a positive integer"); }
  Target = as.data.frame(Target);
  T0 = NROW(Target);
  if (T0 < d + lt) { stop("Target needs at least Pattern.Delay + Lead.Time rows"); }
  nX = T0 + Horizon - lt; # Last exogenous row needed
  if (mType == "NARX") {
    if (is.null(Input)) { stop("Input (exogenous data) is required for NARX models"); }
    Input = as.data.frame(Input);
    if (NROW(Input) < nX) {
      stop("Input must have at least NROW(Target) + Horizon - Lead.Time = ", nX, " rows");
    }
  }
  # Series padded to the horizon -------------------------------------------
  pad = function(df, n) {
    df = df[seq_len(min(NROW(df), n)),,drop=FALSE];
    if (NROW(df) < n) { df = rbind(df, df[rep(NA_integer_, n - NROW(df)),,drop=FALSE]); }
    df
  }
  nAll = T0 + Horizon;
  lapply(ANnet, function(ens) {
    lapply(ens, function(net) {
      Ot = pad(Target, nAll);
      X  = if (mType == "NARX") pad(Input, nAll) else Ot;
      for (hh in seq_len(Horizon)) {
        tg  = T0 + hh;                  # Row being forecast
        win = (tg - lt - d):tg;         # Rows needed to build its inputs
        if (min(win) < 1) { stop("Target is too short for this model"); }
        Xin = if (mType == "NARX") X[win,,drop=FALSE] else Ot[win,,drop=FALSE];
        row = fPatternDelayData(Xin, Ot[win,,drop=FALSE], mType, d, lt)$X;
        Ot[tg,] = fSimNet(net, row[NROW(row),,drop=FALSE]);
      }
      Y = as.matrix(Ot[(T0+1):nAll,,drop=FALSE]);
      rownames(Y) = as.character((T0+1):nAll);
      Y
    })
  })
}
# ==============================================================================
