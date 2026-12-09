################################################################################
######################### ANnet - SIMULATION FUNCTION ##########################
################################################################################
# Author: Arthur Hrast Essenfelder
################################################################################

#' Simulate with a trained ANnet model
#'
#' Runs the feedforward step of every network in a list returned by [ANnet()]
#' on new data. NAR and NARX models are simulated one step ahead (open loop),
#' using the observed target values supplied in `Target` as autoregressive
#' inputs.
#'
#' With `Lead.Time > 0`, the last `Lead.Time` rows of `Input` are also used,
#' so the result includes forecasts beyond the end of the data. The row names
#' of each result give the row of the original series that is predicted
#' (values above `NROW(Input)` are forecasts beyond the data).
#'
#' @param ANnet list returned by [ANnet()].
#' @param Input data.frame of inputs with the same columns as in training. Not
#'   needed for NAR models.
#' @param Target data.frame of observed targets, required for NAR and NARX
#'   models (as autoregressive inputs), ignored otherwise.
#' @return A list with the structure of `ANnet` (`ens1$net1`, ...), each
#'   element a matrix of simulated outputs in original units.
#' @examples
#' d = ANnetSyntheticData("regression", n = 200, seed = 1)
#' net = ANnet(d$Input, d$Target, Hidden.Layer.Neurons = 6,
#'             Max.Training.Epochs = 30, Print.Results = FALSE, Seed = 1)
#' sim = fANnetSim(net, d$Input)
#' fNSE(d$Target, sim$ens1$net1)
#' @export
fANnetSim = function(ANnet, Input, Target) {

  # Initial checks and setups ----------------------------------------------
  net1  = ANnet[[1]][[1]];
  spec  = slot(net1, "ModelSpecifications");
  mType = spec$ModelType;
  d     = spec$PatternDelay;
  lt    = spec$LeadTime;
  i     = NCOL(slot(net1, "Database")$Input);
  tNames = colnames(slot(net1, "Database")$Target);
  j     = length(tNames);
  if (mType %in% c("NAR", "NARX") && missing(Target)) {
    stop("Target (observed values) is required for NAR and NARX models");
  }
  if (mType == "NAR") { Input = Target; }
  if (missing(Input)) { stop("Missing Input data"); }
  Input = as.data.frame(Input);
  if (mType == "AE") { Target = Input; }
  else if (mType == "IO") {
    Target = as.data.frame(matrix(0., NROW(Input), j, dimnames=list(NULL, tNames)));
  }
  Target = as.data.frame(Target);
  if (NROW(Target) != NROW(Input)) { stop("Input and Target must have the same number of rows"); }
  K = NROW(Input);
  # Padding to forecast beyond the end of the data -------------------------
  if (lt > 0) {
    Input  = rbind(Input,  Input[rep(NA_integer_, lt),,drop=FALSE]);
    Target = rbind(Target, Target[rep(NA_integer_, lt),,drop=FALSE]);
  }
  Data  = fPatternDelayData(Input, Target, mType, d, lt);
  X     = as.matrix(Data$X);
  Index = Data$Index;
  if (NCOL(X) != i) { stop("Wrong number of Input columns: expected ", i, " after delays, got ", NCOL(X)); }
  splitFactor = c(1, 0, 0);
  # ------------------------------------------------------------------------

  # Simulating every network -----------------------------------------------
  res = lapply(ANnet, function(ens) {
    lapply(ens, function(net) {
      Y = fSimNet(net, X);
      dimnames(Y) = list(as.character(Index), tNames);
      Y
    })
  });
  return(res)
}
# ==============================================================================

# Feedforward of one network on a (delayed) input matrix, in original units ---
fSimNet = function(net, X) {
  sp = slot(net, "ModelSpecifications");
  dn = slot(net, "DataNormalisation");
  splitFactor = c(1, 0, 0);
  X  = as.matrix(X);
  Xn = if (dn$NormalisationCheck) fNorm(X, dn$NormalisationMethod, dn$InputStatistics) else X;
  Bias = fSplitDataset(array(sp$BiasFactor, dim=c(NROW(Xn), 1)), splitFactor);
  Y = fFeedforward(fSplitDataset(Xn, splitFactor), splitFactor,
                   sp$ActFunctionName, sp$ActFunctionPrmA, sp$ActFunctionPrmB,
                   slot(net, "Weights")$W, Bias)$Y$o$cal;
  if (dn$NormalisationCheck) {
    Y = fNormInv(Y, dn$NormalisationMethod, dn$TargetStatistics);
  }
  colnames(Y) = colnames(slot(net, "Database")$Target);
  return(Y)
}
# ==============================================================================
