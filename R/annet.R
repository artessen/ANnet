################################################################################
################## ANnet - ARTIFICIAL NEURAL NETWORKS PROGRAM ##################
################################################################################
# Main function: checks the arguments and calls ANnetTraining for every
# ensemble member, cross-validation run and training attempt.
# Author: Arthur Hrast Essenfelder
################################################################################

#' Train a multilayer perceptron neural network
#'
#' Trains feed-forward MLP networks by back-propagation. For every ensemble
#' member and every cross-validation run, `Max.Training.Attempts` networks are
#' trained from different random initial weights and the one with the lowest
#' validation RMSE is kept. Training stops early after 6 consecutive epochs
#' without improvement of the validation RMSE.
#'
#' @param Input data.frame (or matrix) of inputs, one row per pattern. Not used
#'   for `"NAR"` models.
#' @param Target data.frame (or matrix) of targets, same number of rows as
#'   `Input`. Not used for `"AE"` models.
#' @param Model.Type `"IO"` (input-output, default), `"NAR"` (non-linear
#'   autoregressive), `"NARX"` (NAR with exogenous inputs) or `"AE"`
#'   (autoencoder, target = input).
#' @param Model.Type.Variant `"Open-Loop"` (default). `"Close-Loop"` training is
#'   not implemented and falls back to open loop with a warning.
#' @param Pattern.Delay number of past steps used as inputs (required > 0 for
#'   NAR and NARX). Default 0.
#' @param Lead.Time number of steps ahead to predict. Default 0.
#' @param Data.Normalisation logical, normalise inputs and targets (default
#'   `TRUE`). Statistics are computed on the training subset.
#' @param Normalisation.Method `"Feature scaling [0:1]"` (default),
#'   `"Feature scaling [-1:1]"` or `"Standard Score"`.
#' @param Hidden.Layers number of hidden layers. Defaults to
#'   `length(Hidden.Layer.Neurons)` if that is given, otherwise 1 (5 for AE).
#' @param Hidden.Layer.Neurons integer vector of neurons per hidden layer.
#'   Default: two thirds of the sum of the neurons in the previous layer and
#'   the output layer.
#' @param ActFun.Names activation function per layer (hidden layers, then
#'   output): `"linear"`, `"logsig"`, `"ReLU"`, `"Swish"`, `"tanh"`, and the
#'   approximations `"Heaviside"` (steep logsig) and `"signum"` (steep tanh).
#'   Default: Swish in hidden layers, linear output.
#' @param ActFun.Parameter.a,ActFun.Parameter.b activation function parameters
#'   per layer. `tanh` is `a*tanh(b*x)` (defaults 1.7159, 0.6667), `logsig` is
#'   `1/(1+exp(-a*x))`, `Swish` is `x/(1+exp(-a*x))`.
#' @param Training.Function `"Adaptive"` (default: Levenberg-Marquardt, falling
#'   back to Steepest-Descent when the damping factor exceeds 1000),
#'   `"Levenberg-Marquardt"` or `"Steepest-Descent"`.
#' @param Training.Mode `"Batch"` (default). `"Online"` is not implemented.
#' @param Dataset.Split.Factor fractions of training, validation and test
#'   data, summing to 1. Default `c(0.70, 0.15, 0.15)`.
#' @param Bias.Factor value of the bias input, between -1 and 1. Default 1.
#' @param Weight.Decay regularisation ratio `g` in `[0, 1)`. Training minimises
#'   `(1 - g) * mean(e^2) + g * mean(w^2)` over the training set, with `e` the
#'   errors (normalised units) and `w` all weights including biases. Default 0
#'   (no regularisation). Values around 0.01 to 0.1 shrink the weights and
#'   reduce over-fitting on small datasets.
#' @param Cross.Validation `"NA"` (default: one sequential split, first rows
#'   for training, as appropriate for time series), `"k-random"` (k random
#'   splits), `"k-fold"` (k rotations of the sequence by n/k rows) or
#'   `"leave-k-out"` (n rotations by one row, validation size k).
#' @param k.Cross.Validation k for the cross-validation. Default 10 (1 for
#'   `"NA"`).
#' @param Max.Training.Attempts training attempts per run. Default 1.
#' @param Max.Training.Epochs maximum epochs per attempt. Default 256.
#' @param Ensemble.Objects number of ensemble members. Default 1.
#' @param Autoencode.Input,Preload.ANnetAE.Object reserved for input
#'   dimensionality reduction by an autoencoder (not implemented).
#' @param Print.Results print the efficiency criteria (default `TRUE`).
#' @param Plot.Results draw the result plots (default `FALSE`).
#' @param Save.Results save `net.RData` and the plots as PNG in the working
#'   directory (default `FALSE`).
#' @param Parallel.Processing train attempts in parallel with a PSOCK cluster
#'   (requires the package to be installed). Default `FALSE`.
#' @param Number.Cores number of cores. Default: all detected cores.
#' @param Seed optional integer seed for reproducible results (also seeds the
#'   parallel workers).
#'
#' @return A named list of ensemble members (`ens1`, `ens2`, ...), each a
#'   named list of [ANnet-class] objects, one per cross-validation run
#'   (`net1`, `net2`, ...).
#' @seealso [fANnetSim()] to simulate with a trained model.
#' @examples
#' d = ANnetSyntheticData("regression", n = 200, seed = 1)
#' net = ANnet(Input = d$Input, Target = d$Target,
#'             Hidden.Layer.Neurons = 6, ActFun.Names = c("tanh", "linear"),
#'             Max.Training.Attempts = 2, Max.Training.Epochs = 50,
#'             Print.Results = FALSE, Seed = 1)
#' net$ens1$net1@TrainingResults$NSE
#' @export
ANnet = function(Input, Target,
                 Model.Type = "IO",
                 Model.Type.Variant = "Open-Loop",
                 Pattern.Delay = 0L,
                 Lead.Time = 0L,
                 Data.Normalisation = TRUE,
                 Normalisation.Method = "Feature scaling [0:1]",
                 Hidden.Layers = NULL,
                 Hidden.Layer.Neurons = NULL,
                 ActFun.Names = NULL,
                 ActFun.Parameter.a = NULL,
                 ActFun.Parameter.b = NULL,
                 Training.Function = "Adaptive",
                 Training.Mode = "Batch",
                 Dataset.Split.Factor = c(0.70, 0.15, 0.15),
                 Bias.Factor = 1.0,
                 Weight.Decay = 0,
                 Cross.Validation = "NA",
                 k.Cross.Validation = NULL,
                 Max.Training.Attempts = 1L,
                 Max.Training.Epochs = 256L,
                 Ensemble.Objects = 1L,
                 Autoencode.Input = FALSE,
                 Preload.ANnetAE.Object = NULL,
                 Print.Results = TRUE,
                 Plot.Results = FALSE,
                 Save.Results = FALSE,
                 Parallel.Processing = FALSE,
                 Number.Cores = NULL,
                 Seed = NULL) {

  # Model type and data ----------------------------------------------------
  if (!(Model.Type %in% c("AE", "IO", "NAR", "NARX"))) {
    stop("Model.Type must be one of 'AE', 'IO', 'NAR', 'NARX'");
  }
  if (Model.Type == "AE") {
    if (missing(Input)) { stop("Missing Input data"); }
    Target = Input;
    if (Pattern.Delay > 0 || Lead.Time > 0) {
      warning("Pattern.Delay and Lead.Time are ignored for AE models");
    }
    Pattern.Delay = 0L; Lead.Time = 0L;
  } else if (Model.Type %in% c("IO", "NARX")) {
    if (missing(Input))  { stop("Missing Input data"); }
    if (missing(Target)) { stop("Missing Target data"); }
  } else if (Model.Type == "NAR") {
    if (missing(Target)) { stop("Missing Target data"); }
    Input = Target;
  }
  Input  = as.data.frame(Input);
  Target = as.data.frame(Target);
  if (NROW(Input) != NROW(Target)) {
    stop("Input and Target must have the same number of rows");
  }
  if (any(!sapply(Input, is.numeric)) || any(!sapply(Target, is.numeric))) {
    stop("Input and Target must be numeric");
  }
  if (anyNA(Input) || anyNA(Target)) {
    stop("Input and Target must not contain missing values");
  }
  Pattern.Delay = as.integer(Pattern.Delay);
  Lead.Time     = as.integer(Lead.Time);
  if (Pattern.Delay < 0 || Lead.Time < 0) {
    stop("Pattern.Delay and Lead.Time must be >= 0");
  }
  if (Model.Type %in% c("NAR", "NARX") && Pattern.Delay <= 0) {
    stop("Pattern.Delay must be a positive integer for NAR and NARX models");
  }
  if (Model.Type.Variant == "Close-Loop") {
    warning("Close-Loop training is not implemented; training in Open-Loop");
    Model.Type.Variant = "Open-Loop";
  } else if (Model.Type.Variant != "Open-Loop") {
    stop("Model.Type.Variant must be 'Open-Loop' or 'Close-Loop'");
  }
  if (isTRUE(Autoencode.Input) || !is.null(Preload.ANnetAE.Object)) {
    stop("Autoencode.Input and Preload.ANnetAE.Object are not implemented");
  }
  if (Training.Mode != "Batch") {
    stop("Only Training.Mode = 'Batch' is implemented");
  }
  Data   = fPatternDelayData(Input, Target, Model.Type, Pattern.Delay, Lead.Time);
  Input  = Data$X;
  Target = Data$Ot;
  rm(Data);

  # Model structure --------------------------------------------------------
  if (is.null(Hidden.Layers)) {
    if (!is.null(Hidden.Layer.Neurons)) { Hidden.Layers = length(Hidden.Layer.Neurons); }
    else if (Model.Type == "AE")        { Hidden.Layers = 5L; }
    else                                { Hidden.Layers = 1L; }
  }
  Hidden.Layers = as.integer(Hidden.Layers);
  if (Hidden.Layers <= 0) { stop("Hidden.Layers must be a positive integer"); }
  if (is.null(Hidden.Layer.Neurons)) {
    i = NCOL(Input);
    j = NCOL(Target);
    nh = if (Model.Type == "AE") round(Hidden.Layers/2)+1 else Hidden.Layers;
    h = rep(0, nh);
    for (x in seq_len(nh)) {
      if (Model.Type == "AE") {
        h[x] = if (x==1) round(2/3*i) else round(1/2*h[x-1]);
      } else {
        h[x] = if (x==1) round(2/3*(i+j)) else round(2/3*(h[x-1]+j));
      }
    }
    if (Model.Type == "AE") { h = c(h, rev(h[-length(h)])); }
    Hidden.Layer.Neurons = pmax(h, 1);
  }
  Hidden.Layer.Neurons = as.integer(Hidden.Layer.Neurons);
  if (length(Hidden.Layer.Neurons) != Hidden.Layers) {
    stop("Hidden.Layer.Neurons must have length Hidden.Layers");
  }
  if (any(Hidden.Layer.Neurons <= 0)) {
    stop("Hidden.Layer.Neurons must be positive integers");
  }

  # Activation functions ---------------------------------------------------
  nL = Hidden.Layers + 1;
  if (is.null(ActFun.Names)) {
    ActFun.Names = c(rep("Swish", Hidden.Layers), "linear");
    if (Model.Type == "AE") {
      ActFun.Names[which.min(Hidden.Layer.Neurons)] = "linear";
    }
  }
  if (length(ActFun.Names) != nL) {
    stop("ActFun.Names must have length Hidden.Layers + 1");
  }
  okAct = c("signum", "Heaviside", "linear", "logsig", "ReLU", "Swish", "tanh");
  if (!all(ActFun.Names %in% okAct)) {
    stop("ActFun.Names must be among: ", paste(okAct, collapse=", "));
  }
  defA = c(signum=1.7159, Heaviside=1, linear=1, logsig=1, ReLU=1, Swish=1, tanh=1.7159);
  defB = c(signum=0.6667, Heaviside=1, linear=1, logsig=1, ReLU=1, Swish=1, tanh=0.6667);
  if (is.null(ActFun.Parameter.a)) { ActFun.Parameter.a = unname(defA[ActFun.Names]); }
  if (is.null(ActFun.Parameter.b)) { ActFun.Parameter.b = unname(defB[ActFun.Names]); }
  if (length(ActFun.Parameter.a) != nL || length(ActFun.Parameter.b) != nL) {
    stop("ActFun.Parameter.a and ActFun.Parameter.b must have length Hidden.Layers + 1");
  }
  ActFun.Parameter.a = as.numeric(ActFun.Parameter.a);
  ActFun.Parameter.b = as.numeric(ActFun.Parameter.b);
  # Continuous approximations of step functions (derivatives are needed)
  for (x in seq_len(nL)) {
    if (ActFun.Names[x] == "Heaviside") {
      message("Using a steep logsig as an approximated Heaviside function");
      ActFun.Parameter.a[x] = 2.5;
      ActFun.Names[x] = "logsig";
    }
    if (ActFun.Names[x] == "signum") {
      message("Using a steep tanh as an approximated signum function");
      ActFun.Parameter.b[x] = 2.6667;
      ActFun.Names[x] = "tanh";
    }
  }

  # Training settings ------------------------------------------------------
  if (!(Data.Normalisation %in% c(TRUE, FALSE))) { stop("Data.Normalisation must be TRUE or FALSE"); }
  if (!(Normalisation.Method %in% c("Feature scaling [0:1]", "Feature scaling [-1:1]", "Standard Score"))) {
    stop("Normalisation.Method must be 'Feature scaling [0:1]', 'Feature scaling [-1:1]' or 'Standard Score'");
  }
  if (!(Training.Function %in% c("Adaptive", "Levenberg-Marquardt", "Steepest-Descent"))) {
    stop("Training.Function must be 'Adaptive', 'Levenberg-Marquardt' or 'Steepest-Descent'");
  }
  Dataset.Split.Factor = as.numeric(Dataset.Split.Factor);
  if (length(Dataset.Split.Factor) != 3 || any(Dataset.Split.Factor < 0) ||
      abs(sum(Dataset.Split.Factor) - 1) > 1e-8) {
    stop("Dataset.Split.Factor must be c(train, validation, test), each >= 0, summing to 1");
  }
  if (Bias.Factor < -1 || Bias.Factor > 1) { stop("Bias.Factor must be between -1 and 1"); }
  if (!is.numeric(Weight.Decay) || length(Weight.Decay) != 1 || Weight.Decay < 0 || Weight.Decay >= 1) {
    stop("Weight.Decay must be a number in [0, 1)");
  }
  if (!(Cross.Validation %in% c("NA", "k-random", "k-fold", "leave-k-out"))) {
    stop("Cross.Validation must be 'NA', 'k-random', 'k-fold' or 'leave-k-out'");
  }
  if (is.null(k.Cross.Validation)) { k.Cross.Validation = if (Cross.Validation == "NA") 1L else 10L; }
  k.Cross.Validation = as.integer(k.Cross.Validation);
  if (k.Cross.Validation < 1) { stop("k.Cross.Validation must be a positive integer"); }
  if (Cross.Validation == "NA" && k.Cross.Validation > 1) {
    warning("k.Cross.Validation is ignored when Cross.Validation = 'NA'");
    k.Cross.Validation = 1L;
  }
  if (Cross.Validation == "leave-k-out") {
    Dataset.Split.Factor[2] = k.Cross.Validation/NROW(Input);
    Dataset.Split.Factor[1] = 1 - Dataset.Split.Factor[2] - Dataset.Split.Factor[3];
  }
  if (fSplitSizes(NROW(Input), Dataset.Split.Factor)[1] < 1) {
    stop("The training set is empty: check Dataset.Split.Factor");
  }
  Max.Training.Attempts = as.integer(Max.Training.Attempts);
  Max.Training.Epochs   = as.integer(Max.Training.Epochs);
  Ensemble.Objects      = as.integer(Ensemble.Objects);
  if (Max.Training.Attempts < 1 || Max.Training.Epochs < 1 || Ensemble.Objects < 1) {
    stop("Max.Training.Attempts, Max.Training.Epochs and Ensemble.Objects must be positive integers");
  }
  if (!is.null(Seed)) { set.seed(Seed); }

  # Parallel processing ----------------------------------------------------
  useCluster = FALSE;
  if (Parallel.Processing) {
    nDet = parallel::detectCores();
    if (is.null(Number.Cores)) { Number.Cores = nDet; }
    Number.Cores = max(1L, min(as.integer(Number.Cores), Max.Training.Attempts, nDet, na.rm=TRUE));
    if (Number.Cores > 1) {
      cl = parallel::makePSOCKcluster(Number.Cores);
      on.exit(parallel::stopCluster(cl), add = TRUE);
      libs = normalizePath(.libPaths(), mustWork = FALSE);
      do.call(parallel::clusterEvalQ, list(cl, bquote(.libPaths(.(libs)))));
      okWorkers = unlist(parallel::clusterEvalQ(cl, requireNamespace("ANnet", quietly = TRUE)));
      if (!all(okWorkers)) {
        stop("Parallel.Processing requires ANnet to be installed (it cannot be loaded on the workers)");
      }
      if (!is.null(Seed)) { parallel::clusterSetRNGStream(cl, Seed); }
      useCluster = TRUE;
      if (Print.Results) { message("ANnet will use ", Number.Cores, " cores"); }
    }
  }

  # Training ---------------------------------------------------------------
  nRuns = if (Cross.Validation == "leave-k-out") NROW(Input) else k.Cross.Validation;
  if (Print.Results) {
    cat("\nTraining progress: \n");
    progressBar = txtProgressBar(0, Ensemble.Objects * nRuns * Max.Training.Attempts, style=3);
  }
  progressCount = 0;
  trainOne = function(attempt, id) {
    ANnetTraining(attempt, id, Input, Target,
                  Model.Type, Model.Type.Variant,
                  Pattern.Delay, Lead.Time,
                  Data.Normalisation, Normalisation.Method,
                  Hidden.Layer.Neurons,
                  ActFun.Names, ActFun.Parameter.a, ActFun.Parameter.b,
                  Training.Function, Training.Mode,
                  Dataset.Split.Factor, Cross.Validation,
                  Bias.Factor, Max.Training.Epochs, Weight.Decay)
  }
  ANnetList = vector("list", Ensemble.Objects);
  names(ANnetList) = paste("ens", seq_len(Ensemble.Objects), sep="");
  for (iENS in seq_len(Ensemble.Objects)) {
    idCV = fCrossValidation(NROW(Input), Dataset.Split.Factor,
                            Cross.Validation, k.Cross.Validation);
    ANnetKcross = vector("list", length(idCV));
    names(ANnetKcross) = paste("net", seq_along(idCV), sep="");
    for (k in seq_along(idCV)) {
      if (useCluster) {
        netcl = parallel::parLapply(cl, seq_len(Max.Training.Attempts), ANnetTraining,
                                    idCV[[k]], Input, Target,
                                    Model.Type, Model.Type.Variant,
                                    Pattern.Delay, Lead.Time,
                                    Data.Normalisation, Normalisation.Method,
                                    Hidden.Layer.Neurons,
                                    ActFun.Names, ActFun.Parameter.a, ActFun.Parameter.b,
                                    Training.Function, Training.Mode,
                                    Dataset.Split.Factor, Cross.Validation,
                                    Bias.Factor, Max.Training.Epochs, Weight.Decay);
        progressCount = progressCount + Max.Training.Attempts;
        if (Print.Results) { setTxtProgressBar(progressBar, progressCount); }
      } else {
        netcl = vector("list", Max.Training.Attempts);
        for (iTrnAttmpt in seq_len(Max.Training.Attempts)) {
          netcl[[iTrnAttmpt]] = trainOne(iTrnAttmpt, idCV[[k]]);
          progressCount = progressCount + 1;
          if (Print.Results) { setTxtProgressBar(progressBar, progressCount); }
        }
      }
      ANnetKcross[[k]] = fGetBestANnet(netcl);
    }
    ANnetList[[iENS]] = ANnetKcross;
  }
  if (Print.Results) { close(progressBar); cat("\n"); }

  # Results ----------------------------------------------------------------
  if (Save.Results)  { save(ANnetList, file='net.RData'); }
  if (Print.Results) { fWriteResults(ANnetList); }
  if (Plot.Results)  {
    fPlotScatter(ANnetList, Save.Results);
    fPlotErrorHistogram(ANnetList, Save.Results);
    fPlotPattern(ANnetList, Save.Results);
    fPlotRMSE(ANnetList, Save.Results);
  }
  return(ANnetList)
}
# ==============================================================================
