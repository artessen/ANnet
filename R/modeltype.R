################################################################################
########### ANnet - SPECIFIC FUNCTIONS DEPENDING ON ANnet Model.Type ###########
################################################################################
# fPatternDelayData --> builds the (delayed) input matrix and the target matrix
# X  --> Original input data;  Ot --> Original target data
# d  --> Pattern delay (number of past steps)
# lt --> Lead time (number of steps ahead to predict)
#
# For a forecast issued at time t the target is Ot[t+lt]. Inputs are
#   IO   : X[t], X[t-1], ..., X[t-d]
#   NAR  : the d most recent target values known at time t, i.e.
#          Ot[t-1], ..., Ot[t-d]  if lt = 0, and Ot[t], ..., Ot[t-d+1] if lt >= 1
#   NARX : IO inputs followed by NAR inputs
# Author: Arthur Hrast Essenfelder
################################################################################

fPatternDelayData = function(X, Ot, Model.Type = "IO", d = 0, lt = 0) {
  X  = as.data.frame(X);
  Ot = as.data.frame(Ot);
  K  = NROW(Ot);
  if (Model.Type == "AE") { d = 0; }
  tau = seq(d+1, K-lt);
  if (K-lt < d+1) { stop("Not enough rows for Pattern.Delay = ", d, " and Lead.Time = ", lt); }
  s = min(lt, 1);
  # Exogenous (delayed) inputs ---------------------------------------------
  lagX = function() {
    cols = list(); name = NULL;
    for (ii in seq_len(NCOL(X))) {
      for (dd in 0:d) {
        cols[[length(cols)+1]] = X[tau-dd, ii];
        name = c(name, paste(names(X)[ii], ".", dd, sep=""));
      }
    }
    M = do.call(cbind, cols); colnames(M) = name; M
  }
  # Autoregressive inputs --------------------------------------------------
  lagOt = function() {
    cols = list(); name = NULL;
    for (jj in seq_len(NCOL(Ot))) {
      for (dd in 1:d) {
        cols[[length(cols)+1]] = Ot[tau+s-dd, jj];
        name = c(name, paste(names(Ot)[jj], ".", dd, sep=""));
      }
    }
    M = do.call(cbind, cols); colnames(M) = name; M
  }
  if (d > 0 && Model.Type == "IO")        { Xtmp = lagX(); }
  else if (d > 0 && Model.Type == "NAR")  { Xtmp = lagOt(); }
  else if (d > 0 && Model.Type == "NARX") { Xtmp = cbind(lagX(), lagOt()); }
  else { Xtmp = X[tau,,drop=FALSE]; }
  return(list(X=as.data.frame(Xtmp), Ot=Ot[tau+lt,,drop=FALSE], Index=tau+lt))
}
# ==============================================================================
