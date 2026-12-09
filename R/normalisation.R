################################################################################
######################## ANnet - NORMALISATION FUNCTIONS #######################
################################################################################
# fNorm()    --> normalised values of a matrix, by column
# fNormInv() --> inverse of fNorm()
# fColStats  --> max, min, mean and standard deviation by column
# Methods: "Feature scaling [0:1]", "Feature scaling [-1:1]", "Standard Score"
# Author: Arthur Hrast Essenfelder
################################################################################

# Column statistics ------------------------------------------------------------
colMax = function(X) { apply(as.matrix(X), 2, max, na.rm = TRUE) }
colMin = function(X) { apply(as.matrix(X), 2, min, na.rm = TRUE) }
colStdevs = function(X) { apply(as.matrix(X), 2, stats::sd, na.rm = TRUE) }
fColStats = function(X) {
  list(max=colMax(X), min=colMin(X), mean=colMeans(as.matrix(X)),
       stDev=colStdevs(X))
}
#-------------------------------------------------------------------------------

# Denominators, guarded against constant columns -------------------------------
fNormScale = function(Norm.Method, Data.Statistics) {
  if (Norm.Method == "Standard Score") { s = Data.Statistics$stDev; }
  else { s = Data.Statistics$max - Data.Statistics$min; }
  s[!is.finite(s) | s == 0.] = 1.;
  return(s)
}
#-------------------------------------------------------------------------------

# Normalisation Function -------------------------------------------------------
fNorm = function(X, Norm.Method, Data.Statistics) {
  X = as.matrix(X);
  m = NROW(X);
  n = NCOL(X);
  S    = matrix(fNormScale(Norm.Method, Data.Statistics), m, n, byrow=TRUE);
  Xmin = matrix(Data.Statistics$min,  m, n, byrow=TRUE);
  Xmean= matrix(Data.Statistics$mean, m, n, byrow=TRUE);
  if        (Norm.Method == "Feature scaling [0:1]")  { Xnorm = (X - Xmin) / S; }
  else if   (Norm.Method == "Feature scaling [-1:1]") { Xnorm = 2. * ((X - Xmin) / S) - 1.; }
  else if   (Norm.Method == "Standard Score")         { Xnorm = (X - Xmean) / S; }
  else { stop("Unknown normalisation method '", Norm.Method, "'"); }
  return(as.matrix(Xnorm))
}
#-------------------------------------------------------------------------------

# Normalisation Function - Inverse ---------------------------------------------
fNormInv = function(X, Norm.Method, Data.Statistics) {
  X = as.matrix(X);
  m = NROW(X);
  n = NCOL(X);
  S    = matrix(fNormScale(Norm.Method, Data.Statistics), m, n, byrow=TRUE);
  Xmin = matrix(Data.Statistics$min,  m, n, byrow=TRUE);
  Xmean= matrix(Data.Statistics$mean, m, n, byrow=TRUE);
  if        (Norm.Method == "Feature scaling [0:1]")  { Xnorm = X * S + Xmin; }
  else if   (Norm.Method == "Feature scaling [-1:1]") { Xnorm = ((X + 1.) * S) / 2. + Xmin; }
  else if   (Norm.Method == "Standard Score")         { Xnorm = X * S + Xmean; }
  else { stop("Unknown normalisation method '", Norm.Method, "'"); }
  return(as.matrix(Xnorm))
}
#-------------------------------------------------------------------------------
