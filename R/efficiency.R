################################################################################
###################### ANnet - EFFICIENCY CRITERIA FUNCTIONS ###################
################################################################################
# Author: Arthur Hrast Essenfelder
################################################################################

#' Efficiency criteria
#'
#' Column-wise goodness-of-fit metrics between observed values `O` and
#' simulated values `X`. Each returns one value per column. Metrics of an
#' empty input (zero rows) are `NA`.
#'
#' * `fR`: Pearson correlation coefficient.
#' * `fR2`: squared Pearson correlation (not `1 - SSE/SST`, which is `fNSE`).
#' * `fMAE`: mean absolute error.
#' * `fMBE`: mean bias error, `mean(O - X)` (positive means underestimation).
#' * `fMSE`, `fRMSE`: mean squared error and its square root.
#' * `fNSE`: Nash-Sutcliffe efficiency.
#' * `fPBIAS`: percent bias, `100 * sum(O - X) / sum(O)` (positive means
#'   underestimation).
#' * `fKGE`: Kling-Gupta efficiency (Gupta et al., 2009),
#'   `1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)` with `r` the Pearson
#'   correlation, `alpha = sd(X)/sd(O)` and `beta = mean(X)/mean(O)`. Ranges
#'   from -Inf to 1. `beta` is undefined for observations with zero mean.
#'
#' @references Gupta, H. V., Kling, H., Yilmaz, K. K., Martinez, G. F. (2009).
#'   Decomposition of the mean squared error and NSE performance criteria:
#'   Implications for improving hydrological modelling. Journal of Hydrology,
#'   377, 80-91. \doi{10.1016/j.jhydrol.2009.08.003}
#'
#' @param O observed values (vector or matrix).
#' @param X simulated values, same dimensions as `O`.
#' @return A numeric vector with one value per column.
#' @name efficiency
#' @examples
#' o = c(1, 2, 3, 4); s = c(1.1, 1.9, 3.2, 3.9)
#' fNSE(o, s); fKGE(o, s); fRMSE(o, s); fPBIAS(o, s)
NULL

fEmpty = function(O, v) { if (NROW(O) == 0) { v[] = NA_real_ }; v[is.nan(v)] = NA_real_; v }
fCentre = function(M) { t(t(M) - colMeans(M)) }

#' @rdname efficiency
#' @export
fR = function(O, X) {
  O = as.matrix(O); X = as.matrix(X);
  r = colSums(fCentre(O)*fCentre(X)) /
    sqrt(colSums(fCentre(O)^2)*colSums(fCentre(X)^2));
  return(fEmpty(O, r))
}
#' @rdname efficiency
#' @export
fR2 = function(O, X) { fR(O, X)^2 }
#' @rdname efficiency
#' @export
fMAE = function(O, X) {
  O = as.matrix(O); X = as.matrix(X);
  return(fEmpty(O, colSums(abs(O-X))/nrow(O)))
}
#' @rdname efficiency
#' @export
fMBE = function(O, X) {
  O = as.matrix(O); X = as.matrix(X);
  return(fEmpty(O, colSums(O-X)/nrow(O)))
}
#' @rdname efficiency
#' @export
fMSE = function(O, X) {
  O = as.matrix(O); X = as.matrix(X);
  return(fEmpty(O, colSums((O-X)^2)/nrow(O)))
}
#' @rdname efficiency
#' @export
fRMSE = function(O, X) { sqrt(fMSE(O, X)) }
#' @rdname efficiency
#' @export
fNSE = function(O, X) {
  O = as.matrix(O); X = as.matrix(X);
  return(fEmpty(O, 1 - colSums((O-X)^2)/colSums(fCentre(O)^2)))
}
#' @rdname efficiency
#' @export
fPBIAS = function(O, X) {
  O = as.matrix(O); X = as.matrix(X);
  return(fEmpty(O, colSums((O-X)*100)/colSums(O)))
}
#' @rdname efficiency
#' @export
fKGE = function(O, X) {
  O = as.matrix(O); X = as.matrix(X);
  if (NROW(O) < 2) { return(rep(NA_real_, NCOL(O))) }
  r     = fR(O, X);
  alpha = apply(X, 2, stats::sd) / apply(O, 2, stats::sd);
  beta  = colMeans(X) / colMeans(O);
  return(fEmpty(O, 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)))
}
