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
#'
#' @param O observed values (vector or matrix).
#' @param X simulated values, same dimensions as `O`.
#' @return A numeric vector with one value per column.
#' @name efficiency
#' @examples
#' o = c(1, 2, 3, 4); s = c(1.1, 1.9, 3.2, 3.9)
#' fNSE(o, s); fRMSE(o, s); fPBIAS(o, s)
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
