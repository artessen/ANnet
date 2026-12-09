#' The ANnet class
#'
#' Object returned, inside a nested list, by [ANnet()]. One object holds one
#' trained network.
#'
#' @slot Database list with `Indices` (row ID and dataset label), `Input`,
#'   `Output` and `Target`, in original units and original row order.
#' @slot ModelSpecifications list with the model type, structure, activation
#'   functions and parameters, delays, lead time, split factors and bias factor.
#' @slot DataNormalisation list with the normalisation flag, method and the
#'   input and target statistics (computed on the training subset).
#' @slot Weights list with `W`, the weight matrices (one per layer, last row
#'   holds the bias weights).
#' @slot TrainingResults list with the best `epoch`, the per-epoch RMSE in
#'   normalised units (`RMSEepoch`, rows: training, validation, test) and the
#'   metrics MAE, MBE, R, R2, NSE, KGE, PBIAS, RMSE (rows: training, validation,
#'   test; columns: outputs). Metrics of an empty dataset are `NA`.
#' @export
setClass("ANnet", slots = c(Database            = "list",
                            ModelSpecifications = "list",
                            DataNormalisation   = "list",
                            Weights             = "list",
                            TrainingResults     = "list"))
