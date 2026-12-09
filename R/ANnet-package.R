#' ANnet: Multilayer Perceptron Neural Networks
#'
#' Feed-forward MLP neural networks written from scratch in base R, trained by
#' back-propagation with the Levenberg-Marquardt or Steepest-Descent
#' algorithms. The main entry points are [ANnet()] for training and
#' [fANnetSim()] for simulation with a trained model.
#'
#' @keywords internal
#' @importFrom stats sd lm coef
#' @importFrom utils txtProgressBar setTxtProgressBar
#' @importFrom grDevices png dev.off
#' @importFrom methods new slot setClass
#' @import ggplot2
"_PACKAGE"
