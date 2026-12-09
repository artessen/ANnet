#' Synthetic example data
#'
#' Generates small synthetic datasets for examples and tests.
#'
#' * `"regression"`: two inputs `x1`, `x2` uniform on (-2, 2) and the target
#'   `y = sin(x1) + 0.5 * x2^2 + noise`.
#' * `"timeseries"`: an exogenous AR(1) driver `x` and a response
#'   `y[t] = 0.6 * y[t-1] + 0.8 * x[t-1] - 0.3 * x[t-2] + noise`, suitable for
#'   IO models with `Pattern.Delay` and for NAR/NARX models.
#'
#' @param type `"regression"` or `"timeseries"`.
#' @param n number of rows.
#' @param noise standard deviation of the Gaussian noise.
#' @param seed optional seed.
#' @return A list with data.frames `Input` and `Target`.
#' @examples
#' str(ANnetSyntheticData("timeseries", n = 100, seed = 1))
#' @export
ANnetSyntheticData = function(type = c("regression", "timeseries"),
                              n = 500, noise = 0.05, seed = NULL) {
  type = match.arg(type);
  if (!is.null(seed)) { set.seed(seed); }
  if (type == "regression") {
    x1 = stats::runif(n, -2, 2); x2 = stats::runif(n, -2, 2);
    y  = sin(x1) + 0.5*x2^2 + stats::rnorm(n, 0, noise);
    return(list(Input=data.frame(x1=x1, x2=x2), Target=data.frame(y=y)));
  }
  x = as.numeric(stats::arima.sim(list(ar=0.7), n));
  y = numeric(n);
  for (t in 3:n) { y[t] = 0.6*y[t-1] + 0.8*x[t-1] - 0.3*x[t-2] + stats::rnorm(1, 0, noise); }
  return(list(Input=data.frame(x=x), Target=data.frame(y=y)));
}
