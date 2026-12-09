################################################################################
###################### ANnet - PERMUTATION FEATURE IMPORTANCE ##################
################################################################################
# Author: Arthur Hrast Essenfelder
################################################################################

#' Permutation feature importance
#'
#' Model-agnostic importance of each input (Breiman, 2001): the loss of
#' performance when the values of an input are randomly permuted across rows,
#' which breaks its relation with the target while keeping its distribution.
#' It is computed on the stored data of each trained network, by default on
#' its test set, so it measures what the network relies on to generalise.
#'
#' With `Group = TRUE` (default) the delayed copies of a variable (e.g. `x.0`,
#' `x.1`, `x.2`, and the autoregressive lags `y.1`, `y.2` of NAR/NARX models)
#' are permuted together, giving one importance per original variable. With
#' `Group = FALSE` each delayed column is assessed separately.
#'
#' Permutation importance should be read with care when inputs are strongly
#' correlated (as successive lags of a time series usually are): permuting one
#' of them creates unrealistic input combinations, and the network can partly
#' recover the information from correlated inputs, so individual importances
#' are then underestimated. Grouping lags of the same variable reduces, but
#' does not remove, this effect.
#'
#' @param ANnet list returned by [ANnet()].
#' @param Dataset rows of the stored data to use: `"Test"` (default),
#'   `"Validation"`, `"Training"` or `"All"`.
#' @param Metric `"RMSE"` (default; importance = increase in RMSE), `"NSE"` or
#'   `"KGE"` (importance = decrease in efficiency).
#' @param n.Repeats number of random permutations per input. Default 10.
#' @param Group permute the delayed copies of each variable together.
#' @param Seed optional seed.
#' @return A data.frame with one row per ensemble member, network, output and
#'   input (`Ensemble`, `Net`, `Output`, `Feature`, `Baseline`, `Importance`
#'   mean over the repeats, `SD` over the repeats), sorted by decreasing mean
#'   importance per output.
#' @references Breiman, L. (2001). Random Forests. Machine Learning, 45, 5-32.
#'   \doi{10.1023/A:1010933404324}
#' @seealso [fPlotImportance()]
#' @examples
#' d = ANnetSyntheticData("regression", n = 300, seed = 1)
#' d$Input$noise = rnorm(300)
#' net = ANnet(d$Input, d$Target, Hidden.Layer.Neurons = 6,
#'             Max.Training.Epochs = 60, Print.Results = FALSE, Seed = 1)
#' fANnetImportance(net, Seed = 1)
#' @export
fANnetImportance = function(ANnet, Dataset = "Test", Metric = "RMSE",
                            n.Repeats = 10, Group = TRUE, Seed = NULL) {
  if (!(Dataset %in% c("Test", "Validation", "Training", "All"))) {
    stop("Dataset must be 'Test', 'Validation', 'Training' or 'All'");
  }
  if (!(Metric %in% c("RMSE", "NSE", "KGE"))) { stop("Metric must be 'RMSE', 'NSE' or 'KGE'"); }
  if (!is.null(Seed)) { set.seed(Seed); }
  fun  = switch(Metric, RMSE=fRMSE, NSE=fNSE, KGE=fKGE);
  sgn  = if (Metric == "RMSE") 1 else -1; # Positive importance = worse
  out = list();
  for (e in seq_along(ANnet)) {
    for (n in seq_along(ANnet[[e]])) {
      net = ANnet[[e]][[n]];
      db  = slot(net, "Database");
      sel = if (Dataset == "All") rep(TRUE, NROW(db$Input)) else db$Indices$Dataset == Dataset;
      if (sum(sel) < 2) { stop("The '", Dataset, "' set of ", names(ANnet)[e], "$", names(ANnet[[e]])[n], " has fewer than 2 rows"); }
      X  = as.matrix(db$Input[sel,,drop=FALSE]);
      Ot = as.matrix(db$Target[sel,,drop=FALSE]);
      base = fun(Ot, fSimNet(net, X));
      cols = colnames(X);
      grp  = if (Group && slot(net, "ModelSpecifications")$PatternDelay > 0) sub("\\.[0-9]+$", "", cols) else cols;
      for (g in unique(grp)) {
        idx = which(grp == g);
        loss = sapply(seq_len(n.Repeats), function(r) {
          Xp = X;
          Xp[, idx] = X[sample.int(NROW(X)), idx, drop=FALSE];
          sgn * (fun(Ot, fSimNet(net, Xp)) - base)
        });
        loss = matrix(loss, nrow=NCOL(Ot));
        out[[length(out)+1]] = data.frame(Ensemble=names(ANnet)[e], Net=names(ANnet[[e]])[n],
                                          Output=colnames(Ot), Feature=g, Baseline=base,
                                          Importance=rowMeans(loss),
                                          SD=apply(loss, 1, stats::sd),
                                          stringsAsFactors=FALSE);
      }
    }
  }
  res = do.call(rbind, out);
  avg = stats::ave(res$Importance, res$Output, res$Feature);
  res = res[order(res$Output, -avg, res$Ensemble, res$Net),,drop=FALSE];
  rownames(res) = NULL;
  return(res)
}
# ==============================================================================

#' Plot permutation feature importance
#'
#' Bar chart of the mean importance per input over all networks of the
#' ensemble, with the range (min to max) over the networks as error bars.
#'
#' @param Importance data.frame returned by [fANnetImportance()].
#' @return A ggplot object (one facet per output).
#' @export
fPlotImportance = function(Importance) {
  agg = stats::aggregate(Importance ~ Output + Feature, Importance,
                         function(x) c(mean=mean(x), min=min(x), max=max(x)));
  agg = data.frame(agg[,1:2], Mean=agg$Importance[,"mean"],
                   Min=agg$Importance[,"min"], Max=agg$Importance[,"max"]);
  agg$Feature = stats::reorder(agg$Feature, agg$Mean);
  ggplot(agg, aes(x=.data$Mean, y=.data$Feature)) +
    geom_col(fill="grey70", colour="black", linewidth=0.2) +
    geom_errorbar(aes(xmin=.data$Min, xmax=.data$Max), width=0.3, orientation="y") +
    facet_wrap(~Output, scales="free_x") +
    theme_bw() + theme(text=element_text(size=14)) +
    labs(x="Permutation importance (loss of performance)", y=NULL)
}
