################################################################################
##################### ANnet - RESULTS AND PLOT FUNCTIONS #######################
################################################################################
# Every function works on the list returned by ANnet(). Within an ensemble
# member, results are summarised over its cross-validation networks (mean,
# min and max of the outputs).
# Author: Arthur Hrast Essenfelder
################################################################################

fDatasets = c("Training", "Validation", "Test");

# Long data.frame of targets and summarised outputs for output neuron m --------
fPlotData = function(net, m) {
  Ot = sapply(net, function(x) slot(x, "Database")$Target[,m]);
  O  = sapply(net, function(x) slot(x, "Database")$Output[,m]);
  Ot = matrix(Ot, ncol=length(net)); O = matrix(O, ncol=length(net));
  data.frame(Index   = seq_len(NROW(O)),
             Dataset = slot(net[[1]], "Database")$Indices$Dataset,
             Target  = rowMeans(Ot),
             MinOut  = apply(O, 1, min),
             MeanOut = rowMeans(O),
             MaxOut  = apply(O, 1, max))
}

# One panel per dataset plus "Overall" ------------------------------------------
fPanels = function(df, panel) {
  sets = c(intersect(fDatasets, unique(df$Dataset)), "Overall");
  lapply(sets, function(s) {
    sub = if (s == "Overall") df else df[df$Dataset == s,,drop=FALSE];
    panel(sub) + labs(title=s) + theme_bw() +
      theme(text=element_text(size=14))
  })
}

fDraw = function(Plst, Save.To.File, Pname, Plot.Width, Plot.Height) {
  if (Save.To.File) { png(Pname, width=Plot.Width, height=Plot.Height); }
  do.call(gridExtra::grid.arrange, c(Plst, ncol=2));
  if (Save.To.File) { dev.off(); }
  invisible(NULL)
}

#' Print and plot ANnet results
#'
#' `fWriteResults` prints the efficiency criteria, averaged over the
#' cross-validation networks of each ensemble member. The plot functions draw,
#' for each ensemble member and output, a 2x2 panel (training, validation,
#' test, overall): `fPlotScatter` simulated against observed values,
#' `fPlotPattern` the series of observed and simulated values,
#' `fPlotErrorHistogram` the histogram of simulated minus observed values,
#' and `fPlotRMSE` the evolution of the normalised RMSE over the training
#' epochs (mean as a line, range over the cross-validation networks as a
#' band; each network stops at its own best epoch).
#'
#' @param ANnet list returned by [ANnet()].
#' @param Save.To.File if `TRUE`, writes PNG files to the working directory.
#' @param Plot.Name file name prefix.
#' @param Plot.Width,Plot.Height PNG size in pixels.
#' @param Log.Scale `fPlotRMSE` only: logarithmic RMSE axis (default `TRUE`).
#' @return `NULL`, invisibly.
#' @name ANnetResults
NULL

#' @rdname ANnetResults
#' @export
fWriteResults = function(ANnet) {
  for (nNet in seq_along(ANnet)) {
    net = ANnet[[nNet]];
    message("RESULTS FOR ANnet ENSEMBLE ", nNet);
    tr  = lapply(net, slot, "TrainingResults");
    tNames = colnames(slot(net[[1]], "Database")$Target);
    avg = function(metric, s, m) mean(sapply(tr, function(x) x[[metric]][s,m]));
    for (m in seq_along(tNames)) {
      message("--------------------------------------------");
      message("Results for output neuron ", m, " - ", tNames[m]);
      for (s in 1:3) {
        if (is.na(avg("RMSE", s, m))) { next; }
        message("  ", toupper(fDatasets[s]), ":");
        for (metric in intersect(c("R", "R2", "NSE", "KGE", "PBIAS", "RMSE"), names(tr[[1]]))) {
          message(sprintf("    %-11s %s", paste0(metric, ":"), sprintf("% .3f", avg(metric, s, m))));
        }
      }
    }
    message("--------------------------------------------");
  }
  invisible(NULL)
}

#' @rdname ANnetResults
#' @export
fPlotScatter = function(ANnet, Save.To.File = FALSE, Plot.Name = 'Plots-ANnet-Scatter',
                        Plot.Width = 800, Plot.Height = 600) {
  for (nNet in seq_along(ANnet)) {
    net = ANnet[[nNet]];
    for (m in seq_len(NCOL(slot(net[[1]], "Database")$Target))) {
      Plst = fPanels(fPlotData(net, m), function(df) {
        ggplot(df, aes(x=.data$Target)) +
          geom_point(aes(y=.data$MeanOut), size=1.2) +
          geom_smooth(aes(y=.data$MeanOut), method="lm", formula=y~x, se=FALSE,
                      linewidth=0.4, colour="black", linetype="dashed") +
          geom_abline(slope=1, intercept=0, linewidth=0.6, colour="firebrick") +
          labs(x="Observed", y="Simulated")
      });
      fDraw(Plst, Save.To.File, paste0(Plot.Name,'-Ensemble-',nNet,'-Output-',m,'.png'),
            Plot.Width, Plot.Height);
    }
  }
  invisible(NULL)
}

#' @rdname ANnetResults
#' @export
fPlotPattern = function(ANnet, Save.To.File = FALSE, Plot.Name = 'Plots-ANnet-Pattern',
                        Plot.Width = 800, Plot.Height = 600) {
  for (nNet in seq_along(ANnet)) {
    net = ANnet[[nNet]];
    for (m in seq_len(NCOL(slot(net[[1]], "Database")$Target))) {
      Plst = fPanels(fPlotData(net, m), function(df) {
        ggplot(df, aes(x=.data$Index)) +
          geom_ribbon(aes(ymin=.data$MinOut, ymax=.data$MaxOut), fill="grey75", alpha=0.5) +
          geom_line(aes(y=.data$MeanOut), colour="black", linewidth=0.4, linetype="dashed") +
          geom_point(aes(y=.data$Target), colour="firebrick", size=1) +
          labs(x="Pattern", y="Target value")
      });
      fDraw(Plst, Save.To.File, paste0(Plot.Name,'-Ensemble-',nNet,'-Output-',m,'.png'),
            Plot.Width, Plot.Height);
    }
  }
  invisible(NULL)
}

#' @rdname ANnetResults
#' @export
fPlotErrorHistogram = function(ANnet, Save.To.File = FALSE, Plot.Name = 'Plots-ANnet-ErrorHistogram',
                               Plot.Width = 800, Plot.Height = 600) {
  for (nNet in seq_along(ANnet)) {
    net = ANnet[[nNet]];
    for (m in seq_len(NCOL(slot(net[[1]], "Database")$Target))) {
      Plst = fPanels(fPlotData(net, m), function(df) {
        ggplot(df, aes(x=.data$MeanOut - .data$Target)) +
          geom_histogram(bins=min(50, max(8, ceiling(1.5*sqrt(NROW(df))))),
                         fill="grey85", colour="black", linewidth=0.2) +
          labs(x="Error (simulated - observed)", y="Frequency")
      });
      fDraw(Plst, Save.To.File, paste0(Plot.Name,'-Ensemble-',nNet,'-Output-',m,'.png'),
            Plot.Width, Plot.Height);
    }
  }
  invisible(NULL)
}

#' @rdname ANnetResults
#' @export
fPlotRMSE = function(ANnet, Save.To.File = FALSE, Plot.Name = 'Plots-ANnet-RMSE',
                     Plot.Width = 800, Plot.Height = 600, Log.Scale = TRUE) {
  for (nNet in seq_along(ANnet)) {
    net = ANnet[[nNet]];
    df = do.call(rbind, lapply(seq_along(net), function(i) {
      R = slot(net[[i]], "TrainingResults")$RMSEepoch;
      data.frame(Net=i, Epoch=rep(seq_len(NCOL(R)), each=3),
                 Dataset=factor(rep(fDatasets, NCOL(R)), levels=fDatasets),
                 RMSE=as.vector(R))
    }));
    df = df[!is.na(df$RMSE),,drop=FALSE];
    agg = stats::aggregate(RMSE ~ Epoch + Dataset, df,
                           function(x) c(min=min(x), mean=mean(x), max=max(x)));
    agg = data.frame(agg[,1:2], Min=agg$RMSE[,"min"], Mean=agg$RMSE[,"mean"], Max=agg$RMSE[,"max"]);
    Pobj = ggplot(agg, aes(x=.data$Epoch, fill=.data$Dataset, colour=.data$Dataset)) +
      geom_ribbon(aes(ymin=.data$Min, ymax=.data$Max), alpha=0.2, colour=NA) +
      geom_line(aes(y=.data$Mean), linewidth=0.6) +
      theme_bw() + theme(text=element_text(size=14)) +
      labs(x="Training epoch", y=if (Log.Scale) "RMSE (normalised, log scale)" else "RMSE (normalised)");
    if (Log.Scale) { Pobj = Pobj + scale_y_log10(); }
    if (Save.To.File) { png(paste0(Plot.Name,'-Ensemble-',nNet,'.png'), width=Plot.Width, height=Plot.Height); }
    print(Pobj);
    if (Save.To.File) { dev.off(); }
  }
  invisible(NULL)
}
