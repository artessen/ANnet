################################################################################
######################## ANnet - MAIN TRAINING FUNCTION ########################
################################################################################
# MLP feed-forward network trained by back-propagation (one training attempt).
# i  --> input neurons;  h --> hidden neurons (vector);  j --> output neurons
# k  --> number of input-output pairs
# id --> row order (cal rows first, then val, then tst)
# Author: Arthur Hrast Essenfelder
################################################################################

ANnetTraining = function(trainingAttempts, id, X, Ot,
                         mType, mTypeVar, d, lt,
                         NormData, NormMethod, h,
                         ActFun, a, b,
                         trFun, trMode, splitFactor, cvType,
                         Bias.Factor,
                         epochMax,
                         Weight.Decay = 0) {

  # Loading the input information --------------------------------------
  X  = as.matrix(X);
  Ot = as.matrix(Ot);
  i = NCOL(X);
  j = NCOL(Ot);
  k = NROW(X);
  # Ordering and splitting into cal, val and tst -----------------------
  id = fSplitDataset(matrix(id, ncol=1), splitFactor);
  X  = fSplitDataset(X[c(id$cal, id$val, id$tst),,drop=FALSE],  splitFactor);
  Ot = fSplitDataset(Ot[c(id$cal, id$val, id$tst),,drop=FALSE], splitFactor);
  # Normalisation, with statistics from the training subset only -------
  Xstat  = fColStats(X$cal);
  Otstat = fColStats(Ot$cal);
  if (NormData == TRUE) {
    X  = lapply(X,  fNorm, NormMethod, Xstat);
    Ot = lapply(Ot, fNorm, NormMethod, Otstat);
  }
  B = fSplitDataset(array(Bias.Factor, dim=c(k, 1)), splitFactor);
  trFunApt = trFun;
  # Early stopping on validation RMSE (training RMSE if no validation) --
  crit = if (NROW(X$val) > 0) 2 else 1;
  RMSEvalCheckDim = 6; # Consecutive epochs without improvement
  rmse = function(E) { if (NROW(E) == 0) NA_real_ else sqrt(mean(E^2)) };
  # Weight decay: minimise (1-g)*mean(E^2) + g*mean(W^2), g = Weight.Decay.
  # Rescaled by N/(1-g) this is SSE + lambda*sum(W^2), lambda = g*N/((1-g)*P)
  nW = sum(sapply(fZeroWeights(i,h,j), length));
  nE = NROW(X$cal) * j;
  lambda = Weight.Decay * nE / ((1 - Weight.Decay) * nW);
  objective = function(E, W) { sum(E^2) + lambda * sum(unlist(W)^2) };
  # --------------------------------------------------------------------

  # Declaring the training-specific matrices ---------------------------
  W = fRandomiseWeights(i,h,j);
  u = 1.;                      # Initial combination coefficient
  RMSE = matrix(NA_real_, 3, epochMax); # 1-Cal; 2-Val; 3-Test
  epochBest = 1; critBest = Inf; noImprove = 0;
  # --------------------------------------------------------------------

  # Training epochs ====================================================
  for (epoch in 1:epochMax) {

    # Feedforward and output error ---------------------------------
    Ff = fFeedforward(X,splitFactor,ActFun,a,b,W,B);
    Eo = fOutputError(Ff,Ot);
    RMSE[,epoch] = c(rmse(Eo$cal), rmse(Eo$val), rmse(Eo$tst));
    Fo = objective(Eo$cal, W);

    # Generalisation and best results check ------------------------
    if (epoch == 1 || RMSE[crit,epoch] < critBest) {
      noImprove = 0;
      critBest  = RMSE[crit,epoch];
      epochBest = epoch;
      OBest     = Ff$Y$o;
      WBest     = W;
    } else {
      noImprove = noImprove + 1;
      if (noImprove >= RMSEvalCheckDim) { break; }
    }

    # Back-propagation ---------------------------------------------
    for (m in 1:5) {
      if (trFunApt == "Adaptive") {
        trFun = if (u > 1000.) "Steepest-Descent" else "Levenberg-Marquardt";
      }
      deltaW = tryCatch(fBackpropagation(X,Ff,trFun,u,Eo,W,B,lambda),
                        error = function(e) NULL);
      if (is.null(deltaW)) {
        u = u*100.;
      } else {
        Wtr  = mapply("+", W, deltaW, SIMPLIFY=FALSE);
        Fftr = fFeedforward(X,splitFactor,ActFun,a,b,Wtr,B);
        Ftr  = objective(fOutputError(Fftr, Ot)$cal, Wtr);
        if (!is.finite(Ftr) || Ftr > Fo) {
          u = u*10.;
        } else {
          W = Wtr;
          u = u/2.0;
          break;
        }
      }
    }
  }
  # ====================================================================

  # Post-processing ====================================================
  RMSEepoch = RMSE[,1:epochBest,drop=FALSE];
  W = WBest;
  lab = c(rep("Training",   NROW(id$cal)),
          rep("Validation", NROW(id$val)),
          rep("Test",       NROW(id$tst)));
  idv = c(id$cal, id$val, id$tst);
  ord = order(idv);
  X  = rbind(X$cal,  X$val,  X$tst)[ord,,drop=FALSE];
  Ot = rbind(Ot$cal, Ot$val, Ot$tst)[ord,,drop=FALSE];
  O  = rbind(OBest$cal, OBest$val, OBest$tst)[ord,,drop=FALSE];
  Indices = data.frame(ID=as.integer(idv[ord]), Dataset=lab[ord],
                       stringsAsFactors=FALSE);
  if (NormData == TRUE) {
    X  = fNormInv(X,  NormMethod, Xstat);
    Ot = fNormInv(Ot, NormMethod, Otstat);
    O  = fNormInv(O,  NormMethod, Otstat);
  }
  colnames(O) = colnames(Ot);
  # Efficiency criteria --------------------------------------------
  sets = c("Training", "Validation", "Test");
  metric = function(fun) {
    M = matrix(NA_real_, 3, j, dimnames=list(sets, colnames(Ot)));
    for (s in 1:3) {
      sel = Indices$Dataset == sets[s];
      M[s,] = fun(Ot[sel,,drop=FALSE], O[sel,,drop=FALSE]);
    }
    M
  }
  TrainingRes = list(epoch=epochBest, RMSEepoch=RMSEepoch,
                     MAE=metric(fMAE), MBE=metric(fMBE), R=metric(fR),
                     R2=metric(fR2), NSE=metric(fNSE), KGE=metric(fKGE), PBIAS=metric(fPBIAS),
                     RMSE=metric(fRMSE));
  # ====================================================================

  return(new("ANnet",
    Database=list(Indices=Indices, Input=X, Output=O, Target=Ot),
    ModelSpecifications=list(ModelType=mType, ModelTypeVariant=mTypeVar,
                             HiddenLayers=length(h), HiddenLayerNeurons=h,
                             PatternDelay=d, LeadTime=lt, TrainingMode=trMode,
                             TrainingFunction=trFunApt,
                             DatasetSplitFactor=splitFactor,
                             CrossValidation=cvType,
                             ActFunctionName=ActFun,
                             ActFunctionPrmA=a, ActFunctionPrmB=b,
                             BiasFactor=Bias.Factor,
                             WeightDecay=Weight.Decay),
    DataNormalisation=list(NormalisationCheck=NormData,
                           NormalisationMethod=NormMethod,
                           InputStatistics=Xstat, TargetStatistics=Otstat),
    Weights=list(W=W),
    TrainingResults=TrainingRes))
}
# ==============================================================================
