################################################################################
######################### ANnet - AUXILIARY FUNCTIONS ##########################
################################################################################
# fGetDataset       --> Extracts datasets from an ANnet object (exported)
# fGetBestANnet     --> Selects the best of several training attempts
# fSplitSizes       --> Sizes of the training, validation and test subsets
# fCrossValidation  --> Row IDs for each cross-validation run
# fSplitDataset     --> Splits a matrix into cal, val, and tst
# fZeroWeights / fRandomiseWeights --> Weight matrices
# fFeedforward      --> Feedforward step
# fOutputError      --> Error in the output layer (target - output)
# fBackpropagation  --> Weight corrections (Levenberg-Marquardt or SD)
# fdeltaSD          --> Steepest-Descent weight corrections
# fJacobian         --> Jacobian of the errors with respect to the weights
# fConvertdW        --> Converts a weight-correction vector into a list
# Author: Arthur Hrast Essenfelder
################################################################################

#' Extract datasets from a trained ANnet ensemble member
#'
#' @param ANnet one ensemble member of the list returned by [ANnet()], e.g.
#'   `net$ens1` (a list of ANnet objects, one per cross-validation run).
#' @param Dataset.Name one of `"All"` (default), `"Training"`, `"Validation"`,
#'   `"Test"`.
#' @param Write.To.Disk if `TRUE`, writes one CSV per matrix and network to the
#'   working directory.
#' @return A list with matrices `Input`, `Target` and `Output`.
#' @export
fGetDataset = function(ANnet, Dataset.Name = "All", Write.To.Disk = FALSE) {
  n = length(ANnet);
  if (!Dataset.Name %in% c('All', 'Training', 'Validation', 'Test')) {
    warning("Dataset.Name must be one of 'All', 'Training', 'Validation', ",
            "'Test'. Returning the full dataset instead.");
    Dataset.Name = 'All';
  }
  dsFile = c(All='all', Training='cal', Validation='val', Test='tst')[[Dataset.Name]];
  Xdb = NULL; Otdb = NULL; Ydb = NULL;
  for (i in 1:n) {
    db = slot(ANnet[[i]], "Database");
    sel = if (Dataset.Name == 'All') rep(TRUE, NROW(db$Indices)) else db$Indices[,2] == Dataset.Name;
    X  = db$Input[sel,,drop=FALSE];  colnames(X)  = paste(colnames(X), ".net",i,sep="");
    Ot = db$Target[sel,,drop=FALSE]; colnames(Ot) = paste(colnames(Ot),".net",i,sep="");
    Y  = db$Output[sel,,drop=FALSE]; colnames(Y)  = paste(colnames(Y), ".net",i,sep="");
    if (Write.To.Disk) {
      utils::write.csv(X,  file=paste('X', dsFile,'_',i,'.csv',sep=''));
      utils::write.csv(Ot, file=paste('Ot',dsFile,'_',i,'.csv',sep=''));
      utils::write.csv(Y,  file=paste('Y', dsFile,'_',i,'.csv',sep=''));
    }
    Xdb = cbind(Xdb, X); Otdb = cbind(Otdb, Ot); Ydb = cbind(Ydb, Y);
  }
  return(list(Input=Xdb, Target=Otdb, Output=Ydb))
}
# ==============================================================================

# Get Best ANnet Object Function ===============================================
# Selection uses the normalised RMSE of the VALIDATION set at the best epoch
# (training set if there is no validation set). The test set is never used.
fGetBestANnet = function(ANnet) {
  resBest = sapply(ANnet, function(net) {
    tr  = slot(net, "TrainingResults");
    row = if (slot(net, "ModelSpecifications")$DatasetSplitFactor[2] > 0) 2 else 1;
    tr$RMSEepoch[row, tr$epoch];
  });
  return(ANnet[[which.min(resBest)]])
}
# ==============================================================================

# Split sizes ==================================================================
fSplitSizes = function(k, splitFactor) {
  n = round(splitFactor*k);
  n[1] = k - sum(n[2:3]);
  if (any(n < 0)) {
    stop("Invalid dataset split: the validation and test sets are larger ",
         "than the number of rows (", k, ")");
  }
  return(n)
}
# ==============================================================================

# Cross Validation Function ====================================================
# Returns a list (one element per run) of row IDs ordered as cal, val, tst.
#   "NA"          --> one run, sequential split (first rows for training)
#   "k-random"    --> kcv runs, each a random permutation
#   "k-fold"      --> kcv runs, the sequence rotated by ceiling(k/kcv) rows
#   "leave-k-out" --> k runs, the sequence rotated by one row, val size = kcv
fCrossValidation = function(k, splitFactor, cvType, kcv) {
  n = fSplitSizes(k, splitFactor);
  if (cvType == "leave-k-out") {
    n[2] = kcv; n[1] = k - n[2] - n[3];
    if (any(n < 0)) {
      stop("k.Cross.Validation must be lower than the number of Input rows");
    }
  }
  y = seq_len(k);
  rot = function(s) { s = s %% k; if (s == 0) y else c(y[-seq_len(s)], y[seq_len(s)]) };
  if        (cvType == "k-random") {
    idCV = lapply(seq_len(kcv), function(i) sample(y));
  } else if (cvType == "k-fold") {
    idCV = c(list(y), lapply(ceiling(k/kcv) * seq_len(kcv-1), rot));
  } else if (cvType == "leave-k-out") {
    idCV = c(list(y), lapply(seq_len(k-1), rot));
  } else if (cvType == "NA") {
    idCV = list(y);
  } else {
    stop("Unknown Cross.Validation type '", cvType, "'");
  }
  return(idCV)
}
# ==============================================================================

# Dataset Split Function =======================================================
fSplitDataset = function(X, splitFactor) {
  X = as.matrix(X);
  n = fSplitSizes(NROW(X), splitFactor);
  e = cumsum(n);
  return(list(cal=X[seq_len(n[1]),,drop=FALSE],
              val=X[seq_len(n[2]) + e[1],,drop=FALSE],
              tst=X[seq_len(n[3]) + e[2],,drop=FALSE]))
}
# ==============================================================================

# Weight matrices ==============================================================
# One matrix per layer, (inputs + 1) x neurons; the last row holds bias weights
fWeights = function(i, h, j, fill) {
  s = c(i,h,j);
  W = lapply(2:length(s), function(ss) {
    matrix(fill((s[ss-1]+1)*s[ss]), (s[ss-1]+1), s[ss]) });
  names(W) = c(if (length(h)) paste("h", seq_along(h), sep=''), "o");
  return(W)
}
fZeroWeights      = function(i, h, j) { fWeights(i, h, j, function(n) rep(0., n)) }
fRandomiseWeights = function(i, h, j) { fWeights(i, h, j, function(n) stats::runif(n, -1., 1.)) }
# ==============================================================================

# Feedforward step Function ====================================================
fFeedforward = function(X,splitFactor,ActFun,a,b,W,B) {
  nL = length(W);
  X = as.matrix(rbind(X$cal, X$val, X$tst));
  B = as.matrix(rbind(B$cal, B$val, B$tst));
  Y = vector("list", nL);
  S = vector("list", nL);
  for (hh in 1:nL) {
    if (hh==1) {Ytmp = X}
    Ytmp = cbind(Ytmp, B);
    Atmp = Ytmp %*% W[[hh]];
    Ytmp = f(Atmp,  ActFun[hh], a[hh], b[hh]);
    Stmp = fd(Ytmp, ActFun[hh], a[hh], b[hh], Atmp);
    Stmp = cbind(Stmp, B);
    Y[[hh]] = fSplitDataset(Ytmp,splitFactor);
    S[[hh]] = fSplitDataset(Stmp,splitFactor);
  }
  names(Y) = names(W);
  names(S) = names(W);
  return(list(Y=Y, S=S))
}
# ==============================================================================

# Output Error Function ========================================================
fOutputError = function(Ff, Ot) {
  return(list(cal = Ot$cal - Ff$Y$o$cal,
              val = Ot$val - Ff$Y$o$val,
              tst = Ot$tst - Ff$Y$o$tst))
}
# ==============================================================================

# Backpropagation step Function ================================================
fBackpropagation = function(X,Ff,trFun,u,Eo,W,B,lambda=0) {
  i = NROW(W[[1]])-1;
  h = as.numeric(sapply(W, NCOL)[-length(W)]);
  j = NCOL(W$o);
  k = NROW(Ff$Y$o$cal);
  if (trFun == "Levenberg-Marquardt") {
    E  = as.vector(Eo$cal);                          # Error vector
    J  = fJacobian(i,h,j,k,X,Ff,W,B);                # Jacobian matrix
    w  = unlist(lapply(rev(W), as.vector));          # weights, J column order
    H  = crossprod(J) + (u+lambda)*diag(NCOL(J));    # ~ Hessian matrix
    dW = -chol2inv(chol(H)) %*% (crossprod(J, E) + lambda*w); # deltaW as vector
    dW = fConvertdW(i, h, j, dW);                    # deltaW as list
  } else if (trFun == "Steepest-Descent") {
    alp = 1./(u*k);                                  # Learning rate
    dW  = fdeltaSD(X,Ff,W,B,Eo$cal,alp,lambda);      # deltaW as list
  }
  return(dW)
}
# ==============================================================================

# Steepest-Descent weight corrections ==========================================
# Minus the gradient of 0.5*SSE + 0.5*lambda*sum(W^2): delta_L = E * f'_L ;
#   delta_l = (delta_{l+1} %*% t(W_{l+1} without bias row)) * f'_l ;
#   dW_l = alp * (t(inputs_l with bias) %*% delta_l - lambda * W_l)
fdeltaSD = function(X,Ff,W,B,E,alp,lambda=0) {
  nL = length(W);
  delta = vector("list", nL);
  dW    = vector("list", nL);
  for (l in nL:1) {
    S = Ff$S[[l]]$cal[,-ncol(Ff$S[[l]]$cal),drop=FALSE];
    if (l == nL) { delta[[l]] = E * S; }
    else {
      Wn = W[[l+1]][-nrow(W[[l+1]]),,drop=FALSE];
      delta[[l]] = (delta[[l+1]] %*% t(Wn)) * S;
    }
    I = if (l == 1) cbind(X$cal, B$cal) else cbind(Ff$Y[[l-1]]$cal, B$cal);
    dW[[l]] = alp * (crossprod(I, delta[[l]]) - lambda * W[[l]]);
  }
  names(dW) = names(W);
  return(dW)
}
# ==============================================================================

# Computes the Jacobian matrix Function ========================================
# Rows: errors stacked by output neuron (as.vector of the k x j error matrix);
# columns: weights, output layer first, column-major within each layer.
fJacobian = function(i, h, j, k, X, Ff, W, B) {
  s = c(i,h,j);
  nL = length(W);
  I = lapply(1:nL, function(l) {
    In = if (l == 1) cbind(X$cal, B$cal) else cbind(Ff$Y[[l-1]]$cal, B$cal);
    In[rep(seq_len(NROW(In)), j),,drop=FALSE] });
  deltaW = rep(list(NULL), nL);
  for (m in 1:j) {
    delta = rep(list(NULL), nL);
    delta[[nL]] = Ff$S$o$cal; delta[[nL]][,-m] = 0.;
    if (nL > 1) {
      for (l in (nL-1):1) {
        delta[[l]] = delta[[l+1]][,-ncol(delta[[l+1]]),drop=FALSE] %*% t(W[[l+1]]);
        delta[[l]] = Ff$S[[l]]$cal * delta[[l]];
      }
    }
    for (l in 1:nL) { deltaW[[l]] = rbind(deltaW[[l]], delta[[l]]); }
  }
  J = NULL;
  for (l in nL:1) {
    for (cn in 1:s[l+1]) { J = cbind(J, -deltaW[[l]][,cn] * I[[l]]); }
  }
  return(J)
}
# ==============================================================================

# Converts the weight corrections vector to list ===============================
fConvertdW = function(i, h, j, dW) {
  s      = c(i,h,j);
  nL     = length(s)-1;
  sBreak = c(0, cumsum(rev((s[1:nL]+1)*s[2:(nL+1)])));
  dWlist = vector("list", nL);
  for (ss in 1:nL) {
    dWlist[[ss]] = matrix(dW[(sBreak[ss]+1):sBreak[ss+1]],
                          s[nL+1-ss]+1, s[nL+2-ss], byrow=FALSE);
  }
  dWlist = rev(dWlist);
  names(dWlist) = c(if (length(h)) paste("h", seq_along(h), sep=''), "o");
  return(dWlist)
}
# ==============================================================================
