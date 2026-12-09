################################################################################
############### ANnet - ACTIVATION FUNCTIONS AND 1ST DERIVATIVES ###############
################################################################################
# f()  --> value of the activation function
# fd() --> 1st derivative of the activation function, expressed as a function
#          of the activated value Y (and of the potential A for Swish)
# Author: Arthur Hrast Essenfelder
################################################################################

# Activation Functions ---------------------------------------------------------
f = function(X, fn, a, b) {
  if      (fn == "signum")    { f = sign(X); }
  else if (fn == "Heaviside") { f = ifelse(X >  0., 1., 0.); }
  else if (fn == "linear")    { f = X; }
  else if (fn == "logsig")    { f = 1./(1.+exp(-a*X)); }
  else if (fn == "ReLU")      { f = ifelse(X <= 0., 0., X); }
  else if (fn == "Swish")     { f = X/(1.+exp(-a*X)); }
  else if (fn == "tanh")      { f = a*tanh(b*X); }
  else { stop("Unknown activation function '", fn, "'"); }
  return(f)
}
#-------------------------------------------------------------------------------

# Activation Functions - First Derivative --------------------------------------
fd = function(X, fn, a, b, A) {
  if (fn == "Swish" && missing(A)) {
    stop("Missing 'A' activation potential matrix");
  }
  if      (fn == "signum")    { fd = X * 0.; }
  else if (fn == "Heaviside") { fd = X * 0.; }
  else if (fn == "linear")    { fd = X * 0. + 1.; }
  else if (fn == "logsig")    { fd = a*X*(1.-X); }
  else if (fn == "ReLU")      { fd = ifelse(X <= 0., 0., 1.); }
  # d/dx [x*sigma(a*x)] = a*f + sigma(a*x)*(1 - a*f)
  else if (fn == "Swish")     { fd = a*X + f(A,"logsig",a,b)*(1.-a*X); }
  else if (fn == "tanh")      { fd = (b/a)*(a-X)*(a+X); }
  else { stop("Unknown activation function '", fn, "'"); }
  return(fd)
}
#-------------------------------------------------------------------------------
