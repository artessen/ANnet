# Flatten / rebuild the weight list (column-major within each layer)
wFlat = function(W) unname(unlist(lapply(W, as.vector)))
wRebuild = function(Wv, W) {
  p = 0
  for (l in seq_along(W)) {
    n = length(W[[l]]); W[[l]][] = Wv[(p+1):(p+n)]; p = p + n
  }
  W
}
quiet = function(expr) suppressMessages(suppressWarnings(expr))
