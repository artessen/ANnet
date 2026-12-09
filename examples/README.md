# Examples

Worked examples of ANnet, written as notebooks: the `.Rmd` file is the source, and the `.md` file next to it is the rendered notebook with its outputs and figures, readable directly on GitHub.

| Notebook | Content |
|---|---|
| [Rainfall-runoff forecasting](rainfall-runoff/rainfall_runoff.md) | Daily discharge forecasts one to seven days ahead on a synthetic catchment: input selection, IO against NARX models, skill against lead time with a persistence benchmark, closed-loop forecasts with known future rainfall, and permutation importance. |

To re-run a notebook, install the package and render it from the repository root:

```r
remotes::install_github("artessen/ANnet")
rmarkdown::render("examples/rainfall-runoff/rainfall_runoff.Rmd")
```
