Forecasting river discharge with ANnet: a rainfall-runoff example
================

- [1. A synthetic catchment](#1-a-synthetic-catchment)
- [2. Choosing the inputs](#2-choosing-the-inputs)
- [3. IO or NARX?](#3-io-or-narx)
- [4. Skill against lead time](#4-skill-against-lead-time)
- [5. Closed-loop forecasts with known future
  rainfall](#5-closed-loop-forecasts-with-known-future-rainfall)
- [6. What does the network rely on?](#6-what-does-the-network-rely-on)
- [7. Take-aways](#7-take-aways)

This notebook walks through a complete forecasting study with ANnet,
from the data to the forecasts: daily river discharge is forecast one to
three days ahead from rainfall and temperature, the application ANnet
was originally written for. Every step uses functions of the package,
and the code can be run as it is.

The data are **synthetic**: a simple conceptual catchment model
generates discharge from synthetic weather. This keeps the example
self-contained and free of licensing issues, and it has a useful side
effect, since we know exactly how the “catchment” works and can check
whether the networks learn sensible relations. Real catchments are
noisier and less stationary, so the skill reached here is optimistic.

The study answers four questions:

1.  Does a network need past discharge (NARX) or are rainfall and
    temperature enough (IO)?
2.  How quickly does skill decay with lead time, compared with a
    persistence forecast?
3.  What does a closed-loop multi-step forecast add when future rainfall
    is known?
4.  Which inputs does the network rely on?

``` r
library(ANnet)
library(ggplot2)
```

## 1. A synthetic catchment

Weather comes from simple stochastic generators: rainfall occurrence
follows a two-state Markov chain whose wet-day probability peaks in
autumn, wet-day amounts are gamma distributed, and temperature is a
seasonal cycle plus autocorrelated noise. Potential evapotranspiration
is a linear function of temperature.

``` r
set.seed(2017)
nDays = 12 * 365
doy   = (seq_len(nDays) - 1) %% 365 + 1

# Rainfall: Markov chain occurrence, gamma amounts (mm/day)
pWetDry = 0.25 + 0.12 * sin(2 * pi * (doy - 200) / 365) # P(wet | dry yesterday)
pWetWet = 0.65                                           # P(wet | wet yesterday)
wet = logical(nDays)
for (t in 2:nDays) wet[t] = runif(1) < ifelse(wet[t - 1], pWetWet, pWetDry[t])
rain = ifelse(wet, rgamma(nDays, shape = 0.75, scale = 9), 0)

# Temperature (degC): seasonal cycle + AR(1) anomalies
temp = 12 + 9 * sin(2 * pi * (doy - 110) / 365) +
  as.numeric(arima.sim(list(ar = 0.8), nDays, sd = 1.2))

# Potential evapotranspiration (mm/day)
pet = pmax(0, 0.16 * (temp + 4))
```

The catchment is a soil bucket with two flow paths. Runoff generation
grows non-linearly with soil wetness, and the quick runoff reaches the
outlet over five days through a unit hydrograph, peaking one to two days
after the rain, as in a medium-sized basin. Percolation feeds a slow
linear reservoir that sustains baseflow through dry spells, and
evapotranspiration is limited when the soil dries. These are the
non-linear, memory-laden dynamics that make discharge forecasting a good
test for neural networks.

``` r
catchment = function(rain, pet, Smax = 150, beta = 2.5, kSlow = 0.025,
                     percMax = 1.8, uh = c(0.10, 0.35, 0.30, 0.15, 0.10)) {
  n = length(rain); S = 0.5 * Smax; Ss = 40
  runoff = slow = numeric(n)
  for (t in seq_len(n)) {
    runoff[t] = rain[t] * (S / Smax)^beta                # Wetter soil, more runoff
    S    = S + rain[t] - runoff[t]
    S    = S - min(S, pet[t] * min(1, S / (0.6 * Smax))) # Evapotranspiration
    perc = percMax * S / Smax                            # Recharge to the slow store
    S    = min(S - perc, Smax)
    Ss   = Ss + perc
    slow[t] = kSlow * Ss; Ss = Ss - slow[t]
  }
  quick = stats::filter(runoff, uh, sides = 1)           # Routing of quick runoff
  quick[is.na(quick)] = 0
  as.numeric(quick) + slow                               # Discharge (mm/day)
}
Q = catchment(rain, pet) * exp(rnorm(nDays, 0, 0.05)) # 5 % measurement noise

data = data.frame(day = seq_len(nDays), year = (seq_len(nDays) - 1) %/% 365 + 1,
                  rain = rain, temp = temp, Q = Q)
summary(data[, c("rain", "temp", "Q")])
```

    #>       rain             temp              Q          
    #>  Min.   : 0.000   Min.   :-3.360   Min.   : 0.2136  
    #>  1st Qu.: 0.000   1st Qu.: 5.798   1st Qu.: 0.6425  
    #>  Median : 0.000   Median :11.774   Median : 0.8654  
    #>  Mean   : 2.706   Mean   :11.892   Mean   : 1.1224  
    #>  3rd Qu.: 2.501   3rd Qu.:17.871   3rd Qu.: 1.2199  
    #>  Max.   :56.314   Max.   :26.193   Max.   :10.7302

``` r
yr = data[data$year == 3, ]
yr = rbind(data.frame(day = yr$day, value = yr$rain, var = "Rainfall (mm/day)"),
           data.frame(day = yr$day, value = yr$Q,    var = "Discharge (mm/day)"))
yr$var = factor(yr$var, levels = c("Rainfall (mm/day)", "Discharge (mm/day)"))
ggplot(yr, aes(day, value)) +
  geom_col(data = yr[yr$var == "Rainfall (mm/day)", ], fill = "steelblue", width = 1) +
  geom_line(data = yr[yr$var == "Discharge (mm/day)", ], linewidth = 0.5) +
  facet_grid(var ~ ., scales = "free_y", switch = "y") +
  labs(x = "Day", y = NULL, title = "Year 3 of the synthetic record") +
  theme_bw() + theme(strip.placement = "outside")
```

![](figures/hydrograph-1.png)<!-- -->

## 2. Choosing the inputs

The cross-correlation between rainfall and discharge tells how far back
the inputs should reach, and the autocorrelation of discharge shows how
much the series remembers.

``` r
lags = 0:15
cc   = sapply(lags, function(k) cor(rain[1:(nDays - k)], Q[(1 + k):nDays]))
ac   = sapply(lags, function(k) cor(Q[1:(nDays - k)], Q[(1 + k):nDays]))
ggplot(data.frame(lag = rep(lags, 2), r = c(cc, ac),
                  what = rep(c("rain(t) vs Q(t + lag)", "Q(t) vs Q(t + lag)"), each = length(lags))),
       aes(lag, r, colour = what)) +
  geom_line() + geom_point() + theme_bw() +
  labs(x = "Lag (days)", y = "Correlation", colour = NULL)
```

![](figures/correlation-1.png)<!-- -->

Rainfall shows up in discharge mostly one to two days later and fades
within about five days, while discharge stays autocorrelated for weeks
because of the slow store. We use a pattern delay of 5 days.

The first ten years are given to `ANnet()`, which splits them
sequentially into training (70 %), validation (15 %, for early stopping
and for choosing among training attempts) and test (15 %). The last two
years are kept apart as an independent **hold-out** period for every
comparison below. No model sees them during training.

``` r
fit  = data$year <= 10
hold = which(data$year > 10)
Input  = data[, c("rain", "temp")]
Target = data[, "Q", drop = FALSE]

# Evaluate predictions of the hold-out rows; `sim` has the predicted row in its row names
score = function(sim, label) {
  rows = as.integer(rownames(sim)); keep = rows %in% hold
  o = Q[rows[keep]]; s = sim[keep, 1]
  data.frame(model = label, NSE = fNSE(o, s), KGE = fKGE(o, s), RMSE = fRMSE(o, s),
             alpha = sd(s) / sd(o)) # alpha < 1: simulated variability too low
}
persistence = function(L) {
  s = matrix(Q[hold - L], dimnames = list(hold, "Q"))
  score(s, paste0("Persistence, ", L, " day"))
}
ensembleMean = function(sim) {
  m = Reduce(`+`, lapply(sim, function(e) e$net1)) / length(sim)
  m
}
```

## 3. IO or NARX?

Both models forecast discharge one day ahead (`Lead.Time = 1`). The IO
model sees rainfall and temperature of the last six days, the NARX model
also sees the last five discharge values. Each is an ensemble of 5
networks, each the best of 2 training attempts, with one hidden layer of
tanh neurons and light weight decay.

``` r
settings = list(Pattern.Delay = 5, Lead.Time = 1,
                Hidden.Layer.Neurons = 6, ActFun.Names = c("tanh", "linear"),
                Weight.Decay = 0.01, Ensemble.Objects = 5,
                Max.Training.Attempts = 2, Max.Training.Epochs = 150,
                Print.Results = FALSE)
netIO   = do.call(ANnet, c(list(Input[fit, ], Target[fit, , drop = FALSE],
                                Model.Type = "IO", Seed = 1), settings))
netNARX = do.call(ANnet, c(list(Input[fit, ], Target[fit, , drop = FALSE],
                                Model.Type = "NARX", Seed = 1), settings))
```

The efficiency criteria on the training, validation and test sets are
stored in each network. `fWriteResults()` prints them, here for the
first member of the NARX ensemble (the test set is the last 15 % of the
ten fitting years):

``` r
fWriteResults(netNARX["ens1"])
#> RESULTS FOR ANnet ENSEMBLE 1
#> --------------------------------------------
#> Results for output neuron 1 - Q
#>   TRAINING:
#>     R:           0.968
#>     R2:          0.937
#>     NSE:         0.937
#>     KGE:         0.944
#>     PBIAS:       0.065
#>     RMSE:        0.183
#>   VALIDATION:
#>     R:           0.956
#>     R2:          0.914
#>     NSE:         0.910
#>     KGE:         0.954
#>     PBIAS:      -0.921
#>     RMSE:        0.146
#>   TEST:
#>     R:           0.971
#>     R2:          0.944
#>     NSE:         0.940
#>     KGE:         0.913
#>     PBIAS:       2.549
#>     RMSE:        0.266
#> --------------------------------------------
```

On the hold-out years, each ensemble member is simulated one step ahead
with `fANnetSim()` and the members are averaged:

``` r
simIO   = ensembleMean(fANnetSim(netIO, Input))
simNARX = ensembleMean(fANnetSim(netNARX, Input, Target))
knitr::kable(rbind(persistence(1), score(simIO, "IO, 1 day"), score(simNARX, "NARX, 1 day")),
             digits = 3)
```

| model              |   NSE |   KGE |  RMSE | alpha |
|:-------------------|------:|------:|------:|------:|
| Persistence, 1 day | 0.800 | 0.898 | 0.539 | 0.985 |
| IO, 1 day          | 0.637 | 0.515 | 0.727 | 0.563 |
| NARX, 1 day        | 0.929 | 0.863 | 0.321 | 0.870 |

``` r
win  = hold[1:240]
plt  = data.frame(day = win, Observed = Q[win],
                  IO = simIO[as.character(win), 1], NARX = simNARX[as.character(win), 1])
plt  = reshape(plt, direction = "long", varying = c("Observed", "IO", "NARX"),
               v.names = "Q", timevar = "series", times = c("Observed", "IO", "NARX"))
ggplot(plt, aes(day, Q, colour = series)) + geom_line(linewidth = 0.5) +
  scale_colour_manual(values = c(Observed = "black", IO = "darkorange", NARX = "steelblue")) +
  labs(x = "Day", y = "Discharge (mm/day)", colour = NULL,
       title = "Hold-out period: one-day-ahead forecasts") + theme_bw()
```

![](figures/hindcast-plot-1.png)<!-- -->

The NARX model (NSE 0.93) clearly beats both persistence (0.80) and the
IO model (0.64). Past discharge carries the state of the catchment (how
wet the soil is, how full the slow store is), which six days of rainfall
cannot reveal. The IO model therefore under-predicts the peaks and the
baseflow of wet periods and over-predicts the response to rain falling
on dry soil (around day 3825), while the NARX model tracks both. The
diagnostic plots of the package show the same from inside the training
data, for the first ensemble member of the NARX model:

``` r
fPlotScatter(netNARX["ens1"])
```

![](figures/narx-scatter-1.png)<!-- -->

``` r
fPlotRMSE(netNARX["ens1"])
```

![](figures/narx-rmse-1.png)<!-- -->

## 4. Skill against lead time

We now train one NARX ensemble per lead time from 1 to 3 days (a
“direct” strategy: each lead time has its own network) and compare it
with persistence, which simply repeats today’s discharge.

``` r
leadSkill = do.call(rbind, lapply(1:3, function(L) {
  net = do.call(ANnet, c(list(Input[fit, ], Target[fit, , drop = FALSE],
                              Model.Type = "NARX", Seed = L),
                         modifyList(settings, list(Lead.Time = L))))
  rbind(score(ensembleMean(fANnetSim(net, Input, Target)), paste0("NARX, ", L, " day")),
        persistence(L))
}))
knitr::kable(leadSkill[order(leadSkill$model), ], digits = 3, row.names = FALSE)
```

| model              |   NSE |   KGE |  RMSE | alpha |
|:-------------------|------:|------:|------:|------:|
| NARX, 1 day        | 0.929 | 0.863 | 0.321 | 0.870 |
| NARX, 2 day        | 0.672 | 0.645 | 0.690 | 0.694 |
| NARX, 3 day        | 0.421 | 0.432 | 0.918 | 0.552 |
| Persistence, 1 day | 0.800 | 0.898 | 0.539 | 0.985 |
| Persistence, 2 day | 0.464 | 0.723 | 0.883 | 0.973 |
| Persistence, 3 day | 0.203 | 0.588 | 1.076 | 0.968 |

``` r
leadSkill$lead   = as.integer(sub(".*, (\\d) day", "\\1", leadSkill$model))
leadSkill$method = sub(",.*", "", leadSkill$model)
ggplot(leadSkill, aes(lead, NSE, colour = method)) + geom_line() + geom_point(size = 2) +
  scale_x_continuous(breaks = 1:3) + theme_bw() +
  labs(x = "Lead time (days)", y = "NSE (hold-out)", colour = NULL)
```

![](figures/lead-plot-1.png)<!-- -->

Both lose skill with lead time, because rain that will fall after the
forecast is issued is unknown to them. In NSE the network keeps a clear
margin over persistence at every lead time, as it anticipates the
recession after a peak and the response to rain that has already fallen
but not yet reached the outlet.

KGE tells a different story: persistence scores higher at every lead
time. Persistence is the observed series shifted in time, so it
reproduces the variability (`alpha` close to 1) and the mean almost
exactly, and KGE penalises its timing errors only through the
correlation term. The network forecasts are smoother than the
observations (`alpha` \< 1, increasingly so with lead time), as is
typical of models trained on squared errors when the future rain is
uncertain, and KGE penalises this. Neither metric is wrong: they weigh
different qualities of a forecast, which is why a forecast should be
judged on more than one.

## 5. Closed-loop forecasts with known future rainfall

`fANnetForecast()` runs a NARX model in closed loop: each forecast is
fed back as the “observed” discharge of the next step. For this we train
a NARX model with `Lead.Time = 0`, which estimates today’s discharge
from today’s and past rainfall and yesterday’s discharge. Run in closed
loop over the next seven days, it uses the rainfall of each forecast
day, so it assumes **perfect knowledge of future rainfall**. This is the
upper bound of what a forecasting chain driven by a weather forecast
could reach, and the gap to the direct models of section 4 measures how
much of the lost skill is due to unknown future rain.

We issue a 7-day forecast every 5 days of the hold-out period. Each
ensemble member produces its own trajectory.

``` r
netNow = do.call(ANnet, c(list(Input[fit, ], Target[fit, , drop = FALSE],
                               Model.Type = "NARX", Seed = 4),
                          modifyList(settings, list(Lead.Time = 0))))
origins = seq(min(hold) - 1, max(hold) - 7, by = 5)
cl = do.call(rbind, lapply(origins, function(T0) {
  fc  = fANnetForecast(netNow, Target[1:T0, , drop = FALSE], Input, Horizon = 7)
  ens = sapply(fc, function(e) e$net1[, 1])
  data.frame(origin = T0, step = 1:7, day = T0 + 1:7, observed = Q[T0 + 1:7],
             mean = rowMeans(ens), min = apply(ens, 1, min), max = apply(ens, 1, max))
}))
stepSkill = do.call(rbind, lapply(1:7, function(h) {
  s = cl[cl$step == h, ]
  data.frame(step = h, NSE = fNSE(s$observed, s$mean), KGE = fKGE(s$observed, s$mean))
}))
knitr::kable(stepSkill, digits = 3)
```

| step |   NSE |   KGE |
|-----:|------:|------:|
|    1 | 0.970 | 0.984 |
|    2 | 0.883 | 0.860 |
|    3 | 0.770 | 0.679 |
|    4 | 0.756 | 0.607 |
|    5 | 0.783 | 0.643 |
|    6 | 0.836 | 0.756 |
|    7 | 0.827 | 0.751 |

``` r
some = cl[cl$origin %in% origins[seq(2, 40, by = 3)], ]
ggplot() +
  geom_line(data = data.frame(day = hold[1:200], Q = Q[hold[1:200]]), aes(day, Q)) +
  geom_ribbon(data = some, aes(day, ymin = min, ymax = max, group = origin),
              fill = "steelblue", alpha = 0.3) +
  geom_line(data = some, aes(day, mean, group = origin), colour = "steelblue") +
  coord_cartesian(xlim = range(hold[1:200])) + theme_bw() +
  labs(x = "Day", y = "Discharge (mm/day)",
       title = "7-day closed-loop forecasts (blue: ensemble mean and range) against observations")
```

![](figures/closed-loop-plot-1.png)<!-- -->

With the rainfall known, the first day reaches NSE 0.97 (above the
direct one-day model, which does not know the rain of the target day),
and skill settles around 0.75 to 0.85 over the rest of the week, against
0.42 for the direct three-day model. The errors that accumulate along
the loop matter much less than not knowing the rain, which is where the
value of a good rainfall forecast lies. The errors that do accumulate
show up as under-predicted peaks when a forecast starts before a
sequence of storms (around day 3700).

The ensemble spread is very narrow, because all members share the same
inputs and structure and were trained on the same data. It should not be
read as an uncertainty estimate, which would above all need the
uncertainty of the rainfall forecast.

## 6. What does the network rely on?

Permutation importance on the test set of each run, with the lags of
each variable permuted together:

``` r
imp = fANnetImportance(netNARX, n.Repeats = 10, Seed = 1)
fPlotImportance(imp)
```

![](figures/importance-1.png)<!-- -->

``` r
impLag = fANnetImportance(netNARX, n.Repeats = 10, Group = FALSE, Seed = 1)
fPlotImportance(impLag)
```

![](figures/importance-lags-1.png)<!-- -->

Past discharge dominates, as expected for a one-day forecast of a
strongly autocorrelated series, followed by rainfall. Temperature
matters little: in this catchment it acts only through
evapotranspiration, slowly, and its effect is already summarised in the
discharge history.

Per lag, the most important inputs are today’s discharge (`Q.1`) and
today’s rainfall (`rain.0`), which, through the routing delay, mostly
reaches the outlet tomorrow. Older rainfall adds little because its
effect is already visible in today’s discharge. The difference between
the last two discharge values (`Q.1` and `Q.2`) also matters, as it
tells whether the river is rising or receding. This is why permuting
`Q.1` alone costs more than permuting all discharge lags together:
shuffling one lag creates combinations of rising and falling limbs that
never occur, and the network extrapolates badly on them. Individual
importances of correlated inputs must therefore be read with care.

## 7. Take-aways

- The catchment state is the key unknown: with past discharge as input,
  the NARX model reaches NSE 0.93 one day ahead, against 0.64 for the IO
  model and 0.80 for persistence.
- Direct NARX models keep a margin over persistence in NSE up to three
  days, but they smooth the hydrograph, and KGE favours persistence.
  Judging a forecast on one metric would hide this.
- In closed loop with known future rainfall, skill over a week stays far
  above that of the direct models, so most of the skill lost with lead
  time is due to unknown rain, not to the network.
- Permutation importance shows the networks learned physically sensible
  relations (current discharge, its trend, and the rain about to reach
  the outlet), a useful check before trusting a model on real data.

To run this notebook:

``` r
# install.packages("remotes"); remotes::install_github("artessen/ANnet")
rmarkdown::render("examples/rainfall-runoff/rainfall_runoff.Rmd")
```
