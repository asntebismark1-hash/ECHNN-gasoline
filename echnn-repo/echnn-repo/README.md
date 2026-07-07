# Entropy-Constrained Hypergraph Neural Networks (ECHNN)
### Distributional Forecasting of US Gasoline Market Volatility

This repository contains a full R research pipeline that forecasts the **distribution** (not just the mean) of weekly US gasoline futures returns. It introduces **ECHNN**, a hypergraph neural network with a Student-t distributional head and an entropy-constrained loss function, and benchmarks it against six standard volatility/forecasting models using a comprehensive econometric evaluation suite.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Data](#data)
- [Setup](#setup)
- [Usage](#usage)
- [Methodology](#methodology)
- [Models Compared](#models-compared)
- [Evaluation Metrics](#evaluation-metrics)
- [Outputs](#outputs)
- [Notes & Caveats](#notes--caveats)
- [License](#license)

---

## Overview

The pipeline:

1. Pulls weekly EIA inventory/utilization data and Yahoo Finance market data (gasoline futures, crude futures, VIX, DXY).
2. Engineers a weekly feature set and augments it with 1- and 2-week lags of every predictor for temporal memory of volatility clustering.
3. Trains **ECHNN**, a hypergraph-based neural network that jointly predicts a conditional mean (μ) and conditional volatility (σ) under a Student-t likelihood, regularized with an entropy term and a QLIKE auxiliary penalty.
4. Selects the Student-t degrees of freedom (ν) via validation-set grid search.
5. Recalibrates predictive uncertainty on the validation set to avoid test-set leakage.
6. Benchmarks ECHNN against **GARCH-X, GARCH-MIDAS, LSTM, TCN, XGBoost, and Random Forest**.
7. Runs a full battery of distributional forecast evaluation tests (RMSE, CRPS, QLIKE, coverage, KS-PIT, DQ-test, VaR/ES, FZ-loss, Kupiec, Diebold-Mariano).
8. Performs regime analysis (high/low volatility, and historical stress periods: GFC, 2014–16 oil collapse, COVID-19).
9. Explains ECHNN's volatility predictions using SHAP values and visualizes feature dependency networks.
10. Produces a full suite of diagnostic and results figures.

## Repository Structure

```
.
├── R/
│   └── echnn_gasoline_volatility.R   # Full 19-section analysis pipeline
├── data/                              # Place EIA .xls files here (not tracked in git)
│   └── README.md
├── output/                            # Generated figures/tables land here if you add saves
├── .gitignore
├── LICENSE
└── README.md
```

The script itself is organized into 19 sections:

| Section | Content |
|---|---|
| 1 | Library imports |
| 2 | EIA data loading & cleaning |
| 3 | Market data pull (Yahoo Finance) & feature engineering |
| 4 | Descriptive statistics & stationarity tests (ADF, KPSS, Zivot-Andrews, ARCH-LM) |
| 5 | Train/validation/test split, preprocessing, and lag-feature augmentation |
| 6 | ECHNN hypergraph backbone architecture |
| 7 | MSE baseline model |
| 8 | ECHNN — Student-t, entropy-constrained model |
| 9 | GARCH-X benchmark |
| 10 | GARCH-MIDAS benchmark |
| 11 | LSTM benchmark |
| 12 | TCN benchmark |
| 13 | XGBoost benchmark |
| 14 | Random Forest benchmark |
| 15 | Full evaluation matrix (RMSE, CRPS, QLIKE, coverage, KS-PIT, DQ, VaR, ES, FZ-loss, Kupiec, Diebold-Mariano) |
| 16 | Regime analysis |
| 17 | SHAP explainability & dependency network graphs |
| 18 | Full visualization suite (12 figures) |
| 19 | Results summary |

## Requirements

**Language:** R (≥ 4.2 recommended)

**R packages:**

```r
install.packages(c(
  "quantmod", "readxl", "dplyr", "tidyr", "zoo", "lubridate",
  "moments", "caret", "ggplot2", "gridExtra", "patchwork",
  "reshape2", "scales", "forecast", "tseries", "urca", "FinTS",
  "rugarch", "midasr", "scoringRules", "xgboost", "randomForest",
  "fastshap", "igraph", "ggraph", "reticulate"
))
```

**Deep learning:** the script uses [`keras3`](https://cran.r-project.org/package=keras3), which requires a working Python/TensorFlow backend via `reticulate`:

```r
install.packages("keras3")
keras3::install_keras()
```

## Data

Two data sources are required:

1. **EIA weekly series** (downloaded manually from the [EIA website](https://www.eia.gov/)) and placed in `data/`:
   - `data/WPULEUS3w.xls` — Refinery utilization
   - `data/WCESTUS1w.xls` — Crude oil stocks
   - `data/WGTSTUS1w.xls` — Gasoline stocks

   The script reads these with relative paths (`file.path("data", "...")`), so it works out of the box as long as you run it from the repository root and the files are in `data/`. See `data/README.md` for exact download instructions.

2. **Market data**, pulled automatically via `quantmod::getSymbols()` from Yahoo Finance:
   - `RB=F` — RBOB gasoline futures
   - `CL=F` — WTI crude oil futures
   - `^VIX` — CBOE Volatility Index
   - `DX-Y.NYB` — US Dollar Index

   This requires an active internet connection when the script runs.

## Setup

```bash
git clone <your-repo-url>
cd <your-repo>
```

```r
# From an R console, with the repo root as the working directory:
source("R/echnn_gasoline_volatility.R")
```

Place the three EIA `.xls` files in `data/` before running (see [Data](#data)).

## Usage

The script runs top to bottom and prints progress/results to the console as it goes (dataset summary, stationarity tests, per-model metrics, the full evaluation matrix, Diebold-Mariano tests, regime tables, etc.), while also generating the 12 figures in Section 18 via `ggplot2`/`ggraph`.

It trains several neural networks (ECHNN's ν grid search, the MSE baseline, LSTM, and TCN), so a full run can take a while on CPU. A GPU-enabled TensorFlow backend is recommended but not required.

If you want to save figures/tables to `output/` instead of just plotting to the active device, add `ggsave()` / `write.csv()` calls where indicated in Section 18–19 — these are left to the user since output format/location is workflow-specific.

## Methodology

**Target variable:** weekly log return of RBOB gasoline futures (`gas_return`).

**Feature set:** oil returns, VIX changes, DXY changes, crude/gasoline inventory changes, refinery utilization, crack spread changes — each standardized and then augmented with 1- and 2-week lags (`add_lags()` in Section 5), giving the models temporal memory of volatility clustering.

**ECHNN architecture:** inputs are reshaped into "nodes," passed through a dense softmax layer acting as a learned hyperedge/incidence structure, then projected back to node space and flattened into a standard feed-forward network (dense → dropout → dense → dropout). Two output heads produce the conditional mean (μ) and log conditional standard deviation (log σ) of a Student-t predictive distribution.

**Loss function:** Student-t negative log-likelihood + a QLIKE auxiliary penalty (weight 0.10) − an entropy bonus term (λ = 0.005) to discourage variance collapse.

**Degrees of freedom (ν):** selected from `{4, 6, 8, 10, 15, 20}` by validation-set loss.

**Post-hoc recalibration:** a scalar multiplier, computed from validation-set standardized residuals relative to the Student-t theoretical standard deviation, rescales σ before test-set evaluation — this avoids using any test-set information for calibration.

**Train/validation/test split:** chronological 70% / 15% / 15%, standardized using training-set statistics only (no look-ahead leakage).

## Models Compared

| Model | Type | Distributional? |
|---|---|---|
| MSE Baseline | Neural net, point forecast | No (residual-based σ) |
| **ECHNN** | Hypergraph NN, Student-t | Yes |
| GARCH-X | GARCH(1,1) with exogenous regressors | Yes (Student-t) |
| GARCH-MIDAS | Mixed-frequency GARCH | Yes (Normal) |
| LSTM | Recurrent NN, Gaussian NLL head | Yes (Normal) |
| TCN | Temporal Convolutional Network, Gaussian NLL head | Yes (Normal) |
| XGBoost | Gradient boosting, point forecast | Paired with validation-based constant σ |
| Random Forest | Ensemble trees, point forecast | Paired with validation-based constant σ |

XGBoost and Random Forest are point-forecast models; they are paired with a constant σ estimated from validation-set residuals as their implicit predictive distribution for scoring purposes (Gneiting & Raftery, 2007).

## Evaluation Metrics

Computed for every model on a common, aligned test window:

- **RMSE** — point forecast accuracy
- **CRPS** — Continuous Ranked Probability Score (proper scoring rule)
- **QLIKE** — volatility forecast loss function
- **Coverage (95%)** — empirical prediction interval coverage
- **KS-PIT** — Kolmogorov-Smirnov test on the Probability Integral Transform (calibration)
- **DQ test** — Dynamic Quantile test for VaR violation independence
- **VaR / ES** — 5% Value-at-Risk and Expected Shortfall
- **FZ-loss** — Fissler-Ziegel joint VaR/ES scoring function
- **Kupiec test** — unconditional coverage test for VaR violations
- **Diebold-Mariano (Newey-West HAC)** — pairwise significance test of every benchmark's forecast loss (SE / CRPS / QLIKE) against ECHNN

## Outputs

Running the script produces (to console and/or plotting device):

- Descriptive statistics & stationarity test results
- A full evaluation matrix across all 7 models
- A Diebold-Mariano comparison table (each benchmark vs. ECHNN)
- VaR/Kupiec/DQ pass-fail summary
- Regime-conditional performance tables (high/low volatility; GFC, Oil Collapse, COVID, Normal)
- SHAP feature importance for the volatility head, plus a static and rolling feature-dependency network (via `igraph`/`ggraph`)
- 12 diagnostic and results figures (returns, rolling volatility, RMSE/CRPS bar charts, training convergence, forecast overlays, prediction intervals, PIT histograms, entropy index, VaR timeline, SHAP importance)
- A final consolidated results summary printed at the end of the script

## Notes & Caveats

- `getSymbols()` requires an active internet connection and will fail if Yahoo Finance's API changes or rate-limits requests.
- Neural network training uses `set.seed()` calls, but exact reproducibility across machines/TensorFlow versions is not guaranteed due to backend nondeterminism.
- The GARCH-MIDAS benchmark is a variance-only model (zero conditional mean assumption).
- SHAP explainability (Section 17) uses `fastshap::explain()` with `feature_names` derived directly from `colnames(x_train)` — this must match the lag-augmented feature set produced in Section 5, not the pre-lag `model_df`.

## License

*(Add a license — e.g. MIT, Apache 2.0 — appropriate for your GitHub repository. A placeholder MIT license is included in `LICENSE`; update the copyright holder and year.)*
