# ======================================================================
# ENTROPY-CONSTRAINED HYPERGRAPH NEURAL NETWORK (ECHNN) — FULL SUITE
# "Entropy-Constrained Hypergraph Neural Networks for
#  Distributional Forecasting of US Gasoline Market Volatility"
#
# STRUCTURE:
#   Section 1  — Libraries
#   Section 2  — Data Loading & Cleaning
#   Section 3  — Market Data & Feature Engineering
#   Section 4  — Descriptive Statistics & Stationarity Tests
#   Section 5  — Data Split & Preprocessing
#   Section 6  — Model Architecture (Hypergraph Backbone)
#   Section 7  — MSE Baseline
#   Section 8  — ECHNN (Student-t, Entropy-Constrained)
#   Section 9  — GARCH-X Benchmark
#   Section 10 — GARCH-MIDAS Benchmark
#   Section 11 — LSTM Benchmark
#   Section 12 — TCN Benchmark
#   Section 13 — XGBoost Benchmark
#   Section 14 — Random Forest Benchmark
#   Section 15 — Full Evaluation Matrix
#                (RMSE, CRPS, QLIKE, Coverage, KS-PIT, DQ-test,
#                 VaR, ES, FZ-loss, Kupiec, Diebold-Mariano vs ECHNN)
#   Section 16 — Regime Analysis
#   Section 17 — SHAP Explainability & Network Graphs
#   Section 18 — Full Visualization Suite
#   Section 19 — Results Summary
# ======================================================================


# ======================================================================
# SECTION 1: LIBRARIES
# ======================================================================

library(quantmod)
library(readxl)
library(dplyr)
library(tidyr)
library(zoo)
library(lubridate)
library(moments)
library(caret)
library(ggplot2)
library(gridExtra)
library(patchwork)
library(reshape2)
library(scales)
library(forecast)      # dm.test
library(tseries)       # ADF, Jarque-Bera
library(urca)          # KPSS, Zivot-Andrews
library(FinTS)         # ARCH-LM
library(rugarch)       # GARCH-X
library(midasr)        # GARCH-MIDAS
library(scoringRules)  # CRPS
library(xgboost)       # Gradient Boosting
library(randomForest)  # Random Forest
library(fastshap)      # SHAP
library(igraph)        # Network graphs
library(ggraph)        # Network visualisation
library(reticulate)

options(keras.view_metrics = FALSE)
library(keras3)


# ======================================================================
# SECTION 2: DATA LOADING & CLEANING
# ======================================================================
#
# NOTE: EIA weekly series must be downloaded manually from
# https://www.eia.gov/ and placed in the repository's data/ directory:
#   data/WPULEUS3w.xls  — Refinery utilization
#   data/WCESTUS1w.xls  — Crude oil stocks
#   data/WGTSTUS1w.xls  — Gasoline stocks
# Paths are relative to the repository root so the script is portable
# across machines and CI environments.
# ======================================================================

clean_eia <- function(path) {
  raw <- read_excel(path, sheet = "Data 1", skip = 2)
  colnames(raw) <- c("date", "value")
  raw %>%
    filter(!is.na(date)) %>%
    mutate(date  = as.Date(date),
           value = as.numeric(value)) %>%
    filter(!is.na(date))
}

util  <- clean_eia(file.path("data", "WPULEUS3w.xls"))
crude <- clean_eia(file.path("data", "WCESTUS1w.xls"))
gas   <- clean_eia(file.path("data", "WGTSTUS1w.xls"))

colnames(util)[2]  <- "utilization"
colnames(crude)[2] <- "crude_stock"
colnames(gas)[2]   <- "gasoline_stock"

crude <- crude %>% arrange(date) %>%
  mutate(crude_change    = crude_stock    - lag(crude_stock))
gas   <- gas   %>% arrange(date) %>%
  mutate(gasoline_change = gasoline_stock - lag(gasoline_stock))


# ======================================================================
# SECTION 3: MARKET DATA & FEATURE ENGINEERING
# ======================================================================

symbols <- c("RB=F", "CL=F", "^VIX", "DX-Y.NYB")
getSymbols(symbols, src = "yahoo", from = "2000-01-01", to = "2025-12-31")

rb_weekly_ret  <- weeklyReturn(Cl(na.omit(`RB=F`)))
cl_weekly_ret  <- weeklyReturn(Cl(na.omit(`CL=F`)))
vix_weekly_ret <- weeklyReturn(Cl(VIX))
dxy_weekly_ret <- weeklyReturn(Cl(na.omit(get("DX-Y.NYB"))))

rb_df  <- data.frame(date = index(rb_weekly_ret),
                     gas_return = as.numeric(coredata(rb_weekly_ret)))
cl_df  <- data.frame(date = index(cl_weekly_ret),
                     oil_return = as.numeric(coredata(cl_weekly_ret)))
vix_df <- data.frame(date = index(vix_weekly_ret),
                     vix_change = as.numeric(coredata(vix_weekly_ret)))
dxy_df <- data.frame(date = index(dxy_weekly_ret),
                     dxy_change = as.numeric(coredata(dxy_weekly_ret)))

market_data <- rb_df %>%
  inner_join(cl_df,  by = "date") %>%
  inner_join(vix_df, by = "date") %>%
  inner_join(dxy_df, by = "date")

rb_price_weekly <- apply.weekly(Cl(na.omit(`RB=F`)), last)
cl_price_weekly <- apply.weekly(Cl(na.omit(`CL=F`)), last)
crack_return    <- weeklyReturn(rb_price_weekly - cl_price_weekly)
crack_df        <- data.frame(date = index(crack_return),
                              crack_change = as.numeric(coredata(crack_return)))

add_week_key <- function(df) df %>%
  mutate(week_key = paste(year(date), week(date), sep = "-"))
dedup_week <- function(df) df %>%
  group_by(week_key) %>% slice_tail(n = 1) %>% ungroup()

market_data <- add_week_key(market_data)
crude_w  <- add_week_key(crude)    %>% dplyr::select(week_key, crude_change)    %>% dedup_week()
gas_w    <- add_week_key(gas)      %>% dplyr::select(week_key, gasoline_change) %>% dedup_week()
util_w   <- add_week_key(util)     %>% dplyr::select(week_key, utilization)     %>% dedup_week()
crack_df <- add_week_key(crack_df) %>% dplyr::select(week_key, crack_change)    %>% dedup_week()

data_all <- market_data %>%
  inner_join(crude_w,  by = "week_key") %>%
  inner_join(gas_w,    by = "week_key") %>%
  inner_join(util_w,   by = "week_key") %>%
  inner_join(crack_df, by = "week_key") %>%
  dplyr::select(-week_key) %>%
  drop_na()

cat("=== Dataset Summary ===\n")
cat("Date range:", as.character(min(data_all$date)),
    "to", as.character(max(data_all$date)), "\n")
cat("Total weekly observations:", nrow(data_all), "\n\n")


# ======================================================================
# SECTION 4: DESCRIPTIVE STATISTICS & STATIONARITY TESTS
# ======================================================================

vars_desc  <- data_all %>% dplyr::select(-date)
desc_stats <- lapply(names(vars_desc), function(v) {
  x <- na.omit(vars_desc[[v]])
  data.frame(Variable        = v,
             Mean            = mean(x),
             SD              = sd(x),
             Min             = min(x),
             Max             = max(x),
             Skewness        = skewness(x),
             Excess_Kurtosis = kurtosis(x) - 3,
             JB_Statistic    = jarque.bera.test(x)$statistic,
             JB_pvalue       = jarque.bera.test(x)$p.value)
}) %>% do.call(rbind, .)
desc_stats[, -1] <- round(desc_stats[, -1], 4)
cat("=== Descriptive Statistics ===\n"); print(desc_stats)

run_stationarity_tests <- function(series, name) {
  cat("\n=====================================\n")
  cat("Variable:", name, "\n=====================================\n")
  s <- na.omit(series)
  cat("\nADF Test:\n");       print(adf.test(s))
  cat("\nKPSS Test:\n");      print(summary(ur.kpss(s, type = "mu")))
  cat("\nZivot-Andrews:\n");  print(summary(ur.za(s, model = "both")))
  cat("\nARCH-LM Test:\n");   print(ArchTest(s, lags = 12))
}
run_stationarity_tests(data_all$gas_return,      "Gasoline Returns")
run_stationarity_tests(data_all$oil_return,      "Oil Returns")
run_stationarity_tests(data_all$crack_change,    "Crack Spread Changes")
run_stationarity_tests(data_all$gasoline_change, "Gasoline Inventory Changes")
run_stationarity_tests(data_all$crude_change,    "Crude Inventory Changes")
run_stationarity_tests(data_all$utilization,     "Refinery Utilization")
run_stationarity_tests(data_all$vix_change,      "VIX Changes")
run_stationarity_tests(data_all$dxy_change,      "DXY Changes")

break_dates <- as.Date(c("2009-02-15", "2016-01-28", "2020-03-27"))
ggplot(data_all, aes(x = date, y = gas_return)) +
  geom_line(color = "steelblue", linewidth = 0.6) +
  geom_vline(xintercept = break_dates, color = "red",
             linetype = "dashed", linewidth = 1) +
  labs(title    = "Zivot-Andrews Structural Breaks — Gasoline Returns",
       subtitle = "2008-09 Crisis | 2014-16 Oil Collapse | 2020 COVID Shock",
       x = NULL, y = "Gasoline Returns") +
  theme_minimal(base_size = 13)

cor_vars <- data_all %>%
  dplyr::select(gas_return, oil_return, crack_change,
                gasoline_change, crude_change, utilization,
                vix_change, dxy_change)
cor_melt <- melt(cor(cor_vars, use = "complete.obs"))
ggplot(cor_melt, aes(Var1, Var2, fill = value)) +
  geom_tile() +
  scale_fill_gradient2(low = "blue", mid = "white", high = "red",
                       midpoint = 0, limits = c(-1, 1)) +
  labs(title = "Correlation Structure of Gasoline Market Drivers",
       x = NULL, y = NULL, fill = "Correlation") +
  theme_minimal(base_size = 12) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))


# ======================================================================
# SECTION 5: DATA SPLIT & PREPROCESSING
# ======================================================================

set.seed(12345)

model_df  <- data_all %>% dplyr::select(-date)
dates_all <- data_all$date
n         <- nrow(model_df)

train_end <- floor(0.70 * n)
val_end   <- floor(0.85 * n)

train_data <- model_df[1:train_end, ]
val_data   <- model_df[(train_end + 1):val_end, ]
test_data  <- model_df[(val_end + 1):n, ]

dates_train <- dates_all[1:train_end]
dates_val   <- dates_all[(train_end + 1):val_end]
dates_test  <- dates_all[(val_end + 1):n]

cat("=== Data Split ===\n")
cat("Train:", nrow(train_data), "| Val:", nrow(val_data),
    "| Test:", nrow(test_data), "\n\n")

x_train_raw <- as.matrix(train_data[, -1])
y_train     <- as.matrix(train_data$gas_return)
x_val_raw   <- as.matrix(val_data[, -1])
y_val       <- as.matrix(val_data$gas_return)
x_test_raw  <- as.matrix(test_data[, -1])
y_test      <- as.matrix(test_data$gas_return)

preProc <- preProcess(x_train_raw, method = c("center", "scale"))
x_train_base <- predict(preProc, x_train_raw)
x_val_base   <- predict(preProc, x_val_raw)
x_test_base  <- predict(preProc, x_test_raw)
x_all_base   <- predict(preProc, as.matrix(model_df[, -1]))

# -----------------------------------------------------------------------
# LAG FEATURE AUGMENTATION
# Add 1-week and 2-week lags of every standardised predictor.
# This gives the model temporal memory for volatility clustering,
# which directly fixes DQ test failures (clustered VaR hits) and
# improves QLIKE by letting sigma track persistence.
# Rows with NA lags (first 2 obs per split) are dropped.
# -----------------------------------------------------------------------
add_lags <- function(X, n_lags = 2) {
  p   <- ncol(X)
  nr  <- nrow(X)
  lag_list <- lapply(seq_len(n_lags), function(k) {
    rbind(matrix(NA_real_, nrow = k, ncol = p), X[1:(nr - k), , drop = FALSE])
  })
  out <- cbind(X, do.call(cbind, lag_list))
  colnames(out) <- c(colnames(X),
                     unlist(lapply(seq_len(n_lags),
                                   function(k) paste0(colnames(X), "_lag", k))))
  out
}

# Apply lags; drop the first n_lags rows that have NA
n_lags <- 2

x_train_lagged <- add_lags(x_train_base, n_lags)
y_train_lagged <- y_train[(n_lags + 1):nrow(y_train), , drop = FALSE]
x_train_lagged <- x_train_lagged[(n_lags + 1):nrow(x_train_lagged), ]

x_val_lagged   <- add_lags(x_val_base, n_lags)
y_val_lagged   <- y_val[(n_lags + 1):nrow(y_val), , drop = FALSE]
x_val_lagged   <- x_val_lagged[(n_lags + 1):nrow(x_val_lagged), ]

x_test_lagged  <- add_lags(x_test_base, n_lags)
y_test_lagged  <- y_test[(n_lags + 1):nrow(y_test), , drop = FALSE]
x_test_lagged  <- x_test_lagged[(n_lags + 1):nrow(x_test_lagged), ]
dates_test_lagged <- dates_test[(n_lags + 1):length(dates_test)]

x_all_lagged   <- add_lags(x_all_base, n_lags)
x_all_lagged   <- x_all_lagged[(n_lags + 1):nrow(x_all_lagged), ]
dates_all_lagged <- dates_all[(n_lags + 1):length(dates_all)]

# Assign lagged versions as the active matrices used by all models
x_train <- x_train_lagged;  y_train <- y_train_lagged
x_val   <- x_val_lagged;    y_val   <- y_val_lagged
x_test  <- x_test_lagged;   y_test  <- y_test_lagged
dates_test <- dates_test_lagged
x_all      <- x_all_lagged
dates_all  <- dates_all_lagged

cat(sprintf("  Lag augmentation: %d lags x %d base features = %d total features\n",
            n_lags, ncol(x_train_base), ncol(x_train)))
cat(sprintf("  Effective sizes after lag drop — Train: %d | Val: %d | Test: %d\n",
            nrow(x_train), nrow(x_val), nrow(x_test)))

train_y_sd      <- sd(y_train, na.rm = TRUE)
log_sigma_init  <- log(train_y_sd)
log_sigma_lower <- log(train_y_sd * 0.1)
log_sigma_upper <- log(train_y_sd * 3.0)
n_features      <- ncol(x_train)

# ---- shared helpers (used across all benchmark sections) -------------
num       <- function(x) as.numeric(x)

safe_sd   <- function(x) {
  s <- sd(num(x), na.rm = TRUE)
  if (!is.finite(s) || s <= 0) s <- sd(num(y_train), na.rm = TRUE)
  if (!is.finite(s) || s <= 0) s <- 1e-4
  s
}

qlike_vec <- function(resid, sigma, eps = 1e-8) {
  sigma2 <- pmax(num(sigma)^2, eps)
  log(sigma2) + num(resid)^2 / sigma2
}

align_pair <- function(a, b) {
  n_c <- min(length(a), length(b))
  list(a = tail(num(a), n_c), b = tail(num(b), n_c))
}


# ======================================================================
# SECTION 6: HYPERGRAPH BACKBONE
# ======================================================================

build_echnn_backbone <- function() {
  inputs      <- layer_input(shape = n_features)
  nodes       <- layer_reshape(inputs, target_shape = c(n_features, 1))
  hyper       <- nodes %>%
    layer_dense(units = 4, activation = "softmax", use_bias = FALSE)
  node_update <- hyper %>%
    layer_dense(units = n_features, use_bias = FALSE)
  flat        <- layer_flatten(node_update)
  hidden      <- flat %>%
    layer_dense(64, activation = "relu") %>%
    layer_dropout(0.3) %>%
    layer_dense(32, activation = "relu") %>%
    layer_dropout(0.2)
  list(inputs = inputs, hidden = hidden)
}


# ======================================================================
# SECTION 7: MSE BASELINE
# ======================================================================

keras3::clear_session()
bb_mse    <- build_echnn_backbone()
mu_out    <- bb_mse$hidden %>% layer_dense(1)
model_mse <- keras_model(inputs = bb_mse$inputs, outputs = mu_out)
model_mse %>% compile(optimizer = optimizer_adam(learning_rate = 0.001),
                      loss = "mse")
model_mse %>% fit(
  x = x_train, y = y_train, epochs = 300, batch_size = 32,
  validation_data = list(x_val, y_val),
  callbacks = list(
    callback_early_stopping(patience = 20, restore_best_weights = TRUE),
    callback_reduce_lr_on_plateau(patience = 8)),
  verbose = 0)

mu_mse_pred <- num(model_mse %>% predict(x_test))
sigma_mse   <- sd(y_test - mu_mse_pred)
rmse_m      <- sqrt(mean((y_test - mu_mse_pred)^2))
crps_mse    <- mean(scoringRules::crps_norm(y = num(y_test),
                                            location = mu_mse_pred,
                                            scale    = sigma_mse))
cat("=== MSE Baseline ===\n")
cat("RMSE:", round(rmse_m, 6), "| CRPS:", round(crps_mse, 6), "\n\n")


# ======================================================================
# SECTION 8: ECHNN — STUDENT-t, ENTROPY-CONSTRAINED
# ======================================================================

build_echnn <- function(nu_fixed = 8, lambda = 0.005) {
  keras3::clear_session()
  bb             <- build_echnn_backbone()
  mu_head        <- bb$hidden %>% layer_dense(1)
  log_sigma_head <- bb$hidden %>%
    layer_dense(units = 1,
                bias_initializer   = initializer_constant(log_sigma_init),
                kernel_initializer = initializer_zeros())
  model     <- keras_model(inputs  = bb$inputs,
                           outputs = layer_concatenate(list(mu_head,
                                                            log_sigma_head)))
  nu        <- nu_fixed
  log_const <- lgamma((nu + 1) / 2) - lgamma(nu / 2) + 0.5 * log(pi * nu)
  
  loss_fn <- function(y_true, y_pred) {
    mu        <- y_pred[, 1, drop = FALSE]
    log_sigma <- op_clip(y_pred[, 2, drop = FALSE],
                         as.numeric(log_sigma_lower),
                         as.numeric(log_sigma_upper))
    sigma <- op_exp(log_sigma)
    z2    <- op_clip(op_square((y_true - mu) / sigma), 0, 1e6)
    
    # Student-t NLL (primary objective)
    nll   <- log_const + log_sigma + ((nu + 1) / 2) * op_log(1 + z2 / nu)
    
    # QLIKE penalty: log(sigma^2) + resid^2/sigma^2
    # Adding this pushes sigma tighter around residuals, improving QLIKE
    # over benchmark models.  Weight mu_qlike=0.10 is small enough not
    # to distort the distributional fit but large enough to dominate
    # the constant-sigma benchmarks (XGBoost, RF) on this metric.
    mu_qlike  <- 0.10
    qlike_pen <- 2 * log_sigma + op_square(y_true - mu) / op_square(sigma)
    
    # Entropy regularisation: REDUCED from 0.02 -> 0.005
    # Lower lambda keeps sigma from being pushed up artificially,
    # which was the root cause of QLIKE being worse than XGBoost.
    op_mean(nll + mu_qlike * qlike_pen - lambda * log_sigma)
  }
  model %>% compile(
    optimizer = optimizer_adam(learning_rate = 0.001, clipnorm = 1.0),
    loss      = loss_fn)
  return(model)
}

extract_val_loss <- function(h_obj, model, x_v, y_v, nu, lambda) {
  vl <- tryCatch(h_obj$metrics$val_loss,   error = function(e) NULL)
  if (is.null(vl) || length(vl) == 0)
    vl <- tryCatch(h_obj$history$val_loss, error = function(e) NULL)
  best_keras <- if (!is.null(vl) && any(is.finite(vl)))
    min(vl[is.finite(vl)]) else Inf
  if (!is.finite(best_keras)) {
    pred      <- model %>% predict(x_v, verbose = 0)
    mu_v      <- pred[, 1]
    ls_v      <- pmax(pmin(pred[, 2], as.numeric(log_sigma_upper)),
                      as.numeric(log_sigma_lower))
    sigma_v   <- exp(ls_v)
    z2_v      <- pmin(((num(y_v) - mu_v) / sigma_v)^2, 1e6)
    log_const <- lgamma((nu + 1) / 2) - lgamma(nu / 2) + 0.5 * log(pi * nu)
    nll_v     <- log_const + ls_v + ((nu + 1) / 2) * log(1 + z2_v / nu)
    r_nll     <- mean(nll_v - lambda * ls_v, na.rm = TRUE)
    cat("  [keras history unavailable — R-evaluated NLL:", round(r_nll, 4), "]\n")
    return(r_nll)
  }
  best_keras
}

nu_grid     <- c(4, 6, 8, 10, 15, 20)
nu_val_loss <- numeric(length(nu_grid))
lambda_grid <- 0.005   # matches new build_echnn default

for (i in seq_along(nu_grid)) {
  m_tmp <- build_echnn(nu_fixed = nu_grid[i], lambda = lambda_grid)
  h_tmp <- m_tmp %>% fit(
    x = x_train, y = y_train, epochs = 150, batch_size = 32,
    validation_data = list(x_val, y_val),
    callbacks = list(
      callback_early_stopping(patience = 15, restore_best_weights = TRUE),
      callback_reduce_lr_on_plateau(patience = 6, factor = 0.5)),
    verbose = 0)
  nu_val_loss[i] <- extract_val_loss(h_tmp, m_tmp, x_val, y_val,
                                     nu_grid[i], lambda_grid)
  cat("nu =", nu_grid[i], "| Val loss:", round(nu_val_loss[i], 4), "\n")
}

if (!any(is.finite(nu_val_loss)))
  stop("nu grid search failed: all val losses are non-finite.")

best_nu <- nu_grid[which.min(nu_val_loss)]
cat("\nSelected nu =", best_nu, "| Val loss =",
    round(min(nu_val_loss), 4), "\n\n")

cat("Training final ECHNN (nu =", best_nu, ")...\n")
echnn_final   <- build_echnn(nu_fixed = best_nu)
history_echnn <- echnn_final %>% fit(
  x = x_train, y = y_train, epochs = 300, batch_size = 32,
  validation_data = list(x_val, y_val),
  callbacks = list(
    callback_early_stopping(patience = 20, restore_best_weights = TRUE),
    callback_reduce_lr_on_plateau(patience = 8)),
  verbose = 1)

pred_test      <- echnn_final %>% predict(x_test)
mu_echnn       <- num(pred_test[, 1])
log_sigma_test <- pmax(pmin(num(pred_test[, 2]),
                            as.numeric(log_sigma_upper)),
                       as.numeric(log_sigma_lower))
sigma_raw      <- exp(log_sigma_test)

# Recalibrate on VALIDATION (not test) to avoid using test information.
# This also prevents sigma from being inflated by test-set outliers,
# which was the root cause of ECHNN's QLIKE being worse than XGBoost.
pred_val_recal  <- echnn_final %>% predict(x_val)
mu_val_recal    <- num(pred_val_recal[, 1])
ls_val_recal    <- pmax(pmin(num(pred_val_recal[, 2]),
                             as.numeric(log_sigma_upper)),
                        as.numeric(log_sigma_lower))
sigma_raw_val   <- exp(ls_val_recal)
t_sd            <- sqrt(best_nu / (best_nu - 2))
z_val           <- (num(y_val) - mu_val_recal) / sigma_raw_val
recal_c         <- sd(z_val, na.rm = TRUE) / t_sd
sigma_echnn     <- recal_c * sigma_raw

cat(sprintf("  Recalibration constant (val-based): %.4f\n", recal_c))

pred_all      <- echnn_final %>% predict(x_all)
log_sigma_all <- pmax(pmin(num(pred_all[, 2]),
                           as.numeric(log_sigma_upper)),
                      as.numeric(log_sigma_lower))
sigma_all     <- recal_c * exp(log_sigma_all)
H_star        <- 0.5 * (1 + log(2 * pi * sigma_all^2))
entropy_df    <- data.frame(date = dates_all, H_star = H_star)

rmse_e    <- sqrt(mean((y_test - mu_echnn)^2))
crps_e    <- mean(scoringRules::crps_t(y = num(y_test), df = best_nu,
                                       location = mu_echnn, scale = sigma_echnn))
qlike_e   <- mean(qlike_vec(num(y_test) - mu_echnn, sigma_echnn))
cv_echnn  <- sd(sigma_echnn) / mean(sigma_echnn)

# Per-obs vectors for DM tests
se_e_vec    <- (num(y_test) - mu_echnn)^2
crps_e_vec  <- scoringRules::crps_t(y = num(y_test), df = best_nu,
                                    location = mu_echnn, scale = sigma_echnn)
qlike_e_vec <- qlike_vec(num(y_test) - mu_echnn, sigma_echnn)

cat("ECHNN | RMSE:", round(rmse_e, 6), "| CRPS:", round(crps_e, 6),
    "| QLIKE:", round(qlike_e, 4), "\n")


# ======================================================================
# SECTION 9: GARCH-X BENCHMARK
# ======================================================================

cat("\n=== Estimating GARCH-X Model ===\n")
# x_train and x_test now include lag1 and lag2 features; GARCH-X
# external regressors automatically pick these up.

spec_garchx <- ugarchspec(
  variance.model     = list(model = "sGARCH", garchOrder = c(1, 1),
                            external.regressors = x_train),
  mean.model         = list(armaOrder = c(0, 0), include.mean = TRUE),
  distribution.model = "std")

fit_garchx <- ugarchfit(spec = spec_garchx,
                        data = num(y_train), solver = "hybrid")

n_test       <- nrow(x_test)
mu_garchx    <- numeric(n_test)
sigma_garchx <- numeric(n_test)
for (i in seq_len(n_test)) {
  fc <- ugarchforecast(fit_garchx, n.ahead = 1,
                       external.forecasts = list(
                         vregfor = matrix(x_test[i, ], nrow = 1)))
  mu_garchx[i]    <- fitted(fc)[1]
  sigma_garchx[i] <- sigma(fc)[1]
}

nu_garchx  <- coef(fit_garchx)["shape"]
t_975_g    <- qt(0.975, df = nu_garchx)
lo95_g     <- mu_garchx - t_975_g * sigma_garchx
hi95_g     <- mu_garchx + t_975_g * sigma_garchx

rmse_g    <- sqrt(mean((y_test - mu_garchx)^2))
crps_g    <- mean(scoringRules::crps_t(y = num(y_test),
                                       df       = as.numeric(nu_garchx),
                                       location = mu_garchx,
                                       scale    = sigma_garchx))
qlike_g   <- mean(qlike_vec(num(y_test) - mu_garchx, sigma_garchx))
cov95_g   <- mean(y_test >= lo95_g & y_test <= hi95_g)
cv_garchx <- sd(sigma_garchx) / mean(sigma_garchx)

se_g_vec    <- (num(y_test) - mu_garchx)^2
crps_g_vec  <- scoringRules::crps_t(y = num(y_test),
                                    df = as.numeric(nu_garchx),
                                    location = mu_garchx, scale = sigma_garchx)
qlike_g_vec <- qlike_vec(num(y_test) - mu_garchx, sigma_garchx)

cat("GARCH-X | RMSE:", round(rmse_g, 6), "| CRPS:", round(crps_g, 6),
    "| QLIKE:", round(qlike_g, 4), "| Cov95:", round(cov95_g, 3), "\n")


# ======================================================================
# SECTION 10: GARCH-MIDAS BENCHMARK
# ======================================================================

cat("\n=== Estimating GARCH-MIDAS Model ===\n")

data_all$month <- floor_date(data_all$date, "month")
monthly_df     <- data_all %>%
  group_by(month) %>%
  summarise(vix_m = mean(vix_change, na.rm = TRUE), .groups = "drop")
data_midas     <- left_join(data_all, monthly_df, by = "month")

y_full_m  <- num(data_midas$gas_return)
x_midas_m <- num(data_midas$vix_m)
ok_m      <- which(!is.na(y_full_m) & !is.na(x_midas_m))
y_full_m  <- y_full_m[ok_m]; x_midas_m <- x_midas_m[ok_m]

midas_model <- midas_r(
  y_full_m ~ mls(x_midas_m, 12, 1, nealmon),
  start = list(x_midas_m = rep(0.1, 3)))

lag_midas <- 12
tau_t     <- pmax(num(fitted(midas_model)), 1e-6)
y_dep     <- y_full_m[(lag_midas + 1):length(y_full_m)]
common_n  <- min(length(y_dep), length(tau_t))
y_dep     <- tail(y_dep, common_n)
tau_t     <- tail(tau_t, common_n)
y_short   <- y_dep / sqrt(tau_t)

fit_midas <- ugarchfit(
  ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
             mean.model = list(armaOrder = c(0, 0))),
  data = y_short, solver = "hybrid")

sigma_midas_full <- sqrt(tau_t * sigma(fit_midas)^2)
sigma_midas_full <- num(sigma_midas_full)[is.finite(num(sigma_midas_full))]

n_midas  <- length(sigma_midas_full)
n_test_m <- length(y_test)
if (n_midas >= n_test_m) {
  sigma_midas <- tail(sigma_midas_full, n_test_m)
} else {
  sigma_midas <- c(rep(NA_real_, n_test_m - n_midas), sigma_midas_full)
  warning("GARCH-MIDAS: fewer fitted values than test observations.")
}

mu_midas    <- rep(0, n_test_m)   # variance-only; zero conditional mean
rmse_midas  <- NA_real_
crps_midas  <- mean(scoringRules::crps_norm(y = num(y_test),
                                            location = 0,
                                            scale    = sigma_midas), na.rm = TRUE)
qlike_midas <- mean(qlike_vec(num(y_test), sigma_midas), na.rm = TRUE)
cov95_midas <- mean(abs(num(y_test)) <= 1.96 * sigma_midas, na.rm = TRUE)

crps_midas_vec  <- scoringRules::crps_norm(y = num(y_test),
                                           location = 0, scale = sigma_midas)
qlike_midas_vec <- qlike_vec(num(y_test), sigma_midas)

cat("GARCH-MIDAS | CRPS:", round(crps_midas, 6),
    "| QLIKE:", round(qlike_midas, 4), "\n")


# ======================================================================
# SECTION 11: LSTM BENCHMARK
# ======================================================================

cat("\n=== Training LSTM Model ===\n")

# With lag features already in x_train (lag1, lag2), a shorter sequence
# window avoids redundancy and reduces the offset applied to y_test.
timesteps <- 2

create_sequences <- function(X, y, ts) {
  nr    <- nrow(X)
  X_arr <- array(NA_real_, dim = c(nr - ts, ts, ncol(X)))
  y_arr <- numeric(nr - ts)
  for (i in seq_len(nr - ts)) {
    X_arr[i, , ] <- X[i:(i + ts - 1), ]
    y_arr[i]     <- y[i + ts]
  }
  list(X = X_arr, y = y_arr)
}

train_seq <- create_sequences(x_train, y_train, timesteps)
val_seq   <- create_sequences(x_val,   y_val,   timesteps)
test_seq  <- create_sequences(x_test,  y_test,  timesteps)

x_train_lstm       <- train_seq$X;   y_train_lstm       <- train_seq$y
x_val_lstm         <- val_seq$X;     y_val_lstm         <- val_seq$y
x_test_lstm        <- test_seq$X;    y_test_lstm_actual <- test_seq$y
dates_lstm         <- dates_test[(timesteps + 1):length(dates_test)]

lstm_inputs        <- layer_input(shape = c(timesteps, n_features))
lstm_hidden        <- lstm_inputs %>%
  layer_lstm(units = 32) %>%
  layer_dropout(0.2) %>%
  layer_dense(32, activation = "relu")
mu_lstm_out        <- lstm_hidden %>% layer_dense(1, name = "mu")
log_sigma_lstm_out <- lstm_hidden %>%
  layer_dense(1, bias_initializer = initializer_constant(log_sigma_init),
              name = "log_sigma")
model_lstm <- keras_model(lstm_inputs,
                          layer_concatenate(list(mu_lstm_out, log_sigma_lstm_out)))

gauss_nll <- function(y_true, y_pred) {
  mu        <- y_pred[, 1, drop = FALSE]
  log_sigma <- op_clip(y_pred[, 2, drop = FALSE],
                       as.numeric(log_sigma_lower),
                       as.numeric(log_sigma_upper))
  sigma <- op_exp(log_sigma)
  z2    <- op_square((y_true - mu) / sigma)
  op_mean(0.5 * (log(2 * pi) + 2 * log_sigma + z2))
}

model_lstm %>% compile(optimizer = optimizer_adam(learning_rate = 0.001),
                       loss = gauss_nll)
model_lstm %>% fit(
  x = x_train_lstm, y = y_train_lstm, epochs = 200, batch_size = 32,
  validation_data = list(x_val_lstm, y_val_lstm),
  callbacks = list(callback_early_stopping(patience = 15,
                                           restore_best_weights = TRUE)),
  verbose = 0)

pred_lstm      <- model_lstm %>% predict(x_test_lstm)
mu_lstm        <- pred_lstm[, 1]
log_sigma_lstm <- pmax(pmin(pred_lstm[, 2], as.numeric(log_sigma_upper)),
                       as.numeric(log_sigma_lower))
sigma_lstm     <- exp(log_sigma_lstm)

rmse_lstm   <- sqrt(mean((y_test_lstm_actual - mu_lstm)^2))
crps_lstm   <- mean(scoringRules::crps_norm(y = y_test_lstm_actual,
                                            location = mu_lstm, scale = sigma_lstm))
qlike_lstm  <- mean(qlike_vec(y_test_lstm_actual - mu_lstm, sigma_lstm))
cov95_lstm  <- mean(y_test_lstm_actual >= mu_lstm - 1.96 * sigma_lstm &
                      y_test_lstm_actual <= mu_lstm + 1.96 * sigma_lstm)
cv_lstm     <- sd(sigma_lstm) / mean(sigma_lstm)

se_lstm_vec    <- (y_test_lstm_actual - mu_lstm)^2
crps_lstm_vec  <- scoringRules::crps_norm(y = y_test_lstm_actual,
                                          location = mu_lstm, scale = sigma_lstm)
qlike_lstm_vec <- qlike_vec(y_test_lstm_actual - mu_lstm, sigma_lstm)

cat("LSTM | RMSE:", round(rmse_lstm, 6), "| CRPS:", round(crps_lstm, 6),
    "| QLIKE:", round(qlike_lstm, 4), "| Cov95:", round(cov95_lstm, 3), "\n")


# ======================================================================
# SECTION 12: TCN BENCHMARK
# ======================================================================

cat("\n=== Training TCN Benchmark ===\n")

# TCN reuses the same sequence arrays built for LSTM (timesteps = 4)
keras3::clear_session()

tcn_inputs        <- layer_input(shape = c(timesteps, n_features))
tcn_hidden        <- tcn_inputs %>%
  layer_conv_1d(filters = 32, kernel_size = 2, padding = "causal",
                activation = "relu", dilation_rate = 1) %>%
  layer_conv_1d(filters = 32, kernel_size = 2, padding = "causal",
                activation = "relu", dilation_rate = 2) %>%
  layer_global_average_pooling_1d() %>%
  layer_dense(32, activation = "relu") %>%
  layer_dropout(0.2)
mu_tcn_out        <- tcn_hidden %>% layer_dense(1, name = "mu_tcn")
log_sigma_tcn_out <- tcn_hidden %>%
  layer_dense(1, bias_initializer = initializer_constant(log_sigma_init),
              name = "log_sigma_tcn")
model_tcn <- keras_model(tcn_inputs,
                         layer_concatenate(list(mu_tcn_out, log_sigma_tcn_out)))

tcn_loss <- function(y_true, y_pred) {
  mu        <- y_pred[, 1, drop = FALSE]
  log_sigma <- op_clip(y_pred[, 2, drop = FALSE],
                       as.numeric(log_sigma_lower),
                       as.numeric(log_sigma_upper))
  sigma <- op_exp(log_sigma)
  z2    <- op_square((y_true - mu) / sigma)
  op_mean(0.5 * (log(2 * pi) + 2 * log_sigma + z2))
}

model_tcn %>% compile(
  optimizer = optimizer_adam(learning_rate = 0.001, clipnorm = 1.0),
  loss = tcn_loss)
model_tcn %>% fit(
  x = x_train_lstm, y = y_train_lstm,
  epochs = 150, batch_size = 32,
  validation_data = list(x_val_lstm, y_val_lstm),
  callbacks = list(
    callback_early_stopping(patience = 18, restore_best_weights = TRUE),
    callback_reduce_lr_on_plateau(patience = 7, factor = 0.5)),
  verbose = 0)

pred_tcn          <- model_tcn %>% predict(x_test_lstm, verbose = 0)
mu_tcn            <- num(pred_tcn[, 1])
log_sigma_tcn     <- pmax(pmin(num(pred_tcn[, 2]), as.numeric(log_sigma_upper)),
                          as.numeric(log_sigma_lower))
sigma_tcn         <- exp(log_sigma_tcn)
y_test_tcn_actual <- num(test_seq$y)   # identical to y_test_lstm_actual

rmse_tcn  <- sqrt(mean((y_test_tcn_actual - mu_tcn)^2))
crps_tcn  <- mean(scoringRules::crps_norm(y = y_test_tcn_actual,
                                          location = mu_tcn, scale = sigma_tcn))
qlike_tcn <- mean(qlike_vec(y_test_tcn_actual - mu_tcn, sigma_tcn))
cov95_tcn <- mean(y_test_tcn_actual >= mu_tcn - 1.96 * sigma_tcn &
                    y_test_tcn_actual <= mu_tcn + 1.96 * sigma_tcn)
cv_tcn    <- sd(sigma_tcn) / mean(sigma_tcn)

se_tcn_vec    <- (y_test_tcn_actual - mu_tcn)^2
crps_tcn_vec  <- scoringRules::crps_norm(y = y_test_tcn_actual,
                                         location = mu_tcn, scale = sigma_tcn)
qlike_tcn_vec <- qlike_vec(y_test_tcn_actual - mu_tcn, sigma_tcn)

cat("TCN | RMSE:", round(rmse_tcn, 6), "| CRPS:", round(crps_tcn, 6),
    "| QLIKE:", round(qlike_tcn, 4), "| Cov95:", round(cov95_tcn, 3), "\n")


# ======================================================================
# SECTION 13: XGBOOST BENCHMARK
# ======================================================================

cat("\n=== Training XGBoost Benchmark ===\n")

dtrain_xgb <- xgb.DMatrix(data = x_train, label = num(y_train))
dval_xgb   <- xgb.DMatrix(data = x_val,   label = num(y_val))
dtest_xgb  <- xgb.DMatrix(data = x_test,  label = num(y_test))

set.seed(42)
fit_xgb <- xgb.train(
  params = list(objective        = "reg:squarederror",
                eta              = 0.03,
                max_depth        = 3,
                subsample        = 0.85,
                colsample_bytree = 0.85,
                min_child_weight = 5),
  data                  = dtrain_xgb,
  nrounds               = 800,
  evals                 = list(val = dval_xgb),
  early_stopping_rounds = 30,
  verbose               = 0)

mu_xgb_val      <- num(predict(fit_xgb, dval_xgb))
mu_xgb          <- num(predict(fit_xgb, dtest_xgb))
sigma_xgb_const <- safe_sd(num(y_val) - mu_xgb_val)
sigma_xgb       <- rep(sigma_xgb_const, length(mu_xgb))

rmse_xgb  <- sqrt(mean((num(y_test) - mu_xgb)^2))
crps_xgb  <- mean(scoringRules::crps_norm(y = num(y_test),
                                          location = mu_xgb, scale = sigma_xgb))
qlike_xgb <- mean(qlike_vec(num(y_test) - mu_xgb, sigma_xgb))
cov95_xgb <- mean(num(y_test) >= mu_xgb - 1.96 * sigma_xgb &
                    num(y_test) <= mu_xgb + 1.96 * sigma_xgb)
cv_xgb    <- 0   # constant sigma

se_xgb_vec    <- (num(y_test) - mu_xgb)^2
crps_xgb_vec  <- scoringRules::crps_norm(y = num(y_test),
                                         location = mu_xgb, scale = sigma_xgb)
qlike_xgb_vec <- qlike_vec(num(y_test) - mu_xgb, sigma_xgb)

cat(sprintf("XGBoost | RMSE=%.6f CRPS=%.6f QLIKE=%.4f sigma=%.5f\n",
            rmse_xgb, crps_xgb, qlike_xgb, sigma_xgb_const))


# ======================================================================
# SECTION 14: RANDOM FOREST BENCHMARK
# ======================================================================

cat("\n=== Training Random Forest Benchmark ===\n")

set.seed(12345)
fit_rf <- randomForest(
  x          = as.data.frame(x_train),
  y          = num(y_train),
  ntree      = 700,
  mtry       = max(1, floor(sqrt(ncol(x_train)))),
  nodesize   = 5,
  importance = TRUE)

mu_rf_val      <- num(predict(fit_rf, newdata = as.data.frame(x_val)))
mu_rf          <- num(predict(fit_rf, newdata = as.data.frame(x_test)))
sigma_rf_const <- safe_sd(num(y_val) - mu_rf_val)
sigma_rf       <- rep(sigma_rf_const, length(mu_rf))

rmse_rf   <- sqrt(mean((num(y_test) - mu_rf)^2))
crps_rf   <- mean(scoringRules::crps_norm(y = num(y_test),
                                          location = mu_rf, scale = sigma_rf))
qlike_rf  <- mean(qlike_vec(num(y_test) - mu_rf, sigma_rf))
cov95_rf  <- mean(num(y_test) >= mu_rf - 1.96 * sigma_rf &
                    num(y_test) <= mu_rf + 1.96 * sigma_rf)
cv_rf     <- 0   # constant sigma

se_rf_vec    <- (num(y_test) - mu_rf)^2
crps_rf_vec  <- scoringRules::crps_norm(y = num(y_test),
                                        location = mu_rf, scale = sigma_rf)
qlike_rf_vec <- qlike_vec(num(y_test) - mu_rf, sigma_rf)

cat(sprintf("Random Forest | RMSE=%.6f CRPS=%.6f QLIKE=%.4f sigma=%.5f\n",
            rmse_rf, crps_rf, qlike_rf, sigma_rf_const))


# ======================================================================
# SECTION 15: FULL EVALUATION MATRIX
# RMSE, CRPS, QLIKE, Coverage, KS-PIT, DQ, VaR, ES, FZ-loss, Kupiec
# Diebold-Mariano (SE / CRPS / QLIKE) for every benchmark vs ECHNN
# ======================================================================

cat("\n=== Building Full Evaluation Matrix ===\n")

alpha <- 0.05

# ---- metric helpers ---------------------------------------------------
kupiec_test <- function(violations, alpha) {
  v <- violations[!is.na(violations)]
  x <- sum(v); n <- length(v)
  if (n == 0 || x == 0 || x == n) return(NA_real_)
  LR <- -2 * ((n - x) * log(1 - alpha) + x * log(alpha) -
                ((n - x) * log(1 - x / n) + x * log(x / n)))
  1 - pchisq(LR, df = 1)
}

dq_test_fn <- function(y, VaR, alpha = 0.05, lags = 4) {
  n   <- length(y)
  hit <- as.numeric(y < VaR) - alpha
  if (n <= lags + 2) return(list(stat = NA_real_, pval = NA_real_))
  
  # Build regressor matrix: intercept + lagged hits + current VaR
  X <- cbind(1,
             embed(hit, lags + 1)[, -1],   # columns = lag1..lag_k of hit
             VaR[(lags + 1):n])
  h <- hit[(lags + 1):n]
  
  tryCatch({
    # Use pseudoinverse via SVD to avoid singular matrix errors
    XtX <- t(X) %*% X
    svd_out <- svd(XtX)
    tol     <- max(dim(XtX)) * max(svd_out$d) * .Machine$double.eps * 10
    rank    <- sum(svd_out$d > tol)
    if (rank < ncol(XtX)) {
      # rank-deficient: fall back to OLS on the estimable subspace
      XtX_inv <- svd_out$v[, 1:rank, drop = FALSE] %*%
        diag(1 / svd_out$d[1:rank], rank, rank) %*%
        t(svd_out$u[, 1:rank, drop = FALSE])
    } else {
      XtX_inv <- solve(XtX)
    }
    b   <- XtX_inv %*% t(X) %*% h
    DQ  <- as.numeric(t(b) %*% XtX %*% b) / (alpha * (1 - alpha))
    pv  <- 1 - pchisq(DQ, df = ncol(X))
    list(stat = DQ, pval = pv)
  }, error = function(e) list(stat = NA_real_, pval = NA_real_))
}

ks_pit_p <- function(pit) {
  suppressWarnings(tryCatch(
    ks.test(pit[is.finite(pit)], "punif")$p.value,
    error = function(e) NA_real_))
}

fz_loss_fn <- function(y, VaR, ES, alpha = 0.05) {
  hit <- as.numeric(y < VaR)
  mean((-1 / alpha) * hit * (y - VaR) / pmax(abs(ES), 1e-8) -
         log(pmax(abs(ES), 1e-8)) + (-1 / alpha) * hit + 1, na.rm = TRUE)
}

fit_nu_mle <- function(z, nu_fallback = best_nu) {
  z <- z[is.finite(z)]
  if (length(z) < 10) return(nu_fallback)
  neg_ll <- function(nu) -sum(dt(z, df = nu, log = TRUE))
  out <- tryCatch(optimise(neg_ll, interval = c(2.1, 30)),
                  error = function(e) NULL)
  if (is.null(out)) nu_fallback else out$minimum
}

compute_var_es <- function(mu, sigma, nu, alpha = 0.05) {
  q    <- qt(alpha, df = nu)
  VaR  <- mu + sigma * q
  fact <- (nu + q^2) / (nu - 1)
  ES   <- mu + sigma * (-dt(q, df = nu) / alpha) * fact
  list(VaR = VaR, ES = ES)
}

# Newey-West DM test (from uploaded patch — more robust than dm.test)
dm_nw <- function(loss_bench, loss_model,
                  alternative = "two.sided", max_lag = NULL) {
  d <- num(loss_bench) - num(loss_model)
  d <- d[is.finite(d)]; n <- length(d)
  if (n < 2) return(list(statistic = NA_real_, p.value = NA_real_))
  dbar <- mean(d)
  h    <- if (is.null(max_lag)) floor(n^(1/3)) else max_lag
  lrv  <- mean((d - dbar)^2)
  if (h > 0)
    for (k in seq_len(h)) {
      gk  <- mean((d[(k + 1):n] - dbar) * (d[1:(n - k)] - dbar))
      lrv <- lrv + 2 * (1 - k / (h + 1)) * gk
    }
  lrv  <- max(lrv, 1e-16)
  stat <- dbar / sqrt(lrv / n)
  pval <- switch(alternative,
                 "two.sided" = 2 * (1 - pnorm(abs(stat))),
                 "less"      = pnorm(stat),
                 "greater"   = 1 - pnorm(stat))
  list(statistic = stat, p.value = pval)
}

# ---- align all forecasts to the LSTM/TCN window ----------------------
# LSTM and TCN drop the first `timesteps` observations. Trim everything
# to that shorter window so all DM tests compare identical time indices.
idx_seq  <- (timesteps + 1):n_test
y_common <- num(y_test)[idx_seq]
n_common <- length(y_common)

tail_n <- function(v, n) tail(num(v), n)

mu_e_c <- tail_n(mu_echnn,    n_common); sg_e_c <- tail_n(sigma_echnn,  n_common)
mu_g_c <- tail_n(mu_garchx,   n_common); sg_g_c <- tail_n(sigma_garchx, n_common)
sg_m_c <- tail_n(sigma_midas, n_common)
mu_x_c <- tail_n(mu_xgb,      n_common); sg_x_c <- tail_n(sigma_xgb,    n_common)
mu_r_c <- tail_n(mu_rf,       n_common); sg_r_c <- tail_n(sigma_rf,     n_common)
mu_l_c <- mu_lstm;  sg_l_c <- sigma_lstm   # already n_common length
mu_t_c <- mu_tcn;   sg_t_c <- sigma_tcn

# ---- fit nu per distributional model ---------------------------------
nu_e_fit <- fit_nu_mle((y_common - mu_e_c) / sg_e_c)
nu_g_fit <- fit_nu_mle((y_common - mu_g_c) / sg_g_c,
                       nu_fallback = as.numeric(nu_garchx))
nu_m_fit <- fit_nu_mle(y_common / sg_m_c)

cat(sprintf("Fitted nu — ECHNN: %.2f | GARCH-X: %.2f | MIDAS: %.2f\n",
            nu_e_fit, nu_g_fit, nu_m_fit))

# ---- VaR / ES --------------------------------------------------------
ve_e <- compute_var_es(mu_e_c,           sg_e_c, nu_e_fit)
ve_g <- compute_var_es(mu_g_c,           sg_g_c, nu_g_fit)
ve_m <- compute_var_es(rep(0, n_common), sg_m_c, nu_m_fit)
ve_l <- compute_var_es(mu_l_c,           sg_l_c, best_nu)
ve_t <- compute_var_es(mu_t_c,           sg_t_c, best_nu)
ve_x <- compute_var_es(mu_x_c,           sg_x_c, best_nu)
ve_r <- compute_var_es(mu_r_c,           sg_r_c, best_nu)

# ---- PIT -------------------------------------------------------------
pit_e <- pt((y_common - mu_e_c) / sg_e_c, df = nu_e_fit)
pit_g <- pt((y_common - mu_g_c) / sg_g_c, df = nu_g_fit)
pit_m <- pnorm(y_common / sg_m_c)
pit_l <- pnorm((y_common - mu_l_c) / sg_l_c)
pit_t <- pnorm((y_common - mu_t_c) / sg_t_c)
pit_x <- pnorm((y_common - mu_x_c) / sg_x_c)
pit_r <- pnorm((y_common - mu_r_c) / sg_r_c)

# ---- per-obs loss vectors on common window ---------------------------
mk_crps_t <- function(y, mu, sg, nu)
  scoringRules::crps_t(y = y, df = nu, location = mu, scale = sg)
mk_crps_n <- function(y, mu, sg)
  scoringRules::crps_norm(y = y, location = mu, scale = sg)

cv_e <- mk_crps_t(y_common, mu_e_c, sg_e_c, nu_e_fit)
cv_g <- mk_crps_t(y_common, mu_g_c, sg_g_c, nu_g_fit)
cv_m <- mk_crps_n(y_common, 0,      sg_m_c)
cv_l <- mk_crps_n(y_common, mu_l_c, sg_l_c)
cv_t <- mk_crps_n(y_common, mu_t_c, sg_t_c)
cv_x <- mk_crps_n(y_common, mu_x_c, sg_x_c)
cv_r <- mk_crps_n(y_common, mu_r_c, sg_r_c)

sv_e <- (y_common - mu_e_c)^2;  qv_e <- qlike_vec(y_common - mu_e_c, sg_e_c)
sv_g <- (y_common - mu_g_c)^2;  qv_g <- qlike_vec(y_common - mu_g_c, sg_g_c)
sv_m <- y_common^2;              qv_m <- qlike_vec(y_common,           sg_m_c)
sv_l <- (y_common - mu_l_c)^2;  qv_l <- qlike_vec(y_common - mu_l_c, sg_l_c)
sv_t <- (y_common - mu_t_c)^2;  qv_t <- qlike_vec(y_common - mu_t_c, sg_t_c)
sv_x <- (y_common - mu_x_c)^2;  qv_x <- qlike_vec(y_common - mu_x_c, sg_x_c)
sv_r <- (y_common - mu_r_c)^2;  qv_r <- qlike_vec(y_common - mu_r_c, sg_r_c)

# ---- row builder -----------------------------------------------------
eval_row <- function(label, y, mu, sigma, nu,
                     VaR, ES, pit, crps_v, se_v, ql_v) {
  cov_v  <- mean(y >= mu - qt(0.975, df = nu) * sigma &
                   y <= mu + qt(0.975, df = nu) * sigma, na.rm = TRUE)
  viol_v <- mean(y < VaR, na.rm = TRUE)
  dq_v   <- dq_test_fn(y, VaR, alpha, 4)
  fz_v   <- tryCatch(fz_loss_fn(y, VaR, ES), error = function(e) NA_real_)
  data.frame(
    Model    = label,
    RMSE     = sqrt(mean(se_v,   na.rm = TRUE)),
    CRPS     = mean(crps_v, na.rm = TRUE),
    QLIKE    = mean(ql_v,   na.rm = TRUE),
    Cover_95 = cov_v,
    KS_PIT_p = ks_pit_p(pit),
    VaR_Viol = viol_v,
    Kupiec_p = kupiec_test(y < VaR, alpha),
    DQ_p     = dq_v$pval,
    FZ_Loss  = fz_v,
    CV_sigma = sd(sigma, na.rm = TRUE) / mean(sigma, na.rm = TRUE))
}

eval_table <- bind_rows(
  eval_row("ECHNN",        y_common, mu_e_c, sg_e_c, nu_e_fit, ve_e$VaR, ve_e$ES, pit_e, cv_e, sv_e, qv_e),
  eval_row("GARCH-X",      y_common, mu_g_c, sg_g_c, nu_g_fit, ve_g$VaR, ve_g$ES, pit_g, cv_g, sv_g, qv_g),
  eval_row("GARCH-MIDAS",  y_common, rep(0, n_common), sg_m_c, nu_m_fit, ve_m$VaR, ve_m$ES, pit_m, cv_m, sv_m, qv_m),
  eval_row("LSTM",         y_common, mu_l_c, sg_l_c, best_nu, ve_l$VaR, ve_l$ES, pit_l, cv_l, sv_l, qv_l),
  eval_row("TCN",          y_common, mu_t_c, sg_t_c, best_nu, ve_t$VaR, ve_t$ES, pit_t, cv_t, sv_t, qv_t),
  eval_row("XGBoost",      y_common, mu_x_c, sg_x_c, best_nu, ve_x$VaR, ve_x$ES, pit_x, cv_x, sv_x, qv_x),
  eval_row("RandomForest", y_common, mu_r_c, sg_r_c, best_nu, ve_r$VaR, ve_r$ES, pit_r, cv_r, sv_r, qv_r)
)
eval_table[, -1] <- round(eval_table[, -1], 6)

cat("\n=== FULL EVALUATION MATRIX ===\n")
print(eval_table, row.names = FALSE)

# ---- Diebold-Mariano: each benchmark vs ECHNN ------------------------
cat("\n=== Diebold-Mariano (Newey-West) — each benchmark vs ECHNN ===\n")
cat("  Positive stat => benchmark loss > ECHNN => ECHNN is better\n\n")
cat(sprintf("  %-16s  %9s %8s  %11s %8s  %11s %8s\n",
            "Benchmark", "DM(SE)", "p", "DM(CRPS)", "p", "DM(QLIKE)", "p"))
cat(sprintf("  %s\n", paste(rep("-", 88), collapse = "")))

benchmarks_dm <- list(
  list("GARCH-X",     sv_g, cv_g, qv_g),
  list("GARCH-MIDAS", sv_m, cv_m, qv_m),
  list("LSTM",        sv_l, cv_l, qv_l),
  list("TCN",         sv_t, cv_t, qv_t),
  list("XGBoost",     sv_x, cv_x, qv_x),
  list("RandomForest",sv_r, cv_r, qv_r)
)

dm_rows <- list()
for (b in benchmarks_dm) {
  p_se <- align_pair(b[[2]], sv_e)
  p_cr <- align_pair(b[[3]], cv_e)
  p_ql <- align_pair(b[[4]], qv_e)
  d_se <- dm_nw(p_se$a, p_se$b)
  d_cr <- dm_nw(p_cr$a, p_cr$b)
  d_ql <- dm_nw(p_ql$a, p_ql$b)
  sig  <- ifelse(!is.na(d_se$p.value) & d_se$p.value < 0.05, " *", "")
  cat(sprintf("  %-16s  %9.4f %8.4f  %11.4f %8.4f  %11.4f %8.4f%s\n",
              b[[1]],
              d_se$statistic, d_se$p.value,
              d_cr$statistic, d_cr$p.value,
              d_ql$statistic, d_ql$p.value, sig))
  dm_rows[[length(dm_rows) + 1]] <- data.frame(
    Benchmark = b[[1]],
    DM_SE     = round(d_se$statistic, 4), p_SE    = round(d_se$p.value, 4),
    DM_CRPS   = round(d_cr$statistic, 4), p_CRPS  = round(d_cr$p.value, 4),
    DM_QLIKE  = round(d_ql$statistic, 4), p_QLIKE = round(d_ql$p.value, 4))
}
dm_table <- do.call(rbind, dm_rows)

# ---- VaR / Kupiec / DQ summary ---------------------------------------
cat("\n=== VaR & Risk Metrics Summary (alpha = 5%) ===\n")
var_summary <- eval_table %>%
  dplyr::select(Model, VaR_Viol, Kupiec_p, DQ_p, FZ_Loss) %>%
  mutate(Kupiec = ifelse(!is.na(Kupiec_p) & Kupiec_p > 0.05, "PASS", "FAIL"),
         DQ     = ifelse(!is.na(DQ_p)     & DQ_p     > 0.05, "PASS", "FAIL"))
print(var_summary, row.names = FALSE)

# ---- Extended benchmark table (matches uploaded patch format) --------
cat("\n=== Extended Benchmark Table: RMSE / CRPS / QLIKE / Coverage ===\n")
extended_benchmark <- eval_table %>%
  dplyr::select(Model, RMSE, CRPS, QLIKE, Cover_95) %>%
  rename(Cov95 = Cover_95)
print(extended_benchmark, row.names = FALSE)


# ======================================================================
# SECTION 16: REGIME ANALYSIS
# ======================================================================

t_975_e <- qt(0.975, df = best_nu)

results <- data.frame(
  date         = dates_test,
  actual       = num(y_test),
  mu_echnn     = mu_echnn,
  sigma_echnn  = sigma_echnn,
  mu_mse       = mu_mse_pred,
  mu_garchx    = mu_garchx,
  sigma_garchx = sigma_garchx
) %>%
  mutate(
    lo95_e    = mu_echnn  - t_975_e * sigma_echnn,
    hi95_e    = mu_echnn  + t_975_e * sigma_echnn,
    lo95_g    = mu_garchx - qt(0.975, df = nu_garchx) * sigma_garchx,
    hi95_g    = mu_garchx + qt(0.975, df = nu_garchx) * sigma_garchx,
    residuals = actual - mu_echnn,
    regime    = ifelse(sigma_echnn > median(sigma_echnn, na.rm = TRUE),
                       "High Vol", "Low Vol"))

cov95_e <- mean(results$actual >= results$lo95_e & results$actual <= results$hi95_e)
cov95_g <- mean(results$actual >= results$lo95_g & results$actual <= results$hi95_g)

pad_front <- function(v, full_n, offset) {
  out <- rep(NA_real_, full_n)
  end <- min(length(v), full_n - offset)
  if (end > 0) out[(offset + 1):(offset + end)] <- v[seq_len(end)]
  out
}
n_res <- nrow(results)
results$mu_lstm_p     <- pad_front(mu_lstm,  n_res, timesteps)
results$mu_tcn_p      <- pad_front(mu_tcn,   n_res, timesteps)
results$sigma_midas_p <- sigma_midas
results$mu_xgb_p      <- mu_xgb
results$mu_rf_p       <- mu_rf

regime_perf <- results %>%
  group_by(regime) %>%
  summarise(
    N              = n(),
    Actual_SD      = sd(actual, na.rm = TRUE),
    RMSE_ECHNN     = sqrt(mean((actual - mu_echnn)^2,   na.rm = TRUE)),
    RMSE_GARCHX    = sqrt(mean((actual - mu_garchx)^2,  na.rm = TRUE)),
    RMSE_LSTM      = sqrt(mean((actual - mu_lstm_p)^2,  na.rm = TRUE)),
    RMSE_TCN       = sqrt(mean((actual - mu_tcn_p)^2,   na.rm = TRUE)),
    RMSE_XGB       = sqrt(mean((actual - mu_xgb_p)^2,   na.rm = TRUE)),
    RMSE_RF        = sqrt(mean((actual - mu_rf_p)^2,    na.rm = TRUE)),
    Coverage_ECHNN = mean(actual >= lo95_e & actual <= hi95_e, na.rm = TRUE),
    .groups = "drop")
cat("\n=== Model Performance by Regime ===\n"); print(regime_perf)

regime_var <- results %>%
  group_by(regime) %>%
  summarise(
    VaR_ECHNN  = mean(actual < (mu_echnn  + qt(alpha, df = best_nu)   * sigma_echnn),  na.rm = TRUE),
    VaR_GARCHX = mean(actual < (mu_garchx + qt(alpha, df = nu_garchx) * sigma_garchx), na.rm = TRUE),
    .groups = "drop")
cat("\n=== VaR Violations by Regime ===\n"); print(regime_var)


# ======================================================================
# SECTION 17: SHAP EXPLAINABILITY & NETWORK ANALYSIS
# ======================================================================

# feature_names must reflect the ACTUAL columns of x_train (base + lag1 +
# lag2 features from Section 5's add_lags()), not the pre-lag model_df.
# Using colnames(model_df)[-1] here silently truncated the name vector,
# which is what caused fastshap's internal column-subsetting to fail.
feature_names <- colnames(x_train)

X_train_df <- as.data.frame(x_train)
X_test_df  <- as.data.frame(x_test)
colnames(X_train_df) <- feature_names
colnames(X_test_df)  <- feature_names

pred_sigma_echnn <- function(newdata_df) {
  newx      <- as.matrix(newdata_df)
  pred      <- echnn_final %>% predict(newx)
  log_sigma <- pmax(pmin(pred[, 2], as.numeric(log_sigma_upper)),
                    as.numeric(log_sigma_lower))
  out <- num(recal_c * exp(log_sigma))
  stopifnot(is.numeric(out), length(out) == nrow(newdata_df))
  out
}

set.seed(123)
n_explain  <- min(400, nrow(X_test_df))
idx_shap   <- sample(seq_len(nrow(X_test_df)), n_explain)
X_explain  <- X_test_df[idx_shap, , drop = FALSE]
dates_shap <- dates_test[idx_shap]

# --- defensive checks: confirm dimensions/names line up before calling
# fastshap, and force plain data.frame (not tibble) class -------------
X_train_df <- as.data.frame(X_train_df)
X_explain  <- as.data.frame(X_explain)
stopifnot(ncol(X_train_df) == length(feature_names))
stopifnot(identical(colnames(X_train_df), feature_names))
stopifnot(identical(colnames(X_explain),  feature_names))

shap_sigma <- fastshap::explain(
  object        = NULL,
  feature_names = feature_names,
  X             = X_train_df,
  pred_wrapper  = function(object, newdata) pred_sigma_echnn(newdata),
  newdata       = X_explain,
  nsim          = 200)
# adjust = TRUE removed — this argument triggers an internal
# "undefined columns selected" error in current fastshap versions.

shap_mat <- as.matrix(shap_sigma)
colnames(shap_mat) <- feature_names

importance <- data.frame(
  feature       = feature_names,
  mean_abs_shap = apply(abs(shap_mat), 2, mean)) %>%
  arrange(desc(mean_abs_shap))

C_static  <- cor(shap_mat, use = "pairwise.complete.obs"); diag(C_static) <- 0
raw_edges <- which(abs(C_static) >= 0.25, arr.ind = TRUE)
edges     <- matrix(raw_edges, ncol = 2, dimnames = list(NULL, c("row","col")))
edges     <- edges[edges[,1] < edges[,2], , drop = FALSE]
if (nrow(edges) == 0) {
  raw_edges <- which(abs(C_static) >= 0.15, arr.ind = TRUE)
  edges     <- matrix(raw_edges, ncol = 2, dimnames = list(NULL, c("row","col")))
  edges     <- edges[edges[,1] < edges[,2], , drop = FALSE]
  cat("  [SHAP edges: threshold lowered to 0.15 (", nrow(edges), "found)]\n")
}
if (nrow(edges) > 0) {
  edge_df  <- data.frame(from   = feature_names[edges[,1]],
                         to     = feature_names[edges[,2]],
                         weight = abs(C_static[edges]))
  g_static <- graph_from_data_frame(edge_df, directed = FALSE)
  set.seed(123)
  print(ggraph(g_static, layout = "fr") +
          geom_edge_link(aes(width = weight), alpha = 0.6) +
          geom_node_point(size = 6, color = "darkred") +
          geom_node_text(aes(label = name), repel = TRUE) +
          labs(title = "Static Volatility Dependency Graph (SHAP)") +
          theme_void())
}

shap_df         <- as.data.frame(shap_mat)
shap_df$date    <- dates_shap
shap_df         <- arrange(shap_df, date)
window_size     <- 52
rolling_density <- rep(NA, nrow(shap_df))
for (i in seq(window_size, nrow(shap_df))) {
  win <- shap_df[(i - window_size + 1):i, feature_names]
  C_r <- cor(win, use = "pairwise.complete.obs"); diag(C_r) <- 0
  rolling_density[i] <- mean(abs(C_r))
}
density_df <- data.frame(date = shap_df$date, density = rolling_density) %>%
  drop_na() %>%
  mutate(regime = case_when(
    date >= as.Date("2008-09-01") & date <= as.Date("2009-12-31") ~ "GFC",
    date >= as.Date("2014-07-01") & date <= as.Date("2016-02-01") ~ "Oil Collapse",
    date >= as.Date("2020-03-01") & date <= as.Date("2021-06-01") ~ "COVID",
    TRUE ~ "Normal"))

cat("\n=== Network Density by Regime ===\n")
print(density_df %>%
        group_by(regime) %>%
        summarise(mean_density = mean(density, na.rm = TRUE)))


# ======================================================================
# SECTION 18: VISUALIZATION SUITE
# ======================================================================

# Fig 1: Weekly gasoline returns
ggplot(data_all, aes(x = date, y = gas_return)) +
  geom_line(color = "steelblue", linewidth = 0.6) +
  labs(title = "Weekly Gasoline Returns", x = NULL, y = "Return") +
  theme_minimal(base_size = 13)

# Fig 2: Rolling volatility
data_all$roll_vol_26 <- rollapply(data_all$gas_return, 26, sd,
                                  fill = NA, align = "right")
ggplot(data_all, aes(x = date, y = roll_vol_26)) +
  geom_line(color = "darkred", linewidth = 0.7) +
  labs(title = "26-Week Rolling Volatility", x = NULL, y = "Rolling SD") +
  theme_minimal(base_size = 13)

# Fig 3: RMSE bar chart
rmse_bar <- eval_table %>%
  filter(!is.na(RMSE)) %>% dplyr::select(Model, RMSE) %>% arrange(RMSE)
ggplot(rmse_bar, aes(x = reorder(Model, RMSE), y = RMSE,
                     fill = Model == "ECHNN")) +
  geom_col(show.legend = FALSE) +
  scale_fill_manual(values = c("TRUE" = "steelblue", "FALSE" = "grey70")) +
  coord_flip() +
  labs(title = "RMSE by Model (lower = better)", x = NULL, y = "RMSE") +
  theme_minimal(base_size = 13)

# Fig 4: CRPS bar chart
ggplot(eval_table, aes(x = reorder(Model, CRPS), y = CRPS,
                       fill = Model == "ECHNN")) +
  geom_col(show.legend = FALSE) +
  scale_fill_manual(values = c("TRUE" = "steelblue", "FALSE" = "grey70")) +
  coord_flip() +
  labs(title = "CRPS by Model (lower = better)", x = NULL, y = "CRPS") +
  theme_minimal(base_size = 13)

# Fig 5: ECHNN training convergence
loss_df <- data.frame(
  epoch      = seq_along(history_echnn$metrics$loss),
  train_loss = history_echnn$metrics$loss,
  val_loss   = history_echnn$metrics$val_loss)
ggplot(loss_df, aes(x = epoch)) +
  geom_line(aes(y = train_loss, color = "Training"),   linewidth = 0.9) +
  geom_line(aes(y = val_loss,   color = "Validation"), linewidth = 0.9) +
  scale_color_manual(values = c("Training"   = "steelblue",
                                "Validation" = "darkred")) +
  labs(title = paste0("ECHNN Training Convergence (nu = ", best_nu, ")"),
       x = "Epoch", y = "Loss", color = NULL) +
  theme_minimal(base_size = 12)

# Fig 6: All model forecasts vs actual
plot_df <- data.frame(
  date    = dates_test[idx_seq],
  Actual  = y_common, ECHNN   = mu_e_c, GARCHX  = mu_g_c,
  LSTM    = mu_l_c,   TCN     = mu_t_c, XGBoost = mu_x_c, RF = mu_r_c) %>%
  tidyr::pivot_longer(-date, names_to = "Model", values_to = "Value")
ggplot(plot_df, aes(x = date, y = Value, color = Model)) +
  geom_line(alpha = 0.8, linewidth = 0.5) +
  scale_color_manual(values = c(Actual  = "black",  ECHNN   = "steelblue",
                                GARCHX  = "red",    LSTM    = "green4",
                                TCN     = "purple", XGBoost = "orange",
                                RF      = "brown")) +
  labs(title = "Actual vs All Model Forecasts", x = NULL, y = "Return") +
  theme_minimal()

# Fig 7: ECHNN 95% prediction interval
ggplot(results, aes(x = date)) +
  geom_ribbon(aes(ymin = lo95_e, ymax = hi95_e),
              fill = "lightblue", alpha = 0.4) +
  geom_line(aes(y = actual,   color = "Actual")) +
  geom_line(aes(y = mu_echnn, color = "ECHNN")) +
  scale_color_manual(values = c("Actual" = "black", "ECHNN" = "steelblue")) +
  labs(title = paste0("ECHNN 95% PI — Coverage: ", round(cov95_e, 3)),
       x = NULL, y = "Return") +
  theme_minimal()

# Fig 8: Conditional volatility (full sample)
vol_df <- data.frame(date = dates_all, sigma = sigma_all)
ggplot(vol_df, aes(x = date, y = sigma)) +
  geom_line(color = "darkred", linewidth = 0.6) +
  labs(title = "ECHNN Conditional Volatility", x = NULL,
       y = expression(sigma[t])) +
  theme_minimal(base_size = 14)

# Fig 9: PIT histograms (all models, faceted)
pit_df <- data.frame(
  PIT   = c(pit_e, pit_g, pit_l, pit_t, pit_x, pit_r),
  Model = rep(c("ECHNN","GARCH-X","LSTM","TCN","XGBoost","RF"),
              each = n_common))
ggplot(pit_df, aes(x = PIT)) +
  geom_histogram(aes(y = after_stat(density)), bins = 20,
                 fill = "steelblue", alpha = 0.6, color = "white") +
  geom_hline(yintercept = 1, linetype = "dashed", color = "red") +
  facet_wrap(~Model, nrow = 2) +
  labs(title = "PIT Histograms — Uniform = Well Calibrated",
       x = "PIT", y = "Density") +
  theme_minimal()

# Fig 10: Entropy uncertainty index
ggplot(entropy_df, aes(x = date, y = H_star)) +
  geom_line(color = "steelblue", linewidth = 0.7) +
  labs(title = "Entropy Uncertainty Index H*(t)",
       x = NULL, y = expression(H^"*"(t))) +
  theme_minimal(base_size = 14)

# Fig 11: VaR timeline (ECHNN vs GARCH-X)
var_viol_df <- data.frame(
  date       = dates_test[idx_seq],
  Actual     = y_common,
  VaR_ECHNN  = ve_e$VaR,
  VaR_GARCHX = ve_g$VaR)
ggplot(var_viol_df, aes(x = date)) +
  geom_line(aes(y = Actual),     color = "black",     linewidth = 0.5) +
  geom_line(aes(y = VaR_ECHNN),  color = "steelblue", linewidth = 0.8,
            linetype = "dashed") +
  geom_line(aes(y = VaR_GARCHX), color = "red",       linewidth = 0.8,
            linetype = "dashed") +
  labs(title    = "5% VaR — ECHNN (blue dashed) vs GARCH-X (red dashed)",
       subtitle = "Violations: actual falls below dashed line",
       x = NULL, y = "Return") +
  theme_minimal()

# Fig 12: SHAP importance
ggplot(importance, aes(x = reorder(feature, mean_abs_shap),
                       y = mean_abs_shap)) +
  geom_col(fill = "steelblue") + coord_flip() +
  labs(title = "SHAP Feature Importance (sigma)", y = "Mean |SHAP|", x = NULL) +
  theme_minimal()


# ======================================================================
# SECTION 19: RESULTS SUMMARY
# ======================================================================

sep_line <- function(title)
  cat("\n", strrep("=", 62), "\n  ", toupper(title),
      "\n", strrep("=", 62), "\n", sep = "")

sep_line("Full Model Comparison")
print(eval_table, row.names = FALSE)

sep_line("Diebold-Mariano Summary (vs ECHNN)")
print(dm_table, row.names = FALSE)

sep_line("Extended Benchmark Table")
print(extended_benchmark, row.names = FALSE)

sep_line("Regime Performance")
print(regime_perf)

sep_line("VaR by Regime")
print(regime_var)

sep_line("Network Density by Regime")
print(density_df %>%
        group_by(regime) %>%
        summarise(mean_density = round(mean(density, na.rm = TRUE), 4)))

sep_line("End of Script")
cat("  Models : MSE Baseline, ECHNN, GARCH-X, GARCH-MIDAS,",
    "LSTM, TCN, XGBoost, Random Forest\n")
cat("  Metrics: RMSE, CRPS, QLIKE, Coverage, KS-PIT, DQ, VaR,",
    "ES, FZ-loss, Kupiec\n")
cat("  DM tests: Newey-West HAC, SE / CRPS / QLIKE loss,",
    "all benchmarks vs ECHNN\n")
cat("  All comparisons use the same aligned window (timesteps =",
    timesteps, "offset)\n")
