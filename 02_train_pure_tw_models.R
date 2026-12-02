# 02_train_pure_tw_models.R：嚴格僅用「純台股 (.TW / .TWO)」訓練三大模型
library(data.table)
library(dplyr)
library(zoo)
library(randomForest)
library(xgboost)

data_dir       <- path.expand("~/6.01上課實作/我的小隊/workspace/shared/backtest/data")
out_dir        <- "C:/Users/willi/Desktop/股票預測模型實作"
pure_model_dir <- file.path(out_dir, "models_pure_tw")
dir.create(pure_model_dir, recursive = TRUE, showWarnings = FALSE)

source(file.path(out_dir, "feature_fn.R"))
csv_files <- list.files(data_dir, pattern = "\\.csv$", full.names = TRUE)

EXCLUDE_ETF <- TRUE
MIN_AVG_VOL <- 500000
TRAIN_START <- as.Date("2021-01-01")
SPLIT_DATE  <- as.Date("2026-01-01")

all_data_list <- list()

print("開始掃描純台股 (.TW / .TWO) 歷史資料...")
for (f in csv_files) {
  ticker <- gsub("\\.csv$", "", basename(f))
  
  # 【核心過濾】嚴格排除美股，只留台股上市(.TW)與上櫃(.TWO)
  if (!grepl("\\.(TW|TWO)$", ticker)) next
  if (EXCLUDE_ETF && grepl("^00", ticker)) next
  
  df <- tryCatch(fread(f, check.names = TRUE, data.table = FALSE), error = function(e) NULL)
  if (is.null(df) || nrow(df) < 60) next
  if (!all(c("Date", "Open", "High", "Low", "Close", "Adj.Close", "Volume") %in% names(df))) next
  
  df$Date <- as.Date(as.character(df$Date))
  df <- df %>% filter(!is.na(Date), !is.na(Adj.Close), Adj.Close > 0) %>% arrange(Date)
  if (nrow(df) < 60) next
  
  recent_vol <- mean(tail(df$Volume, 20), na.rm = TRUE)
  if (is.na(recent_vol) || recent_vol < MIN_AVG_VOL) next
  
  df <- df %>% filter(Date >= (TRAIN_START - 45))
  if (nrow(df) < 40) next
  
  df_feat <- create_features(df) %>%
    mutate(
      Ticker     = ticker,
      fwd_ret_5d = (lead(Adj.Close, 5) / Adj.Close) - 1,
      Y_up       = ifelse(fwd_ret_5d > 0.01, 1, 0)
    ) %>%
    filter(Date >= TRAIN_START) %>%
    select(Date, Ticker, all_of(FEATURE_COLS), Y_up) %>%
    na.omit()
  
  if (nrow(df_feat) > 0) all_data_list[[ticker]] <- df_feat
}

full_panel <- bind_rows(all_data_list)
rm(all_data_list); gc()

train_df <- full_panel %>% filter(Date < SPLIT_DATE)
test_df  <- full_panel %>% filter(Date >= SPLIT_DATE)
rm(full_panel); gc()

print(paste("純台股訓練集筆數:", nrow(train_df), "| 2026 測試集筆數:", nrow(test_df)))
form_str <- as.formula(paste("Y_up ~", paste(FEATURE_COLS, collapse = " + ")))

# 1. 純台股 GLM
print(">>> [1/3] 訓練純台股 GLM...")
glm_model <- glm(form_str, data = train_df, family = binomial, model = FALSE, y = FALSE)
glm_test_prob <- predict(glm_model, newdata = test_df, type = "response")
glm_model$residuals <- c(); glm_model$fitted.values <- c()
glm_model$effects <- c();   glm_model$linear.predictors <- c()
glm_model$weights <- c();   glm_model$prior.weights <- c()
glm_model$data <- c();      glm_model$qr$qr <- c()
saveRDS(glm_model, file.path(pure_model_dir, "model_glm.rds"))

# 2. 純台股 Random Forest
print(">>> [2/3] 訓練純台股 Random Forest...")
set.seed(2026)
train_rf <- train_df
train_rf$Y_up <- factor(train_rf$Y_up, levels = c(0, 1))
rf_model <- randomForest(
  formula = form_str, data = train_rf,
  ntree = 200, mtry = 3,
  sampsize = min(30000, nrow(train_rf)),
  nodesize = 100, maxnodes = 80, importance = TRUE
)
rf_test_prob <- predict(rf_model, newdata = test_df, type = "prob")[, "1"]
saveRDS(rf_model, file.path(pure_model_dir, "model_rf.rds"))
rm(train_rf); gc()

# 3. 純台股 XGBoost
print(">>> [3/3] 訓練純台股 XGBoost...")
dtrain <- xgb.DMatrix(data = as.matrix(train_df[, FEATURE_COLS]), label = train_df$Y_up)
dtest  <- xgb.DMatrix(data = as.matrix(test_df[, FEATURE_COLS]),  label = test_df$Y_up)
set.seed(2026)
xgb_model <- xgb.train(
  params = list(objective = "binary:logistic", eval_metric = "logloss",
                max_depth = 5, eta = 0.05, subsample = 0.8, colsample_bytree = 0.8),
  data = dtrain, nrounds = 150, verbose = 0
)
xgb_test_prob <- predict(xgb_model, newdata = dtest)
xgb.save(xgb_model, file.path(pure_model_dir, "model_xgb.json"))

# 印出 2026 純台股樣本外成績單
eval_model <- function(name, actual, prob, high_conf = 0.60) {
  hc_idx <- which(prob > high_conf)
  data.frame(
    Model = name,
    Acc_at_0.50 = round(mean(ifelse(prob > 0.50, 1, 0) == actual), 4),
    HighConf_Signals = length(hc_idx),
    Precision_at_0.60 = if (length(hc_idx) > 0) round(mean(actual[hc_idx] == 1), 4) else NA
  )
}
print("============== 2026 純台股模型測試成績單 ==============")
print(bind_rows(
  eval_model("Pure-TW GLM", test_df$Y_up, glm_test_prob),
  eval_model("Pure-TW RF",  test_df$Y_up, rf_test_prob),
  eval_model("Pure-TW XGB", test_df$Y_up, xgb_test_prob)
))