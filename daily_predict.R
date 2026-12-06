Sys.setenv(TZ = "Asia/Taipei")

# daily_predict.R：6 組模型嚴格分流（混美股 3 模型 vs 純台股 3 模型）+ 總對照表
library(quantmod)
library(dplyr)
library(zoo)
library(randomForest)
library(xgboost)

source("feature_fn.R")
source("tw_official_patch.R")
official_today <- fetch_tw_official_today()
tickers <- read.csv("tickers.csv", stringsAsFactors = FALSE)$Ticker
print(paste("準備抓取並預測", length(tickers), "檔活躍標的..."))

# 1. 載入「混美股版」3 模型（原 models/ 資料夾）
glm_mix <- readRDS("models/model_glm.rds")
rf_mix  <- readRDS("models/model_rf.rds")
xgb_mix <- xgb.load("models/model_xgb.json")

# 2. 載入「純台股版」3 模型（新 models_pure_tw/ 資料夾）
glm_pure <- readRDS("models_pure_tw/model_glm.rds")
rf_pure  <- readRDS("models_pure_tw/model_rf.rds")
xgb_pure <- xgb.load("models_pure_tw/model_xgb.json")

start_date <- Sys.Date() - 60

tw_rows <- list()
us_rows <- list()

for (tk in tickers) {
  xts_data <- tryCatch({
    suppressWarnings(getSymbols(tk, src = "yahoo", from = start_date, to = Sys.Date() + 5, auto.assign = FALSE))
  }, error = function(e) NULL)
  
  if (is.null(xts_data) || nrow(xts_data) < 25) next
  
  df <- data.frame(
    Date      = as.Date(index(xts_data)),
    Open      = as.numeric(Op(xts_data)),
    High      = as.numeric(Hi(xts_data)),
    Low       = as.numeric(Lo(xts_data)),
    Close     = as.numeric(Cl(xts_data)),
    Adj.Close = as.numeric(Ad(xts_data)),
    Volume    = as.numeric(Vo(xts_data))
  ) %>%
    filter(!is.na(Adj.Close), Adj.Close > 0) %>%
    distinct(Date, .keep_all = TRUE) %>%
    arrange(Date)

  df <- append_tw_official(df, tk, official_today)
  
  if (nrow(df) < 25) next
  
  latest_row <- tail(create_features(df), 1)
  if (any(is.na(latest_row[, FEATURE_COLS]))) next
  
  dnew  <- xgb.DMatrix(data = as.matrix(latest_row[, FEATURE_COLS, drop = FALSE]))
  is_tw <- grepl("\\.(TW|TWO)$", tk)
  
  # 混美股版 3 模型預測
  p_mix_glm <- round(as.numeric(predict(glm_mix, newdata = latest_row, type = "response")), 4)
  p_mix_rf  <- round(as.numeric(predict(rf_mix,  newdata = latest_row, type = "prob")[, "1"]), 4)
  p_mix_xgb <- round(as.numeric(predict(xgb_mix, newdata = dnew)), 4)
  
  if (is_tw) {
    # 純台股版 3 模型預測（僅對台股執行）
    p_pure_glm <- round(as.numeric(predict(glm_pure, newdata = latest_row, type = "response")), 4)
    p_pure_rf  <- round(as.numeric(predict(rf_pure,  newdata = latest_row, type = "prob")[, "1"]), 4)
    p_pure_xgb <- round(as.numeric(predict(xgb_pure, newdata = dnew)), 4)
    
    tw_rows[[tk]] <- data.frame(
      Ticker        = tk,
      Data_Date     = as.character(latest_row$Date),
      Close         = round(latest_row$Close, 2),
      Volume_Lot    = round(latest_row$Volume / 1000, 1),
      Prob_Mix_GLM  = p_mix_glm,
      Prob_Mix_RF   = p_mix_rf,
      Prob_Mix_XGB  = p_mix_xgb,
      Prob_Pure_GLM = p_pure_glm,
      Prob_Pure_RF  = p_pure_rf,
      Prob_Pure_XGB = p_pure_xgb,
      stringsAsFactors = FALSE
    )
  } else {
    us_rows[[tk]] <- data.frame(
      Ticker        = tk,
      Data_Date     = as.character(latest_row$Date),
      Close         = round(latest_row$Close, 2),
      Volume_Shares = round(latest_row$Volume),
      Prob_Mix_GLM  = p_mix_glm,
      Prob_Mix_RF   = p_mix_rf,
      Prob_Mix_XGB  = p_mix_xgb,
      stringsAsFactors = FALSE
    )
  }
  
  Sys.sleep(0.05)
}

run_date <- format(Sys.time(), "%Y-%m-%d", tz = "Asia/Taipei")

# 通用單組輸出函數（產出完整 1~N 名 CSV）
save_single <- function(df, prob_col, sub_dir, tag) {
  folder <- file.path("outputs", sub_dir)
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
  
  base_cols <- intersect(c("Ticker", "Data_Date", "Close", "Volume_Lot", "Volume_Shares"), names(df))
  out <- df %>%
    select(all_of(c(base_cols, prob_col))) %>%
    arrange(desc(.data[[prob_col]])) %>%
    mutate(Rank = row_number()) %>%
    select(Rank, everything())
  
  write.csv(out, file.path(folder, paste0("pred_", tag, "_", run_date, ".csv")), row.names = FALSE)
  write.csv(out, file.path(folder, paste0("LATEST_", tag, ".csv")), row.names = FALSE)
  print(paste0("[", tag, "] 共 ", nrow(out), " 檔，前 5 名：", paste(head(out$Ticker, 5), collapse = ", ")))
}

# ==============================================================================
# 3. 輸出台股 6 組獨立完整名單 + 1 張 6 模型總對照表
# ==============================================================================
if (length(tw_rows) > 0) {
  tw_df <- bind_rows(tw_rows)
  
  # (A) 混美股訓練出的 3 組台股名單
  save_single(tw_df, "Prob_Mix_GLM",  "TW_mixed/glm", "TW_mixed_GLM")
  save_single(tw_df, "Prob_Mix_RF",   "TW_mixed/rf",  "TW_mixed_RF")
  save_single(tw_df, "Prob_Mix_XGB",  "TW_mixed/xgb", "TW_mixed_XGB")
  
  # (B) 純台股訓練出的 3 組台股名單
  save_single(tw_df, "Prob_Pure_GLM", "TW_pure/glm",  "TW_pure_GLM")
  save_single(tw_df, "Prob_Pure_RF",  "TW_pure/rf",   "TW_pure_RF")
  save_single(tw_df, "Prob_Pure_XGB", "TW_pure/xgb",  "TW_pure_XGB")
  
  # (C) 6 模型橫向總對照表（計算各模型名次與 6 模型平均名次）
  dir.create("outputs/TW_6models_compare", recursive = TRUE, showWarnings = FALSE)
  tw_compare <- tw_df %>%
    mutate(
      Rank_Mix_GLM  = rank(-Prob_Mix_GLM,  ties.method = "min"),
      Rank_Mix_RF   = rank(-Prob_Mix_RF,   ties.method = "min"),
      Rank_Mix_XGB  = rank(-Prob_Mix_XGB,  ties.method = "min"),
      Rank_Pure_GLM = rank(-Prob_Pure_GLM, ties.method = "min"),
      Rank_Pure_RF  = rank(-Prob_Pure_RF,  ties.method = "min"),
      Rank_Pure_XGB = rank(-Prob_Pure_XGB, ties.method = "min"),
      Avg_Rank_6    = round((Rank_Mix_GLM + Rank_Mix_RF + Rank_Mix_XGB +
                               Rank_Pure_GLM + Rank_Pure_RF + Rank_Pure_XGB) / 6, 1)
    ) %>%
    arrange(Avg_Rank_6) %>%
    select(
      Avg_Rank_6, Ticker, Data_Date, Close, Volume_Lot,
      Rank_Mix_GLM, Rank_Mix_RF, Rank_Mix_XGB,
      Rank_Pure_GLM, Rank_Pure_RF, Rank_Pure_XGB,
      Prob_Mix_GLM, Prob_Mix_RF, Prob_Mix_XGB,
      Prob_Pure_GLM, Prob_Pure_RF, Prob_Pure_XGB
    )
  
  write.csv(tw_compare, file.path("outputs/TW_6models_compare", paste0("compare_TW_6models_", run_date, ".csv")), row.names = FALSE)
  write.csv(tw_compare, "outputs/TW_6models_compare/LATEST_TW_COMPARE_6MODELS.csv", row.names = FALSE)
  print(paste("[台股6模型總對照表] 完成！共", nrow(tw_compare), "檔"))
  
  if (interactive()) {
    View(tw_compare, title = "台股6模型總對照表")
  }
}

# ==============================================================================
# 4. 額外輸出美股 3 組完整名單（混美股版）
# ==============================================================================
if (length(us_rows) > 0) {
  us_df <- bind_rows(us_rows)
  save_single(us_df, "Prob_Mix_GLM", "US_mixed/glm", "US_mixed_GLM")
  save_single(us_df, "Prob_Mix_RF",  "US_mixed/rf",  "US_mixed_RF")
  save_single(us_df, "Prob_Mix_XGB", "US_mixed/xgb", "US_mixed_XGB")
}
