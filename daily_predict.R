# daily_predict.R：GitHub 雲端每日盤後自動預測腳本（三模型嚴格分流）
library(quantmod)
library(dplyr)
library(zoo)
library(randomForest)
library(xgboost)

# 1. 載入共用特徵公式與活躍台股名單
source("feature_fn.R")
tickers <- read.csv("tickers.csv", stringsAsFactors = FALSE)$Ticker
print(paste("準備抓取並預測", length(tickers), "檔活躍台股..."))

# 2. 嚴格分開載入三個獨立模型
glm_model <- readRDS("models/model_glm.rds")
rf_model  <- readRDS("models/model_rf.rds")
xgb_model <- xgb.load("models/model_xgb.json")

# 3. 確保三個獨立輸出資料夾存在
dir.create("outputs/glm", recursive = TRUE, showWarnings = FALSE)
dir.create("outputs/rf",  recursive = TRUE, showWarnings = FALSE)
dir.create("outputs/xgb", recursive = TRUE, showWarnings = FALSE)

# 4. 抓最近 60 個日曆日（確保至少有 35+ 交易日算出 20 日均線與報酬率）
start_date <- Sys.Date() - 60

glm_list <- list()
rf_list  <- list()
xgb_list <- list()

for (tk in tickers) {
  xts_data <- tryCatch({
    suppressWarnings(
      getSymbols(tk, src = "yahoo", from = start_date, auto.assign = FALSE)
    )
  }, error = function(e) return(NULL))
  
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
  
  if (nrow(df) < 25) next
  
  # 計算 10 大特徵並取最新一個交易日
  latest_row <- tail(create_features(df), 1)
  if (any(is.na(latest_row[, FEATURE_COLS]))) next
  
  base_info <- data.frame(
    Ticker     = tk,
    Data_Date  = as.character(latest_row$Date),
    Close      = round(latest_row$Close, 2),
    Volume_Lot = round(latest_row$Volume / 1000, 1), # 換算成「張數」方便下單判讀
    stringsAsFactors = FALSE
  )
  
  # --- 嚴格分流預測 ---
  # A. GLM 羅吉斯迴歸
  p_glm <- as.numeric(predict(glm_model, newdata = latest_row, type = "response"))
  glm_list[[tk]] <- cbind(base_info, Prob_Up_GLM = round(p_glm, 4))
  
  # B. Random Forest 隨機森林
  p_rf <- as.numeric(predict(rf_model, newdata = latest_row, type = "prob")[, "1"])
  rf_list[[tk]] <- cbind(base_info, Prob_Up_RF = round(p_rf, 4))
  
  # C. XGBoost
  dnew <- xgb.DMatrix(data = as.matrix(latest_row[, FEATURE_COLS, drop = FALSE]))
  p_xgb <- as.numeric(predict(xgb_model, newdata = dnew))
  xgb_list[[tk]] <- cbind(base_info, Prob_Up_XGB = round(p_xgb, 4))
  
  Sys.sleep(0.05) # 微幅停頓防 Yahoo 限流
}

# 5. 各自依上漲機率降冪排序，獨立輸出成「當日存檔」與「最新速覽檔」
run_date <- format(Sys.time(), "%Y-%m-%d", tz = "Asia/Taipei")

save_ranking <- function(res_list, prob_col, folder, prefix) {
  if (length(res_list) == 0) {
    warning(paste(prefix, "沒有產出任何預測資料！"))
    return(NULL)
  }
  df_out <- bind_rows(res_list) %>%
    arrange(desc(.data[[prob_col]])) %>%
    mutate(Rank = row_number()) %>%
    select(Rank, everything())
  
  write.csv(df_out, file.path(folder, paste0("pred_", prefix, "_", run_date, ".csv")), row.names = FALSE)
  write.csv(df_out, file.path(folder, paste0("LATEST_", prefix, ".csv")), row.names = FALSE)
  print(paste0("[", prefix, "] 完成！共 ", nrow(df_out), " 檔，前 3 名：",
               paste(head(df_out$Ticker, 3), collapse = ", ")))
}

save_ranking(glm_list, "Prob_Up_GLM", "outputs/glm", "GLM")
save_ranking(rf_list,  "Prob_Up_RF",  "outputs/rf",  "RF")
save_ranking(xgb_list, "Prob_Up_XGB", "outputs/xgb", "XGB")