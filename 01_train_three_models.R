# ==============================================================================
# 0. 安裝與載入套件 (若尚未安裝請取消下行註解執行一次)
# ==============================================================================
# install.packages(c("data.table", "dplyr", "zoo", "randomForest", "xgboost"))

install.packages("xgboost")

library(data.table)
library(dplyr)
library(zoo)
library(randomForest)
library(xgboost)

# ==============================================================================
# 1. 路徑設定 (對應你的截圖資料夾)
# ==============================================================================
data_dir <- path.expand("~/6.01上課實作/我的小隊/workspace/shared/backtest/data")
out_dir  <- "C:/Users/willi/Desktop/股票預測模型實作"

dir.create(file.path(out_dir, "models"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(out_dir, "outputs/glm"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(out_dir, "outputs/rf"),  recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(out_dir, "outputs/xgb"), recursive = TRUE, showWarnings = FALSE)

# 載入剛剛存好的共用特徵函數
source(file.path(out_dir, "feature_fn.R"))

# 確認讀得到檔案
csv_files <- list.files(data_dir, pattern = "\\.csv$", full.names = TRUE)
print(paste("在資料夾中共掃描到", length(csv_files), "個 CSV 檔案"))
if (length(csv_files) == 0) stop("找不到 CSV 檔！請檢查 data_dir 路徑是否正確。")

# ==============================================================================
# 2. 掃描全台股、篩選流動性標的、建立特徵與目標變數 Y
# ==============================================================================
EXCLUDE_ETF   <- TRUE     # TRUE = 排除 00 開頭的 ETF/債券(如 00679B.TWO)；想保留請改 FALSE
MIN_AVG_VOL   <- 500000   # 近 20 日均量門檻：500,000 股 = 500 張
TRAIN_START   <- as.Date("2021-01-01") # 聚焦近 6 年市場結構，避免過時雜訊與記憶體爆掉
SPLIT_DATE    <- as.Date("2026-01-01") # 2021-2025 訓練，2026 樣本外測試

all_data_list  <- list()
active_tickers <- c()

print("開始批次讀取與計算特徵...")
for (f in csv_files) {
  ticker <- gsub("\\.csv$", "", basename(f))
  
  # 若設定排除 ETF，跳過 00 開頭代碼
  if (EXCLUDE_ETF && grepl("^00", ticker)) next
  
  df <- tryCatch({
    fread(f, check.names = TRUE, data.table = FALSE)
  }, error = function(e) return(NULL))
  
  if (is.null(df) || nrow(df) < 60) next
  if (!all(c("Date", "Open", "High", "Low", "Close", "Adj.Close", "Volume") %in% names(df))) next
  
  df$Date <- as.Date(as.character(df$Date))
  df <- df %>% filter(!is.na(Date), !is.na(Adj.Close), Adj.Close > 0) %>% arrange(Date)
  if (nrow(df) < 60) next
  
  # 流動性篩選：檢查最近 20 個交易日平均成交量
  recent_vol <- mean(tail(df$Volume, 20), na.rm = TRUE)
  if (is.na(recent_vol) || recent_vol < MIN_AVG_VOL) next
  
  active_tickers <- c(active_tickers, ticker)
  
  # 只保留 2020 年底以後的資料 (多留 30 天緩衝給 20 日均線暖機)
  df <- df %>% filter(Date >= (TRAIN_START - 45))
  if (nrow(df) < 40) next
  
  # 呼叫共用函數計算 10 大價量特徵
  df_feat <- create_features(df)
  
  # 定義目標變數 Y：未來 5 個交易日還原報酬率是否 > 1% (足以覆蓋台股手續費與證交稅 ~0.585%)
  df_feat <- df_feat %>%
    mutate(
      Ticker = ticker,
      fwd_ret_5d = (lead(Adj.Close, 5) / Adj.Close) - 1,
      Y_up = ifelse(fwd_ret_5d > 0.01, 1, 0)
    ) %>%
    filter(Date >= TRAIN_START) %>%
    select(Date, Ticker, all_of(FEATURE_COLS), Y_up) %>%
    na.omit()
  
  if (nrow(df_feat) > 0) {
    all_data_list[[ticker]] <- df_feat
  }
}

# 存下活躍股票追蹤名單 (未來 GitHub 每天只抓這份名單，速度快又避開冷門股)
write.csv(data.frame(Ticker = active_tickers),
          file.path(out_dir, "tickers.csv"), row.names = FALSE)

full_panel <- bind_rows(all_data_list)
rm(all_data_list); gc()

print(paste("篩選完成！活躍標的數：", length(active_tickers), "檔"))
print(paste("總有效訓練＋測試樣本列數：", nrow(full_panel)))
print("目標變數 Y_up 分佈 (0=未達標, 1=未來5日漲幅>1%):")
print(prop.table(table(full_panel$Y_up)))

# ==============================================================================
# 3. 嚴格時間序列切分 (Train: 2021-2025 vs Test: 2026)
# ==============================================================================
train_df <- full_panel %>% filter(Date < SPLIT_DATE)
test_df  <- full_panel %>% filter(Date >= SPLIT_DATE)
rm(full_panel); gc()

print(paste("訓練集筆數:", nrow(train_df), "| 2026 測試集筆數:", nrow(test_df)))

# ==============================================================================
# 4. 嚴格區分訓練三大模型並分別存檔
# ==============================================================================
form_str <- as.formula(paste("Y_up ~", paste(FEATURE_COLS, collapse = " + ")))

# ------------------------------------------------------------------------------
# 模型 A：GLM 羅吉斯迴歸 (ISLR Ch 4 基準模型)
# ------------------------------------------------------------------------------
print(">>> [1/3] 訓練 GLM 羅吉斯迴歸...")
glm_model <- glm(form_str, data = train_df, family = binomial, model = FALSE, y = FALSE)
glm_test_prob <- predict(glm_model, newdata = test_df, type = "response")

# 瘦身 GLM 物件 (避免存成上百 MB 導致 GitHub 拒絕上傳)
glm_model$residuals <- c(); glm_model$fitted.values <- c()
glm_model$effects <- c();   glm_model$linear.predictors <- c()
glm_model$weights <- c();   glm_model$prior.weights <- c()
glm_model$data <- c();      glm_model$qr$qr <- c()

# 驗證瘦身後依然能正常預測
stopifnot(length(predict(glm_model, newdata = head(test_df, 3), type = "response")) == 3)
saveRDS(glm_model, file.path(out_dir, "models/model_glm.rds"))

# ------------------------------------------------------------------------------
# 模型 B：Random Forest 隨機森林 (ISLR Ch 8 集成樹模型)
# ------------------------------------------------------------------------------
print(">>> [2/3] 訓練 Random Forest (使用抽樣與節點限制防當機與防超容)...")
set.seed(2026)
train_rf <- train_df
train_rf$Y_up <- factor(train_rf$Y_up, levels = c(0, 1))

# sampsize 與 nodesize 確保：1) 1分鐘內跑完不當機  2) 避免過擬合  3) 檔案 < 20MB 可上 GitHub
rf_model <- randomForest(
  formula = form_str,
  data = train_rf,
  ntree = 200,
  mtry = 3,
  sampsize = min(30000, nrow(train_rf)),
  nodesize = 100,
  maxnodes = 80,
  importance = TRUE
)
rf_test_prob <- predict(rf_model, newdata = test_df, type = "prob")[, "1"]
saveRDS(rf_model, file.path(out_dir, "models/model_rf.rds"))
rm(train_rf); gc()

# ------------------------------------------------------------------------------
# 模型 C：XGBoost 梯度提升決策樹 (量化競賽主力)
# ------------------------------------------------------------------------------
print(">>> [3/3] 訓練 XGBoost...")
dtrain <- xgb.DMatrix(data = as.matrix(train_df[, FEATURE_COLS]), label = train_df$Y_up)
dtest  <- xgb.DMatrix(data = as.matrix(test_df[, FEATURE_COLS]),  label = test_df$Y_up)

xgb_params <- list(
  objective        = "binary:logistic",
  eval_metric      = "logloss",
  max_depth        = 5,
  eta              = 0.05,
  subsample        = 0.8,
  colsample_bytree = 0.8
)

set.seed(2026)
xgb_model <- xgb.train(
  params  = xgb_params,
  data    = dtrain,
  nrounds = 150,
  verbose = 0
)
xgb_test_prob <- predict(xgb_model, newdata = dtest)

# 使用跨平台 JSON 格式存檔，確保 Windows 訓練、GitHub Linux 執行 100% 相容
xgb.save(xgb_model, file.path(out_dir, "models/model_xgb.json"))

# ==============================================================================
# 5. 2026 年樣本外 (Out-of-Sample) 三模型成績單對比
# ==============================================================================
eval_model <- function(name, actual, prob, high_conf = 0.60) {
  pred_50 <- ifelse(prob > 0.50, 1, 0)
  acc_50  <- mean(pred_50 == actual)
  
  # 實戰最關鍵：只看模型非常有把握 (機率 > 0.60) 時的勝率 (Precision)
  hc_idx  <- which(prob > high_conf)
  prec_hc <- if (length(hc_idx) > 0) mean(actual[hc_idx] == 1) else NA
  
  data.frame(
    Model = name,
    Acc_at_0.50 = round(acc_50, 4),
    HighConf_Signals = length(hc_idx),
    Precision_at_0.60 = round(prec_hc, 4)
  )
}

report <- bind_rows(
  eval_model("1. GLM (Logistic)",  test_df$Y_up, glm_test_prob),
  eval_model("2. Random Forest",   test_df$Y_up, rf_test_prob),
  eval_model("3. XGBoost",         test_df$Y_up, xgb_test_prob)
)

print("================ 2026 樣本外測試成績單 ================")
print(report)
print("=======================================================")

# 檢查模型檔案大小 (確認都遠小於 GitHub 100MB 限制)
model_files <- list.files(file.path(out_dir, "models"), full.names = TRUE)
print(data.frame(File = basename(model_files), Size_MB = round(file.info(model_files)$size / 1024^2, 3)))