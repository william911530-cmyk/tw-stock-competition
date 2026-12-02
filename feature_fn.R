# feature_fn.R：本機訓練與 GitHub 雲端預測共用的特徵工程函數
library(dplyr)
library(zoo)

FEATURE_COLS <- c(
  "ret_1d", "ret_3d", "ret_5d", "ret_20d",
  "ma5_bias", "ma20_bias",
  "vol_ratio_5d", "volatility_10d",
  "intraday_ret", "hl_range"
)

create_features <- function(df) {
  df %>%
    arrange(Date) %>%
    mutate(
      # 1. 多週期動能 / 反轉報酬率 (延續 ISLR Smarket 的 Lag 概念，使用還原收盤價 Adj.Close)
      ret_1d  = (Adj.Close / lag(Adj.Close, 1)) - 1,
      ret_3d  = (Adj.Close / lag(Adj.Close, 3)) - 1,
      ret_5d  = (Adj.Close / lag(Adj.Close, 5)) - 1,
      ret_20d = (Adj.Close / lag(Adj.Close, 20)) - 1,
      
      # 2. 均線乖離率 (判斷短中期超買或起漲)
      ma5       = rollmeanr(Adj.Close, 5, fill = NA),
      ma20      = rollmeanr(Adj.Close, 20, fill = NA),
      ma5_bias  = (Adj.Close / ma5) - 1,
      ma20_bias = (Adj.Close / ma20) - 1,
      
      # 3. 成交量能放大倍數 (今日量 / 5日均量)
      vol_ma5      = rollmeanr(Volume, 5, fill = NA),
      vol_ratio_5d = ifelse(vol_ma5 > 0, Volume / vol_ma5, NA),
      
      # 4. 10日報酬率波動度 (快速向量化標準差計算)
      volatility_10d = sqrt(pmax(0, rollmeanr(ret_1d^2, 10, fill = NA) -
                                   (rollmeanr(ret_1d, 10, fill = NA))^2)),
      
      # 5. 當日 K 棒實體強度與高低震幅
      intraday_ret = ifelse(Open > 0, (Close - Open) / Open, NA),
      hl_range     = ifelse(Close > 0, (High - Low) / Close, NA)
    ) %>%
    # 清除除到 0 產生的 Inf / NaN
    mutate(across(all_of(FEATURE_COLS), ~ ifelse(is.finite(.), ., NA)))
}



