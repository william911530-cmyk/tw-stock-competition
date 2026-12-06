# tw_official_patch.R：台灣證交所 (TWSE) + 櫃買中心 (TPEx) 官方零延遲盤後補丁
library(httr)
library(jsonlite)
library(dplyr)

# 1. 安全 HTTP 抓取（內建超時保護，並自動相容 Linux 雲端憑證）
safe_get_text <- function(url) {
  ua <- httr::user_agent("Mozilla/5.0 (compatible; TWStockQuantBot/1.0)")
  res <- tryCatch(
    httr::GET(url, ua, httr::timeout(25)),
    error = function(e) {
      tryCatch(
        httr::GET(url, ua, httr::timeout(25), httr::config(ssl_verifypeer = 0L)),
        error = function(e2) NULL
      )
    }
  )
  if (is.null(res) || httr::status_code(res) != 200) return(NULL)
  httr::content(res, as = "text", encoding = "UTF-8")
}

# 2. 日期解析（同時支援西元 20261204 與民國 1151204 / 115/12/04）
parse_tw_date <- function(x) {
  s <- gsub("[^0-9]", "", as.character(x))
  if (length(s) == 0 || is.na(s) || nchar(s) < 6) return(as.Date(NA))
  if (nchar(s) == 8) return(as.Date(s, format = "%Y%m%d"))
  yr <- suppressWarnings(as.integer(substr(s, 1, nchar(s) - 4))) + 1911
  md <- substr(s, nchar(s) - 3, nchar(s))
  as.Date(paste0(yr, md), format = "%Y%m%d")
}

# 3. 數字清理（移除千分位逗號與停牌符號 ---）
clean_tw_num <- function(x) {
  suppressWarnings(as.numeric(gsub(",", "", trimws(as.character(x)))))
}

# 4. 一次抓齊全台股（上市 + 上櫃）最新官方收盤價
fetch_tw_official_today <- function() {
  empty_df <- data.frame(
    Ticker = character(), Date = as.Date(character()),
    Open = numeric(), High = numeric(), Low = numeric(),
    Close = numeric(), Adj.Close = numeric(), Volume = numeric(),
    stringsAsFactors = FALSE
  )
  
  # --- (A) 上市 TWSE：優先抓主站零延遲 JSON，失敗再切 OpenAPI 備援 ---
  twse_df <- empty_df
  txt_www <- safe_get_text("https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL?response=json")
  if (!is.null(txt_www)) {
    j <- tryCatch(jsonlite::fromJSON(txt_www, simplifyVector = TRUE), error = function(e) NULL)
    if (!is.null(j) && identical(j$stat, "OK") && !is.null(j$data) && length(j$data) > 0) {
      dt  <- parse_tw_date(j$date)
      mat <- if (is.list(j$data) && !is.data.frame(j$data)) do.call(rbind, j$data) else as.matrix(j$data)
      if (!is.na(dt) && ncol(mat) >= 8) {
        twse_df <- data.frame(
          Ticker    = paste0(trimws(mat[, 1]), ".TW"),
          Date      = dt,
          Open      = clean_tw_num(mat[, 5]),
          High      = clean_tw_num(mat[, 6]),
          Low       = clean_tw_num(mat[, 7]),
          Close     = clean_tw_num(mat[, 8]),
          Adj.Close = clean_tw_num(mat[, 8]),
          Volume    = clean_tw_num(mat[, 3]),
          stringsAsFactors = FALSE
        )
      }
    }
  }
  
  # TWSE 備援端點（若主站暫時無回應）
  if (nrow(twse_df) == 0) {
    txt_open <- safe_get_text("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL")
    if (!is.null(txt_open)) {
      raw_t <- tryCatch(jsonlite::fromJSON(txt_open, simplifyDataFrame = TRUE), error = function(e) NULL)
      if (is.data.frame(raw_t) && nrow(raw_t) > 0 && "Code" %in% names(raw_t)) {
        dt <- if ("Date" %in% names(raw_t)) parse_tw_date(raw_t$Date[1]) else as.Date(NA)
        if (!is.na(dt)) {
          twse_df <- data.frame(
            Ticker    = paste0(trimws(raw_t$Code), ".TW"),
            Date      = dt,
            Open      = clean_tw_num(raw_t$OpeningPrice),
            High      = clean_tw_num(raw_t$HighestPrice),
            Low       = clean_tw_num(raw_t$LowestPrice),
            Close     = clean_tw_num(raw_t$ClosingPrice),
            Adj.Close = clean_tw_num(raw_t$ClosingPrice),
            Volume    = clean_tw_num(raw_t$TradeVolume),
            stringsAsFactors = FALSE
          )
        }
      }
    }
  }
  
  twse_df <- twse_df %>%
    filter(!is.na(Date), !is.na(Open), Open > 0, !is.na(High), !is.na(Low),
           High >= Low, !is.na(Close), Close > 0, !is.na(Volume))
  
  # --- (B) 上櫃 TPEx：櫃買中心官方 OpenAPI ---
  tpex_df <- empty_df
  txt_tpex <- safe_get_text("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes")
  if (!is.null(txt_tpex)) {
    raw_o <- tryCatch(jsonlite::fromJSON(txt_tpex, simplifyDataFrame = TRUE), error = function(e) NULL)
    if (is.data.frame(raw_o) && nrow(raw_o) > 0 && "SecuritiesCompanyCode" %in% names(raw_o)) {
      dt <- if ("Date" %in% names(raw_o)) parse_tw_date(raw_o$Date[1]) else as.Date(NA)
      if (!is.na(dt)) {
        tpex_df <- data.frame(
          Ticker    = paste0(trimws(raw_o$SecuritiesCompanyCode), ".TWO"),
          Date      = dt,
          Open      = clean_tw_num(raw_o$Open),
          High      = clean_tw_num(raw_o$High),
          Low       = clean_tw_num(raw_o$Low),
          Close     = clean_tw_num(raw_o$Close),
          Adj.Close = clean_tw_num(raw_o$Close),
          Volume    = clean_tw_num(raw_o$TradingShares),
          stringsAsFactors = FALSE
        )
      }
    }
  }
  
  tpex_df <- tpex_df %>%
    filter(!is.na(Date), !is.na(Open), Open > 0, !is.na(High), !is.na(Low),
           High >= Low, !is.na(Close), Close > 0, !is.na(Volume))
  
  combined <- dplyr::bind_rows(twse_df, tpex_df) %>%
    dplyr::distinct(Ticker, .keep_all = TRUE)
  
  twse_dt <- if (nrow(twse_df) > 0) as.character(twse_df$Date[1]) else "無"
  tpex_dt <- if (nrow(tpex_df) > 0) as.character(tpex_df$Date[1]) else "無"
  print(paste0("[官方零延遲補丁] 上市(TWSE): ", nrow(twse_df), " 檔 (日期 ", twse_dt,
               ") | 上櫃(TPEx): ", nrow(tpex_df), " 檔 (日期 ", tpex_dt, ")"))
  
  return(combined)
}

# 5. 比對單一股票：只要官方最新日期比 Yahoo 新，就自動補接在最後一列
append_tw_official <- function(df, tk, official_today) {
  if (is.null(official_today) || nrow(official_today) == 0 || nrow(df) == 0) return(df)
  idx <- which(official_today$Ticker == tk)
  if (length(idx) == 0) return(df)
  
  row_off <- official_today[idx[1], c("Date", "Open", "High", "Low", "Close", "Adj.Close", "Volume")]
  if (is.na(row_off$Date)) return(df)
  
  if (row_off$Date > max(df$Date, na.rm = TRUE)) {
    df <- dplyr::bind_rows(df, row_off) %>%
      dplyr::distinct(Date, .keep_all = TRUE) %>%
      dplyr::arrange(Date)
  }
  return(df)
}