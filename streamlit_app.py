from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# Konfigurasi Halaman
st.set_page_config(
    page_title="XAUUSD BBMA Fuji V7 - Valid Re-Entry MTF",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ XAUUSD BBMA Fuji V7 - Valid Re-Entry Multi-Timeframe Screener")
st.markdown(
    f"📅 **Waktu Akses:** {datetime.now().strftime('%A, %d %B %Y - %H:%M')} WIB | "
    "Logika inti **Fuji BBMA Oma Ally V7** + Re-Entry MA 5/10 (wajib setelah"
    " **CSAK/Momentum**) & konfirmasi **TF 2 (termasuk Reject Mid BB / EMA"
    " 50) + TF 3**."
)


# -----------------------------------------------------------------
# 1. SIDEBAR PENGATURAN SISTEM
# -----------------------------------------------------------------
st.sidebar.header("⚙️ Konfigurasi Sistem Fuji V7")

tf_package = st.sidebar.selectbox(
    "Pilih Paket Hierarki Timeframe",
    ["D1 - H4 - H1", "H4 - H1 - M15", "H1 - M15 - M5", "M15 - M5 - M1"],
    index=1,
)

use_closed_candle = st.sidebar.checkbox(
    "Gunakan Closed Candle (Anti-Repaint)",
    value=True,
    help="Evaluasi menggunakan candle yang sudah close (iloc[-2]).",
)

lookback_window = st.sidebar.slider(
    "Batas Rentang Bar CSAK/Momentum Sebelum Re-Entry",
    min_value=3,
    max_value=30,
    value=12,
    step=1,
    help=(
        "Jumlah bar maksimum sejak CSAK/CSM/CSMkuat terakhir agar konteks"
        " Re-Entry di MA 5/10 masih dianggap valid."
    ),
)

# Sidebar Risk Management
st.sidebar.markdown("---")
st.sidebar.header("🛡️ Money Management Settings")
account_type = st.sidebar.selectbox(
    "Jenis Akun",
    ["Standard ($10/lot per $1 gerak)", "Cent ($0.10/lot per $1 gerak)"],
    index=0,
)
balance = st.sidebar.number_input(
    "Modal Akun ($ atau USC)", min_value=10.0, value=1000.0, step=100.0
)
risk_pct = st.sidebar.slider(
    "Risiko per Trade (%)", min_value=0.5, max_value=5.0, value=1.0, step=0.5
)
risk_amount = balance * (risk_pct / 100.0)
st.sidebar.info(f"💵 Batas Toleransi Risiko: **{risk_amount:,.2f}**")


# -----------------------------------------------------------------
# 2. FUNGSI INDIKATOR BBMA FUJI V7 (100% PORTING PINE SCRIPT V7)
# -----------------------------------------------------------------
def calculate_wma(series, length):
  weights = np.arange(1, length + 1)
  return series.rolling(length).apply(
      lambda x: np.dot(x, weights) / weights.sum(), raw=True
  )


@st.cache_data(ttl=60)
def fetch_tf_data(interval, period="1y", max_lookback=12):
  tickers = ["GC=F", "XAUUSD=X", "GLD"]
  for ticker in tickers:
    try:
      df = yf.download(
          ticker, period=period, interval=interval, progress=False
      )
      if not df.empty:
        if isinstance(df.columns, pd.MultiIndex):
          clean_df = pd.DataFrame()
          clean_df["Open"] = df["Open"].iloc[:, 0]
          clean_df["High"] = df["High"].iloc[:, 0]
          clean_df["Low"] = df["Low"].iloc[:, 0]
          clean_df["Close"] = df["Close"].iloc[:, 0]
          df = clean_df
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        if not df.empty:
          return calculate_bbma_fuji_v7(df, max_lookback=max_lookback)
    except Exception:
      continue
  return pd.DataFrame()


def calculate_bbma_fuji_v7(df, max_lookback=12):
  if df.empty or len(df) < 55:
    return df
  df = df.copy()

  # Bollinger Bands persis Fuji V7: SMA 20 & Stdev 20 * 2.0
  bb_length = 20
  bb_dev = 2.0
  df["midBB"] = df["Close"].rolling(window=bb_length).mean()
  stdev = df["Close"].rolling(window=bb_length).std()
  df["topBB"] = df["midBB"] + (bb_dev * stdev)
  df["lowBB"] = df["midBB"] - (bb_dev * stdev)

  # WMA & EMA 50 persis Fuji V7
  df["mahi5"] = calculate_wma(df["High"], 5)
  df["mahi10"] = calculate_wma(df["High"], 10)
  df["malo5"] = calculate_wma(df["Low"], 5)
  df["malo10"] = calculate_wma(df["Low"], 10)
  df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()

  # Shift bar sebelumnya ([1])
  df["mahi5_p"] = df["mahi5"].shift(1)
  df["malo5_p"] = df["malo5"].shift(1)
  df["topBB_p"] = df["topBB"].shift(1)
  df["lowBB_p"] = df["lowBB"].shift(1)
  df["close_p"] = df["Close"].shift(1)
  df["midBB_p"] = df["midBB"].shift(1)

  # 1. EXTREME (Fuji V7)
  df["ext_sell"] = (df["Close"] < df["topBB"]) & (
      (df["mahi5_p"] > df["topBB"]) | (df["mahi5"] > df["topBB"])
  )
  df["ext_buy"] = (df["Close"] > df["lowBB"]) & (
      (df["malo5_p"] < df["lowBB"]) | (df["malo5"] < df["lowBB"])
  )

  # 2. CSM & CSMkuat / Momentum (Fuji V7)
  df["mmt_sell"] = (df["Close"] < df["lowBB"]) & (df["Open"] > df["lowBB"])
  df["mmt_buy"] = (df["Close"] > df["topBB"]) & (df["Open"] < df["topBB"])
  df["ali_sell"] = (df["Open"] < df["lowBB"]) & (df["Close"] < df["lowBB"])
  df["ali_buy"] = (df["Open"] > df["topBB"]) & (df["Close"] > df["topBB"])

  # 3. MHV (Fuji V7)
  extreme_prev_sell = df["mahi5_p"] > df["topBB_p"]
  extreme_prev_buy = df["malo5_p"] < df["lowBB_p"]
  is_csm_or_kuat_sell = df["Close"] < df["lowBB"]
  is_csm_or_kuat_buy = df["Close"] > df["topBB"]

  df["mhv_sell"] = (
      extreme_prev_sell
      & (~is_csm_or_kuat_sell)
      & (df["High"] < df["topBB"])
      & (df["Close"] > df["midBB"])
  )
  df["mhv_buy"] = (
      extreme_prev_buy
      & (~is_csm_or_kuat_buy)
      & (df["Low"] > df["lowBB"])
      & (df["Close"] < df["midBB"])
  )

  # 4. CSAK (Fuji V7)
  df["csak_sell"] = (
      (df["Close"] < df["midBB"])
      & (df["Close"] < df["mahi5"])
      & (df["Close"] < df["mahi10"])
      & (df["Close"] < df["malo5"])
      & (df["Close"] < df["malo10"])
  )
  df["csak_buy"] = (
      (df["Close"] > df["midBB"])
      & (df["Close"] > df["mahi5"])
      & (df["Close"] > df["mahi10"])
      & (df["Close"] > df["malo5"])
      & (df["Close"] > df["malo10"])
  )

  # 5. REENTRY Dasar di MA 5/10 (reject_mahi / reject_malo Fuji V7)
  raw_reentry_sell = (
      (df["High"] > df["mahi5"])
      & (df["Close"] < df["mahi5"])
      & (df["Close"] < df["mahi10"])
      & (df["Close"] < df["midBB"])
      & (df["mahi5"] < df["midBB"])
  )
  raw_reentry_buy = (
      (df["Low"] < df["malo5"])
      & (df["Close"] > df["malo5"])
      & (df["Close"] > df["malo10"])
      & (df["Close"] > df["midBB"])
      & (df["malo5"] > df["midBB"])
  )

  # 5b. Konfirmasi Pendukung TF 2: Reject Mid BB & Reject EMA 50
  df["reject_midbb_buy"] = (
      (df["Low"] <= df["midBB"])
      & (df["Close"] > df["midBB"])
      & (df["Low"] > df["lowBB"])
  )
  df["reject_midbb_sell"] = (
      (df["High"] >= df["midBB"])
      & (df["Close"] < df["midBB"])
      & (df["High"] < df["topBB"])
  )

  df["reject_ema50_buy"] = (
      (df["Low"] <= df["ema50"])
      & (df["Close"] > df["ema50"])
      & (df["Close"] > df["midBB"])
  )
  df["reject_ema50_sell"] = (
      (df["High"] >= df["ema50"])
      & (df["Close"] < df["ema50"])
      & (df["Close"] < df["midBB"])
  )

  # 6. LOGIKA TPW (Persis Pine Script Fuji V7)
  cross_mid_down = (df["close_p"] >= df["midBB_p"]) & (
      df["Close"] < df["midBB"]
  )
  cross_mid_up = (df["close_p"] <= df["midBB_p"]) & (
      df["Close"] > df["midBB"]
  )

  tpw_sell_list = []
  tpw_buy_list = []
  ext_mhv_sell_active = False
  ext_mhv_buy_active = False

  # 7. Pelacakan Konteks CSAK / Momentum Sebelum Re-Entry di MA 5/10
  bars_since_csa_mmt_sell = 9999
  bars_since_csa_mmt_buy = 9999

  valid_reentry_sell_list = []
  valid_reentry_buy_list = []
  unconfirmed_reentry_sell_list = []
  unconfirmed_reentry_buy_list = []

  for idx in range(len(df)):
    row = df.iloc[idx]

    # --- Update TPW (Persis urutan Pine Script) ---
    prev_sell_active = ext_mhv_sell_active
    prev_buy_active = ext_mhv_buy_active

    if bool(row["ext_sell"]) or bool(row["mhv_sell"]):
      ext_mhv_sell_active = True
    if bool(row["ext_buy"]) or bool(row["mhv_buy"]):
      ext_mhv_buy_active = True

    tpw_s = bool(prev_sell_active and cross_mid_down.iloc[idx])
    tpw_b = bool(prev_buy_active and cross_mid_up.iloc[idx])

    if (
        bool(row["mmt_sell"])
        or bool(row["ali_sell"])
        or bool(row["ext_sell"])
        or tpw_s
    ):
      ext_mhv_sell_active = False
    if (
        bool(row["mmt_buy"])
        or bool(row["ali_buy"])
        or bool(row["ext_buy"])
        or tpw_b
    ):
      ext_mhv_buy_active = False

    tpw_sell_list.append(tpw_s)
    tpw_buy_list.append(tpw_b)

    # --- Update Konteks CSAK / Momentum (CSM & CSMkuat) ---
    has_sell_trigger = bool(
        row["csak_sell"] or row["mmt_sell"] or row["ali_sell"]
    )
    has_buy_trigger = bool(
        row["csak_buy"] or row["mmt_buy"] or row["ali_buy"]
    )

    if has_sell_trigger:
      bars_since_csa_mmt_sell = 0
      bars_since_csa_mmt_buy = 9999
    else:
      bars_since_csa_mmt_sell += 1

    if has_buy_trigger:
      bars_since_csa_mmt_buy = 0
      bars_since_csa_mmt_sell = 9999
    else:
      bars_since_csa_mmt_buy += 1

    # Evaluasi Re-Entry di MA 5/10 (wajib didahului CSAK/Momentum searah)
    is_raw_re_s = bool(raw_reentry_sell.iloc[idx])
    is_raw_re_b = bool(raw_reentry_buy.iloc[idx])

    has_prior_sell_csa_mmt = (
        (not has_sell_trigger)
        and (1 <= bars_since_csa_mmt_sell <= max_lookback)
    )
    has_prior_buy_csa_mmt = (
        (not has_buy_trigger)
        and (1 <= bars_since_csa_mmt_buy <= max_lookback)
    )

    val_re_s = is_raw_re_s and has_prior_sell_csa_mmt
    val_re_b = is_raw_re_b and has_prior_buy_csa_mmt

    valid_reentry_sell_list.append(val_re_s)
    valid_reentry_buy_list.append(val_re_b)
    unconfirmed_reentry_sell_list.append(is_raw_re_s and (not val_re_s))
    unconfirmed_reentry_buy_list.append(is_raw_re_b and (not val_re_b))

  df["tpw_sell"] = tpw_sell_list
  df["tpw_buy"] = tpw_buy_list
  df["reentry_sell"] = valid_reentry_sell_list
  df["reentry_buy"] = valid_reentry_buy_list
  df["reentry_sell_no_csa_mmt"] = unconfirmed_reentry_sell_list
  df["reentry_buy_no_csa_mmt"] = unconfirmed_reentry_buy_list

  return df


def resample_to_h4(df_h1, max_lookback=12):
  if df_h1.empty:
    return pd.DataFrame()
  df_h4 = df_h1.resample("4h").agg({
      "Open": "first",
      "High": "max",
      "Low": "min",
      "Close": "last",
  })
  return calculate_bbma_fuji_v7(df_h4.dropna(), max_lookback=max_lookback)


def analyze_tf_bbma(df, closed_candle=True):
  min_len = 56 if closed_candle else 55
  if df.empty or len(df) < min_len:
    return {
        "price": 0.0,
        "live_price": 0.0,
        "signal_code": "NONE",
        "status": "DATA KURANG",
        "bias": "NEUTRAL",
        "tpw_warning": False,
        "top_bb": 0.0,
        "bot_bb": 0.0,
        "mid_bb": 0.0,
        "ema50": 0.0,
        "detail": "Data baris kurang dari minimum.",
    }

  bar = df.iloc[-2] if closed_candle else df.iloc[-1]
  live_close = float(df.iloc[-1]["Close"])

  c_price = float(bar["Close"])
  top_bb = float(bar["topBB"])
  bot_bb = float(bar["lowBB"])
  mid_bb = float(bar["midBB"])
  ema50 = float(bar["ema50"])

  is_re_sell = bool(bar["reentry_sell"])
  is_re_buy = bool(bar["reentry_buy"])
  is_re_sell_raw_only = bool(bar["reentry_sell_no_csa_mmt"])
  is_re_buy_raw_only = bool(bar["reentry_buy_no_csa_mmt"])

  is_csak_sell = bool(bar["csak_sell"])
  is_csak_buy = bool(bar["csak_buy"])
  is_csm_kuat_sell = bool(bar["ali_sell"])
  is_csm_kuat_buy = bool(bar["ali_buy"])
  is_csm_sell = bool(bar["mmt_sell"])
  is_csm_buy = bool(bar["mmt_buy"])
  is_mhv_sell = bool(bar["mhv_sell"])
  is_mhv_buy = bool(bar["mhv_buy"])
  is_ext_sell = bool(bar["ext_sell"])
  is_ext_buy = bool(bar["ext_buy"])

  is_rej_ema_sell = bool(bar["reject_ema50_sell"])
  is_rej_ema_buy = bool(bar["reject_ema50_buy"])
  is_rej_mid_sell = bool(bar["reject_midbb_sell"])
  is_rej_mid_buy = bool(bar["reject_midbb_buy"])

  is_tpw_sell = bool(bar["tpw_sell"])
  is_tpw_buy = bool(bar["tpw_buy"])

  bias = "NEUTRAL"
  signal_code = "NONE"
  status = "NETRAL / MENUNGGU SETUP"
  detail = "Tidak ada sinyal BBMA aktif pada bar acuan."
  tpw_warning = is_tpw_sell or is_tpw_buy

  # Prioritas penentuan kondisi per TF
  if is_re_sell:
    bias = "SELL"
    signal_code = "REENTRY_SELL"
    status = "RE-ENTRY SELL (MA 5/10 setelah CSAK/CSM)"
    detail = "Reject di WMA High 5/10 setelah sinyal CSAK/Momentum Sell."
  elif is_re_buy:
    bias = "BUY"
    signal_code = "REENTRY_BUY"
    status = "RE-ENTRY BUY (MA 5/10 setelah CSAK/CSM)"
    detail = "Reject di WMA Low 5/10 setelah sinyal CSAK/Momentum Buy."
  elif is_csm_kuat_sell:
    bias = "SELL"
    signal_code = "CSM_KUAT_SELL"
    status = "CSM KUAT SELL (Momentum Kuat)"
    detail = "Open & Close di luar Low BB."
  elif is_csm_kuat_buy:
    bias = "BUY"
    signal_code = "CSM_KUAT_BUY"
    status = "CSM KUAT BUY (Momentum Kuat)"
    detail = "Open & Close di luar Top BB."
  elif is_csm_sell:
    bias = "SELL"
    signal_code = "CSM_SELL"
    status = "CSM SELL (Momentum)"
    detail = "Close menembus keluar Low BB."
  elif is_csm_buy:
    bias = "BUY"
    signal_code = "CSM_BUY"
    status = "CSM BUY (Momentum)"
    detail = "Close menembus keluar Top BB."
  elif is_csak_sell:
    bias = "SELL"
    signal_code = "CSAK_SELL"
    status = "CSAK SELL (Arah Kukuh)"
    detail = "Close di bawah Mid BB serta seluruh WMA High/Low 5 & 10."
  elif is_csak_buy:
    bias = "BUY"
    signal_code = "CSAK_BUY"
    status = "CSAK BUY (Arah Kukuh)"
    detail = "Close di atas Mid BB serta seluruh WMA High/Low 5 & 10."
  elif is_mhv_sell:
    bias = "SELL"
    signal_code = "MHV_SELL"
    status = "MHV SELL"
    detail = "Gagal menembus Top BB setelah Extreme sebelumnya."
  elif is_mhv_buy:
    bias = "BUY"
    signal_code = "MHV_BUY"
    status = "MHV BUY"
    detail = "Gagal menembus Low BB setelah Extreme sebelumnya."
  elif is_rej_ema_sell:
    bias = "SELL"
    signal_code = "REJECT_EMA50_SELL"
    status = "REJECT EMA 50 SELL (Konfirmasi)"
    detail = "Harga tertolak ke bawah EMA 50 & ditutup di bawah Mid BB."
  elif is_rej_ema_buy:
    bias = "BUY"
    signal_code = "REJECT_EMA50_BUY"
    status = "REJECT EMA 50 BUY (Konfirmasi)"
    detail = "Harga memantul dari EMA 50 & ditutup di atas Mid BB."
  elif is_rej_mid_sell:
    bias = "SELL"
    signal_code = "REJECT_MIDBB_SELL"
    status = "REJECT MID BB SELL (Konfirmasi)"
    detail = "Harga menyentuh Mid BB lalu ditutup kembali di bawah Mid BB."
  elif is_rej_mid_buy:
    bias = "BUY"
    signal_code = "REJECT_MIDBB_BUY"
    status = "REJECT MID BB BUY (Konfirmasi)"
    detail = "Harga menyentuh Mid BB lalu ditutup kembali di atas Mid BB."
  elif is_ext_sell:
    bias = "SELL"
    signal_code = "EXTREME_SELL"
    status = "EXTREME SELL"
    detail = "WMA High 5 melewati Top BB lalu Close kembali ke dalam band."
  elif is_ext_buy:
    bias = "BUY"
    signal_code = "EXTREME_BUY"
    status = "EXTREME BUY"
    detail = "WMA Low 5 melewati Low BB lalu Close kembali ke dalam band."
  elif is_re_sell_raw_only:
    bias = "NEUTRAL"
    signal_code = "INVALID_REENTRY_SELL"
    status = "RE-ENTRY SELL DITOLAK (Tanpa CSAK/CSM)"
    detail = (
        "Ada sentuhan/reject MA 5/10 High, tetapi belum didahului"
        " CSAK/Momentum Sell."
    )
  elif is_re_buy_raw_only:
    bias = "NEUTRAL"
    signal_code = "INVALID_REENTRY_BUY"
    status = "RE-ENTRY BUY DITOLAK (Tanpa CSAK/CSM)"
    detail = (
        "Ada sentuhan/reject MA 5/10 Low, tetapi belum didahului"
        " CSAK/Momentum Buy."
    )

  if is_tpw_sell:
    status += " + ⚠️ TPW SELL"
    detail += " | Harga menyentuh Mid BB (TPW Sell aktif)."
  elif is_tpw_buy:
    status += " + ⚠️ TPW BUY"
    detail += " | Harga menyentuh Mid BB (TPW Buy aktif)."

  return {
      "price": c_price,
      "live_price": live_close,
      "signal_code": signal_code,
      "status": status,
      "bias": bias,
      "tpw_warning": tpw_warning,
      "top_bb": top_bb,
      "bot_bb": bot_bb,
      "mid_bb": mid_bb,
      "ema50": ema50,
      "detail": detail,
  }


# -----------------------------------------------------------------
# 3. KALKULATOR RISK MANAGEMENT XAUUSD
# -----------------------------------------------------------------
def calculate_trade_levels(
    is_valid,
    bias,
    live_entry_price,
    top_bb,
    mid_bb,
    bot_bb,
    account_risk,
    acc_type,
):
  if not is_valid or bias not in ("BUY", "SELL") or live_entry_price <= 0:
    return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

  dollar_per_point_per_lot = 100.0 if "Standard" in acc_type else 1.0

  if bias == "BUY":
    entry = round(live_entry_price, 2)
    sl = round(bot_bb - 2.0, 2)
    tp1 = round(mid_bb, 2)
    tp2 = round(top_bb - 2.0, 2)
    tp3 = round(top_bb, 2)
    risk_dollars_move = max(entry - sl, 0.5)
    reward_dollars_move = max(tp2 - entry, 0.0)
  else:
    entry = round(live_entry_price, 2)
    sl = round(top_bb + 2.0, 2)
    tp1 = round(mid_bb, 2)
    tp2 = round(bot_bb + 2.0, 2)
    tp3 = round(bot_bb, 2)
    risk_dollars_move = max(sl - entry, 0.5)
    reward_dollars_move = max(entry - tp2, 0.0)

  risk_pips = round(risk_dollars_move * 10, 1)
  rrr = (
      round(reward_dollars_move / risk_dollars_move, 2)
      if risk_dollars_move > 0
      else 0.0
  )
  raw_lot = account_risk / (risk_dollars_move * dollar_per_point_per_lot)
  lot_size = max(round(raw_lot, 2), 0.01)

  return entry, sl, tp1, tp2, tp3, rrr, risk_pips, lot_size


# -----------------------------------------------------------------
# 4. TARIK DATA & EVALUASI VALID RE-ENTRY (TF1 -> TF2 -> TF3)
# -----------------------------------------------------------------
with st.spinner("Menganalisis aturan Valid Re-Entry BBMA Fuji V7..."):
  df_1h = fetch_tf_data("1h", "30d", max_lookback=lookback_window)
  df_15m = fetch_tf_data("15m", "10d", max_lookback=lookback_window)
  df_5m = fetch_tf_data("5m", "5d", max_lookback=lookback_window)
  df_1m = fetch_tf_data("1m", "2d", max_lookback=lookback_window)
  df_1d = fetch_tf_data("1d", "1y", max_lookback=lookback_window)
  df_4h = resample_to_h4(df_1h, max_lookback=lookback_window)


def evaluate_valid_reentry(tf1_code, tf2_code, tf3_code):
  d1 = analyze_tf_bbma(globals()[f"df_{tf1_code}"], use_closed_candle)
  d2 = analyze_tf_bbma(globals()[f"df_{tf2_code}"], use_closed_candle)
  d3 = analyze_tf_bbma(globals()[f"df_{tf3_code}"], use_closed_candle)

  # 1. Syarat TF1: Wajib Re-Entry Buy/Sell sah (MA 5/10 setelah CSAK/Momentum) & bebas TPW
  tf1_re_buy = d1["signal_code"] == "REENTRY_BUY"
  tf1_re_sell = d1["signal_code"] == "REENTRY_SELL"

  if not (tf1_re_buy or tf1_re_sell):
    return {
        "is_valid": False,
        "valid_signal": "⏳ MENUNGGU RE-ENTRY TF1",
        "decision_bias": "NEUTRAL",
        "kesimpulan": (
            f"ℹ️ Belum ada **Re-Entry sah** di area MA 5/10 pada"
            f" **{tf1_code.upper()}** (wajib didahului CSAK/Momentum searah)."
            f" Status {tf1_code.upper()} saat ini: **{d1['status']}**."
        ),
        "tf_data": {"tf1": d1, "tf2": d2, "tf3": d3},
    }

  target_bias = "BUY" if tf1_re_buy else "SELL"

  if d1["tpw_warning"]:
    return {
        "is_valid": False,
        "valid_signal": f"⚠️ TPW AKTIF DI {tf1_code.upper()}",
        "decision_bias": "NEUTRAL",
        "kesimpulan": (
            f"🛑 **Re-Entry {target_bias} di {tf1_code.upper()} tertahan TPW.**"
            " Tunggu siklus baru setelah TPW selesai."
        ),
        "tf_data": {"tf1": d1, "tf2": d2, "tf3": d3},
    }

  # 2. Syarat TF2: Konfirmasi BBMA searah + Reject Mid BB / Reject EMA 50 searah
  valid_tf2_codes = (
      {
          "REENTRY_BUY",
          "CSAK_BUY",
          "CSM_BUY",
          "CSM_KUAT_BUY",
          "MHV_BUY",
          "REJECT_MIDBB_BUY",
          "REJECT_EMA50_BUY",
      }
      if target_bias == "BUY"
      else {
          "REENTRY_SELL",
          "CSAK_SELL",
          "CSM_SELL",
          "CSM_KUAT_SELL",
          "MHV_SELL",
          "REJECT_MIDBB_SELL",
          "REJECT_EMA50_SELL",
      }
  )

  # 3. Syarat TF3: Trigger validasi BBMA searah untuk eksekusi
  valid_tf3_codes = (
      {
          "REENTRY_BUY",
          "CSAK_BUY",
          "CSM_BUY",
          "CSM_KUAT_BUY",
          "MHV_BUY",
      }
      if target_bias == "BUY"
      else {
          "REENTRY_SELL",
          "CSAK_SELL",
          "CSM_SELL",
          "CSM_KUAT_SELL",
          "MHV_SELL",
      }
  )

  tf2_valid = (d2["bias"] == target_bias) and (
      d2["signal_code"] in valid_tf2_codes
  )
  tf3_valid = (d3["bias"] == target_bias) and (
      d3["signal_code"] in valid_tf3_codes
  )

  if tf2_valid and tf3_valid:
    return {
        "is_valid": True,
        "valid_signal": f"✅ VALID RE-ENTRY {target_bias}",
        "decision_bias": target_bias,
        "kesimpulan": (
            f"🔥 **Valid Re-Entry {target_bias} Terkonfirmasi!**"
            f" {tf1_code.upper()} ({d1['status']}) divalidasi oleh"
            f" {tf2_code.upper()} ({d2['status']}) dan {tf3_code.upper()}"
            f" ({d3['status']})."
        ),
        "tf_data": {"tf1": d1, "tf2": d2, "tf3": d3},
    }

  pending_reasons = []
  if not tf2_valid:
    pending_reasons.append(
        f"{tf2_code.upper()} belum konfirmasi {target_bias} (sinyal BBMA /"
        f" Reject Mid BB / Reject EMA 50) — saat ini: {d2['status']}"
    )
  if not tf3_valid:
    pending_reasons.append(
        f"{tf3_code.upper()} belum validasi {target_bias} ({d3['status']})"
    )

  return {
      "is_valid": False,
      "valid_signal": f"⏳ MENUNGGU TF2/TF3 ({target_bias})",
      "decision_bias": "NEUTRAL",
      "kesimpulan": (
          f"⚠️ Re-Entry {target_bias} di {tf1_code.upper()} terdeteksi, namun"
          " **belum valid**: " + " | ".join(pending_reasons)
      ),
      "tf_data": {"tf1": d1, "tf2": d2, "tf3": d3},
  }


tf_labels = {
    "1d": "Daily (D1)",
    "4h": "H4",
    "1h": "H1",
    "15m": "M15",
    "5m": "M5",
    "1m": "M1",
}

# -----------------------------------------------------------------
# 5. TAMPILAN ANTARMUKA UTAMA (UI DASHBOARD)
# -----------------------------------------------------------------
live_price = float(df_1h["Close"].iloc[-1]) if not df_1h.empty else 0.0
st.metric("Harga Live XAUUSD", f"${live_price:,.2f}")
st.markdown("---")
st.subheader(f"🎯 Matriks Valid Re-Entry BBMA Fuji V7 | Paket: {tf_package}")

tab1, tab2, tab3, tab4 = st.tabs([
    "D1 ➔ H4 ➔ H1",
    "H4 ➔ H1 ➔ M15",
    "H1 ➔ M15 ➔ M5",
    "M15 ➔ M5 ➔ M1",
])


def render_tab_content(tf1, tf2, tf3):
  eval_res = evaluate_valid_reentry(tf1, tf2, tf3)
  data = eval_res["tf_data"]
  d_exec = data["tf3"]
  decision_bias = eval_res["decision_bias"]

  entry, sl, tp1, tp2, tp3, rrr, risk_pips, lot_size = calculate_trade_levels(
      eval_res["is_valid"],
      decision_bias,
      d_exec["live_price"],
      d_exec["top_bb"],
      d_exec["mid_bb"],
      d_exec["bot_bb"],
      risk_amount,
      account_type,
  )

  col1, col2, col3, col4 = st.columns(4)
  col1.metric("Status Validasi", eval_res["valid_signal"])
  col2.metric("Risk-to-Reward (TP2)", f"1 : {rrr}" if rrr > 0 else "-")
  col3.metric("Rekomendasi Lot", f"{lot_size} Lot" if lot_size > 0 else "-")
  col4.metric("Arah Valid", decision_bias)

  if eval_res["is_valid"]:
    st.success(eval_res["kesimpulan"])
  elif (
      "MENUNGGU TF2/TF3" in eval_res["valid_signal"]
      or "TPW" in eval_res["valid_signal"]
  ):
    st.warning(eval_res["kesimpulan"])
  else:
    st.info(eval_res["kesimpulan"])

  st.markdown("#### 📌 Matriks Multi-Timeframe BBMA Fuji V7")
  matrix_rows = [
      {
          "Peran Hirarki": f"TF 1 (Re-Entry MA 5/10 - {tf_labels[tf1]})",
          "Kondisi BBMA": data["tf1"]["status"],
          "Arah Bias": data["tf1"]["bias"],
          "Top BB": f"${data['tf1']['top_bb']:,.2f}",
          "Mid BB (SMA20)": f"${data['tf1']['mid_bb']:,.2f}",
          "EMA 50": f"${data['tf1']['ema50']:,.2f}",
          "Bottom BB": f"${data['tf1']['bot_bb']:,.2f}",
          "Keterangan": data["tf1"]["detail"],
      },
      {
          "Peran Hirarki": f"TF 2 (Konfirmasi - {tf_labels[tf2]})",
          "Kondisi BBMA": data["tf2"]["status"],
          "Arah Bias": data["tf2"]["bias"],
          "Top BB": f"${data['tf2']['top_bb']:,.2f}",
          "Mid BB (SMA20)": f"${data['tf2']['mid_bb']:,.2f}",
          "EMA 50": f"${data['tf2']['ema50']:,.2f}",
          "Bottom BB": f"${data['tf2']['bot_bb']:,.2f}",
          "Keterangan": data["tf2"]["detail"],
      },
      {
          "Peran Hirarki": f"TF 3 (Validasi Eksekusi - {tf_labels[tf3]})",
          "Kondisi BBMA": data["tf3"]["status"],
          "Arah Bias": data["tf3"]["bias"],
          "Top BB": f"${data['tf3']['top_bb']:,.2f}",
          "Mid BB (SMA20)": f"${data['tf3']['mid_bb']:,.2f}",
          "EMA 50": f"${data['tf3']['ema50']:,.2f}",
          "Bottom BB": f"${data['tf3']['bot_bb']:,.2f}",
          "Keterangan": data["tf3"]["detail"],
      },
  ]
  st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True)

  icon_label = (
      "🟢"
      if decision_bias == "BUY"
      else ("🔴" if decision_bias == "SELL" else "⚪")
  )
  st.markdown(
      f"#### 📋 Rencana Eksekusi & Manajemen Risiko ({icon_label}"
      f" {decision_bias})"
  )

  trade_table = pd.DataFrame([
      {
          "Parameter": "Harga Entry (Live TF3)",
          "Nilai Level Harga": f"${entry:,.2f}" if entry > 0 else "-",
      },
      {
          "Parameter": "Stop Loss (SL)",
          "Nilai Level Harga": f"${sl:,.2f}" if sl > 0 else "-",
      },
      {
          "Parameter": "Jarak Risiko",
          "Nilai Level Harga": (
              f"{risk_pips} Pips ({risk_pips*10:.0f} Points)"
              if risk_pips > 0
              else "-"
          ),
      },
      {
          "Parameter": "Take Profit 1 (Mid BB)",
          "Nilai Level Harga": f"${tp1:,.2f}" if tp1 > 0 else "-",
      },
      {
          "Parameter": "Take Profit 2 (Buffer BB)",
          "Nilai Level Harga": f"${tp2:,.2f}" if tp2 > 0 else "-",
      },
      {
          "Parameter": "Take Profit 3 (Extreme BB)",
          "Nilai Level Harga": f"${tp3:,.2f}" if tp3 > 0 else "-",
      },
  ])
  st.dataframe(trade_table, use_container_width=True)


with tab1:
  render_tab_content("1d", "4h", "1h")

with tab2:
  render_tab_content("4h", "1h", "15m")

with tab3:
  render_tab_content("1h", "15m", "5m")

with tab4:
  render_tab_content("15m", "5m", "1m")
