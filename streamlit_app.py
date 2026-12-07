from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# Konfigurasi Halaman
st.set_page_config(
    page_title="XAUUSD BBMA Fuji V7 Pro Screener (Strict MTF)",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ XAUUSD BBMA Fuji V7 Pro - Strict MTF Screener & Risk Calculator")
st.markdown(
    f"📅 **Waktu Akses:** {datetime.now().strftime('%A, %d %B %Y - %H:%M')} WIB | "
    "Logika diselaraskan dengan **BBMA Fuji V7 (Oma Ally)** + Gerbang Validasi"
    " Ketat **TF1 ➔ TF2 ➔ TF3**."
)


# -----------------------------------------------------------------
# 1. SIDEBAR PENGATURAN SISTEM
# -----------------------------------------------------------------
st.sidebar.header("⚙️ Konfigurasi Sistem Fuji V7")

tf_package = st.sidebar.selectbox(
    "Pilih Paket Hierarki Timeframe Utama",
    ["D1 - H4 - H1", "H4 - H1 - M15", "H1 - M15 - M5", "M15 - M5 - M1"],
    index=1,
)

use_closed_candle = st.sidebar.checkbox(
    "Gunakan Closed Candle (Anti-Repaint / Lebih Akurat)",
    value=True,
    help="Jika aktif, sinyal dievaluasi pada candle yang sudah close (iloc[-2]).",
)

strict_mode = st.sidebar.checkbox(
    "Mode Ketat Fuji MTF (Wajib TF1 + TF2 + TF3 Selaras)",
    value=True,
    help=(
        "Jika aktif, sinyal VALID hanya muncul jika TF1, TF2, dan TF3 searah"
        " serta bebas dari peringatan TPW di TF1."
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
# 2. FUNGSI INDIKATOR BBMA FUJI V7 (100% PORTING RUMUS PINE SCRIPT)
# -----------------------------------------------------------------
def calculate_wma(series, length):
  weights = np.arange(1, length + 1)
  return series.rolling(length).apply(
      lambda x: np.dot(x, weights) / weights.sum(), raw=True
  )


@st.cache_data(ttl=60)
def fetch_tf_data(interval, period="1y"):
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
          return calculate_bbma_fuji_v7(df)
    except Exception:
      continue
  return pd.DataFrame()


def calculate_bbma_fuji_v7(df):
  if df.empty or len(df) < 55:
    return df
  df = df.copy()

  # Bollinger Bands persis Fuji V7: SMA 20 & Stdev 20 * 2.0
  BBlength = 20
  BBdev = 2.0
  df["midBB"] = df["Close"].rolling(window=BBlength).mean()
  stdev = df["Close"].rolling(window=BBlength).std()
  df["topBB"] = df["midBB"] + (BBdev * stdev)
  df["lowBB"] = df["midBB"] - (BBdev * stdev)

  # WMA sesuai Fuji V7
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

  # 1. EXTREME
  df["ext_sell"] = (df["Close"] < df["topBB"]) & (
      (df["mahi5_p"] > df["topBB"]) | (df["mahi5"] > df["topBB"])
  )
  df["ext_buy"] = (df["Close"] > df["lowBB"]) & (
      (df["malo5_p"] < df["lowBB"]) | (df["malo5"] < df["lowBB"])
  )

  # 2. CSM & CSMkuat
  df["mmt_sell"] = (df["Close"] < df["lowBB"]) & (df["Open"] > df["lowBB"])
  df["mmt_buy"] = (df["Close"] > df["topBB"]) & (df["Open"] < df["topBB"])
  df["ali_sell"] = (df["Open"] < df["lowBB"]) & (df["Close"] < df["lowBB"])
  df["ali_buy"] = (df["Open"] > df["topBB"]) & (df["Close"] > df["topBB"])

  # 3. MHV (Market Hilang Volume)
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

  # 4. CSAK (Candlestick Arah Kukuh)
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

  # 5. REENTRY (reject_mahi / reject_malo)
  df["reject_mahi"] = (
      (df["High"] > df["mahi5"])
      & (df["Close"] < df["mahi5"])
      & (df["Close"] < df["mahi10"])
      & (df["Close"] < df["midBB"])
      & (df["mahi5"] < df["midBB"])
  )
  df["reject_malo"] = (
      (df["Low"] < df["malo5"])
      & (df["Close"] > df["malo5"])
      & (df["Close"] > df["malo10"])
      & (df["Close"] > df["midBB"])
      & (df["malo5"] > df["midBB"])
  )

  # 6. LOGIKA TPW (Mutable State Persis Pine Script Fuji V7)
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

  for idx in range(len(df)):
    row = df.iloc[idx]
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

  df["tpw_sell"] = tpw_sell_list
  df["tpw_buy"] = tpw_buy_list

  return df


def resample_to_h4(df_h1):
  if df_h1.empty:
    return pd.DataFrame()
  df_h4 = df_h1.resample("4h").agg({
      "Open": "first",
      "High": "max",
      "Low": "min",
      "Close": "last",
  })
  return calculate_bbma_fuji_v7(df_h4.dropna())


def analyze_tf_fuji_strict(df, closed_candle=True):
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

  is_ext_sell = bool(bar["ext_sell"])
  is_ext_buy = bool(bar["ext_buy"])
  is_mhv_sell = bool(bar["mhv_sell"])
  is_mhv_buy = bool(bar["mhv_buy"])
  is_csak_sell = bool(bar["csak_sell"])
  is_csak_buy = bool(bar["csak_buy"])
  is_csm_kuat_sell = bool(bar["ali_sell"])
  is_csm_kuat_buy = bool(bar["ali_buy"])
  is_csm_sell = bool(bar["mmt_sell"])
  is_csm_buy = bool(bar["mmt_buy"])
  is_re_sell = bool(bar["reject_mahi"])
  is_re_buy = bool(bar["reject_malo"])
  is_tpw_sell = bool(bar["tpw_sell"])
  is_tpw_buy = bool(bar["tpw_buy"])

  bias = "NEUTRAL"
  signal_code = "NONE"
  status = "NETRAL / MENUNGGU SETUP"
  detail = "Belum ada sinyal Fuji V7 aktif pada candle acuan."
  tpw_warning = is_tpw_sell or is_tpw_buy

  # Prioritas Sinyal Fuji V7 (Dari Konfirmasi Kuat ke Awal Reversal)
  # --- SISI SELL ---
  if is_re_sell:
    bias = "SELL"
    signal_code = "REENTRY_SELL"
    status = "RE-ENTRY SELL (Reject MA5/10 High)"
    detail = "Harga tertolak di area WMA High 5/10 di bawah Mid BB."
  elif is_csm_kuat_sell:
    bias = "SELL"
    signal_code = "CSM_KUAT_SELL"
    status = "CSM KUAT SELL (Momentum Ekstrem)"
    detail = "Open dan Close berada di luar Low BB (tekanan turun kuat)."
  elif is_csm_sell:
    bias = "SELL"
    signal_code = "CSM_SELL"
    status = "CSM SELL (Momentum)"
    detail = "Candle Close menembus keluar Low BB."
  elif is_csak_sell:
    bias = "SELL"
    signal_code = "CSAK_SELL"
    status = "CSAK SELL (Arah Kukuh)"
    detail = "Close menembus Mid BB serta seluruh WMA High/Low 5 & 10."
  elif is_mhv_sell:
    bias = "SELL"
    signal_code = "MHV_SELL"
    status = "MHV SELL (Market Hilang Volume)"
    detail = "Gagal menembus Top BB setelah Extreme sebelumnya."
  elif is_ext_sell:
    bias = "SELL"
    signal_code = "EXTREME_SELL"
    status = "EXTREME SELL (Peringatan Awal)"
    detail = "WMA High 5 keluar Top BB lalu Close kembali ke dalam band."

  # --- SISI BUY ---
  elif is_re_buy:
    bias = "BUY"
    signal_code = "REENTRY_BUY"
    status = "RE-ENTRY BUY (Reject MA5/10 Low)"
    detail = "Harga tertolak di area WMA Low 5/10 di atas Mid BB."
  elif is_csm_kuat_buy:
    bias = "BUY"
    signal_code = "CSM_KUAT_BUY"
    status = "CSM KUAT BUY (Momentum Ekstrem)"
    detail = "Open dan Close berada di luar Top BB (tekanan naik kuat)."
  elif is_csm_buy:
    bias = "BUY"
    signal_code = "CSM_BUY"
    status = "CSM BUY (Momentum)"
    detail = "Candle Close menembus keluar Top BB."
  elif is_csak_buy:
    bias = "BUY"
    signal_code = "CSAK_BUY"
    status = "CSAK BUY (Arah Kukuh)"
    detail = "Close menembus Mid BB serta seluruh WMA High/Low 5 & 10."
  elif is_mhv_buy:
    bias = "BUY"
    signal_code = "MHV_BUY"
    status = "MHV BUY (Market Hilang Volume)"
    detail = "Gagal menembus Low BB setelah Extreme sebelumnya."
  elif is_ext_buy:
    bias = "BUY"
    signal_code = "EXTREME_BUY"
    status = "EXTREME BUY (Peringatan Awal)"
    detail = "WMA Low 5 keluar Low BB lalu Close kembali ke dalam band."

  # Tambahkan peringatan TPW jika muncul bersamaan
  if is_tpw_sell:
    status += " + ⚠️ TPW SELL"
    detail += " | Peringatan TPW Sell (harga menyentuh Mid BB)."
  elif is_tpw_buy:
    status += " + ⚠️ TPW BUY"
    detail += " | Peringatan TPW Buy (harga menyentuh Mid BB)."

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
# 3. KALKULATOR RISK MANAGEMENT XAUUSD (STANDARD & CENT)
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

  # Nilai per 1.00 lot untuk setiap $1.00 pergerakan harga XAUUSD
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
# 4. TARIK DATA & EVALUASI STRICT MTF FUJI V7
# -----------------------------------------------------------------
with st.spinner("Menganalisis logika BBMA Fuji V7 Strict MTF XAUUSD..."):
  df_1h = fetch_tf_data("1h", "30d")
  df_15m = fetch_tf_data("15m", "10d")
  df_5m = fetch_tf_data("5m", "5d")
  df_1m = fetch_tf_data("1m", "2d")
  df_1d = fetch_tf_data("1d", "1y")
  df_4h = resample_to_h4(df_1h)


def evaluate_xauusd_fuji_strict(tf1_code, tf2_code, tf3_code, is_strict=True):
  d1 = analyze_tf_fuji_strict(globals()[f"df_{tf1_code}"], use_closed_candle)
  d2 = analyze_tf_fuji_strict(globals()[f"df_{tf2_code}"], use_closed_candle)
  d3 = analyze_tf_fuji_strict(globals()[f"df_{tf3_code}"], use_closed_candle)

  tf1_bias = d1["bias"]
  tf2_bias = d2["bias"]
  tf3_bias = d3["bias"]

  # Syarat validitas Fuji V7 Strict:
  # 1. TF1 bukan EXTREME mentah saja (harus minimal MHV, CSAK, CSM, atau REENTRY)
  tf1_confirmed_signals = {
      "MHV_BUY",
      "CSAK_BUY",
      "CSM_BUY",
      "CSM_KUAT_BUY",
      "REENTRY_BUY",
      "MHV_SELL",
      "CSAK_SELL",
      "CSM_SELL",
      "CSM_KUAT_SELL",
      "REENTRY_SELL",
  }
  # 2. TF3 wajib punya trigger eksekusi (REENTRY, CSAK, atau CSM searah)
  tf3_entry_triggers = {
      "REENTRY_BUY",
      "CSAK_BUY",
      "CSM_BUY",
      "CSM_KUAT_BUY",
      "REENTRY_SELL",
      "CSAK_SELL",
      "CSM_SELL",
      "CSM_KUAT_SELL",
  }

  is_valid_entry = False
  decision_bias = "NEUTRAL"

  if tf1_bias in ("BUY", "SELL"):
    if d1["tpw_warning"]:
      valid_signal = "⚠️ TPW AKTIF DI TF1 (HOLD)"
      kesimpulan = (
          f"🛑 **Tahan Entry!** Terdeteksi peringatan **TPW** di"
          f" {tf1_code.upper()}. Tunggu siklus baru terbentuk."
      )
    elif is_strict:
      tf1_ok = d1["signal_code"] in tf1_confirmed_signals
      tf2_ok = tf2_bias == tf1_bias
      tf3_ok = (tf3_bias == tf1_bias) and (
          d3["signal_code"] in tf3_entry_triggers
      )

      if tf1_ok and tf2_ok and tf3_ok:
        is_valid_entry = True
        decision_bias = tf1_bias
        valid_signal = f"✅ VALID ENTRY {tf1_bias}"
        kesimpulan = (
            f"🔥 **Valid Strict Fuji V7 ({tf1_bias})!** {tf1_code.upper()}"
            f" ({d1['status']}) ➔ {tf2_code.upper()} ({d2['status']}) ➔"
            f" {tf3_code.upper()} ({d3['status']}) selaras."
        )
      else:
        missing = []
        if not tf1_ok:
          missing.append(
              f"{tf1_code.upper()} baru EXTREME awal (tunggu MHV/CSAK)"
          )
        if not tf2_ok:
          missing.append(
              f"{tf2_code.upper()} belum konfirmasi {tf1_bias} (saat ini:"
              f" {tf2_bias})"
          )
        if not tf3_ok:
          missing.append(
              f"{tf3_code.upper()} belum ada trigger REENTRY/CSAK/CSM"
              f" {tf1_bias}"
          )

        valid_signal = f"⏳ MENUNGGU KONFIRMASI ({tf1_bias})"
        kesimpulan = "⚠️ **Belum Valid Entry:** " + " | ".join(missing)
    else:
      is_valid_entry = True
      decision_bias = tf1_bias
      valid_signal = f"🔥 SETUP TF1 AKTIF ({tf1_bias})"
      kesimpulan = (
          f"ℹ️ Mode Longgar aktif berdasarkan {tf1_code.upper()}:"
          f" **{d1['status']}**."
      )
  else:
    valid_signal = "⏳ PASAR NETRAL"
    kesimpulan = (
        f"ℹ️ Acuan {tf1_code.upper()} belum memunculkan sinyal Fuji V7."
        " Disarankan **Wait & See**."
    )

  return {
      "is_valid": is_valid_entry,
      "valid_signal": valid_signal,
      "decision_bias": decision_bias,
      "kesimpulan": kesimpulan,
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
st.subheader(
    f"🎯 Matriks Fuji V7 BBMA XAUUSD | Mode: {'STRICT MTF' if strict_mode else 'LONGGAR'}"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "D1 ➔ H4 ➔ H1",
    "H4 ➔ H1 ➔ M15",
    "H1 ➔ M15 ➔ M5",
    "M15 ➔ M5 ➔ M1",
])


def render_tab_content(tf1, tf2, tf3):
  eval_res = evaluate_xauusd_fuji_strict(tf1, tf2, tf3, strict_mode)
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
  col1.metric("Status Keputusan", eval_res["valid_signal"])
  col2.metric("Risk-to-Reward (TP2)", f"1 : {rrr}" if rrr > 0 else "-")
  col3.metric("Rekomendasi Lot", f"{lot_size} Lot" if lot_size > 0 else "-")
  col4.metric("Arah Eksekusi", decision_bias)

  if eval_res["is_valid"]:
    st.success(eval_res["kesimpulan"])
  elif "MENUNGGU" in eval_res["valid_signal"] or "TPW" in eval_res["valid_signal"]:
    st.warning(eval_res["kesimpulan"])
  else:
    st.info(eval_res["kesimpulan"])

  st.markdown("#### 📌 Matriks Multi-Timeframe Fuji V7")
  matrix_rows = [
      {
          "Peran Hirarki": f"TF1 (Acuan Utama - {tf_labels[tf1]})",
          "Sinyal Fuji V7": data["tf1"]["status"],
          "Arah Bias": data["tf1"]["bias"],
          "Top BB": f"${data['tf1']['top_bb']:,.2f}",
          "Mid BB (SMA20)": f"${data['tf1']['mid_bb']:,.2f}",
          "EMA 50": f"${data['tf1']['ema50']:,.2f}",
          "Bottom BB": f"${data['tf1']['bot_bb']:,.2f}",
          "Keterangan": data["tf1"]["detail"],
      },
      {
          "Peran Hirarki": f"TF2 (Konfirmasi - {tf_labels[tf2]})",
          "Sinyal Fuji V7": data["tf2"]["status"],
          "Arah Bias": data["tf2"]["bias"],
          "Top BB": f"${data['tf2']['top_bb']:,.2f}",
          "Mid BB (SMA20)": f"${data['tf2']['mid_bb']:,.2f}",
          "EMA 50": f"${data['tf2']['ema50']:,.2f}",
          "Bottom BB": f"${data['tf2']['bot_bb']:,.2f}",
          "Keterangan": data["tf2"]["detail"],
      },
      {
          "Peran Hirarki": f"TF3 (Eksekusi - {tf_labels[tf3]})",
          "Sinyal Fuji V7": data["tf3"]["status"],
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
