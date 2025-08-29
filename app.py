
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import yfinance as yf
from datetime import datetime, timedelta

st.set_page_config(page_title="AI Trading Dashboard — Dropdown", page_icon="📈", layout="wide")

# ---------- Symbol catalogs (friendly -> Yahoo symbol) ----------
FOREX = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "USD/CHF": "USDCHF=X",
    "AUD/USD": "AUDUSD=X",
    "NZD/USD": "NZDUSD=X",
    "USD/CAD": "USDCAD=X",
    "EUR/JPY": "EURJPY=X",
    "GBP/JPY": "GBPJPY=X",
    "EUR/GBP": "EURGBP=X",
}

CRYPTO = {
    "Bitcoin (BTC)": "BTC-USD",
    "Ethereum (ETH)": "ETH-USD",
    "BNB": "BNB-USD",
    "Solana (SOL)": "SOL-USD",
    "XRP": "XRP-USD",
    "Cardano (ADA)": "ADA-USD",
    "Dogecoin (DOGE)": "DOGE-USD",
    "Litecoin (LTC)": "LTC-USD",
    "Polygon (MATIC)": "MATIC-USD",
}

STOCKS = {
    "Apple (AAPL)": "AAPL",
    "Microsoft (MSFT)": "MSFT",
    "NVIDIA (NVDA)": "NVDA",
    "Amazon (AMZN)": "AMZN",
    "Tesla (TSLA)": "TSLA",
    "Alphabet (GOOGL)": "GOOGL",
    "Meta (META)": "META",
    "AMD (AMD)": "AMD",
    "Netflix (NFLX)": "NFLX",
    "JP Morgan (JPM)": "JPM",
}

TF_MAP = {
    "1M": ("1m", "7d"),
    "5M": ("5m", "30d"),
    "15M": ("15m", "60d"),
    "30M": ("30m", "60d"),
    "1H": ("60m", "730d"),  # 2y
    "1D": ("1d", "10y"),
}

# ---------- Helpers ----------
def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(gain).rolling(length).mean()
    roll_down = pd.Series(loss).rolling(length).mean()
    rs = roll_up / (roll_down + 1e-9)
    rsi_val = 100.0 - (100.0 / (1.0 + rs))
    rsi_val.index = series.index
    return rsi_val

def macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

@st.cache_data(show_spinner=False, ttl=300)
def load_data(yahoo_symbol: str, interval: str, period: str) -> pd.DataFrame:
    df = yf.download(yahoo_symbol, interval=interval, period=period, auto_adjust=True, progress=False)
    # yfinance returns multiindex col sometimes; normalize
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.dropna()
    return df

def build_signal(df: pd.DataFrame):
    close = df["Close"]
    e9 = ema(close, 9)
    e21 = ema(close, 21)
    r14 = rsi(close, 14)
    macd_line, sig_line, hist = macd(close, 12, 26, 9)

    last = df.index[-1]
    confluence = 0
    reasons = []

    if e9.iloc[-1] > e21.iloc[-1]:
        confluence += 1; reasons.append("EMA9 > EMA21 (uptrend)")
    else:
        reasons.append("EMA9 < EMA21 (downtrend)")

    if macd_line.iloc[-1] > sig_line.iloc[-1] and hist.iloc[-1] > 0:
        confluence += 1; reasons.append("MACD bullish")
    elif macd_line.iloc[-1] < sig_line.iloc[-1] and hist.iloc[-1] < 0:
        reasons.append("MACD bearish")

    if 45 <= r14.iloc[-1] <= 65:
        confluence += 1; reasons.append("RSI neutral (room to move)")
    elif r14.iloc[-1] < 35:
        reasons.append("RSI oversold (possible bounce)")
    elif r14.iloc[-1] > 70:
        reasons.append("RSI overbought (possible pullback)")

    # basic rule
    if confluence >= 2 and e9.iloc[-1] > e21.iloc[-1]:
        signal = "Buy"
    elif confluence >= 2 and e9.iloc[-1] < e21.iloc[-1]:
        signal = "Sell"
    else:
        signal = "Neutral"

    accuracy = int(np.clip(60 + confluence * 10, 60, 90))

    # Package
    info = {
        "time": str(last),
        "price": round(close.iloc[-1], 5) if close.iloc[-1] < 1000 else round(float(close.iloc[-1]), 2),
        "ema9": float(e9.iloc[-1]),
        "ema21": float(e21.iloc[-1]),
        "rsi": float(r14.iloc[-1]),
        "macd": float(macd_line.iloc[-1]),
        "macd_signal": float(sig_line.iloc[-1]),
        "macd_hist": float(hist.iloc[-1]),
        "reasons": reasons,
    }
    return signal, accuracy, info, e9, e21, r14, macd_line, sig_line

# ---------- UI ----------
st.title("Quotex Signal App — Real Markets (No Typing)")
st.caption("Forex + Crypto + Stocks • ড্রপডাউন থেকে সিলেক্ট করলেই হবে • ডাটা: Yahoo Finance")

col1, col2, col3 = st.columns([1,1,1])

with col1:
    market = st.selectbox("Market", ["Forex", "Crypto", "Stocks"])

if market == "Forex":
    catalog = FOREX
elif market == "Crypto":
    catalog = CRYPTO
else:
    catalog = STOCKS

with col2:
    symbol_name = st.selectbox("Instrument", list(catalog.keys()))
    yahoo_symbol = catalog[symbol_name]

with col3:
    tf_label = st.selectbox("Timeframe", list(TF_MAP.keys()))
    interval, period = TF_MAP[tf_label]

run = st.button("🔎 Generate Signal")

if run:
    with st.spinner("Loading market data & computing signals..."):
        df = load_data(yahoo_symbol, interval, period)
        if df.empty or len(df) < 60:
            st.error("ডাটা পাওয়া যায়নি বা খুব কম। অন্য টাইমফ্রেম/ইন্সট্রুমেন্ট চেষ্টা করুন।")
        else:
            signal, accuracy, info, e9, e21, r14, macd_line, sig_line = build_signal(df)

            # Summary box
            st.success(f"মার্কেট: **{market}** | সিম্বল: **{symbol_name}** | টাইমফ্রেম: **{tf_label}**")
            st.info(f"সিগন্যাল: **{signal}** | Confidence: **{accuracy}%** | Last Price: **{info['price']}** | Time: {info['time']}")

            with st.expander("Why this signal? (rules hit)", expanded=False):
                for s in info["reasons"]:
                    st.write("•", s)

            # Plot
            plot_df = df.copy()
            plot_df["EMA9"] = e9
            plot_df["EMA21"] = e21
            fig = px.line(plot_df, x=plot_df.index, y=["Close","EMA9","EMA21"], title=f"{symbol_name} ({tf_label})")
            st.plotly_chart(fig, use_container_width=True)

            # Extra indicators
            c1, c2, c3 = st.columns(3)
            c1.metric("RSI(14)", f"{info['rsi']:.1f}")
            c2.metric("MACD", f"{info['macd']:.4f}")
            c3.metric("Signal", f"{signal} ({accuracy}%)")

            st.caption("⚠️ এটি শিক্ষামূলক টুল—কোনো গ্যারান্টি নয়। রিস্ক ম্যানেজমেন্ট ফলো করুন।")
else:
    st.warning("উপরে Market, Instrument ও Timeframe সিলেক্ট করে **🔎 Generate Signal** চাপুন।")
