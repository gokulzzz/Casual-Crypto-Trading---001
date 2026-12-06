from pathlib import Path
"""
=====================================================================
CRYPTO PRICE PREDICTOR + TREND SCANNER + AUTOMATED PAPER TRADING
=====================================================================

Data source  : Binance (public market data) through CCXT.
               Live prices / order book come from the Binance
               WebSocket streams, with an automatic REST-polling
               fallback. NO API KEY IS REQUIRED (market data only).
               Set CRYPTO_EXCHANGE in .env to use another exchange
               supported by CCXT (bybit, okx, kraken, coinbase ...).

News         : CryptoCompare news API (public) scored with NLTK VADER
               (crypto-tuned lexicon) -> news_sentiment / news_volume.
Derivatives  : CCXT perpetual futures: funding rate + open interest
               -> funding / OI trend / OI-vs-price divergence features.
Labels       : Triple-Barrier (Lopez de Prado): TP = at least 2x padded stop,
               SL = horizon-specific ATR stop with volatility padding, vertical barrier = N candles.
               The classifier predicts which barrier is hit first.
Meta filter  : trades only when classifier confidence, 15m ADX and news
               sentiment all confirm the bias (see META_* settings).

Predictions  : active 5 minute, 15 minute, 1 hour, 4 hour and next-day
               horizons (1 minute remains on-demand only). One model bundle per
               symbol and horizon (falls back to scikit-learn
               HistGradientBoosting when LightGBM is not installed).
               Every bundle is validated on unseen data, and its
               forecast is shrunk toward the live price when the
               validation shows no real edge. Nothing here is
               financial advice and no model can guarantee accuracy.

Trading      : Paper by default; optional CCXT spot/perpetual live execution
               requires explicit environment opt-in. Trades are opened only
               from Trend Scanner picks.

Run          : python app_crypto.py   ->   http://localhost:5005
=====================================================================
"""

import os
import re
import json
import math
import time
import uuid
import threading
import traceback
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request

import ccxt
import requests
from data_validator import DataValidator
from feeder import normalize_ohlcv, normalize_order_book, binance_streams
from advanced_quant_features import BOOK_FEATURES, feature_frame, record_book, record_trade
from executer import CCXTExecutor

try:
    import lightgbm as lgb
    HAVE_LGB = True
except Exception:  # pragma: no cover
    lgb = None
    HAVE_LGB = False

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

try:
    import websocket  # websocket-client
    HAVE_WS = True
except Exception:  # pragma: no cover
    websocket = None
    HAVE_WS = False

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__)


def _env_bool(name, default):
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name, default):
    try:
        return float(os.getenv(name, default))
    except Exception:
        return float(default)


def _env_int(name, default):
    try:
        return int(float(os.getenv(name, default)))
    except Exception:
        return int(default)


SCAN_MIN_SCORE = 0.0


def execution_min_score(horizon):
    configured = EXECUTION_4H_MIN_SCORE if horizon == "4h" else EXECUTION_1D_MIN_SCORE
    return max(SCAN_MIN_SCORE, configured)


def execution_min_confidence(horizon):
    return EXECUTION_4H_MIN_CONFIDENCE if horizon == "4h" else EXECUTION_1D_MIN_CONFIDENCE


def execution_pick_eligible(pick):
    horizon = pick.get("signal_horizon")
    return bool(
        horizon in EXECUTION_HORIZON_WEIGHTS
        and pick.get("signal") in {"LONG", "SHORT"}
        and pick.get("tradeable")
        and abs(float(pick.get("score") or 0)) >= SCAN_MIN_SCORE
        and abs(float(pick.get("score") or 0)) >= execution_min_score(horizon)
        and float(pick.get("confidence") or 0) / 100 >= execution_min_confidence(horizon))


def utc_now():
    return datetime.now(timezone.utc)


def iso(ts):
    """Epoch seconds / Timestamp / datetime -> ISO-8601 UTC string."""
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    if isinstance(ts, pd.Timestamp):
        ts = ts.to_pydatetime()
    return ts.astimezone(timezone.utc).isoformat()


def _num(value, digits=None):
    """JSON-safe float (NaN / inf -> None)."""
    try:
        value = float(value)
    except Exception:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, digits) if digits is not None else value


# =====================================================================
# STORAGE
# =====================================================================

MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
BACKTEST_DIR = os.path.join(BASE_DIR, "backtest_results")
PAPER_TRADES_FILE = os.path.join(BASE_DIR, "paper_trades.json")
for _d in (MODEL_DIR, BACKTEST_DIR):
    os.makedirs(_d, exist_ok=True)

# =====================================================================
# UNIVERSE / TIMEFRAMES / HORIZONS
# =====================================================================

DEFAULT_CRYPTO_SYMBOLS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
    "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT", "NEAR/USDT",
    "SUI/USDT", "APT/USDT",
]

_env_symbols = os.getenv("CRYPTO_SYMBOLS", "").strip()
TRACKED_SYMBOLS = (
    [s.strip().upper() for s in _env_symbols.split(",") if s.strip()]
    if _env_symbols else list(DEFAULT_CRYPTO_SYMBOLS)
)

DEFAULT_QUOTE = os.getenv("CRYPTO_QUOTE", "USDT").upper()
CONTEXT_SYMBOL = "BTC/USDT"  # market-wide context feature for altcoins

TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}

# Each horizon is trained on candles of `tf`. Two heads per horizon:
#  * price regression: the close `steps` candles after the last closed one
#  * triple-barrier classifier: which barrier is hit first within `vb`
#    candles (see TB_* settings). This head drives the trade signals.
#   Active horizons: 5m / 15m / 1h / 4h / next day. 1m remains on-demand only.
#   1d ("next day")    : the price 24 hours ahead (24 x 1h candles)
HORIZONS = {
    "1m":  dict(tf="1m",  steps=1,  vb=20, label="Next 1 minute",   train_candles=6000, retrain_s=30 * 60),
    "5m":  dict(tf="5m",  steps=1,  vb=20, label="Next 5 minutes",  train_candles=6000, retrain_s=60 * 60),
    "15m": dict(tf="15m", steps=1,  vb=20, label="Next 15 minutes", train_candles=6000, retrain_s=3 * 3600),
    "1h":  dict(tf="1h",  steps=1,  vb=20, label="Next 1 hour",     train_candles=6000, retrain_s=6 * 3600),
    "4h":  dict(tf="4h",  steps=1,  vb=20, label="Next 4 hours",    train_candles=6000, retrain_s=12 * 3600),
    "1d":  dict(tf="1h",  steps=24, vb=24, label="Next day (24h)",  train_candles=6000, retrain_s=12 * 3600),
}
HORIZONS["15m"]["atr_windows"] = (14, 28)
HORIZONS["1h"]["atr_windows"] = (14, 28)
for _k, _cfg in HORIZONS.items():
    _cfg["seconds"] = TF_SECONDS[_cfg["tf"]] * _cfg["steps"]
    _cfg.setdefault("atr_windows", (14,))
HORIZON_ORDER = ["5m", "15m", "1h", "4h", "1d"]


def normalize_symbol(symbol):
    """'btc', 'BTCUSDT', 'btc-usdt', 'BTC/USDT' -> 'BTC/USDT'."""
    val = (symbol or "BTC/USDT").strip().upper().replace("-", "/").replace("_", "/")
    if ":" in val:
        val = val.split(":")[0]
    if "/" in val:
        base, _, quote = val.partition("/")
        return f"{base}/{quote or DEFAULT_QUOTE}"
    for quote in ("USDT", "USDC", "BUSD", "USD"):
        if val.endswith(quote) and len(val) > len(quote):
            return f"{val[:-len(quote)]}/{quote}"
    return f"{val}/{DEFAULT_QUOTE}"


# ---- Triple-barrier labelling (Lopez de Prado) ----
TB_SL_ATR = max(0.1, _env_float("TB_SL_ATR", 1.5))
TB_MIN_RR = max(2.0, _env_float("TB_MIN_RR", 2.0))
TB_STOP_PADDING = max(1.75, _env_float("TB_STOP_PADDING", 1.75))
TB_TP_EXTENSION_FACTOR = max(1.10, _env_float("TB_TP_EXTENSION_FACTOR", 1.10))
TB_SL_ATR *= TB_STOP_PADDING
TB_TP_ATR = max(TB_MIN_RR * TB_SL_ATR,
                 _env_float("TB_TP_ATR", 3.0) * TB_STOP_PADDING)
TB_STOP_FLOOR_PCT = max(0.0, _env_float("TB_STOP_FLOOR_PCT", 0.003))
TB_BREAKEVEN_ACC = TB_SL_ATR / (TB_TP_ATR + TB_SL_ATR)   # win rate needed at 0 cost

# Apply horizon-specific base barriers, then pad stop and target together.
# The target is clamped to the shared minimum ratio after padding.
for _hkey, _tp_default, _sl_default in (
    ("15m", 3.0, 1.5), ("1h", 3.5, 1.75), ("4h", 3.0, 1.5),
):
    _cfg = HORIZONS[_hkey]
    _cfg["min_rr"] = max(2.75, TB_MIN_RR,
                         _env_float(f"TB_{_hkey.upper()}_MIN_RR", 2.75)) * TB_TP_EXTENSION_FACTOR
    _sl = max(0.1, _env_float(f"TB_{_hkey.upper()}_SL_ATR", _sl_default)) * TB_STOP_PADDING
    _cfg["sl_atr"] = _sl
    _cfg["tp_atr"] = max(_cfg["min_rr"] * _sl,
                         _env_float(f"TB_{_hkey.upper()}_TP_ATR", _tp_default) * TB_STOP_PADDING)
for _hkey, _cfg in HORIZONS.items():
    _cfg.setdefault("tp_atr", TB_TP_ATR)
    _cfg.setdefault("sl_atr", TB_SL_ATR)
    _cfg.setdefault("min_rr", TB_MIN_RR)

# ---- Meta-labelling / high-conviction trade filter ----
META_MIN_CONFIDENCE = _env_float("META_MIN_CONFIDENCE", 0.65)   # P(dir barrier | barrier hit)
META_MIN_ADX = _env_float("META_MIN_ADX", 22.0)                 # 15m ADX
META_MIN_ABS_SENTIMENT = _env_float("META_MIN_ABS_SENTIMENT", 0.15)
META_REQUIRE_NEWS = _env_bool("META_REQUIRE_NEWS", False)       # don't block setups when news is empty
META_REQUIRE_MODEL_EDGE = _env_bool("META_REQUIRE_MODEL_EDGE", True)
REGIME_FILTER_ENABLED = _env_bool("REGIME_FILTER_ENABLED", False)
REGIME_MAX_ENTROPY = _env_float("REGIME_MAX_ENTROPY", 0.95)
FUNDING_GATE = _env_bool("FUNDING_GATE", False)
FUNDING_EXTREME_PCT = _env_float("FUNDING_EXTREME_PCT", 0.10)
SCAN_TRADE_HORIZON = "4h"  # primary horizon; 1d is also eligible for execution
EXECUTION_4H_MIN_SCORE = _env_float("EXECUTION_4H_MIN_SCORE", 45.0)
EXECUTION_4H_MIN_CONFIDENCE = _env_float("EXECUTION_4H_MIN_CONFIDENCE", 0.70)
EXECUTION_1D_MIN_SCORE = _env_float("EXECUTION_1D_MIN_SCORE", 45.0)
EXECUTION_1D_MIN_CONFIDENCE = _env_float("EXECUTION_1D_MIN_CONFIDENCE", 0.70)
_EXECUTION_WEIGHT_DEFAULTS = {"4h": 0.70, "1d": 0.30}
_configured_execution_horizons = {
    item.strip().lower() for item in os.getenv("EXECUTION_HORIZONS", "4h,1d").split(",")
    if item.strip().lower() in _EXECUTION_WEIGHT_DEFAULTS
}
EXECUTION_HORIZON_WEIGHTS = {
    horizon: weight / sum(_EXECUTION_WEIGHT_DEFAULTS[h] for h in _configured_execution_horizons)
    for horizon, weight in _EXECUTION_WEIGHT_DEFAULTS.items()
    if horizon in _configured_execution_horizons
} if _configured_execution_horizons else dict(_EXECUTION_WEIGHT_DEFAULTS)
BACKTEST_MIN_CONFIDENCE = max(
    META_MIN_CONFIDENCE, _env_float("BACKTEST_MIN_CONFIDENCE", EXECUTION_4H_MIN_CONFIDENCE))
BACKTEST_MIN_SIGNAL_SCORE = _env_float("BACKTEST_MIN_SIGNAL_SCORE", 70.0)

VALID_SYMBOLS = set(TRACKED_SYMBOLS)


def symbol_is_valid(symbol):
    """True when the exchange lists the pair (network errors are not treated as invalid)."""
    symbol = normalize_symbol(symbol)
    if symbol in VALID_SYMBOLS:
        return True
    try:
        _exchange_call("fetch_ticker", symbol, retries=1)
        VALID_SYMBOLS.add(symbol)
        return True
    except ccxt.BadSymbol:
        return False
    except Exception:
        return True


def safe_name(symbol):
    return normalize_symbol(symbol).replace("/", "_")


# =====================================================================
# EXCHANGE (CCXT)
# =====================================================================

EXCHANGE_ID = os.getenv("CRYPTO_EXCHANGE", "binance").strip().lower()


def _make_exchange():
    cls = getattr(ccxt, EXCHANGE_ID)
    return cls({
        "enableRateLimit": True,
        "timeout": 15000,
        "options": {"defaultType": "spot"},
    })


CRYPTO_EXCHANGE = _make_exchange()
CRYPTO_EXCHANGE_LOCK = threading.RLock()  # ccxt objects are not thread-safe


def _exchange_call(fn_name, *args, retries=3, **kwargs):
    """Call a ccxt method with locking, retry and back-off."""
    last_exc = None
    for attempt in range(retries):
        try:
            with CRYPTO_EXCHANGE_LOCK:
                return getattr(CRYPTO_EXCHANGE, fn_name)(*args, **kwargs)
        except ccxt.BadSymbol:
            raise
        except Exception as exc:  # network / rate limit / 5xx
            last_exc = exc
            time.sleep(min(1.5 * (attempt + 1), 5))
    raise last_exc


# =====================================================================
# CANDLE STORE  (historical + incrementally refreshed live candles)
# =====================================================================

CANDLE_STORE = {}          # (symbol, tf) -> {'df', 'fetched_at', ...}
CANDLE_LOCK = threading.RLock()
CANDLE_TTL = {"1m": 8, "5m": 15, "15m": 30, "1h": 60, "4h": 120, "1d": 300}
CANDLE_MAX_ROWS = 9000
OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def _rows_to_df(rows):
    if not rows:
        return None
    return DataValidator.validate_candles(normalize_ohlcv(rows))


def _backfill(symbol, tf, count):
    """Paginated historical download (Binance max 1000 per request)."""
    tf_ms = TF_SECONDS[tf] * 1000
    now_ms = int(time.time() * 1000)
    since = now_ms - count * tf_ms
    rows = []
    while True:
        batch = _exchange_call("fetch_ohlcv", symbol, timeframe=tf,
                               since=since, limit=1000)
        if not batch:
            break
        rows.extend(batch)
        last_open = batch[-1][0]
        if len(batch) < 5 or last_open >= now_ms - tf_ms:
            break
        since = last_open + tf_ms
        if len(rows) > count + 2000:
            break
    return _rows_to_df(rows)


def get_candles(symbol, tf, count=500, force=False):
    """
    Latest `count` candles (UTC index; the last row may be the still
    forming candle). History is downloaded once, afterwards only the
    newest candles are refreshed.
    """
    symbol = normalize_symbol(symbol)
    key = (symbol, tf)
    now = time.time()

    with CANDLE_LOCK:
        entry = CANDLE_STORE.get(key)
        df = entry["df"] if entry else None

        if (
            entry and not force
            and now - entry["fetched_at"] < CANDLE_TTL.get(tf, 30)
            and (len(df) >= count or entry.get("exhausted"))
        ):
            return df.tail(count).copy()

        need_history = df is None or (
            len(df) < count and not (entry and entry.get("exhausted")))

        if need_history:
            new = _backfill(symbol, tf, max(count, 500))
            merged = new if df is None else (
                pd.concat([new, df]) if new is not None else df)
            exhausted = new is not None and len(new) < count
        else:
            last_ms = int(df.index[-1].timestamp() * 1000)
            batch = _exchange_call(
                "fetch_ohlcv", symbol, timeframe=tf,
                since=last_ms - 2 * TF_SECONDS[tf] * 1000, limit=1000)
            new = _rows_to_df(batch)
            merged = pd.concat([df, new]) if new is not None else df
            exhausted = bool(entry and entry.get("exhausted"))

        if merged is None or merged.empty:
            return None
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged = merged.tail(CANDLE_MAX_ROWS)
        CANDLE_STORE[key] = {
            "df": merged, "fetched_at": now, "exhausted": exhausted}
        return merged.tail(count).copy()


def _align_1d(vals, n):
    if isinstance(vals, (pd.Series, pd.Index)):
        vals = vals.to_numpy()
    arr = np.asarray(vals)
    if arr.ndim == 0:
        return np.full(n, float(arr.item()), dtype=float)
    flat = arr.reshape(-1).astype(float, copy=False)
    if n == 0:
        return np.empty(0, dtype=float)
    if len(flat) == n:
        return flat
    if len(flat) > n:
        return flat[-n:]
    if len(flat) == 0:
        return np.full(n, np.nan, dtype=float)
    out = np.full(n, np.nan, dtype=float)
    out[-len(flat):] = flat
    return out


def closed_only(df, tf):
    """Drop the still-forming last candle and ensure a unique sorted UTC index."""
    if df is None or df.empty:
        return df
    clean = df[~df.index.duplicated(keep="last")].sort_index()
    if clean.index[-1].timestamp() + TF_SECONDS[tf] > time.time():
        clean = clean.iloc[:-1]
    return clean


def get_context_close(symbol, tf, count):
    """BTC close series used as market-wide context for other coins."""
    if normalize_symbol(symbol) == CONTEXT_SYMBOL:
        return None
    try:
        ctx = get_candles(CONTEXT_SYMBOL, tf, count)
        if ctx is None:
            return None
        c_df = closed_only(ctx, tf)
        c_df = c_df[~c_df.index.duplicated(keep="last")].sort_index()
        return c_df["Close"]
    except Exception:
        return None


def make_features(df, context_close=None, tf_seconds=300, symbol=None):
    """
    Leak-free feature matrix: every value at row t only uses candles <= t.
    `context_close` is the BTC close series (market-wide context).
    `symbol` enables the news-sentiment and derivatives (funding / open
    interest) feature blocks; without it those columns are NaN.
    """
    df = df[~df.index.duplicated(keep="last")].sort_index()
    n = len(df)
    c, h, l, o, v = df["Close"], df["High"], df["Low"], df["Open"], df["Volume"]
    lr = np.log(c).diff()
    cols = {}

    for k in (1, 2, 3, 5, 10, 20, 50):
        cols[f"ret_{k}"] = _align_1d(np.log(c / c.shift(k)), n)
    for k in (1, 2, 3, 4, 5):
        cols[f"lag_ret_{k}"] = _align_1d(lr.shift(k), n)

    for m in (10, 20, 50):
        cols[f"vol_{m}"] = _align_1d(lr.rolling(m).std(), n)
    cols["vol_ratio"] = _align_1d(cols["vol_10"] / (cols["vol_50"] + EPS), n)

    a14 = atr(df, 14)
    a28 = atr(df, 28)
    cols["atr_pct"] = _align_1d(a14 / c, n)
    cols["atr_pct_28"] = _align_1d(a28 / c, n)
    cols["atr_ratio_14_28"] = _align_1d(a14 / a28.replace(0, np.nan), n)

    entropy_window = 50
    p_up = (
        lr.gt(0)
        .astype(float)
        .where(lr.notna())
        .rolling(entropy_window, min_periods=entropy_window)
        .mean()
    )
    p_down = 1.0 - p_up
    entropy = -(
        p_up.where(p_up > 0, 1.0) * np.log(p_up.where(p_up > 0, 1.0))
        + p_down.where(p_down > 0, 1.0) * np.log(p_down.where(p_down > 0, 1.0))
    )
    cols["return_entropy_50"] = _align_1d(entropy / math.log(2), n)
    cols["parkinson_20"] = _align_1d(
        np.sqrt((np.log(h / l) ** 2).rolling(20).mean() / (4 * math.log(2))), n
    )

    e9, e21, e50 = ema(c, 9), ema(c, 21), ema(c, 50)
    cols["dist_ema9"] = _align_1d(c / e9 - 1, n)
    cols["dist_ema21"] = _align_1d(c / e21 - 1, n)
    cols["dist_ema50"] = _align_1d(c / e50 - 1, n)
    cols["ema9_21"] = _align_1d(e9 / e21 - 1, n)
    cols["ema21_50"] = _align_1d(e21 / e50 - 1, n)
    cols["ema21_slope"] = _align_1d(e21.pct_change(5), n)

    cols["rsi14"] = _align_1d(rsi(c, 14), n)
    cols["rsi7"] = _align_1d(rsi(c, 7), n)
    m_line, m_sig, m_hist = macd(c)
    cols["macd"] = _align_1d(m_line / c, n)
    cols["macd_signal"] = _align_1d(m_sig / c, n)
    cols["macd_hist"] = _align_1d(m_hist / c, n)
    cols["macd_hist_delta"] = _align_1d(np.diff(cols["macd_hist"], prepend=np.nan), n)

    _, _, _, pctb, bw = bollinger(c)
    cols["bb_pctb"] = _align_1d(pctb, n)
    cols["bb_bw"] = _align_1d(bw, n)
    k_s, d_s = stochastic(df)
    cols["stoch_k"] = _align_1d(k_s, n)
    cols["stoch_d"] = _align_1d(d_s, n)
    cols["cci20"] = _align_1d(cci(df), n)
    cols["mfi14"] = _align_1d(mfi(df), n)
    adx_v, pdi, mdi = adx(df)
    cols["adx14"] = _align_1d(adx_v, n)
    cols["di_diff"] = _align_1d(pdi - mdi, n)
    cols["roc10"] = _align_1d(c.pct_change(10), n)

    cols["vol_z"] = _align_1d((v - v.rolling(50).mean()) / (v.rolling(50).std() + EPS), n)
    cols["vol_ratio20"] = _align_1d(v / (v.rolling(20).mean() + EPS), n)
    cols["obv_slope"] = _align_1d((obv(df) - obv(df).shift(10)) / (v.rolling(10).sum() + EPS), n)

    win = int(max(20, min(288, 86400 / tf_seconds)))
    tp = (h + l + c) / 3
    roll_vwap = (tp * v).rolling(win).sum() / (v.rolling(win).sum() + EPS)
    cols["vwap_dev"] = _align_1d(c / roll_vwap - 1, n)

    rng = h - l
    cols["body"] = _align_1d((c - o) / c, n)
    cols["range_pct"] = _align_1d(rng / c, n)
    cols["upper_wick"] = _align_1d((h - np.maximum(o, c)) / c, n)
    cols["lower_wick"] = _align_1d((np.minimum(o, c) - l) / c, n)
    cols["close_pos"] = _align_1d((c - l) / (rng + EPS), n)

    if tf_seconds < 86400:
        hour = df.index.hour + df.index.minute / 60.0
        cols["hour_sin"] = _align_1d(np.sin(2 * np.pi * hour / 24), n)
        cols["hour_cos"] = _align_1d(np.cos(2 * np.pi * hour / 24), n)
        cols["dow_sin"] = _align_1d(np.sin(2 * np.pi * df.index.dayofweek / 7), n)
        cols["dow_cos"] = _align_1d(np.cos(2 * np.pi * df.index.dayofweek / 7), n)

    if context_close is not None and len(context_close) > 60:
        ctx_clean = context_close[~context_close.index.duplicated(keep="last")].sort_index()
        b = ctx_clean.reindex(df.index).ffill()
        btc_lr = np.log(b / b.shift(1))
        cols["btc_ret_1"] = _align_1d(btc_lr, n)
        cols["btc_ret_5"] = _align_1d(np.log(b / b.shift(5)), n)
        cols["btc_ret_20"] = _align_1d(np.log(b / b.shift(20)), n)
        cols["rel_strength_20"] = _align_1d(cols["ret_20"] - cols["btc_ret_20"], n)
        cols["rel_strength_60"] = _align_1d(cols["ret_50"] - np.log(b / b.shift(50)), n)
        covariance = lr.rolling(60, min_periods=30).cov(btc_lr)
        btc_variance = btc_lr.rolling(60, min_periods=30).var()
        cols["beta_btc_60"] = _align_1d(covariance / btc_variance.replace(0, np.nan), n)
    elif symbol is not None and normalize_symbol(symbol) == CONTEXT_SYMBOL:
        cols["btc_ret_1"] = _align_1d(lr, n)
        cols["btc_ret_5"] = _align_1d(cols["ret_5"], n)
        cols["btc_ret_20"] = _align_1d(cols["ret_20"], n)
        cols["rel_strength_20"] = np.zeros(n, dtype=float)
        cols["rel_strength_60"] = np.zeros(n, dtype=float)
        cols["beta_btc_60"] = np.ones(n, dtype=float)
    else:
        for name in (
            "btc_ret_1", "btc_ret_5", "btc_ret_20",
            "rel_strength_20", "rel_strength_60", "beta_btc_60",
        ):
            cols[name] = np.zeros(n, dtype=float)

    if symbol is not None:
        news = news_feature_frame(symbol, df.index)
        deriv = derivative_feature_frame(symbol, df, tf_seconds)
        for col in NEWS_FEATURES:
            cols[col] = _align_1d(news[col] if col in news.columns else np.nan, n)
        for col in DERIV_FEATURES:
            cols[col] = _align_1d(deriv[col] if col in deriv.columns else np.nan, n)
    else:
        for col in NEWS_FEATURES + DERIV_FEATURES:
            cols[col] = np.full(n, np.nan, dtype=float)

    micro = feature_frame(symbol, df.index) if symbol is not None else None
    for col in BOOK_FEATURES:
        cols[col] = _align_1d(micro[col] if (micro is not None and col in micro.columns) else np.nan, n)

    f = pd.DataFrame(cols, index=df.index)
    return f.replace([np.inf, -np.inf], np.nan)


def make_targets(df, steps):
    """Log-return of the close, high and low over the next `steps` candles."""
    # Build labels against the same unique, sorted candle index used by features.
    # Otherwise pandas may align a shorter target frame to the uncleaned input
    # and fail when a duplicate timestamp was present.
    df = df[~df.index.duplicated(keep="last")].sort_index()
    n = len(df)
    c, h, l = df["Close"], df["High"], df["Low"]
    y_close = np.log(c.shift(-steps) / c)
    fut_high = h.shift(-1)[::-1].rolling(steps, min_periods=steps).max()[::-1]
    fut_low = l.shift(-1)[::-1].rolling(steps, min_periods=steps).min()[::-1]
    values = {
        "y_close": _align_1d(y_close, n),
        "y_high": _align_1d(np.log(fut_high / c), n),
        "y_low": _align_1d(np.log(fut_low / c), n),
    }
    return pd.DataFrame(values, index=df.index)


def make_triple_barrier(df, vb, tp_mult=None, sl_mult=None, atr_window=14, min_rr=None):
    """
    Triple-barrier labels (Lopez de Prado). Entry = close of candle t.
      upper barrier  = close + max(tp_mult * ATR, min_rr floor) (take-profit)
      lower barrier  = close - max(sl_mult * ATR, stop floor) (stop-loss)
      vertical       = `vb` candles later
    tb_label: +1 upper hit first, -1 lower hit first, 0 expired in range.
    If both barriers are touched inside the same candle the stop is assumed
    first (conservative). tb_ret is the realised return of the trade.
    """
    df = df[~df.index.duplicated(keep="last")].sort_index()
    tp_mult = TB_TP_ATR if tp_mult is None else tp_mult
    sl_mult = TB_SL_ATR if sl_mult is None else sl_mult
    min_rr = TB_MIN_RR if min_rr is None else max(TB_MIN_RR, float(min_rr))
    c = df["Close"].to_numpy(float)
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    a = _align_1d(multi_period_atr(df, atr_window), len(c))
    n = len(c)
    stop_dist = np.maximum(sl_mult * a, TB_STOP_FLOOR_PCT * c)
    target_dist = np.maximum(tp_mult * a, min_rr * stop_dist)
    upper, lower = c + target_dist, c - stop_dist
    first_up = np.full(n, np.inf)
    first_dn = np.full(n, np.inf)
    for k in range(1, vb + 1):
        m = n - k
        if m <= 0:
            break
        first_up[:m][(h[k:] >= upper[:m]) & np.isinf(first_up[:m])] = k
        first_dn[:m][(l[k:] <= lower[:m]) & np.isinf(first_dn[:m])] = k
    up_first = first_up < first_dn
    dn_first = np.isfinite(first_dn) & (first_dn <= first_up)
    label = np.where(up_first, 1.0, np.where(dn_first, -1.0, 0.0))
    end = np.where(up_first, first_up, np.where(dn_first, first_dn, float(vb)))
    exp_idx = np.minimum(np.arange(n) + vb, n - 1)
    ret = np.where(up_first, target_dist / c,
                   np.where(dn_first, -stop_dist / c, c[exp_idx] / c - 1.0))
    valid = np.isfinite(a) & (np.arange(n) < n - vb)
    label[~valid] = np.nan
    end[~valid] = np.nan
    ret[~valid] = np.nan
    return pd.DataFrame({
        "tb_label": _align_1d(label, n),
        "tb_ret": _align_1d(ret, n),
        "tb_end": _align_1d(end, n),
        "tb_atr_pct": _align_1d(a / c, n),
    }, index=df.index)

def uniqueness_weights(end_offsets, valid):
    """
    Average-uniqueness sample weights: labels whose [t, t+end] spans overlap
    many other labels carry less independent information.
    """
    n = len(end_offsets)
    start = np.arange(n)
    end = np.minimum(start + np.nan_to_num(end_offsets).astype(int), n - 1)
    diff = np.zeros(n + 1)
    np.add.at(diff, start[valid], 1.0)
    np.add.at(diff, end[valid] + 1, -1.0)
    conc = np.maximum(np.cumsum(diff)[:n], 1.0)
    cum = np.concatenate([[0.0], np.cumsum(1.0 / conc)])
    w = (cum[end + 1] - cum[start]) / (end - start + 1)
    w = np.where(valid, w, np.nan)
    mean = np.nanmean(w) if np.isfinite(w).any() else 1.0
    return w / mean


# =====================================================================
# ORDER-BOOK (MARKET DEPTH) FEATURES
# =====================================================================

def compute_depth_features(bids, asks):
    """bids/asks: lists of [price, qty] (best first)."""
    if not bids or not asks:
        return None
    b = np.array(bids, dtype=float)
    a = np.array(asks, dtype=float)
    best_bid, best_ask = b[0, 0], a[0, 0]
    mid = (best_bid + best_ask) / 2
    feats = {
        "best_bid": best_bid, "best_ask": best_ask, "mid_price": mid,
        "spread_pct": (best_ask - best_bid) / mid * 100 if mid else None,
        "microprice": (best_bid * a[0, 1] + best_ask * b[0, 1]) / (a[0, 1] + b[0, 1] + EPS),
    }
    for n in (5, 10, 20):
        bq, aq = b[:n, 1].sum(), a[:n, 1].sum()
        feats[f"imbalance_top{n}"] = float((bq - aq) / (bq + aq + EPS))
    feats["bid_qty_20"] = float(b[:, 1].sum())
    feats["ask_qty_20"] = float(a[:, 1].sum())
    feats["bid_wall"] = {"price": float(b[b[:, 1].argmax(), 0]), "qty": float(b[:, 1].max())}
    feats["ask_wall"] = {"price": float(a[a[:, 1].argmax(), 0]), "qty": float(a[:, 1].max())}
    return feats


def get_depth_features(symbol, max_age=15, allow_rest=True):
    symbol = normalize_symbol(symbol)
    with DEPTH_LOCK:
        snap = DEPTH_STORE.get(symbol)
    if snap and time.time() - snap["updated_at"] <= max_age:
        return compute_depth_features(snap["bids"], snap["asks"])
    if not allow_rest:
        return None
    try:
        ob = _exchange_call("fetch_order_book", symbol, 20, retries=2)
        with DEPTH_LOCK:
            DEPTH_STORE[symbol] = {
                "bids": ob["bids"][:20],
                "asks": ob["asks"][:20],
                "updated_at": time.time(),
            }
            bids_snap = DEPTH_STORE[symbol]["bids"]
            asks_snap = DEPTH_STORE[symbol]["asks"]
        record_book(symbol, bids_snap, asks_snap)
        return compute_depth_features(ob["bids"][:20], ob["asks"][:20])
    except Exception:
        return None


# =====================================================================
# MODEL TRAINING
# =====================================================================

BUNDLE_VERSION = 15
MODEL_STORE = {}                 # (symbol, horizon) -> bundle
MODEL_LOCK = threading.RLock()
TRAIN_LOCKS = {}
DEPTH_LOCK = threading.RLock()
PREDICTION_LOCK = threading.RLock()
TRAIN_LOCKS_GUARD = threading.Lock()


def _get_train_lock(key):
    with TRAIN_LOCKS_GUARD:
        return TRAIN_LOCKS.setdefault(key, threading.Lock())
TRAIN_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trainer")
RETRAIN_PENDING = set()
WARMUP_ROWS = 60
MIN_TRAIN_ROWS = 400


def _new_regressor(n_est=400, seed=42):
    if HAVE_LGB:
        return lgb.LGBMRegressor(
            objective="huber", alpha=1.0, n_estimators=n_est, learning_rate=0.03,
            num_leaves=24, min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=2.0, random_state=seed,
            n_jobs=2, verbose=-1)
    return HistGradientBoostingRegressor(
        max_iter=int(n_est * 0.6), learning_rate=0.05, max_leaf_nodes=24,
        min_samples_leaf=40, l2_regularization=1.0, random_state=seed)


def _new_classifier(n_est=400, seed=42):
    """Small, heavily regularised trees: barrier labels are very noisy."""
    iters = max(60, int(n_est * 0.5))
    if HAVE_LGB:
        return lgb.LGBMClassifier(
            n_estimators=iters, learning_rate=0.03, num_leaves=8,
            min_child_samples=100, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=10.0, random_state=seed,
            n_jobs=2, verbose=-1)
    return HistGradientBoostingClassifier(
        max_iter=iters, learning_rate=0.04, max_leaf_nodes=8,
        min_samples_leaf=100, l2_regularization=10.0, random_state=seed)


class _ConstantClassifier:
    """Used when a training slice contains a single class."""

    def __init__(self, label):
        self.classes_ = np.array([int(label)])

    def predict_proba(self, X):
        return np.ones((len(X), 1))


def _fit_tb_classifier(X, y, w, n_est):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return _ConstantClassifier(y[0] if len(y) else 0)
    return _new_classifier(n_est).fit(X, y, sample_weight=np.asarray(w, float))


def _tb_proba(model, X):
    """Probabilities as columns [stop hit (-1), expired (0), take-profit hit (+1)]."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), 3))
    for j, cl in enumerate(model.classes_):
        out[:, int(cl) + 1] = p[:, j]
    return out


def _softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def apply_temperature(p, temperature):
    return _softmax_rows(np.log(np.clip(p, 1e-9, 1.0)) / temperature)


def fit_temperature(p, y_idx):
    """Single-parameter calibration: stops the GBM from being over-confident."""
    best_t, best = 1.0, 1e18
    rows = np.arange(len(y_idx))
    for t in np.arange(0.6, 4.01, 0.1):
        q = apply_temperature(p, t)
        nll = -np.mean(np.log(np.clip(q[rows, y_idx], 1e-9, 1.0)))
        if nll < best:
            best_t, best = float(t), nll
    return best_t


def tb_decision(p):
    """(direction +1/-1, confidence) where confidence = P(side | a barrier is hit)."""
    p = np.atleast_2d(p)
    p_sl, p_tp = p[:, 0], p[:, 2]
    direction = np.where(p_tp >= p_sl, 1, -1)
    conf = np.maximum(p_tp, p_sl) / np.maximum(p_tp + p_sl, 1e-9)
    return direction, conf


def evaluate_tb(p_cal, y, prior, tp_atr=None, sl_atr=None, min_confidence=None):
    """Out-of-sample quality of the triple-barrier classifier."""
    y = np.asarray(y).astype(int)
    rows, y_idx = np.arange(len(y)), y + 1
    ll = float(-np.mean(np.log(np.clip(p_cal[rows, y_idx], 1e-9, 1))))
    ll_prior = float(-np.mean(np.log(np.clip(np.asarray(prior)[y_idx], 1e-9, 1))))
    direction, conf = tb_decision(p_cal)
    dec = y != 0
    dec_acc = float(np.mean(direction[dec] == y[dec])) if dec.any() else 0.5
    sig = conf >= (META_MIN_CONFIDENCE if min_confidence is None else min_confidence)
    n_sig = int(sig.sum())
    wins = int((y[sig] == direction[sig]).sum()) if n_sig else 0
    losses = int((y[sig] == -direction[sig]).sum()) if n_sig else 0
    d_s, y_s = direction[sig], y[sig]
    tp_atr = TB_TP_ATR if tp_atr is None else tp_atr
    sl_atr = TB_SL_ATR if sl_atr is None else sl_atr
    outcome = np.where(y_s == d_s, tp_atr,
                       np.where(y_s == -d_s, -sl_atr, 0.0))
    exp_r = float(np.mean(outcome / sl_atr)) if n_sig else None
    impr = (1 - ll / ll_prior) * 100 if ll_prior > 0 else 0.0
    edge_ok = impr > 0 and dec_acc >= 0.53
    if n_sig >= 10:
        edge_ok = edge_ok and exp_r > 0
    return dict(
        logloss=ll, logloss_prior=ll_prior, logloss_improvement_pct=float(impr),
        decisive_accuracy=dec_acc, breakeven_long=sl_atr / (tp_atr + sl_atr),
        breakeven_short=sl_atr / (tp_atr + sl_atr),
        n_signals=n_sig, signal_win_rate=(wins / n_sig if n_sig else None),
        signal_decisive_precision=(wins / (wins + losses) if wins + losses else None),
        expectancy_r=(float(exp_r) if exp_r is not None else None),
        class_freq=dict(sl=float(np.mean(y == -1)), expire=float(np.mean(y == 0)),
                        tp=float(np.mean(y == 1))),
        edge_ok=bool(edge_ok))


def _fit_bundle_models(X, y_close, y_high, y_low, y_tb, w_tb, n_est):
    ystd = float(np.std(y_close)) or 1e-4

    def sc(y, lim):
        return np.clip(y / ystd, -lim, lim)

    reg_close = _new_regressor(n_est).fit(X, sc(y_close, 5))
    reg_high = _new_regressor(n_est).fit(X, sc(y_high, 10))
    reg_low = _new_regressor(n_est).fit(X, sc(y_low, 10))
    tb_clf = _fit_tb_classifier(X, y_tb, w_tb, n_est)
    return dict(reg_close=reg_close, reg_high=reg_high, reg_low=reg_low,
                tb_clf=tb_clf, ystd=ystd)


def build_training_frame(symbol, hkey, candles=None):
    cfg = HORIZONS[hkey]
    tf, steps = cfg["tf"], cfg["steps"]
    count = candles or cfg["train_candles"]
    raw = get_candles(symbol, tf, count)
    if raw is None:
        raise ValueError(f"No candle data returned for {symbol} {tf}")
    df = closed_only(raw, tf)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    n = len(df)
    if n == 0:
        raise ValueError(f"No closed candles available for {symbol} {tf}")
    ctx = get_context_close(symbol, tf, count)
    feats = make_features(df, ctx, TF_SECONDS[tf], symbol)
    feats = feats[~feats.index.duplicated(keep="last")].reindex(df.index)
    targets = make_targets(df, steps)
    targets = targets[~targets.index.duplicated(keep="last")].reindex(df.index)
    tb = make_triple_barrier(df, cfg["vb"], tp_mult=cfg["tp_atr"], sl_mult=cfg["sl_atr"],
                             atr_window=cfg["atr_windows"], min_rr=cfg["min_rr"])
    tb = tb[~tb.index.duplicated(keep="last")].reindex(df.index)
    tb["tb_w"] = _align_1d(
        uniqueness_weights(_align_1d(tb["tb_end"], n), np.isfinite(_align_1d(tb["tb_label"], n))),
        n,
    )
    merged_cols = {}
    for frame in (feats, targets, tb):
        for col in frame.columns:
            merged_cols[col] = _align_1d(frame[col], n)
    data = pd.DataFrame(merged_cols, index=df.index)
    data = data.iloc[WARMUP_ROWS:]
    feat_cols = list(feats.columns)
    # keep rows with valid targets; features may hold NaN (GBMs handle it)
    data = data.dropna(subset=["y_close", "y_high", "y_low", "tb_label", "tb_w"])
    if len(data) < MIN_TRAIN_ROWS:
        raise ValueError(f"Only {len(data)} usable candles for {symbol} {hkey}")
    return data, feat_cols

def evaluate_predictions(pred, y):
    """Validation statistics for a vector of predicted vs actual returns."""
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    den = float(np.dot(pred, pred)) + 1e-18
    shrink = float(np.clip(np.dot(pred, y) / den, 0.0, 1.2))
    mask = np.abs(y) > 1e-7
    dir_acc = float(np.mean(np.sign(pred[mask]) == np.sign(y[mask]))) if mask.any() else 0.5
    mae = float(np.mean(np.abs(pred * shrink - y)) * 100)
    naive = float(np.mean(np.abs(y)) * 100)
    ic = float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 0 and np.std(y) > 0 else 0.0
    return dict(shrink=shrink, dir_acc=dir_acc, mae_pct=mae, naive_mae_pct=naive,
                improvement_pct=(1 - mae / naive) * 100 if naive > 0 else 0.0, ic=ic)


def _class_prior(y):
    y = np.asarray(y).astype(int)
    counts = np.array([(y == -1).sum(), (y == 0).sum(), (y == 1).sum()], float) + 1.0
    return counts / counts.sum()


def train_horizon_model(symbol, hkey, n_est=400, save=True):
    symbol = normalize_symbol(symbol)
    key = (symbol, hkey)
    started = time.time()
    lock = _get_train_lock(key)
    with lock:
        with MODEL_LOCK:
            existing = MODEL_STORE.get(key)
        if existing and existing["trained_at"] >= started:
            return existing  # another thread just trained it

        cfg = HORIZONS[hkey]
        data, feat_cols = build_training_frame(symbol, hkey)
        X = data[feat_cols]
        n = len(data)
        split, gap = int(n * 0.8), max(cfg["steps"], cfg["vb"])     # purge overlapping labels
        tr, va = data.iloc[:split - gap], data.iloc[split:]
        Xtr, Xva = tr[feat_cols], va[feat_cols]

        m1 = _fit_bundle_models(Xtr, tr["y_close"], tr["y_high"], tr["y_low"],
                                tr["tb_label"], tr["tb_w"], n_est)
        pred_va = m1["reg_close"].predict(Xva) * m1["ystd"]
        stats = evaluate_predictions(pred_va, va["y_close"].values)
        resid = va["y_close"].values - pred_va * stats["shrink"]
        hi_mae = float(np.mean(np.abs(m1["reg_high"].predict(Xva) * m1["ystd"] - va["y_high"].values)) * 100)
        lo_mae = float(np.mean(np.abs(m1["reg_low"].predict(Xva) * m1["ystd"] - va["y_low"].values)) * 100)

        y_va = va["tb_label"].to_numpy().astype(int)
        p_raw = _tb_proba(m1["tb_clf"], Xva)
        temperature = fit_temperature(p_raw, y_va + 1)
        tb_metrics = evaluate_tb(apply_temperature(p_raw, temperature), y_va,
                                 _class_prior(tr["tb_label"]), cfg["tp_atr"], cfg["sl_atr"])
        tb_metrics["temperature"] = temperature

        final = _fit_bundle_models(X, data["y_close"], data["y_high"], data["y_low"],
                                   data["tb_label"], data["tb_w"], n_est)
        news_cov = float(X["news_sentiment"].notna().mean())
        deriv_cov = float(X["funding_rate"].notna().mean())
        bundle = dict(
            version=BUNDLE_VERSION, symbol=symbol, horizon=hkey, feature_cols=feat_cols, **final,
            tb_temp=temperature, tb_cfg=dict(vb=cfg["vb"], tp_atr=cfg["tp_atr"],
                                              sl_atr=cfg["sl_atr"], min_rr=cfg["min_rr"],
                                              atr_windows=cfg["atr_windows"],
                                              tp_extension_factor=TB_TP_EXTENSION_FACTOR),
            shrink=stats["shrink"],
            resid_q10=float(np.quantile(resid, 0.10)),
            resid_q90=float(np.quantile(resid, 0.90)),
            ret_std=float(np.std(data["y_close"])),
            trained_at=time.time(), n_train=int(n), n_val=int(len(va)),
            model_type="lightgbm" if HAVE_LGB else "hist_gradient_boosting",
            metrics=dict(stats, high_mae_pct=hi_mae, low_mae_pct=lo_mae),
            tb_metrics=tb_metrics,
            coverage=dict(news=news_cov, derivatives=deriv_cov),
            data_start=iso(data.index[0]), data_end=iso(data.index[-1]),
        )
        with MODEL_LOCK:
            MODEL_STORE[key] = bundle
        if save:
            try:
                joblib.dump(bundle, _model_path(symbol, hkey))
            except Exception as exc:
                print(f"⚠️ could not save model {key}: {exc}", flush=True)
        print(f"🧠 TRAINED {symbol} {hkey}: n={n} price_dir={stats['dir_acc']:.3f} "
              f"TB logloss+{tb_metrics['logloss_improvement_pct']:.2f}% "
              f"decisive_acc={tb_metrics['decisive_accuracy']:.3f} edge_ok={tb_metrics['edge_ok']} "
              f"news_cov={news_cov:.0%} deriv_cov={deriv_cov:.0%}", flush=True)
        return bundle


def _model_path(symbol, hkey):
    return os.path.join(MODEL_DIR, f"{safe_name(symbol)}_{hkey}.joblib")


def get_bundle(symbol, hkey, train_if_missing=True):
    symbol = normalize_symbol(symbol)
    key = (symbol, hkey)
    with MODEL_LOCK:
        bundle = MODEL_STORE.get(key)
    if bundle is None:
        path = _model_path(symbol, hkey)
        if os.path.exists(path):
            try:
                loaded = joblib.load(path)
                if loaded.get("version") == BUNDLE_VERSION:   # older layouts are retrained
                    bundle = loaded
                    with MODEL_LOCK:
                        MODEL_STORE[key] = bundle
            except Exception:
                bundle = None
    if bundle is None:
        return train_horizon_model(symbol, hkey) if train_if_missing else None
    if time.time() - bundle["trained_at"] > HORIZONS[hkey]["retrain_s"]:
        schedule_retrain(symbol, hkey)
    return bundle


def schedule_retrain(symbol, hkey):
    key = (normalize_symbol(symbol), hkey)
    if key in RETRAIN_PENDING:
        return
    RETRAIN_PENDING.add(key)

    def job():
        try:
            train_horizon_model(key[0], hkey)
        except Exception as exc:
            print(f"⚠️ retrain failed {key}: {exc}", flush=True)
            traceback.print_exc()
        finally:
            RETRAIN_PENDING.discard(key)

    TRAIN_POOL.submit(job)


# =====================================================================
# PREDICTION
# =====================================================================

PREDICTION_CACHE = {}
PREDICTION_TTL_SECONDS = 8


def round_price(p):
    if p is None:
        return None
    p = float(p)
    digits = 2 if p >= 100 else 4 if p >= 1 else 6 if p >= 0.01 else 8
    return round(p, digits)


def live_microstructure_tilt(symbol, seconds, sigma):
    """
    Small, bounded tilt from the live order book and the last-minute tick
    momentum. Only used for horizons <= 15 minutes and capped at 0.2 sigma
    so it can never override the validated model.
    """
    if seconds > 900:
        return 0.0, {}
    info, adj = {}, 0.0
    depth = get_depth_features(symbol, max_age=20, allow_rest=False)
    if depth and depth.get("imbalance_top10") is not None:
        info["imbalance_top10"] = round(depth["imbalance_top10"], 4)
        adj += 0.10 * sigma * math.tanh(2.5 * depth["imbalance_top10"])
    mom = get_tick_momentum_pct(symbol, 60)
    if mom is not None:
        sigma_1m = sigma * math.sqrt(60.0 / seconds)
        info["momentum_60s_pct"] = round(mom, 4)
        adj += 0.10 * sigma * math.tanh((mom / 100.0) / max(sigma_1m, 1e-6))
    return float(np.clip(adj, -0.2 * sigma, 0.2 * sigma)), info


def predict_horizon(symbol, hkey, live_price=None, train_if_missing=True):
    symbol = normalize_symbol(symbol)
    cfg = HORIZONS[hkey]
    tf, steps, seconds = cfg["tf"], cfg["steps"], cfg["seconds"]
    bundle = get_bundle(symbol, hkey, train_if_missing=train_if_missing)
    if bundle is None:
        raise ValueError("model not trained yet")

    raw = get_candles(symbol, tf, 400)
    closed = closed_only(raw, tf)
    if closed is None or len(closed) < 120:
        raise ValueError("not enough candles")
    ctx = get_context_close(symbol, tf, 400)
    feats = make_features(closed, ctx, TF_SECONDS[tf], symbol)
    x = feats.iloc[[-1]].reindex(columns=bundle["feature_cols"])

    ystd, shrink = bundle["ystd"], bundle["shrink"]
    r_raw = float(bundle["reg_close"].predict(x)[0]) * ystd
    r_model = r_raw * shrink
    hi = float(bundle["reg_high"].predict(x)[0]) * ystd
    lo = float(bundle["reg_low"].predict(x)[0]) * ystd

    # ---- triple-barrier classifier (calibrated) ----
    probs = apply_temperature(_tb_proba(bundle["tb_clf"], x), bundle["tb_temp"])[0]
    p_sl, p_exp, p_tp = (float(v) for v in probs)
    side_arr, conf_arr = tb_decision(probs)
    tb_side, tb_conf = int(side_arr[0]), float(conf_arr[0])
    p_up = p_tp / max(p_tp + p_sl, 1e-9)

    sigma = bundle["ret_std"]
    tilt, tilt_info = live_microstructure_tilt(symbol, seconds, sigma)
    r = r_model + tilt

    last_close = float(closed["Close"].iloc[-1])
    live = float(live_price) if live_price else last_close
    predicted = live * math.exp(r)
    band_lo = live * math.exp(r + bundle["resid_q10"])
    band_hi = live * math.exp(r + bundle["resid_q90"])
    pred_high = max(live * math.exp(max(hi, r)), predicted)
    pred_low = min(live * math.exp(min(lo, r)), predicted)

    m, tbm = bundle["metrics"], bundle["tb_metrics"]
    barrier_tp = float(bundle.get("tb_cfg", {}).get("tp_atr", cfg["tp_atr"]))
    barrier_sl = float(bundle.get("tb_cfg", {}).get("sl_atr", cfg["sl_atr"]))
    atr_v = float(multi_period_atr(closed, cfg["atr_windows"]).iloc[-1])
    adx_v = _num(feats["adx14"].iloc[-1], 2)
    entropy_v = _num(feats["return_entropy_50"].iloc[-1], 4)
    high_noise = entropy_v is not None and entropy_v > REGIME_MAX_ENTROPY
    stop_distance = max(barrier_sl * atr_v, TB_STOP_FLOOR_PCT * live)
    min_rr = max(TB_MIN_RR, float(bundle.get("tb_cfg", {}).get("min_rr", cfg["min_rr"])))
    target_distance = max(barrier_tp * atr_v, min_rr * stop_distance)
    if tb_side == 1:     # Both directions use the horizon-specific RR floor.
        tp_price, sl_price = live + target_distance, live - stop_distance
    else:
        tp_price, sl_price = live - target_distance, live + stop_distance
    tb = {
        "horizon": hkey,
        "signal": "LONG" if tb_side == 1 else "SHORT",
        "p_tp_first": round(p_tp, 4), "p_sl_first": round(p_sl, 4), "p_expire": round(p_exp, 4),
        "conditional_confidence": round(tb_conf * 100, 1),
        "meets_confidence": bool(tb_conf >= META_MIN_CONFIDENCE),
        "barrier_candles": cfg["vb"], "tp_atr": barrier_tp, "sl_atr": barrier_sl,
        "minimum_risk_reward": min_rr, "atr_windows": list(cfg["atr_windows"]),
        "atr": round_price(atr_v), "atr_pct": round(atr_v / live * 100, 4),
        "take_profit": round_price(tp_price), "stop_loss": round_price(sl_price),
        "adx": adx_v, "return_entropy": entropy_v,
        "market_regime": ("unknown" if entropy_v is None else
                          "high_noise" if high_noise else "lower_noise"),
        "trade_allowed": bool(not REGIME_FILTER_ENABLED or not high_noise),
        "edge_ok": bool(tbm["edge_ok"]),
        "validation": {
            "decisive_accuracy_pct": round(tbm["decisive_accuracy"] * 100, 2),
            "breakeven_long_pct": round(tbm["breakeven_long"] * 100, 1),
            "breakeven_short_pct": round(tbm["breakeven_short"] * 100, 1),
            "logloss_improvement_pct": round(tbm["logloss_improvement_pct"], 2),
            "signals": tbm["n_signals"],
            "signal_decisive_precision_pct": None if tbm["signal_decisive_precision"] is None
            else round(tbm["signal_decisive_precision"] * 100, 2),
            "expectancy_r": None if tbm["expectancy_r"] is None else round(tbm["expectancy_r"], 3),
            "temperature": round(tbm["temperature"], 2)},
    }
    confidence = round(tb_conf * 100, 1)
    change_pct = (predicted / live - 1) * 100
    direction = "FLAT" if abs(r) < 0.1 * sigma else ("UP" if r > 0 else "DOWN")

    warnings_list = []
    if m["improvement_pct"] <= 0 or m["dir_acc"] < 0.51:
        warnings_list.append(
            "Price model shows little or no validated edge over a naive forecast; "
            "the price forecast is shrunk toward the current price.")
    if not tbm["edge_ok"]:
        warnings_list.append(
            "Triple-barrier classifier shows no validated out-of-sample edge; "
            "its signals are not used for trading.")
    if REGIME_FILTER_ENABLED and high_noise:
        warnings_list.append(
            f"High-entropy return regime ({entropy_v:.3f}) exceeds the "
            f"{REGIME_MAX_ENTROPY:.3f} trade threshold.")
    if time.time() - bundle["trained_at"] > cfg["retrain_s"] * 2:
        warnings_list.append("Model is older than its retraining window.")

    return {
        "horizon": hkey, "label": cfg["label"], "timeframe": tf, "steps": steps,
        "target_time": iso(time.time() + seconds),
        "base_price": round_price(live),
        "predicted_price": round_price(predicted),
        "predicted_change_pct": round(change_pct, 4),
        "direction": direction, "prob_up": round(p_up, 4), "confidence": confidence,
        "range_low": round_price(band_lo), "range_high": round_price(band_hi),
        "predicted_high": round_price(pred_high), "predicted_low": round_price(pred_low),
        "live_tilt_pct": round(tilt * 100, 5), "live_inputs": tilt_info,
        "tb": tb,
        "model": {
            "type": bundle["model_type"], "trained_at": iso(bundle["trained_at"]),
            "n_train": bundle["n_train"], "n_val": bundle["n_val"],
            "shrink": round(shrink, 3),
            "val_direction_accuracy": round(m["dir_acc"] * 100, 2),
            "val_mae_pct": round(m["mae_pct"], 5),
            "naive_mae_pct": round(m["naive_mae_pct"], 5),
            "improvement_vs_naive_pct": round(m["improvement_pct"], 2),
            "info_coefficient": round(m["ic"], 4),
            "news_coverage_pct": round(bundle["coverage"]["news"] * 100, 1),
            "derivatives_coverage_pct": round(bundle["coverage"]["derivatives"] * 100, 1),
        },
        "warnings": warnings_list,
        "_r": r, "_sigma": sigma,  # internal (stripped before returning)
    }


INDICATOR_CACHE = {}
INDICATOR_CACHE_LOCK = threading.RLock()


def get_indicator_frame(symbol, tf, count=300):
    symbol = normalize_symbol(symbol)
    df = closed_only(get_candles(symbol, tf, count), tf)
    if df is None or len(df) < 60:
        return None
    key = (symbol, tf, len(df), df.index[-1])
    with INDICATOR_CACHE_LOCK:
        cached = INDICATOR_CACHE.get(key)
        if cached is not None:
            return cached
    ind = add_indicators(df)
    with INDICATOR_CACHE_LOCK:
        if len(INDICATOR_CACHE) > 256:
            INDICATOR_CACHE.clear()
        INDICATOR_CACHE[key] = ind
    return ind


def indicator_snapshot(symbol):
    snap = {}
    for tf in ("5m", "1h"):
        try:
            ind_df = get_indicator_frame(symbol, tf, 300)
            if ind_df is None:
                continue
            last = ind_df.iloc[-1]
        except Exception:
            continue
        e9, e21, e50 = last["EMA9"], last["EMA21"], last["EMA50"]
        trend = "BULLISH" if e9 > e21 > e50 else "BEARISH" if e9 < e21 < e50 else "MIXED"
        snap[tf] = {
            "close": round_price(last["Close"]), "trend": trend,
            "rsi14": _num(last["RSI14"], 2), "macd_hist": _num(last["MACD_HIST"], 6),
            "adx14": _num(last["ADX14"], 2), "atr14": round_price(last["ATR14"]),
            "atr_pct": _num(last["ATR14"] / last["Close"] * 100, 3),
            "bb_pctb": _num(last["BB_PCTB"], 3), "stoch_k": _num(last["STOCH_K"], 2),
            "mfi14": _num(last["MFI14"], 2), "cci20": _num(last["CCI20"], 2),
            "ema9": round_price(e9), "ema21": round_price(e21), "ema50": round_price(e50),
            "vwap": round_price(last["VWAP"]) if not pd.isna(last["VWAP"]) else None,
        }
    return snap


def predict_symbol(symbol, horizons=None, use_cache=True, train_if_missing=True):
    symbol = normalize_symbol(symbol)
    horizons = list(horizons or HORIZON_ORDER)
    ck = (symbol, tuple(horizons))
    with PREDICTION_LOCK:
        cached = PREDICTION_CACHE.get(ck)
    if use_cache and cached and time.time() - cached[0] < PREDICTION_TTL_SECONDS:
        return cached[1]

    live = get_live_price(symbol)
    items = []
    for h in horizons:
        try:
            item = predict_horizon(symbol, h, live, train_if_missing)
            item.pop("_r", None)
            item.pop("_sigma", None)
            items.append(item)
        except Exception as exc:
            items.append({"horizon": h, "label": HORIZONS[h]["label"], "error": str(exc)})
    tick = get_live_tick(symbol)
    result = {
        "symbol": symbol, "as_of": iso(time.time()), "exchange": EXCHANGE_ID,
        "live_price": round_price(live), "live": tick,
        "news": get_news_sentiment(symbol, allow_fetch=False),
        "derivatives": get_derivatives_snapshot(symbol),
        "horizons": items, "indicators": indicator_snapshot(symbol),
        "disclaimer": "Statistical forecasts, not financial advice. Cryptocurrency "
                      "prices are highly volatile and no model can guarantee accuracy.",
    }
    with PREDICTION_LOCK:
        PREDICTION_CACHE[ck] = (time.time(), result)
    return result


# =====================================================================
# HISTORICAL REPLAY & SIMULATED PAPER TRADING ENGINE
# =====================================================================

REPLAY_LOCK = threading.RLock()
REPLAY_JOBS = {}
REPLAY_LATEST = {}


def _eval_replay_bar(symbol, hkey, bundle, closed_slice, closed_15m_slice, closed_5m_slice, ctx_slice):
    """Evaluate causal model + meta-filter gates at a single historical bar t."""
    cfg = HORIZONS[hkey]
    tf = cfg["tf"]
    feats = make_features(closed_slice, ctx_slice, TF_SECONDS[tf], symbol)
    x = feats.iloc[[-1]].reindex(columns=bundle["feature_cols"])

    probs = apply_temperature(_tb_proba(bundle["tb_clf"], x), bundle["tb_temp"])[0]
    side_arr, conf_arr = tb_decision(probs)
    tb_side, tb_conf = int(side_arr[0]), float(conf_arr[0])
    signal = "LONG" if tb_side == 1 else "SHORT"

    tbm = bundle["tb_metrics"]
    if META_REQUIRE_MODEL_EDGE and not tbm["edge_ok"]:
        return None
    if tb_conf < execution_min_confidence(hkey):
        return None

    if closed_15m_slice is None or len(closed_15m_slice) < 60:
        return None
    s15, info15 = _tf_trend_score(closed_15m_slice, "15m")
    if info15["adx"] < META_MIN_ADX:
        return None
    entropy15 = info15.get("entropy")
    if REGIME_FILTER_ENABLED and entropy15 is not None and entropy15 > REGIME_MAX_ENTROPY:
        return None

    s_hor, _ = _tf_trend_score(closed_slice, tf)
    expected_sign = 1.0 if signal == "LONG" else -1.0
    if _sign(s_hor) != expected_sign or abs(s_hor) < 0.25:
        return None

    tf_scores = {tf: s_hor, "15m": s15}
    if closed_5m_slice is not None and len(closed_5m_slice) >= 60:
        s5, _ = _tf_trend_score(closed_5m_slice, "5m")
        tf_scores["5m"] = s5

    confluence = sum(1 for sc in tf_scores.values() if _sign(sc) == expected_sign and abs(sc) >= 0.25)
    if confluence < min(SCAN_MIN_CONFLUENCE, len(tf_scores)):
        return None

    rsi15 = info15["rsi"]
    if (signal == "LONG" and rsi15 > 78) or (signal == "SHORT" and rsi15 < 22):
        return None

    funding_val = feats["funding_rate"].iloc[-1] if "funding_rate" in feats.columns else np.nan
    funding_pct = None if pd.isna(funding_val) else float(funding_val)
    if FUNDING_GATE and funding_pct is not None:
        if (signal == "LONG" and funding_pct > FUNDING_EXTREME_PCT) or (
            signal == "SHORT" and funding_pct < -FUNDING_EXTREME_PCT
        ):
            return None

    live = float(closed_slice["Close"].iloc[-1])
    atr_v = float(multi_period_atr(closed_slice, cfg["atr_windows"]).iloc[-1])
    if not np.isfinite(atr_v) or atr_v <= 0:
        return None
    barrier_tp = float(bundle.get("tb_cfg", {}).get("tp_atr", cfg["tp_atr"]))
    barrier_sl = float(bundle.get("tb_cfg", {}).get("sl_atr", cfg["sl_atr"]))
    min_rr = max(TB_MIN_RR, float(bundle.get("tb_cfg", {}).get("min_rr", cfg["min_rr"])))

    stop_d = max(barrier_sl * atr_v, TB_STOP_FLOOR_PCT * live)
    tp_d = max(barrier_tp * atr_v, min_rr * stop_d)
    stop = live - stop_d if tb_side == 1 else live + stop_d
    target = live + tp_d if tb_side == 1 else live - tp_d

    return {
        "symbol": symbol,
        "signal": signal,
        "side": tb_side,
        "confidence": round(tb_conf * 100, 1),
        "entry": live,
        "stop": stop,
        "target": target,
        "risk_per_unit": stop_d,
        "max_hold_bars": cfg["vb"],
        "funding_rate_pct": funding_pct,
    }


def run_historical_replay(symbol, hkey="4h", bars=250, starting_capital=None, progress_cb=None):
    """
    Chronological bar-by-bar replay with realistic fills, fees, slippage,
    1R break-even / 1.5R trailing stop, and daily drawdown circuit breaker.
    """
    symbol = normalize_symbol(symbol)
    if hkey not in HORIZONS:
        raise ValueError(f"Unsupported horizon: {hkey}")
    cfg = HORIZONS[hkey]
    tf = cfg["tf"]
    capital = float(starting_capital or STARTING_CAPITAL)

    raw = get_candles(symbol, tf, max(cfg["train_candles"], bars + 600))
    closed = closed_only(raw, tf)
    if closed is None or len(closed) < bars + 250:
        raise ValueError(f"Not enough candles for {symbol} {tf} replay")

    raw_15m = closed_only(get_candles(symbol, "15m", min(9000, bars * (TF_SECONDS[tf] // 900 + 2) + 400)), "15m")
    raw_5m = closed_only(get_candles(symbol, "5m", min(9000, bars * (TF_SECONDS[tf] // 300 + 2) + 400)), "5m")
    ctx_all = get_context_close(symbol, tf, len(closed) + 100)

    split_idx = len(closed) - bars
    gap = max(cfg["steps"], cfg["vb"])
    train_df = closed.iloc[: split_idx - gap]
    if len(train_df) < MIN_TRAIN_ROWS:
        raise ValueError("Insufficient pre-replay candles to train an out-of-sample model")

    ctx_train = None if ctx_all is None else ctx_all.loc[: train_df.index[-1]]
    feats_tr = make_features(train_df, ctx_train, TF_SECONDS[tf], symbol)
    tb_tr = make_triple_barrier(
        train_df, cfg["vb"], tp_mult=cfg["tp_atr"], sl_mult=cfg["sl_atr"],
        atr_window=cfg["atr_windows"], min_rr=cfg["min_rr"],
    )
    tb_tr["tb_w"] = uniqueness_weights(tb_tr["tb_end"].to_numpy(), tb_tr["tb_label"].notna().to_numpy())
    data_tr = feats_tr.join(make_targets(train_df, cfg["steps"])).join(tb_tr).iloc[WARMUP_ROWS:]
    data_tr = data_tr.dropna(subset=["y_close", "y_high", "y_low", "tb_label", "tb_w"])
    feat_cols = list(feats_tr.columns)

    val_cut = int(len(data_tr) * 0.8)
    tr_sub, va_sub = data_tr.iloc[: val_cut - gap], data_tr.iloc[val_cut:]
    m_val = _fit_bundle_models(
        tr_sub[feat_cols], tr_sub["y_close"], tr_sub["y_high"], tr_sub["y_low"],
        tr_sub["tb_label"], tr_sub["tb_w"], n_est=250,
    )
    y_va = va_sub["tb_label"].to_numpy().astype(int)
    p_raw = _tb_proba(m_val["tb_clf"], va_sub[feat_cols])
    temp = fit_temperature(p_raw, y_va + 1)
    tbm = evaluate_tb(apply_temperature(p_raw, temp), y_va, _class_prior(tr_sub["tb_label"]), cfg["tp_atr"], cfg["sl_atr"])

    final_models = _fit_bundle_models(
        data_tr[feat_cols], data_tr["y_close"], data_tr["y_high"], data_tr["y_low"],
        data_tr["tb_label"], data_tr["tb_w"], n_est=250,
    )
    replay_bundle = dict(
        feature_cols=feat_cols,
        tb_temp=temp,
        tb_metrics=tbm,
        tb_cfg=dict(tp_atr=cfg["tp_atr"], sl_atr=cfg["sl_atr"], min_rr=cfg["min_rr"]),
        **final_models,
    )

    cash = capital
    open_trade = None
    closed_trades = []
    equity_curve = []
    cooldown_until_bar = -1
    day_tracker = {"date": None, "equity": capital}

    for step_num, i in enumerate(range(split_idx, len(closed))):
        if progress_cb and step_num % 10 == 0:
            progress_cb(step_num, bars)

        bar = closed.iloc[i]
        ts = closed.index[i]
        high, low, close_px = float(bar["High"]), float(bar["Low"]), float(bar["Close"])

        if open_trade is not None:
            side = open_trade["side"]
            open_trade["bars_held"] += 1
            open_trade["best_price"] = max(open_trade["best_price"], high) if side == 1 else min(open_trade["best_price"], low)

            moved_r = (open_trade["best_price"] - open_trade["entry_price"]) * side / open_trade["risk_per_unit"]
            if moved_r >= 1.0:
                new_stop = (
                    open_trade["entry_price"]
                    if moved_r < 1.5
                    else open_trade["best_price"] - side * open_trade["risk_per_unit"]
                )
                if (side == 1 and new_stop > open_trade["stop"]) or (side == -1 and new_stop < open_trade["stop"]):
                    open_trade["stop"] = new_stop

            hit_stop = (low <= open_trade["stop"]) if side == 1 else (high >= open_trade["stop"])
            hit_tp = (high >= open_trade["target"]) if side == 1 else (low <= open_trade["target"])
            hit_time = open_trade["bars_held"] >= open_trade["max_hold_bars"]

            exit_px, reason = None, None
            if hit_stop:
                exit_px = open_trade["stop"]
                reason = "TRAILING_STOP" if open_trade["stop"] != open_trade["initial_stop"] else "STOP_LOSS"
            elif hit_tp:
                exit_px = open_trade["target"]
                reason = "TAKE_PROFIT"
            elif hit_time:
                exit_px = close_px
                reason = "TIME_STOP"

            if exit_px is not None:
                fill = exit_px * (1 - side * SLIPPAGE_PCT)
                gross = (fill - open_trade["entry_price"]) * open_trade["qty"] * side
                exit_fee = fill * open_trade["qty"] * FEE_PCT
                net = gross - exit_fee - open_trade["entry_fee"]
                cash += gross - exit_fee
                closed_trades.append({
                    "symbol": symbol,
                    "direction": open_trade["direction"],
                    "entry_time": open_trade["entry_time"],
                    "exit_time": iso(ts),
                    "entry_price": round_price(open_trade["entry_price"]),
                    "exit_price": round_price(fill),
                    "confidence": open_trade["confidence"],
                    "exit_reason": reason,
                    "net_pnl": round(net, 2),
                    "r_multiple": round(net / open_trade["risk_amount"], 2) if open_trade["risk_amount"] else 0.0,
                })
                open_trade = None
                cooldown_until_bar = i + max(1, COOLDOWN_SECONDS // TF_SECONDS[tf])

        unreal = 0.0 if open_trade is None else (close_px - open_trade["entry_price"]) * open_trade["qty"] * open_trade["side"]
        equity = cash + unreal
        equity_curve.append([int(ts.timestamp() * 1000), round(equity, 2)])

        day_str = ts.strftime("%Y-%m-%d")
        if day_tracker["date"] != day_str:
            day_tracker = {"date": day_str, "equity": equity}
        if equity < day_tracker["equity"] * (1.0 - MAX_DAILY_LOSS_PCT / 100.0):
            continue

        if open_trade is None and i >= cooldown_until_bar and i < len(closed) - 1:
            hist_slice = closed.iloc[max(0, i - 300) : i + 1]
            s15 = None if raw_15m is None else raw_15m.loc[:ts].tail(300)
            s5 = None if raw_5m is None else raw_5m.loc[:ts].tail(300)
            ctx_s = None if ctx_all is None else ctx_all.loc[:ts].tail(320)

            sig = _eval_replay_bar(symbol, hkey, replay_bundle, hist_slice, s15, s5, ctx_s)
            if sig is not None:
                side = sig["side"]
                entry = close_px * (1 + side * SLIPPAGE_PCT)
                stop = sig["stop"]
                risk_per_unit = abs(entry - stop)
                if risk_per_unit > 0 and ((side == 1 and stop < entry) or (side == -1 and stop > entry)):
                    conf_norm = sig["confidence"] / 100.0
                    scale = 0.5 + min(1.0, max(0.0, (conf_norm - META_MIN_CONFIDENCE) / (0.95 - META_MIN_CONFIDENCE)))
                    horizon_weight = EXECUTION_HORIZON_WEIGHTS.get(hkey, 1.0)
                    qty = min(
                        (equity * RISK_PER_TRADE * scale * horizon_weight) / risk_per_unit,
                        (equity * MAX_POSITION_PCT) / entry,
                    )
                    if qty * entry >= MIN_TRADE_NOTIONAL:
                        fee = qty * entry * FEE_PCT
                        cash -= fee
                        open_trade = {
                            "direction": sig["signal"],
                            "side": side,
                            "entry_time": iso(ts),
                            "entry_price": entry,
                            "qty": qty,
                            "stop": stop,
                            "initial_stop": stop,
                            "target": sig["target"],
                            "risk_per_unit": risk_per_unit,
                            "risk_amount": risk_per_unit * qty,
                            "entry_fee": fee,
                            "confidence": sig["confidence"],
                            "bars_held": 0,
                            "max_hold_bars": sig["max_hold_bars"],
                            "best_price": entry,
                        }

    final_equity = equity_curve[-1][1] if equity_curve else capital
    wins = [t["net_pnl"] for t in closed_trades if t["net_pnl"] > 0]
    losses = [-t["net_pnl"] for t in closed_trades if t["net_pnl"] < 0]
    peak, max_dd = capital, 0.0
    for _, eq in equity_curve:
        peak = max(peak, eq)
        if peak > 0:
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)

    summary = {
        "symbol": symbol,
        "horizon": hkey,
        "bars_replayed": bars,
        "start_time": iso(closed.index[split_idx]),
        "end_time": iso(closed.index[-1]),
        "starting_capital": round(capital, 2),
        "final_equity": round(final_equity, 2),
        "return_pct": round((final_equity / capital - 1.0) * 100.0, 2),
        "total_trades": len(closed_trades),
        "open_at_end": open_trade is not None,
        "win_rate_pct": round(len(wins) / len(closed_trades) * 100.0, 2) if closed_trades else None,
        "profit_factor": round(sum(wins) / sum(losses), 3) if losses else None,
        "avg_r": round(sum(t["r_multiple"] for t in closed_trades) / len(closed_trades), 3) if closed_trades else None,
        "max_drawdown_pct": round(max_dd, 2),
        "oos_model_edge": bool(tbm["edge_ok"]),
        "equity_curve": equity_curve,
        "trades": list(reversed(closed_trades[-50:])),
    }
    with REPLAY_LOCK:
        REPLAY_LATEST[f"{safe_name(symbol)}_{hkey}"] = summary
    return summary


# =====================================================================
# WALK-FORWARD BACKTEST
# =====================================================================

BACKTEST_RESULTS = {}
BACKTEST_JOBS = {}
BACKTEST_LOCK = threading.RLock()
MAX_BACKTEST_RUNS_PER_SERIES = 20
BACKTEST_STRATEGY_VERSION = 13
FEE_PCT = _env_float("PAPER_FEE_PCT", 0.001)          # per side
SLIPPAGE_PCT = _env_float("PAPER_SLIPPAGE_PCT", 0.0003)


def _simulate_barrier_return(ohlc, timestamp, direction, atr_pct, vb, tp_atr, sl_atr,
                             min_rr=TB_MIN_RR, trailing_stop=True):
    """Simulate TP, SL, optional 1R break-even / 1R trail, and vertical barrier exit."""
    try:
        i = ohlc.index.get_loc(timestamp)
        if not isinstance(i, (int, np.integer)):
            return 0.0
    except KeyError:
        return 0.0
    entry = float(ohlc["Close"].iloc[i])
    atr_value = max(0.0, float(atr_pct) * entry)
    stop_distance = max(sl_atr * atr_value, TB_STOP_FLOOR_PCT * entry)
    if stop_distance <= 0:
        return 0.0
    target_distance = max(tp_atr * atr_value, max(TB_MIN_RR, min_rr) * stop_distance)
    target = entry + direction * target_distance
    stop = entry - direction * stop_distance
    best_price = entry
    last_i = min(i + vb, len(ohlc) - 1)
    for j in range(i + 1, last_i + 1):
        high, low = float(ohlc["High"].iloc[j]), float(ohlc["Low"].iloc[j])
        best_price = max(best_price, high) if direction == 1 else min(best_price, low)
        if trailing_stop:
            moved_r = (best_price - entry) * direction / stop_distance
            if moved_r >= 1.0:
                new_stop = entry if moved_r < 1.5 else best_price - direction * stop_distance
                if (direction == 1 and new_stop > stop) or (direction == -1 and new_stop < stop):
                    stop = new_stop
        stopped = low <= stop if direction == 1 else high >= stop
        targeted = high >= target if direction == 1 else low <= target
        if stopped:
            return direction * (stop - entry) / entry
        if targeted:
            return direction * (target - entry) / entry
    exit_price = float(ohlc["Close"].iloc[last_i])
    return direction * (exit_price - entry) / entry


def run_walk_forward_backtest(symbol, hkey, candles=4000, folds=5, n_est=150):
    """
    Expanding-window walk-forward test (purged by max(steps, barrier) candles).
    Fold 1 is warm-up only: shrink factors and the probability temperature
    used on fold k come from folds < k, never from the fold being tested.
    Reports (a) the price-regression head and (b) the triple-barrier trading
    simulation: signals need confidence >= META_MIN_CONFIDENCE and ADX >=
    META_MIN_ADX, trades never overlap, costs = fees + slippage both ways.
    (News sentiment is not available far enough back to be back-tested.)
    """
    symbol = normalize_symbol(symbol)
    started = time.time()
    cfg = HORIZONS[hkey]
    steps, vb = cfg["steps"], cfg["vb"]
    tp_atr, sl_atr = cfg["tp_atr"], cfg["sl_atr"]
    data, feat_cols = build_training_frame(symbol, hkey, candles)
    sim_ohlc = closed_only(get_candles(symbol, cfg["tf"], candles), cfg["tf"])
    sim_ohlc = sim_ohlc[~sim_ohlc.index.duplicated(keep="last")].sort_index()
    n = len(data)
    start = int(n * 0.5)
    size = (n - start) // folds
    if size < 50:
        raise ValueError("not enough data for a walk-forward test")
    gap = max(steps, vb)

    raw_p, raw_y, rep_raw, rep_scaled, rep_y = [], [], [], [], []
    tb_p, tb_y = [], []
    rep_tbp, rep_tby, rep_tbr, rep_adx, rep_atr = [], [], [], [], []
    for k in range(folds):
        tr_end = start + k * size
        te_hi = tr_end + size if k < folds - 1 else n
        tr, te = data.iloc[:tr_end - gap], data.iloc[tr_end:te_hi]
        ystd = float(np.std(tr["y_close"])) or 1e-4
        model = _new_regressor(n_est).fit(
            tr[feat_cols], np.clip(tr["y_close"] / ystd, -5, 5))
        p = model.predict(te[feat_cols]) * ystd
        y = te["y_close"].values
        if raw_p:
            slope = evaluate_predictions(np.concatenate(raw_p), np.concatenate(raw_y))["shrink"]
            rep_raw.append(p)
            rep_scaled.append(p * slope)
            rep_y.append(y)
        raw_p.append(p)
        raw_y.append(y)

        clf = _fit_tb_classifier(tr[feat_cols], tr["tb_label"], tr["tb_w"], n_est)
        p_te = _tb_proba(clf, te[feat_cols])
        y_te = te["tb_label"].to_numpy().astype(int)
        if tb_p:
            temp = fit_temperature(np.concatenate(tb_p), np.concatenate(tb_y) + 1)
            p_cal = apply_temperature(p_te, temp)
            rep_tbp.append(p_cal)
            rep_tby.append(y_te)
            side_te, _ = tb_decision(p_cal)
            rep_tbr.append(np.asarray([
                _simulate_barrier_return(sim_ohlc, ts, int(side), float(atr_pct), vb,
                                         tp_atr, sl_atr, cfg["min_rr"])
                for ts, side, atr_pct in zip(te.index, side_te, te["tb_atr_pct"].to_numpy())
            ]))
            rep_adx.append(te["adx14"].to_numpy())
            rep_atr.append(te["tb_atr_pct"].to_numpy())
        tb_p.append(p_te)
        tb_y.append(y_te)

    # ---- price regression head ----
    P_raw, P, Y = np.concatenate(rep_raw), np.concatenate(rep_scaled), np.concatenate(rep_y)
    stats = evaluate_predictions(P_raw, Y)
    mae = float(np.mean(np.abs(P - Y)) * 100)
    naive = float(np.mean(np.abs(Y)) * 100)
    cost = 2 * (FEE_PCT + SLIPPAGE_PCT)

    # ---- triple-barrier head + trading simulation ----
    PT, YT = np.concatenate(rep_tbp), np.concatenate(rep_tby)
    RT, ADX, ATRP = np.concatenate(rep_tbr), np.concatenate(rep_adx), np.concatenate(rep_atr)
    fill_min_confidence = BACKTEST_MIN_CONFIDENCE
    tbm = evaluate_tb(PT, YT, _class_prior(data["tb_label"].iloc[:start]),
                      tp_atr, sl_atr, fill_min_confidence)
    direction, conf = tb_decision(PT)
    # Historical scanner components (news/depth/tick flow) are not available
    # for every candle, so the OOS fill score is calibrated model conviction.
    signal_score = 100.0 * conf
    signal = ((conf >= fill_min_confidence)
              & (signal_score >= BACKTEST_MIN_SIGNAL_SCORE)
              & (np.nan_to_num(ADX) >= META_MIN_ADX))
    pnl, r_mult, last = [], [], -10 ** 9
    for i in np.where(signal)[0]:
        if i - last < vb:           # one position at a time
            continue
        last = i
        trade = RT[i] - cost
        risk = max(sl_atr * ATRP[i], TB_STOP_FLOOR_PCT)
        pnl.append(trade)
        r_mult.append(trade / risk if risk > 0 else 0.0)
    pnl, r_mult = np.array(pnl), np.array(r_mult)
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    result = {
        "symbol": symbol, "horizon": hkey, "created_at": iso(time.time()),
        "strategy_version": BACKTEST_STRATEGY_VERSION,
        "barrier_config": {"tp_atr": tp_atr, "sl_atr": sl_atr,
                           "minimum_risk_reward": cfg["min_rr"],
                           "atr_windows": list(cfg["atr_windows"]),
                           "minimum_stop_pct": TB_STOP_FLOOR_PCT,
                           "stop_padding": TB_STOP_PADDING,
                           "tp_extension_factor": TB_TP_EXTENSION_FACTOR,
                           "minimum_signal_score": BACKTEST_MIN_SIGNAL_SCORE},
        "candles": int(n), "folds_evaluated": folds - 1, "oos_samples": int(len(P)),
        "direction_accuracy_pct": round(stats["dir_acc"] * 100, 2),
        "mae_pct": round(mae, 5), "naive_mae_pct": round(naive, 5),
        "improvement_vs_naive_pct": round((1 - mae / naive) * 100, 2) if naive > 0 else 0.0,
        "info_coefficient": round(stats["ic"], 4),
        "triple_barrier": {
            "oos_samples": int(len(YT)),
            "logloss_improvement_pct": round(tbm["logloss_improvement_pct"], 2),
            "decisive_accuracy_pct": round(tbm["decisive_accuracy"] * 100, 2),
            "signals_before_overlap_filter": int(signal.sum()),
            "trades": int(len(pnl)),
            "assumed_round_trip_cost_pct": round(cost * 100, 3),
            "win_rate_pct": round(float((pnl > 0).mean() * 100), 2) if len(pnl) else None,
            "avg_trade_pct": round(float(pnl.mean() * 100), 4) if len(pnl) else None,
            "avg_r": round(float(r_mult.mean()), 3) if len(pnl) else None,
            "total_return_pct": round(float(pnl.sum() * 100), 3) if len(pnl) else 0.0,
            "profit_factor": round(float(wins / losses), 3) if losses > 0 else None,
            "min_confidence": fill_min_confidence,
            "min_signal_score": BACKTEST_MIN_SIGNAL_SCORE, "min_adx": META_MIN_ADX,
        },
        "duration_seconds": round(time.time() - started, 1),
    }
    series_key = f"{safe_name(symbol)}_{hkey}"
    with BACKTEST_LOCK:
        runs = BACKTEST_RESULTS.setdefault(series_key, [])
        runs.append(result)
        del runs[:-MAX_BACKTEST_RUNS_PER_SERIES]
    try:
        path = os.path.join(BACKTEST_DIR, f"{series_key}_{int(time.time())}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    except Exception:
        pass
    return result


def load_backtest_results_from_disk():
    for name in sorted(os.listdir(BACKTEST_DIR)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(BACKTEST_DIR, name), encoding="utf-8") as handle:
                res = json.load(handle)
            if res.get("strategy_version") != BACKTEST_STRATEGY_VERSION:
                continue  # legacy asymmetric-R results are not comparable
            config = res.get("barrier_config", {})
            if not math.isclose(float(config.get("tp_extension_factor", 1.0)),
                                TB_TP_EXTENSION_FACTOR, rel_tol=0.0, abs_tol=1e-9):
                continue  # don't mix target-extension sensitivity runs with active settings
            key = f"{safe_name(res['symbol'])}_{res['horizon']}"
            BACKTEST_RESULTS.setdefault(key, []).append(res)
        except Exception:
            continue
    for runs in BACKTEST_RESULTS.values():
        del runs[:-MAX_BACKTEST_RUNS_PER_SERIES]


def start_backtest_job(symbol, horizons):
    job_id = uuid.uuid4().hex[:10]
    job = {"id": job_id, "symbol": normalize_symbol(symbol), "status": "running",
           "done": 0, "total": len(horizons), "results": [], "errors": {}}
    with BACKTEST_LOCK:
        BACKTEST_JOBS[job_id] = job

    def work():
        for h in horizons:
            try:
                res = run_walk_forward_backtest(job["symbol"], h)
                with BACKTEST_LOCK:
                    job["results"].append(res)
            except Exception as exc:
                with BACKTEST_LOCK:
                    job["errors"][h] = str(exc)
            with BACKTEST_LOCK:
                job["done"] += 1
        with BACKTEST_LOCK:
            job["status"] = "finished"

    threading.Thread(target=work, name=f"backtest-{job_id}", daemon=True).start()
    return job


# =====================================================================
# LIVE FEED  (Binance WebSocket + REST polling fallback)
# =====================================================================

FEED_STOP = threading.Event()
FEED_THREADS = []


def _on_tick(symbol, price, extra=None, source="ws"):
    now = time.time()
    with LIVE_TICK_LOCK:
        tick = dict(LIVE_TICK_STORE.get(symbol, {}))
        tick.update(extra or {})
        tick.update(symbol=symbol, ltp=float(price), received_at=now,
                    updated_at=iso(now), source=source)
        LIVE_TICK_STORE[symbol] = tick
        hist = TICK_HISTORY.setdefault(symbol, deque(maxlen=TICK_HISTORY_MAXLEN))
        if not hist or now - hist[-1][0] >= 1.0:
            hist.append((now, float(price)))
        FEED_STATE["last_message_at"] = now
        FEED_STATE["messages"] += 1
    bid, ask = (extra or {}).get("bid"), (extra or {}).get("ask")
    mid = (float(bid) + float(ask)) / 2 if bid and ask else float(price)
    if EXECUTOR.mode == "live":
        try:
            EXECUTOR.manage_tick(symbol, mid)
        except Exception as exc:
            FEED_STATE["last_error"] = f"live exit: {type(exc).__name__}: {exc}"
    else:
        process_paper_trade_tick(symbol, mid)


def _ws_symbol_map(symbols):
    return {s.replace("/", "").lower(): s for s in symbols}


def _handle_ws_message(message, symbol_map):
    msg = json.loads(message)
    stream, data = msg.get("stream", ""), msg.get("data", {})
    symbol = symbol_map.get(stream.split("@")[0])
    if not symbol:
        return
    if "bids" in data:  # partial book depth stream
        book = normalize_order_book(data["bids"], data["asks"])
        with DEPTH_LOCK:
            DEPTH_STORE[symbol] = dict(book, updated_at=time.time())
        record_book(symbol, book["bids"], book["asks"])
        return
    if data.get("e") == "aggTrade":
        record_trade(symbol, data.get("q", 0), data.get("m", False),
                     float(data.get("T", time.time() * 1000)) / 1000)
        return
    if data.get("e") == "kline":
        candle = data.get("k", {})
        if candle.get("x"):
            row = [candle.get("t"), candle.get("o"), candle.get("h"),
                   candle.get("l"), candle.get("c"), candle.get("v")]
            clean = _rows_to_df([row])
            if clean is not None and not clean.empty:
                key = (symbol, "1m")
                with CANDLE_LOCK:
                    old = CANDLE_STORE.get(key, {}).get("df")
                    if old is not None and not old.empty:
                        tail_start = max(0, len(old) - 220)
                        tail = pd.concat([old.iloc[tail_start:], clean])
                        tail = tail[~tail.index.duplicated(keep="last")].sort_index()
                        tail_valid = DataValidator.validate_candles(tail)
                        if candle.get("t") is not None:
                            stamp = pd.to_datetime(candle["t"], unit="ms", utc=True)
                            if stamp not in tail_valid.index:
                                FEED_STATE["last_error"] = "rejected invalid or flash-anomaly 1m candle"
                                return
                        merged = pd.concat([old.iloc[:tail_start], tail_valid])
                    else:
                        merged = DataValidator.validate_candles(clean)
                    merged = merged[~merged.index.duplicated(keep="last")].sort_index().tail(CANDLE_MAX_ROWS)
                    CANDLE_STORE[key] = {"df": merged, "fetched_at": time.time(), "exhausted": False}
        return
    if data.get("e") == "24hrTicker":
        _on_tick(symbol, data["c"], {
            "bid": _num(data.get("b")), "ask": _num(data.get("a")),
            "change_pct_24h": _num(data.get("P"), 3),
            "high_24h": _num(data.get("h")), "low_24h": _num(data.get("l")),
            "volume_24h_quote": _num(data.get("q"), 0),
        }, "websocket")


def _ws_worker(symbols):
    symbol_map = _ws_symbol_map(symbols)
    base = os.getenv("BINANCE_WS_URL", "wss://stream.binance.com:9443").rstrip("/")
    streams = binance_streams(symbol_map.values())
    url = f"{base}/stream?streams=" + "/".join(streams)
    backoff = 2
    while not FEED_STOP.is_set():
        started = time.time()

        def on_open(_ws):
            FEED_STATE.update(connected=True, mode="websocket", last_error=None)
            print(f"📡 CRYPTO WEBSOCKET CONNECTED ({len(symbol_map)} symbols)", flush=True)

        def on_message(_ws, message):
            try:
                _handle_ws_message(message, symbol_map)
            except Exception as exc:
                FEED_STATE["last_error"] = f"parse: {exc}"

        def on_error(_ws, error):
            FEED_STATE["last_error"] = str(error)

        def on_close(_ws, *_args):
            FEED_STATE["connected"] = False

        try:
            ws = websocket.WebSocketApp(url, on_open=on_open, on_message=on_message,
                                        on_error=on_error, on_close=on_close)
            ws.run_forever(ping_interval=20, ping_timeout=10)
        except Exception as exc:
            FEED_STATE["last_error"] = f"{type(exc).__name__}: {exc}"
        FEED_STATE["connected"] = False
        FEED_STATE["reconnect_count"] += 1
        backoff = 2 if time.time() - started > 120 else min(backoff * 2, 60)
        FEED_STOP.wait(backoff)


def _poll_worker(symbols):
    """REST fallback. Idle while the WebSocket delivers fresh messages."""
    interval = _env_float("LIVE_POLL_SECONDS", 3)
    rotate = 0
    while not FEED_STOP.is_set():
        ws_alive = (FEED_STATE["connected"] and FEED_STATE["last_message_at"]
                    and time.time() - FEED_STATE["last_message_at"] < 10)
        if not ws_alive:
            try:
                tickers = _exchange_call("fetch_tickers", symbols, retries=1)
                for sym, data in tickers.items():
                    price = data.get("last") or data.get("close")
                    if price:
                        _on_tick(sym, price, {
                            "bid": _num(data.get("bid")), "ask": _num(data.get("ask")),
                            "change_pct_24h": _num(data.get("percentage"), 3),
                            "high_24h": _num(data.get("high")), "low_24h": _num(data.get("low")),
                            "volume_24h_quote": _num(data.get("quoteVolume"), 0),
                        }, "rest")
                FEED_STATE.update(mode="rest_polling", connected=True, last_error=None)
            except Exception as exc:
                FEED_STATE.update(connected=False, last_error=f"{type(exc).__name__}: {exc}")
            try:  # one order book per cycle, round-robin
                get_depth_features(symbols[rotate % len(symbols)], max_age=0)
                rotate += 1
            except Exception:
                pass
        FEED_STOP.wait(interval)


def start_live_feed(symbols=None):
    symbols = [normalize_symbol(s) for s in (symbols or TRACKED_SYMBOLS)]
    FEED_STOP.clear()
    if HAVE_WS and EXCHANGE_ID == "binance" and _env_bool("LIVE_WEBSOCKET", True):
        t = threading.Thread(target=_ws_worker, args=(symbols,), name="ws-feed", daemon=True)
        t.start()
        FEED_THREADS.append(t)
    else:
        print("ℹ️ WebSocket not used (missing websocket-client / non-Binance / disabled); "
              "using REST polling.", flush=True)
    t = threading.Thread(target=_poll_worker, args=(symbols,), name="poll-feed", daemon=True)
    t.start()
    FEED_THREADS.append(t)
    return True


# =====================================================================
# AUTOMATED PAPER TRADING  (simulated only, driven by Trend Scanner picks)
# =====================================================================

STARTING_CAPITAL = _env_float("PAPER_STARTING_CAPITAL", 10000.0)   # USDT
RISK_PER_TRADE = _env_float("PAPER_RISK_PER_TRADE", 0.01)          # of equity
MAX_POSITION_PCT = _env_float("PAPER_MAX_POSITION_PCT", 0.20)      # of equity
MAX_OPEN_TRADES = _env_int("PAPER_MAX_OPEN_TRADES", 5)
MAX_HOLD_SECONDS = _env_int("PAPER_MAX_HOLD_MINUTES", 360) * 60
COOLDOWN_SECONDS = _env_int("PAPER_COOLDOWN_MINUTES", 15) * 60
MAX_DAILY_LOSS_PCT = _env_float("PAPER_MAX_DAILY_LOSS_PCT", 3.0)   # circuit breaker
MAX_SAME_DIRECTION = _env_int("PAPER_MAX_SAME_DIRECTION", 3)       # crypto is highly correlated
MIN_TRADE_NOTIONAL = 10.0
EXECUTOR = CCXTExecutor()
TREND_SCAN_LOCK = threading.RLock()
TREND_SCAN_RESULTS = {
    "updated_at": None,
    "results": [],
    "top_long": [],
    "top_short": [],
    "errors": {},
    "scan_seconds": 0.0,
}

def _notify_executor_entry(symbol, direction, qty, *, price=None, stop=None, target=None,
                           signal_horizon=None, score=None, confidence=None):
    ex = globals().get("EXECUTOR")
    if ex is None or not hasattr(ex, "execute_entry"):
        return None
    if getattr(ex, "mode", "paper") != "live" or not getattr(ex, "live_enabled", False):
        return None
    if getattr(ex, "market_type", "swap") not in {"swap", "future"} and str(direction).upper() != "LONG":
        return None
    try:
        return ex.execute_entry(
            symbol, direction, qty,
            price=price, stop=stop, target=target,
            signal_horizon=signal_horizon or "5m",
            score=score if score is not None else 50.0,
            confidence=confidence if confidence is not None else 0.75,
        )
    except Exception as exc:
        print(f"?? EXECUTOR entry skipped/failed for {symbol} {direction}: {exc}", flush=True)
        return None


def _notify_executor_exit(symbol, direction, qty):
    ex = globals().get("EXECUTOR")
    if ex is None or not hasattr(ex, "execute_exit"):
        return None
    if getattr(ex, "mode", "paper") != "live" or not getattr(ex, "live_enabled", False):
        return None
    if getattr(ex, "market_type", "swap") not in {"swap", "future"} and str(direction).upper() != "LONG":
        return None
    try:
        return ex.execute_exit(symbol, direction, qty)
    except Exception as exc:
        print(f"?? EXECUTOR exit skipped/failed for {symbol} {direction}: {exc}", flush=True)
        return None


PAPER_LOCK = threading.RLock()
PAPER_STATE = None


def _new_paper_state():
    return {"starting_capital": STARTING_CAPITAL, "cash": STARTING_CAPITAL, "day_start": {},
            "created_at": iso(time.time()), "open": {}, "closed": [],
            "equity_curve": [[time.time(), STARTING_CAPITAL]]}


def _save_paper_state():
    tmp = PAPER_TRADES_FILE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(PAPER_STATE, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, PAPER_TRADES_FILE)
    except Exception as exc:
        print(f"⚠️ paper trade save error: {exc}", flush=True)


def load_paper_state():
    global PAPER_STATE
    with PAPER_LOCK:
        state = _new_paper_state()
        if os.path.exists(PAPER_TRADES_FILE):
            try:
                with open(PAPER_TRADES_FILE, encoding="utf-8") as handle:
                    raw = json.load(handle)
                if isinstance(raw, dict) and "open" in raw and isinstance(raw["open"], dict):
                    state.update(raw)
                elif isinstance(raw, list):
                    for idx, item in enumerate(raw):
                        if not isinstance(item, dict):
                            continue
                        sym_tf = str(item.get("symbol_tf") or item.get("symbol") or f"TRADE_{idx}")
                        sym_clean = sym_tf.replace("_5m", "").replace("_15m", "").replace("_", "/")
                        direction = str(item.get("direction") or ("LONG" if str(item.get("side", "")).upper() == "BUY" else "SHORT")).upper()
                        side_num = 1 if direction == "LONG" else -1
                        entry = float(item.get("entry_price") or item.get("entry") or 0.0)
                        qty = float(item.get("quantity") or item.get("qty") or 0.0)
                        notional = float(item.get("notional") or (entry * qty) or 100.0)
                        stop = float(item.get("stop_loss") if item.get("stop_loss") is not None else (item.get("stop") or 0.0))
                        target_px = float(item.get("take_profit") if item.get("take_profit") is not None else (item.get("target") or 0.0))
                        status = str(item.get("status") or "OPEN").upper()
                        norm_rec = {
                            "id": item.get("id") or sym_tf,
                            "symbol": sym_clean,
                            "symbol_tf": sym_tf,
                            "direction": direction,
                            "side": side_num,
                            "entry_price": entry,
                            "qty": qty,
                            "quantity": qty,
                            "notional": notional,
                            "stop": stop,
                            "target": target_px,
                            "confidence": round(abs(float(item.get("score_5m") or 0.0)) * 100.0, 1),
                            "risk_scale": 1.0,
                            "opened_ts": float(item.get("opened_ts") or time.time()),
                            "status": status,
                        }
                        if status == "OPEN":
                            state["open"][sym_tf] = norm_rec
                        else:
                            norm_rec.setdefault("exit_price", float(item.get("exit_price") or entry))
                            norm_rec.setdefault("exit_reason", str(item.get("exit_reason") or status))
                            norm_rec.setdefault("net_pnl", float(item.get("net_pnl") or item.get("realised_pnl") or 0.0))
                            norm_rec.setdefault("r_multiple", float(item.get("r_multiple") or 0.0))
                            state["closed"].append(norm_rec)
            except Exception:
                pass
        PAPER_STATE = state


def reset_paper_state():
    global PAPER_STATE
    with PAPER_LOCK:
        PAPER_STATE = _new_paper_state()
        _save_paper_state()


def _unrealised(trade, price):
    s = trade.get("side") if trade.get("side") in (1, -1) else (1 if str(trade.get("direction") or "LONG").strip().upper() in ("LONG", "BUY", "1") else -1)
    return (float(price) - float(trade.get("entry_price") or price)) * float(trade.get("qty") or 0.0) * s



def paper_equity():
    evaluate_paper_stops_and_targets()
    with PAPER_LOCK:
        equity = PAPER_STATE["cash"]
        for trade in PAPER_STATE["open"].values():
            price = (get_live_tick(trade["symbol"], max_age=120) or {}).get("ltp") \
                or trade["entry_price"]
            equity += _unrealised(trade, price)
        return equity


def open_paper_trade(pick, live_price):
    """Open a simulated trade from a Trend Scanner pick."""
    if not execution_pick_eligible(pick):
        return None
    symbol, direction = pick["symbol"], pick["direction"]
    side = 1 if direction == "LONG" else -1
    with PAPER_LOCK:
        if symbol in {t["symbol"] for t in PAPER_STATE["open"].values()}:
            return None
        if len(PAPER_STATE["open"]) >= MAX_OPEN_TRADES:
            return None
        for closed in reversed(PAPER_STATE["closed"][-50:]):
            if closed["symbol"] == symbol and time.time() - closed["closed_ts"] < COOLDOWN_SECONDS:
                return None
        if sum(1 for t in PAPER_STATE["open"].values() if t["direction"] == direction) >= MAX_SAME_DIRECTION:
            return None

        equity = paper_equity()
        today = utc_now().strftime("%Y-%m-%d")
        day = PAPER_STATE.get("day_start") or {}
        if day.get("date") != today:
            day = PAPER_STATE["day_start"] = {"date": today, "equity": equity}
        if equity < day["equity"] * (1 - MAX_DAILY_LOSS_PCT / 100.0):
            return None      # daily loss limit reached: no new trades until tomorrow (UTC)
        entry = live_price * (1 + side * SLIPPAGE_PCT)
        stop = pick["stop"]
        risk_per_unit = abs(entry - stop)
        if risk_per_unit <= 0 or (side == 1 and stop >= entry) or (side == -1 and stop <= entry):
            return None
        open_notional = sum(t["qty"] * t["entry_price"] for t in PAPER_STATE["open"].values())
        max_notional = min(equity * MAX_POSITION_PCT, max(0.0, equity - open_notional))
        # conviction-scaled risk: 0.5x at the confidence threshold up to 1.5x at >= 95%
        conf = float(pick.get("confidence") or META_MIN_CONFIDENCE)
        scale = 0.5 + min(1.0, max(0.0, (conf - META_MIN_CONFIDENCE) / (0.95 - META_MIN_CONFIDENCE)))
        funding = pick.get("funding_rate_pct")
        adverse_funding = funding is not None and (
            (side == 1 and float(funding) > 0) or (side == -1 and float(funding) < 0))
        funding_factor = max(0.5, 1 - min(0.5, abs(float(funding or 0)) * 5)) if adverse_funding else 1.0
        horizon_weight = EXECUTION_HORIZON_WEIGHTS[pick["signal_horizon"]]
        qty = min(equity * RISK_PER_TRADE * scale * funding_factor * horizon_weight / risk_per_unit,
                  max_notional / entry)
        if qty * entry < MIN_TRADE_NOTIONAL:
            return None

        target = entry + side * max(abs(float(pick["target"]) - entry),
                                    HORIZONS[pick["signal_horizon"]]["min_rr"] * risk_per_unit)
        fee = qty * entry * FEE_PCT
        trade = {
            "id": uuid.uuid4().hex[:8], "symbol": symbol, "direction": direction,
            "side": side, "entry_price": entry, "qty": qty,
            "notional": qty * entry, "stop": stop, "initial_stop": stop,
            "target": target, "risk_per_unit": risk_per_unit,
            "risk_amount": risk_per_unit * qty, "entry_fee": fee,
            "score": pick["score"], "confluence": pick.get("confluence"),
            "confidence": pick.get("confidence"), "risk_scale": round(scale, 2),
            "signal_horizon": pick["signal_horizon"],
            "funding_risk_factor": round(funding_factor, 3),
            "news_sentiment": pick.get("news_sentiment"),
            "funding_rate_pct": pick.get("funding_rate_pct"),
            "max_hold_seconds": pick.get("max_hold_seconds") or MAX_HOLD_SECONDS,
            "opened_at": iso(time.time()), "opened_ts": time.time(),
            "source": "trend_scanner", "best_price": entry,
        }
        PAPER_STATE["cash"] -= fee
        PAPER_STATE["open"][trade["id"]] = trade
        _save_paper_state()
        _notify_executor_entry(
            symbol, direction, qty, price=entry, stop=stop, target=target,
            signal_horizon=pick.get("signal_horizon"), score=pick.get("score"),
            confidence=pick.get("confidence"),
        )
    print(f"📝 PAPER {direction} {symbol} @ {entry:.6g} qty={qty:.6g} "
          f"SL={stop:.6g} TP={target:.6g} conf={conf:.0%} risk x{scale:.2f}", flush=True)
    return trade


def _close_paper_trade(trade, price, reason):
    """Caller must hold PAPER_LOCK."""
    if "id" not in trade or not trade["id"]:
        import uuid
        trade["id"] = uuid.uuid4().hex[:12]
    if not isinstance(trade, dict):
        return None
    if "symbol" not in trade or not trade["symbol"]:
        trade["symbol"] = "UNKNOWN/USDT"
    if "direction" not in trade or not trade["direction"]:
        s_raw = trade.get("side")
        trade["direction"] = "SHORT" if s_raw in (-1, "-1", "SHORT", "SELL") else "LONG"
    if "side" not in trade or trade["side"] not in (1, -1):
        d = str(trade.get("direction") or "LONG").strip().upper()
        trade["side"] = 1 if d in ("LONG", "BUY", "1") else -1
    if "entry_price" not in trade or not float(trade.get("entry_price") or 0.0):
        trade["entry_price"] = float(price or 0.0)
    if "qty" not in trade or not float(trade.get("qty") or 0.0):
        trade["qty"] = 0.0
    if "entry_fee" not in trade or trade["entry_fee"] is None:
        fee_r = float(globals().get("FEE_PCT", globals().get("BINANCE_SPOT_FEE_RATE", 0.001)))
        trade["entry_fee"] = float(trade.get("entry_price") or 0.0) * abs(float(trade.get("qty") or 0.0)) * fee_r
    if "notional" not in trade or not trade["notional"]:
        ep = float(trade.get("entry_price") or price or 0.0)
        q = abs(float(trade.get("qty") or 0.0))
        calc_notional = ep * q
        trade["notional"] = calc_notional if calc_notional > 0 else max(abs(float(price or 1.0)) * max(q, 1e-6), 1.0)
    if "risk_amount" not in trade or not trade["risk_amount"]:
        ep = float(trade.get("entry_price") or price or 0.0)
        q = abs(float(trade.get("qty") or 0.0))
        sp_raw = trade.get("stop") if trade.get("stop") is not None else trade.get("stop_loss")
        if sp_raw is not None and float(sp_raw) > 0 and ep > 0 and q > 0:
            calc_risk = abs(ep - float(sp_raw)) * q
        else:
            calc_risk = float(globals().get("PAPER_RISK_PER_TRADE", 100.0))
        trade["risk_amount"] = calc_risk if calc_risk > 0 else 100.0

    if "notional" not in trade or not trade["notional"]:
        ep = float(trade.get("entry_price") or price or 0.0)
        q = abs(float(trade.get("qty") or 0.0))
        calc_notional = ep * q
        trade["notional"] = calc_notional if calc_notional > 0 else max(abs(float(price or 1.0)) * max(q, 1e-6), 1.0)
    if "side" not in trade or trade["side"] not in (1, -1):
        d = str(trade.get("direction") or "LONG").strip().upper()
        trade["side"] = 1 if d in ("LONG", "BUY", "1") else -1
    if "entry_fee" not in trade or trade["entry_fee"] is None:
        fee_r = float(globals().get("FEE_PCT", globals().get("BINANCE_SPOT_FEE_RATE", 0.001)))
        trade["entry_fee"] = float(trade.get("entry_price") or 0.0) * float(trade.get("qty") or 0.0) * fee_r
    side = trade["side"]
    fill = price * (1 - side * SLIPPAGE_PCT)
    gross = (fill - trade["entry_price"]) * trade["qty"] * side
    exit_fee = fill * trade["qty"] * FEE_PCT
    net = gross - exit_fee - trade["entry_fee"]
    PAPER_STATE["cash"] += gross - exit_fee
    record = dict(trade, exit_price=fill, closed_at=iso(time.time()), closed_ts=time.time(),
                  exit_reason=reason, net_pnl=net,
                  pnl_pct=net / trade["notional"] * 100,
                  r_multiple=net / trade["risk_amount"] if trade["risk_amount"] else 0.0)
    PAPER_STATE["open"].pop(trade["id"], None)
    PAPER_STATE["closed"].append(record)
    del PAPER_STATE["closed"][:-500]
    PAPER_STATE["equity_curve"].append([time.time(), PAPER_STATE["cash"]])
    del PAPER_STATE["equity_curve"][:-2000]
    _save_paper_state()
    print(f"📕 PAPER CLOSE {trade['symbol']} {reason} net={net:+.2f} "
          f"({record['r_multiple']:+.2f}R)", flush=True)



def evaluate_paper_stops_and_targets(price_map=None):
    """Auto-close open paper trades whose stop loss or target has been breached."""
    import threading

    lock = globals().get("PAPER_LOCK") or threading.RLock()
    close_fn = globals().get("_close_paper_trade")
    save_fn = globals().get("_save_paper_state") or globals().get("save_paper_state")
    tick_fn = globals().get("get_live_tick")
    live_fn = globals().get("get_live_price")

    if not callable(close_fn):
        return []

    closed_now = []
    with lock:
        state = globals().get("PAPER_STATE")
        if not isinstance(state, dict) or not isinstance(state.get("open"), dict):
            return []

        open_map = state["open"]
        for key in list(open_map.keys()):
            trade = open_map.get(key)
            if not isinstance(trade, dict):
                continue

            sym = str(trade.get("symbol") or key).strip().upper()
            side_val = trade.get("side")
            if side_val in (1, -1):
                side = int(side_val)
            else:
                d = str(trade.get("direction") or "LONG").strip().upper()
                side = 1 if d in ("LONG", "BUY", "1") else -1

            px = None
            if isinstance(price_map, dict):
                for cand in (sym, key, sym.replace("/", "_"), sym.replace("_", "/")):
                    if cand in price_map and price_map[cand] is not None:
                        try:
                            px = float(price_map[cand])
                            break
                        except (TypeError, ValueError):
                            pass

            if (px is None or px <= 0) and callable(tick_fn):
                try:
                    tk = tick_fn(sym, max_age=120) or {}
                    raw_ltp = tk.get("ltp") if tk.get("ltp") is not None else tk.get("price")
                    if raw_ltp is not None and float(raw_ltp) > 0:
                        px = float(raw_ltp)
                except Exception:
                    pass

            if (px is None or px <= 0) and callable(live_fn):
                try:
                    lp = live_fn(sym)
                    if lp is not None and float(lp) > 0:
                        px = float(lp)
                except Exception:
                    pass

            if px is None or px <= 0:
                continue

            trade["current_price"] = px

            stop_raw = trade.get("stop") if trade.get("stop") is not None else trade.get("stop_loss")
            target_raw = trade.get("target") if trade.get("target") is not None else trade.get("take_profit")

            stop_px = float(stop_raw) if stop_raw is not None and float(stop_raw) > 0 else None
            target_px = float(target_raw) if target_raw is not None and float(target_raw) > 0 else None

            hit_reason = None
            if side == 1:  # LONG
                if stop_px is not None and px <= stop_px:
                    hit_reason = "STOP_LOSS"
                elif target_px is not None and px >= target_px:
                    hit_reason = "TARGET_HIT"
            else:  # SHORT
                if stop_px is not None and px >= stop_px:
                    hit_reason = "STOP_LOSS"
                elif target_px is not None and px <= target_px:
                    hit_reason = "TARGET_HIT"

            if hit_reason:
                close_fn(trade, px, hit_reason)
                if key in open_map:
                    del open_map[key]
                closed_now.append({"symbol": sym, "price": px, "reason": hit_reason})

        if closed_now and callable(save_fn):
            save_fn()

    return closed_now

def process_paper_trade_tick(symbol, price):
    """Evaluate SL / TP / trailing stop / time stop for one live price."""
    if not PAPER_STATE or not PAPER_STATE["open"]:
        return
    with PAPER_LOCK:
        for trade in list(PAPER_STATE["open"].values()):
            if trade["symbol"] != symbol:
                continue
            side = trade["side"]
            trade["best_price"] = max(trade["best_price"], price) if side == 1 \
                else min(trade["best_price"], price)
            moved_r = (trade["best_price"] - trade["entry_price"]) * side / trade["risk_per_unit"]
            if moved_r >= 1.0:  # break-even, then trail 1R behind the best price
                new_stop = trade["entry_price"] if moved_r < 1.5 else \
                    trade["best_price"] - side * trade["risk_per_unit"]
                if (side == 1 and new_stop > trade["stop"]) or (side == -1 and new_stop < trade["stop"]):
                    trade["stop"] = new_stop
            if (side == 1 and price <= trade["stop"]) or (side == -1 and price >= trade["stop"]):
                reason = "TRAILING_STOP" if trade["stop"] != trade["initial_stop"] else "STOP_LOSS"
                _close_paper_trade(trade, price, reason)
            elif (side == 1 and price >= trade["target"]) or (side == -1 and price <= trade["target"]):
                _close_paper_trade(trade, trade["target"], "TAKE_PROFIT")
            elif time.time() - trade["opened_ts"] > trade.get("max_hold_seconds", MAX_HOLD_SECONDS):
                _close_paper_trade(trade, price, "TIME_STOP")


BINANCE_SPOT_FEE_RATE = 0.001      # 0.10% Binance Spot VIP 0 per side (0.00075 with BNB discount)
CRYPTO_SLIPPAGE_BPS = 2.0  # 2 bps (0.02%) per leg; set to 0.0 to disable slippage
BINANCE_ENTRY_FEE_RATE = BINANCE_SPOT_FEE_RATE
BINANCE_EXIT_FEE_RATE = BINANCE_SPOT_FEE_RATE


def calc_actual_crypto_net_pnl(entry_price, exit_price, qty, direction="LONG", funding_fee=0.0, entry_fee_paid=None, fee_rate=None, slippage_bps=None):
    """Calculate exact round-trip Gross P&L, entry/exit fees, slippage cost, and Net P&L."""
    ep = float(entry_price or 0.0)
    xp = float(exit_price or 0.0)
    q = abs(float(qty or 0.0))
    rate = float(fee_rate if fee_rate is not None else globals().get("BINANCE_SPOT_FEE_RATE", 0.001))
    slip_bps = float(slippage_bps if slippage_bps is not None else globals().get("CRYPTO_SLIPPAGE_BPS", 0.0))
    slip_rate = max(0.0, slip_bps) / 10000.0

    side_sign = 1.0 if str(direction or "LONG").upper() in ("LONG", "BUY", "1") else -1.0
    gross_pnl = (xp - ep) * q * side_sign

    entry_notional = ep * q
    exit_notional = xp * q
    entry_fee = float(entry_fee_paid) if entry_fee_paid is not None else (entry_notional * rate)
    exit_fee = exit_notional * rate
    slippage_cost = (entry_notional + exit_notional) * slip_rate
    funding = float(funding_fee or 0.0)

    total_fees = entry_fee + exit_fee + slippage_cost + funding
    net_pnl = gross_pnl - total_fees

    return {
        "gross_pnl": round(gross_pnl, 4),
        "entry_fee": round(entry_fee, 4),
        "exit_fee": round(exit_fee, 4),
        "slippage_cost": round(slippage_cost, 4),
        "funding_fee": round(funding, 4),
        "total_fees": round(total_fees, 4),
        "net_pnl": round(net_pnl, 4),
    }

def calc_binance_net_pnl(entry_price, exit_price, qty, direction, entry_fee_rate=None, exit_fee_rate=None):
    return calc_actual_crypto_net_pnl(
        entry_price=entry_price,
        exit_price=exit_price,
        qty=qty,
        direction=direction,
        entry_fee_rate=entry_fee_rate,
        exit_fee_rate=exit_fee_rate,
        funding_fee=0.0,
    )


def manual_open_paper_trade(symbol, direction, entry_price=None, stop_price=None, target_price=None, risk_usd=100.0):
    """Manually open a paper trade synced with PAPER_STATE and Binance fee tracking."""
    from datetime import datetime
    import time
    import threading

    sym_raw = str(symbol or "").strip().upper()
    if not sym_raw:
        return {"ok": False, "error": "Symbol is required."}
    sym_slash = sym_raw if "/" in sym_raw else sym_raw.replace("_", "/")
    if not sym_slash.endswith("/USDT"):
        sym_slash = f"{sym_slash}/USDT"
    norm_key = sym_slash.replace("/", "_")
    sym_tf = f"{norm_key}_5m"

    dir_norm = str(direction or "LONG").strip().upper()
    if dir_norm in ("BUY", "1"):
        dir_norm = "LONG"
    elif dir_norm in ("SELL", "-1"):
        dir_norm = "SHORT"
    if dir_norm not in ("LONG", "SHORT"):
        return {"ok": False, "error": "Direction must be LONG or SHORT."}

    risk_amt = float(risk_usd if risk_usd is not None else 100.0)
    if risk_amt <= 0:
        risk_amt = 100.0

    lock = globals().get("PAPER_LOCK") or threading.RLock()
    load_fn = globals().get("load_paper_state")
    save_fn = globals().get("_save_paper_state")
    live_fn = globals().get("get_live_price")
    tick_fn = globals().get("get_live_tick")

    with lock:
        state = globals().get("PAPER_STATE")
        if not isinstance(state, dict) or "open" not in state:
            if callable(load_fn):
                load_fn()
            state = globals().get("PAPER_STATE")
        if not isinstance(state, dict):
            return {"ok": False, "error": "Paper state unavailable."}

        open_map = state.setdefault("open", {})
        for k, t in open_map.items():
            if isinstance(t, dict):
                raw_s = str(t.get("symbol") or t.get("symbol_tf") or k or "")
                base_s = raw_s.replace("_5m", "").replace("_15m", "").replace("_", "/").upper()
                if base_s == sym_slash:
                    return {"ok": False, "error": f"{sym_slash} already has an open paper trade."}

        px = float(entry_price or 0.0)
        if px <= 0 and callable(tick_fn):
            try:
                tk = tick_fn(sym_slash, max_age=120) or {}
                if tk.get("ltp"):
                    px = float(tk["ltp"])
            except Exception:
                px = 0.0
        if px <= 0 and callable(live_fn):
            try:
                px = float(live_fn(sym_slash) or 0.0)
            except Exception:
                px = 0.0
        if px <= 0:
            return {"ok": False, "error": f"Could not resolve live price for {sym_slash}."}

        min_stop_dist = px * 0.006  # 0.6% minimum stop buffer
        sl = float(stop_price or 0.0)
        if dir_norm == "LONG":
            if sl <= 0 or sl >= px:
                sl = px - min_stop_dist
            stop_dist = max(abs(px - sl), min_stop_dist)
            sl = px - stop_dist
            tp = float(target_price) if (target_price and float(target_price) > px) else (px + stop_dist * 2.0)
            side_num = 1
            side_str = "BUY"
        else:
            if sl <= 0 or sl <= px:
                sl = px + min_stop_dist
            stop_dist = max(abs(sl - px), min_stop_dist)
            sl = px + stop_dist
            tp = float(target_price) if (target_price and 0 < float(target_price) < px) else (px - stop_dist * 2.0)
            side_num = -1
            side_str = "SELL"

        qty = round(risk_amt / stop_dist, 6)
        if qty <= 0:
            return {"ok": False, "error": "Computed position size is zero."}

        now_ts = time.time()
        now_str = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S")
        entry_fee_usd = round(px * qty * float(globals().get("BINANCE_SPOT_FEE_RATE", 0.001)), 4)

        trade_rec = {
            "symbol": sym_slash,
            "symbol_tf": sym_tf,
            "side": side_str,
            "side_num": side_num,
            "direction": dir_norm,
            "entry_price": round(px, 8),
            "stop": round(sl, 8),
            "stop_loss": round(sl, 8),
            "target": round(tp, 8),
            "take_profit": round(tp, 8),
            "qty": qty,
            "quantity": qty,
            "notional": round(px * qty, 4),
            "entry_fee": entry_fee_usd,
            "confidence": "MANUAL",
            "source": "MANUAL",
            "status": "OPEN",
            "opened_ts": now_ts,
            "opened_at": now_str,
        }

        open_map[sym_tf] = trade_rec
        if callable(save_fn):
            save_fn()
        _notify_executor_entry(
            sym_slash, dir_norm, qty, price=px, stop=sl, target=tp,
            signal_horizon="5m", score=60.0, confidence=0.80,
        )

        print(f"??? MANUAL ENTRY {sym_slash} {dir_norm} @ {trade_rec['entry_price']} (SL={trade_rec['stop_loss']}, TP={trade_rec['take_profit']}, qty={qty})", flush=True)
        return {"ok": True, "trade": trade_rec}


def manual_close_paper_trade(symbol, exit_price=None, reason="MANUAL_EXIT"):
    """Manually close an open paper trade, record Binance Net P&L, and save state."""
    from datetime import datetime
    import time
    import threading

    sym_raw = str(symbol or "").strip().upper()
    if not sym_raw:
        return {"ok": False, "error": "Symbol is required."}
    target_base = sym_raw.replace("_5m", "").replace("_15m", "").replace("_", "/").upper()
    if "/" not in target_base:
        target_base = f"{target_base}/USDT"

    lock = globals().get("PAPER_LOCK") or threading.RLock()
    load_fn = globals().get("load_paper_state")
    save_fn = globals().get("_save_paper_state")
    live_fn = globals().get("get_live_price")
    tick_fn = globals().get("get_live_tick")

    with lock:
        state = globals().get("PAPER_STATE")
        if not isinstance(state, dict) or "open" not in state:
            if callable(load_fn):
                load_fn()
            state = globals().get("PAPER_STATE")
        if not isinstance(state, dict):
            return {"ok": False, "error": "Paper state unavailable."}

        open_map = state.setdefault("open", {})
        closed_list = state.setdefault("closed", [])

        match_key = None
        trade = None
        for k, t in open_map.items():
            if not isinstance(t, dict):
                continue
            raw_s = str(t.get("symbol") or t.get("symbol_tf") or k or "")
            base_s = raw_s.replace("_5m", "").replace("_15m", "").replace("_", "/").upper()
            if base_s == target_base or str(k).upper() == sym_raw:
                match_key = k
                trade = dict(t)
                break

        if trade is None or match_key is None:
            return {"ok": False, "error": f"No open trade found for {target_base}."}
        _notify_executor_exit(
            trade.get("symbol") or target_base,
            trade.get("direction") or "LONG",
            trade.get("qty") or trade.get("quantity") or 0.0,
        )

        px = float(exit_price or 0.0)
        if px <= 0 and callable(tick_fn):
            try:
                tk = tick_fn(target_base, max_age=120) or {}
                if tk.get("ltp"):
                    px = float(tk["ltp"])
            except Exception:
                px = 0.0
        if px <= 0 and callable(live_fn):
            try:
                px = float(live_fn(target_base) or 0.0)
            except Exception:
                px = 0.0
        if px <= 0:
            px = float(trade.get("entry_price") or 0.0)

        entry_px = float(trade.get("entry_price") or px)
        qty = float(trade.get("qty") if trade.get("qty") is not None else (trade.get("quantity") or 0.0))
        direction = str(trade.get("direction") or ("LONG" if float(trade.get("side", 1)) > 0 else "SHORT")).upper()

        calc_fn = globals().get("calc_actual_crypto_net_pnl")
        if callable(calc_fn):
            info = calc_fn(
                entry_price=entry_px,
                exit_price=px,
                qty=qty,
                direction=direction,
                funding_fee=float(trade.get("funding_fee") or 0.0),
                entry_fee_paid=trade.get("entry_fee"),
            )
            gross_pnl = info["gross_pnl"]
            net_pnl = info["net_pnl"]
            entry_fee = info["entry_fee"]
            exit_fee = info["exit_fee"]
            total_fees = info["total_fees"]
        else:
            side_num = 1.0 if direction == "LONG" else -1.0
            gross_pnl = round((px - entry_px) * qty * side_num, 4)
            entry_fee = round(entry_px * qty * 0.001, 4)
            exit_fee = round(px * qty * 0.001, 4)
            total_fees = round(entry_fee + exit_fee, 4)
            net_pnl = round(gross_pnl - total_fees, 4)

        now_ts = time.time()
        now_str = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S")
        trade.update({
            "status": "CLOSED",
            "exit_price": round(px, 8),
            "exit_reason": str(reason or "MANUAL_EXIT"),
            "closed_ts": now_ts,
            "closed_at": now_str,
            "gross_pnl": gross_pnl,
            "entry_fee": entry_fee,
            "exit_fee": exit_fee,
            "total_fees": total_fees,
            "realized_pnl": net_pnl,
            "net_pnl": net_pnl,
        })

        del open_map[match_key]
        closed_list.append(trade)
        if callable(save_fn):
            save_fn()

        print(f"?? MANUAL EXIT {target_base} {direction} @ {trade['exit_price']} ({trade['exit_reason']}) Gross={gross_pnl:+.2f} Net={net_pnl:+.2f}", flush=True)
        return {"ok": True, "trade": trade}


def manual_edit_paper_trade(symbol, stop_price=None, target_price=None, risk_usd=None):
    """Edit stop, target, and/or risk_usd (recomputing qty & entry_fee) on an open paper trade."""
    import threading

    if not symbol:
        return {"ok": False, "error": "Missing symbol"}

    raw_sym = str(symbol).strip().upper()
    slash_sym = raw_sym.replace("_5m", "").replace("_15m", "").replace("_", "/")
    under_sym = slash_sym.replace("/", "_")
    tf_sym = f"{under_sym}_5m"
    candidates = {raw_sym, slash_sym, under_sym, tf_sym}

    lock = globals().get("PAPER_LOCK") or threading.RLock()
    load_fn = globals().get("load_paper_state")
    save_fn = globals().get("_save_paper_state") or globals().get("save_paper_state")

    with lock:
        state = globals().get("PAPER_STATE")
        if not isinstance(state, dict) or "open" not in state:
            if callable(load_fn):
                load_fn()
            state = globals().get("PAPER_STATE")
        if not isinstance(state, dict) or not isinstance(state.get("open"), dict):
            return {"ok": False, "error": "Paper state unavailable"}

        open_map = state["open"]
        matched_key = None
        trade = None

        for k, v in open_map.items():
            if not isinstance(v, dict):
                continue
            v_sym = str(v.get("symbol") or "").strip().upper()
            v_tf = str(v.get("symbol_tf") or "").strip().upper()
            v_base = v_sym.replace("_5m", "").replace("_15m", "").replace("_", "/")
            if str(k).upper() in candidates or v_sym in candidates or v_tf in candidates or v_base == slash_sym:
                matched_key = k
                trade = v
                break

        if not trade:
            return {"ok": False, "error": f"Open trade not found for {symbol}"}

        entry = float(trade.get("entry_price") or 0.0)
        cur_stop = float(trade.get("stop") if trade.get("stop") is not None else (trade.get("stop_loss") or 0.0))
        cur_target = float(trade.get("target") if trade.get("target") is not None else (trade.get("take_profit") or 0.0))

        new_stop = cur_stop
        if stop_price is not None:
            try:
                sp = float(stop_price)
                if sp > 0:
                    new_stop = sp
            except (TypeError, ValueError):
                return {"ok": False, "error": "Invalid stop_price"}

        new_target = cur_target
        if target_price is not None:
            try:
                tp = float(target_price)
                if tp > 0:
                    new_target = tp
            except (TypeError, ValueError):
                return {"ok": False, "error": "Invalid target_price"}

        trade["stop"] = new_stop
        trade["target"] = new_target
        if "stop_loss" in trade:
            trade["stop_loss"] = new_stop
        if "take_profit" in trade:
            trade["take_profit"] = new_target

        if risk_usd is not None:
            try:
                rsk = float(risk_usd)
                if rsk > 0 and entry > 0:
                    stop_dist = abs(entry - new_stop)
                    new_qty = round(rsk / stop_dist, 6) if stop_dist > 0 else round(rsk / entry, 6)
                    if new_qty > 0:
                        trade["qty"] = new_qty
                        if "quantity" in trade:
                            trade["quantity"] = new_qty
                        fee_rate = float(globals().get("BINANCE_SPOT_FEE_RATE", 0.001))
                        trade["entry_fee"] = round(entry * new_qty * fee_rate, 4)
            except (TypeError, ValueError):
                return {"ok": False, "error": "Invalid risk_usd"}

        open_map[matched_key] = trade
        if callable(save_fn):
            save_fn()

        return {"ok": True, "key": matched_key, "trade": trade}
def get_paper_trading_summary():
    with PAPER_LOCK:
        if not isinstance(PAPER_STATE, dict) or "open" not in PAPER_STATE:
            load_paper_state()
        closed = list(PAPER_STATE.get("closed") or [])
        open_map = PAPER_STATE.get("open") if isinstance(PAPER_STATE.get("open"), dict) else {}
        open_trades = []
        unreal = 0.0
        for key, t in open_map.items():
            if not isinstance(t, dict):
                continue
            sym_clean = str(t.get("symbol") or str(key).replace("_5m", "").replace("_15m", "").replace("_", "/"))
            direction = str(t.get("direction") or ("LONG" if float(t.get("side", 1)) > 0 else "SHORT")).upper()
            side_num = 1.0 if direction == "LONG" else -1.0
            entry = float(t.get("entry_price") or 0.0)
            qty = float(t.get("qty") if t.get("qty") is not None else (t.get("quantity") or 0.0))
            notional = float(t.get("notional") or (entry * qty) or 100.0)
            price = entry
            try:
                tick = get_live_tick(sym_clean, max_age=120) or {}
                if tick.get("ltp"):
                    price = float(tick["ltp"])
                elif "get_live_price" in globals():
                    lp = get_live_price(sym_clean)
                    if lp:
                        price = float(lp)
            except Exception:
                price = entry
            open_calc = calc_actual_crypto_net_pnl(
                entry_price=entry,
                exit_price=price,
                qty=qty,
                direction=direction,
                funding_fee=float(t.get("funding_fee") or 0.0),
                entry_fee_paid=t.get("entry_fee"),
            )
            pnl = open_calc["net_pnl"]
            gross_open_pnl = float(open_calc["gross_pnl"]) if "open_calc" in locals() else ((price - entry) * qty * side_num)
            unreal += pnl
            open_trades.append({
                "symbol": sym_clean,
                "symbol_tf": t.get("symbol_tf") or key,
                "direction": direction,
                "entry_price": entry,
                "current_price": price,
                "stop": float(t.get("stop") if t.get("stop") is not None else (t.get("stop_loss") or 0.0)),
                "target": float(t.get("target") if t.get("target") is not None else (t.get("take_profit") or 0.0)),
                "confidence": t.get("confidence", "--"),
                "risk_scale": t.get("risk_scale", 1),
                "qty": round(float(t.get("qty") if t.get("qty") is not None else (t.get("quantity") or 0.0)), 6),
                "gross_pnl": round(gross_open_pnl, 2),
                "net_pnl": round(float(pnl), 2),
                "unrealised_pnl": round(float(pnl), 2),
                "unrealised_pct": float((pnl / notional * 100.0) if notional else 0.0),
                "held_minutes": round((time.time() - float(t.get("opened_ts") or time.time())) / 60.0, 1),
            })
        recent_closed = []
        realised_total = 0.0
        wins = 0
        r_list = []
        for c in reversed(closed):
            if not isinstance(c, dict):
                continue
            c_sym = str(c.get("symbol") or str(c.get("symbol_tf") or "").replace("_5m", "").replace("_15m", "").replace("_", "/"))
            c_dir = str(c.get("direction") or ("LONG" if float(c.get("side", 1)) > 0 else "SHORT")).upper()
            c_side = 1.0 if c_dir == "LONG" else -1.0
            c_entry = float(c.get("entry_price") or 0.0)
            c_exit = float(c.get("exit_price") or c_entry)
            c_qty = float(c.get("qty") if c.get("qty") is not None else (c.get("quantity") or 0.0))
            c_stop = float(c.get("stop") if c.get("stop") is not None else (c.get("stop_loss") or 0.0))

            if c.get("total_fees") is not None and c.get("realized_pnl") is not None:
                c_pnl = float(c["realized_pnl"])
            elif c.get("net_pnl") is not None and c.get("total_fees") is not None:
                c_pnl = float(c["net_pnl"])
            else:
                c_pnl = calc_actual_crypto_net_pnl(
                    entry_price=c_entry,
                    exit_price=c_exit,
                    qty=c_qty,
                    direction=c_dir,
                    funding_fee=float(c.get("funding_fee") or 0.0),
                    entry_fee_paid=c.get("entry_fee"),
                )["net_pnl"]

            risk_amt = abs(c_entry - c_stop) * c_qty if (c_stop > 0 and c_qty > 0) else 100.0
            c_r = float(c["r_multiple"]) if c.get("r_multiple") is not None else (c_pnl / risk_amt if risk_amt else 0.0)

            realised_total += c_pnl
            if c_pnl > 0:
                wins += 1
            r_list.append(c_r)

            if c.get("gross_pnl") is not None:
                c_gross = float(c["gross_pnl"])
            else:
                c_gross = (c_exit - c_entry) * c_qty * c_side

            recent_closed.append({
                "symbol": c_sym,
                "direction": c_dir,
                "entry_price": c_entry,
                "exit_price": c_exit,
                "exit_reason": str(c.get("exit_reason") or "EXIT"),
                "gross_pnl": round(c_gross, 2),
                "net_pnl": round(c_pnl, 2),
                "realized_pnl": round(c_pnl, 2),
                "r_multiple": round(c_r, 2),
                "closed_at": c.get("closed_at") or "",
            })

        recent_closed = []
        realised_total = 0.0
        win_pnls = []
        loss_pnls = []
        r_list = []
        for c in reversed(closed):
            if not isinstance(c, dict):
                continue
            c_sym = str(c.get("symbol") or str(c.get("symbol_tf") or "").replace("_5m", "").replace("_15m", "").replace("_", "/"))
            c_dir = str(c.get("direction") or ("LONG" if float(c.get("side", 1)) > 0 else "SHORT")).upper()
            c_side = 1.0 if c_dir == "LONG" else -1.0
            c_entry = float(c.get("entry_price") or 0.0)
            c_exit = float(c.get("exit_price") or c_entry)
            c_qty = float(c.get("qty") if c.get("qty") is not None else (c.get("quantity") or 0.0))
            c_stop = float(c.get("stop") if c.get("stop") is not None else (c.get("stop_loss") or 0.0))

            if c.get("realized_pnl") is not None:
                c_pnl = float(c["realized_pnl"])
            elif c.get("net_pnl") is not None:
                c_pnl = float(c["net_pnl"])
            elif c.get("pnl") is not None:
                c_pnl = float(c["pnl"])
            else:
                c_pnl = (c_exit - c_entry) * c_qty * c_side

            risk_amt = abs(c_entry - c_stop) * c_qty if (c_stop > 0 and c_qty > 0) else 100.0
            c_r = float(c["r_multiple"]) if c.get("r_multiple") is not None else (c_pnl / risk_amt if risk_amt else 0.0)

            realised_total += c_pnl
            if c_pnl > 0:
                win_pnls.append(c_pnl)
            elif c_pnl < 0:
                loss_pnls.append(abs(c_pnl))
            r_list.append(c_r)

            recent_closed.append({
                "symbol": c_sym,
                "direction": c_dir,
                "entry_price": c_entry,
                "exit_price": c_exit,
                "exit_reason": str(c.get("exit_reason") or "EXIT"),
                "net_pnl": round(c_pnl, 2),
                "realized_pnl": round(c_pnl, 2),
                "r_multiple": round(c_r, 2),
                "closed_at": c.get("closed_at") or "",
            })

        start_cap = float(PAPER_STATE.get("starting_capital") or globals().get("STARTING_CAPITAL") or 10000.0)
        equity = start_cap + realised_total + unreal
        ret_pct = ((equity - start_cap) / start_cap * 100.0) if start_cap else 0.0
        n_closed = len(recent_closed)
        win_rate = round((len(win_pnls) / n_closed) * 100.0, 1) if n_closed else None
        profit_factor = round(sum(win_pnls) / sum(loss_pnls), 2) if loss_pnls else None
        avg_r = round(sum(r_list) / len(r_list), 2) if r_list else None

        return {
            "equity": round(equity, 2),
            "return_pct": round(ret_pct, 2),
            "realised_pnl": round(realised_total, 2),
            "unrealised_pnl": round(unreal, 2),
            "win_rate_pct": win_rate,
            "profit_factor": profit_factor,
            "avg_r_multiple": avg_r,
            "max_drawdown_pct": 0.0,
            "open_trades_count": len(open_trades),
            "closed_trades": n_closed,
            "open_trades": open_trades,
            "recent_closed": recent_closed[:25],
        }

def _sign(x):
    return 1.0 if x > 0 else -1.0 if x < 0 else 0.0


def _tf_trend_score(df, tf):
    """Directional score in [-1, 1] for one timeframe (closed candles)."""
    ind = add_indicators(df)
    last, prev = ind.iloc[-1], ind.iloc[-2]
    e9, e21, e50 = last["EMA9"], last["EMA21"], last["EMA50"]
    ema_s = 1.0 if e9 > e21 > e50 else -1.0 if e9 < e21 < e50 else 0.3 * _sign(e9 - e21)
    hist = np.nan_to_num(last["MACD_HIST"])
    macd_s = 0.6 * _sign(hist) + 0.4 * _sign(hist - np.nan_to_num(prev["MACD_HIST"]))
    rsi_v = np.nan_to_num(last["RSI14"], nan=50.0)
    rsi_s = float(np.clip((rsi_v - 50) / 25, -1, 1))
    pdi, mdi = np.nan_to_num(last["PLUS_DI"]), np.nan_to_num(last["MINUS_DI"])
    adx_v = np.nan_to_num(last["ADX14"])
    log_returns = np.log(df["Close"] / df["Close"].shift(1)).tail(50).dropna()
    entropy = None
    if len(log_returns) == 50:
        p_up = float((log_returns > 0).mean())
        p_down = 1.0 - p_up
        entropy = -sum(p * math.log(p) for p in (p_up, p_down) if p > 0) / math.log(2)
    adx_s = (pdi - mdi) / (pdi + mdi + EPS) * min(adx_v / 30.0, 1.0)
    vwap_s = 0.0 if tf == "1d" or pd.isna(last["VWAP"]) else _sign(last["Close"] - last["VWAP"])
    score = 0.30 * ema_s + 0.20 * macd_s + 0.15 * rsi_s + 0.20 * adx_s + 0.15 * vwap_s
    return float(np.clip(score, -1, 1)), {
        "rsi": round(float(rsi_v), 1), "adx": round(float(adx_v), 1),
        "atr": float(np.nan_to_num(last["ATR14"])), "entropy": entropy, "ind": ind}


if "REGIME_FILTER_ENABLED" not in globals():
    REGIME_FILTER_ENABLED = _env_bool("REGIME_FILTER_ENABLED", True)
if "REGIME_MAX_ENTROPY" not in globals():
    REGIME_MAX_ENTROPY = _env_float("REGIME_MAX_ENTROPY", 0.96)
if "FUNDING_GATE" not in globals():
    FUNDING_GATE = _env_bool("FUNDING_GATE", True)
if "FUNDING_EXTREME_PCT" not in globals():
    FUNDING_EXTREME_PCT = _env_float("FUNDING_EXTREME_PCT", 0.05)


def compute_symbol_trend_score(symbol):
    """
    Composite trend score (ranking) + meta-labelling gate (trade decision).

    A pick is `tradeable` only when ALL of these hold:
      model_ready       triple-barrier bundle exists for SCAN_TRADE_HORIZON
      model_edge        that bundle showed out-of-sample edge (if required)
      confidence        P(side | barrier hit) >= META_MIN_CONFIDENCE (65%)
      adx_15m           15m ADX >= META_MIN_ADX (22): confirmed trend, no chop
      news_confirms     |sentiment| > META_MIN_ABS_SENTIMENT and same sign
      bias_agrees       classifier side == composite trend side, |score| >= min
      confluence        >= SCAN_MIN_CONFLUENCE timeframes agree
      rsi / spread      not stretched, spread acceptable
      funding_ok        no crowded-positioning against the trade (optional)
    """
    symbol = normalize_symbol(symbol)
    tf_scores, tf_info = {}, {}
    for tf in TF_WEIGHTS:
        candles = get_candles(symbol, tf, 300)
        df = closed_only(candles, tf)
        if df is None or len(df) < 60:
            continue
        tf_scores[tf], tf_info[tf] = _tf_trend_score(df, tf)
    if len(tf_scores) < 3 or "15m" not in tf_scores or "5m" not in tf_scores:
        return None

    wsum = sum(TF_WEIGHTS[t] for t in tf_scores)
    trend_s = sum(TF_WEIGHTS[t] * tf_scores[t] for t in tf_scores) / wsum

    live = get_live_price(symbol) or float(tf_info["5m"]["ind"]["Close"].iloc[-1])
    ind5 = tf_info["5m"]["ind"]
    comps, reasons = {"trend": trend_s}, []

    atr_pct5 = max(float(ind5["ATR14"].iloc[-1] / ind5["Close"].iloc[-1]), 1e-5)
    ret12 = float(ind5["Close"].iloc[-1] / ind5["Close"].iloc[-13] - 1)
    comps["momentum"] = float(math.tanh(ret12 / (3 * atr_pct5)))
    v = ind5["Volume"]
    ratio = float(v.iloc[-3:].mean() / (v.iloc[-50:].mean() + EPS))
    comps["volume"] = float(np.clip((ratio - 1) / 1.5, -0.5, 1.0)) * _sign(trend_s)

    # Use only validated higher-timeframe classifiers for execution candidates.
    tb, signal_horizon, tb_err = None, None, None
    tb_candidates, tb_errors = [], []
    for horizon, horizon_weight in EXECUTION_HORIZON_WEIGHTS.items():
        try:
            item = predict_horizon(symbol, horizon, live, train_if_missing=False)
            candidate = item.get("tb")
            if candidate:
                rank = (bool(candidate["edge_ok"]),
                        float(candidate["conditional_confidence"]) * horizon_weight)
                tb_candidates.append((rank, horizon, candidate))
        except Exception as exc:
            tb_errors.append(f"{horizon}: {exc}")
    if tb_candidates:
        _, signal_horizon, tb = max(tb_candidates, key=lambda x: x[0])
        sgn_tb = 1.0 if tb["signal"] == "LONG" else -1.0
        quality = 1.0 if tb["edge_ok"] else 0.35
        comps["model"] = float(sgn_tb * (tb["conditional_confidence"] / 100 - 0.5) * 2 * quality)
    elif tb_errors:
        tb_err = "; ".join(tb_errors)

    # ---- news sentiment (VADER) ----
    news = get_news_sentiment(symbol, allow_fetch=False)
    sentiment = news.get("sentiment") if news.get("available") else None
    if sentiment is not None:
        comps["news"] = float(np.clip(sentiment / 0.5, -1, 1))

    # ---- order-book / tick flow ----
    depth = get_depth_features(symbol, max_age=45, allow_rest=False)
    mom60 = get_tick_momentum_pct(symbol, 60)
    flow_parts = []
    if depth:
        flow_parts.append((0.6, depth["imbalance_top10"]))
    if mom60 is not None:
        flow_parts.append((0.4, math.tanh(mom60 / 0.15)))
    if flow_parts:
        comps["flow"] = sum(w * s_ for w, s_ in flow_parts) / sum(w for w, _ in flow_parts)

    # ---- derivatives (funding / open interest) ----
    deriv = get_derivatives_snapshot(symbol)
    funding = deriv.get("funding_rate_pct")
    funding_flag = deriv.get("funding_flag", "UNKNOWN")

    wt = sum(SCANNER_WEIGHTS[k] for k in comps)
    score = float(100.0 * sum(SCANNER_WEIGHTS[k] * comps[k] for k in comps) / wt)
    direction = "LONG" if score >= SCAN_MIN_SCORE * 0.5 else \
        "SHORT" if score <= -SCAN_MIN_SCORE * 0.5 else "NEUTRAL"
    sgn = _sign(score)
    confluence = sum(1 for s_ in tf_scores.values() if _sign(s_) == sgn and abs(s_) >= 0.25)

    i15 = tf_info["15m"]
    rsi15, spread = i15["rsi"], (depth["spread_pct"] if depth else None)
    entropy15 = i15.get("entropy")
    signal = tb["signal"] if tb else None
    news_ok = (
        sentiment is not None and abs(sentiment) > META_MIN_ABS_SENTIMENT
        and signal is not None and _sign(sentiment) == (1.0 if signal == "LONG" else -1.0)
    ) or (sentiment is None and not META_REQUIRE_NEWS)
    crowded = (signal == "LONG" and funding_flag == "OVERLEVERAGED_LONGS") or \
              (signal == "SHORT" and funding_flag == "EXTREME_NEGATIVE")
    checks = {
        "model_ready": tb is not None,
        "model_edge": bool(tb and (tb["edge_ok"] or not META_REQUIRE_MODEL_EDGE)),
        "prediction_regime": bool(tb and (tb["trade_allowed"] or not REGIME_FILTER_ENABLED)),
        "confidence": bool(tb and tb["conditional_confidence"] / 100
                            >= execution_min_confidence(signal_horizon)),
        "adx_15m": bool(i15["adx"] >= META_MIN_ADX),
        "entropy_ok": bool(not REGIME_FILTER_ENABLED or entropy15 is None
                            or entropy15 <= REGIME_MAX_ENTROPY),
        "news_confirms": bool(news_ok),
        "bias_agrees": bool(signal is not None and direction == signal
                            and abs(score) >= execution_min_score(signal_horizon or "4h")),
        "horizon_confirmation": bool(
            signal is not None and signal_horizon in tf_scores
            and _sign(tf_scores[signal_horizon]) == (1 if signal == "LONG" else -1)
            and abs(tf_scores[signal_horizon]) >= 0.25),
        "confluence": bool(confluence >= SCAN_MIN_CONFLUENCE),
        "rsi_not_stretched": bool(not ((direction == "LONG" and rsi15 > 78) or
                                       (direction == "SHORT" and rsi15 < 22))),
        "spread_ok": bool(spread is None or spread <= SCAN_MAX_SPREAD_PCT),
        "funding_ok": bool(not (FUNDING_GATE and crowded)),
    }
    checks["score_threshold"] = bool(abs(score) >= execution_min_score(signal_horizon or "4h"))
    tradeable = all(checks.values())

    # Both long and short orders use the same minimum reward-to-risk geometry.
    stop = target = rr = None
    hcfg = HORIZONS[signal_horizon or "4h"]
    max_hold = hcfg["vb"] * TF_SECONDS[hcfg["tf"]]     # vertical barrier = time stop
    if tb:
        atr_v = float(tb["atr"])
        floor = TB_STOP_FLOOR_PCT * live             # ATR floor avoids noise-tight stops
        barrier_tp = HORIZONS[signal_horizon]["tp_atr"]
        barrier_sl = HORIZONS[signal_horizon]["sl_atr"]
        stop_d = max(barrier_sl * atr_v, floor)
        tp_d = max(barrier_tp * atr_v, hcfg["min_rr"] * stop_d)
        if signal == "LONG":
            stop, target = live - stop_d, live + tp_d
        else:
            stop, target = live + stop_d, live - tp_d
        rr = round(tp_d / stop_d, 2)

    for tf, s_ in tf_scores.items():
        reasons.append(f"{tf} trend {s_:+.2f}")
    reasons.append(f"confluence {confluence}/{len(tf_scores)}")
    if tb:
        reasons.append(f"TB {signal} conf {tb['conditional_confidence']}% "
                       f"(TP {tb['p_tp_first']:.2f} / SL {tb['p_sl_first']:.2f})")
    elif tb_err:
        reasons.append(f"model: {tb_err}")
    if sentiment is not None:
        reasons.append(f"news {sentiment:+.2f} ({news.get('volume')} articles)")
    if funding is not None:
        reasons.append(f"funding {funding:+.4f}% {funding_flag}")
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        reasons.append("blocked by: " + ", ".join(failed))
    tick = get_live_tick(symbol) or {}
    return {
        "symbol": symbol, "direction": direction, "signal": signal, "score": round(score, 2),
        "confidence": None if not tb else tb["conditional_confidence"],
        "tb": tb, "confluence": int(confluence), "tf_count": len(tf_scores),
        "tradeable": bool(tradeable), "checks": checks, "failed_checks": failed,
        "price": round_price(live), "entry": live, "stop": stop, "target": target,
        "signal_horizon": signal_horizon,
        "risk_reward": rr, "max_hold_seconds": max_hold,
        "components": {k: round(v_, 3) for k, v_ in comps.items()},
        "timeframes": {t: round(s_, 3) for t, s_ in tf_scores.items()},
        "rsi_15m": rsi15, "adx_15m": i15["adx"], "volume_ratio": round(ratio, 2),
        "return_entropy_15m": None if entropy15 is None else round(entropy15, 4),
        "market_regime": ("unknown" if entropy15 is None else
                          "high_noise" if entropy15 > REGIME_MAX_ENTROPY else "lower_noise"),
        "news_sentiment": sentiment, "news_volume": news.get("volume"),
        "news_label": news.get("label"), "news_scope": news.get("scope"),
        "funding_rate_pct": funding, "funding_flag": funding_flag,
        "oi_change_24h_pct": deriv.get("oi_change_24h_pct"),
        "oi_price_regime": deriv.get("oi_price_regime"),
        "change_pct_24h": tick.get("change_pct_24h"),
        "reasons": reasons, "scanned_at": iso(time.time()),
    }



def _build_5m_15m_map_from_store(symbols):
    """Build flat {f"{norm_key}_{tf}": df} map matching run_trend_scanner()."""
    import pandas as pd

    out = {}
    syms = [normalize_symbol(s) for s in (symbols or []) if s]
    syms = list(dict.fromkeys(syms))
    store = globals().get("CANDLE_STORE") or {}
    fetch_fn = globals().get("get_candles")

    for sym in syms:
        norm_key = str(sym).replace("/", "_").upper()
        for tf in ("5m", "15m"):
            df = store.get((sym, tf))
            if df is None:
                df = store.get((norm_key, tf))
            if (df is None or (hasattr(df, "__len__") and len(df) < 120)) and callable(fetch_fn):
                try:
                    res = fetch_fn(sym, tf, 200)
                    if isinstance(res, dict) and "candles" in res:
                        res = res["candles"]
                    if isinstance(res, list) and res and isinstance(res[0], dict):
                        df = pd.DataFrame(res)
                    elif isinstance(res, list) and res and isinstance(res[0], (list, tuple)):
                        df = pd.DataFrame(res, columns=["ts", "open", "high", "low", "close", "volume"][:len(res[0])])
                    else:
                        df = res
                except Exception:
                    df = None
            if df is not None and isinstance(df, pd.DataFrame) and len(df) > 0:
                cols = {str(c).lower(): c for c in df.columns}
                renamed = df.rename(columns={
                    cols.get("open", "open"): "open",
                    cols.get("high", "high"): "high",
                    cols.get("low", "low"): "low",
                    cols.get("close", "close"): "close",
                    cols.get("volume", "volume"): "volume",
                })
                if all(k in renamed.columns for k in ("open", "high", "low", "close")):
                    out[f"{norm_key}_{tf}"] = renamed

    return out


def _norm_side(val):
    s = str(val or "").strip().upper()
    if s in ("LONG", "BUY", "BULL", "BULLISH", "1", "+1"):
        return "LONG"
    if s in ("SHORT", "SELL", "BEAR", "BEARISH", "-1"):
        return "SHORT"
    return ""


def _passes_mtf_and_svmkr_mapo(row, direction):
    """Verify 5m/15m alignment and SVMKR/MAPO indicator agreement when present on candidate."""
    # 1. Check 5m & 15m alignment if timeframe fields exist
    tf5 = _norm_side(
        row.get("tf_5m") or row.get("5m") or row.get("dir_5m") or row.get("trend_5m")
    )
    tf15 = _norm_side(
        row.get("tf_15m") or row.get("15m") or row.get("dir_15m") or row.get("trend_15m")
    )
    if tf5 and tf5 != direction:
        return False
    if tf15 and tf15 != direction:
        return False
    if tf5 and tf15 and tf5 != tf15:
        return False

    for flag_key in ("mtf_aligned", "aligned_5m_15m", "tf_aligned"):
        if flag_key in row and row.get(flag_key) is False:
            return False

    # 2. Check SVMKR & MAPO alignment if indicator fields exist
    for ind_key in ("svmkr", "svmkr_signal", "svmkr_dir", "mapo", "mapo_signal", "mapo_dir"):
        val = row.get(ind_key)
        if isinstance(val, dict):
            side = _norm_side(val.get("direction") or val.get("signal") or val.get("side"))
            if side and side != direction:
                return False
        elif val is not None and val != "":
            side = _norm_side(val)
            if side and side != direction:
                return False

    return True


def auto_trade_from_scan(results):
    """Execute paper trades from scanner candidates with 5m/15m, SVMKR/MAPO, risk, and cooldown guards."""
    from datetime import datetime
    import time
    import threading

    MAX_OPEN_TRADES = int(globals().get("MAX_OPEN_TRADES", 6))
    MAX_SAME_SIDE_TRADES = int(globals().get("MAX_SAME_SIDE_TRADES", 3))
    TRADE_COOLDOWN_SECONDS = int(globals().get("TRADE_COOLDOWN_SECONDS", 1800))
    MIN_SCAN_CONFIDENCE = float(globals().get("MIN_SCAN_CONFIDENCE", 60.0))

    candidates = []
    if isinstance(results, dict):
        for side in ("top_long", "top_short"):
            for r in (results.get(side) or []):
                if isinstance(r, dict):
                    item = dict(r)
                    if not item.get("direction") and not item.get("signal"):
                        item["direction"] = "LONG" if side == "top_long" else "SHORT"
                    candidates.append(item)
    elif isinstance(results, list):
        for r in results:
            if isinstance(r, dict):
                candidates.append(dict(r))

    if not candidates:
        return []

    lock = globals().get("PAPER_LOCK") or threading.RLock()
    load_fn = globals().get("load_paper_state")
    save_fn = globals().get("_save_paper_state")
    placed = []

    with lock:
        state = globals().get("PAPER_STATE")
        if not isinstance(state, dict) or "open" not in state:
            if callable(load_fn):
                load_fn()
            state = globals().get("PAPER_STATE")
        if not isinstance(state, dict):
            return []

        open_map = state.setdefault("open", {})
        closed_list = state.setdefault("closed", [])

        open_base_syms = set()
        side_counts = {"LONG": 0, "SHORT": 0}
        for k, t in open_map.items():
            if isinstance(t, dict):
                raw_s = str(t.get("symbol") or t.get("symbol_tf") or k or "")
                base_s = raw_s.replace("_5m", "").replace("_15m", "").replace("_", "/").upper()
                if base_s:
                    open_base_syms.add(base_s)
                d = _norm_side(t.get("direction") or t.get("side"))
                if d in side_counts:
                    side_counts[d] += 1

        now_ts = time.time()
        now_str = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S")

        recent_closed_ts = {}
        for ct in closed_list:
            if isinstance(ct, dict):
                csym = str(ct.get("symbol") or ct.get("symbol_tf") or "").replace("_5m", "").replace("_15m", "").replace("_", "/").upper()
                cts = ct.get("closed_ts") or ct.get("exit_ts")
                if not cts:
                    for fld in ("closed_at", "exit_time", "timestamp"):
                        val = ct.get(fld)
                        if isinstance(val, (int, float)):
                            cts = float(val)
                            break
                        if isinstance(val, str) and val.strip():
                            try:
                                cts = datetime.strptime(val.strip()[:19], "%Y-%m-%d %H:%M:%S").timestamp()
                                break
                            except Exception:
                                pass
                if csym and isinstance(cts, (int, float)):
                    recent_closed_ts[csym] = max(recent_closed_ts.get(csym, 0.0), float(cts))

        for row in candidates:
            if len(open_map) >= MAX_OPEN_TRADES:
                break

            sym_raw = str(row.get("symbol") or "").strip().upper()
            if not sym_raw:
                continue
            sym_slash = sym_raw if "/" in sym_raw else sym_raw.replace("_", "/")
            if sym_slash in open_base_syms:
                continue

            last_c = recent_closed_ts.get(sym_slash)
            if last_c is not None and (now_ts - last_c) < TRADE_COOLDOWN_SECONDS:
                continue

            direction = _norm_side(row.get("direction") or row.get("signal"))
            if direction not in ("LONG", "SHORT"):
                continue
            if side_counts.get(direction, 0) >= MAX_SAME_SIDE_TRADES:
                continue

            if "edge_ok" in row and row.get("edge_ok") is False:
                continue

            if not _passes_mtf_and_svmkr_mapo(row, direction):
                continue

            conf_val = row.get("confidence", row.get("conf", row.get("prob")))
            if conf_val is not None:
                try:
                    c_float = float(conf_val)
                    if 0.0 <= c_float <= 1.0:
                        c_float = c_float * 100.0
                    if c_float < MIN_SCAN_CONFIDENCE:
                        continue
                except Exception:
                    pass

            norm_key = sym_slash.replace("/", "_")
            sym_tf = f"{norm_key}_5m"
            entry_price = float(row.get("entry_price") or row.get("price") or row.get("last_price") or 0.0)
            if entry_price <= 0:
                live_fn = globals().get("get_live_price")
                if callable(live_fn):
                    try:
                        entry_price = float(live_fn(sym_slash) or 0.0)
                    except Exception:
                        entry_price = 0.0
            if entry_price <= 0:
                continue

            stop_price = row.get("stop") if row.get("stop") is not None else row.get("stop_loss")
            target_price = row.get("target") if row.get("target") is not None else row.get("take_profit")
            if stop_price is None or target_price is None:
                bps = 0.008
                if direction == "LONG":
                    stop_price = round(entry_price * (1.0 - bps), 8)
                    target_price = round(entry_price * (1.0 + bps * 1.5), 8)
                else:
                    stop_price = round(entry_price * (1.0 + bps), 8)
                    target_price = round(entry_price * (1.0 - bps * 1.5), 8)

            risk_usd = float(globals().get("PAPER_RISK_PER_TRADE", 100.0))
            stop_dist = abs(entry_price - float(stop_price))
            qty = round(risk_usd / stop_dist, 6) if stop_dist > 0 else round(risk_usd / entry_price, 6)
            if qty <= 0:
                continue

            fee_rate = float(globals().get("BINANCE_SPOT_FEE_RATE", 0.001))
            entry_fee = round(entry_price * qty * fee_rate, 4)

            trade_rec = {
                "symbol": sym_slash,
                "symbol_tf": sym_tf,
                "direction": direction,
                "qty": qty,
                "entry_price": entry_price,
                "current_price": entry_price,
                "stop": float(stop_price),
                "target": float(target_price),
                "confidence": round(float(conf_val), 2) if conf_val is not None else 60.0,
                "entry_fee": entry_fee,
                "opened_at": now_str,
                "opened_ts": now_ts,
                "source": "SCANNER_5M_15M_SVMKR_MAPO",
            }
            open_map[norm_key] = trade_rec
            open_base_syms.add(sym_slash)
            side_counts[direction] = side_counts.get(direction, 0) + 1
            placed.append(trade_rec)

        if placed and callable(save_fn):
            save_fn()

    return placed
def run_trend_scanner(symbols=None, auto_trade=True):
    """Fast 5m + 15m scanner using SVMKR_UT_HMA_ORB + LuxAlgo MAPO without slow model training."""
    from svmkr_mapo_indicators import (
        SignalConfig as _ScanCfg,
        fast_scanner_5m_15m as _scan_5m_15m,
        paper_trade_entry_gate as _entry_gate_5m_15m,
    )

    started = time.time()
    raw_syms = symbols if symbols is not None else globals().get("TRACKED_SYMBOLS") or []
    scan_syms = [normalize_symbol(s) for s in raw_syms][:20]
    results, errors = [], {}

    store = globals().get("CANDLE_STORE") or {}
    fetch_fn = globals().get("get_candles")
    market_5m_15m = {}

    for sym in scan_syms:
        norm_key = str(sym).replace("/", "_").upper()
        for tf in ("5m", "15m"):
            df = store.get((sym, tf))
            if df is None:
                df = store.get((norm_key, tf))
            if (df is None or len(df) < 120) and callable(fetch_fn):
                try:
                    df = fetch_fn(sym, tf, 200)
                except Exception as exc:
                    errors[f"{sym}_{tf}"] = f"{type(exc).__name__}: {exc}"
                    df = None
            if df is not None and len(df) > 0:
                cols = {c.lower(): c for c in df.columns}
                market_5m_15m[f"{norm_key}_{tf}"] = df.rename(columns={
                    cols.get("open", "Open"): "open",
                    cols.get("high", "High"): "high",
                    cols.get("low", "Low"): "low",
                    cols.get("close", "Close"): "close",
                    cols.get("volume", "Volume"): "volume",
                })

    cfg = globals().get("_BRIDGE_CFG") or _ScanCfg()
    scan_df = _scan_5m_15m(market_5m_15m, cfg=cfg) if market_5m_15m else None

    if scan_df is not None and not scan_df.empty:
        for row in scan_df.to_dict(orient="records"):
            raw_sym = str(row.get("symbol") or row.get("symbol_tf") or "")
            cleaned = raw_sym
            for suffix in ("_5m_5m", "_15m_15m", "_5m", "_15m"):
                if cleaned.endswith(suffix):
                    cleaned = cleaned[: -len(suffix)]
            base_slash = cleaned.replace("_", "/").upper()

            raw_dir = str(row.get("direction") or "").upper()
            if raw_dir not in ("LONG", "SHORT"):
                if bool(row.get("long_signal")):
                    raw_dir = "LONG"
                elif bool(row.get("short_signal")):
                    raw_dir = "SHORT"
                else:
                    raw_dir = "FLAT"

            sig_active = raw_dir in ("LONG", "SHORT") and (
                bool(row.get("long_signal")) if raw_dir == "LONG" else bool(row.get("short_signal"))
            )
            raw_score = float(row.get("signal_score") if row.get("signal_score") is not None else (row.get("score_5m") or 0.0))
            signed_score = raw_score if raw_dir == "LONG" else (-raw_score if raw_dir == "SHORT" else 0.0)
            conf_pct = round(min(99.9, max(0.0, abs(raw_score))), 1)

            preview = _entry_gate_5m_15m(row, risk_usd=100.0, rr_ratio=2.0) if sig_active else None
            live_px = 0.0
            try:
                if "get_live_price" in globals():
                    live_px = float(get_live_price(base_slash) or 0.0)
            except Exception:
                live_px = 0.0

            entry_px = float(live_px or row.get("entry_price") or (preview or {}).get("entry_price") or row.get("close") or 0.0)
            stop_px = float(row.get("stop_loss") or (preview or {}).get("stop_loss") or 0.0)
            target_px = float(row.get("take_profit") or (preview or {}).get("take_profit") or 0.0)

            results.append({
                "symbol": base_slash,
                "signal": raw_dir if sig_active else "FLAT",
                "direction": raw_dir,
                "score": round(signed_score, 2),
                "score_5m": signed_score,
                "score_15m": 0.0,
                "mapo_5m": float(row.get("mapo_breadth") or 0.0),
                "confidence": conf_pct,
                "tradeable": sig_active,
                "failed_checks": [] if sig_active else ["no_active_signal"],
                "price": entry_px,
                "entry_price": entry_px,
                "stop": stop_px,
                "target": target_px,
                "news_sentiment": None,
                "news_volume": 0,
            })

    def rank(r):
        return (r["tradeable"], abs(r["score"]))

    longs = sorted([r for r in results if r["score"] > 0], key=rank, reverse=True)[:5]
    shorts = sorted([r for r in results if r["score"] < 0], key=rank, reverse=True)[:5]

    lock = globals().get("TREND_SCAN_LOCK") or threading.RLock()
    with lock:
        globals().setdefault('TREND_SCAN_RESULTS', {'updated_at': None, 'results': [], 'top_long': [], 'top_short': [], 'errors': {}, 'scan_seconds': 0.0}).update(
            updated_at=iso(time.time()),
            results=sorted(results, key=rank, reverse=True),
            top_long=longs,
            top_short=shorts,
            errors=errors,
            scan_seconds=round(time.time() - started, 1),
        )

    if auto_trade:
        try:
            auto_trade_from_scan(results)
        except Exception as exc:
            print(f"?? auto trade error: {exc}", flush=True)

    return TREND_SCAN_RESULTS

# =====================================================================
# BACKGROUND WORKERS
# =====================================================================

WORKERS_STARTED = False


def _scanner_worker():
    FEED_STOP.wait(15)  # let the live feed connect first
    while not FEED_STOP.is_set():
        try:
            check_paper_trade_exits()
            run_trend_scanner()
            print(f"🔎 TREND SCAN DONE ({TREND_SCAN_RESULTS['scan_seconds']}s) "
                  f"long={[p['symbol'] for p in TREND_SCAN_RESULTS['top_long'][:3]]} "
                  f"short={[p['symbol'] for p in TREND_SCAN_RESULTS['top_short'][:3]]}", flush=True)
        except Exception:
            traceback.print_exc()
        FEED_STOP.wait(AUTO_TREND_SCAN_SECONDS)



def check_paper_trade_exits():
    from pathlib import Path

    """Check all OPEN paper trades in paper_trades.json against live prices and close on SL/TP."""
    pt_path = Path("paper_trades.json")
    if not pt_path.exists():
        return []

    lock = globals().get("PAPER_LOCK") or threading.RLock()
    closed_now = []
    with lock:
        try:
            raw = json.loads(pt_path.read_text(encoding="utf-8"))
        except Exception:
            return []

        is_list = isinstance(raw, list)
        if is_list:
            records = raw
        elif isinstance(raw, dict):
            # Normalize dict structure if stored under open/closed keys
            open_dict = raw.get("open") if isinstance(raw.get("open"), dict) else {}
            closed_list = raw.get("closed") if isinstance(raw.get("closed"), list) else []
            records = list(open_dict.values()) + closed_list
        else:
            return []

        modified = False
        now_ts = time.time()
        now_str = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S")
        live_fn = globals().get("get_live_price")

        for t in records:
            if not isinstance(t, dict):
                continue
            if str(t.get("status", "OPEN")).upper() != "OPEN":
                continue

            sym_raw = str(t.get("symbol") or t.get("symbol_tf") or "")
            sym_slash = sym_raw.replace("_5m", "").replace("_15m", "").replace("_", "/")
            if not sym_slash or not callable(live_fn):
                continue

            try:
                live_px = float(live_fn(sym_slash) or 0.0)
            except Exception:
                live_px = 0.0

            if live_px <= 0:
                continue

            direction = str(t.get("direction") or ("LONG" if str(t.get("side", "")).upper() == "BUY" else "SHORT")).upper()
            entry_px = float(t.get("entry_price") or 0.0)
            sl_px = float(t.get("stop_loss") or 0.0)
            tp_px = float(t.get("take_profit") or 0.0)
            qty = float(t.get("quantity") or 0.0)

            hit_reason = None
            if direction == "LONG":
                if sl_px > 0 and live_px <= sl_px:
                    hit_reason = "STOP_LOSS"
                elif tp_px > 0 and live_px >= tp_px:
                    hit_reason = "TAKE_PROFIT"
            else:
                if sl_px > 0 and live_px >= sl_px:
                    hit_reason = "STOP_LOSS"
                elif tp_px > 0 and live_px <= tp_px:
                    hit_reason = "TAKE_PROFIT"

            if hit_reason:
                sign = 1.0 if direction == "LONG" else -1.0
                pnl = round((live_px - entry_px) * qty * sign, 4) if (entry_px > 0 and qty > 0) else 0.0
                t["status"] = "CLOSED"
                pnl_info = calc_actual_crypto_net_pnl(
                    entry_price=entry_px,
                    exit_price=live_px,
                    qty=qty,
                    direction=direction,
                    funding_fee=float(t.get("funding_fee") or 0.0),
                    entry_fee_paid=t.get("entry_fee"),
                )
                pnl = pnl_info["net_pnl"]
                t["exit_price"] = round(live_px, 8)
                t["exit_reason"] = hit_reason
                t["closed_ts"] = now_ts
                t["closed_at"] = now_str
                t["gross_pnl"] = pnl_info["gross_pnl"]
                t["entry_fee"] = pnl_info["entry_fee"]
                t["exit_fee"] = pnl_info["exit_fee"]
                t["funding_fee"] = pnl_info["funding_fee"]
                t["total_fees"] = pnl_info["total_fees"]
                t["realized_pnl"] = pnl
                t["net_pnl"] = pnl
                modified = True
                closed_now.append((sym_slash, direction, hit_reason, live_px, pnl))

        if modified:
            if is_list:
                pt_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
            else:
                still_open = {}
                all_closed = []
                for idx_r, rec in enumerate(records):
                    if str(rec.get("status", "")).upper() == "OPEN":
                        key = str(rec.get("symbol_tf") or rec.get("symbol") or f"trade_{idx_r}")
                        still_open[key] = rec
                    else:
                        all_closed.append(rec)
                raw["open"] = still_open
                raw["closed"] = all_closed
                pt_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    for sym_s, d_str, r_str, px, pnl_val in closed_now:
        print(f"?? PAPER EXIT [{r_str}] {sym_s} {d_str} @ {px} | Realized P&L: {pnl_val:+.2f} USDT", flush=True)

    return closed_now


def _paper_maintenance_worker():
    """Time-stops / stops even when no new tick arrives."""
    while not FEED_STOP.is_set():
        try:
            with PAPER_LOCK:
                symbols = {t["symbol"] for t in PAPER_STATE["open"].values()}
            for sym in symbols:
                tick = get_live_tick(sym, max_age=60)
                if tick:
                    process_paper_trade_tick(sym, tick["ltp"])
        except Exception:
            pass
        FEED_STOP.wait(5)


def _news_worker():
    """Loads saved articles, back-fills history, then refreshes every NEWS_TTL_SECONDS."""
    try:
        _load_articles()
        if _get_vader() is None:
            return
        if not CRYPTOCOMPARE_KEY:
            NEWS_STATE["last_error"] = (
                "News disabled: set CRYPTOCOMPARE_API_KEY in .env, or set NEWS_ENABLED=0.")
            print("News disabled: no CRYPTOCOMPARE_API_KEY. Market data and prediction workers continue.",
                  flush=True)
            return
        try:
            news_backfill()
            NEWS_STATE["backfill_done"] = True
            print(f"📰 NEWS READY: {len(NEWS_ARTICLES)} articles scored with VADER", flush=True)
        except NewsAuthorizationError as exc:
            NEWS_STATE["auth_failed"] = True
            NEWS_STATE["last_error"] = str(exc)
            print(f"News authorization failed: {exc} News refresh paused; market data and prediction workers continue.",
                  flush=True)
        except Exception as exc:
            NEWS_STATE["last_error"] = f"backfill: {type(exc).__name__}: {exc}"
            print(f"⚠️ news backfill failed: {exc}", flush=True)
    finally:
        NEWS_READY.set()
    if NEWS_STATE.get("auth_failed"):
        return
    while not FEED_STOP.is_set():
        try:
            for sym in TRACKED_SYMBOLS:
                get_news_sentiment(sym, allow_fetch=True)
            _save_articles()
        except Exception:
            traceback.print_exc()
        FEED_STOP.wait(NEWS_TTL_SECONDS)


def _training_worker():
    """Keeps every symbol/horizon model trained and fresh."""
    NEWS_READY.wait(240)      # train with news history when it is obtainable
    FEED_STOP.wait(5)
    order = ["5m", "15m", "1h", "4h", "1d"]
    symbols = sorted(TRACKED_SYMBOLS, key=lambda s: s != CONTEXT_SYMBOL)  # BTC first
    while not FEED_STOP.is_set():
        for sym in symbols:
            for hk in order:
                if FEED_STOP.is_set():
                    return
                bundle = get_bundle(sym, hk, train_if_missing=False)
                fresh = bundle and time.time() - bundle["trained_at"] < HORIZONS[hk]["retrain_s"]
                if fresh:
                    continue
                try:
                    train_horizon_model(sym, hk)
                except Exception as exc:
                    print(f"⚠️ training {sym} {hk} failed: {exc}", flush=True)
                    traceback.print_exc()
                    FEED_STOP.wait(10)
                FEED_STOP.wait(1)
        FEED_STOP.wait(60)


def start_background_workers():
    global WORKERS_STARTED
    if WORKERS_STARTED:
        return
    WORKERS_STARTED = True
    load_paper_state()
    load_backtest_results_from_disk()
    start_live_feed()
    if NEWS_ENABLED:
        threading.Thread(target=_news_worker, name="news", daemon=True).start()
    else:
        NEWS_READY.set()
    threading.Thread(target=_paper_maintenance_worker, name="paper-maint", daemon=True).start()
    if _env_bool("AUTO_TRAIN", True):
        threading.Thread(target=_training_worker, name="model-trainer", daemon=True).start()
    if AUTO_TREND_SCANNER_ENABLED:
        threading.Thread(target=_scanner_worker, name="trend-scanner", daemon=True).start()
        print(f"🔎 AUTOMATIC TREND SCANNER: every {AUTO_TREND_SCAN_SECONDS}s "
              f"(24/7, crypto never closes)", flush=True)


# =====================================================================
# FLASK ROUTES
# =====================================================================

def _payload():
    data = request.get_json(silent=True) or {}
    for k, v in request.args.items():
        data.setdefault(k, v)
    return data


def _horizon_list(raw):
    if not raw:
        return None
    items = raw if isinstance(raw, list) else [x.strip() for x in str(raw).split(",")]
    items = [h for h in items if h in HORIZONS]
    return items or None


@app.route("/")
def index():
    return Response(HTML_TEMPLATE, mimetype="text/html")


@app.route("/health")
def health():
    return jsonify({"ok": True, "exchange": EXCHANGE_ID, "lightgbm": HAVE_LGB,
                    "websocket_lib": HAVE_WS, "feed": FEED_STATE,
                    "execution": {"mode": EXECUTOR.mode,
                                  "live_enabled": EXECUTOR.live_enabled,
                                  "market_type": EXECUTOR.market_type},
                    "news": dict(NEWS_STATE, enabled=NEWS_ENABLED and bool(CRYPTOCOMPARE_KEY),
                                 configured=bool(CRYPTOCOMPARE_KEY),
                                 cached_symbols=len(NEWS_SENTIMENT_STORE)),
                    "derivatives": dict(DERIV_STATE, enabled=DERIVATIVES_ENABLED),
                    "symbols": len(TRACKED_SYMBOLS), "models_loaded": len(MODEL_STORE)})


@app.route("/api/symbols")
def symbols_endpoint():
    return jsonify({"symbols": TRACKED_SYMBOLS, "horizons": [
        {"key": k, "label": HORIZONS[k]["label"], "timeframe": HORIZONS[k]["tf"]}
        for k in HORIZON_ORDER]})


@app.route("/predict", methods=["GET", "POST"])
def predict_endpoint():
    """Continuous multi-horizon predictions for one symbol."""
    try:
        payload = _payload()
        symbol = normalize_symbol(payload.get("symbol"))
        horizons = _horizon_list(payload.get("horizons")) or HORIZON_ORDER
        if not symbol_is_valid(symbol):
            return jsonify({"error": f"{symbol} is not listed on {EXCHANGE_ID}"}), 404
        result = predict_symbol(symbol, horizons, train_if_missing=False)
        training = 0
        for item in result["horizons"]:
            if item.get("error") == "model not trained yet":
                schedule_retrain(symbol, item["horizon"])
                item["status"] = "training"
                item["error"] = "Model is being trained on historical candles..."
                training += 1
        result = dict(result, models_training=training)
        return jsonify(result)
    except ccxt.BadSymbol:
        return jsonify({"error": f"Unknown symbol on {EXCHANGE_ID}"}), 404
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


@app.route("/api/candles")
def candles_endpoint():
    try:
        symbol = normalize_symbol(request.args.get("symbol"))
        tf = request.args.get("tf", "5m")
        if tf not in TF_SECONDS:
            return jsonify({"error": "invalid timeframe"}), 400
        limit = max(20, min(int(request.args.get("limit", 120)), 1000))
        df = get_candles(symbol, tf, limit + 60)
        ind = add_indicators(df).tail(limit)
        rows = [{"t": int(ts.timestamp() * 1000), "o": r.Open, "h": r.High, "l": r.Low,
                 "c": r.Close, "v": r.Volume, "ema21": _num(r.EMA21), "vwap": _num(r.VWAP),
                 "rsi": _num(r.RSI14, 2)} for ts, r in ind.iterrows()]
        return jsonify({"symbol": symbol, "timeframe": tf, "candles": rows})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


@app.route("/api/trend-scanner")
def trend_scanner_endpoint():
    try:
        if request.args.get("refresh") == "1":
            run_trend_scanner()
        with (globals().get('TREND_SCAN_LOCK') or threading.RLock()):
            data = dict(TREND_SCAN_RESULTS)
        data["auto_scan_seconds"] = AUTO_TREND_SCAN_SECONDS
        _hw = globals().get("EXECUTION_HORIZON_WEIGHTS") or {"5m": 0.4, "15m": 0.6}
        _min_conf_fn = globals().get("execution_min_confidence")
        _min_score_fn = globals().get("execution_min_score")
        data["thresholds"] = {
            "min_confidence_pct": {
                h: (float(_min_conf_fn(h)) * 100.0 if callable(_min_conf_fn) else 50.0)
                for h in _hw
            },
            "min_adx_15m": globals().get("META_MIN_ADX", 0),
            "regime_filter_enabled": globals().get("REGIME_FILTER_ENABLED", False),
            "max_return_entropy": globals().get("REGIME_MAX_ENTROPY", 1.0),
            "min_abs_news_sentiment": globals().get("META_MIN_ABS_SENTIMENT", 0.0),
            "min_score": {
                h: (float(_min_score_fn(h)) if callable(_min_score_fn) else 0.0)
                for h in _hw
            },
            "min_confluence": globals().get("SCAN_MIN_CONFLUENCE", 1),
            "trade_horizons": list(_hw),
            "horizon_weights": _hw,
            "funding_extreme_pct": globals().get("FUNDING_EXTREME_PCT", 0.05),
        }
        try:
            return jsonify(data)
        except Exception as ser_exc:
            print(f"?? /api/trend-scanner jsonify error: {type(ser_exc).__name__}: {ser_exc}", flush=True)
            safe_data = {
                k: (v if isinstance(v, (str, int, float, bool, list, dict, type(None))) else str(v))
                for k, v in data.items()
            }
            return jsonify(safe_data)
    except Exception as exc:
        import traceback
        print(f"?? /api/trend-scanner error: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        return jsonify({"results": [], "top_long": [], "top_short": [], "errors": {"endpoint": f"{type(exc).__name__}: {exc}"}}), 200


@app.route("/api/news")
def news_endpoint():
    """Sentiment snapshot (coin-specific, falling back to market) for one symbol."""
    symbol = normalize_symbol(request.args.get("symbol"))
    return jsonify(get_news_sentiment(symbol, allow_fetch=request.args.get("refresh") == "1"))


@app.route("/api/derivatives")
def derivatives_endpoint():
    """Funding rate, open interest trend and OI-vs-price regime for one symbol."""
    return jsonify(get_derivatives_snapshot(normalize_symbol(request.args.get("symbol"))))


@app.route("/api/paper-trading")
def paper_trading_endpoint():
    evaluate_paper_stops_and_targets()
    try:
        summary = get_paper_trading_summary()
        if not isinstance(summary, dict):
            summary = {"open_trades": [], "closed_trades": [], "summary": {}}
        summary.setdefault("open_trades", [])
        summary.setdefault("closed_trades", [])
        return jsonify(summary)
    except Exception as exc:
        return jsonify({"open_trades": [], "closed_trades": [], "warning": str(exc)}), 200


@app.route("/api/paper-trading/reset", methods=["POST"])

@app.route("/api/paper-trading/manual-open", methods=["POST"])
def paper_trading_manual_open():
    data = request.get_json(silent=True) or {}
    res = manual_open_paper_trade(
        symbol=data.get("symbol"),
        direction=data.get("direction", "LONG"),
        entry_price=data.get("entry_price"),
        stop_price=data.get("stop_price"),
        target_price=data.get("target_price"),
        risk_usd=data.get("risk_usd", 100.0),
    )
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/paper-trading/manual-close", methods=["POST"])

@app.route("/api/paper-trading/edit", methods=["POST"])
def paper_trading_edit():
    data = request.get_json(silent=True) or {}
    res = manual_edit_paper_trade(
        symbol=data.get("symbol"),
        stop_price=data.get("stop_price"),
        target_price=data.get("target_price"),
        risk_usd=data.get("risk_usd"),
    )
    return jsonify(res), (200 if res.get("ok") else 400)

def paper_trading_manual_close():
    data = request.get_json(silent=True) or {}
    res = manual_close_paper_trade(
        symbol=data.get("symbol"),
        exit_price=data.get("exit_price"),
        reason=data.get("reason", "MANUAL_EXIT"),
    )
    return jsonify(res), (200 if res.get("ok") else 400)

def paper_trading_reset():
    reset_paper_state()
    return jsonify({"ok": True})


@app.route("/api/replay/run", methods=["POST"])
def replay_run_endpoint():
    payload = _payload()
    symbol = normalize_symbol(payload.get("symbol"))
    hkey = str(payload.get("horizon") or "4h").lower()
    bars = max(50, min(_env_int("REPLAY_DEFAULT_BARS", int(payload.get("bars", 250))), 1500))
    if hkey not in HORIZON_ORDER:
        return jsonify({"error": f"Invalid horizon: {hkey}"}), 400
    if not symbol_is_valid(symbol):
        return jsonify({"error": f"{symbol} is not listed on {EXCHANGE_ID}"}), 404

    job_id = uuid.uuid4().hex[:10]
    job = {"id": job_id, "symbol": symbol, "horizon": hkey, "status": "running", "done": 0, "total": bars}
    with REPLAY_LOCK:
        REPLAY_JOBS[job_id] = job

    def worker():
        try:
            def on_prog(done, total):
                with REPLAY_LOCK:
                    job["done"] = done
                    job["total"] = total

            res = run_historical_replay(symbol, hkey=hkey, bars=bars, progress_cb=on_prog)
            with REPLAY_LOCK:
                job["done"] = bars
                job["result"] = res
                job["status"] = "finished"
        except Exception as exc:
            with REPLAY_LOCK:
                job["error"] = str(exc)
                job["status"] = "failed"

    threading.Thread(target=worker, name=f"replay-{job_id}", daemon=True).start()
    return jsonify({"job_id": job_id, "symbol": symbol, "horizon": hkey, "status": "running"})


@app.route("/api/replay/status")
def replay_status_endpoint():
    job_id = request.args.get("job")
    if job_id:
        with REPLAY_LOCK:
            job = REPLAY_JOBS.get(job_id)
            return jsonify(dict(job)) if job else (jsonify({"error": "unknown replay job"}), 404)
    symbol = normalize_symbol(request.args.get("symbol"))
    hkey = str(request.args.get("horizon") or "4h").lower()
    with REPLAY_LOCK:
        res = REPLAY_LATEST.get(f"{safe_name(symbol)}_{hkey}")
    return jsonify({"result": res})


@app.route("/live-tick", methods=["GET", "POST"])
def live_tick_endpoint():
    symbol = normalize_symbol(_payload().get("symbol"))
    tick = get_live_tick(symbol, max_age=120)
    if not tick:
        price = get_live_price(symbol)
        if price is None:
            return jsonify({"available": False, "symbol": symbol,
                            "message": "No live price yet"})
        tick = {"symbol": symbol, "ltp": price, "source": "rest", "updated_at": iso(time.time())}
    tick["momentum_60s_pct"] = get_tick_momentum_pct(symbol, 60)
    return jsonify({"available": True, "symbol": symbol, "tick": tick})


@app.route("/live-ticks/status")
def live_ticks_status():
    now = time.time()
    state = dict(FEED_STATE)
    last = state.get("last_message_at")
    state["seconds_since_last_message"] = round(now - last, 1) if last else None
    with LIVE_TICK_LOCK:
        state["symbols_with_ticks"] = len(LIVE_TICK_STORE)
    state["websocket_library"] = HAVE_WS
    return jsonify(state)


@app.route("/api/ticker")
def ticker_endpoint():
    with LIVE_TICK_LOCK:
        ticks = {s: dict(t) for s, t in LIVE_TICK_STORE.items() if s in TRACKED_SYMBOLS}
    return jsonify({"ticks": [
        {"symbol": s, "price": round_price(t["ltp"]), "change_pct_24h": t.get("change_pct_24h"),
         "age_seconds": round(time.time() - t["received_at"], 1)}
        for s, t in sorted(ticks.items())]})


@app.route("/market-depth", methods=["GET", "POST"])
def market_depth_endpoint():
    symbol = normalize_symbol(_payload().get("symbol"))
    feats = get_depth_features(symbol, max_age=5)
    with DEPTH_LOCK:
        snap = DEPTH_STORE.get(symbol)
    if not feats or not snap:
        return jsonify({"available": False, "symbol": symbol})
    return jsonify({"available": True, "symbol": symbol, "features": feats,
                    "bids": snap["bids"][:20], "asks": snap["asks"][:20]})


@app.route("/backtest/run", methods=["POST"])
def backtest_run():
    payload = _payload()
    symbol = normalize_symbol(payload.get("symbol"))
    requested = _horizon_list(payload.get("horizons"))
    horizons = [h for h in requested if h in HORIZON_ORDER] if requested else list(HORIZON_ORDER)
    if not horizons:
        return jsonify({"error": "Choose an active backtest horizon (5m, 15m, 1h, 4h, 1d)."}), 400
    if not symbol_is_valid(symbol):
        return jsonify({"error": f"{symbol} is not listed on {EXCHANGE_ID}"}), 404
    job = start_backtest_job(symbol, horizons)
    return jsonify({"job_id": job["id"], "status": job["status"], "symbol": symbol,
                    "horizons": horizons})


@app.route("/backtest/results")
def backtest_results():
    job_id = request.args.get("job")
    if job_id:
        with BACKTEST_LOCK:
            job = BACKTEST_JOBS.get(job_id)
            snap = dict(job, results=list(job["results"]), errors=dict(job["errors"])) if job else None
        return jsonify(snap) if snap else (jsonify({"error": "unknown job"}), 404)
    symbol = request.args.get("symbol")
    with BACKTEST_LOCK:
        out = {k: list(v) for k, v in BACKTEST_RESULTS.items()
               if not symbol or k.startswith(safe_name(symbol) + "_")}
    return jsonify({"series": out})


@app.route("/api/models/status")
def models_status():
    with MODEL_LOCK:
        bundles = list(MODEL_STORE.values())
    return jsonify({"lightgbm": HAVE_LGB, "models": [
        {"symbol": b["symbol"], "horizon": b["horizon"], "trained_at": iso(b["trained_at"]),
         "type": b["model_type"], "n_train": b["n_train"],
         "val_direction_accuracy": round(b["metrics"]["dir_acc"] * 100, 2),
         "improvement_vs_naive_pct": round(b["metrics"]["improvement_pct"], 2),
         "shrink": round(b["shrink"], 3)} for b in bundles]})


@app.route("/api/train", methods=["POST"])
def train_endpoint():
    payload = _payload()
    symbol = normalize_symbol(payload.get("symbol"))
    horizons = _horizon_list(payload.get("horizons")) or HORIZON_ORDER
    if not symbol_is_valid(symbol):
        return jsonify({"error": f"{symbol} is not listed on {EXCHANGE_ID}"}), 404
    for h in horizons:
        schedule_retrain(symbol, h)
    return jsonify({"queued": horizons, "symbol": symbol})


# =====================================================================
# USER INTERFACE
# =====================================================================

HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Crypto Price Predictor &amp; Trend Scanner</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  :root { --bg:#0b1220; --card:#131c2e; --line:#243049; --txt:#e6ecf7; --mut:#8a97b1;
          --up:#22c55e; --down:#ef4444; --acc:#3b82f6; --warn:#f59e0b; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--txt); font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif; }
  header { padding:14px 20px; border-bottom:1px solid var(--line); display:flex; flex-wrap:wrap; gap:14px; align-items:center; }
  h1 { font-size:18px; margin:0; } h2 { font-size:15px; margin:0 0 10px; }
  main { padding:16px 20px 40px; display:grid; gap:16px; max-width:1400px; margin:auto; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
  .row { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  select,input,button { background:#0e1627; color:var(--txt); border:1px solid var(--line); border-radius:8px; padding:7px 10px; font:inherit; }
  button { cursor:pointer; background:var(--acc); border:none; } button.sec { background:#1d2a45; }
  .price { font-size:26px; font-weight:700; } .mut { color:var(--mut); } .up { color:var(--up); } .down { color:var(--down); }
  .pill { padding:2px 9px; border-radius:99px; font-size:12px; background:#1d2a45; }
  .pill.ok { background:#12331f; color:var(--up); } .pill.bad { background:#3b1717; color:var(--down); } .pill.warn { background:#3b2c10; color:var(--warn); }
  .grid5 { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; }
  .hcard { border:1px solid var(--line); border-radius:10px; padding:12px; background:#0e1627; }
  .hcard .big { font-size:20px; font-weight:700; }
  .grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:16px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th,td { padding:6px 8px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap; }
  th:first-child,td:first-child { text-align:left; } th { color:var(--mut); font-weight:600; }
  .scroll { overflow-x:auto; }
  #tape { display:flex; gap:22px; overflow-x:auto; padding:8px 20px; border-bottom:1px solid var(--line); background:#0e1627; font-size:13px; white-space:nowrap; }
  .bar { height:8px; border-radius:4px; background:#1d2a45; overflow:hidden; display:flex; }
  .bar i { display:block; height:100%; } small { color:var(--mut); }
  canvas { max-height:320px; }
</style>
</head>
<body>
<div id="tape"><span class="mut">Connecting to live market data...</span></div>
<header>
  <h1>Crypto Price Predictor &amp; Trend Scanner</h1>
  <select id="symbol"></select>
  <input id="custom" placeholder="other pair e.g. PEPE/USDT" size="22">
  <button id="goBtn">Load</button>
  <span class="price" id="livePrice">--</span>
  <span id="liveChg" class="mut"></span>
  <span id="feedPill" class="pill">feed</span>
</header>
<main>
  <section class="card">
    <div class="row" style="justify-content:space-between">
      <h2>Price predictions <small id="predMeta"></small></h2>
      <span id="trainNote" class="pill warn" style="display:none"></span>
    </div>
    <div class="grid5" id="predCards"></div>
    <p class="mut" style="margin:10px 0 0"><small>Forecasts are statistical estimates validated on unseen data and shrunk toward the live price when no edge is found. They are not financial advice; crypto is extremely volatile.</small></p>
  </section>

  <section class="card">
    <h2>Market context - news sentiment &amp; derivatives <small id="ctxMeta"></small></h2>
    <div class="grid2">
      <div><small class="mut">Crypto news sentiment (VADER, last 24h, recency-weighted)</small><div id="ctxNews"></div></div>
      <div><small class="mut">Perpetual futures: funding rate &amp; open interest</small><div id="ctxDeriv"></div></div>
    </div>
    <div id="headlines" style="margin-top:10px"></div>
  </section>

  <div class="grid2">
    <section class="card">
      <div class="row" style="justify-content:space-between"><h2>Chart</h2>
        <select id="tfSel"><option selected>5m</option><option>15m</option><option>1h</option><option>4h</option></select></div>
      <canvas id="chart"></canvas>
    </section>
    <section class="card">
      <h2>Indicators &amp; order book</h2>
      <div class="scroll"><table id="indTable"></table></div>
      <div style="margin-top:12px"><small class="mut">Order-book imbalance (top 10 levels)</small>
        <div class="bar" id="depthBar"><i style="width:50%;background:var(--up)"></i><i style="width:50%;background:var(--down)"></i></div>
        <small id="depthTxt" class="mut"></small></div>
    </section>
  </div>

  <section class="card">
    <div class="row" style="justify-content:space-between"><h2>Trend scanner - top 5 long &amp; top 5 short <small id="scanMeta"></small></h2>
      <button class="sec" id="scanBtn">Scan now</button></div>
    <div class="grid2">
      <div class="scroll"><h2 class="up">Top 5 buy / long</h2><table id="longTable"></table></div>
      <div class="scroll"><h2 class="down">Top 5 sell / short</h2><table id="shortTable"></table></div>
    </div>
  </section>

  <section class="card">
    <div class="row" style="justify-content:space-between"><h2>Automated trading (scanner-driven)</h2>
      <button class="sec" id="resetBtn">Reset account</button></div>
    <div class="row" id="manualTradeBar" style="gap:8px;margin-bottom:10px;flex-wrap:wrap;align-items:center">
      <input id="manualTradeSym" placeholder="Symbol (e.g. BTC/USDT)" style="width:150px;padding:5px 8px;border-radius:6px;border:1px solid #2b3548;background:#111722;color:#e6edf3" />
      <select id="manualTradeDir" style="padding:5px 8px;border-radius:6px;border:1px solid #2b3548;background:#111722;color:#e6edf3">
        <option value="LONG">LONG</option>
        <option value="SHORT">SHORT</option>
      </select>
      <input id="manualTradeEntry" type="number" step="any" placeholder="Entry (live if blank)" style="width:155px;padding:5px 8px;border-radius:6px;border:1px solid #2b3548;background:#111722;color:#e6edf3" />
      <input id="manualTradeStop" type="number" step="any" placeholder="Stop (0.6% auto)" style="width:140px;padding:5px 8px;border-radius:6px;border:1px solid #2b3548;background:#111722;color:#e6edf3" />
      <input id="manualTradeTarget" type="number" step="any" placeholder="Target (2R auto)" style="width:140px;padding:5px 8px;border-radius:6px;border:1px solid #2b3548;background:#111722;color:#e6edf3" />
      <input id="manualTradeRisk" type="number" step="any" value="100" placeholder="Risk $" style="width:85px;padding:5px 8px;border-radius:6px;border:1px solid #2b3548;background:#111722;color:#e6edf3" />
      <button type="button" id="manualOpenBtn" onclick="submitManualOpen()">Enter Trade</button>
      <span id="manualTradeStatus" class="mut"></span>
    </div>
    <div class="row" id="paperStats" style="gap:22px;margin-bottom:10px"></div>
    <div class="grid2">
      <div class="scroll"><h2>Open trades</h2><table id="openTable"></table></div>
      <div class="scroll"><h2>Recent closed trades</h2><table id="closedTable"></table></div>
    </div>
  </section>

  <section class="card">
    <div class="row" style="justify-content:space-between"><h2>Walk-forward backtest - triple-barrier trading simulation (this symbol)</h2>
      <span class="row"><button class="sec" id="btBtn">Run backtest</button><span id="btNote" class="mut"></span></span></div>
    <div class="scroll"><table id="btTable"></table></div>
  </section>

  <section class="card">
    <div class="row" style="justify-content:space-between">
      <h2>Historical replay &amp; paper-trading simulation (this symbol)</h2>
      <span class="row">
        <select id="rpHorizon"><option value="15m">15m</option><option value="1h">1h</option><option value="4h" selected>4h</option><option value="1d">1d</option></select>
        <input id="rpBars" type="number" value="250" min="50" max="1500" style="width:90px" title="Closed bars to replay">
        <button class="sec" id="rpBtn">Run replay</button>
        <span id="rpNote" class="mut"></span>
      </span>
    </div>
    <div class="row" id="rpStats" style="gap:22px;margin:10px 0"></div>
    <div class="scroll"><table id="rpTable"></table></div>
  </section>
</main>

<script>
let SYMBOL = 'BTC/USDT', chart = null, lastPred = null;
const $ = id => document.getElementById(id);
const fmt = p => { if (p == null) return '--'; p = +p; const d = p >= 100 ? 2 : p >= 1 ? 4 : p >= 0.01 ? 6 : 8; return p.toLocaleString(undefined, {maximumFractionDigits: d}); };
const pct = (v, d = 2) => v == null ? '--' : (v > 0 ? '+' : '') + (+v).toFixed(d) + '%';
const cls = v => v > 0 ? 'up' : v < 0 ? 'down' : 'mut';
const esc = t => String(t == null ? '' : t).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const num = (v, d = 3) => v == null ? '--' : (+v).toFixed(d);
async function api(url, opts) { const r = await fetch(url, opts); const j = await r.json(); if (!r.ok) throw new Error(j.error || r.statusText); return j; }
const post = (url, body) => api(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});

async function init() {
  const s = await api('/api/symbols');
  $('symbol').innerHTML = s.symbols.map(x => `<option>${x}</option>`).join('');
  $('symbol').onchange = () => setSymbol($('symbol').value);
  $('goBtn').onclick = () => { const v = $('custom').value.trim(); if (v) setSymbol(v.toUpperCase().includes('/') ? v.toUpperCase() : v.toUpperCase() + '/USDT'); };
  $('tfSel').onchange = drawChart;
  $('scanBtn').onclick = async () => { $('scanBtn').disabled = true; try { await api('/api/trend-scanner?refresh=1'); } catch (e) {} $('scanBtn').disabled = false; loadScanner(); loadPaper(); };
  $('resetBtn').onclick = async () => { if (confirm('Reset the simulated account?')) { await post('/api/paper-trading/reset'); loadPaper(); } };
  $('btBtn').onclick = runBacktest; $('rpBtn').onclick = runReplay; $('rpHorizon').onchange = loadReplay;
  setSymbol(s.symbols[0]);
  setInterval(loadLive, 2000); setInterval(loadTape, 3000); setInterval(loadPred, 10000);
  setInterval(loadScanner, 20000); setInterval(loadPaper, 4000); setInterval(drawChart, 15000);
  setInterval(loadDepth, 4000); setInterval(loadStatus, 5000);
  loadTape(); loadScanner(); loadPaper(); loadStatus();
}

function setSymbol(sym) {
  SYMBOL = sym; if (![...$('symbol').options].some(o => o.value === sym)) $('symbol').add(new Option(sym, sym));
  $('symbol').value = sym; $('predCards').innerHTML = '<span class="mut">Loading predictions...</span>';
  loadLive(); loadPred(); drawChart(); loadDepth(); loadBacktests(); loadReplay();
}

async function loadLive() {
  try {
    const d = await api('/live-tick?symbol=' + encodeURIComponent(SYMBOL));
    if (!d.available) return;
    $('livePrice').textContent = fmt(d.tick.ltp);
    const c = d.tick.change_pct_24h; $('liveChg').innerHTML = c == null ? '' : `<span class="${cls(c)}">${pct(c)}</span> 24h`;
  } catch (e) {}
}
async function loadStatus() {
  try {
    const s = await api('/live-ticks/status'); const p = $('feedPill');
    const hasRecentMsg = s.seconds_since_last_message != null && s.seconds_since_last_message < 60; const ok = (s.connected || (s.symbols_with_ticks && s.symbols_with_ticks > 0)) && (hasRecentMsg || s.seconds_since_last_message == null);
    p.className = 'pill ' + (ok ? 'ok' : 'bad'); p.textContent = ok ? (s.mode || 'live') + ' live' : 'feed offline';
  } catch (e) {}
}
async function loadTape() {
  try {
    const d = await api('/api/ticker');
    if (d.ticks.length) $('tape').innerHTML = d.ticks.map(t => `<span><b>${t.symbol.replace('/USDT', '')}</b> ${fmt(t.price)} <span class="${cls(t.change_pct_24h)}">${pct(t.change_pct_24h)}</span></span>`).join('');
  } catch (e) {}
}

async function loadPred() {
  const sym = SYMBOL;
  try {
    const d = await post('/predict', {symbol: sym}); if (sym !== SYMBOL) return; lastPred = d;
    $('predMeta').textContent = `as of ${new Date(d.as_of).toLocaleTimeString()} - ${d.exchange}`;
    const tn = $('trainNote'); tn.style.display = d.models_training ? '' : 'none'; tn.textContent = `training ${d.models_training} model(s)...`;
    $('predCards').innerHTML = d.horizons.map(h => {
      if (h.error) return `<div class="hcard"><b>${h.label}</b><div class="mut" style="margin-top:8px">${h.error}</div></div>`;
      const m = h.model, tb = h.tb, tgt = new Date(h.target_time).toLocaleString([], {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'});
      const wr = (h.warnings || []).map(w => `<div class="pill warn" style="margin-top:6px;white-space:normal">${w}</div>`).join('');
      return `<div class="hcard"><div class="row" style="justify-content:space-between"><b>${h.label}</b><span class="pill ${h.direction === 'UP' ? 'ok' : h.direction === 'DOWN' ? 'bad' : ''}">${h.direction}</span></div>
        <div class="big">${fmt(h.predicted_price)}</div><div class="${cls(h.predicted_change_pct)}">${pct(h.predicted_change_pct, 3)}</div>
        <small class="mut">target ${tgt}</small>
        <table style="margin-top:8px"><tr><td>Range (10-90%)</td><td>${fmt(h.range_low)} - ${fmt(h.range_high)}</td></tr>
        <tr><td>Exp. high / low</td><td>${fmt(h.predicted_high)} / ${fmt(h.predicted_low)}</td></tr>
        <tr><td>P(up) / confidence</td><td>${(h.prob_up * 100).toFixed(1)}% / ${h.confidence}%</td></tr>
        <tr><td>Val. direction acc.</td><td>${m.val_direction_accuracy}%</td></tr>
        <tr><td>Error vs naive</td><td class="${cls(m.improvement_vs_naive_pct)}">${pct(m.improvement_vs_naive_pct, 1)}</td></tr></table>
        <div style="margin-top:8px;border-top:1px solid var(--line);padding-top:8px"><div class="row" style="justify-content:space-between"><small class="mut">Barrier signal: TP ${tb.tp_atr}xATR / SL ${tb.sl_atr}xATR within ${tb.barrier_candles} candles</small><span class="pill ${!tb.edge_ok ? 'warn' : tb.meets_confidence ? 'ok' : ''}">${tb.signal} ${tb.conditional_confidence}%</span></div>
        <small class="mut">P(TP first) ${(tb.p_tp_first * 100).toFixed(1)}% - P(SL first) ${(tb.p_sl_first * 100).toFixed(1)}% - P(expire) ${(tb.p_expire * 100).toFixed(1)}%<br>TP ${fmt(tb.take_profit)} / SL ${fmt(tb.stop_loss)} - ADX ${tb.adx ?? '--'} - val. accuracy ${tb.validation.decisive_accuracy_pct}%${tb.edge_ok ? '' : ' (no validated edge)'}<br>news data ${m.news_coverage_pct}% / derivatives ${m.derivatives_coverage_pct}% of training rows</small></div>${wr}</div>`;
    }).join('');
    renderIndicators(d.indicators); renderContext(d); drawChart();
  } catch (e) { $('predCards').innerHTML = `<span class="down">${e.message}</span>`; }
}

function renderContext(d) {
  const n = d.news || {}, v = d.derivatives || {};
  if (n.available) {
    const sc = n.sentiment, b = Math.round((sc + 1) * 50), c = sc > 0.15 ? 'up' : sc < -0.15 ? 'down' : 'mut';
    $('ctxNews').innerHTML = `<div class="row" style="margin:6px 0"><span class="${c}" style="font-size:26px;font-weight:700">${sc > 0 ? '+' : ''}${sc.toFixed(3)}</span><span class="pill ${n.label === 'BULLISH' ? 'ok' : n.label === 'BEARISH' ? 'bad' : ''}">${n.label}</span></div>
      <div class="bar"><i style="width:${b}%;background:var(--up)"></i><i style="width:${100 - b}%;background:var(--down)"></i></div>
      <small class="mut">${n.volume} articles in 24h (${n.volume_1h} in the last hour) - ${n.positive} positive / ${n.negative} negative - scope: ${esc(n.scope)}${n.scope !== 'coin' ? ' (market fallback)' : ''} - newest ${n.newest_age_min} min ago</small>`;
    $('headlines').innerHTML = (n.headlines || []).map(h => `<div style="padding:3px 0;border-bottom:1px solid var(--line)"><span class="${cls(h.score)}" style="display:inline-block;width:52px">${h.score > 0 ? '+' : ''}${h.score.toFixed(2)}</span>${/^https?:/.test(h.url) ? `<a href="${esc(h.url)}" target="_blank" rel="noopener noreferrer" style="color:var(--txt);text-decoration:none">${esc(h.title)}</a>` : esc(h.title)} <small class="mut">${esc(h.source)}</small></div>`).join('');
  } else { $('ctxNews').innerHTML = `<div class="mut" style="margin:6px 0">News sentiment unavailable: ${esc(n.reason || 'no data yet')}</div>`; $('headlines').innerHTML = ''; }
  if (v.available) {
    const f = v.funding_rate_pct, fc = v.funding_flag === 'OVERLEVERAGED_LONGS' ? 'warn' : v.funding_flag === 'EXTREME_NEGATIVE' ? 'bad' : 'ok';
    $('ctxDeriv').innerHTML = `<div class="row" style="margin:6px 0"><span class="${cls(f)}" style="font-size:26px;font-weight:700">${f > 0 ? '+' : ''}${num(f, 4)}%</span><span class="pill ${fc}">${esc(v.funding_flag)}</span></div>
      <small class="mut">${esc(v.funding_note)}<br>annualised ${num(v.funding_annualized_pct, 1)}% - next rate ${v.next_funding_rate_pct == null ? '--' : num(v.next_funding_rate_pct, 4) + '%'} - premium ${num(v.premium_pct, 3)}%</small>
      <table style="margin-top:6px"><tr><td>Open interest change 1h / 12h / 24h</td><td><span class="${cls(v.oi_change_1h_pct)}">${pct(v.oi_change_1h_pct)}</span> / <span class="${cls(v.oi_change_12h_pct)}">${pct(v.oi_change_12h_pct)}</span> / <span class="${cls(v.oi_change_24h_pct)}">${pct(v.oi_change_24h_pct)}</span></td></tr>
      <tr><td>OI vs price (12h)</td><td>${esc(v.oi_price_regime || '--')}</td></tr></table>`;
  } else { $('ctxDeriv').innerHTML = `<div class="mut" style="margin:6px 0">Derivatives data unavailable for this symbol (${esc(v.reason || 'no perpetual market')}).</div>`; }
  $('ctxMeta').textContent = `news cached ~5 min, funding refreshed every minute`;
}

function renderIndicators(ind) {
  const rows = [['Trend', 'trend'], ['RSI 14', 'rsi14'], ['MACD hist', 'macd_hist'], ['ADX 14', 'adx14'], ['ATR %', 'atr_pct'], ['BB %B', 'bb_pctb'], ['Stoch K', 'stoch_k'], ['MFI 14', 'mfi14'], ['CCI 20', 'cci20'], ['EMA 9', 'ema9'], ['EMA 21', 'ema21'], ['EMA 50', 'ema50'], ['VWAP (UTC day)', 'vwap']];
  $('indTable').innerHTML = '<tr><th></th><th>5m</th><th>1h</th></tr>' + rows.map(([n, k]) => `<tr><td>${n}</td><td>${(ind['5m'] || {})[k] ?? '--'}</td><td>${(ind['1h'] || {})[k] ?? '--'}</td></tr>`).join('');
}

async function loadDepth() {
  try {
    const d = await post('/market-depth', {symbol: SYMBOL}); if (!d.available) return;
    const imb = d.features.imbalance_top10, b = Math.round((imb + 1) * 50);
    $('depthBar').innerHTML = `<i style="width:${b}%;background:var(--up)"></i><i style="width:${100 - b}%;background:var(--down)"></i>`;
    $('depthTxt').textContent = `imbalance ${imb.toFixed(3)} (buyers > 0) - spread ${d.features.spread_pct.toFixed(4)}% - bid wall ${fmt(d.features.bid_wall.price)} / ask wall ${fmt(d.features.ask_wall.price)}`;
  } catch (e) {}
}

async function drawChart() {
  const tf = $('tfSel').value, sym = SYMBOL;
  try {
    const d = await api(`/api/candles?symbol=${encodeURIComponent(sym)}&tf=${tf}&limit=120`); if (sym !== SYMBOL) return;
    const labels = d.candles.map(c => new Date(c.t).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'}));
    const close = d.candles.map(c => c.c), ema = d.candles.map(c => c.ema21), vwap = d.candles.map(c => c.vwap);
    const pred = new Array(close.length).fill(null); const h = lastPred && lastPred.symbol === sym ? lastPred.horizons.find(x => x.horizon === tf) : null;
    if (h && !h.error) { labels.push('forecast'); close.push(null); ema.push(null); vwap.push(null); pred.push(null); pred[pred.length - 2] = close[close.length - 3]; pred[pred.length - 1] = h.predicted_price; }
    const ds = [{label: 'Close', data: close, borderColor: '#3b82f6', pointRadius: 0, borderWidth: 1.6, tension: .1},
      {label: 'EMA 21', data: ema, borderColor: '#f59e0b', pointRadius: 0, borderWidth: 1},
      {label: 'VWAP', data: vwap, borderColor: '#a855f7', pointRadius: 0, borderWidth: 1, borderDash: [4, 3]},
      {label: 'Forecast', data: pred, borderColor: '#22c55e', borderDash: [6, 4], pointRadius: 4, borderWidth: 2}];
    if (chart) { chart.data.labels = labels; chart.data.datasets = ds; chart.update('none'); }
    else chart = new Chart($('chart'), {type: 'line', data: {labels, datasets: ds}, options: {animation: false, responsive: true, interaction: {intersect: false, mode: 'index'}, scales: {x: {ticks: {maxTicksLimit: 8, color: '#8a97b1'}, grid: {color: '#1d2a45'}}, y: {ticks: {color: '#8a97b1'}, grid: {color: '#1d2a45'}}}, plugins: {legend: {labels: {color: '#e6ecf7', boxWidth: 12}}}}});
  } catch (e) {}
}

function scanRows(list) {
  const rows = Array.isArray(list) ? list : [];
  if (!rows.length) return '<tr><td class="mut">No data yet - first scan runs shortly after start-up.</td></tr>';
  return '<tr><th>Symbol</th><th>Score</th><th>Barrier conf.</th><th>News</th><th>Funding</th><th>Price</th><th>Stop</th><th>Target</th><th>Trade?</th></tr>' + rows.map(r => {
    const checksObj = (r && typeof r.checks === 'object' && r.checks !== null) ? r.checks : { '5m+15m_aligned': !!r.tradeable };
    const reasonsArr = Array.isArray(r?.reasons) ? r.reasons : [`5m: ${r?.score_5m ?? '--'} | 15m: ${r?.score_15m ?? '--'} | MAPO: ${r?.mapo_5m ?? '--'}`];
    const failedArr = Array.isArray(r?.failed_checks) ? r.failed_checks : [];
    const gates = Object.entries(checksObj).map(([k, ok]) => (ok ? '[ok] ' : '[X] ') + k).join('\n');
    const fl = r?.funding_flag === 'OVERLEVERAGED_LONGS' ? 'warn' : r?.funding_flag === 'EXTREME_NEGATIVE' ? 'bad' : '';
    const scVal = Number(r?.score ?? 0);
    const sigStr = r?.signal || r?.direction || '';
    const confStr = r?.confidence == null ? '--' : `${Number(r.confidence).toFixed(1)}%`;
    return `<tr title="${esc(reasonsArr.join(' | ') + '\n\n' + gates)}"><td><b>${esc(r?.symbol || '--')}</b></td><td class="${cls(scVal)}">${scVal.toFixed(1)}</td>
      <td>${r?.confidence == null ? '--' : `<span class="${sigStr === 'LONG' ? 'up' : 'down'}">${esc(sigStr)}</span> ${confStr}`}</td>
      <td class="${cls(r?.news_sentiment)}">${r?.news_sentiment == null ? '--' : (r.news_sentiment > 0 ? '+' : '') + Number(r.news_sentiment).toFixed(2)} <small class="mut">(${r?.news_volume ?? 0})</small></td>
      <td class="${fl ? '' : cls(r?.funding_rate_pct)}">${r?.funding_rate_pct == null ? '--' : num(r.funding_rate_pct, 4) + '%'}${fl ? ` <span class="pill ${fl}">${r.funding_flag === 'EXTREME_NEGATIVE' ? 'neg' : 'crowded'}</span>` : ''}</td>
      <td>${fmt(r?.price)}</td><td>${fmt(r?.stop)}</td><td>${fmt(r?.target)}</td>
      <td><span class="pill ${r?.tradeable ? 'ok' : ''}" title="${esc(failedArr.length ? 'blocked: ' + failedArr.join(', ') : 'all gates passed')}">${r?.tradeable ? 'YES' : 'watch'}</span></td></tr>`;
  }).join('');
}
async function loadScanner() {
  try {
    const d = await api('/api/trend-scanner'); $('longTable').innerHTML = scanRows(d.top_long); $('shortTable').innerHTML = scanRows(d.top_short);
    const t = d.thresholds || {}; $('scanMeta').textContent = d.updated_at ? `updated ${new Date(d.updated_at).toLocaleTimeString()} - score >= ${t.min_score}, confidence >= ${t.min_confidence_pct}%, 15m ADX >= ${t.min_adx_15m}, |news| > ${t.min_abs_news_sentiment} aligned - hover a row for gate details` : '';
  } catch (e) {}
}

async function loadPaper() {
  try {
    const p = await api('/api/paper-trading'), st = (l, v, c = '') => `<div><small class="mut">${l}</small><div class="${c}" style="font-size:17px;font-weight:600">${v}</div></div>`;
    $('paperStats').innerHTML = st('Equity (USDT)', fmt(p.equity)) + st('Return', pct(p.return_pct, 2), cls(p.return_pct)) + st('Realised', fmt(p.realised_pnl), cls(p.realised_pnl)) + st('Unrealised', fmt(p.unrealised_pnl), cls(p.unrealised_pnl)) + st('Win rate', p.win_rate_pct == null ? '--' : p.win_rate_pct + '%') + st('Profit factor', p.profit_factor ?? '--') + st('Avg R', p.avg_r_multiple ?? '--') + st('Max drawdown', p.max_drawdown_pct + '%') + st('Open / closed', p.open_trades_count + ' / ' + p.closed_trades);
    $('openTable').innerHTML = (p.open_trades && p.open_trades.length) ? '<tr><th>Symbol</th><th>Side</th><th>Qty</th><th>Entry</th><th>Now</th><th>Stop</th><th>Target</th><th>Conf.</th><th>Gross P&amp;L</th><th>Net P&amp;L</th><th>Action</th></tr>' + p.open_trades.map(function(t) { var qtyVal = Number(t.qty != null ? t.qty : (t.quantity != null ? t.quantity : 0)); var gPnl = Number(t.gross_pnl != null ? t.gross_pnl : 0); var nPnl = Number(t.net_pnl != null ? t.net_pnl : (t.unrealised_pnl != null ? t.unrealised_pnl : 0)); var symSafe = encodeURIComponent(String(t.symbol || '')); var slSafe = Number(t.stop != null ? t.stop : 0); var tpSafe = Number(t.target != null ? t.target : 0); return '<tr>' + '<td><b>' + t.symbol + '</b></td>' + '<td class="' + (t.direction === 'LONG' ? 'up' : 'down') + '">' + t.direction + '</td>' + '<td>' + qtyVal.toFixed(4) + '</td>' + '<td>' + fmt(t.entry_price) + '</td>' + '<td>' + fmt(t.current_price) + '</td>' + '<td>' + fmt(t.stop) + '</td>' + '<td>' + fmt(t.target) + '</td>' + '<td>' + t.confidence + '</td>' + '<td class="' + cls(gPnl) + '">' + gPnl.toFixed(2) + '</td>' + '<td class="' + cls(nPnl) + '">' + nPnl.toFixed(2) + ' (' + pct(t.unrealised_pct, 2) + ')</td>' + '<td>' + '<button type="button" class="sec" onclick="submitManualEdit(decodeURIComponent(\'' + symSafe + '\'),' + slSafe + ',' + tpSafe + ')">Edit</button> ' + '<button type="button" class="sec" onclick="submitManualClose(decodeURIComponent(\'' + symSafe + '\'))">Close</button>' + '</td></tr>'; }).join('') : '<tr><td class="mut">No open trades. Trades open only from tradeable scanner picks.</td></tr>';
    $('closedTable').innerHTML = p.recent_closed.length ? '<tr><th>Symbol</th><th>Side</th><th>Exit</th><th>Reason</th><th>Gross P&amp;L</th><th>Net P&amp;L</th><th>R</th></tr>' + p.recent_closed.map(t => { const gPnl = Number(t.gross_pnl ?? 0); const nPnl = Number(t.net_pnl ?? t.realized_pnl ?? 0); const rVal = Number(t.r_multiple ?? 0); return `<tr><td><b>${t.symbol}</b></td><td class=\"${t.direction === 'LONG' ? 'up' : 'down'}\">${t.direction}</td><td>${fmt(t.exit_price)}</td><td>${t.exit_reason}</td><td class=\"${cls(gPnl)}\">${gPnl.toFixed(2)}</td><td class=\"${cls(nPnl)}\">${nPnl.toFixed(2)}</td><td>${rVal.toFixed(2)}</td></tr>`; }).join('') : '<tr><td class=\"mut\">No closed trades yet.</td></tr>';
  } catch (e) {}
}

function btRows(series) {
  const order = ['5m', '15m', '1h', '4h', '1d'];
  const rows = []; for (const k in series) { const r = series[k][series[k].length - 1]; if (r && r.triple_barrier && order.includes(r.horizon)) rows.push(r); }
  rows.sort((a, b) => order.indexOf(a.horizon) - order.indexOf(b.horizon));
  if (!rows.length) return '<tr><td class="mut">No backtests yet (older results without barrier statistics are ignored).</td></tr>';
  return '<tr><th>Horizon</th><th>Price dir. acc.</th><th>Price vs naive</th><th>Barrier acc.</th><th>LogLoss vs prior</th><th>Trades</th><th>Win rate</th><th>Avg R</th><th>Total return</th><th>Profit factor</th></tr>' + rows.map(r => { const t = r.triple_barrier; return `<tr><td>${r.horizon}</td><td>${r.direction_accuracy_pct}%</td><td class="${cls(r.improvement_vs_naive_pct)}">${pct(r.improvement_vs_naive_pct, 1)}</td><td>${t.decisive_accuracy_pct}%</td><td class="${cls(t.logloss_improvement_pct)}">${pct(t.logloss_improvement_pct, 2)}</td><td>${t.trades}</td><td>${t.win_rate_pct ?? '--'}${t.win_rate_pct != null ? '%' : ''}</td><td class="${cls(t.avg_r)}">${t.avg_r ?? '--'}</td><td class="${cls(t.total_return_pct)}">${pct(t.total_return_pct, 2)}</td><td>${t.profit_factor ?? '--'}</td></tr>`; }).join('');
}
async function loadBacktests() { try { const d = await api('/backtest/results?symbol=' + encodeURIComponent(SYMBOL)); $('btTable').innerHTML = btRows(d.series); } catch (e) {} }
async function runBacktest() {
  const sym = SYMBOL; $('btBtn').disabled = true; $('btNote').textContent = 'running (a few minutes)...';
  try {
    const j = await post('/backtest/run', {symbol: sym});
    for (;;) { await new Promise(r => setTimeout(r, 4000)); const s = await api('/backtest/results?job=' + j.job_id); $('btNote').textContent = `${s.done}/${s.total} horizons done`; if (s.status === 'finished') { const errs = Object.keys(s.errors).length; $('btNote').textContent = errs ? `finished, ${errs} failed` : 'finished'; break; } }
  } catch (e) { $('btNote').textContent = e.message; }
  $('btBtn').disabled = false; loadBacktests();
}
function renderReplay(r) {
  if (!r) {
    $('rpStats').innerHTML = '';
    $('rpTable').innerHTML = '<tr><td class="mut">No replay run yet for this symbol &amp; horizon.</td></tr>';
    return;
  }
  const st = (l, v, c = '') => `<div><small class="mut">${l}</small><div class="${c}" style="font-size:16px;font-weight:600">${v}</div></div>`;
  $('rpStats').innerHTML =
    st('Final equity', fmt(r.final_equity)) +
    st('Return', pct(r.return_pct, 2), cls(r.return_pct)) +
    st('Trades', r.total_trades) +
    st('Win rate', r.win_rate_pct == null ? '--' : r.win_rate_pct + '%') +
    st('Profit factor', r.profit_factor ?? '--') +
    st('Avg R', r.avg_r ?? '--') +
    st('Max drawdown', r.max_drawdown_pct + '%') +
    st('OOS edge', r.oos_model_edge ? 'YES' : 'NO', r.oos_model_edge ? 'up' : 'down');

  $('rpTable').innerHTML = r.trades.length
    ? '<tr><th>Entry time</th><th>Exit time</th><th>Side</th><th>Entry</th><th>Exit</th><th>Conf.</th><th>Reason</th><th>Net P&amp;L</th><th>R</th></tr>' +
      r.trades.map(t => `<tr><td>${new Date(t.entry_time).toLocaleString()}</td><td>${new Date(t.exit_time).toLocaleString()}</td><td class="${t.direction === 'LONG' ? 'up' : 'down'}">${t.direction}</td><td>${fmt(t.entry_price)}</td><td>${fmt(t.exit_price)}</td><td>${t.confidence}%</td><td>${esc(t.exit_reason)}</td><td class="${cls(t.net_pnl)}">${t.net_pnl.toFixed(2)}</td><td class="${cls(t.r_multiple)}">${t.r_multiple.toFixed(2)}</td></tr>`).join('')
    : '<tr><td class="mut">0 trades triggered during this replay window (all setups filtered by meta-gates).</td></tr>';
}

async function loadReplay() {
  try {
    const h = $('rpHorizon').value;
    const d = await api(`/api/replay/status?symbol=${encodeURIComponent(SYMBOL)}&horizon=${h}`);
    renderReplay(d.result);
  } catch (e) {}
}

async function runReplay() {
  const sym = SYMBOL, h = $('rpHorizon').value, bars = +$('rpBars').value || 250;
  $('rpBtn').disabled = true;
  $('rpNote').textContent = 'training OOS model & replaying bars...';
  try {
    const j = await post('/api/replay/run', {symbol: sym, horizon: h, bars});
    for (;;) {
      await new Promise(r => setTimeout(r, 2000));
      const s = await api('/api/replay/status?job=' + j.job_id);
      $('rpNote').textContent = `replaying ${s.done}/${s.total} bars`;
      if (s.status === 'finished') {
        $('rpNote').textContent = 'finished';
        renderReplay(s.result);
        break;
      }
      if (s.status === 'failed') {
        $('rpNote').textContent = s.error || 'failed';
        break;
      }
    }
  } catch (e) {
    $('rpNote').textContent = e.message;
  }
  $('rpBtn').disabled = false;
}

init();

window.submitManualOpen = async function() {
  const symEl = document.getElementById('manualTradeSym');
  const dirEl = document.getElementById('manualTradeDir');
  const entEl = document.getElementById('manualTradeEntry');
  const slEl = document.getElementById('manualTradeStop');
  const tpEl = document.getElementById('manualTradeTarget');
  const rskEl = document.getElementById('manualTradeRisk');
  const stEl = document.getElementById('manualTradeStatus');
  const symbol = (symEl && symEl.value || '').trim();
  if (!symbol) { if (stEl) stEl.textContent = 'Enter a symbol first.'; return; }
  const payload = {
    symbol,
    direction: dirEl ? dirEl.value : 'LONG',
    entry_price: entEl && entEl.value ? parseFloat(entEl.value) : null,
    stop_price: slEl && slEl.value ? parseFloat(slEl.value) : null,
    target_price: tpEl && tpEl.value ? parseFloat(tpEl.value) : null,
    risk_usd: rskEl && rskEl.value ? parseFloat(rskEl.value) : 100.0,
  };
  if (stEl) stEl.textContent = 'Opening...';
  const resp = await fetch('/api/paper-trading/manual-open', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) {
    if (stEl) stEl.textContent = data.error || 'Failed to open trade.';
    return;
  }
  if (stEl) stEl.textContent = 'Opened ' + (data.trade && data.trade.symbol ? data.trade.symbol : symbol);
  if (typeof refreshPaper === 'function') refreshPaper(); else if (typeof loadPaper === 'function') loadPaper();
};

window.submitManualClose = async function(symbol) {
  const stEl = document.getElementById('manualTradeStatus');
  if (stEl) stEl.textContent = 'Closing ' + symbol + '...';
  const resp = await fetch('/api/paper-trading/manual-close', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ symbol, reason: 'MANUAL_EXIT' }),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) {
    if (stEl) stEl.textContent = data.error || 'Failed to close trade.';
    return;
  }
  if (stEl) stEl.textContent = 'Closed ' + symbol;
  if (typeof refreshPaper === 'function') refreshPaper(); else if (typeof loadPaper === 'function') loadPaper();
};


window.submitManualEdit = async function(symbol, curStop, curTarget) {
  const stEl = document.getElementById('manualTradeStatus');
  const slInput = prompt(`New Stop Loss for ${symbol} (current: ${curStop}):`, curStop ?? '');
  if (slInput === null) return;
  const tpInput = prompt(`New Target for ${symbol} (current: ${curTarget}):`, curTarget ?? '');
  if (tpInput === null) return;
  const rskInput = prompt(`New Risk USD for ${symbol} (blank = keep current qty):`, '');
  if (rskInput === null) return;

  const payload = { symbol };
  if (slInput.trim() !== '') payload.stop_price = parseFloat(slInput.trim());
  if (tpInput.trim() !== '') payload.target_price = parseFloat(tpInput.trim());
  if (rskInput.trim() !== '') payload.risk_usd = parseFloat(rskInput.trim());

  if (stEl) stEl.textContent = 'Updating ' + symbol + '...';
  const resp = await fetch('/api/paper-trading/edit', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) {
    if (stEl) stEl.textContent = data.error || 'Failed to update trade.';
    return;
  }
  if (stEl) stEl.textContent = 'Updated ' + symbol;
  if (typeof refreshPaper === 'function') refreshPaper(); else if (typeof loadPaper === 'function') loadPaper();
};

</script>
</body>
</html>
'''

if "FEED_STATE" not in globals():
    FEED_STATE = {
        "mode": "not_started",
        "connected": False,
        "last_message_at": None,
        "reconnect_count": 0,
        "last_error": None,
        "messages": 0,
    }
if "LIVE_TICK_STORE" not in globals():
    LIVE_TICK_STORE = {}
if "LIVE_TICK_LOCK" not in globals():
    LIVE_TICK_LOCK = threading.RLock()
if "TICK_HISTORY" not in globals():
    TICK_HISTORY = {}
if "TICK_HISTORY_MAXLEN" not in globals():
    TICK_HISTORY_MAXLEN = 600
if "DEPTH_STORE" not in globals():
    DEPTH_STORE = {}
if "TICK_FRESH_SECONDS" not in globals():
    TICK_FRESH_SECONDS = _env_float("TICK_FRESH_SECONDS", 20)
if "NEWS_ENABLED" not in globals():
    NEWS_ENABLED = _env_bool("NEWS_ENABLED", True)
if "NEWS_READY" not in globals():
    NEWS_READY = threading.Event()
if "NEWS_STATE" not in globals():
    NEWS_STATE = {
        "last_error": None,
        "last_fetch_at": None,
        "retry_after": 0.0,
        "articles": 0,
        "vader": None,
        "backfill_done": False,
        "auth_failed": False,
    }
if "CRYPTOCOMPARE_KEY" not in globals():
    CRYPTOCOMPARE_KEY = os.getenv("CRYPTOCOMPARE_API_KEY", "").strip()
if "NEWS_TTL_SECONDS" not in globals():
    NEWS_TTL_SECONDS = _env_int("NEWS_TTL_SECONDS", 300)
if "AUTO_TREND_SCANNER_ENABLED" not in globals():
    AUTO_TREND_SCANNER_ENABLED = _env_bool("AUTO_TREND_SCANNER_ENABLED", True)
if "AUTO_TREND_SCAN_SECONDS" not in globals():
    AUTO_TREND_SCAN_SECONDS = _env_int("AUTO_TREND_SCAN_SECONDS", 60)



if "EPS" not in globals():
    EPS = 1e-12
if "NEWS_ARTICLES" not in globals():
    NEWS_ARTICLES = {}
if "NEWS_ARTICLES_LOCK" not in globals():
    NEWS_ARTICLES_LOCK = threading.RLock()
if "_NEWS_ARRAY_CACHE" not in globals():
    _NEWS_ARRAY_CACHE = {"n": -1}
if "_load_articles" not in globals():
    def _load_articles():
        news_path = os.path.join(BASE_DIR, "news_articles.json")
        if not os.path.exists(news_path):
            return
        try:
            with open(news_path, encoding="utf-8") as handle:
                rows = json.load(handle)
            with NEWS_ARTICLES_LOCK:
                for v in rows:
                    NEWS_ARTICLES[str(v["id"])] = v
            if "NEWS_STATE" in globals():
                NEWS_STATE["articles"] = len(NEWS_ARTICLES)
            _NEWS_ARRAY_CACHE["n"] = -1
        except Exception as exc:
            print(f"⚠️ could not load saved news: {exc}", flush=True)



# =====================================================================
# COMPLETE HELPER GUARD
# =====================================================================

if "_VADER" not in globals():
    _VADER = None
if "_VADER_FAILED" not in globals():
    _VADER_FAILED = False
if "_VADER_LOCK" not in globals():
    _VADER_LOCK = threading.Lock()
if "CRYPTO_LEXICON" not in globals():
    CRYPTO_LEXICON = {}

def _get_vader():
    global _VADER, _VADER_FAILED
    if _VADER is not None or _VADER_FAILED:
        return _VADER
    with _VADER_LOCK:
        if _VADER is not None or _VADER_FAILED:
            return _VADER
        try:
            import nltk
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            try:
                nltk.data.find("sentiment/vader_lexicon.zip")
            except LookupError:
                nltk.download("vader_lexicon", quiet=True)
            analyzer = SentimentIntensityAnalyzer()
            if CRYPTO_LEXICON:
                analyzer.lexicon.update(CRYPTO_LEXICON)
            _VADER = analyzer
            if "NEWS_STATE" in globals():
                NEWS_STATE["vader"] = "ready"
        except Exception as exc:
            _VADER_FAILED = True
            if "NEWS_STATE" in globals():
                NEWS_STATE["vader"] = f"unavailable: {type(exc).__name__}: {exc}"
    return _VADER


if "NEWS_SENTIMENT_STORE" not in globals():
    NEWS_SENTIMENT_STORE = {}
if "NEWS_SENTIMENT_LOCK" not in globals():
    NEWS_SENTIMENT_LOCK = threading.RLock()
if "NEWS_FEATURES" not in globals():
    NEWS_FEATURES = ["news_sentiment", "news_volume"]

def get_news_sentiment(symbol, allow_fetch=True):
    base = normalize_symbol(symbol).split("/")[0]
    now = time.time()
    with NEWS_SENTIMENT_LOCK:
        entry = NEWS_SENTIMENT_STORE.get(base)
        if entry and now - entry.get("fetched_at", 0) < globals().get("NEWS_TTL_SECONDS", 300):
            return dict(entry["data"])
    snap = {
        "base": base,
        "available": False,
        "sentiment": None,
        "volume": 0,
        "volume_1h": 0,
        "scope": None,
        "headlines": [],
        "updated_at": iso(now),
        "label": "UNAVAILABLE",
        "reason": "news sentiment cache/feed unavailable",
    }
    with NEWS_SENTIMENT_LOCK:
        NEWS_SENTIMENT_STORE[base] = {"data": snap, "fetched_at": now}
    return dict(snap)

def news_feature_frame(symbol, index):
    return pd.DataFrame(np.nan, index=index, columns=NEWS_FEATURES)


def true_range(df):
    pc = df["Close"].shift(1)
    return pd.concat([
        df["High"] - df["Low"],
        (df["High"] - pc).abs(),
        (df["Low"] - pc).abs(),
    ], axis=1).max(axis=1)

def atr(df, w=14):
    return true_range(df).ewm(alpha=1 / w, adjust=False, min_periods=w).mean()

def multi_period_atr(df, windows=(14,)):
    windows = (windows,) if isinstance(windows, int) else tuple(windows)
    if not windows:
        windows = (14,)
    values = pd.concat([atr(df, int(window)).rename(str(window)) for window in windows], axis=1)
    return values.max(axis=1, skipna=False)

def sma(s, w=20):
    return s.rolling(w).mean()

def ema(s, w=12):
    return s.ewm(span=w, adjust=False).mean()

def rsi(close, w=14):
    d = close.diff()
    up = d.clip(lower=0)
    dn = (-d).clip(lower=0)
    au = up.ewm(alpha=1 / w, adjust=False, min_periods=w).mean()
    ad = dn.ewm(alpha=1 / w, adjust=False, min_periods=w).mean()
    out = 100 - 100 / (1 + au / ad.replace(0, np.nan))
    return out.where(ad != 0, 100.0)

def macd(close, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig

def bollinger(close, w=20, k=2.0):
    mid = close.rolling(w).mean()
    std = close.rolling(w).std()
    up, lo = mid + k * std, mid - k * std
    pctb = (close - lo) / (up - lo).replace(0, np.nan)
    bw = (up - lo) / mid.replace(0, np.nan)
    return mid, up, lo, pctb, bw

def adx(df, w=14):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr_s = true_range(df).ewm(alpha=1 / w, adjust=False, min_periods=w).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / w, adjust=False, min_periods=w).mean() / tr_s.replace(0, np.nan)
    mdi = 100 * minus_dm.ewm(alpha=1 / w, adjust=False, min_periods=w).mean() / tr_s.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / w, adjust=False, min_periods=w).mean(), pdi, mdi

def stochastic(df, w=14, d=3):
    ll, hh = df["Low"].rolling(w).min(), df["High"].rolling(w).max()
    k = 100 * (df["Close"] - ll) / (hh - ll).replace(0, np.nan)
    return k, k.rolling(d).mean()

def obv(df):
    return (np.sign(df["Close"].diff().fillna(0)) * df["Volume"]).cumsum()

def mfi(df, w=14):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    flow = tp * df["Volume"]
    pos = flow.where(tp > tp.shift(1), 0.0).rolling(w).sum()
    neg = flow.where(tp < tp.shift(1), 0.0).rolling(w).sum()
    return 100 - 100 / (1 + pos / neg.replace(0, np.nan))

def cci(df, w=20):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    ma = tp.rolling(w).mean()
    md = (tp - ma).abs().rolling(w).mean()
    return (tp - ma) / (0.015 * md.replace(0, np.nan))

def session_vwap(df):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    pv = tp * df["Volume"]
    day = df.index.normalize()
    return pv.groupby(day).cumsum() / df["Volume"].groupby(day).cumsum().replace(0, np.nan)

def add_indicators(df):
    out = df.copy()
    c = out["Close"]
    out["SMA20"] = sma(c, 20)
    out["EMA9"], out["EMA21"], out["EMA50"] = ema(c, 9), ema(c, 21), ema(c, 50)
    out["RSI14"] = rsi(c, 14)
    out["MACD"], out["MACD_SIGNAL"], out["MACD_HIST"] = macd(c)
    _, out["BB_UP"], out["BB_LOW"], out["BB_PCTB"], out["BB_BW"] = bollinger(c)
    out["ATR14"] = atr(out, 14)
    out["ADX14"], out["PLUS_DI"], out["MINUS_DI"] = adx(out, 14)
    out["STOCH_K"], out["STOCH_D"] = stochastic(out)
    out["OBV"] = obv(out)
    out["MFI14"] = mfi(out)
    out["CCI20"] = cci(out)
    out["VWAP"] = session_vwap(out)
    return out


def get_live_tick(symbol, max_age=None):
    symbol = normalize_symbol(symbol)
    max_age = globals().get("TICK_FRESH_SECONDS", 20) if max_age is None else max_age
    with LIVE_TICK_LOCK:
        tick = LIVE_TICK_STORE.get(symbol)
        if not tick:
            return None
        if time.time() - tick.get("received_at", 0) > max_age:
            return None
        return dict(tick)


def get_live_price(symbol):
    tick = get_live_tick(symbol)
    if tick and tick.get("bid") and tick.get("ask"):
        return (float(tick["bid"]) + float(tick["ask"])) / 2
    if tick and tick.get("ltp"):
        return float(tick["ltp"])
    try:
        data = _exchange_call("fetch_ticker", normalize_symbol(symbol), retries=2)
        if data.get("bid") and data.get("ask"):
            return (float(data["bid"]) + float(data["ask"])) / 2
        price = data.get("last") or data.get("close")
        if price:
            return float(price)
    except Exception:
        pass
    return None


def get_tick_momentum_pct(symbol, seconds=60):
    symbol = normalize_symbol(symbol)
    with LIVE_TICK_LOCK:
        hist = list(TICK_HISTORY.get(symbol, []))
    if len(hist) < 3:
        return None
    now_ts, now_price = hist[-1]
    ref = None
    for ts, price in reversed(hist):
        if now_ts - ts >= seconds:
            ref = price
            break
    if ref is None:
        ref = hist[0][1]
    return (now_price / ref - 1.0) * 100.0 if ref else None


if "DERIV_FEATURES" not in globals():
    DERIV_FEATURES = [
        "funding_rate", "funding_z", "funding_extreme",
        "funding_momentum", "oi_chg_12", "oi_velocity_3",
        "oi_z", "oi_price_div", "oi_div_strength",
    ]

def derivative_feature_frame(symbol, df, tf_seconds):
    return pd.DataFrame(np.nan, index=df.index, columns=DERIV_FEATURES)

def get_derivatives_snapshot(symbol, max_age=60):
    return {
        "available": False,
        "symbol": normalize_symbol(symbol),
        "reason": "derivatives snapshot unavailable",
        "funding_flag": "UNKNOWN",
        "funding_rate_pct": None,
    }




# --- Load All Binance Spot USDT Pairs Into Project Universe ---
try:
    from feeder import fetch_all_binance_symbols as _fetch_all_binance_symbols
    ALL_BINANCE_SYMBOLS = _fetch_all_binance_symbols(quote_asset="USDT", format_style="slash")
    if ALL_BINANCE_SYMBOLS:
        # Keep ALL_BINANCE_SYMBOLS for full-market scanning, but cap TRACKED_SYMBOLS
        # so the WebSocket stays well below Binance's 1024-stream limit (4 streams/symbol).
        _CORE_WS_SYMBOLS = [
            "BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT",
            "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT", "NEAR/USDT",
            "APT/USDT", "SUI/USDT", "DOT/USDT", "LTC/USDT", "TRX/USDT",
            "ATOM/USDT", "UNI/USDT", "ARB/USDT", "OP/USDT", "INJ/USDT",
        ]
        if "TRACKED_SYMBOLS" not in globals() or not isinstance(TRACKED_SYMBOLS, list):
            TRACKED_SYMBOLS = []
        for _sym in _CORE_WS_SYMBOLS:
            if _sym in ALL_BINANCE_SYMBOLS and _sym not in TRACKED_SYMBOLS:
                TRACKED_SYMBOLS.append(_sym)
        del TRACKED_SYMBOLS[25:]
        print(f"Loaded {len(TRACKED_SYMBOLS)} active Binance USDT symbols.", flush=True)
except Exception as _sym_exc:
    print(f"Could not fetch full Binance symbol list at startup: {_sym_exc}", flush=True)


if __name__ == "__main__":
    start_background_workers()
    app.run(host="127.0.0.1", port=5005, debug=False, threaded=True)


# --- SVMKR_UT_HMA_ORB + LuxAlgo MAPO Scanner Hook ---
try:
    from svmkr_mapo_indicators import SignalConfig as _SvmkrSignalConfig, scan_symbols_fast as _scan_symbols_fast

    _SVMKR_MAPO_CFG = _SvmkrSignalConfig()

    def run_svmkr_mapo_fast_scan(market_data: dict, min_abs_score: float = 0.45):
        return _scan_symbols_fast(market_data, cfg=_SVMKR_MAPO_CFG, min_abs_score=min_abs_score)
except ImportError:
    pass

# --- 5m + 15m SVMKR_UT_HMA_ORB & LuxAlgo MAPO Live Scanner ---
try:
    from svmkr_mapo_indicators import SignalConfig as _Cfg5m15m, fast_scanner_5m_15m as _scan5m15m
    _CFG_5M_15M = _Cfg5m15m()

    def run_fast_scanner_5m_15m(market_data: dict):
        return _scan5m15m(market_data, cfg=_CFG_5M_15M)
except ImportError:
    pass
