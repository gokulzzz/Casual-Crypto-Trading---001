"""Crypto market data normalization helpers used by the 24/7 feed."""
from __future__ import annotations

import pandas as pd

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def normalize_symbol(symbol: str, quote="USDT") -> str:
    value = (symbol or "BTC/USDT").strip().upper().replace("-", "/").replace("_", "/")
    if ":" in value:
        value = value.split(":", 1)[0]
    if "/" in value:
        base, _, q = value.partition("/")
        return f"{base}/{q or quote}"
    for q in ("USDT", "USDC", "BUSD", "USD"):
        if value.endswith(q) and len(value) > len(q):
            return f"{value[:-len(q)]}/{q}"
    return f"{value}/{quote}"


def normalize_ohlcv(rows):
    """Normalize CCXT rows or Binance kline rows to a UTC indexed frame."""
    if not rows:
        return None
    normalized = []
    for row in rows:
        if isinstance(row, dict):
            normalized.append([row.get("timestamp", row.get("t")), row.get("open", row.get("o")),
                               row.get("high", row.get("h")), row.get("low", row.get("l")),
                               row.get("close", row.get("c")), row.get("volume", row.get("v"))])
        else:
            normalized.append(list(row[:6]))
    frame = pd.DataFrame(normalized, columns=["timestamp"] + OHLCV_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    frame = frame.set_index("timestamp")
    frame[OHLCV_COLUMNS] = frame[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return frame.dropna().loc[lambda x: ~x.index.duplicated(keep="last")].sort_index()


def normalize_order_book(bids, asks, limit=20):
    return {"bids": [[float(p), float(q)] for p, q in bids[:limit]],
            "asks": [[float(p), float(q)] for p, q in asks[:limit]]}


def binance_streams(symbols):
    """Return Binance combined streams for 1m candles, trades, ticker and depth."""
    names = [normalize_symbol(s).replace("/", "").lower() for s in symbols]
    return [f"{s}@kline_1m" for s in names] + [f"{s}@aggTrade" for s in names] + \
           [f"{s}@ticker" for s in names] + [f"{s}@depth20@1000ms" for s in names]


# --- Dynamic Binance Spot Symbol Loader ---
import json as _sym_json
from urllib.request import urlopen as _sym_urlopen

def fetch_all_binance_symbols(quote_asset: str = "USDT", format_style: str = "slash") -> list[str]:
    """Fetch all active SPOT symbols with status == TRADING from Binance /api/v3/exchangeInfo."""
    url = "https://api.binance.com/api/v3/exchangeInfo?permissions=SPOT"
    with _sym_urlopen(url, timeout=20) as resp:
        payload = _sym_json.loads(resp.read().decode("utf-8"))

    out = []
    q_filter = quote_asset.upper() if quote_asset else None
    for s in payload.get("symbols", []):
        if s.get("status") != "TRADING":
            continue
        if s.get("isSpotTradingAllowed") is False:
            continue
        base = s.get("baseAsset", "")
        quote = s.get("quoteAsset", "")
        if q_filter and quote != q_filter:
            continue
        if format_style == "slash":
            out.append(f"{base}/{quote}")
        elif format_style == "underscore":
            out.append(f"{base}_{quote}")
        else:
            out.append(f"{base}{quote}")
    return sorted(set(out))
