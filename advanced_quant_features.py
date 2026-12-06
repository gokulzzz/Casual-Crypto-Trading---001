"""Causal order book and trade-flow features for crypto markets."""
from collections import defaultdict, deque
import threading
import time

import numpy as np
import pandas as pd

BOOK_FEATURES = [
    "book_imbalance_5", "book_imbalance_10", "book_imbalance_20",
    "book_depth_ratio_5", "book_depth_ratio_10", "book_depth_ratio_20",
    "book_spread_pct", "book_spread_mean_5m", "book_spread_std_5m",
    "book_spread_change_1m", "cvd_5m", "cvd_1h",
]
_lock = threading.RLock()
_books = defaultdict(lambda: deque(maxlen=20000))
_trades = defaultdict(lambda: deque(maxlen=100000))


def record_book(symbol, bids, asks, ts=None):
    if not bids or not asks:
        return
    ts = float(ts or time.time())
    b, a = np.asarray(bids, float), np.asarray(asks, float)
    row = {"ts": ts}
    if len(b) and len(a) and b[0, 0] > 0 and a[0, 0] > 0:
        mid = (b[0, 0] + a[0, 0]) / 2
        row["book_spread_pct"] = (a[0, 0] - b[0, 0]) / mid * 100
    else:
        row["book_spread_pct"] = np.nan
    for n in (5, 10, 20):
        bid, ask = float(b[:n, 1].sum()), float(a[:n, 1].sum())
        row[f"book_imbalance_{n}"] = (bid - ask) / (bid + ask + 1e-12)
        row[f"book_depth_ratio_{n}"] = bid / (ask + 1e-12)
    with _lock:
        _books[symbol].append(row)


def record_trade(symbol, qty, buyer_is_maker, ts=None):
    signed = -float(qty) if buyer_is_maker else float(qty)
    with _lock:
        _trades[symbol].append((float(ts or time.time()), signed))


def feature_frame(symbol, index):
    """Point-in-time as-of features; each candle sees only prior/current events."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")

    with _lock:
        books, trades = list(_books[symbol]), list(_trades[symbol])

    out = pd.DataFrame(np.nan, index=idx, columns=BOOK_FEATURES)
    if len(idx) == 0:
        return out

    if books:
        book = pd.DataFrame(books)
        book.index = pd.to_datetime(book.pop("ts"), unit="s", utc=True)
        book = book[~book.index.duplicated(keep="last")].sort_index()

        if "book_spread_pct" in book:
            spread = book["book_spread_pct"].dropna()
            if not spread.empty:
                grid_10s = pd.date_range(
                    spread.index.min().floor("10s"),
                    max(spread.index.max().ceil("10s"), idx.max().ceil("10s")),
                    freq="10s",
                    tz="UTC",
                )
                spread_grid = spread.reindex(grid_10s, method="ffill")
                spread_mean_5m = spread_grid.rolling("5min", min_periods=1).mean()
                spread_std_5m = spread_grid.rolling("5min", min_periods=2).std()
                spread_change_1m = spread_grid - spread_grid.shift(6)

                out["book_spread_pct"] = spread.reindex(idx, method="ffill").to_numpy()
                out["book_spread_mean_5m"] = spread_mean_5m.reindex(idx, method="ffill").to_numpy()
                out["book_spread_std_5m"] = spread_std_5m.reindex(idx, method="ffill").to_numpy()
                out["book_spread_change_1m"] = spread_change_1m.reindex(idx, method="ffill").to_numpy()

        depth = book.drop(columns=["book_spread_pct"], errors="ignore").reindex(idx, method="ffill")
        for col in depth.columns:
            if col in out.columns:
                out[col] = depth[col].to_numpy()

    if trades:
        tdf = pd.DataFrame(trades, columns=["ts", "signed"])
        tdf["time"] = pd.to_datetime(tdf.pop("ts"), unit="s", utc=True)
        tdf = tdf.set_index("time").sort_index()
        tdf = tdf.groupby(level=0, sort=True)["signed"].sum().to_frame()
        cumulative = tdf["signed"].cumsum()
        for window, name in ((300, "cvd_5m"), (3600, "cvd_1h")):
            past = cumulative.reindex(idx, method="ffill")
            before = cumulative.reindex(idx - pd.Timedelta(seconds=window), method="ffill")
            # Both series are aligned positionally to the candle index, but
            # their labels differ by `window`; Series subtraction unions those
            # labels and can double the result length. Subtract the aligned
            # values directly so each candle receives exactly one feature.
            out[name] = past.to_numpy() - before.to_numpy()

    return out.replace([np.inf, -np.inf], np.nan)
