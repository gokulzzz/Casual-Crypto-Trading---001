from __future__ import annotations

import numpy as np
import pandas as pd


def wma(series: pd.Series, length: int) -> pd.Series:
    """Weighted Moving Average used as the building block for HMA."""
    weights = np.arange(1, length + 1, dtype=float)
    weight_sum = weights.sum()
    return series.rolling(length, min_periods=length).apply(
        lambda x: np.dot(x, weights) / weight_sum, raw=True
    )


def hma(series: pd.Series, length: int = 21) -> pd.Series:
    """Hull Moving Average: WMA(2*WMA(n/2) - WMA(n), sqrt(n))."""
    half_len = max(1, int(length // 2))
    sqrt_len = max(1, int(round(np.sqrt(length))))
    wma_half = wma(series, half_len)
    wma_full = wma(series, length)
    raw_hma = 2.0 * wma_half - wma_full
    return wma(raw_hma, sqrt_len)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """True Range and Wilder/SMA ATR."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def ut_bot_signals(
    df: pd.DataFrame, atr_period: int = 10, key_value: float = 1.75
) -> pd.DataFrame:
    """
    UT Bot ATR trailing stop and flip signals.
    Returns DataFrame with `ut_stop`, `ut_dir` (1=bull, -1=bear), `ut_buy`, `ut_sell`.
    """
    close = df["close"].astype(float).to_numpy()
    n_loss = (key_value * atr(df, atr_period).bfill().to_numpy())
    n = len(close)

    trail = np.full(n, np.nan, dtype=float)
    direction = np.zeros(n, dtype=int)

    first_valid = int(np.argmax(~np.isnan(n_loss)))
    trail[first_valid] = close[first_valid] - n_loss[first_valid]
    direction[first_valid] = 1

    for i in range(first_valid + 1, n):
        prev_stop = trail[i - 1]
        loss = n_loss[i] if not np.isnan(n_loss[i]) else n_loss[i - 1]

        if close[i] > prev_stop and close[i - 1] > prev_stop:
            trail[i] = max(prev_stop, close[i] - loss)
            direction[i] = 1
        elif close[i] < prev_stop and close[i - 1] < prev_stop:
            trail[i] = min(prev_stop, close[i] + loss)
            direction[i] = -1
        elif close[i] > prev_stop:
            trail[i] = close[i] - loss
            direction[i] = 1
        else:
            trail[i] = close[i] + loss
            direction[i] = -1

    dir_series = pd.Series(direction, index=df.index)
    prev_dir = dir_series.shift(1).fillna(0).astype(int)

    return pd.DataFrame(
        {
            "ut_stop": trail,
            "ut_dir": direction,
            "ut_buy": (dir_series == 1) & (prev_dir != 1),
            "ut_sell": (dir_series == -1) & (prev_dir != -1),
        },
        index=df.index,
    )


def compute_mapo_fast(
    close: np.ndarray,
    min_len: int = 10,
    max_len: int = 90,
    step: int = 5,
) -> dict[str, np.ndarray]:
    """
    Vectorized MAPO (Moving Averages Proximity Oscillator) using cumulative sums.
    """
    close = np.asarray(close, dtype=float)
    n = len(close)
    lengths = np.arange(min_len, max_len + 1, step, dtype=int)
    lengths = lengths[lengths < n]

    if len(lengths) == 0:
        zeros = np.zeros(n, dtype=float)
        return {
            "breadth_pct": zeros,
            "breadth_roc5": zeros,
            "proximity_len": np.zeros(n, dtype=int),
            "proximity_rising": np.zeros(n, dtype=bool),
        }

    csum = np.concatenate(([0.0], np.cumsum(close)))
    sma_cols = []
    for L in lengths:
        sma = np.full(n, np.nan, dtype=float)
        sma[L - 1 :] = (csum[L:] - csum[:-L]) / L
        sma_cols.append(sma)

    sma_matrix = np.column_stack(sma_cols)
    valid_mask = ~np.isnan(sma_matrix)
    valid_counts = np.maximum(valid_mask.sum(axis=1), 1)

    above_mask = (close[:, None] > sma_matrix) & valid_mask
    breadth_pct = (above_mask.sum(axis=1) / valid_counts) * 100.0

    dist = np.where(valid_mask, np.abs(close[:, None] - sma_matrix), np.inf)
    closest_idx = np.argmin(dist, axis=1)
    proximity_len = lengths[closest_idx]

    breadth_series = pd.Series(breadth_pct)
    breadth_roc5 = (breadth_series - breadth_series.shift(5)).fillna(0.0).to_numpy()

    prox_series = pd.Series(proximity_len)
    proximity_rising = (prox_series > prox_series.shift(1).bfill()).to_numpy()

    return {
        "breadth_pct": breadth_pct,
        "breadth_roc5": breadth_roc5,
        "proximity_len": proximity_len,
        "proximity_rising": proximity_rising,
    }


def compute_orb_levels(
    df: pd.DataFrame,
    session_start: str = "00:00",
    orb_end: str = "00:30",
) -> pd.DataFrame:
    """
    Computes Opening Range High/Low per date from a DatetimeIndex DataFrame.
    Defaults to 00:00-00:30 UTC for 24/7 crypto; pass session_start="09:15", orb_end="09:30"
    for IST equities when using a DatetimeIndex localized to Asia/Kolkata.
    """
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.to_datetime(idx)
    dates = idx.date
    times = idx.strftime("%H:%M")

    in_orb = (times >= session_start) & (times <= orb_end)
    orb_df = pd.DataFrame(
        {
            "date": dates,
            "high": np.where(in_orb, df["high"].astype(float), np.nan),
            "low": np.where(in_orb, df["low"].astype(float), np.nan),
        },
        index=df.index,
    )

    orb_high = orb_df.groupby("date")["high"].transform("cummax")
    orb_low = orb_df.groupby("date")["low"].transform("cummin")

    if orb_high.isna().any() or orb_low.isna().any():
        first_h = df["high"].astype(float).groupby(dates).transform("first")
        first_l = df["low"].astype(float).groupby(dates).transform("first")
        orb_high = orb_high.fillna(first_h)
        orb_low = orb_low.fillna(first_l)

    # Fallback for sliced/partial windows that do not contain [session_start, orb_end]
    if orb_high.isna().all() and len(df) > 0:
        seed_bars = min(3, len(df))
        orb_high = pd.Series(float(df["high"].astype(float).iloc[:seed_bars].max()), index=df.index)
        orb_low = pd.Series(float(df["low"].astype(float).iloc[:seed_bars].min()), index=df.index)

    return pd.DataFrame(
        {
            "orb_high": orb_high,
            "orb_low": orb_low,
            "orb_width": orb_high - orb_low,
        },
        index=df.index,
    )


def evaluate_confluence_pipeline(
    df_exec: pd.DataFrame,
    df_htf: pd.DataFrame | None = None,
    daily_atr: pd.Series | None = None,
    hma_len: int = 21,
    ut_atr_period: int = 10,
    ut_key: float = 1.75,
    rvol_min: float = 1.3,
    min_bars_since_open: int = 9,
    session_start: str = "00:00",
    orb_end: str = "00:30",
) -> pd.DataFrame:
    """
    Combines ORB + HMA + UT Bot + MAPO + RVOL + HTF MAPO + ORB retest filter.
    """
    out = df_exec.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)

    close = out["close"].astype(float)
    volume = out["volume"].astype(float)
    out["atr14"] = atr(out, period=14)

    # 1. ORB & Range Gate
    orb = compute_orb_levels(out, session_start=session_start, orb_end=orb_end)
    out = pd.concat([out, orb], axis=1)

    if daily_atr is not None:
        d_atr = daily_atr.reindex(out.index).ffill()
        orb_ratio = out["orb_width"] / d_atr.replace(0, np.nan)
        out["orb_range_ok"] = (orb_ratio >= 0.35) & (orb_ratio <= 1.20)
    else:
        out["orb_range_ok"] = True

    # 2. HMA & UT Bot
    out["hma"] = hma(close, length=hma_len)
    out["hma_rising"] = out["hma"] > out["hma"].shift(1)
    out["hma_falling"] = out["hma"] < out["hma"].shift(1)

    ut = ut_bot_signals(out, atr_period=ut_atr_period, key_value=ut_key)
    out = pd.concat([out, ut], axis=1)

    # 3. Relative Volume (RVOL)
    vol_sma20 = volume.rolling(20, min_periods=1).mean().replace(0, np.nan)
    out["rvol"] = volume / vol_sma20
    out["rvol_ok"] = out["rvol"] >= rvol_min

    # 4. Execution MAPO (bypassed during early opening window)
    mapo_exec = compute_mapo_fast(close.to_numpy(), min_len=10, max_len=90, step=5)
    out["mapo_breadth"] = mapo_exec["breadth_pct"]
    out["mapo_roc5"] = mapo_exec["breadth_roc5"]
    out["mapo_prox_len"] = mapo_exec["proximity_len"]
    out["mapo_prox_rising"] = mapo_exec["proximity_rising"]

    bars_in_day = out.groupby(out.index.date).cumcount() + 1
    post_open_ok = bars_in_day > min_bars_since_open

    mapo_long_gate = np.where(
        post_open_ok,
        (out["mapo_breadth"] > 60.0) & (~out["mapo_prox_rising"] | (out["mapo_roc5"] >= 10.0)),
        True,
    )
    mapo_short_gate = np.where(
        post_open_ok,
        (out["mapo_breadth"] < 40.0) & (~out["mapo_prox_rising"] | (out["mapo_roc5"] <= -10.0)),
        True,
    )

    # 5. Optional Higher-Timeframe (HTF) MAPO alignment
    if df_htf is not None and len(df_htf) > 0:
        htf_idx = df_htf.index if isinstance(df_htf.index, pd.DatetimeIndex) else pd.to_datetime(df_htf.index)
        mapo_htf = compute_mapo_fast(
            df_htf["close"].astype(float).to_numpy(), min_len=10, max_len=60, step=5
        )
        htf_breadth = pd.Series(mapo_htf["breadth_pct"], index=htf_idx)
        out["htf_mapo_breadth"] = htf_breadth.reindex(out.index, method="ffill").fillna(50.0)
        htf_long_ok = out["htf_mapo_breadth"] >= 55.0
        htf_short_ok = out["htf_mapo_breadth"] <= 45.0
    else:
        out["htf_mapo_breadth"] = np.nan
        htf_long_ok = True
        htf_short_ok = True

    # 6. Post-breakout ORB retest or fresh breakout confirmation
    broke_orb_high = close > out["orb_high"]
    broke_orb_low = close < out["orb_low"]
    retested_orb_high = (
        broke_orb_high.rolling(5, min_periods=1).max().astype(bool)
        & (out["low"] <= out["orb_high"] * 1.001)
        & (close > out["orb_high"])
    )
    retested_orb_low = (
        broke_orb_low.rolling(5, min_periods=1).max().astype(bool)
        & (out["high"] >= out["orb_low"] * 0.999)
        & (close < out["orb_low"])
    )

    long_trigger = (broke_orb_high | retested_orb_high) & (out["ut_buy"] | (out["ut_dir"] == 1))
    short_trigger = (broke_orb_low | retested_orb_low) & (out["ut_sell"] | (out["ut_dir"] == -1))

    out["long_signal"] = (
        long_trigger
        & out["hma_rising"]
        & out["rvol_ok"]
        & out["orb_range_ok"]
        & mapo_long_gate
        & htf_long_ok
    )
    out["short_signal"] = (
        short_trigger
        & out["hma_falling"]
        & out["rvol_ok"]
        & out["orb_range_ok"]
        & mapo_short_gate
        & htf_short_ok
    )

    out["scale_out_long"] = (out["ut_dir"] == 1) & (out["mapo_breadth"] > 80.0) & out["mapo_prox_rising"]
    out["scale_out_short"] = (out["ut_dir"] == -1) & (out["mapo_breadth"] < 20.0) & out["mapo_prox_rising"]

    return out


def paper_trade_entry_gate(row: dict, risk_usd: float = 100.0, rr_ratio: float = 2.0) -> dict | None:
    """
    Converts an evaluated signal row (from evaluate_confluence_pipeline) into a paper order
    only when long_signal or short_signal is True.
    """
    direction = row.get("direction")
    if direction is None:
        if row.get("long_signal"):
            direction = "LONG"
        elif row.get("short_signal"):
            direction = "SHORT"
        else:
            return None

    if direction not in ("LONG", "SHORT"):
        return None
    if direction == "LONG" and not row.get("long_signal", True):
        return None
    if direction == "SHORT" and not row.get("short_signal", True):
        return None

    entry = float(row["close"])
    atr_val = max(float(row.get("atr14") or row.get("atr") or 0.0), entry * 0.002)
    stop_dist = 1.5 * atr_val
    if direction == "LONG":
        stop_loss = entry - stop_dist
        take_profit = entry + stop_dist * rr_ratio
    else:
        stop_loss = entry + stop_dist
        take_profit = entry - stop_dist * rr_ratio

    score = float(row.get("score") if row.get("score") is not None else row.get("mapo_breadth", 50.0))
    return {
        "symbol_tf": row.get("symbol_tf", "UNKNOWN_5m"),
        "side": "BUY" if direction == "LONG" else "SELL",
        "direction": direction,
        "entry_price": entry,
        "stop_loss": round(stop_loss, 8),
        "take_profit": round(take_profit, 8),
        "quantity": round(risk_usd / stop_dist, 6),
        "signal_score": score,
        "mapo_breadth": float(row.get("mapo_breadth", 50.0)),
        "htf_mapo_breadth": float(row.get("htf_mapo_breadth", 50.0)),
        "scale_out": bool(row.get("scale_out_long") or row.get("scale_out_short")),
        "status": "OPEN",
    }


from dataclasses import dataclass as _dataclass


@_dataclass
class SignalConfig:
    hma_len: int = 21
    ut_atr_period: int = 10
    ut_key: float = 1.75
    rvol_min: float = 1.3
    min_bars_since_open: int = 9
    session_start: str = "00:00"
    orb_end: str = "00:30"
    risk_usd: float = 100.0
    rr_ratio: float = 2.0


def scan_symbols_fast(market_data: dict, cfg: SignalConfig | None = None) -> list[dict]:
    cfg = cfg or SignalConfig()
    signals: list[dict] = []
    for sym, df in (market_data or {}).items():
        if df is None or len(df) < 25:
            continue
        scored = evaluate_confluence_pipeline(
            df,
            hma_len=cfg.hma_len,
            ut_atr_period=cfg.ut_atr_period,
            ut_key=cfg.ut_key,
            rvol_min=cfg.rvol_min,
            min_bars_since_open=cfg.min_bars_since_open,
            session_start=cfg.session_start,
            orb_end=cfg.orb_end,
        )
        latest = scored.iloc[-1].to_dict()
        direction = "LONG" if latest.get("long_signal") else ("SHORT" if latest.get("short_signal") else None)
        if direction:
            latest["symbol"] = sym
            latest["symbol_tf"] = f"{str(sym).replace('/', '_')}_5m"
            latest["direction"] = direction
            signals.append(latest)
    return signals


def fast_scanner_5m_15m(
    data_5m: dict,
    data_15m: dict | None = None,
    cfg: SignalConfig | None = None,
) -> pd.DataFrame:
    cfg = cfg or SignalConfig()
    rows: list[dict] = []
    for sym, df5 in (data_5m or {}).items():
        if df5 is None or len(df5) < 25:
            continue
        df15 = (data_15m or {}).get(sym)
        scored = evaluate_confluence_pipeline(
            df5,
            df_htf=df15,
            hma_len=cfg.hma_len,
            ut_atr_period=cfg.ut_atr_period,
            ut_key=cfg.ut_key,
            rvol_min=cfg.rvol_min,
            min_bars_since_open=cfg.min_bars_since_open,
            session_start=cfg.session_start,
            orb_end=cfg.orb_end,
        )
        latest = scored.iloc[-1].to_dict()
        direction = "LONG" if latest.get("long_signal") else ("SHORT" if latest.get("short_signal") else None)
        latest["symbol"] = sym
        latest["symbol_tf"] = f"{str(sym).replace('/', '_')}_5m"
        latest["direction"] = direction
        order = paper_trade_entry_gate(latest, risk_usd=cfg.risk_usd, rr_ratio=cfg.rr_ratio) if direction else None
        if order:
            rows.append({**latest, **order})
    return pd.DataFrame(rows)
