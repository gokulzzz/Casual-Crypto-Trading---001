from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd

Direction = Literal["LONG", "SHORT", "FLAT"]

@dataclass
class SignalConfig:
    ut_key_value: float = 6.0
    ut_atr_period: int = 1
    use_heikin_ashi: bool = True
    hma_period: int = 31
    orb_minutes: int = 5
    orb_session_start: str = "10:10"
    orb_session_end: str = "10:15"
    mapo_min_len: int = 5
    mapo_max_len: int = 100
    mapo_smooth: int = 9
    mapo_normalized: bool = True
    mapo_src: str = "close"
    min_signal_abs: float = 0.40

def _wma(series: pd.Series, length: int) -> pd.Series:
    length = max(int(length), 1)
    weights = np.arange(1, length + 1, dtype=float)
    w_sum = weights.sum()
    return series.rolling(length, min_periods=length).apply(
        lambda x: float(np.dot(x, weights) / w_sum), raw=True
    )

def to_heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    ha_close = (o + h + l + c) / 4.0
    ha_open = pd.Series(np.nan, index=df.index, dtype=float)
    if len(df) > 0:
        ha_open.iloc[0] = (o.iloc[0] + c.iloc[0]) / 2.0
        for i in range(1, len(df)):
            ha_open.iloc[i] = (ha_open.iloc[i - 1] + ha_close.iloc[i - 1]) / 2.0
    ha_high = pd.concat([h, ha_open, ha_close], axis=1).max(axis=1)
    ha_low = pd.concat([l, ha_open, ha_close], axis=1).min(axis=1)
    return pd.DataFrame({"open": ha_open, "high": ha_high, "low": ha_low, "close": ha_close}, index=df.index)

def compute_hma(close: pd.Series, length: int = 31) -> pd.Series:
    half_len = max(int(length) // 2, 1)
    sqrt_len = max(int(np.sqrt(length)), 1)
    wma_half = _wma(close, half_len)
    wma_full = _wma(close, length)
    return _wma(2.0 * wma_half - wma_full, sqrt_len)

def compute_atr(df: pd.DataFrame, period: int = 1) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / max(period, 1), adjust=False, min_periods=1).mean()

def compute_ut_bot(df: pd.DataFrame, key_value: float = 6.0, atr_period: int = 1) -> pd.DataFrame:
    close = df["close"].astype(float)
    atr = compute_atr(df, atr_period)
    n_loss = key_value * atr
    trail = np.full(len(close), np.nan, dtype=float)
    pos = np.zeros(len(close), dtype=int)
    c_vals = close.to_numpy()
    loss_vals = n_loss.to_numpy()
    if len(close) > 0:
        first_loss = loss_vals[0] if not np.isnan(loss_vals[0]) else 0.0
        trail[0] = c_vals[0] - first_loss
        pos[0] = 1
    for i in range(1, len(close)):
        prev_trail = trail[i - 1]
        prev_pos = pos[i - 1]
        loss = loss_vals[i] if not np.isnan(loss_vals[i]) else 0.0
        curr_c = c_vals[i]
        prev_c = c_vals[i - 1]
        if curr_c > prev_trail and prev_c > prev_trail:
            new_trail = max(prev_trail, curr_c - loss)
        elif curr_c < prev_trail and prev_c < prev_trail:
            new_trail = min(prev_trail, curr_c + loss)
        elif curr_c > prev_trail:
            new_trail = curr_c - loss
        else:
            new_trail = curr_c + loss
        if prev_c <= prev_trail and curr_c > prev_trail:
            new_pos = 1
        elif prev_c >= prev_trail and curr_c < prev_trail:
            new_pos = -1
        else:
            new_pos = prev_pos
        trail[i] = new_trail
        pos[i] = new_pos
    ut_dir = pd.Series(pos, index=df.index, name="ut_dir")
    return pd.DataFrame(
        {
            "ut_trail": pd.Series(trail, index=df.index),
            "ut_dir": ut_dir,
            "ut_buy": (ut_dir == 1) & (ut_dir.shift(1) != 1),
            "ut_sell": (ut_dir == -1) & (ut_dir.shift(1) != -1),
            "atr": atr,
        },
        index=df.index,
    )

def compute_orb(df: pd.DataFrame, orb_minutes: int = 5, session_start: str = "10:10", session_end: str = "10:15") -> pd.DataFrame:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    if isinstance(df.index, pd.DatetimeIndex):
        hh_mm = df.index.strftime("%H:%M")
        in_session = (hh_mm >= session_start) & (hh_mm <= session_end)
        if in_session.any():
            day_key = df.index.date
            orb_high = high.where(in_session).groupby(day_key).cummax().groupby(day_key).ffill()
            orb_low = low.where(in_session).groupby(day_key).cummin().groupby(day_key).ffill()
        else:
            orb_high = high.rolling(max(orb_minutes // 5, 1), min_periods=1).max().shift(1)
            orb_low = low.rolling(max(orb_minutes // 5, 1), min_periods=1).min().shift(1)
    else:
        orb_high = high.rolling(max(orb_minutes // 5, 1), min_periods=1).max().shift(1)
        orb_low = low.rolling(max(orb_minutes // 5, 1), min_periods=1).min().shift(1)
    orb_dir = np.where(close > orb_high, 1, np.where(close < orb_low, -1, 0))
    return pd.DataFrame({"orb_high": orb_high, "orb_low": orb_low, "orb_dir": pd.Series(orb_dir, index=df.index)}, index=df.index)

def compute_mapo(df: pd.DataFrame, min_len: int = 5, max_len: int = 100, smooth: int = 9, normalized: bool = True, src: str = "close") -> pd.DataFrame:
    col = src if src in df.columns else "close"
    series = df[col].astype(float)
    hi_len = max(int(max_len), 2)
    lo_len = max(int(min_len), 1)
    lengths = np.linspace(lo_len, hi_len, num=12, dtype=int)
    mas = [series.ewm(span=int(l), adjust=False).mean() for l in lengths]
    ma_mat = np.vstack([m.to_numpy() for m in mas])
    spread = np.nanmean(ma_mat[: len(mas) // 2], axis=0) - np.nanmean(ma_mat[len(mas) // 2 :], axis=0)
    raw_osc = pd.Series(spread, index=df.index)

    if normalized:
        roll_min = raw_osc.rolling(hi_len, min_periods=1).min()
        roll_max = raw_osc.rolling(hi_len, min_periods=1).max()
        span = (roll_max - roll_min).replace(0, np.nan)
        # Scale to [-1.0, +1.0] (equivalent to LuxAlgo 0..100 centered at 50)
        unit_osc = (2.0 * (raw_osc - roll_min) / span - 1.0).fillna(0.0).clip(-1.0, 1.0)
    else:
        atr_scale = compute_atr(df, period=max(lo_len, 1)).replace(0, np.nan)
        unit_osc = np.tanh((raw_osc / atr_scale).fillna(0.0))

    smoothed = unit_osc.ewm(span=max(int(smooth), 1), adjust=False).mean().clip(-1.0, 1.0).fillna(0.0)
    mapo_100 = (smoothed + 1.0) * 50.0  # 0..100 LuxAlgo visual scale
    slope = smoothed.diff().fillna(0.0)
    return pd.DataFrame({"mapo_osc": smoothed, "mapo_100": mapo_100, "mapo_slope": slope}, index=df.index)

def evaluate_5m_signal(df: pd.DataFrame, cfg: SignalConfig | None = None) -> pd.DataFrame:
    cfg = cfg or SignalConfig()
    src_df = to_heikin_ashi(df) if cfg.use_heikin_ashi else df
    close = src_df["close"].astype(float)
    ut = compute_ut_bot(src_df, cfg.ut_key_value, cfg.ut_atr_period)
    hma = compute_hma(close, cfg.hma_period)
    hma_dir = np.where(hma > hma.shift(1), 1, np.where(hma < hma.shift(1), -1, 0))
    orb = compute_orb(df, cfg.orb_minutes, cfg.orb_session_start, cfg.orb_session_end)
    mapo = compute_mapo(df, cfg.mapo_min_len, cfg.mapo_max_len, cfg.mapo_smooth, cfg.mapo_normalized, cfg.mapo_src)
    score = (
        0.35 * ut["ut_dir"].astype(float)
        + 0.25 * pd.Series(hma_dir, index=df.index, dtype=float)
        + 0.20 * orb["orb_dir"].astype(float)
        + 0.20 * mapo["mapo_osc"]
    )
    thresh = float(getattr(cfg, "min_signal_abs", 0.40))
    direction = np.where(score >= thresh, "LONG", np.where(score <= -thresh, "SHORT", "FLAT"))
    out = pd.concat([ut, orb, mapo], axis=1)
    out["hma"] = hma
    out["hma_dir"] = hma_dir
    out["signal_score"] = score
    out["direction"] = direction
    return out

def _split_symbol_tf(key: str) -> tuple[str, str] | None:
    if "_" not in key:
        return None
    sym, tf = key.rsplit("_", 1)
    if not sym or not tf:
        return None
    return sym, tf

def fast_scanner_5m_15m(ohlcv_by_key: dict[str, pd.DataFrame], cfg: SignalConfig | None = None) -> pd.DataFrame:
    cfg = cfg or SignalConfig()
    by_symbol: dict[str, dict[str, pd.DataFrame]] = {}
    for key, df in ohlcv_by_key.items():
        parsed = _split_symbol_tf(key)
        if parsed is None:
            continue
        sym, tf = parsed
        by_symbol.setdefault(sym, {})[tf] = df
    rows: list[dict] = []
    for sym, tf_map in sorted(by_symbol.items()):
        df_5m = tf_map.get("5m")
        df_15m = tf_map.get("15m")
        if df_5m is None or df_15m is None or len(df_5m) == 0 or len(df_15m) == 0:
            continue
        ev_5m = evaluate_5m_signal(df_5m, cfg).iloc[-1]
        ev_15m = evaluate_5m_signal(df_15m, cfg).iloc[-1]
        dir_5m = str(ev_5m["direction"])
        dir_15m = str(ev_15m["direction"])
        aligned = dir_5m == dir_15m
        rows.append(
            {
                "symbol": sym,
                "symbol_tf": f"{sym}_5m",
                "direction": dir_5m if aligned else "FLAT",
                "dir_5m": dir_5m,
                "dir_15m": dir_15m,
                "aligned": aligned,
                "score_5m": round(float(ev_5m["signal_score"]), 3),
                "score_15m": round(float(ev_15m["signal_score"]), 3),
                "mapo_5m": round(float(ev_5m["mapo_osc"]), 3),
                "mapo_15m": round(float(ev_15m["mapo_osc"]), 3),
                "close": float(df_5m["close"].iloc[-1]),
                "atr": float(ev_5m["atr"]) if pd.notna(ev_5m["atr"]) else 0.0,
            }
        )
    cols = [
        "symbol", "symbol_tf", "direction", "dir_5m", "dir_15m", "aligned",
        "score_5m", "score_15m", "mapo_5m", "mapo_15m", "close", "atr",
    ]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)

def paper_trade_entry_gate(row: dict, risk_usd: float = 100.0, rr_ratio: float = 2.0, min_stop_pct: float = 0.005) -> dict | None:
    if not row.get("aligned"):
        return None
    direction = row.get("direction")
    if direction not in ("LONG", "SHORT"):
        return None
    entry = float(row["close"])
    if entry <= 0:
        return None
    raw_atr = float(row.get("atr") or 0.0)
    atr_stop = 1.5 * raw_atr if raw_atr > 0 else 0.0
    min_stop = entry * float(min_stop_pct)
    stop_dist = max(atr_stop, min_stop)
    if stop_dist <= 0:
        return None
    if direction == "LONG":
        stop_loss = entry - stop_dist
        take_profit = entry + stop_dist * rr_ratio
    else:
        stop_loss = entry + stop_dist
        take_profit = entry - stop_dist * rr_ratio
    return {
        "symbol_tf": row["symbol_tf"],
        "side": "BUY" if direction == "LONG" else "SELL",
        "direction": direction,
        "entry_price": entry,
        "stop_loss": round(stop_loss, 8),
        "take_profit": round(take_profit, 8),
        "quantity": round(risk_usd / stop_dist, 6),
        "score_5m": row.get("score_5m", 0.0),
        "score_15m": row.get("score_15m", 0.0),
        "mapo_5m": row.get("mapo_5m", 0.0),
        "status": "OPEN",
    }
