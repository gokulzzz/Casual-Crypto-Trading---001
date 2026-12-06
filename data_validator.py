"""Validation for normalized crypto OHLCV candle frames.

Invalid candles are removed and recorded in ``DataFrame.attrs['validation']``.
The detector only compares a candle with prior observations, so it cannot
silently use later prices to decide whether an earlier candle was unusual.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class DataValidator:
    @staticmethod
    def validate_candles(candles: pd.DataFrame, *, flash_return_pct: float = 25.0) -> pd.DataFrame:
        if candles is None or candles.empty:
            return candles
        required = ("Open", "High", "Low", "Close", "Volume")
        missing = [c for c in required if c not in candles.columns]
        if missing:
            raise ValueError(f"candle frame missing columns: {', '.join(missing)}")
        out = candles.copy()
        out[list(required)] = out[list(required)].apply(pd.to_numeric, errors="coerce")
        finite = np.isfinite(out[list(required)]).all(axis=1)
        positive = (out[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
        coherent = (out["High"] >= out[["Open", "Low", "Close"]].max(axis=1)) & (
            out["Low"] <= out[["Open", "High", "Close"]].min(axis=1))
        nonzero_volume = out["Volume"] > 0
        bad_structure = ~(finite & positive & coherent & nonzero_volume)
        prior_close = out["Close"].shift(1)
        returns = (out["Close"] / prior_close - 1).abs()
        # A fixed absolute ceiling catches severe dislocations; a prior-only
        # rolling robust threshold adapts to the instrument's recent regime.
        prior = returns.shift(1)
        med = prior.rolling(200, min_periods=30).median()
        mad = (prior - med).abs().rolling(200, min_periods=30).median()
        robust_limit = (med + 12 * 1.4826 * mad).clip(lower=flash_return_pct / 100)
        flash = returns > robust_limit
        rejected = {"structure_or_zero_volume": int(bad_structure.sum()),
                    "flash_crash": int(flash.sum())}
        result = out.loc[~(bad_structure | flash)].copy()
        result.attrs["validation"] = rejected
        return result
