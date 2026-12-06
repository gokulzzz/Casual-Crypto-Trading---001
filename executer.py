"""CCXT execution adapter. Paper mode is default; live orders require opt-in."""
import json
import os
import threading
import time
import uuid

import ccxt


class CCXTExecutor:
    def __init__(self, exchange_id=None, state_path=None):
        self.exchange_id = (exchange_id or os.getenv("CRYPTO_EXCHANGE", "binance")).lower()
        self.mode = os.getenv("EXECUTION_MODE", "paper").strip().lower()
        self.live_enabled = os.getenv("LIVE_TRADING_ENABLED", "0").strip().lower() in {"1", "true", "yes"}
        self.market_type = os.getenv("EXECUTION_MARKET_TYPE", "swap").lower()
        self.state_path = state_path or os.path.join(os.path.dirname(__file__), "execution_state.json")
        self.lock = threading.RLock()
        self.exchange = None
        self.positions = {}
        self._in_flight_exits = set()
        try:
            with open(self.state_path, encoding="utf-8") as handle:
                self.positions = json.load(handle).get("positions", {})
        except Exception:
            pass

    def _get_exchange(self):
        if not self.live_enabled:
            raise RuntimeError("Live execution is disabled; set LIVE_TRADING_ENABLED=1 to opt in")
        with self.lock:
            if self.exchange is None:
                key = (os.getenv("CRYPTO_API_KEY") or "").strip()
                secret = (os.getenv("CRYPTO_API_SECRET") or "").strip()
                if "\\n" in secret and "-----BEGIN" in secret:
                    secret = secret.replace("\\n", "\n")
                if not key or not secret:
                    raise RuntimeError("CRYPTO_API_KEY and CRYPTO_API_SECRET are required for live execution")
                exchange_id = (os.getenv("EXECUTION_EXCHANGE") or self.exchange_id).strip().lower()
                cls = getattr(ccxt, exchange_id)
                ex = cls({
                    "apiKey": key,
                    "secret": secret,
                    "enableRateLimit": True,
                    "timeout": 15000,
                    "adjustForTimeDifference": True,
                    "options": {
                        "defaultType": self.market_type,
                        "adjustForTimeDifference": True,
                        "fetchCurrencies": False,
                    },
                })
                try:
                    ex.load_time_difference()
                except Exception:
                    pass
                try:
                    ex.load_markets()
                except Exception:
                    pass
                self.exchange = ex
            return self.exchange

    def _round_amount(self, exchange, symbol, quantity):
        qty = float(quantity or 0.0)
        if qty <= 0:
            return 0.0
        try:
            rounded = float(exchange.amount_to_precision(symbol, qty))
            return rounded if rounded > 0 else 0.0
        except Exception:
            return round(qty, 6)

    def _persist(self, record):
        with self.lock:
            state = {
                "updated_at": time.time(),
                "last_order": record,
                "positions": self.positions,
            }
            tmp = self.state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(state, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.state_path)

    def execute_entry(self, symbol, direction, quantity, *, order_type="market", price=None,
                      stop=None, target=None, signal_horizon=None, score=None, min_score=None,
                      confidence=None, min_confidence=None):
        horizon = str(signal_horizon or "").lower()
        allowed_horizons = {
            x.strip().lower()
            for x in os.getenv("EXECUTION_HORIZONS", "4h,1d,15m,5m").split(",")
            if x.strip()
        }
        if horizon not in allowed_horizons:
            raise ValueError(f"Live entry requires an allowed horizon; got {signal_horizon!r}")
        direction = str(direction or "").upper()
        if direction not in {"LONG", "SHORT"}:
            raise ValueError("Live entry direction must be LONG or SHORT")
        horizon_key = horizon.upper()
        required_score = float(
            min_score if min_score is not None else os.getenv(f"EXECUTION_{horizon_key}_MIN_SCORE", 45.0)
        )
        required_confidence = float(
            min_confidence
            if min_confidence is not None
            else os.getenv(f"EXECUTION_{horizon_key}_MIN_CONFIDENCE", 0.70)
        )
        if (
            score is None
            or abs(float(score)) < max(25.0, required_score)
            or confidence is None
            or float(confidence) < required_confidence
        ):
            raise ValueError(f"Live entry requires a qualifying {horizon} signal, score, and confidence")
        if self.mode != "live":
            return {
                "mode": "paper",
                "status": "simulated",
                "symbol": symbol,
                "direction": direction,
                "signal_horizon": horizon,
                "score": float(score),
                "confidence": float(confidence),
            }
        exchange = self._get_exchange()
        if self.market_type not in {"swap", "future"} and direction == "SHORT":
            return {
                "mode": "live",
                "status": "skipped_spot_short",
                "symbol": symbol,
                "direction": direction,
            }
        if self.market_type in {"swap", "future"} and ":" not in symbol and "/" in symbol:
            base, quote = symbol.split("/", 1)
            symbol = f"{base}/{quote}:{quote}"
        adj_qty = self._round_amount(exchange, symbol, quantity)
        if adj_qty <= 0:
            raise ValueError(f"Rounded order quantity is zero for {symbol} (raw={quantity})")
        side = "buy" if direction == "LONG" else "sell"
        order = exchange.create_order(symbol, order_type, side, adj_qty, price)
        record = {
            "id": uuid.uuid4().hex,
            "symbol": symbol,
            "side": side,
            "direction": direction.upper(),
            "quantity": adj_qty,
            "stop": stop,
            "target": target,
            "signal_horizon": horizon,
            "score": float(score),
            "confidence": float(confidence),
            "exchange_order": order,
            "status": "submitted",
        }
        with self.lock:
            self.positions[record["id"]] = record
        self._persist(record)
        return record

    def execute_exit(self, symbol, direction, quantity, *, reduce_only=True):
        base_sym = str(symbol).split(":", 1)[0]
        if self.mode != "live":
            with self.lock:
                for k, pos in list(self.positions.items()):
                    if pos["symbol"].split(":", 1)[0] == base_sym:
                        self.positions.pop(k, None)
            return {"mode": "paper", "status": "simulated", "symbol": symbol}

        with self.lock:
            if base_sym in self._in_flight_exits:
                return {"mode": "live", "status": "already_exiting", "symbol": symbol}
            self._in_flight_exits.add(base_sym)

        try:
            exchange = self._get_exchange()
            target_sym = symbol
            matched_qty = quantity
            with self.lock:
                for pos in self.positions.values():
                    if pos["symbol"].split(":", 1)[0] == base_sym:
                        target_sym = pos["symbol"]
                        matched_qty = pos.get("quantity") or quantity
                        break
            adj_qty = self._round_amount(exchange, target_sym, matched_qty)
            if adj_qty <= 0:
                return {"mode": "live", "status": "skipped_zero_qty", "symbol": target_sym}
            side = "sell" if direction.upper() == "LONG" else "buy"
            params = {"reduceOnly": True} if reduce_only and self.market_type in {"swap", "future"} else {}
            order = exchange.create_order(target_sym, "market", side, adj_qty, None, params)
            record = {
                "id": uuid.uuid4().hex,
                "symbol": target_sym,
                "side": side,
                "quantity": adj_qty,
                "exchange_order": order,
                "status": "exit_submitted",
            }
            with self.lock:
                for key, pos in list(self.positions.items()):
                    if pos["symbol"].split(":", 1)[0] == base_sym:
                        self.positions.pop(key, None)
            self._persist(record)
            return record
        finally:
            with self.lock:
                self._in_flight_exits.discard(base_sym)

    def manage_tick(self, symbol, price):
        """Close tracked live positions when configured stop or target trades."""
        with self.lock:
            positions = list(self.positions.values())
        for pos in positions:
            if pos["symbol"].split(":", 1)[0] != symbol:
                continue
            direction = pos["direction"]
            stop, target = pos.get("stop"), pos.get("target")
            hit_stop = stop is not None and (price <= stop if direction == "LONG" else price >= stop)
            hit_target = target is not None and (price >= target if direction == "LONG" else price <= target)
            if hit_stop or hit_target:
                return self.execute_exit(pos["symbol"], direction, pos["quantity"])
        return None


# --- SVMKR_UT_HMA_ORB + LuxAlgo MAPO Paper Trade Hook ---
def build_svmkr_mapo_paper_order(row: dict, risk_usd: float = 100.0, rr_ratio: float = 2.0):
    direction = row.get("direction")
    if direction not in ("LONG", "SHORT"):
        return None
    entry = float(row["close"])
    atr = max(float(row.get("atr") or 0.0), entry * 0.002)
    stop_dist = 1.5 * atr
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
        "signal_score": row.get("score", 0.0),
        "mapo_osc": row.get("mapo_osc", 0.0),
        "status": "OPEN",
    }


# --- 5m + 15m SVMKR_UT_HMA_ORB & LuxAlgo MAPO Paper Trade Runner ---
try:
    import json as _json
    from pathlib import Path as _Path
    from svmkr_mapo_indicators import paper_trade_entry_gate as _entry_gate

    def execute_5m_15m_paper_trades(scan_df, trades_file: str = "paper_trades.json", risk_usd: float = 100.0, rr_ratio: float = 2.0):
        if scan_df is None or getattr(scan_df, "empty", True):
            return []
        tpath = _Path(trades_file)
        trades = _json.loads(tpath.read_text(encoding="utf-8")) if tpath.exists() else []
        if not isinstance(trades, list):
            trades = []
        created = []
        for row in scan_df.to_dict(orient="records"):
            order = _entry_gate(row, risk_usd=risk_usd, rr_ratio=rr_ratio)
            if order is not None:
                trades.append(order)
                created.append(order)
        if created:
            tpath.write_text(_json.dumps(trades, indent=2), encoding="utf-8")
        return created
except ImportError:
    pass
