from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .config import BotConfig

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


@dataclass
class Tick:
    bid: float
    ask: float


class MT5Client:
    def __init__(self, config: BotConfig) -> None:
        self.config = config

    def _ensure_mt5_available(self) -> None:
        if mt5 is None:
            raise RuntimeError(
                "MetaTrader5 package is not available in this environment. "
                "Run live trading on Windows with MT5 installed."
            )

    def _timeframe_enum(self) -> dict[str, int]:
        self._ensure_mt5_available()
        return {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
        }

    def connect(self) -> None:
        self._ensure_mt5_available()
        ok = mt5.initialize(path=self.config.mt5.terminal_path)
        if not ok:
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

        logged = mt5.login(
            login=self.config.mt5.login,
            password=self.config.mt5.password,
            server=self.config.mt5.server,
        )
        if not logged:
            raise RuntimeError(f"MT5 login failed: {mt5.last_error()}")

        selected = mt5.symbol_select(self.config.trading.symbol, True)
        if not selected:
            raise RuntimeError(f"Failed to select symbol {self.config.trading.symbol}: {mt5.last_error()}")

    def shutdown(self) -> None:
        if mt5 is not None:
            mt5.shutdown()

    def copy_rates(self, count: int) -> pd.DataFrame:
        self._ensure_mt5_available()
        timeframe = self._timeframe_enum()[self.config.trading.timeframe]
        rates = mt5.copy_rates_from_pos(self.config.trading.symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            raise RuntimeError("No rates returned from MT5")
        df = pd.DataFrame(rates)
        return df

    def current_tick(self) -> Tick:
        self._ensure_mt5_available()
        tick = mt5.symbol_info_tick(self.config.trading.symbol)
        if tick is None:
            raise RuntimeError("Failed to get current tick")
        return Tick(bid=float(tick.bid), ask=float(tick.ask))

    def open_positions_count(self) -> int:
        self._ensure_mt5_available()
        positions = mt5.positions_get(symbol=self.config.trading.symbol)
        if positions is None:
            return 0
        my_positions = [p for p in positions if p.magic == self.config.trading.magic_number]
        return len(my_positions)

    def symbol_point(self) -> float:
        self._ensure_mt5_available()
        info = mt5.symbol_info(self.config.trading.symbol)
        if info is None:
            raise RuntimeError("Failed to get symbol info")
        return float(info.point)

    def place_market_order(self, side: str, lot: float, sl: float, tp: float, comment: Optional[str] = None) -> dict:
        self._ensure_mt5_available()
        tick = self.current_tick()

        order_type = mt5.ORDER_TYPE_BUY if side.lower() == "buy" else mt5.ORDER_TYPE_SELL
        price = tick.ask if side.lower() == "buy" else tick.bid

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.config.trading.symbol,
            "volume": lot,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": self.config.trading.deviation,
            "magic": self.config.trading.magic_number,
            "comment": comment or "ML Gold Trader",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }

        result = mt5.order_send(request)
        if result is None:
            raise RuntimeError(f"Order send failed with None result: {mt5.last_error()}")
        return result._asdict()
