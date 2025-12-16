"""
Support and Resistance Breakout Strategy
========================================

Purpose
-------
Implements a breakout strategy based on confirmed Support and Resistance (S/R) levels.
Identifies key levels that have been tested multiple times and enters on high-volume breaks.

Strategy Summary
----------------
- Indicators:
    - Price Levels (N-day High/Low).
    - Volume (20-day SMA).
    - 50-period EMA (Trend/Exit filter).
- Logic:
    1. Identify Resistance: Highest High over lookback period (default 60).
    2. Confirm Resistance: At least 2 touches (High within 1% of Max) in the period.
    3. Identify Support: Lowest Low over lookback period.
    4. Confirm Support: At least 2 touches (Low within 1% of Min) in the period.
- Entry:
    - Long: Close > Confirmed Resistance AND Volume > 1.2 * Avg Volume.
    - Short: Close < Confirmed Support AND Volume > 1.2 * Avg Volume.
- Stop Loss:
    - Long: 1% below the Breakout Level (Resistance).
    - Short: 1% above the Breakout Level (Support).
- Take Profit:
    - Target 1: 1.5x Risk (50% exit).
    - Target 2: Projected Range (Resistance - Support) added to breakout.
- Exits:
    - Stop Loss hit.
    - Targets hit.
    - Fakeout: Price closes back inside the range (below Res for long, above Sup for short).
    - EMA Break: Price crosses 50 EMA against the trade.

Parameters
----------
- `lookback`: 60 (Days to identify S/R)
- `touch_tolerance`: 0.01 (1% range to count as a "test")
- `min_touches`: 2
- `vol_multiplier`: 1.2
- `sl_buffer`: 0.01
- `tp1_ratio`: 1.5
- `ema_period`: 50

Example Usage
-------------
>>> import pandas as pd
>>> import importlib
>>> strategy_module = importlib.import_module("src.strategy.4_SupportResistanceBreakoutStrategy")
>>> SRStrategy = strategy_module.SupportResistanceBreakoutStrategy
>>> StrategyParameters = strategy_module.StrategyParameters
>>> df = pd.read_csv("./data/NSEI_5y_1d.csv")
>>> df.columns = [c.lower() for c in df.columns]
>>> df = df.sort_values("date").reset_index(drop=True)
>>> params = StrategyParameters()
>>> strat = SRStrategy(params)
>>> result = strat.backtest(df)
>>> print(f"PnL: {result['pnl']:.2f}, Trades: {len(result['trades'])}")
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from ta.trend import EMAIndicator


@dataclass
class StrategyParameters:
    """Configurable parameters for the strategy."""
    lookback: int = 60
    touch_tolerance: float = 0.01
    min_touches: int = 2
    vol_multiplier: float = 1.2
    sl_buffer: float = 0.01
    tp1_ratio: float = 1.5
    ema_period: int = 50


@dataclass
class Trade:
    """A single trade record."""
    direction: str
    entry_index: int
    entry_price: float
    breakout_level: float
    support_level_at_entry: float  # Used for Range projection
    stop_loss: float
    tp1_price: float
    tp2_price: float
    size_remaining: float = 1.0
    exit_index: Optional[int] = None
    exit_price_avg: float = 0.0
    pnl: float = 0.0
    status: str = "open"
    exit_reason: str = ""
    
    # Internal tracking
    _tp1_hit: bool = False
    _tp1_exit_price: float = 0.0


class SupportResistanceBreakoutStrategy:
    """
    Implementation of the S/R Breakout Strategy.
    """

    def __init__(self, params: StrategyParameters):
        self.params = params

    def backtest(self, df: pd.DataFrame) -> Dict[str, Union[float, List[Trade]]]:
        """
        Run the strategy on a DataFrame.
        """
        req_cols = ["open", "high", "low", "close"]
        if not all(c in df.columns for c in req_cols):
            raise ValueError(f"DataFrame must contain columns: {req_cols}")

        data = df.copy()
        
        # Handle optional volume
        if "volume" not in data.columns:
             # Create dummy volume if missing (prevents crash, though strategy relies on it)
             # Ideally strategy should warn, but for now we assume neutral volume
             data["volume"] = 1.0
             # Or better: raise error if volume is CRITICAL? 
             # The strategy says "High Volume...". If no volume, we can't trade.
             # However, previous strategies allowed missing volume. 
             # Let's set it to nan and handle it? Or just fill with 1s and disable filter?
             # Let's assume user wants to run it even if data is partial.
             # But for Breakout, Volume is key. 
             # We will create synthetic volume to allow code to run, but no trades will trigger if we check > avg.
             # Actually, if we set vol=1 and avg=1, multiplier 1.2 => 1 > 1.2 is False. So no trades. Correct.
             data["volume"] = 0.0

        # Compute Indicators
        # 1. 50 EMA
        ema = EMAIndicator(close=data["close"], window=self.params.ema_period)
        data["ema"] = ema.ema_indicator()
        
        # 2. Volume SMA (20)
        data["vol_sma"] = data["volume"].rolling(window=20).mean()

        trades: List[Trade] = []
        active_trade: Optional[Trade] = None

        # Pre-calculate Rolling Max/Min for efficiency? 
        # Actually, counting touches is complex with rolling. 
        # We will loop. To optimize, we can use rolling max/min, then check touches only if breakout.
        
        # Rolling stats
        data["roll_max"] = data["high"].rolling(window=self.params.lookback).max().shift(1) # Prev N days
        data["roll_min"] = data["low"].rolling(window=self.params.lookback).min().shift(1)
        
        start_idx = max(self.params.lookback, self.params.ema_period)
        
        for i in range(start_idx, len(data)):
            curr = data.iloc[i]
            
            close = curr["close"]
            high = curr["high"]
            low = curr["low"]
            vol = curr["volume"]
            vol_avg = curr["vol_sma"]
            curr_ema = curr["ema"]
            
            # Potential Levels (from previous candle to avoid look-ahead bias if we used current)
            # We already shifted roll_max/min by 1
            res_level = curr["roll_max"]
            sup_level = curr["roll_min"]
            
            # -----------------------------------------------------------
            # Manage Active Trade
            # -----------------------------------------------------------
            if active_trade:
                t = active_trade
                
                # 1. Check Stop Loss
                sl_hit = False
                exit_p = 0.0
                
                if t.direction == "long":
                    if low <= t.stop_loss:
                        sl_hit = True
                        exit_p = t.stop_loss
                else:
                    if high >= t.stop_loss:
                        sl_hit = True
                        exit_p = t.stop_loss

                if sl_hit:
                    self._close_trade(t, exit_p, i, "stop_loss")
                    active_trade = None
                    continue

                # 2. Check Exits (Fakeout or EMA Break)
                # Fakeout: Close back inside range
                fakeout = False
                if t.direction == "long":
                    # Breakout was above res_level. If close < res_level (breakout_level)
                    # Use the specific level recorded at entry
                    if close < t.breakout_level:
                        fakeout = True
                else:
                    if close > t.breakout_level:
                        fakeout = True
                
                if fakeout:
                    self._close_trade(t, close, i, "fakeout_retrace")
                    active_trade = None
                    continue

                # EMA Break
                # Exit when a key moving average is broken (e.g., the 50-period EMA)
                ema_exit = False
                if t.direction == "long":
                    if close < curr_ema:
                        ema_exit = True
                else:
                    if close > curr_ema:
                        ema_exit = True
                
                if ema_exit:
                    self._close_trade(t, close, i, "ema_break")
                    active_trade = None
                    continue

                # 3. Check TP1
                if not t._tp1_hit:
                    tp1_hit = False
                    if t.direction == "long":
                        if high >= t.tp1_price:
                            tp1_hit = True
                            exec_p = t.tp1_price
                    else:
                        if low <= t.tp1_price:
                            tp1_hit = True
                            exec_p = t.tp1_price
                    
                    if tp1_hit:
                        t._tp1_hit = True
                        t._tp1_exit_price = exec_p
                        t.size_remaining = 0.5
                
                # 4. Check TP2
                tp2_hit = False
                if t.direction == "long":
                    if high >= t.tp2_price:
                        tp2_hit = True
                        exit_p = t.tp2_price
                else:
                    if low <= t.tp2_price:
                        tp2_hit = True
                        exit_p = t.tp2_price
                
                if tp2_hit:
                    self._close_trade(t, exit_p, i, "take_profit_2")
                    active_trade = None
                    continue

            # -----------------------------------------------------------
            # Check Entries (Only if no active trade)
            # -----------------------------------------------------------
            if active_trade is None:
                if pd.isna(res_level) or pd.isna(sup_level):
                    continue

                # Volume Check
                is_high_vol = vol > (vol_avg * self.params.vol_multiplier)
                if not is_high_vol:
                    continue

                # Breakout Check
                # Long: Close > Resistance
                if close > res_level:
                    # Confirm Resistance Touches
                    # Slice previous window
                    window = data.iloc[i - self.params.lookback : i]
                    # Count highs within 1% of res_level
                    touches = ((window["high"] >= res_level * (1 - self.params.touch_tolerance)) & 
                               (window["high"] <= res_level * (1 + self.params.touch_tolerance))).sum()
                    
                    if touches >= self.params.min_touches:
                        # Entry
                        sl_price = res_level * (1 - self.params.sl_buffer)
                        risk = close - sl_price
                        
                        range_height = res_level - sup_level
                        tp1 = close + (risk * self.params.tp1_ratio)
                        tp2 = close + range_height
                        
                        active_trade = Trade(
                            direction="long",
                            entry_index=i,
                            entry_price=close,
                            breakout_level=res_level,
                            support_level_at_entry=sup_level,
                            stop_loss=sl_price,
                            tp1_price=tp1,
                            tp2_price=tp2
                        )
                        trades.append(active_trade)
                        continue

                # Breakdown Check
                # Short: Close < Support
                if close < sup_level:
                    # Confirm Support Touches
                    window = data.iloc[i - self.params.lookback : i]
                    # Count lows within 1% of sup_level
                    touches = ((window["low"] <= sup_level * (1 + self.params.touch_tolerance)) & 
                               (window["low"] >= sup_level * (1 - self.params.touch_tolerance))).sum()
                    
                    if touches >= self.params.min_touches:
                        # Entry
                        sl_price = sup_level * (1 + self.params.sl_buffer)
                        risk = sl_price - close
                        
                        range_height = res_level - sup_level
                        tp1 = close - (risk * self.params.tp1_ratio)
                        tp2 = close - range_height
                        
                        active_trade = Trade(
                            direction="short",
                            entry_index=i,
                            entry_price=close,
                            breakout_level=sup_level,
                            support_level_at_entry=res_level, # Not strictly support, but upper bound of range
                            stop_loss=sl_price,
                            tp1_price=tp1,
                            tp2_price=tp2
                        )
                        trades.append(active_trade)
                        continue

        # Close at end
        if active_trade:
            self._close_trade(active_trade, data.iloc[-1]["close"], len(data)-1, "end_of_data")

        # Stats
        total_pnl = sum(t.pnl for t in trades)
        wins = len([t for t in trades if t.pnl > 0])
        losses = len([t for t in trades if t.pnl <= 0])

        return {
            "pnl": total_pnl,
            "trades": trades,
            "wins": wins,
            "losses": losses
        }

    def _close_trade(self, t: Trade, exit_price: float, idx: int, reason: str):
        """Helper to close trade and calculate final PnL."""
        if t._tp1_hit:
            # 50% at TP1, 50% at Exit Price
            t.exit_price_avg = (0.5 * t._tp1_exit_price) + (0.5 * exit_price)
            
            pnl_1 = (t._tp1_exit_price - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1) * 0.5
            pnl_2 = (exit_price - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1) * 0.5
            t.pnl = pnl_1 + pnl_2
        else:
            t.exit_price_avg = exit_price
            t.pnl = (exit_price - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1)
            
        t.status = "closed"
        t.exit_index = idx
        t.exit_reason = reason
