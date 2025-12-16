"""
Bollinger Bands Reversal Strategy
=================================

Purpose
-------
Implements a mean-reversion strategy using Bollinger Bands and RSI. Captures reversals
when price extends beyond the bands and returns inside, confirmed by extreme RSI levels.

Strategy Summary
----------------
- Indicators: Bollinger Bands (20, 2), RSI (14).
- Entry:
    - Long:
        1. Setup: Price closes below Lower Band.
        2. Confirmation: Next candle closes back inside the bands (Close > Lower Band).
        3. Filter: RSI < 30 on the Setup candle (Oversold).
    - Short:
        1. Setup: Price closes above Upper Band.
        2. Confirmation: Next candle closes back inside the bands (Close < Upper Band).
        3. Filter: RSI > 70 on the Setup candle (Overbought).
- Stop Loss:
    - 1.5% beyond the Entry candle's Low (for Long) or High (for Short).
- Take Profit:
    - Target 1: Middle Band (SMA 20) - 50% exit.
    - Target 2: Opposite Band (Upper for Long, Lower for Short) - 50% exit.
- Exits:
    - Stop Loss hit.
    - Targets hit.
    - Manual close if Price crosses Middle Band aggressively against trade (optional, handled by TP1 usually).

Parameters
----------
- `bb_window`: 20
- `bb_std`: 2.0
- `rsi_window`: 14
- `rsi_overbought`: 70
- `rsi_oversold`: 30
- `sl_buffer`: 0.015 (1.5%)

Example Usage
-------------
>>> import pandas as pd
>>> import importlib
>>> strategy_module = importlib.import_module("src.strategy.3_BollingerReversalStrategy")
>>> BollingerReversalStrategy = strategy_module.BollingerReversalStrategy
>>> StrategyParameters = strategy_module.StrategyParameters
>>> df = pd.read_csv("./data/NSEI_5y_1d.csv")
>>> df.columns = [c.lower() for c in df.columns]
>>> df = df.sort_values("date").reset_index(drop=True)
>>> params = StrategyParameters()
>>> strat = BollingerReversalStrategy(params)
>>> result = strat.backtest(df)
>>> print(f"PnL: {result['pnl']:.2f}, Trades: {len(result['trades'])}")
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import pandas as pd
from ta.volatility import BollingerBands
from ta.momentum import RSIIndicator


@dataclass
class StrategyParameters:
    """Configurable parameters for the strategy."""
    bb_window: int = 20
    bb_std: float = 2.0
    rsi_window: int = 14
    rsi_overbought: float = 70
    rsi_oversold: float = 30
    sl_buffer: float = 0.015  # 1.5%


@dataclass
class Trade:
    """A single trade record."""
    direction: str
    entry_index: int
    entry_price: float
    stop_loss: float
    size_remaining: float = 1.0
    exit_index: Optional[int] = None
    exit_price_avg: float = 0.0
    pnl: float = 0.0
    status: str = "open"
    exit_reason: str = ""
    
    # Internal tracking
    _tp1_hit: bool = False
    _tp1_exit_price: float = 0.0


class BollingerReversalStrategy:
    """
    Implementation of the Bollinger Bands Reversal Strategy.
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

        # Compute Indicators
        bb = BollingerBands(close=data["close"], window=self.params.bb_window, window_dev=self.params.bb_std)
        data["bb_high"] = bb.bollinger_hband()
        data["bb_low"] = bb.bollinger_lband()
        data["bb_mid"] = bb.bollinger_mavg()
        
        rsi = RSIIndicator(close=data["close"], window=self.params.rsi_window)
        data["rsi"] = rsi.rsi()

        trades: List[Trade] = []
        active_trade: Optional[Trade] = None

        # Iterate
        start_idx = self.params.bb_window
        
        for i in range(start_idx, len(data)):
            curr = data.iloc[i]
            prev = data.iloc[i - 1]
            
            close = curr["close"]
            high = curr["high"]
            low = curr["low"]
            
            # Indicators
            bb_h = curr["bb_high"]
            bb_l = curr["bb_low"]
            bb_m = curr["bb_mid"]
            
            # Previous Indicators (for Setup check)
            prev_close = prev["close"]
            prev_bb_h = prev["bb_high"]
            prev_bb_l = prev["bb_low"]
            prev_rsi = prev["rsi"]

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

                # 2. Check TP1 (Middle Band)
                # Dynamic target: Middle Band changes every candle.
                # We check if Price touches current BB Mid.
                if not t._tp1_hit:
                    tp1_hit = False
                    exec_p = 0.0
                    
                    if t.direction == "long":
                        if high >= bb_m:
                            tp1_hit = True
                            exec_p = bb_m
                    else:
                        if low <= bb_m:
                            tp1_hit = True
                            exec_p = bb_m
                    
                    if tp1_hit:
                        t._tp1_hit = True
                        t._tp1_exit_price = exec_p
                        t.size_remaining = 0.5
                
                # 3. Check TP2 (Opposite Band)
                # Dynamic target: Opposite Band changes every candle.
                tp2_hit = False
                exit_p = 0.0
                
                if t.direction == "long":
                    # Target is Upper Band
                    if high >= bb_h:
                        tp2_hit = True
                        exit_p = bb_h
                else:
                    # Target is Lower Band
                    if low <= bb_l:
                        tp2_hit = True
                        exit_p = bb_l
                
                if tp2_hit:
                    self._close_trade(t, exit_p, i, "take_profit_2")
                    active_trade = None
                    continue

            # -----------------------------------------------------------
            # Check Entries (Only if no active trade)
            # -----------------------------------------------------------
            if active_trade is None:
                # Long Entry
                # 1. Setup: Prev Close < Prev Lower Band
                # 2. Filter: Prev RSI < Oversold
                # 3. Confirm: Curr Close > Curr Lower Band (Inside)
                
                setup_long = (prev_close < prev_bb_l) and (prev_rsi < self.params.rsi_oversold)
                confirm_long = close > bb_l
                
                if setup_long and confirm_long:
                    # SL: 1.5% below Entry Candle Low
                    sl_price = low * (1 - self.params.sl_buffer)
                    
                    active_trade = Trade(
                        direction="long",
                        entry_index=i,
                        entry_price=close,
                        stop_loss=sl_price
                    )
                    trades.append(active_trade)
                    continue

                # Short Entry
                # 1. Setup: Prev Close > Prev Upper Band
                # 2. Filter: Prev RSI > Overbought
                # 3. Confirm: Curr Close < Curr Upper Band (Inside)
                
                setup_short = (prev_close > prev_bb_h) and (prev_rsi > self.params.rsi_overbought)
                confirm_short = close < bb_h
                
                if setup_short and confirm_short:
                    # SL: 1.5% above Entry Candle High
                    sl_price = high * (1 + self.params.sl_buffer)
                    
                    active_trade = Trade(
                        direction="short",
                        entry_index=i,
                        entry_price=close,
                        stop_loss=sl_price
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
