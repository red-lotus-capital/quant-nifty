"""
MACD Crossover Strategy (12-26-9)
=================================

Purpose
-------
Implements a momentum-based strategy using the Moving Average Convergence Divergence (MACD)
indicator. Designed to capture trend reversals and momentum shifts with confirmation from
histogram expansion and specific exit rules.

Strategy Summary
----------------
- Indicators: MACD Line (12, 26), Signal Line (9), MACD Histogram.
- Entry:
    - Long: MACD crosses above Signal Line AND Histogram > 0.
      Confirmation: Histogram bars increasing in size (absolute value).
    - Short: MACD crosses below Signal Line AND Histogram < 0.
      Confirmation: Histogram bars increasing in size (absolute value).
- Stop Loss:
    - 1-2% below/above the recent swing low/high established before entry.
- Take Profit:
    - Target 1: 1.5x Risk (50% position).
    - Target 2: 2.5-3x Risk (50% position).
- Exits:
    - Stop Loss hit.
    - Target 1 & 2 hit.
    - Signal Cross: MACD crosses back below/above Signal Line.
    - Divergence: Price makes new high/low but MACD fails to confirm.

Parameters
----------
- `macd_fast`: 12
- `macd_slow`: 26
- `macd_signal`: 9
- `sl_swing_lookback`: 5 (Days to look back for swing low/high)
- `sl_buffer`: 0.01 (1% buffer below swing low)
- `tp1_ratio`: 1.5
- `tp2_ratio`: 2.5

Example Usage
-------------
>>> import pandas as pd
>>> import importlib
>>> strategy_module = importlib.import_module("src.strategy.2_MACDCrossoverStrategy")
>>> MACDCrossoverStrategy = strategy_module.MACDCrossoverStrategy
>>> StrategyParameters = strategy_module.StrategyParameters
>>> df = pd.read_csv("./data/NSEI_5y_1d.csv")
>>> df.columns = [c.lower() for c in df.columns]
>>> df = df.sort_values("date").reset_index(drop=True)
>>> params = StrategyParameters()
>>> strat = MACDCrossoverStrategy(params)
>>> result = strat.backtest(df)
>>> print(f"PnL: {result['pnl']:.2f}, Trades: {len(result['trades'])}")
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import pandas as pd
from ta.trend import MACD


@dataclass
class StrategyParameters:
    """Configurable parameters for the strategy."""
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    sl_swing_lookback: int = 5
    sl_buffer: float = 0.01  # 1%
    tp1_ratio: float = 1.5
    tp2_ratio: float = 2.5


@dataclass
class Trade:
    """A single trade record."""
    direction: str
    entry_index: int
    entry_price: float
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
    # Store entry conditions for divergence check
    _highest_price_since_entry: float = 0.0
    _lowest_price_since_entry: float = 0.0


class MACDCrossoverStrategy:
    """
    Implementation of the MACD Crossover Strategy (12-26-9).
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
        macd = MACD(
            close=data["close"], 
            window_slow=self.params.macd_slow, 
            window_fast=self.params.macd_fast, 
            window_sign=self.params.macd_signal
        )
        
        data["macd_line"] = macd.macd()
        data["macd_signal"] = macd.macd_signal()
        data["macd_hist"] = macd.macd_diff()

        trades: List[Trade] = []
        active_trade: Optional[Trade] = None

        start_idx = self.params.macd_slow + self.params.macd_signal

        for i in range(start_idx, len(data)):
            curr = data.iloc[i]
            prev = data.iloc[i - 1]
            
            close = curr["close"]
            high = curr["high"]
            low = curr["low"]
            op = curr["open"]
            
            # Indicators
            curr_macd = curr["macd_line"]
            curr_sig = curr["macd_signal"]
            curr_hist = curr["macd_hist"]
            
            prev_macd = prev["macd_line"]
            prev_sig = prev["macd_signal"]
            prev_hist = prev["macd_hist"]

            # -----------------------------------------------------------
            # Manage Active Trade
            # -----------------------------------------------------------
            if active_trade:
                t = active_trade
                
                # Update High/Low since entry (for divergence check)
                if t.direction == "long":
                    if high > t._highest_price_since_entry:
                        t._highest_price_since_entry = high
                else:
                    if low < t._lowest_price_since_entry:
                        t._lowest_price_since_entry = low
                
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

                # 2. Check TP1
                if not t._tp1_hit:
                    tp_hit = False
                    if t.direction == "long":
                        if high >= t.tp1_price:
                            tp_hit = True
                            exec_p = t.tp1_price
                    else:
                        if low <= t.tp1_price:
                            tp_hit = True
                            exec_p = t.tp1_price
                    
                    if tp_hit:
                        t._tp1_hit = True
                        t._tp1_exit_price = exec_p
                        t.size_remaining = 0.5
                
                # 3. Check TP2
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

                # 4. Signal Cross Back (Exit Rule)
                # Long Exit: MACD Crosses Below Signal
                # Short Exit: MACD Crosses Above Signal
                signal_exit = False
                if t.direction == "long":
                    if curr_macd < curr_sig:
                        signal_exit = True
                else:
                    if curr_macd > curr_sig:
                        signal_exit = True
                
                if signal_exit:
                    self._close_trade(t, close, i, "signal_cross_back")
                    active_trade = None
                    continue

                # 5. Divergence Exit (Price High/Low but MACD fails)
                # Simplified Divergence: 
                # Long: Price > Entry Price (New Highs) BUT MACD Line is falling significantly or < Signal?
                # "Close trade if MACD diverges negatively from price action (price makes new high but MACD doesn't)"
                # Implementation: If Price makes a new N-day high, but current MACD < MACD at previous high.
                # Too complex for efficient loop. 
                # Heuristic: If Price > t.entry_price AND Price is rising BUT MACD is falling.
                # Let's use: If we are in profit (Price > Entry), check if MACD is sloping down while Price is sloping up.
                # Or simpler: If MACD Line turns down (slope < 0) while Price is making new highs.
                
                # Let's implement strict interpretation:
                # If High > Previous Swing High (tracked) AND MACD < Previous Swing MACD.
                # We will approximate: If High > t._highest_price_since_entry (updated above) 
                # Wait, t._highest_price_since_entry IS the current high.
                # Check if current MACD < MACD at the time of PREVIOUS high? Hard to track.
                
                # Let's use slope divergence:
                # Price Slope (5-day) > 0, MACD Slope (5-day) < 0.
                if i > 5:
                    price_slope = close - data.iloc[i-5]["close"]
                    macd_slope = curr_macd - data.iloc[i-5]["macd_line"]
                    
                    divergence_exit = False
                    if t.direction == "long":
                        # Price rising, MACD falling
                        if price_slope > 0 and macd_slope < 0:
                            divergence_exit = True
                    else:
                        # Price falling, MACD rising
                        if price_slope < 0 and macd_slope > 0:
                            divergence_exit = True
                    
                    if divergence_exit:
                        self._close_trade(t, close, i, "divergence")
                        active_trade = None
                        continue

            # -----------------------------------------------------------
            # Check Entries (Only if no active trade)
            # -----------------------------------------------------------
            if active_trade is None:
                # Long Entry
                # MACD > Signal AND Hist > 0
                # Crossover logic: (Prev MACD <= Prev Signal) and (Curr MACD > Curr Signal)
                # OR (Prev Hist <= 0) and (Curr Hist > 0) ?
                # Prompt: "When MACD line crosses above signal line AND MACD histogram turns positive"
                # Ideally happens simultaneously.
                
                crossover_long = (prev_macd <= prev_sig) and (curr_macd > curr_sig)
                hist_positive = curr_hist > 0
                
                if crossover_long and hist_positive:
                    # Confirmation: Hist increasing (abs value)
                    # Check if Curr Hist > Prev Hist (since positive)
                    if curr_hist > prev_hist:
                        # Find Swing Low for SL
                        # Lookback `sl_swing_lookback` days
                        window = data.iloc[i-self.params.sl_swing_lookback:i]
                        swing_low = window["low"].min()
                        sl_price = swing_low * (1 - self.params.sl_buffer)
                        
                        risk = close - sl_price
                        if risk > 0:
                            tp1 = close + (risk * self.params.tp1_ratio)
                            tp2 = close + (risk * self.params.tp2_ratio)
                            
                            active_trade = Trade(
                                direction="long",
                                entry_index=i,
                                entry_price=close,
                                stop_loss=sl_price,
                                tp1_price=tp1,
                                tp2_price=tp2,
                                _highest_price_since_entry=high,
                                _lowest_price_since_entry=low # Not used for long
                            )
                            trades.append(active_trade)
                            continue

                # Short Entry
                # MACD < Signal AND Hist < 0
                crossover_short = (prev_macd >= prev_sig) and (curr_macd < curr_sig)
                hist_negative = curr_hist < 0
                
                if crossover_short and hist_negative:
                    # Confirmation: Hist increasing (abs value) -> becoming more negative
                    # Curr Hist < Prev Hist
                    if curr_hist < prev_hist:
                        # Find Swing High for SL
                        window = data.iloc[i-self.params.sl_swing_lookback:i]
                        swing_high = window["high"].max()
                        sl_price = swing_high * (1 + self.params.sl_buffer)
                        
                        risk = sl_price - close
                        if risk > 0:
                            tp1 = close - (risk * self.params.tp1_ratio)
                            tp2 = close - (risk * self.params.tp2_ratio)
                            
                            active_trade = Trade(
                                direction="short",
                                entry_index=i,
                                entry_price=close,
                                stop_loss=sl_price,
                                tp1_price=tp1,
                                tp2_price=tp2,
                                _highest_price_since_entry=high, # Not used for short
                                _lowest_price_since_entry=low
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
