"""
EMA Crossover Strategy (9-21 Period)
====================================

Purpose
-------
Implements a trend-following strategy based on the crossover of 9-period and 21-period
Exponential Moving Averages (EMA). Designed to capture trends while managing risk with
defined stop losses, take profits, and trailing exits.

Strategy Summary
----------------
- Indicators: 9 EMA and 21 EMA.
- Entry:
    - Long: 9 EMA crosses above 21 EMA. Candle is bullish (Close > Open).
      Price > Crossover Price * (1 + threshold).
    - Short: 9 EMA crosses below 21 EMA. Candle is bearish (Close < Open).
      Price < Crossover Price * (1 - threshold).
- Stop Loss:
    - Long: 0.5-1% below 21 EMA.
    - Short: 0.5-1% above 21 EMA.
- Take Profit:
    - Target 1: 1.5x Risk (50% position).
    - Target 2: Trailing profit (2-3x Risk expectation).
- Exits:
    - Stop Loss hit.
    - Target 1 hit.
    - Trailing Stop: Close breaks 21 EMA.
    - Reversal: Opposite crossover.

Parameters
----------
- `ema_short`: 9
- `ema_long`: 21
- `confirm_min`: 0.0006 (0.06%)
- `sl_pct`: 0.0075 (0.75%)
- `tp1_ratio`: 1.5
- `risk_reward_2`: 2.5 (Used for metrics, actual exit is trailing)

Example Usage
-------------
>>> import pandas as pd
>>> import importlib
>>> strategy_module = importlib.import_module("src.strategy.1_EMACrossoverStrategy")
>>> EMACrossoverStrategy = strategy_module.EMACrossoverStrategy
>>> StrategyParameters = strategy_module.StrategyParameters
>>> df = pd.read_csv("./data/NSEI_5y_1d.csv")  # columns: Date,Open,High,Low,Close
>>> # Standardize columns to lowercase
>>> df.columns = [c.lower() for c in df.columns]
>>> df = df.sort_values("date").reset_index(drop=True)
>>> params = StrategyParameters()
>>> strat = EMACrossoverStrategy(params)
>>> result = strat.backtest(df)
>>> print(f"PnL: {result['pnl']:.2f}, Trades: {len(result['trades'])}")
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from ta.trend import EMAIndicator


@dataclass
class StrategyParameters:
    """Configurable parameters for the strategy.

    Attributes:
        ema_short: Short period EMA (default 9).
        ema_long: Long period EMA (default 21).
        confirm_min: Min % price movement above crossover (default 0.0006 for 0.06%).
        sl_pct: Stop loss % distance from 21 EMA (default 0.0075 for 0.75%).
        tp1_ratio: Risk-Reward ratio for first target (default 1.5).
    """

    ema_short: int = 9
    ema_long: int = 21
    confirm_min: float = 0.0006
    sl_pct: float = 0.0075
    tp1_ratio: float = 1.5


@dataclass
class Trade:
    """A single trade record.

    Attributes:
        direction: "long" or "short".
        entry_index: Row index of entry.
        entry_price: Price at entry.
        stop_loss: Initial stop loss price.
        tp1_price: Price for first target (50% exit).
        size_remaining: Portion of position remaining (1.0 start).
        exit_index: Row index of final exit.
        exit_price_avg: Weighted average exit price.
        pnl: Realized PnL per unit.
        status: "open", "closed".
        exit_reason: Reason for exit.
    """

    direction: str
    entry_index: int
    entry_price: float
    stop_loss: float
    tp1_price: float
    size_remaining: float = 1.0
    exit_index: Optional[int] = None
    exit_price_avg: float = 0.0
    pnl: float = 0.0
    status: str = "open"
    exit_reason: str = ""
    
    # Internal tracking for partial exits
    _tp1_hit: bool = False
    _tp1_exit_price: float = 0.0


class EMACrossoverStrategy:
    """
    Implementation of the 9-21 EMA Crossover Strategy.
    """

    def __init__(self, params: StrategyParameters):
        self.params = params

    def backtest(self, df: pd.DataFrame) -> Dict[str, Union[float, List[Trade]]]:
        """
        Run the strategy on a DataFrame.

        Args:
            df: DataFrame with 'open', 'high', 'low', 'close' columns.

        Returns:
            Dictionary with 'pnl', 'trades', 'wins', 'losses'.
        """
        # Validate data
        req_cols = ["open", "high", "low", "close"]
        if not all(c in df.columns for c in req_cols):
            raise ValueError(f"DataFrame must contain columns: {req_cols}")

        data = df.copy()

        # Compute Indicators
        ema_short = EMAIndicator(close=data["close"], window=self.params.ema_short)
        ema_long = EMAIndicator(close=data["close"], window=self.params.ema_long)

        data["ema_short"] = ema_short.ema_indicator()
        data["ema_long"] = ema_long.ema_indicator()

        trades: List[Trade] = []
        active_trade: Optional[Trade] = None

        # Iterate through candles (starting from sufficient history)
        start_idx = self.params.ema_long
        
        for i in range(start_idx, len(data)):
            curr = data.iloc[i]
            prev = data.iloc[i - 1]
            
            # Current prices
            close = curr["close"]
            high = curr["high"]
            low = curr["low"]
            op = curr["open"]
            
            # Indicators
            curr_ema_s = curr["ema_short"]
            curr_ema_l = curr["ema_long"]
            prev_ema_s = prev["ema_short"]
            prev_ema_l = prev["ema_long"]

            # -----------------------------------------------------------
            # Manage Active Trade
            # -----------------------------------------------------------
            if active_trade:
                t = active_trade
                
                # Check Stop Loss (Intraday check - simplified to Low/High)
                sl_hit = False
                if t.direction == "long":
                    if low <= t.stop_loss:
                        sl_hit = True
                        exit_p = t.stop_loss  # Slippage ignored
                else:  # short
                    if high >= t.stop_loss:
                        sl_hit = True
                        exit_p = t.stop_loss

                if sl_hit:
                    # Full exit at SL
                    pct_change = (exit_p - t.entry_price) / t.entry_price if t.direction == "long" else (t.entry_price - exit_p) / t.entry_price
                    # If TP1 was already hit, we only lose on remaining 50%
                    if t._tp1_hit:
                        # Realized from TP1 + Realized from SL on 0.5
                        # We need to store weighted avg exit price
                        # exit_price_avg = 0.5 * tp1_price + 0.5 * sl_price
                        t.exit_price_avg = (0.5 * t._tp1_exit_price) + (0.5 * exit_p)
                        # PnL logic:
                        # pnl = (avg_exit / entry - 1) * direction
                        # But simpler: sum of pnl chunks
                        pnl_chunk1 = (t._tp1_exit_price - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1) * 0.5
                        pnl_chunk2 = pct_change * 0.5
                        t.pnl = pnl_chunk1 + pnl_chunk2
                    else:
                        t.exit_price_avg = exit_p
                        t.pnl = pct_change
                    
                    t.status = "closed"
                    t.exit_index = i
                    t.exit_reason = "stop_loss"
                    active_trade = None
                    continue  # Trade closed, skip to next candle (or check entry? usually wait)

                # Check TP1 (Target 1)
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
                        # Move SL to Entry? (Optional, but common. Strategy says "First target... Second target...". 
                        # Does not explicitly say Move SL to BE. I'll leave SL as is to be conservative/strictly follow prompts)
                        # "Second target: 2-3x... for trailing profit" -> We look for trailing exit now.

                # Check Trailing Exit (Close breaks 21 EMA)
                # "Alternatively, exit when price breaks below the 21-period EMA on a daily close"
                trailing_exit = False
                if t.direction == "long":
                    if close < curr_ema_l:
                        trailing_exit = True
                else:
                    if close > curr_ema_l:
                        trailing_exit = True
                
                # Check Opposite Crossover (Reversal)
                # Long Exit if Short Signal (9 < 21)
                # Short Exit if Long Signal (9 > 21)
                reversal_exit = False
                if t.direction == "long":
                    if curr_ema_s < curr_ema_l:
                        reversal_exit = True
                else:
                    if curr_ema_s > curr_ema_l:
                        reversal_exit = True
                
                if trailing_exit or reversal_exit:
                    exit_p = close
                    
                    if t._tp1_hit:
                        t.exit_price_avg = (0.5 * t._tp1_exit_price) + (0.5 * exit_p)
                        pnl_chunk1 = (t._tp1_exit_price - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1) * 0.5
                        pnl_chunk2 = (exit_p - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1) * 0.5
                        t.pnl = pnl_chunk1 + pnl_chunk2
                    else:
                        t.exit_price_avg = exit_p
                        t.pnl = (exit_p - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1)
                    
                    t.status = "closed"
                    t.exit_index = i
                    t.exit_reason = "trailing_ema" if trailing_exit else "reversal"
                    active_trade = None
                    continue

            # -----------------------------------------------------------
            # Check Entries (Only if no active trade)
            # -----------------------------------------------------------
            if active_trade is None:
                # Long Entry
                # 1. Crossover: Prev 9 <= 21, Curr 9 > 21
                crossover_long = (prev_ema_s <= prev_ema_l) and (curr_ema_s > curr_ema_l)
                
                if crossover_long:
                    # 2. Bullish Candle
                    is_bullish = close > op
                    # 3. Price confirmation
                    # "Price must move at least 0.06-0.10% above the crossover price"
                    # Using EMA21 as crossover reference (approx)
                    # Or just: Close >= EMA21 * (1 + confirm_min)
                    confirm_price = curr_ema_l * (1 + self.params.confirm_min)
                    is_confirmed = close >= confirm_price
                    
                    if is_bullish and is_confirmed:
                        # Entry
                        sl_price = curr_ema_l * (1 - self.params.sl_pct)
                        risk = close - sl_price
                        tp1 = close + (risk * self.params.tp1_ratio)
                        
                        active_trade = Trade(
                            direction="long",
                            entry_index=i,
                            entry_price=close,
                            stop_loss=sl_price,
                            tp1_price=tp1
                        )
                        trades.append(active_trade)
                        continue

                # Short Entry
                # 1. Crossunder: Prev 9 >= 21, Curr 9 < 21
                crossunder_short = (prev_ema_s >= prev_ema_l) and (curr_ema_s < curr_ema_l)
                
                if crossunder_short:
                    # 2. Bearish Candle
                    is_bearish = close < op
                    # 3. Price confirmation
                    confirm_price = curr_ema_l * (1 - self.params.confirm_min)
                    is_confirmed = close <= confirm_price
                    
                    if is_bearish and is_confirmed:
                        # Entry
                        sl_price = curr_ema_l * (1 + self.params.sl_pct)
                        risk = sl_price - close
                        tp1 = close - (risk * self.params.tp1_ratio)
                        
                        active_trade = Trade(
                            direction="short",
                            entry_index=i,
                            entry_price=close,
                            stop_loss=sl_price,
                            tp1_price=tp1
                        )
                        trades.append(active_trade)
                        continue

        # Close any open trade at end
        if active_trade:
            t = active_trade
            exit_p = data.iloc[-1]["close"]
            if t._tp1_hit:
                t.exit_price_avg = (0.5 * t._tp1_exit_price) + (0.5 * exit_p)
                pnl_chunk1 = (t._tp1_exit_price - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1) * 0.5
                pnl_chunk2 = (exit_p - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1) * 0.5
                t.pnl = pnl_chunk1 + pnl_chunk2
            else:
                t.exit_price_avg = exit_p
                t.pnl = (exit_p - t.entry_price) / t.entry_price * (1 if t.direction == "long" else -1)
            t.status = "closed"
            t.exit_index = len(data) - 1
            t.exit_reason = "end_of_data"

        # Calculate Stats
        total_pnl = sum(t.pnl for t in trades)
        wins = len([t for t in trades if t.pnl > 0])
        losses = len([t for t in trades if t.pnl <= 0])

        return {
            "pnl": total_pnl,
            "trades": trades,
            "wins": wins,
            "losses": losses
        }
