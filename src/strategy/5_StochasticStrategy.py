import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union
from ta.momentum import StochasticOscillator
from ta.trend import EMAIndicator

@dataclass
class StrategyParameters:
    """
    Configuration parameters for Stochastic Oversold/Overbought Strategy.
    """
    # Stochastic settings
    k_window: int = 14
    d_window: int = 3
    smooth_window: int = 3
    stoch_oversold: int = 30
    stoch_overbought: int = 70
    
    # Trend filter
    ema_period: int = 50
    
    # Risk Management
    sl_buffer: float = 0.015  # 1.5% buffer for SL
    tp1_ratio: float = 1.5    # Risk:Reward 1:1.5
    tp2_ratio: float = 2.5    # Risk:Reward 1:2.5
    
    # Divergence settings (lookback period to find local extrema)
    divergence_lookback: int = 10

@dataclass
class Trade:
    """
    Represents a single trade execution.
    """
    direction: str  # 'long' or 'short'
    entry_index: int
    entry_price: float
    stop_loss: float
    tp1_price: float
    tp2_price: float
    exit_index: Optional[int] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    status: str = "active"  # active, closed
    pnl: float = 0.0

class StochasticStrategy:
    """
    Stochastic Oversold/Overbought Strategy with Divergence.
    
    Indicators:
    - Stochastic Oscillator (14, 3, 3)
    - EMA (50-period) for trend confirmation
    
    Entry Rules:
    1. Trend Following:
       - Buy: %K crosses above %D (< 30) AND Price > 50 EMA
       - Sell: %K crosses below %D (> 70) AND Price < 50 EMA
    2. Divergence (Alternative):
       - Bullish: Price makes Lower Low, Stoch makes Higher Low (Oversold zone)
       - Bearish: Price makes Higher High, Stoch makes Lower High (Overbought zone)
       
    Exit Rules:
    - Stoch Cross back
    - Price crosses 50 EMA
    - Stoch reaches extremes (80/20)
    - Stop Loss / Take Profit
    """
    
    def __init__(self, params: Optional[StrategyParameters] = None):
        self.params = params if params else StrategyParameters()

    def backtest(self, df: pd.DataFrame) -> Dict[str, Union[float, List[Trade]]]:
        """
        Runs the backtest on the provided DataFrame.
        Expects columns: open, high, low, close.
        """
        data = df.copy()
        self._calculate_indicators(data)
        
        trades: List[Trade] = []
        active_trade: Optional[Trade] = None
        
        # Iterate through data
        # Start after EMA and Stoch are valid
        start_idx = max(self.params.ema_period, self.params.k_window + self.params.d_window)
        
        for i in range(start_idx, len(data)):
            # Current row data
            date = data.index[i]
            close = data["close"].iloc[i]
            high = data["high"].iloc[i]
            low = data["low"].iloc[i]
            
            # Indicators
            k = data["stoch_k"].iloc[i]
            d = data["stoch_d"].iloc[i]
            prev_k = data["stoch_k"].iloc[i-1]
            prev_d = data["stoch_d"].iloc[i-1]
            
            ema = data["ema"].iloc[i]
            
            # Manage Active Trade
            if active_trade:
                self._manage_trade(active_trade, i, data)
                if active_trade.status == "closed":
                    trades.append(active_trade)
                    active_trade = None
                continue  # Skip entry check if in a trade
            
            # Entry Logic
            
            # 1. Trend Following Entry
            # Long
            crossover_long = (prev_k <= prev_d) and (k > d)
            oversold_long = (k < self.params.stoch_oversold) and (d < self.params.stoch_oversold)
            trend_long = close > ema
            
            # Short
            crossover_short = (prev_k >= prev_d) and (k < d)
            overbought_short = (k > self.params.stoch_overbought) and (d > self.params.stoch_overbought)
            trend_short = close < ema
            
            # 2. Divergence Entry (Simplified check for divergence)
            # Checking divergence requires looking back at local peaks/troughs
            div_long = self._check_bullish_divergence(data, i)
            div_short = self._check_bearish_divergence(data, i)

            # Signal Generation
            signal = None
            if (crossover_long and oversold_long and trend_long) or div_long:
                signal = "long"
            elif (crossover_short and overbought_short and trend_short) or div_short:
                signal = "short"
            
            if signal == "long":
                # Swing Low for SL
                lookback = 5
                window_lows = data["low"].iloc[i-lookback:i+1]
                swing_low = window_lows.min()
                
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
                        tp2_price=tp2
                    )
            
            elif signal == "short":
                # Swing High for SL
                lookback = 5
                window_highs = data["high"].iloc[i-lookback:i+1]
                swing_high = window_highs.max()
                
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
                        tp2_price=tp2
                    )
        
        # Add last active trade if any
        if active_trade:
            trades.append(active_trade)
            
        return self._calculate_performance(trades)

    def _calculate_indicators(self, df: pd.DataFrame):
        """
        Calculates Stochastic Oscillator and EMA using `ta` library.
        """
        # Stochastic
        stoch = StochasticOscillator(
            high=df["high"],
            low=df["low"],
            close=df["close"],
            window=self.params.k_window,
            smooth_window=self.params.smooth_window
        )
        df["stoch_k"] = stoch.stoch()
        df["stoch_d"] = stoch.stoch_signal()
        
        # EMA
        ema = EMAIndicator(close=df["close"], window=self.params.ema_period)
        df["ema"] = ema.ema_indicator()

    def _check_bullish_divergence(self, df: pd.DataFrame, current_idx: int) -> bool:
        """
        Checks for bullish divergence:
        Price makes Lower Low, Stoch makes Higher Low.
        """
        # Simple implementation: Compare current low with a previous local low
        # and compare corresponding Stoch values.
        
        # This is a heuristic approximation for divergence
        # Real implementation requires peak/trough detection
        
        lookback = self.params.divergence_lookback
        if current_idx < lookback:
            return False
            
        curr_low = df["low"].iloc[current_idx]
        curr_k = df["stoch_k"].iloc[current_idx]
        
        # Find index of minimum low in previous window
        window_lows = df["low"].iloc[current_idx-lookback:current_idx]
        min_low_idx = window_lows.idxmin() # this is the index label (date if index is date)
        
        # We need integer location
        # Convert label index to integer location is tricky if index is datetime
        # Easier to work with numpy array slices
        
        window_lows_values = df["low"].iloc[current_idx-lookback:current_idx].values
        prev_min_idx_rel = np.argmin(window_lows_values)
        prev_min_idx_abs = current_idx - lookback + prev_min_idx_rel
        
        prev_low = df["low"].iloc[prev_min_idx_abs]
        prev_k = df["stoch_k"].iloc[prev_min_idx_abs]
        
        # Condition: Price Lower Low, Stoch Higher Low
        # Also require both to be relatively oversold to be significant
        if (curr_low < prev_low) and (curr_k > prev_k) and (curr_k < 50) and (prev_k < 50):
             # Ensure current K is crossing up D for trigger? 
             # The user asked for "Divergence Entry" as an alternative trigger.
             # Usually combined with a crossover.
             
             k = df["stoch_k"].iloc[current_idx]
             d = df["stoch_d"].iloc[current_idx]
             prev_k_step = df["stoch_k"].iloc[current_idx-1]
             prev_d_step = df["stoch_d"].iloc[current_idx-1]
             
             # Trigger on crossover
             if (prev_k_step <= prev_d_step) and (k > d):
                 return True
                 
        return False

    def _check_bearish_divergence(self, df: pd.DataFrame, current_idx: int) -> bool:
        """
        Checks for bearish divergence:
        Price makes Higher High, Stoch makes Lower High.
        """
        lookback = self.params.divergence_lookback
        if current_idx < lookback:
            return False
            
        curr_high = df["high"].iloc[current_idx]
        curr_k = df["stoch_k"].iloc[current_idx]
        
        window_highs_values = df["high"].iloc[current_idx-lookback:current_idx].values
        prev_max_idx_rel = np.argmax(window_highs_values)
        prev_max_idx_abs = current_idx - lookback + prev_max_idx_rel
        
        prev_high = df["high"].iloc[prev_max_idx_abs]
        prev_k = df["stoch_k"].iloc[prev_max_idx_abs]
        
        if (curr_high > prev_high) and (curr_k < prev_k) and (curr_k > 50) and (prev_k > 50):
             k = df["stoch_k"].iloc[current_idx]
             d = df["stoch_d"].iloc[current_idx]
             prev_k_step = df["stoch_k"].iloc[current_idx-1]
             prev_d_step = df["stoch_d"].iloc[current_idx-1]
             
             if (prev_k_step >= prev_d_step) and (k < d):
                 return True
        
        return False

    def _manage_trade(self, trade: Trade, idx: int, df: pd.DataFrame):
        """
        Checks exit conditions for an active trade.
        """
        current_price = df["close"].iloc[idx]
        high = df["high"].iloc[idx]
        low = df["low"].iloc[idx]
        
        k = df["stoch_k"].iloc[idx]
        d = df["stoch_d"].iloc[idx]
        ema = df["ema"].iloc[idx]
        
        # 1. Check Stop Loss
        if trade.direction == "long":
            if low <= trade.stop_loss:
                self._close_trade(trade, trade.stop_loss, idx, "Stop Loss")
                return
        else:
            if high >= trade.stop_loss:
                self._close_trade(trade, trade.stop_loss, idx, "Stop Loss")
                return
                
        # 2. Check Take Profit
        # Simplified: if hit TP2, exit. (Could implement partial close)
        if trade.direction == "long":
            if high >= trade.tp2_price:
                self._close_trade(trade, trade.tp2_price, idx, "Take Profit 2")
                return
        else:
            if low <= trade.tp2_price:
                self._close_trade(trade, trade.tp2_price, idx, "Take Profit 2")
                return
        
        # 3. Strategy Exit Rules
        should_exit = False
        exit_reason = ""
        
        # Rule: Stoch Cross back
        # Long exit: K crosses below D
        # Short exit: K crosses above D
        if trade.direction == "long":
            if k < d: # Simple check for now, can be refined to require cross from above
                should_exit = True
                exit_reason = "Stoch Cross Back"
        else:
            if k > d:
                should_exit = True
                exit_reason = "Stoch Cross Back"
                
        # Rule: Price crosses 50 EMA (Trend change)
        if trade.direction == "long":
            if current_price < ema:
                should_exit = True
                exit_reason = "EMA Trend Break"
        else:
            if current_price > ema:
                should_exit = True
                exit_reason = "EMA Trend Break"
        
        # Rule: Extremes
        # Long: Stoch > 80 (Overbought) - Some hold, some sell. 
        # User said: "Exit when Stochastic reaches overbought (above 80) or oversold (below 20) extremes"
        if trade.direction == "long" and k > 80:
             should_exit = True
             exit_reason = "Stoch Overbought"
        elif trade.direction == "short" and k < 20:
             should_exit = True
             exit_reason = "Stoch Oversold"
             
        if should_exit:
            self._close_trade(trade, current_price, idx, exit_reason)

    def _close_trade(self, trade: Trade, price: float, idx: int, reason: str):
        trade.status = "closed"
        trade.exit_index = idx
        trade.exit_price = price
        trade.exit_reason = reason
        
        if trade.direction == "long":
            trade.pnl = (price - trade.entry_price) / trade.entry_price
        else:
            trade.pnl = (trade.entry_price - price) / trade.entry_price

    def _calculate_performance(self, trades: List[Trade]) -> Dict[str, Union[float, List[Trade]]]:
        if not trades:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "total_return": 0.0,
                "trades": []
            }
            
        wins = [t for t in trades if t.pnl > 0]
        total_pnl = sum(t.pnl for t in trades)
        
        return {
            "total_trades": len(trades),
            "win_rate": len(wins) / len(trades) if trades else 0.0,
            "total_return": total_pnl,
            "trades": trades
        }
