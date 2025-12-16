# Strategy Library

This directory contains modular trading strategies for the Quantitative Trading Project.

## Overview

The `src/strategy` module is designed to be extensible. Each strategy is implemented as a standalone class, adhering to a common interface (typically a `backtest` method that accepts a DataFrame and returns performance metrics).

## Dependencies

- `pandas`: For data manipulation.
- `numpy`: For numerical operations.
- `ta`: For technical analysis indicators (RSI, MACD, Bollinger Bands, Stochastic, etc.).

## Current Strategies

### 1. EMA Crossover Strategy (9/21)
- **File**: `1_EMACrossoverStrategy.py`
- **Class**: `EMACrossoverStrategy`
- **Logic**:
  - **Entry**: Buy when EMA-9 crosses above EMA-21 (Golden Cross). Sell when EMA-9 crosses below EMA-21 (Death Cross).
  - **Filter**: ADX > 25 (Strong Trend).
  - **Exit**: Crossover reversal or Risk/Reward targets.

### 2. MACD Crossover Strategy
- **File**: `2_MACDCrossoverStrategy.py`
- **Class**: `MACDCrossoverStrategy`
- **Logic**:
  - **Entry**: MACD Line crosses Signal Line.
  - **Confirmation**: RSI > 50 (Bullish) or RSI < 50 (Bearish) and Volume > SMA-20 Volume.
  - **Exit**: Opposite MACD cross or Risk/Reward targets.

### 3. Bollinger Bands Reversal Strategy
- **File**: `3_BollingerReversalStrategy.py`
- **Class**: `BollingerReversalStrategy`
- **Logic**:
  - **Entry**: Price closes outside Bollinger Bands (Oversold/Overbought) and returns inside.
  - **Confirmation**: RSI extremes (>70 or <30).
  - **Exit**: Touch Middle Band (SMA-20) or Opposite Band.

### 4. Support and Resistance Breakout Strategy
- **File**: `4_SupportResistanceBreakoutStrategy.py`
- **Class**: `SupportResistanceBreakoutStrategy`
- **Logic**:
  - **Entry**: Price breaks confirmed Support/Resistance level with High Volume.
  - **Exit**: Price retraces below breakout level or Risk/Reward targets.

### 5. Stochastic Oversold/Overbought Strategy
- **File**: `5_StochasticStrategy.py`
- **Class**: `StochasticStrategy`
- **Logic**:
  - **Indicators**: Stochastic Oscillator (14,3,3), EMA-50.
  - **Entry**:
    - **Trend Following**: Stoch crossover in extreme zones (<30 or >70) aligned with EMA-50 trend.
    - **Divergence**: Price/Stoch divergence in extreme zones.
  - **Exit**: Stoch cross back, Price crosses EMA-50, or Stoch hits opposite extreme.

### Ichimoku RSI MACD Strategy (Legacy)
- **File**: `IchimokuRSIMACDStrategy.py`
- **Class**: `IchimokuRSIMACDStrategy`
- **Logic**: Combines Ichimoku Cloud for trend, RSI for momentum, and MACD for confirmation.

## Usage

To use a strategy, import the class and run the `backtest` method with a Pandas DataFrame containing OHLCV data.

```python
import pandas as pd
from src.strategy.5_StochasticStrategy import StochasticStrategy

# Load Data
df = pd.read_csv("data/nifty_50_5y.csv", parse_dates=["date"], index_col="date")

# Initialize Strategy
strategy = StochasticStrategy()

# Run Backtest
results = strategy.backtest(df)

# Analyze Results
print(f"Total Return: {results['total_return']:.2%}")
print(f"Win Rate: {results['win_rate']:.2%}")
for trade in results['trades']:
    print(trade)
```
