# Strategy Modules in `src/strategy`

## Overview
- This folder contains self‑contained strategy classes focused on trading logic, entries/exits, and risk controls.
- Indicators are computed via external packages within each strategy module; the folder documentation remains strategy‑centric.

## Current Strategies
- `IchimokuRSIMACDStrategy.py`: Ichimoku‑based daily strategy with RSI, MACD, and volume confirmation.
- `1_EMACrossoverStrategy.py`: EMA Crossover (9/21) with trend confirmation, split targets, and trailing stop.
- `2_MACDCrossoverStrategy.py`: MACD Crossover (12/26/9) with histogram confirmation, divergence checks, and split targets.

## Usage
- Import a strategy class directly from this folder and run it on a daily OHLCV dataset.
- Strategies expect a `pandas.DataFrame` with columns: `open`, `high`, `low`, `close` (and `volume` if needed).

```python
import pandas as pd
# For standard named files:
from src.strategy.IchimokuRSIMACDStrategy import IchimokuRSIMACDStrategy, StrategyParameters

# For files starting with digits (e.g., 2_MACDCrossoverStrategy):
import importlib
module = importlib.import_module("src.strategy.2_MACDCrossoverStrategy")
MACDCrossoverStrategy = module.MACDCrossoverStrategy
StrategyParameters = module.StrategyParameters

df = pd.read_csv("./data/NSEI_5y_1d.csv")
# Ensure columns are lowercase
df.columns = [c.lower() for c in df.columns]
df = df.sort_values("date").reset_index(drop=True)

params = StrategyParameters()
strat = MACDCrossoverStrategy(params)
result = strat.backtest(df)
print({"trades": len(result["trades"]), "pnl": round(result["pnl"], 2)})
```

## Adding a New Strategy
- Create a new file named after the main class, e.g., `MyAwesomeStrategy.py`.
- Provide:
  - A `StrategyParameters` dataclass for tunable settings.
  - A main class with a `backtest(df: pandas.DataFrame)` method.
  - Clear module/class/function docstrings.
- Keep module scope limited to strategy logic; use external libraries for indicators.

## Data Requirements
- Daily candlestick data with clean, chronological records.
- Ensure columns match expected names or adapt the strategy to map them.
