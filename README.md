# Quant Nifty

## Project Overview
- Trading research and backtesting workspace focused on NIFTY and related instruments.
- Strategy implementations live in `src/strategy/` as self‑contained modules.

## Setup
- Create and activate a local virtual environment, then install dependencies.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Dependencies
- `pandas` for data handling
- `ta` for technical indicators (Ichimoku, RSI, MACD)
- `numpy` as a foundational numeric library

Dependencies are pinned in `requirements.txt`.

## Repository Structure
- `src/strategy/` — strategy modules named by their main class.
- `requirements.txt` — Python dependencies.
- `README.md` — root project documentation.

## Using a Strategy
- Strategies consume a `pandas.DataFrame` with columns: `open`, `high`, `low`, `close`, `volume` (and `date` for sorting).
- Example with the Ichimoku‑RSI‑MACD strategy:

```python
import pandas as pd
from src.strategy.IchimokuRSIMACDStrategy import IchimokuRSIMACDStrategy, StrategyParameters

df = pd.read_csv("./data/nifty_daily.csv")
df = df.sort_values("date").reset_index(drop=True)

params = StrategyParameters()
strat = IchimokuRSIMACDStrategy(params)
result = strat.backtest(df)
print({
  "trades": len(result["trades"]),
  "pnl": round(result["pnl"], 2),
  "wins": result["wins"],
  "losses": result["losses"],
})
```

## Adding New Strategies
- Place new modules in `src/strategy/` and name files after the main class (e.g., `MyAwesomeStrategy.py`).
- Include:
  - Module‑level docstring describing logic, entries/exits, risk controls.
  - `StrategyParameters` dataclass with defaults and ranges.
  - Class implementing `backtest(df: pandas.DataFrame)`.
- Prefer external indicator libraries (e.g., `ta`) rather than reimplementing indicators.

## Data Notes
- Use daily OHLCV data; ensure it is clean and chronologically sorted.
- CSV schema example:

```csv
date,open,high,low,close,volume
2024-01-02,21780.0,21960.0,21700.0,21920.0,155000000
```

## Next Steps
- Add reporting utilities (CAGR, drawdown, equity curve).
- Parameter sweep tooling for strategy optimization.
