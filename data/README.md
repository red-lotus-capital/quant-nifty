# Market Data (yfinance)

## Overview
- This folder contains daily OHLCV datasets downloaded via `yfinance` using the helper script `src/data/yfinance_loader.py`.
- Files are CSVs with standardized columns suitable for direct use by strategy modules under `src/strategy`.

## Files
- `GSPC_5y_1d.csv` — S&P 500 Index (`^GSPC`), last 5 years, 1‑day interval.
- `IXIC_5y_1d.csv` — NASDAQ Composite (`^IXIC`), last 5 years, 1‑day interval.
- `NSEI_5y_1d.csv` — Nifty 50 Index (`^NSEI`), last 5 years, 1‑day interval.

## Source & Symbols
- Data provider: Yahoo Finance via `yfinance`.
- Symbols:
  - `^GSPC` — S&P 500 Index
  - `^IXIC` — NASDAQ Composite
  - `^NSEI` — Nifty 50 Index

## Frequency & Range
- Frequency: daily (`1d`).
- Range: last N years from the date of download (here: 5 years).
- Dates are ISO strings (`YYYY-MM-DD`) sorted ascending.

## Schema
- Columns:
  - `date` — trading date in ISO format
  - `open` — opening price
  - `high` — highest price of the session
  - `low` — lowest price of the session
  - `close` — closing price
  - `volume` — reported volume
- Notes:
  - Data is saved with `auto_adjust=False`, so prices are not back‑adjusted for splits/dividends.
  - Index volume reflects the provider’s composite methodology; interpret with caution for index‑level studies.

## Data Quality
- Missing days (weekends/holidays) are expected.
- Files are sorted by `date` and indexed from 0..N‑1.
- If a download returns empty data, the loader raises an error.

## Reproducibility
- Use the loader to regenerate or fetch different symbols/periods:

```bash
. .venv/bin/activate
python src/data/yfinance_loader.py ^GSPC 5 1d
python src/data/yfinance_loader.py ^IXIC 5 1d
python src/data/yfinance_loader.py ^NSEI 5 1d
```

- Arguments: `<symbol> <years> <interval>`
  - Examples: `^GSPC 10 1d`, `^IXIC 3 1d`

## Usage Example
```python
import pandas as pd
from src.strategy.IchimokuRSIMACDStrategy import IchimokuRSIMACDStrategy, StrategyParameters

df = pd.read_csv("data/NSEI_5y_1d.csv")
df = df.sort_values("date").reset_index(drop=True)

params = StrategyParameters()
strat = IchimokuRSIMACDStrategy(params)
result = strat.backtest(df)
print({
  "trades": len(result["trades"]),
  "pnl": round(result["pnl"], 2)
})
```

## Metadata & API Call
- Provider: Yahoo Finance (`yfinance` Python package)
- API used: `yf.download(symbol, period='5y', interval='1d', auto_adjust=False)`
- Transformation:
  - Column rename to lower‑case (`open, high, low, close, volume`)
  - Index reset with `date` in `YYYY-MM-DD`
  - Selection to `date, open, high, low, close` for strict OHLC datasets
  - Validation: no nulls, positive prices, sorted dates, and no duplicate dates

## Caveats
- Yahoo Finance terms and availability can change; re‑downloads may yield slightly different results.
- For indices, OHLCV interpretation differs from single equities; confirm alignment with your analysis needs.
