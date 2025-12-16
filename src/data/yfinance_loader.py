import os
from typing import Optional, Sequence

import pandas as pd
import yfinance as yf


def download_to_csv(symbol: str, years: int = 5, interval: str = "1d", out_path: Optional[str] = None, fields: Optional[Sequence[str]] = None) -> str:
    period = f"{years}y"
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"No data downloaded for {symbol}")
    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    })
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    if fields is None:
        fields = ("open", "high", "low", "close", "volume")
    df = df.reset_index()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    if "Date" in df.columns:
        df = df.rename(columns={"Date": "date"})
    else:
        df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[["date", *list(fields)]]
    df = df.sort_values("date").reset_index(drop=True)
    os.makedirs("data", exist_ok=True)
    if out_path is None:
        safe = symbol.replace("^", "")
        out_path = os.path.join("data", f"{safe}_{years}y_{interval}.csv")
    _validate_ohlc(df)
    df.to_csv(out_path, index=False)
    return out_path


def _validate_ohlc(df: pd.DataFrame) -> None:
    # Ensure expected columns exist
    required = {"date", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    # Check for nulls in OHLC
    if df[["open", "high", "low", "close"]].isnull().any().any():
        raise ValueError("Found null OHLC values")
    # Check for non-positive prices
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Found non-positive prices in OHLC")
    # Ensure sorted dates and no duplicates
    if not df["date"].is_monotonic_increasing:
        raise ValueError("Dates are not sorted ascending")
    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates detected")


if __name__ == "__main__":
    import sys
    sym = "^GSPC" if len(sys.argv) < 2 else sys.argv[1]
    years = 5 if len(sys.argv) < 3 else int(sys.argv[2])
    interval = "1d" if len(sys.argv) < 4 else sys.argv[3]
    # Example: only OHLC for strict schema
    path = download_to_csv(sym, years, interval, fields=("open", "high", "low", "close"))
    print(path)
