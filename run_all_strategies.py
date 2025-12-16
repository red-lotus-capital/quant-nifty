import pandas as pd
import os
import sys
import importlib
import glob

# Strategies to run
STRATEGIES = [
    {"module": "src.strategy.1_EMACrossoverStrategy", "class": "EMACrossoverStrategy", "name": "EMA Crossover"},
    {"module": "src.strategy.2_MACDCrossoverStrategy", "class": "MACDCrossoverStrategy", "name": "MACD Crossover"},
    {"module": "src.strategy.3_BollingerReversalStrategy", "class": "BollingerReversalStrategy", "name": "Bollinger Reversal"},
    {"module": "src.strategy.4_SupportResistanceBreakoutStrategy", "class": "SupportResistanceBreakoutStrategy", "name": "Support/Resistance"},
    {"module": "src.strategy.5_StochasticStrategy", "class": "StochasticStrategy", "name": "Stochastic"}
]

DATA_DIR = "data"

def run():
    print("Starting benchmark script...")
    # Get all CSV files
    pattern = os.path.join(DATA_DIR, "*.csv")
    print(f"Searching for files with pattern: {pattern}")
    csv_files = sorted(glob.glob(pattern))
    print(f"Found files: {csv_files}")
    
    if not csv_files:
        print("No data files found in data/")
        return

    results = []

    for csv_file in csv_files:
        dataset_name = os.path.basename(csv_file).replace("_5y_1d.csv", "")
        print(f"\nProcessing {dataset_name} ({csv_file})...")
        
        try:
            # Try loading with lowercase date first
            df = pd.read_csv(csv_file)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df.set_index("date", inplace=True)
            elif "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                df.set_index("Date", inplace=True)
            else:
                print(f"  ! Error: No date column found in {csv_file}")
                continue
                
        except Exception as e:
            print(f"  ! Error loading {csv_file}: {e}")
            continue
            
        # Standardize columns to lowercase
        df.columns = [c.lower() for c in df.columns]
        
        # Ensure volume exists (fill with dummy if missing, to prevent crashes)
        if "volume" not in df.columns:
            df["volume"] = 1000000.0
            
        # Ensure numerical columns are floats
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Drop NaNs
        df.dropna(inplace=True)

        for strat_info in STRATEGIES:
            try:
                module = importlib.import_module(strat_info["module"])
                StrategyClass = getattr(module, strat_info["class"])
                
                # Try to get StrategyParameters
                params = None
                if hasattr(module, "StrategyParameters"):
                    ParamsClass = getattr(module, "StrategyParameters")
                    params = ParamsClass()
                
                # Instantiate strategy
                if params:
                    # Some strategies might require params, some might take it optionally
                    # We assume if StrategyParameters exists, we should pass it
                    try:
                        strategy = StrategyClass(params)
                    except TypeError:
                         # Fallback if init doesn't take params (unlikely if class exists)
                        strategy = StrategyClass()
                else:
                    strategy = StrategyClass()
                
                # Run backtest
                res = strategy.backtest(df)
                
                # Normalize results
                total_return = res.get("total_return", res.get("pnl", 0.0))
                trades = res.get("trades", [])
                total_trades = res.get("total_trades", len(trades))
                
                win_rate = res.get("win_rate")
                if win_rate is None:
                    # Calculate from trades list if available
                    if trades and len(trades) > 0:
                        # Check if trade objects have pnl
                        wins = sum(1 for t in trades if getattr(t, "pnl", 0) > 0)
                        win_rate = wins / len(trades)
                    else:
                        win_rate = 0.0

                results.append({
                    "Dataset": dataset_name,
                    "Strategy": strat_info["name"],
                    "Total Return": total_return,
                    "Win Rate": win_rate,
                    "Trades": total_trades
                })
                print(f"  - {strat_info['name']}: {total_return:.2%} Return, {total_trades} Trades")
                
            except Exception as e:
                print(f"  ! Error running {strat_info['name']}: {e}")
                # import traceback
                # traceback.print_exc()

    # Print Summary Table
    print("\n" + "="*95)
    print(f"{'Dataset':<15} | {'Strategy':<20} | {'Return':<10} | {'Win Rate':<10} | {'Trades':<8}")
    print("-" * 95)
    for r in results:
        print(f"{r['Dataset']:<15} | {r['Strategy']:<20} | {r['Total Return']:<10.2%} | {r['Win Rate']:<10.2%} | {r['Trades']:<8}")
    print("="*95 + "\n")

if __name__ == "__main__":
    # Add project root to path
    sys.path.append(os.getcwd())
    run()
