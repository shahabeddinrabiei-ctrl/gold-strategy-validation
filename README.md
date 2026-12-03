# Gold strategy validation: order-flow, ML and a daily trend rule

Honest backtests of trading ideas on real data, with costs, out-of-sample blocks and benchmarks. Not financial advice; no live-trading results are claimed.

## Findings

| Test | Data | Result |
|---|---|---|
| 6 order-flow setup families (delta, footprint imbalance, volume profile, hunt reversal, absorption/exhaustion, VWAP pullback), 44 parameter sets | Binance USD-M XAUUSDT trades with real aggressor side, Dec 2025 to Dec 2026, 5-min bars | Zero cost: 8/44 positive in all 3 time blocks (best ~+0.2R). Realistic cost (~$0.45/trade): 0/44 |
| London / NY opening-range breakout | same | London ORB -0.03 to -0.06R over 157 trades |
| LightGBM walk-forward (retrain every 30 days on prior 120) | same | -0.10R over 3,337 trades; no better than shuffled predictions |
| Daily ML with macro features | GC futures + DXY, yields, VIX, S&P, oil | Sharpe 0.16 vs 0.49 buy-and-hold |
| Daily Donchian 55/27, 3x ATR stop, 1% risk | GC daily, 2001-2026 | +1.7%/yr, max drawdown 6%, profitable in 3 eras; buy-and-hold: +10.8%/yr, max drawdown 44% |

Takeaway: short-timeframe edges of ~0.05R are eaten by spread, and a rule that is profitable in every era can still lose to doing nothing. Always test on a long, independent sample and show the benchmark.

Charts are in `charts/`, raw result tables in `results/`.

## Files
- `donchian_bt.py`: daily Donchian backtest (reads `GC_1d.csv`)
- `bn_build.py`, `bn_prefix.py`, `bn_test.py`, `bn_orb.py`, `bn_ml.py`: Binance order-flow pipeline (downloads from data.binance.vision)
- `ml_daily.py`, `get_macro.py`: daily ML with macro data
- `mk_charts.py`: builds the charts
- `gold_bot.py`: MetaTrader 5 bot for the daily rule. Dry-run by default; `--trade` sends orders on a demo account only; a real account needs an extra `--allow-real` flag. Stop-loss on every order, 1% risk per trade, 3% daily loss halt, spread filter. Status: tested in dry-run only, not yet run on a live demo.

## Run
```
pip install -r requirements.txt
python donchian_bt.py
python gold_bot.py            # dry-run
```
Data files (`GC_1d.csv`, Binance daily files) are not included; the scripts show how they are fetched or expected.

## Limits
Single instrument; daily-bar fills are approximate; futures roll gaps are not adjusted beyond the data source; past results do not predict future returns.
