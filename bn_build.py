"""Download Binance USD-M XAUUSDT aggTrades (real aggressor side) and build M5 order-flow bars + daily profiles.
Raw files are deleted after processing; only features are kept (bn/feat_YYYY-MM-DD.csv, bn/prof_YYYY-MM-DD.csv).
Usage: python bn_build.py 2025-12-11 2026-12-01"""
import io, os, sys, zipfile, datetime as dt, urllib.request, urllib.error
import numpy as np, pandas as pd
from multiprocessing import Pool

BIN = 0.5
URL = "https://data.binance.vision/data/futures/um/daily/aggTrades/XAUUSDT/XAUUSDT-aggTrades-{d}.zip"


def process(d):
    out = f"bn/feat_{d}.csv"
    if os.path.exists(out): return d, "cached"
    try:
        raw = urllib.request.urlopen(URL.format(d=d), timeout=120).read()
    except urllib.error.HTTPError as e:
        return d, f"HTTP {e.code}"
    except Exception as e:
        return d, f"ERR {e}"
    z = zipfile.ZipFile(io.BytesIO(raw))
    t = pd.read_csv(z.open(z.namelist()[0]))
    t.columns = ["id", "price", "qty", "first", "last", "ts", "maker"]
    t = t[pd.to_numeric(t.price, errors="coerce").notna()].astype({"price": float, "qty": float, "ts": "int64"})
    t["maker"] = t.maker.astype(str).str.lower().eq("true")
    t["sgn"] = np.where(t.maker, -1.0, 1.0)             # buyer is maker => aggressive SELL
    t["bar"] = pd.to_datetime(t.ts, unit="ms").dt.floor("5min")
    t["lvl"] = np.floor(t.price / BIN) * BIN
    t["buy"] = np.where(t.sgn > 0, t.qty, 0.0); t["sell"] = np.where(t.sgn < 0, t.qty, 0.0)
    g = t.groupby("bar")
    b = g.agg(open=("price", "first"), high=("price", "max"), low=("price", "min"), close=("price", "last"),
              vol=("qty", "sum"), buy=("buy", "sum"), sell=("sell", "sum"), trades=("qty", "size"), maxq=("qty", "max"))
    b["delta"] = b.buy - b.sell
    fp = t.groupby(["bar", "lvl"])[["buy", "sell"]].sum().reset_index()
    sb, ss, big = {}, {}, {}
    for bar, grp in fp.groupby("bar"):
        grp = grp.sort_values("lvl")
        # diagonal imbalance: buy at level vs sell at level below (classic footprint), ratio >= 3
        buy, sell = grp.buy.values, grp.sell.values
        ib = buy[1:] >= 3 * np.maximum(sell[:-1], 1e-9) if len(grp) > 1 else np.array([], bool)
        isl = sell[:-1] >= 3 * np.maximum(buy[1:], 1e-9) if len(grp) > 1 else np.array([], bool)
        def run(m):
            best = cur = 0
            for v in m:
                cur = cur + 1 if v else 0; best = max(best, cur)
            return best
        sb[bar], ss[bar] = run(ib), run(isl)
        # iceberg/absorption proxy: level with large volume where price barely moved (max level vol share)
        big[bar] = (grp.buy + grp.sell).max() / max((grp.buy + grp.sell).sum(), 1e-9)
    b["stk_buy"], b["stk_sell"], b["lvl_share"] = pd.Series(sb), pd.Series(ss), pd.Series(big)
    prof = t.groupby("lvl").qty.sum()
    prof.to_csv(f"bn/prof_{d}.csv", header=["vol"])
    b.reset_index().to_csv(out, index=False)
    return d, f"OK {len(t)} trades"


if __name__ == "__main__":
    os.makedirs("bn", exist_ok=True)
    start, end = dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2])
    days = [(start + dt.timedelta(k)).isoformat() for k in range((end - start).days + 1)]
    with Pool(4) as p:
        for d, msg in p.imap_unordered(process, days):
            print(d, msg, flush=True)
