import itertools, glob, sys, numpy as np, pandas as pd
COST_PCT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0008   # round-trip fee fraction
fs = sorted(glob.glob("bn/feat_*.csv"))
b = pd.concat([pd.read_csv(f, parse_dates=["bar"]) for f in fs]).rename(columns={"bar": "ts", "trades": "ticks"})
b = b.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
b["day"] = b.ts.dt.strftime("%Y-%m-%d")
days = sorted(b.day.unique())
prof = {}
for d in days:
    try: prof[d] = pd.read_csv(f"bn/prof_{d}.csv")
    except Exception: pass
def va(p):
    p = p.sort_values("lvl").reset_index(drop=True); tot = p.vol.sum()
    i = p.vol.idxmax(); lo = hi = i; acc = p.vol[i]
    while acc < 0.7 * tot and (lo > 0 or hi < len(p) - 1):
        up = p.vol[hi + 1] if hi < len(p) - 1 else -1; dn = p.vol[lo - 1] if lo > 0 else -1
        if up >= dn: hi += 1; acc += up
        else: lo -= 1; acc += dn
    return p.lvl[i], p.lvl[hi] + 0.5, p.lvl[lo]
lv = {}
for i in range(1, len(days)):
    d0, d1 = days[i - 1], days[i]
    if d0 in prof:
        poc, vah, val = va(prof[d0]); g = b[b.day == d0]
        lv[d1] = (poc, vah, val, g.high.max(), g.low.min())
for k, nm in enumerate(("poc", "vah", "val", "pdh", "pdl")):
    b[nm] = b.day.map(lambda d: lv.get(d, (np.nan,) * 5)[k])
b["spread"] = b.close * COST_PCT   # round-trip fee in $; sim adds +0.15 slippage
print("bars", len(b), "days", len(days), "cost/trade ~$", round(b.spread.mean(), 2))
