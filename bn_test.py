import itertools, glob, sys, numpy as np, pandas as pd
# usage: python bn_test.py <round-trip fee fraction of price>   e.g. 0 (no cost) or 0.0001 (~$0.45/trade on gold)
COST_PCT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0008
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


b = b.sort_values("ts").reset_index(drop=True)
tr = pd.concat([b.high - b.low, (b.high - b.close.shift()).abs(), (b.low - b.close.shift()).abs()], axis=1).max(axis=1)
b["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
b["dz"] = b.delta / b.delta.rolling(200).std().shift(1)
tp_ = (b.high + b.low + b.close) / 3
b["vwap"] = ((tp_ * b.ticks).groupby(b.day).cumsum() / b.ticks.groupby(b.day).cumsum())
b["hh"] = b.high.rolling(48).max().shift(1); b["ll"] = b.low.rolling(48).min().shift(1)
b["cvd"] = b.delta.groupby(b.day).cumsum()
cut = [b.ts.iloc[len(b) // 3], b.ts.iloc[2 * len(b) // 3]]
O, H, L, C = (b[k].values for k in ("open", "high", "low", "close"))
hr = b.ts.dt.hour.values


def sim(sig, sl, tp, maxb=36):
    """sig +1/-1 at closed bar i; fill at next open; sl/tp price arrays."""
    out = []; n = len(b); i = 0
    while i < n - 2:
        w = sig[i]
        if w == 0 or np.isnan(sl[i]) or np.isnan(tp[i]): i += 1; continue
        e = O[i + 1]; r = abs(e - sl[i])
        if r < 1.5 or (tp[i] - e) * w <= 0 or r > 60: i += 1; continue
        cost = b.spread.iat[i + 1] + 0.15
        ex = None; j = i + 1
        while j < min(n, i + 1 + maxb):
            if (w > 0 and L[j] <= sl[i]) or (w < 0 and H[j] >= sl[i]): ex = sl[i]; break
            if (w > 0 and H[j] >= tp[i]) or (w < 0 and L[j] <= tp[i]): ex = tp[i]; break
            j += 1
        if ex is None: j = min(j, n - 1); ex = C[j]
        out.append((b.ts.iat[i + 1], (w * (ex - e) - cost) / r)); i = j + 1
    return out


def summ(t):
    t = pd.DataFrame(t, columns=["ts", "R"])
    if len(t) < 25: return None
    f = [t[t.ts < cut[0]].R, t[(t.ts >= cut[0]) & (t.ts < cut[1])].R, t[t.ts >= cut[1]].R]
    return dict(n=len(t), r1=f[0].mean(), r2=f[1].mean(), r3=f[2].mean(), avg=t.R.mean(), sumR=t.R.sum(),
                pf=t.R[t.R > 0].sum() / max(-t.R[t.R < 0].sum(), 1e-9))


res = []
def rec(name, p, t):
    s = summ(t)
    if s: res.append(dict(setup=name, params=p, **s))

n = len(b); z = np.full(n, np.nan)
atr = b.atr.values; dz = b.dz.fillna(0).values
vah, val, poc, pdh, pdl = (b[k].values for k in ("vah", "val", "poc", "pdh", "pdl"))
vw = b.vwap.values
act = (hr >= 7) & (hr < 20) & ~np.isnan(poc)

# A) liquidity sweep / stop hunt of prior-day edges (VAH/VAL/PDH/PDL) + opposing delta  -> reverse toward POC
for lvlset, dzmin, mult in itertools.product(("VA", "PD"), (0.0, 1.0), (1.0, 1.5)):
    hi_l, lo_l = (vah, val) if lvlset == "VA" else (pdh, pdl)
    sig = np.zeros(n, int); sl = z.copy(); tp = z.copy()
    for i in range(210, n - 1):
        if not act[i]: continue
        if H[i] > hi_l[i] and C[i] < hi_l[i] and dz[i] <= -dzmin and C[i] < O[i]:
            sig[i] = -1; sl[i] = H[i] + 0.2 * atr[i]; tp[i] = C[i] - mult * (sl[i] - C[i])
        elif L[i] < lo_l[i] and C[i] > lo_l[i] and dz[i] >= dzmin and C[i] > O[i]:
            sig[i] = 1; sl[i] = L[i] - 0.2 * atr[i]; tp[i] = C[i] + mult * (C[i] - sl[i])
    rec("A hunt+delta reversal", f"{lvlset} dz>={dzmin} tp{mult}R", sim(sig, sl, tp))

# B) value-area acceptance break with power delta (delta agrees) -> continuation
for pd_, tpR, vwf in itertools.product((1.0, 1.5, 2.0), (1.5, 2.5), (0, 1)):
    sig = np.zeros(n, int); sl = z.copy(); tp = z.copy()
    for i in range(210, n - 1):
        if not act[i]: continue
        if C[i] > vah[i] and dz[i] >= pd_ and C[i] > O[i] and (not vwf or C[i] > vw[i]):
            sig[i] = 1; sl[i] = C[i] - 1.5 * atr[i]; tp[i] = C[i] + tpR * 1.5 * atr[i]
        elif C[i] < val[i] and dz[i] <= -pd_ and C[i] < O[i] and (not vwf or C[i] < vw[i]):
            sig[i] = -1; sl[i] = C[i] + 1.5 * atr[i]; tp[i] = C[i] - tpR * 1.5 * atr[i]
    rec("B VA break + power delta (agree)", f"dz>={pd_} tp{tpR} vwap{vwf}", sim(sig, sl, tp))

# C) absorption at POC/VAH/VAL: strong delta one way, price does not follow (small body) -> fade
for dzm, bodyk, near in itertools.product((1.5, 2.0), (0.3, 0.5), (0.5, 1.0)):
    sig = np.zeros(n, int); sl = z.copy(); tp = z.copy()
    for i in range(210, n - 1):
        if not act[i]: continue
        body = abs(C[i] - O[i]); rng = H[i] - L[i]
        if rng <= 0 or body > bodyk * rng and body > 0.5 * atr[i]: continue
        for lv in (vah[i], val[i], poc[i]):
            if abs(C[i] - lv) < near * atr[i]:
                if dz[i] >= dzm and C[i] <= O[i] + 0.1 * rng and C[i] >= lv - near * atr[i] and C[i] > lv - 0.01 + 0:
                    sig[i] = -1; sl[i] = H[i] + 0.3 * atr[i]; tp[i] = C[i] - 1.5 * (sl[i] - C[i])
                elif dz[i] <= -dzm and C[i] >= O[i] - 0.1 * rng:
                    sig[i] = 1; sl[i] = L[i] - 0.3 * atr[i]; tp[i] = C[i] + 1.5 * (C[i] - sl[i])
                break
    rec("C absorption fade", f"dz>={dzm} body<={bodyk} near{near}", sim(sig, sl, tp))

# D) exhaustion: new 48-bar extreme but delta (and cumulative delta) disagree -> reverse
for dzm, tpR in itertools.product((0.0, 1.0), (1.0, 2.0)):
    sig = np.zeros(n, int); sl = z.copy(); tp = z.copy()
    cvd = b.cvd.values
    for i in range(210, n - 1):
        if not act[i]: continue
        if H[i] > b.hh.iat[i] and dz[i] <= -dzm and C[i] < O[i] and cvd[i] < np.nanmax(cvd[max(0, i - 48):i]) :
            sig[i] = -1; sl[i] = H[i] + 0.2 * atr[i]; tp[i] = C[i] - tpR * (sl[i] - C[i])
        elif L[i] < b.ll.iat[i] and dz[i] >= dzm and C[i] > O[i] and cvd[i] > np.nanmin(cvd[max(0, i - 48):i]):
            sig[i] = 1; sl[i] = L[i] - 0.2 * atr[i]; tp[i] = C[i] + tpR * (C[i] - sl[i])
    rec("D exhaustion (delta divergence)", f"dz>={dzm} tp{tpR}R", sim(sig, sl, tp))

# E) stacked imbalance (footprint) continuation, with/without trend filter
for stk, tpR, trend in itertools.product((2, 3), (1.5, 2.5), (0, 1)):
    sig = np.zeros(n, int); sl = z.copy(); tp = z.copy()
    e50 = b.close.ewm(span=50, adjust=False).mean().values
    for i in range(210, n - 1):
        if not act[i]: continue
        if b.stk_buy.iat[i] >= stk and C[i] > O[i] and (not trend or C[i] > e50[i]):
            sig[i] = 1; sl[i] = L[i] - 0.2 * atr[i]; tp[i] = C[i] + tpR * (C[i] - sl[i])
        elif b.stk_sell.iat[i] >= stk and C[i] < O[i] and (not trend or C[i] < e50[i]):
            sig[i] = -1; sl[i] = H[i] + 0.2 * atr[i]; tp[i] = C[i] - tpR * (sl[i] - C[i])
    rec("E stacked imbalance continuation", f"stack>={stk} tp{tpR} trend{trend}", sim(sig, sl, tp))

# F) delta OPPOSING price at VWAP/POC pullback in trend: price above VWAP, dips to VWAP with delta<0 exhausted -> long
for dzm, tpR in itertools.product((1.0, 1.5), (1.5, 2.5)):
    sig = np.zeros(n, int); sl = z.copy(); tp = z.copy()
    for i in range(210, n - 1):
        if not act[i]: continue
        up = C[i - 12] > vw[i - 12] and C[i - 24] > vw[i - 24]
        dn = C[i - 12] < vw[i - 12] and C[i - 24] < vw[i - 24]
        if up and L[i] <= vw[i] + 0.2 * atr[i] and C[i] > vw[i] and dz[i] >= dzm and C[i] > O[i]:
            sig[i] = 1; sl[i] = L[i] - 0.3 * atr[i]; tp[i] = C[i] + tpR * (C[i] - sl[i])
        elif dn and H[i] >= vw[i] - 0.2 * atr[i] and C[i] < vw[i] and dz[i] <= -dzm and C[i] < O[i]:
            sig[i] = -1; sl[i] = H[i] + 0.3 * atr[i]; tp[i] = C[i] - tpR * (sl[i] - C[i])
    rec("F VWAP pullback + delta agree", f"dz>={dzm} tp{tpR}R", sim(sig, sl, tp))

r = pd.DataFrame(res)
r["all3_pos"] = (r.r1 > 0) & (r.r2 > 0) & (r.r3 > 0)
r.to_csv("bn_results.csv", index=False)
print("combos with >=25 trades:", len(r), "| positive in all 3 thirds:", int(r.all3_pos.sum()))
print(r.groupby("setup").agg(tested=("n", "size"), all3=("all3_pos", "sum"), best_avgR=("avg", "max"), med_avgR=("avg", "median")).round(3))
print(r.sort_values("avg", ascending=False).head(10).round(3).to_string())
