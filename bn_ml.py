exec(open("bn_prefix.py", encoding="utf-8-sig").read())
import lightgbm as lgb, warnings; warnings.filterwarnings("ignore")
SLK, TPK, H = 1.5, 2.0, 24
tr = pd.concat([b.high-b.low,(b.high-b.close.shift()).abs(),(b.low-b.close.shift()).abs()],axis=1).max(axis=1)
b["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
a = b.atr
F = pd.DataFrame(index=b.index)
F["dz"] = b.delta / b.delta.rolling(200).std().shift(1)
F["dr"] = b.delta / b.vol.replace(0, np.nan)
F["vz"] = b.vol / b.vol.rolling(200).mean().shift(1)
for k in (1,3,6,12,48,144): F[f"ret{k}"] = (b.close - b.close.shift(k)) / a
F["atrp"] = a / b.close * 1e4
F["rng"] = (b.high-b.low)/a; F["loc"] = (b.close-b.low)/(b.high-b.low+1e-9)
F["body"] = (b.close-b.open)/a
tp_ = (b.high+b.low+b.close)/3
vw = (tp_*b.vol).groupby(b.day).cumsum()/b.vol.groupby(b.day).cumsum()
F["vw"] = (b.close-vw)/a
for nm in ("poc","vah","val","pdh","pdl"): F[nm] = (b.close-b[nm])/a
F["stkb"] = b.stk_buy; F["stks"] = b.stk_sell; F["lvs"] = b.lvl_share
F["cvd"] = b.delta.groupby(b.day).cumsum()/b.delta.rolling(200).std().shift(1)
F["d3"] = b.delta.rolling(3).sum()/b.delta.rolling(200).std().shift(1)
h = b.ts.dt.hour+b.ts.dt.minute/60
F["hs"] = np.sin(h/24*2*np.pi); F["hc"] = np.cos(h/24*2*np.pi); F["wd"] = b.ts.dt.dayofweek
n = len(b); O,Hh,Ll,C = (b[k].values for k in ("open","high","low","close")); A = a.values
cost_abs = b.spread.values + 0.15
def label(w):
    R = np.full(n, np.nan); ex = np.arange(n)
    for i in range(n-H-2):
        r = SLK*A[i]
        if not r > 0.5: continue
        e = O[i+1]; sl = e - w*r; tp = e + w*TPK*r; out = None
        for j in range(i+1, i+1+H):
            hs = (Ll[j] <= sl) if w>0 else (Hh[j] >= sl); ht = (Hh[j] >= tp) if w>0 else (Ll[j] <= tp)
            if hs: out = sl; ex[i] = j; break
            if ht: out = tp; ex[i] = j; break
        if out is None: out = C[i+H]; ex[i] = i+H
        R[i] = (w*(out-e) - cost_abs[i+1]) / r
    return R, ex
RL, EL = label(1); RS, ES = label(-1)
ok = F.notna().all(axis=1).values & ~np.isnan(RL) & ~np.isnan(RS)
days = np.array(sorted(b.day.unique())); dayidx = b.day.map({d:i for i,d in enumerate(days)}).values
P = dict(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=200, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, verbose=-1)
TRAIN, TEST = 120, 30
pl = np.full(n, np.nan); ps = np.full(n, np.nan)
for t0 in range(TRAIN, len(days), TEST):
    trm = ok & (dayidx < t0-1) & (dayidx >= t0-TRAIN); tem = (dayidx >= t0) & (dayidx < t0+TEST) & F.notna().all(axis=1).values
    if trm.sum() < 5000 or tem.sum()==0: continue
    for R_, arr in ((RL, pl), (RS, ps)):
        m = lgb.LGBMRegressor(**P).fit(F[trm], np.clip(R_[trm], -1.2, 3))
        arr[tem] = m.predict(F[tem])
tested = ~np.isnan(pl)
print("test bars", tested.sum(), "from day", days[TRAIN])
def trades(thr):
    out = []; i = 0
    while i < n-H-2:
        if not tested[i] or np.isnan(RL[i]): i += 1; continue
        if max(pl[i], ps[i]) < thr: i += 1; continue
        if pl[i] >= ps[i]: out.append((b.day.iat[i], RL[i], pl[i])); i = EL[i]+1
        else: out.append((b.day.iat[i], RS[i], ps[i])); i = ES[i]+1
    return pd.DataFrame(out, columns=["d","R","p"])
for thr in (0.0, 0.1, 0.2, 0.3, 0.4):
    t = trades(thr)
    if len(t) < 20: print(thr, "too few", len(t)); continue
    t["m"] = t.d.str[:7]; mon = t.groupby("m").R.sum()
    print(f"thr>={thr}: n={len(t)} avgR={t.R.mean():.3f} sumR={t.R.sum():.1f} win={(t.R>0).mean():.2f} months+={int((mon>0).sum())}/{len(mon)}")
t = trades(0.2)
if len(t): print(t.groupby(t.d.str[:7]).R.agg(["count","sum","mean"]).round(2).to_string())
# honest baseline: shuffled predictions
rng = np.random.default_rng(0); idx = np.where(tested)[0]
pl0, ps0 = pl.copy(), ps.copy(); pl[idx] = rng.permutation(pl0[idx]); ps[idx] = rng.permutation(ps0[idx])
for thr in (0.2,):
    t = trades(thr); print("SHUFFLED control thr", thr, "n", len(t), "avgR", round(t.R.mean(),3))
