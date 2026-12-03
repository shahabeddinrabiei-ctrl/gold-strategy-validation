import numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings("ignore")
g = pd.read_csv("GC_1d.csv", parse_dates=["ts"]).rename(columns={"ts":"date"})
g["date"] = g.date.dt.normalize(); g = g[g.close > 50].drop_duplicates("date").sort_values("date").reset_index(drop=True)
for nm in ("dxy","tnx","vix","spx","si","oil","irx"):
    m = pd.read_csv(f"macro_{nm}.csv", parse_dates=["date"]); g = g.merge(m, on="date", how="left")
g = g.ffill().dropna().reset_index(drop=True)
c = g.close; r1 = np.log(c).diff()
F = pd.DataFrame(index=g.index)
for k in (1,5,20,60,120,250): F[f"g{k}"] = np.log(c/c.shift(k))
F["vol20"] = r1.rolling(20).std(); F["vol60"] = r1.rolling(60).std()
F["ma50"] = c/c.rolling(50).mean()-1; F["ma200"] = c/c.rolling(200).mean()-1
F["dpos"] = (c-c.rolling(55).min())/(c.rolling(55).max()-c.rolling(55).min()+1e-9)
F["volr"] = g.volume/g.volume.rolling(60).mean()
for nm in ("dxy","spx","si","oil"):
    for k in (5,20,60): F[f"{nm}{k}"] = np.log(g[nm]/g[nm].shift(k))
for nm in ("tnx","vix","irx"):
    F[nm] = g[nm]
    for k in (5,20,60): F[f"{nm}d{k}"] = g[nm]-g[nm].shift(k)
F["gsr"] = c/g.si; F["gsr_z"] = (F.gsr-F.gsr.rolling(250).mean())/F.gsr.rolling(250).std()
F["term"] = g.tnx-g.irx
F = F.drop(columns=["gsr"])
# macro/other-market closes happen later than COMEX settle: lag those columns by one day to avoid look-ahead
mac = [x for x in F.columns if x[:3] in ("dxy","spx","si5","si2","si6","oil","tnx","vix","irx") or x in ("term","gsr_z")]
F[mac] = F[mac].shift(1)
H = 5
y = np.log(c.shift(-H)/c) / (F.vol20*np.sqrt(H))      # forward H-day return in vol units
fw = r1.shift(-1)                                       # next-day return earned by position set at today's close
yr = g.date.dt.year.values
P = dict(n_estimators=200, learning_rate=0.03, num_leaves=6, min_child_samples=80, subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10, verbose=-1)
pred = np.full(len(g), np.nan); ok = F.notna().all(axis=1) & y.notna()
for Y in range(2006, 2027):
    trm = ok.values & (yr < Y) & (np.arange(len(g)) < np.where(yr>=Y)[0][0]-H) ; tem = (yr == Y) & F.notna().all(axis=1).values
    if tem.sum()==0: continue
    m = lgb.LGBMRegressor(**P).fit(F[trm], y[trm].clip(-4,4)); pred[tem] = m.predict(F[tem])
d = pd.DataFrame({"date":g.date,"pred":pred,"fw":fw,"yr":yr}).dropna()
tcost = 0.0002
def stats(pos, name):
    pos = pd.Series(pos, index=d.index)
    ret = pos*d.fw - tcost*pos.diff().abs().fillna(0)
    a = ret.groupby(d.yr).sum(); sh = ret.mean()/ret.std()*np.sqrt(252)
    print(f"{name:28s} ann%={ret.mean()*252*100:6.1f} sharpe={sh:5.2f} yrs+={int((a>0).sum())}/{len(a)} worstYr%={a.min()*100:6.1f}")
    return ret
scale = (0.10/np.sqrt(252) / (F.vol20.reindex(d.index))).clip(0,3)
print("test", d.date.min().date(), "->", d.date.max().date(), len(d), "days")
stats(np.ones(len(d))*scale.values, "buy&hold (10% vol)")
s1 = stats(np.sign(d.pred.values)*scale.values, "ML long/short (10% vol)")
s2 = stats((d.pred.values>0)*scale.values, "ML long-only (10% vol)")
thr = d.pred.abs().quantile(0.5)
stats(np.where(d.pred.abs()>=thr, np.sign(d.pred), 0)*scale.values, "ML top-50% confident")
rng = np.random.default_rng(1); sh = []
for _ in range(200):
    p = rng.permutation(d.pred.values); pos = np.sign(p)*scale.values
    rr = pos*d.fw.values - tcost*np.abs(np.diff(pos, prepend=0)); sh.append(rr.mean()/rr.std()*np.sqrt(252))
print(f"shuffled-prediction Sharpe: mean {np.mean(sh):.2f}, 95th pct {np.percentile(sh,95):.2f}")
by = s1.groupby(d.yr).sum()*100; print("ML L/S by year %:", by.round(1).to_dict())
d.assign(ret=s1).to_csv("ml_daily_out.csv", index=False)
