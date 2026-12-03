exec(open("bn_prefix.py", encoding="utf-8-sig").read())
import itertools
b["hr"] = b.ts.dt.hour + b.ts.dt.minute / 60; b["dow"] = b.ts.dt.dayofweek
res = []
groups = {d: g.reset_index(drop=True) for d, g in b.groupby("day")}
dl = sorted(groups); third = [dl[len(dl)//3], dl[2*len(dl)//3]]
def run(sess, orn, tpR, hold, wk_only):
    out = []
    for d, g in groups.items():
        if wk_only and g.dow.iat[0] >= 5: continue
        st = g[(g.hr >= sess) & (g.hr < sess + orn*5/60)]
        if len(st) < orn: continue
        hi, lo = st.high.max(), st.low.min(); r = hi - lo
        if r < 2 or r > 60: continue
        after = g[(g.hr >= sess + orn*5/60) & (g.hr < sess + 1)]
        for i in after.index:
            c = g.close[i]; w = 1 if c > hi else -1 if c < lo else 0
            if not w: continue
            if i + 1 >= len(g): break
            e = g.open[i+1]; sl = lo if w > 0 else hi; R = abs(e - sl)
            if R < 1.5: break
            tp = e + w*tpR*R; ex = None
            for j in range(i+1, min(len(g), i+1+hold)):
                if (w>0 and g.low[j] <= sl) or (w<0 and g.high[j] >= sl): ex = sl; break
                if (w>0 and g.high[j] >= tp) or (w<0 and g.low[j] <= tp): ex = tp; break
            if ex is None: ex = g.close[min(len(g)-1, i+hold)]
            cost = g.spread[i+1] + 0.15
            out.append((d, (w*(ex-e) - cost)/R)); break
    return pd.DataFrame(out, columns=["d", "R"])
for sess, lab in ((7.0, "LON"), (13.5, "NY")):
  for orn, tpR, hold, wk in itertools.product((6, 12), (1.5, 2.5), (24, 48), (1,)):
    t = run(sess, orn, tpR, hold, wk)
    f = [t[t.d < third[0]].R, t[(t.d >= third[0]) & (t.d < third[1])].R, t[t.d >= third[1]].R]
    res.append(dict(setup=lab, p=f"rng{orn} tp{tpR} hold{hold}", n=len(t), r1=f[0].mean(), r2=f[1].mean(), r3=f[2].mean(), avg=t.R.mean(), sumR=t.R.sum(), win=(t.R>0).mean()))
r = pd.DataFrame(res); r["all3"] = (r.r1>0)&(r.r2>0)&(r.r3>0)
print(r.round(3).to_string())
