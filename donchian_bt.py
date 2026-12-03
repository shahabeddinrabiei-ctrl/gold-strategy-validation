import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
df=pd.read_csv("GC_1d.csv",parse_dates=["ts"]); df=df[df.ts>="2001-01-01"].reset_index(drop=True)
N,K,AN,RISK,COST=55,3.0,14,0.01,0.0005
o,h,l,c=df.open.values,df.high.values,df.low.values,df.close.values
pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
atr=pd.Series(tr).ewm(alpha=1/AN,adjust=False).mean().values
hh=pd.Series(c).rolling(N).max().shift(1).values; xl=pd.Series(c).rolling(N//2).min().shift(1).values
eq=np.ones(len(df)); pos=0; ent=stop=hi=0; units=0; trades=[]; E=1.0
for i in range(N+2,len(df)):
    # carry position through day i
    if pos:
        stop=max(stop,hi-K*atr[i-1])
        if l[i]<=stop:
            px=min(o[i],stop); E+=units*(px-ent)-units*px*COST; trades.append((df.ts[i],(px-ent)/ent)); pos=0
        else:
            hi=max(hi,c[i])
    mtm=E+(units*(c[i]-ent) if pos else 0)
    eq[i]=mtm
    # signals at close i -> act at next open
    if i+1<len(df):
        if pos and c[i]<xl[i]:
            px=o[i+1]; E+=units*(px-ent)-units*px*COST; trades.append((df.ts[i+1],(px-ent)/ent)); pos=0
        elif not pos and c[i]>hh[i]:
            ent=o[i+1]; hi=c[i]; stop=ent-K*atr[i]; units=RISK*E/(K*atr[i]); E-=units*ent*COST; pos=1
eq=pd.Series(eq,index=df.ts); eq[:N+2]=1.0
bh=pd.Series(c/c[N+2],index=df.ts); bh[:N+2]=np.nan
r=eq.pct_change().fillna(0); yrs=(df.ts.iloc[-1]-df.ts.iloc[N+2]).days/365.25
cagr=eq.iloc[-1]**(1/yrs)-1; dd=(eq/eq.cummax()-1).min(); sh=r[N+2:].mean()/r[N+2:].std()*np.sqrt(252)
tp=pd.DataFrame(trades,columns=["d","ret"])
print(f"CAGR {cagr:.2%} maxDD {dd:.2%} Sharpe {sh:.2f} trades {len(tp)} win {(tp.ret>0).mean():.0%} avg {tp.ret.mean():.2%} final {eq.iloc[-1]:.2f}")
bhc=(c[-1]/c[N+2])**(1/yrs)-1; bhdd=(bh/bh.cummax()-1).min(); print(f"BH CAGR {bhc:.2%} maxDD {bhdd:.2%}")
for a,b in [("2001","2008"),("2009","2016"),("2017","2026")]:
    s=eq[a:b]; print(a,b,f"ret {s.iloc[-1]/s.iloc[0]-1:.1%}","BH",f"{c[df.ts<=s.index[-1]][-1]/c[df.ts>=s.index[0]][0]-1:.0%}")
yr=eq.resample("YE").last().pct_change(); print((yr*100).round(1).to_string())
fig,ax=plt.subplots(2,1,figsize=(9,6.5),sharex=True,gridspec_kw={"height_ratios":[3,1.2]})
ax[0].plot(eq.index,eq,color="#2a6fdb",label=f"Donchian 55/27, 1% risk (CAGR {cagr:.1%}, maxDD {dd:.0%})")
ax[0].set_yscale("log"); ax[0].legend(frameon=False,loc="upper left"); ax[0].set_title("Daily gold Donchian breakout, 2001-2026 (after 0.05%/side costs)")
for a in ("2001-01-01","2009-01-01","2017-01-01"): ax[0].axvline(pd.Timestamp(a),color="#bbb",lw=.8)
ax[1].fill_between(eq.index,(eq/eq.cummax()-1)*100,0,color="#d94841",alpha=.6); ax[1].set_ylabel("Drawdown %")
fig.tight_layout(); fig.savefig("chart4_donchian.png",dpi=160)
