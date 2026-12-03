import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
BLUE,RED,GREY="#2a6fdb","#d94841","#888888"
# Chart 1: avg R per setup, zero vs realistic cost
a=pd.read_csv("results/bn_results_0.csv"); b=pd.read_csv("results/bn_results_0.0001.csv")
a["k"]=a.setup+" | "+a.params; b["k"]=b.setup+" | "+b.params
m=a.merge(b[["k","avg"]],on="k",suffixes=("0","c"))
m["grp"]=m.setup.str.split().str[0]
g=m.groupby("grp")[["avg0","avgc"]].mean()
fig,ax=plt.subplots(1,2,figsize=(12,4.8))
x=np.arange(len(g)); w=.38
ax[0].bar(x-w/2,g.avg0,w,color=BLUE,label="Zero cost"); ax[0].bar(x+w/2,g.avgc,w,color=RED,label="Realistic cost (~$0.45/trade)")
ax[0].axhline(0,color="k",lw=.8); ax[0].set_xticks(x); ax[0].set_xticklabels(g.index); ax[0].set_ylabel("Avg R per trade (mean of param sets)")
ax[0].set_title("Setup families A-F: edge vs cost"); ax[0].legend(frameon=False)
ax[1].scatter(m.avg0,m.avgc,c=np.where(m.all3_pos.values,BLUE,GREY),s=25)
lim=[min(m.avg0.min(),m.avgc.min())-.02,max(m.avg0.max(),m.avgc.max())+.02]
ax[1].plot(lim,lim,"--",color=GREY,lw=.8); ax[1].axhline(0,color="k",lw=.6); ax[1].axvline(0,color="k",lw=.6)
ax[1].set_xlabel("Avg R, zero cost"); ax[1].set_ylabel("Avg R, realistic cost"); ax[1].set_title("All 44 parameter sets: cost shifts every point down")
fig.suptitle("12 months of real XAUUSDT order flow: 8/44 sets positive in all 3 blocks at zero cost, 0/44 with costs",y=1.0,fontsize=11)
fig.tight_layout(); fig.savefig("charts/chart1_orderflow_costs.png",dpi=160)
# Chart 2: 3-block results at realistic cost
fig,ax=plt.subplots(figsize=(7,4.5))
for c,col,l in [("r1",BLUE,"Block 1"),("r2","#5fa8d3","Block 2"),("r3",RED,"Block 3")]:
    ax.hist(b[c],bins=15,alpha=.55,color=col,label=l)
ax.axvline(0,color="k"); ax.set_xlabel("Avg R per trade"); ax.set_ylabel("# of parameter sets"); ax.set_title("Realistic cost: results by time block"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("charts/chart2_blocks.png",dpi=160)
# Chart 3: daily ML (long/short, scaled to 10% vol) vs raw gold buy-and-hold
d=pd.read_csv("results/ml_daily_out.csv",parse_dates=["date"]).set_index("date")
ml=d.ret
fig,ax=plt.subplots(figsize=(9,4.5))
ax.plot(d.index,(1+d.fw).cumprod(),color=GREY,label="Buy & hold gold (raw, higher volatility)")
ax.plot(d.index,(1+ml).cumprod(),color=RED,label="Daily ML long/short (scaled to 10% vol)")
ax.set_yscale("log"); ax.set_title("Daily gold ML vs buy-and-hold (out-of-sample); compare Sharpe, not the lines"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("charts/chart3_daily_ml.png",dpi=160)
sh=lambda r:r.mean()/r.std()*np.sqrt(252)
print("sharpe ml",sh(ml),"bh",sh(d.fw))
