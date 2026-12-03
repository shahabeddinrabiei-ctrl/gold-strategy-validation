import urllib.request, json, pandas as pd
for tk, nm in (("DX-Y.NYB","dxy"),("^TNX","tnx"),("^VIX","vix"),("^GSPC","spx"),("SI=F","si"),("CL=F","oil"),("^IRX","irx")):
    u = f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}?period1=946684800&period2=1796000000&interval=1d"
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent":"Mozilla/5.0"}), timeout=60))["chart"]["result"][0]
        d = pd.DataFrame({"date": pd.to_datetime(r["timestamp"], unit="s").normalize(), nm: r["indicators"]["quote"][0]["close"]}).dropna()
        d.to_csv(f"macro_{nm}.csv", index=False); print(nm, len(d), d.date.min().date(), d.date.max().date())
    except Exception as e: print(nm, "ERR", e)
