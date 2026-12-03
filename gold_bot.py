"""Gold bot: analyses COMEX Micro Gold futures (MGC=F) and trades gold on MetaTrader 5.

Data   : GC=F daily candles with real futures volume (Yahoo Finance), closed days only.
Setup  : see strategy() below. It is the ONLY place to change when you have your own setup.
Trading: MetaTrader 5 terminal installed on this PC, symbol SYMBOL (default "GOLD" on FxPro).

Safety (all on by default):
  * default mode is DRY: decisions are logged, no order is sent.
  * --trade sends real orders, but only on a DEMO account unless --allow-real is also given.
  * every order carries a stop loss; risk per trade 1% of equity; spread filter;
    daily loss limit; one position at a time, identified by MAGIC.

Usage:
  python gold_bot.py                 # dry run forever
  python gold_bot.py --trade         # demo trading
  python gold_bot.py --once          # one pass then exit
  python gold_bot.py --status
"""
import argparse, json, logging, os, time
import numpy as np
import pandas as pd

SYMBOL = "GOLD"
DATA_TICKER = "GC=F"
MAGIC = 26120301
RISK = 0.01
DAILY_HALT = 0.03
MAX_SPREAD_ATR = 0.05      # skip entries if spread > 5% of daily ATR
DON_N, ATR_MULT, ATR_N = 55, 3.0, 14
HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "gold_state.json")
log = logging.getLogger("gold")


# ------------------------------------------------------------------ data
def get_candles():
    """Closed DAILY candles of COMEX gold futures (GC=F, real volume) from Yahoo Finance."""
    import yfinance as yf
    d = yf.download(DATA_TICKER, period="3y", interval="1d", progress=False, auto_adjust=False)
    d.columns = [c[0].lower() for c in d.columns]
    d.index = d.index.tz_localize(None)
    d = d[["open", "high", "low", "close", "volume"]].dropna()
    d.index.name = "ts"
    d = d.reset_index()
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    return d[d.ts < today].reset_index(drop=True)  # only fully closed days


# -------------------------------------------------------------- strategy
def analyse(df):
    """Long-only Donchian trend on daily closes: enter when close > highest close of last N days,
    exit when close < lowest close of last N/2 days. Stop = ATR_MULT x ATR (trailing).
    Validated on 2001-2026 gold futures in 3 separate eras (all positive)."""
    h, l, c = df.high, df.low, df.close
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / ATR_N, adjust=False).mean()
    hh = c.rolling(DON_N).max().shift(1)
    xl = c.rolling(DON_N // 2).min().shift(1)
    state, prev = 0, 0
    for i in range(DON_N + 2, len(df)):
        prev = state
        if state == 0 and c.iat[i] > hh.iat[i]:
            state = 1
        elif state == 1 and c.iat[i] < xl.iat[i]:
            state = 0
    j = len(df) - 1
    return dict(want=state, fresh=(state == 1 and prev == 0), atr=float(atr.iloc[j]), close=float(c.iloc[j]),
                ts=str(df.ts.iloc[j]),
                reason=f"close {c.iloc[j]:.1f} vs {DON_N}d-high {hh.iloc[j]:.1f} / {DON_N//2}d-low {xl.iloc[j]:.1f}")

# ------------------------------------------------------------------- MT5
def mt5_init(allow_real, trade):
    import MetaTrader5 as mt5
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    acc = mt5.account_info()
    demo = acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
    if trade and not demo and not allow_real:
        raise RuntimeError("Refusing to trade: account is not DEMO (use --allow-real to override)")
    if not mt5.symbol_select(SYMBOL, True):
        raise RuntimeError(f"symbol {SYMBOL} not available")
    log.info("MT5 account %s %s demo=%s equity %.2f", acc.server, acc.currency, demo, acc.equity)
    return mt5


def my_position(mt5):
    ps = mt5.positions_get(symbol=SYMBOL) or []
    ps = [p for p in ps if p.magic == MAGIC]
    return ps[0] if ps else None


def lots_for(mt5, risk_money, sl_dist):
    si = mt5.symbol_info(SYMBOL)
    ticks = sl_dist / si.trade_tick_size
    lot = risk_money / (ticks * si.trade_tick_value)
    step = si.volume_step
    lot = np.floor(lot / step) * step
    if lot < si.volume_min:
        return 0.0  # even the smallest lot would risk more than allowed
    return float(min(lot, si.volume_max))


def send(mt5, request):
    r = mt5.order_send(request)
    if r is None or r.retcode != mt5.TRADE_RETCODE_DONE:
        log.error("order failed: %s", r)
        return False
    log.info("order ok: %s", r.comment)
    return True


def filling(mt5):
    m = mt5.symbol_info(SYMBOL).filling_mode
    if m & 1:
        return mt5.ORDER_FILLING_FOK
    if m & 2:
        return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN


def close_position(mt5, p, trade, why):
    log.info("CLOSE %s %.2f lots (%s)", "BUY" if p.type == 0 else "SELL", p.volume, why)
    if not trade:
        return True
    tick = mt5.symbol_info_tick(SYMBOL)
    buy = p.type == mt5.POSITION_TYPE_BUY
    return send(mt5, dict(action=mt5.TRADE_ACTION_DEAL, symbol=SYMBOL, volume=p.volume,
                          type=mt5.ORDER_TYPE_SELL if buy else mt5.ORDER_TYPE_BUY, position=p.ticket,
                          price=tick.bid if buy else tick.ask, deviation=30, magic=MAGIC,
                          comment="gold_bot close", type_time=mt5.ORDER_TIME_GTC, type_filling=filling(mt5)))


def open_position(mt5, want, atr, trade):
    si, tick, acc = mt5.symbol_info(SYMBOL), mt5.symbol_info_tick(SYMBOL), mt5.account_info()
    spread = tick.ask - tick.bid
    if spread > MAX_SPREAD_ATR * atr:
        log.warning("spread %.2f too wide vs ATR %.2f, skip entry", spread, atr)
        return
    dist = ATR_MULT * atr
    price = tick.ask if want > 0 else tick.bid
    sl = round(price - want * dist, si.digits)
    lot = lots_for(mt5, acc.equity * RISK, dist)
    if lot <= 0:
        need = dist / si.trade_tick_size * si.trade_tick_value * si.volume_min
        log.warning("SKIP entry: smallest lot risks %.0f %s but limit is %.0f (equity %.0f). Needs equity >= %.0f",
                    need, acc.currency, acc.equity * RISK, acc.equity, need / RISK)
        return
    log.info("OPEN %s %.2f lots @ %.2f SL %.2f (risk %.0f %s)", "BUY" if want > 0 else "SELL", lot, price, sl,
             acc.equity * RISK, acc.currency)
    if not trade:
        return
    margin = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY if want > 0 else mt5.ORDER_TYPE_SELL, SYMBOL, lot, price)
    if margin is not None and margin > acc.margin_free * 0.5:
        log.warning("margin %.2f too high, skip", margin)
        return
    send(mt5, dict(action=mt5.TRADE_ACTION_DEAL, symbol=SYMBOL, volume=lot,
                   type=mt5.ORDER_TYPE_BUY if want > 0 else mt5.ORDER_TYPE_SELL, price=price, sl=sl,
                   deviation=30, magic=MAGIC, comment="gold_bot", type_time=mt5.ORDER_TIME_GTC,
                   type_filling=filling(mt5)))


def trail(mt5, p, atr, trade):
    tick = mt5.symbol_info_tick(SYMBOL)
    digits = mt5.symbol_info(SYMBOL).digits
    if p.type == mt5.POSITION_TYPE_BUY:
        new = round(tick.bid - ATR_MULT * atr, digits)
        better = new > p.sl
    else:
        new = round(tick.ask + ATR_MULT * atr, digits)
        better = p.sl == 0 or new < p.sl
    if better:
        log.info("TRAIL SL %.2f -> %.2f", p.sl, new)
        if trade:
            send(mt5, dict(action=mt5.TRADE_ACTION_SLTP, symbol=SYMBOL, position=p.ticket, sl=new, tp=p.tp,
                           magic=MAGIC))


# ------------------------------------------------------------------ loop
def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"last_ts": None, "day": None, "day_eq": None,
                                                                   "halted": False}


def step(mt5, st, trade):
    df = get_candles()
    a = analyse(df)
    acc = mt5.account_info()
    today = str(pd.Timestamp.now('UTC').date())
    if st["day"] != today:
        st.update(day=today, day_eq=acc.equity, halted=False)
    if not st["halted"] and (acc.equity - st["day_eq"]) / st["day_eq"] <= -DAILY_HALT:
        st["halted"] = True
        log.warning("daily loss limit hit: no new entries today")
    if a["ts"] == st["last_ts"]:
        return
    log.info("new daily candle %s | %s | want=%+d | GC close %.1f ATR %.2f", a["ts"], a["reason"], a["want"],
             a["close"], a["atr"])
    p = my_position(mt5)
    if p is not None:
        cur = 1 if p.type == mt5.POSITION_TYPE_BUY else -1
        if cur != a["want"]:
            if close_position(mt5, p, trade, "signal"):
                p = None
        else:
            trail(mt5, p, a["atr"], trade)
    if p is None and a["fresh"] and not st["halted"]:
        open_position(mt5, a["want"], a["atr"], trade)
    st["last_ts"] = a["ts"]
    json.dump(st, open(STATE, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trade", action="store_true")
    ap.add_argument("--allow-real", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(HERE, "gold_bot.log"))])
    mt5 = mt5_init(a.allow_real, a.trade)
    if a.status:
        p = my_position(mt5)
        print("position:", p)
        print("analysis:", analyse(get_candles()))
        return
    log.info("gold bot started, mode=%s", "TRADE" if a.trade else "DRY-RUN")
    st = load_state()
    while True:
        try:
            step(mt5, st, a.trade)
        except Exception as e:
            log.error("step failed: %s", e)
        if a.once:
            break
        time.sleep(60)
    mt5.shutdown()


if __name__ == "__main__":
    main()
