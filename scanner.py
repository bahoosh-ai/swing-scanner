#!/usr/bin/env python3
"""
Blue-chip swing-trade scanner (S&P 500, daily bars).

What it does each run
  1. Loads the S&P 500 list and ~6 years of daily prices (Yahoo Finance via yfinance).
  2. Looks for three classic swing setups that only fire inside an established uptrend.
  3. Backtests every setup on every stock's own history (entry next open, ATR stop/target,
     max 15-day hold) and blends that with the setup's record across the whole index.
  4. Drops anything with earnings inside the holding window, keeps max one pick per sector,
     and writes the 3 highest-probability setups to results/latest.json and latest.md.
  5. Updates results/history.csv with how earlier picks actually played out.

Nothing here is investment advice: "probability" means the historical hit rate of the same
rules, which is no guarantee of future results.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
UNIVERSE_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
FALLBACK_UNIVERSE = os.path.join(ROOT, "data", "sp500_fallback.csv")  # optional local copy

# ---- rule parameters (tune here) --------------------------------------------------------
STOP_ATR = 2.0          # stop  = signal close - 2.0 x ATR14
TARGET_ATR = 3.0        # target = signal close + 3.0 x ATR14  (1.5 : 1 reward/risk)
MAX_HOLD = 15           # trading days before a time exit at the close
MIN_DOLLAR_VOL = 50e6   # 20-day average dollar volume
SHRINK_K = 15           # how many "pooled" trades a stock's own record is blended with
MIN_STOCK_TRADES = 4    # need at least this many past signals on the stock itself
EARNINGS_BUFFER_DAYS = 22  # calendar days ~ 15 trading days
TOP_N = 3
LOOKBACK = "6y"

SETUPS = {
    "dip": "Oversold dip in uptrend (RSI-2 < 10, above 200-day)",
    "reclaim": "Pullback reclaim of 20-day EMA with MACD turning up",
    "breakout": "55-day high breakout on 1.5x volume",
}


# ---- data --------------------------------------------------------------------------------
def load_universe() -> pd.DataFrame:
    try:
        df = pd.read_csv(UNIVERSE_URL)
        if len(df) < 400:
            raise ValueError("short list")
    except Exception:
        if os.path.exists(FALLBACK_UNIVERSE):
            df = pd.read_csv(FALLBACK_UNIVERSE)
        else:  # second live source
            import io, urllib.request
            req = urllib.request.Request(WIKI_URL, headers={"User-Agent": "Mozilla/5.0"})
            html = urllib.request.urlopen(req, timeout=30).read().decode()
            df = pd.read_html(io.StringIO(html))[0]
    df = df.rename(columns={"Symbol": "symbol", "Security": "name", "GICS Sector": "sector"})
    df["yf"] = df["symbol"].str.replace(".", "-", regex=False)
    return df[["symbol", "yf", "name", "sector"]]


def fetch_prices(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i : i + 100]
        raw = yf.download(chunk, period=LOOKBACK, interval="1d", group_by="ticker",
                          auto_adjust=True, threads=True, progress=False)
        for t in chunk:
            try:
                d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(d) > 260:
                    out[t] = d
            except Exception:
                continue
    return out


def synthetic_prices(tickers: list[str], seed: int = 7) -> dict[str, pd.DataFrame]:
    """Random-walk prices for offline testing only."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=1500)
    out = {}
    for t in tickers:
        drift = rng.normal(0.0004, 0.0003)
        vol = rng.uniform(0.01, 0.025)
        r = rng.normal(drift, vol, len(idx))
        close = 100 * np.exp(np.cumsum(r))
        open_ = close * np.exp(rng.normal(0, vol / 3, len(idx)))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol / 2, len(idx))))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol / 2, len(idx))))
        volume = rng.uniform(2e6, 8e6, len(idx))
        out[t] = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                               "Volume": volume}, index=idx)
    return out


# ---- indicators & signals ---------------------------------------------------------------
def rsi(s: pd.Series, n: int) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def add_indicators(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    c = d["Close"]
    d["sma50"] = c.rolling(50).mean()
    d["sma200"] = c.rolling(200).mean()
    d["ema20"] = c.ewm(span=20, adjust=False).mean()
    d["rsi2"] = rsi(c, 2)
    d["rsi14"] = rsi(c, 14)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(),
                    (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    d["hi55"] = d["High"].rolling(55).max().shift(1)
    d["vol20"] = d["Volume"].rolling(20).mean()
    d["dollar_vol"] = (c * d["Volume"]).rolling(20).mean()

    uptrend = (c > d["sma200"]) & (d["sma50"] > d["sma200"]) & (d["sma200"] > d["sma200"].shift(20))
    d["sig_dip"] = uptrend & (d["rsi2"] < 10)
    d["sig_reclaim"] = (uptrend & (c > d["ema20"]) & (c.shift() <= d["ema20"].shift())
                        & d["rsi14"].between(40, 60) & (d["macd_hist"] > d["macd_hist"].shift()))
    d["sig_breakout"] = uptrend & (c > d["hi55"]) & (d["Volume"] > 1.5 * d["vol20"]) & (d["rsi14"] < 75)
    return d


# ---- trade simulation -------------------------------------------------------------------
def simulate(d: pd.DataFrame, i: int) -> dict | None:
    """Signal on bar i; buy next open; exit on stop/target/time. Returns None if no next bar."""
    if i + 1 >= len(d):
        return None
    close, atr = d["Close"].iat[i], d["atr"].iat[i]
    stop, target = close - STOP_ATR * atr, close + TARGET_ATR * atr
    entry = d["Open"].iat[i + 1]
    o, h, l, c = (d[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    last = min(i + MAX_HOLD, len(d) - 1)
    for j in range(i + 1, last + 1):
        if j > i + 1 and o[j] <= stop:            # gap through stop
            return _res(entry, o[j], "stop", j, d)
        if j > i + 1 and o[j] >= target:          # gap through target
            return _res(entry, o[j], "target", j, d)
        if j == i + 1 and entry <= stop:
            return _res(entry, entry, "stop", j, d)
        if l[j] <= stop:                           # conservative: stop checked before target
            return _res(entry, stop, "stop", j, d)
        if h[j] >= target:
            return _res(entry, max(target, entry), "target", j, d)
    if last < i + MAX_HOLD:
        return {"status": "open", "entry": float(entry)}
    return _res(entry, c[last], "time", last, d)


def _res(entry, exit_px, why, j, d):
    return {"status": why, "entry": float(entry), "exit": float(exit_px),
            "ret": float(exit_px / entry - 1), "exit_date": str(d.index[j].date())}


@dataclass
class Stat:
    n: int = 0
    wins: int = 0
    ret_sum: float = 0.0
    gross_win: float = 0.0
    gross_loss: float = 0.0

    def add(self, r: float):
        self.n += 1
        self.ret_sum += r
        if r > 0:
            self.wins += 1
            self.gross_win += r
        else:
            self.gross_loss += -r

    @property
    def wr(self):
        return self.wins / self.n if self.n else float("nan")

    @property
    def avg(self):
        return self.ret_sum / self.n if self.n else float("nan")

    @property
    def pf(self):
        return self.gross_win / self.gross_loss if self.gross_loss else float("inf")


def backtest(d: pd.DataFrame, setup: str) -> Stat:
    s = Stat()
    sig = d[f"sig_{setup}"].to_numpy()
    valid = d["atr"].notna().to_numpy()
    i, end = 210, len(d) - MAX_HOLD - 1
    while i < end:
        if sig[i] and valid[i]:
            r = simulate(d, i)
            if r and "ret" in r:
                s.add(r["ret"])
                i += MAX_HOLD          # no overlapping trades on the same stock
                continue
        i += 1
    return s


# ---- earnings ---------------------------------------------------------------------------
def next_earnings(ticker: str) -> dt.date | None:
    try:
        import yfinance as yf
        cal = yf.Ticker(ticker).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if dates:
            future = [x for x in dates if x >= dt.date.today()]
            return min(future) if future else None
    except Exception:
        pass
    return None


# ---- history tracker --------------------------------------------------------------------
HIST_COLS = ["signal_date", "ticker", "setup", "signal_close", "stop", "target", "status",
             "entry", "exit", "exit_date", "ret"]


def update_history(prices: dict[str, pd.DataFrame], hist_path: str) -> pd.DataFrame:
    if not os.path.exists(hist_path):
        return pd.DataFrame(columns=HIST_COLS)
    h = pd.read_csv(hist_path, dtype=object)
    for col in ("signal_close", "stop", "target"):
        h[col] = h[col].astype(float)
    for k, row in h.iterrows():
        if row["status"] not in ("pending", "open"):
            continue
        d = prices.get(row["ticker"])
        if d is None:
            continue
        d = d.copy()
        sd = pd.Timestamp(row["signal_date"])
        if sd not in d.index:
            continue
        i = d.index.get_loc(sd)
        # re-create the exact levels that were published
        d["atr"] = (row["signal_close"] - row["stop"]) / STOP_ATR
        d.loc[sd, "Close"] = row["signal_close"]
        r = simulate(d, i)
        if r is None:
            continue
        for key, val in r.items():
            h.at[k, key] = val
    return h


def history_summary(h: pd.DataFrame) -> dict:
    closed = h[h["status"].isin(["stop", "target", "time"])]
    if closed.empty:
        return {"closed": 0}
    rets = closed["ret"].astype(float)
    return {"closed": int(len(closed)), "win_rate": round(float((rets > 0).mean()), 3),
            "avg_return_pct": round(float(rets.mean() * 100), 2),
            "open": int(h["status"].isin(["pending", "open"]).sum())}


# ---- main -------------------------------------------------------------------------------
def run(offline: bool = False, limit: int | None = None) -> dict:
    uni = load_universe()
    if limit:
        uni = uni.head(limit)
    tickers = uni["yf"].tolist()
    fetch = synthetic_prices if offline else fetch_prices
    prices = fetch(tickers + ["SPY"])
    spy = prices.pop("SPY", None)
    meta = uni.set_index("yf")

    data = {t: add_indicators(d) for t, d in prices.items()}
    data_date = max(d.index[-1] for d in data.values())

    # per-stock and pooled backtests
    per_stock: dict[tuple[str, str], Stat] = {}
    pooled = {s: Stat() for s in SETUPS}
    for t, d in data.items():
        for s in SETUPS:
            st = backtest(d, s)
            per_stock[(t, s)] = st
            p = pooled[s]
            p.n += st.n; p.wins += st.wins; p.ret_sum += st.ret_sum
            p.gross_win += st.gross_win; p.gross_loss += st.gross_loss

    # today's candidates
    cands = []
    for t, d in data.items():
        last = d.iloc[-1]
        if d.index[-1] != data_date or last["dollar_vol"] < MIN_DOLLAR_VOL or pd.isna(last["atr"]):
            continue
        for s in SETUPS:
            if not bool(last[f"sig_{s}"]):
                continue
            st, pl = per_stock[(t, s)], pooled[s]
            if st.n < MIN_STOCK_TRADES:
                continue
            prob = (st.wins + SHRINK_K * pl.wr) / (st.n + SHRINK_K)
            exp_ret = (st.ret_sum + SHRINK_K * pl.avg) / (st.n + SHRINK_K)
            if exp_ret <= 0:
                continue
            close, atr = float(last["Close"]), float(last["atr"])
            cands.append({
                "ticker": t, "name": meta.at[t, "name"], "sector": meta.at[t, "sector"],
                "setup": s, "setup_desc": SETUPS[s],
                "last_close": round(close, 2),
                "stop": round(close - STOP_ATR * atr, 2),
                "target": round(close + TARGET_ATR * atr, 2),
                "reward_risk": round(TARGET_ATR / STOP_ATR, 2),
                "risk_pct": round(STOP_ATR * atr / close * 100, 2),
                "max_hold_days": MAX_HOLD,
                "prob_profit": round(prob, 3),
                "expected_return_pct": round(exp_ret * 100, 2),
                "stock_history": {"trades": st.n, "win_rate": round(st.wr, 3),
                                  "avg_return_pct": round(st.avg * 100, 2),
                                  "profit_factor": round(st.pf, 2) if math.isfinite(st.pf) else None},
                "indicators": {"rsi2": round(float(last["rsi2"]), 1),
                               "rsi14": round(float(last["rsi14"]), 1),
                               "pct_above_200d": round((close / last["sma200"] - 1) * 100, 1),
                               "atr": round(atr, 2)},
            })
    cands.sort(key=lambda c: (c["prob_profit"], c["expected_return_pct"]), reverse=True)

    # earnings filter + sector diversity
    picks, runners, skipped = [], [], []
    used_sectors, used_tickers = set(), set()
    for c in cands:
        if c["ticker"] in used_tickers:
            continue
        if len(picks) < TOP_N:
            ed = None if offline else next_earnings(c["ticker"])
            c["next_earnings"] = str(ed) if ed else None
            if ed and (ed - dt.date.today()).days <= EARNINGS_BUFFER_DAYS:
                skipped.append({"ticker": c["ticker"], "reason": f"earnings {ed}"})
                continue
            if c["sector"] in used_sectors:
                runners.append(c)
                continue
            picks.append(c); used_sectors.add(c["sector"]); used_tickers.add(c["ticker"])
        elif len(runners) < 5:
            runners.append(c)

    regime = None
    if spy is not None and len(spy) > 200:
        sc, s200 = spy["Close"].iloc[-1], spy["Close"].rolling(200).mean().iloc[-1]
        regime = {"spy_close": round(float(sc), 2), "spy_above_200d": bool(sc > s200),
                  "note": "Risk-on: index above its 200-day average." if sc > s200 else
                          "Caution: S&P 500 is below its 200-day average; long setups historically fail more often."}

    # history
    os.makedirs(RESULTS, exist_ok=True)
    hist_path = os.path.join(RESULTS, "history.csv")
    hist = update_history(prices, hist_path)
    for p in picks:
        if not ((hist["signal_date"] == str(data_date.date())) & (hist["ticker"] == p["ticker"])).any():
            hist.loc[len(hist)] = [str(data_date.date()), p["ticker"], p["setup"], p["last_close"],
                                   p["stop"], p["target"], "pending", None, None, None, None]

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "data_date": str(data_date.date()),
        "offline_test": offline,
        "universe_size": len(data),
        "signals_today": len(cands),
        "market_regime": regime,
        "rules": {"entry": "next session open (or a limit near last close)",
                  "stop_atr": STOP_ATR, "target_atr": TARGET_ATR, "max_hold_days": MAX_HOLD},
        "picks": picks,
        "runners_up": runners[:5],
        "skipped_for_earnings": skipped,
        "setup_stats_all_stocks": {s: {"trades": pooled[s].n, "win_rate": round(pooled[s].wr, 3),
                                       "avg_return_pct": round(pooled[s].avg * 100, 2)}
                                   for s in SETUPS},
        "track_record": history_summary(hist),
        "disclaimer": "Historical hit rates of mechanical rules; not investment advice.",
    }
    if not offline:
        hist.to_csv(hist_path, index=False)
    write_outputs(out)
    return out


def write_outputs(out: dict):
    suffix = "_offline_test" if out["offline_test"] else ""
    with open(os.path.join(RESULTS, f"latest{suffix}.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    L = [f"# Swing picks for {out['data_date']} close", ""]
    if out["market_regime"]:
        L += [f"**Market:** {out['market_regime']['note']}", ""]
    if not out["picks"]:
        L += ["No setups passed every filter today. Sitting out is a valid trade.", ""]
    for n, p in enumerate(out["picks"], 1):
        h = p["stock_history"]
        L += [f"## {n}. {p['ticker']} — {p['name']} ({p['sector']})",
              f"- Setup: {p['setup_desc']}",
              f"- Last close ${p['last_close']} · Stop ${p['stop']} (-{p['risk_pct']}%) · "
              f"Target ${p['target']} · R:R {p['reward_risk']}",
              f"- Estimated probability of profit: **{p['prob_profit']*100:.0f}%** "
              f"(stock's own record {h['trades']} trades, {h['win_rate']*100:.0f}% wins)",
              f"- Expected return per trade: {p['expected_return_pct']}% · Max hold {p['max_hold_days']} days",
              f"- Next earnings: {p.get('next_earnings') or 'not within window / unknown'}", ""]
    tr = out["track_record"]
    if tr.get("closed"):
        L += [f"**Track record so far:** {tr['closed']} closed picks, {tr['win_rate']*100:.0f}% profitable, "
              f"avg {tr['avg_return_pct']}% per trade.", ""]
    L += [f"_{out['disclaimer']}_"]
    with open(os.path.join(RESULTS, f"latest{suffix}.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use synthetic prices (testing)")
    ap.add_argument("--limit", type=int, help="scan only the first N tickers")
    a = ap.parse_args()
    res = run(offline=a.offline, limit=a.limit)
    print(json.dumps({k: res[k] for k in ("data_date", "universe_size", "signals_today")}, indent=2))
    for p in res["picks"]:
        print(f"{p['ticker']:6} {p['setup']:9} p={p['prob_profit']:.2f} close={p['last_close']} "
              f"stop={p['stop']} target={p['target']}")
    sys.exit(0)
