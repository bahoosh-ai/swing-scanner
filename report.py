#!/usr/bin/env python3
"""
Builds results/track_record.xlsx: every pick the scanner has published (US and Toronto),
what it predicted, and what actually happened.

Sources (all written by scanner.py):
  results/archive/<date>.json, results/archive/tsx_<date>.json  -> the predictions
  results/history.csv, results/tsx_history.csv                   -> the outcomes

Run by scanner.py after every scan, or on its own:  python report.py
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "track_record.xlsx")
MARKETS = {"": ("US", "S&P 500", "US$"), "tsx_": ("TSX", "S&P/TSX 60", "C$")}
SETUP_NAMES = {"dip": "Oversold dip", "reclaim": "20-day EMA reclaim", "breakout": "55-day breakout"}
CLOSED = ("stop", "target", "time")

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
HEAD_FONT = Font(name=FONT, bold=True, color="FFFFFF")
BODY = Font(name=FONT, size=10)
BOLD = Font(name=FONT, size=10, bold=True)
TITLE = Font(name=FONT, size=14, bold=True)
NOTE = Font(name=FONT, size=9, italic=True, color="595959")


def load_runs() -> list[dict]:
    runs = []
    for path in glob.glob(os.path.join(RESULTS, "archive", "*.json")):
        name = os.path.basename(path)
        prefix = "tsx_" if name.startswith("tsx_") else ""
        try:
            with open(path) as f:
                r = json.load(f)
        except Exception:
            continue
        r["_prefix"] = prefix
        runs.append(r)
    runs.sort(key=lambda r: (r.get("data_date", ""), r["_prefix"]))
    return runs


def last_prices(tickers: list[str]) -> dict[str, float]:
    """Latest close for still-open picks (for an unrealized return). Best effort."""
    if not tickers:
        return {}
    try:
        import yfinance as yf
        raw = yf.download(sorted(set(tickers)), period="5d", interval="1d", auto_adjust=True,
                          group_by="ticker", progress=False, threads=True)
        out = {}
        for t in set(tickers):
            try:
                s = (raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw)["Close"].dropna()
                if len(s):
                    out[t] = float(s.iloc[-1])
            except Exception:
                pass
        return out
    except Exception:
        return {}


def collect(fetch_prices: bool = True) -> tuple[list[dict], list[dict]]:
    runs = load_runs()
    pred = {}
    for r in runs:
        for p in r.get("picks", []):
            pred[(r["_prefix"], r["data_date"], p["ticker"])] = p

    picks = []
    for prefix, (mkt, _, cur) in MARKETS.items():
        path = os.path.join(RESULTS, f"{prefix}history.csv")
        if not os.path.exists(path):
            continue
        h = pd.read_csv(path, dtype=object)
        for _, row in h.iterrows():
            p = pred.get((prefix, row["signal_date"], row["ticker"]), {})
            f = lambda k: None if pd.isna(row.get(k)) else row.get(k)
            num = lambda k: None if f(k) is None else float(f(k))
            picks.append({
                "date": row["signal_date"], "market": mkt, "currency": cur, "ticker": row["ticker"],
                "name": p.get("name", ""), "sector": p.get("sector", ""),
                "setup": SETUP_NAMES.get(row["setup"], row["setup"]),
                "close": num("signal_close"), "stop": num("stop"), "target": num("target"),
                "prob": p.get("prob_profit"), "exp_ret": (p["expected_return_pct"] / 100) if "expected_return_pct" in p else None,
                "status": row["status"], "entry": num("entry"),
                "exit_date": f("exit_date"), "exit": num("exit"), "ret": num("ret"),
            })
    picks.sort(key=lambda x: (x["date"], x["market"], x["ticker"]), reverse=True)

    open_tickers = [p["ticker"] for p in picks if p["status"] == "open"]
    prices = last_prices(open_tickers) if fetch_prices else {}
    for p in picks:
        p["last"] = prices.get(p["ticker"]) if p["status"] == "open" else None
    return picks, runs


def header(ws, row: int, labels: list[str]):
    for c, label in enumerate(labels, 1):
        cell = ws.cell(row=row, column=c, value=label)
        cell.font, cell.fill = HEAD_FONT, HEAD_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 32


def build(fetch_prices: bool = True, out: str = OUT) -> str:
    picks, runs = collect(fetch_prices)
    wb = Workbook()
    wb.calculation.fullCalcOnLoad = True

    # ---------------- All Picks ----------------
    ws = wb.active
    ws.title = "All Picks"
    cols = ["Signal date", "Market", "Ticker", "Company", "Sector", "Setup", "Signal close", "Stop",
            "Target", "Predicted P(profit)", "Predicted return", "Entry (next open)", "Status",
            "Exit date", "Exit price", "Actual return", "Last price (open picks)",
            "Return so far", "Outcome", "Prediction right?"]
    header(ws, 1, cols)
    n = len(picks)
    for i, p in enumerate(picks, start=2):
        vals = [dt.date.fromisoformat(p["date"]), p["market"], p["ticker"], p["name"], p["sector"],
                p["setup"], p["close"], p["stop"], p["target"], p["prob"], p["exp_ret"], p["entry"],
                p["status"], dt.date.fromisoformat(p["exit_date"]) if p["exit_date"] else None,
                p["exit"], p["ret"], p["last"]]
        for c, v in enumerate(vals, 1):
            ws.cell(row=i, column=c, value=v).font = BODY
        # Return so far: realised if closed, else last price vs entry
        ws.cell(row=i, column=18, value=f'=IF(P{i}<>"",P{i},IF(AND(Q{i}<>"",L{i}<>""),Q{i}/L{i}-1,""))').font = BODY
        ws.cell(row=i, column=19, value=(f'=IF(OR(M{i}="stop",M{i}="target",M{i}="time"),'
                                         f'IF(P{i}>0,"Win","Loss"),IF(M{i}="open","Open","Pending entry"))')).font = BODY
        ws.cell(row=i, column=20, value=(f'=IF(OR(S{i}="Win",S{i}="Loss"),IF(J{i}="","",'
                                         f'IF((J{i}>=0.5)=(S{i}="Win"),"Yes","No")),"")')).font = BODY
        ws.cell(row=i, column=1).number_format = "yyyy-mm-dd"
        ws.cell(row=i, column=14).number_format = "yyyy-mm-dd"
        for c in (7, 8, 9, 12, 15, 17):
            ws.cell(row=i, column=c).number_format = "#,##0.00"
        for c in (10, 11, 16, 18):
            ws.cell(row=i, column=c).number_format = "0.0%;-0.0%;0.0%"
    last = max(n + 1, 2)
    widths = [11, 8, 9, 26, 20, 18, 10, 10, 10, 11, 10, 11, 9, 11, 10, 10, 11, 10, 12, 11]
    for c, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:T{last}"
    green, red, grey = (PatternFill("solid", fgColor=x) for x in ("C6EFCE", "FFC7CE", "EDEDED"))
    ws.conditional_formatting.add(f"S2:S{last}", FormulaRule(formula=['S2="Win"'], fill=green))
    ws.conditional_formatting.add(f"S2:S{last}", FormulaRule(formula=['S2="Loss"'], fill=red))
    ws.conditional_formatting.add(f"S2:S{last}", FormulaRule(formula=['S2="Open"'], fill=grey))
    ws.conditional_formatting.add(f"R2:R{last}", FormulaRule(formula=['AND(ISNUMBER(R2),R2>0)'], font=Font(color="006100")))
    ws.conditional_formatting.add(f"R2:R{last}", FormulaRule(formula=['AND(ISNUMBER(R2),R2<0)'], font=Font(color="9C0006")))

    # ---------------- Summary ----------------
    sm = wb.create_sheet("Summary", 0)
    sm["A1"] = "Swing scanner track record"; sm["A1"].font = TITLE
    sm["A2"] = f"Rebuilt automatically after every scan. Last update: {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC"
    sm["A2"].font = NOTE
    R = "'All Picks'!"
    rng = lambda col: f"{R}${col}$2:${col}${last}"

    def block(top: int, title: str, keys: list[tuple[str, str]], key_col: str):
        sm.cell(row=top, column=1, value=title).font = BOLD
        labels = ["", "Picks published", "Closed", "Wins", "Actual win rate", "Avg predicted P(profit) (closed)",
                  "Avg actual return (closed)", "Avg predicted return (closed)", "Still open",
                  "Avg return so far (open)", "Prediction hit rate"]
        header(sm, top + 1, labels)
        for j, (label, crit) in enumerate(keys):
            r = top + 2 + j
            c = f'{rng(key_col)},"{crit}"'
            closed = f'COUNTIFS({c},{rng("S")},"Win")+COUNTIFS({c},{rng("S")},"Loss")'
            f = {
                1: label,
                2: f'=COUNTIFS({c})',
                3: f'={closed}',
                4: f'=COUNTIFS({c},{rng("S")},"Win")',
                5: f'=IF(C{r}=0,"",D{r}/C{r})',
                6: f'=IF(C{r}=0,"",(SUMIFS({rng("J")},{c},{rng("S")},"Win")+SUMIFS({rng("J")},{c},{rng("S")},"Loss"))/C{r})',
                7: f'=IF(C{r}=0,"",SUMIFS({rng("P")},{c},{rng("M")},"<>open",{rng("M")},"<>pending")/C{r})',
                8: f'=IF(C{r}=0,"",(SUMIFS({rng("K")},{c},{rng("S")},"Win")+SUMIFS({rng("K")},{c},{rng("S")},"Loss"))/C{r})',
                9: f'=COUNTIFS({c},{rng("S")},"Open")',
                10: f'=IF(COUNTIFS({c},{rng("S")},"Open",{rng("R")},">-1000")=0,"",AVERAGEIFS({rng("R")},{c},{rng("S")},"Open",{rng("R")},">-1000"))',
                11: f'=IF(COUNTIFS({c},{rng("T")},"Yes")+COUNTIFS({c},{rng("T")},"No")=0,"",COUNTIFS({c},{rng("T")},"Yes")/(COUNTIFS({c},{rng("T")},"Yes")+COUNTIFS({c},{rng("T")},"No")))',
            }
            for col, v in f.items():
                cell = sm.cell(row=r, column=col, value=v)
                cell.font = BOLD if col == 1 else BODY
                if col in (5, 6, 7, 8, 10, 11):
                    cell.number_format = "0.0%;-0.0%;0.0%"
        return top + 2 + len(keys)

    nxt = block(4, "By market", [("US (S&P 500)", "US"), ("Toronto (TSX 60)", "TSX"), ("All markets", "*")], "B")
    block(nxt + 1, "By setup", [(v, v) for v in SETUP_NAMES.values()], "F")
    sm.column_dimensions["A"].width = 22
    for c in range(2, 12):
        sm.column_dimensions[get_column_letter(c)].width = 14
    notes_row = nxt + 7
    for k, text in enumerate([
        "How to read it: 'Avg predicted P(profit)' is what the backtest promised; 'Actual win rate' is what happened. "
        "If actual stays well below predicted after 30+ closed trades, the edge isn't real.",
        "A pick is a Win when it closes with a positive return (target hit, or time exit above entry), a Loss otherwise. "
        "'Prediction right?' counts a pick as correct when P(profit) >= 50% and it won, or < 50% and it lost.",
        "Returns are per trade before commissions, FX and taxes. Historical hit rates, not a guarantee. Not investment advice.",
    ]):
        c = sm.cell(row=notes_row + k, column=1, value=text)
        c.font = NOTE

    # ---------------- Daily Runs ----------------
    dr = wb.create_sheet("Daily Runs")
    header(dr, 1, ["Data date", "Market", "Stocks scanned", "Setups found", "Picks", "Tickers picked",
                   "Index above 200-day?", "Generated (UTC)"])
    for i, r in enumerate(sorted(runs, key=lambda r: (r.get("data_date", ""), r["_prefix"]), reverse=True), start=2):
        reg = r.get("market_regime") or {}
        vals = [dt.date.fromisoformat(r["data_date"]), MARKETS[r["_prefix"]][0], r.get("universe_size"),
                r.get("signals_today"), len(r.get("picks", [])),
                ", ".join(p["ticker"] for p in r.get("picks", [])) or "none",
                "Yes" if reg.get("spy_above_200d") else ("No" if reg else ""), r.get("generated_utc")]
        for c, v in enumerate(vals, 1):
            dr.cell(row=i, column=c, value=v).font = BODY
        dr.cell(row=i, column=1).number_format = "yyyy-mm-dd"
    for c, w in enumerate([11, 8, 12, 12, 8, 34, 14, 17], 1):
        dr.column_dimensions[get_column_letter(c)].width = w
    dr.freeze_panes = "A2"

    os.makedirs(os.path.dirname(out), exist_ok=True)
    wb.save(out)
    return out


if __name__ == "__main__":
    print(build())
