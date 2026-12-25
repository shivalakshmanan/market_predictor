"""The live test. GitHub Actions runs `weekly`.

weekly              settle finished weeks, then decide the coming one if its window is open
rehearse FRIDAY     run one week end to end on real data and print it; nothing is scored or kept
lock                fix the rules; refused once a week has been decided
"""
import datetime as dt
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.postgres import PostgresSaver

from predictor import config as C, live, live_config as L, reports
from predictor.data import Store
from predictor.graph import Agent
from predictor.memory import Memory, connect
from scripts import fetch_data as F

LOCK = live.ROOT / "live" / "lock.json"
CALENDAR = live.ROOT / "live" / "report_dates.json"
# Everything that can change a decision or a score, including what the versions learned from the backtest.
LOCKED = ["predictor/*.py", "scripts/live.py", "scripts/fetch_data.py", "requirements*.txt", "results/backtest.json"]


def fingerprint():
    h = hashlib.sha256()
    for p in sorted(p for pattern in LOCKED for p in live.ROOT.glob(pattern)):
        h.update(p.relative_to(live.ROOT).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=float) + "\n")


def prices_for(tickers):
    with ThreadPoolExecutor(8) as ex:
        got = [p for _, p in ex.map(F.fetch_prices, sorted(set(tickers) | {C.BENCH})) if p is not None]
    return pd.concat(got)


def collect(friday):
    """Everything known about the coming week."""
    first, last = friday - dt.timedelta(days=3), friday + dt.timedelta(days=45)
    markets = sorted(filter(None, map(F.slim, F.fetch_events(first, last))), key=lambda m: (m["created_at"], m["event_id"]))
    calendar = json.loads(CALENDAR.read_text()) if CALENDAR.exists() else {}
    calendar = reports.update(calendar, friday)
    markets, how = reports.check_dates(markets, calendar, friday)
    monday, thursday = (friday + dt.timedelta(days=n) for n in (3, 6))
    markets = [m for m in markets if monday.isoformat() <= (m["est_report_date"] or "") <= thursday.isoformat()]
    with ThreadPoolExecutor(8) as ex:
        odds = dict(ex.map(F.fetch_odds, markets))
    store = Store(markets, odds, prices_for(m["ticker"] for m in markets))
    return store, calendar, how


def shortlist_for(friday):
    store, calendar, how = collect(friday)
    week = live.make_week(friday)
    if week.decision not in store.calendar:
        raise SystemExit(f"Yahoo has no QQQ price for {week.decision} yet. The next scheduled run tries again.")
    return week, live.shortlist(store, week, calendar, how), calendar


def run_versions(run_id, kind, week, rows, closed):
    pool = connect(os.environ["DATABASE_URL"])
    memory, saver = Memory(pool), PostgresSaver(pool)
    saver.setup()
    llm = ChatAnthropic(model=L.MODEL, max_tokens=16000, max_retries=6, timeout=300, effort=L.EFFORT)

    def agent_for(name):
        memory.start_run(f"{run_id}:{name}", kind, fingerprint())
        return Agent(llm, memory, f"{run_id}:{name}", L.MODEL, (L.PRICE_IN, L.PRICE_OUT), method="json_schema")

    before = memory.total_spend()
    versions, evidence = live.decide(agent_for, saver, run_id, week, rows, closed)
    print(f"Model cost: ${memory.total_spend() - before:.4f}")
    return versions, evidence


def weekly(now):
    if not LOCK.exists() or json.loads(LOCK.read_text())["sha256"] != fingerprint():
        raise SystemExit("The files differ from live/lock.json, so the rules have changed. Refusing to run.")
    for w in live.load_weeks():
        if "stock_returns" not in w and w["friday"] < (now.date() - dt.timedelta(days=6)).isoformat():
            store = Store([], {}, prices_for(s["ticker"] for s in w["shortlist"]))
            done = live.settle(w, store)
            if done:
                write(live.WEEKS / f"{w['friday']}.json", done)
                print("Settled", w["friday"])
    friday = live.current_friday(now)
    if friday is None or not L.FIRST_BUY <= friday.isoformat() <= L.LAST_BUY:
        return print("No decision is due now.")
    path = live.WEEKS / f"{friday}.json"
    if path.exists():
        return print(friday, "is already decided.")
    week, rows, calendar = shortlist_for(friday)
    closed = [w for w in live.load_weeks() if "stock_returns" in w]
    versions, evidence = run_versions(L.RUN_ID, "live", week, rows, closed)
    finished = dt.datetime.now(dt.UTC)
    if live.current_friday(finished) != friday:
        raise SystemExit("The market opened before the decision was finished. This week is skipped.")
    write(CALENDAR, calendar)
    write(path, {"friday": friday.isoformat(), "index": week.index, "decision": week.decision,
                 "decided_at": finished.isoformat(timespec="seconds"), "model": L.MODEL,
                 "rules": fingerprint(), "shortlist": rows, "evidence": evidence, "versions": versions})
    print("Decided", friday, {v: x["weights"] for v, x in versions.items()})


def rehearse(friday):
    week, rows, calendar = shortlist_for(friday)
    days = [d for d in calendar if d <= week.decision]
    print(f"{len(rows)} stocks; Nasdaq calendar has {len(days)} past days")
    for r in rows:
        print(" ", r["ticker"], r["expected_report"], r["date_check"], "| typical move", r["typical_move_pct"],
              "from", r["past_reports_used"], "reports")
    versions, evidence = run_versions(f"rehearsal-{os.environ.get('GITHUB_RUN_ID', 'local')}", "rehearsal", week, rows, [])
    print(json.dumps({"evidence": evidence, "versions": versions}, indent=1))


def main(args):
    if args == ["weekly"]:
        weekly(dt.datetime.now(dt.UTC))
    elif args == ["lock"]:
        if live.load_weeks():
            raise SystemExit("Refusing: the live test has started.")
        write(LOCK, {"sha256": fingerprint(), "locked_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "files": LOCKED})
    elif len(args) == 2 and args[0] == "rehearse":
        rehearse(dt.date.fromisoformat(args[1]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
