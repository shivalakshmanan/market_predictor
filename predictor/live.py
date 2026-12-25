"""One week of the live test: collect, decide with four versions, and later settle."""
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config as C
from . import live_config as L
from .data import NY, Week
from .evidence import patterns, track_record
from .graph import build_graph, run_week
from .live_graph import build
from .live_report import WEEKS, load_weeks
from .reports import already_reported, typical_move

ROOT = Path(__file__).resolve().parents[1]
BACKTEST = ROOT / "results" / "backtest.json"
NEW_FIELDS = ("typical_move_pct", "past_reports_used")   # v1 never had these
RECORD_ONLY = ("past_reports_used",)   # saved for the record; the agents would only argue about it


def expected_decision(friday):
    thursday = friday - dt.timedelta(days=1)
    return thursday if thursday.isoformat() not in L.HOLIDAY_THURSDAYS else thursday - dt.timedelta(days=1)


def current_friday(now):
    """The Friday whose decision window is open: Thursday 4:30 pm to Friday 9:15 am in New York."""
    ny = now.astimezone(NY)
    if ny.weekday() == 3 and ny.time() >= dt.time(16, 30):
        return ny.date() + dt.timedelta(days=1)
    if ny.weekday() == 4 and ny.time() < dt.time(9, 15):
        return ny.date()
    return None


def make_week(friday):
    index = (friday - dt.date.fromisoformat(C.FIRST_BUY)).days // 7
    return Week(index, -1, expected_decision(friday).isoformat(), "", "")   # buy and sell days are known later


def shortlist(store, week):
    """v1's scout, without companies that seem to have reported already."""
    fresh = [m for m in store.markets if m["ticker"] in store.prices
             and not already_reported(store.prices[m["ticker"]], week.decision)]
    rows = store.with_markets(fresh).shortlist(week)
    for r in rows:
        r["typical_move_pct"], r["past_reports_used"] = typical_move(
            store.prices[r["ticker"]], week.decision, r["volatility_60d_annual_pct"])
    return rows


def backtest_weeks():
    return json.loads(BACKTEST.read_text())["weeks"]


def make_evidence(closed):
    """The backtest's weeks are fair to learn from here, because the live weeks are all new."""
    out = {"patterns": patterns(backtest_weeks() + closed)}
    record = track_record(closed, "v2")
    return {**out, "track_record": record} if record else out


def decide(agent_for, saver, run_id, week, rows, closed):
    """Run all four versions on the same shortlist. agent_for(name) gives each its own saved replies."""
    old_rows = [{k: v for k, v in r.items() if k not in NEW_FIELDS} for r in rows]
    old_lessons = [x["lesson"] for x in json.loads(BACKTEST.read_text())["lessons"]]
    new_rows = [{k: v for k, v in r.items() if k not in RECORD_ONLY} for r in rows]
    evidence = make_evidence(closed)

    def new(name, single=False, evidence=None):
        cfg = {"configurable": {"thread_id": f"{run_id}:{name}:week-{week.index:02d}"}}
        graph = build(agent_for(name), single, saver)
        snap = graph.get_state(cfg)
        if snap.values and not snap.next:
            return snap.values
        start = None if snap.next else {"decision_date": week.decision, "shortlist": new_rows, "evidence": evidence or {}}
        return graph.invoke(start, cfg)

    jobs = {
        "v1": lambda: run_week(build_graph(agent_for("v1"), lambda day: old_rows, saver), f"{run_id}:v1", week, old_lessons),
        "v2": lambda: new("v2", evidence=evidence),
        "v2 without lessons": lambda: new("v2 without lessons"),
        "Single agent": lambda: new("Single agent", single=True),
    }
    assert list(jobs) == list(L.VERSIONS)
    with ThreadPoolExecutor(4) as ex:
        states = dict(zip(jobs, ex.map(lambda f: f(), jobs.values())))
    keep = ("bull", "bear", "forecasts", "picks", "lessons", "blocked", "proposed", "weights")
    out = {name: {k: s[k] for k in keep if s.get(k)} for name, s in states.items()}
    for name in out:
        out[name].setdefault("forecasts", [])
        out[name].setdefault("weights", {})
    out["v1"].pop("lessons", None)      # the same 20 every week
    return out, evidence


def settle(week, store):
    """Fill in what happened, once the sale day's opening price exists. Otherwise return None."""
    friday = dt.date.fromisoformat(week["friday"])
    buy = store.on_or_after(friday.isoformat())
    sell = store.on_or_after((friday + dt.timedelta(days=7)).isoformat())
    if not sell:
        return None
    w = Week(week["index"], -1, week["decision"], buy, sell)
    return {**week, "buy": buy, "sell": sell, "qqq_return": store.weekly_return(C.BENCH, w),
            "stock_returns": {r["ticker"]: store.weekly_return(r["ticker"], w) for r in week["shortlist"]}}
