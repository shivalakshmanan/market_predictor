import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from predictor import config as C, evidence, live, live_config as L, live_report, reports
from predictor.data import NY, Store
from predictor.graph import Agent
from predictor.live_graph import build, size_positions
from scripts import live as job
from test_predictor import Raw, db, make_store, new_run  # noqa: F401  (db is a fixture)

FRIDAY = dt.date(2026, 6, 5)


class FakeClaude:
    """Answers by schema. `answers` overrides one, as a function of the prompt."""

    def __init__(self, **answers):
        self.answers, self.calls = answers, []

    def with_structured_output(self, schema, include_raw, **options):
        llm = self

        class Model:
            def invoke(self, messages):
                body = json.loads(messages[1][1])
                llm.calls.append((schema.__name__, body, messages[0][1]))
                names = [s["ticker"] for s in body.get("stocks", [])]
                data = {
                    "Arguments": lambda b: {"arguments": [{"ticker": t, "argument": "x"} for t in names]},
                    "Forecasts": lambda b: {"forecasts": [{"ticker": t, "reason": "x", "prob_up": .5, "up_pct": 5, "down_pct": 5} for t in names]},
                    "Picks": lambda b: {"picks": [{"ticker": names[0], "reason": "x", "weight": .2}]},
                    "Chances": lambda b: {"forecasts": [{"ticker": t, "reason": "x", "prob_up": .6 - .02 * i} for i, t in enumerate(names)]},
                    "Reading": lambda b: {"lessons": [{"id": p["id"], "meaning": "It may persist."} for p in b["reliable_patterns"]]},
                    "Blocks": lambda b: {"blocked": []},
                    **llm.answers}[schema.__name__](body)
                return {"raw": Raw(), "parsed": schema(**data), "parsing_error": None}
        return Model()

    def names(self):
        return [c[0] for c in self.calls]


def stock(t, move=8.0, **kw):
    return {"ticker": t, "typical_move_pct": move, "beat_odds": .7, "volatility_60d_annual_pct": 50, "return_20d_pct": 0,
            "return_60d_pct": 0, **kw}


def test_sizes_follow_the_forecasts():
    lst = [stock(t) for t in "ABCDE"]
    f = lambda *ps: [{"ticker": t, "prob_up": p} for t, p in zip("ABCDE", ps)]
    assert size_positions(f(.5, .52, .4, .3, .1), lst) == {}          # none covers the 0.4% cost
    one = size_positions(f(.54, .5, .5, .5, .5), lst)
    assert one == {"A": pytest.approx(0.5 * 100 * (0.08 * 8 - 0.4) / 64)}
    many = size_positions(f(.9, .8, .7, .6, .95), lst)
    assert list(many) == ["A", "B", "E"] and set(many.values()) == {C.MAX_WEIGHT}


def closed_week(i, gap, rng):
    s = [stock("H", beat_odds=.9), stock("L", beat_odds=.7)]
    noise = rng.normal(0, .01, 2)
    return {"shortlist": s, "stock_returns": {"H": gap + noise[0], "L": noise[1]},
            "versions": {"v2": {"forecasts": [{"ticker": "H", "prob_up": .6}, {"ticker": "L", "prob_up": .5}]}}}


def test_evidence_is_calculated_and_expires():
    rng = np.random.default_rng(0)
    get = lambda weeks: {p["id"]: p for p in evidence.patterns(weeks)}["high_beat_odds"]
    strong = [closed_week(i, .05, rng) for i in range(L.EVIDENCE_WEEKS)]
    p = get(strong)
    by_hand = np.mean([100 * (w["stock_returns"]["H"] - w["stock_returns"]["L"]) for w in strong])
    assert p["extra_return_pct"] == round(by_hand, 1) and p["reliable"] and p["weeks"] == L.EVIDENCE_WEEKS
    assert not get(strong[:L.MIN_WEEKS - 1])["reliable"]                      # too few weeks
    none = [closed_week(i, 0, rng) for i in range(L.EVIDENCE_WEEKS)]
    assert not get(strong + none)["reliable"]                                 # the old pattern has dropped out
    assert evidence.track_record(strong, "v2")[-1]["forecasts"] == L.EVIDENCE_WEEKS


def test_forecast_score():
    assert evidence.rank_match([.1, .2, .3], [1, 2, 3]) == pytest.approx(1)
    assert evidence.rank_match([.5, .5, .5], [1, 2, 3]) is None
    w = {"stock_returns": dict(zip("ABCD", [-.2, -.1, .1, .2])),
         "versions": {"v": {"forecasts": [{"ticker": t, "prob_up": p} for t, p in zip("ABCD", [.1, .2, .8, .9])]}}}
    s = evidence.forecast_score([w, w], "v")
    assert s["rank_match"] == pytest.approx(1) and s["brier"] == pytest.approx((.01 + .04) / 2)
    flat = {**w, "versions": {"v": {"forecasts": [{"ticker": t, "prob_up": .5} for t in "ABCD"]}}}
    assert evidence.forecast_score([flat], "v")["rank_match"] == 0


def test_report_dates():
    calendar = {"2026-06-09": ["A"], "2026-06-12": ["B"], "2026-03-01": ["C"]}
    m = lambda t, d: {"ticker": t, "est_report_date": d}
    out, how = reports.check_dates([m("A", "2026-06-08"), m("B", "2026-06-10"), m("C", "2026-06-10"), m("A", "2026-09-08")],
                                   calendar, FRIDAY)
    assert [x["est_report_date"] for x in out] == ["2026-06-09", "2026-06-12", "2026-06-10", "2026-09-08"]
    assert how == {"A": "moved from 2026-06-08", "B": "moved from 2026-06-10", "C": "not confirmed"}


def test_calendar_survives_an_outage():
    asked = []
    down = reports.update({"2026-06-09": ["OLD"], "2026-05-01": ["A"]}, FRIDAY, 60, lambda d: asked.append(d))
    assert len(asked) == 5 and down == {"2026-05-01": ["A"]}
    up = reports.update(down, FRIDAY, 60, lambda d: ["B"])
    assert up["2026-05-01"] == ["A"] and up["2026-06-09"] == ["B"] and len(up) > 40


def test_typical_move():
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-01", periods=100)]
    close = np.full(100, 100.0)
    for i, jump in ((20, 1.10), (40, 0.95), (60, 1.2), (90, 3)):
        close[i:] *= jump
    prices = pd.DataFrame({"close": close}, index=days)
    cal = {days[i]: ["A"] for i in (20, 40, 60, 90)}
    move, n = reports.typical_move(prices, "A", cal, days[80], 50)            # the jump on day 90 is in the future
    assert (move, n) == (10.0, 3)
    move, n = reports.typical_move(prices, "B", cal, days[80], 50)
    assert n == 0 and move == round(1.25 * 50 * (5 / 252) ** .5, 1)


def test_decision_window():
    at = lambda *a: live.current_friday(dt.datetime(*a, tzinfo=NY))
    friday = dt.date(2027, 1, 8)
    assert at(2027, 1, 7, 16, 0) is None
    assert at(2027, 1, 7, 17, 37) == friday == at(2027, 1, 8, 4, 0)
    assert at(2027, 1, 8, 9, 30) is None and at(2027, 1, 9, 5) is None
    assert live.expected_decision(dt.date(2027, 11, 26)).isoformat() == "2027-11-24"


def test_all_versions_decide_and_settle(db):
    memory, saver = db
    store = make_store()
    week = live.make_week(FRIDAY)
    assert week.decision == "2026-06-04"
    rows = live.shortlist(store, week, {}, {})
    assert len(rows) == 6
    llms = {v: FakeClaude() for v in L.VERSIONS}
    run = new_run(memory)
    agents = {v: Agent(llms[v], memory, run, L.MODEL, (.1, .5), method="json_schema") for v in L.VERSIONS}
    versions, ev = live.decide(agents.get, saver, run, week, rows, [])
    assert llms["v1"].names() == ["Arguments", "Arguments", "Forecasts", "Picks"]
    assert len(llms["v1"].calls[0][1]["lessons_from_earlier_trades"]) == 20
    assert not set(live.NEW_FIELDS) & set(llms["v1"].calls[0][1]["stocks"][0])
    seen = set(llms["v2"].calls[0][1]["stocks"][0])
    assert "typical_move_pct" in seen and not seen & set(live.RECORD_ONLY)
    assert llms["Single agent"].names() == ["Chances"]
    assert "evidence" in llms["v2"].calls[-2][1] and "`evidence`" in llms["v2"].calls[-2][2]
    assert all("evidence" not in c[1] and "`evidence`" not in c[2] for c in llms["v2 without lessons"].calls)
    assert versions["v2"]["weights"] == versions["Single agent"]["weights"] != {}

    record = {"friday": FRIDAY.isoformat(), "index": week.index, "decision": week.decision, "shortlist": rows, "versions": versions}
    cut = pd.concat([p.reset_index() for p in store.prices.values()])
    early = Store([], {}, cut[cut["date"] < "2026-06-12"])
    assert live.settle(record, early) is None
    done = live.settle(record, store)
    assert (done["buy"], done["sell"]) == ("2026-06-05", "2026-06-12")
    rep = live_report.report([done, record])
    assert set(rep["portfolios"]) == set(L.VERSIONS) and len(rep["dates"]) == 2
    assert rep["forecast_scores"]["v2"]["forecasts"] == 6
    assert live_report.report([record]) is None
    json.dumps(done, default=float)


def test_reviewer_and_checker(db):
    memory, saver = db
    rows = [stock("A"), stock("B")]
    good = {"id": "low_volatility", "group": "g", "compared_with": "the rest", "stocks": 40, "weeks": 20,
            "extra_return_pct": 2.0, "t": 3.0, "reliable": True}
    tries = iter(["It rose 5 points.", "Calm stocks hold up."])
    llm = FakeClaude(Reading=lambda b: {"lessons": [{"id": "low_volatility", "meaning": next(tries)}]},
                     Blocks=lambda b: {"blocked": [{"ticker": "A", "fault": "wrong company"}]})
    run = new_run(memory)
    s = build(Agent(llm, memory, run)).invoke({"decision_date": "2026-06-04", "shortlist": rows, "evidence": {"patterns": [good]}})
    assert llm.names().count("Reading") == 2                                 # digits were refused
    assert s["lessons"] == ["Stocks with g returned +2.0 points against the rest (20 weeks, 40 stocks). Calm stocks hold up."]
    assert set(s["proposed"]) == {"A", "B"} and set(s["weights"]) == {"B"}
    quiet = FakeClaude()
    out = build(Agent(quiet, memory, new_run(memory))).invoke({"decision_date": "2026-06-04", "shortlist": [], "evidence": {}})
    assert out["weights"] == {} and quiet.calls == []


def test_weekly_job(monkeypatch, tmp_path):
    """One decision, no second decision, then settlement."""
    store = make_store()
    monkeypatch.setattr(live, "WEEKS", tmp_path / "weeks")
    monkeypatch.setattr(live_report.load_weeks, "__defaults__", (tmp_path / "weeks",))
    monkeypatch.setattr(job, "CALENDAR", tmp_path / "cal.json")
    monkeypatch.setattr(job, "LOCK", tmp_path / "lock.json")
    monkeypatch.setattr(L, "FIRST_BUY", "2026-06-05")
    monkeypatch.setattr(job, "prices_for", lambda t: pd.concat([p.reset_index() for p in store.prices.values()]))
    monkeypatch.setattr(job, "collect", lambda f: (store, {"2026-06-09": ["T1"]}, {}))
    ran = []

    def fake(run_id, kind, week, rows, closed):
        ran.append(week.decision)
        empty = {"forecasts": [{"ticker": r["ticker"], "prob_up": .5} for r in rows], "weights": {}}
        return {v: empty for v in L.VERSIONS}, {}
    monkeypatch.setattr(job, "run_versions", fake)
    thursday = dt.datetime(2026, 6, 4, 22, 37, tzinfo=dt.UTC)

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return thursday
    monkeypatch.setattr(job.dt, "datetime", Clock)
    with pytest.raises(SystemExit):
        job.weekly(thursday)                                                  # not locked
    job.main(["lock"])
    job.weekly(thursday)
    job.weekly(thursday)
    assert ran == ["2026-06-04"]
    with pytest.raises(SystemExit):
        job.main(["lock"])                                                    # too late to change the rules
    job.weekly(dt.datetime(2026, 6, 12, 22, 37, tzinfo=dt.UTC))
    (w,) = live.load_weeks(tmp_path / "weeks")
    assert w["sell"] == "2026-06-12" and len(w["stock_returns"]) == 6 and ran == ["2026-06-04"]


def test_the_lock_matches_the_files():
    assert json.loads(job.LOCK.read_text())["sha256"] == job.fingerprint(), "run: python -m scripts.live lock"
