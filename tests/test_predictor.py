import datetime as dt
import os
import uuid

import numpy as np
import pandas as pd
import pytest

from predictor import backtest, config as C
from predictor.data import BUCKET, NY, Store
from predictor.engine import evaluate, risk_gate, week_growth
from predictor.graph import Agent, build_graph, run_week


def make_store(seed=1, tickers=6):
    """An invented market: one listing per ticker per week, random-walk prices."""
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-03-03", "2026-12-24")]
    rng, frames, markets, odds = np.random.default_rng(seed), [], [], {}
    for i, t in enumerate(["QQQ"] + [f"T{i}" for i in range(tickers)]):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.005 * (i + 1), len(days))))
        frames.append(pd.DataFrame({"date": days, "ticker": t, "open": c * 0.999, "close": c, "dollar_volume": 1e9}))
    friday = dt.date.fromisoformat(C.FIRST_BUY)
    while friday.isoformat() <= C.LAST_BUY:
        for i in range(tickers):
            eid = f"{friday}-{i}"
            made = dt.datetime.combine(friday - dt.timedelta(days=8), dt.time(12), dt.UTC)
            markets.append({"event_id": eid, "ticker": f"T{i}", "company": f"Company {i}", "eps_estimate": "$1",
                            "created_at": made.isoformat().replace("+00:00", "Z"),
                            "est_report_date": (friday + dt.timedelta(days=4)).isoformat()})
            odds[eid] = [[int(made.timestamp()) + BUCKET * k, 0.6 + 0.01 * i] for k in range(20)]
        friday += dt.timedelta(days=7)
    return Store(markets, odds, pd.concat(frames))


@pytest.fixture(scope="module")
def store():
    return make_store()


def test_calendar_and_blocks(store):
    w = store.weeks()
    assert len(w) == 64 and w[0].buy == C.FIRST_BUY
    assert sorted({x.block for x in w}) == list(range(C.BLOCKS))
    assert all(x.decision < x.buy < x.sell for x in w)
    assert all(a.sell == b.buy for a, b in zip(w, w[1:]))


def test_shortlist_ignores_the_future(store):
    """Scrambling everything after the decision must not change what the agents see."""
    w = store.weeks()[20]
    before = store.shortlist(w)
    assert len(before) == 6
    cutoff = dt.datetime.combine(dt.date.fromisoformat(w.decision), dt.time(16), NY)
    prices = pd.concat([p.reset_index() for p in store.prices.values()])
    later = prices["date"] > w.decision
    prices.loc[later, ["open", "close", "dollar_volume"]] *= 7
    odds = {k: [[t, p if t + BUCKET <= cutoff.timestamp() else 0.99] for t, p in v] for k, v in store.odds.items()}
    markets = [m for m in store.markets if m["created_at"][:10] <= w.decision]
    assert Store(markets, odds, prices).shortlist(w) == before


def test_shortlist_filters(store):
    w = store.weeks()[5]
    base = [m for m in store.markets if m["event_id"].startswith(w.buy)]
    prices = pd.concat([p.reset_index() for p in store.prices.values()])
    late = [{**m, "created_at": f"{w.decision}T12:00:00Z"} for m in base]
    assert Store(late, store.odds, prices).shortlist(w) == []
    friday = [{**m, "est_report_date": w.buy} for m in base]
    assert Store(friday, store.odds, prices).shortlist(w) == []
    known = {k: [[t, 0.99] for t, _ in v] for k, v in store.odds.items()}
    assert Store(base, known, prices).shortlist(w) == []
    vols = [r["volatility_60d_annual_pct"] for r in store.shortlist(w)]
    assert vols == sorted(vols, reverse=True)


def test_risk_gate_limits():
    picks = [{"ticker": t, "weight": x} for t, x in
             [("A", 0.9), ("B", 0.2), ("C", 0.3), ("D", 0.1), ("A", 0.3), ("ZZZ", 0.3), ("E", -1)]]
    out = risk_gate(picks, {"A", "B", "C", "D", "E"})
    assert out == {"A": C.MAX_WEIGHT, "C": 0.3, "B": 0.2}


def test_costs_and_cash():
    assert week_growth({}, {}) == 1
    assert week_growth({"A": 0.5}, {"A": 0.1}) == pytest.approx(0.5 + 0.5 * 0.998 * 1.1 * 0.998)
    assert week_growth({"A": 1}, {"A": 0}) == pytest.approx(1 - 0.004, abs=1e-5)


def test_baselines_follow_the_agents_rules():
    """Two flaws in the first published comparison: no cap on the shortlist, no cash in the random portfolios."""
    from predictor.engine import equal, score
    assert equal(["A"]) == {"A": C.MAX_WEIGHT} and equal(list("ABCDE"))["A"] == 0.2
    weeks = [{"stock_returns": {"A": 0.3, "B": -0.1, "C": 0.0}, "beat_odds": {"A": .5, "B": .9, "C": .7}}] * 4
    s = score(weeks, [0.01] * 4, {"cash": [{}] * 4, "a": [{"A": 0.1}] * 4})
    assert s["portfolios"]["cash"]["random_median_return"] == 0
    best, worst = (np.prod([week_growth({"A": 0.1}, {"A": r})] * 4) - 1 for r in (0.3, -0.1))
    assert s["returns"]["a"] == pytest.approx(best)
    band = s["portfolios"]["a"]["random_bands"]
    assert band["5"][-1] >= C.START_CASH * (1 + worst) - 1e-6 and band["95"][-1] <= C.START_CASH * (1 + best) + 1e-6
    assert s["returns"]["QQQ"] == pytest.approx(1.01**4 - 1)


def test_evaluate_by_hand(store):
    weeks = store.weeks()
    lists = [store.shortlist(w) for w in weeks]
    res = evaluate(store, weeks, lists, [{} for _ in weeks])
    assert res["returns"]["Agents"] == 0 and not res["won"]
    q = store.prices["QQQ"]["open"]
    assert res["returns"]["QQQ"] == pytest.approx(q[weeks[-1].sell] / q[weeks[0].buy] - 1)
    assert len(res["curves"]["Agents"]) == len(res["dates"]) == 65
    # An agent that copies the no-AI rule must score exactly the same.
    top = [{r["ticker"]: C.MAX_WEIGHT for r in sorted(s, key=lambda r: -r["beat_odds"])[:3]} for s in lists]
    same = evaluate(store, weeks, lists, top)
    assert same["returns"]["Agents"] == pytest.approx(same["returns"]["No AI, highest odds"])


class Raw:
    usage_metadata = {"input_tokens": 1000, "output_tokens": 500}


class FakeLLM:
    """Stands in for Claude in tests. Can be told to fail once at a given agent."""

    def __init__(self, fail_on=None):
        self.fail_on, self.calls, self.seen = fail_on, [], []

    def with_structured_output(self, schema, include_raw, **options):
        import json
        llm = self

        class Model:
            def invoke(self, messages):
                body = json.loads(messages[1][1])
                llm.calls.append(schema.__name__)
                llm.seen.append((schema.__name__, body))
                if llm.fail_on == schema.__name__:
                    llm.fail_on = None
                    raise ConnectionError("network dropped")
                names = [s["ticker"] for s in body.get("stocks", [])]
                data = {
                    "Arguments": lambda: {"arguments": [{"ticker": t, "argument": "x"} for t in names]},
                    "Forecasts": lambda: {"forecasts": [{"ticker": t, "reason": "x", "prob_up": .5, "up_pct": 5,
                                                         "down_pct": 5} for t in names]},
                    "Picks": lambda: {"picks": [{"ticker": t, "reason": "x", "weight": .33} for t in names[:3]]},
                    "Lessons": lambda: {"lessons": [f"lesson from {len(body['closed_trades'])} rows"]},
                }[schema.__name__]()
                return {"raw": Raw(), "parsed": schema(**data), "parsing_error": None}
        return Model()


@pytest.fixture
def db():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("set TEST_DATABASE_URL to run the Postgres tests")
    from langgraph.checkpoint.postgres import PostgresSaver
    from predictor.memory import Memory, connect
    pool = connect(url)
    memory, saver = Memory(pool), PostgresSaver(pool)
    memory.sql("truncate spend")
    saver.setup()
    yield memory, saver
    pool.close()


def new_run(memory):
    run_id = f"test-{uuid.uuid4().hex[:8]}"
    memory.start_run(run_id, "test", "abc")
    return run_id


def test_week_resumes_after_a_crash(db, store):
    memory, saver = db
    run_id, llm, week = new_run(memory), FakeLLM(fail_on="Picks"), store.weeks()[3]
    graph = build_graph(Agent(llm, memory, run_id), lambda d: store.shortlist(week), saver)
    with pytest.raises(ConnectionError):
        run_week(graph, run_id, week, [])
    out = run_week(graph, run_id, week, [])
    assert len(out["weights"]) == 3
    assert llm.calls == ["Arguments", "Arguments", "Forecasts", "Picks", "Picks"]  # nothing finished was repeated


def test_full_run_only_learns_from_closed_trades(db, store):
    memory, saver = db
    run_id, llm = new_run(memory), FakeLLM()
    result = backtest.run(store, Agent(llm, memory, run_id), memory, saver, run_id, log=lambda *_: None)
    weeks = {w.decision: w for w in store.weeks()}
    firsts = [next(w for w in weeks.values() if w.block == b) for b in range(1, C.BLOCKS)]
    reviews = [b for name, b in llm.seen if name == "Lessons"]
    assert len(reviews) == C.BLOCKS - 1
    seen = set()
    for first, body in zip(firsts, reviews):
        used = {r["week"] for r in body["closed_trades"]}
        assert not used & seen and max(used) == first.index - 2   # the last week is still open
        seen |= used
    for name, body in llm.seen:
        if name == "Forecasts":
            assert len(body["lessons_from_earlier_trades"]) == weeks[body["decision_date"]].block
    assert result["cost_usd"] == pytest.approx(len(llm.calls) * 0.0035, abs=0.01)
    assert len(result["weeks"]) == 64


def test_no_company_means_cash_and_no_calls(db, store):
    memory, saver = db
    run_id, llm = new_run(memory), FakeLLM()
    out = run_week(build_graph(Agent(llm, memory, run_id), lambda d: [], saver), run_id, store.weeks()[0], [])
    assert out["weights"] == {} and llm.calls == []


def test_spending_cap_and_single_run(db, store):
    from predictor.graph import BudgetExceeded
    memory, saver = db
    run_id = new_run(memory)
    memory.add_spend(run_id, "x", C.API_CAP_USD)
    week = store.weeks()[0]
    with pytest.raises(BudgetExceeded):
        run_week(build_graph(Agent(FakeLLM(), memory, run_id), store_scout(store, week), saver), run_id, week, [])
    memory.finish_run(run_id, {})
    with pytest.raises(SystemExit):
        memory.start_run(run_id, "test", "abc")
    with pytest.raises(SystemExit):
        memory.start_run(new_run(memory), "test", "other-rules")


def store_scout(store, week):
    return lambda day: store.shortlist(week)
