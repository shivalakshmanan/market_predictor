"""Runs the whole test: five blocks in order, weeks in parallel inside each block."""
from concurrent.futures import ThreadPoolExecutor

from . import config as C
from . import prompts
from .engine import evaluate
from .graph import Lessons, build_graph, run_week


def closed_weeks(weeks, before, already):
    """Weeks whose sale happened by the decision date of `before`, not yet reviewed."""
    return [w for w in weeks if w.index not in already and w.sell <= before.decision]


def review(agent, memory, run_id, block, weeks, states, store):
    if memory.has_lessons(run_id, block):
        return
    rows = []
    for w in weeks:
        s = states[w.index]
        feats = {r["ticker"]: r for r in s["shortlist"]}
        for f in s["forecasts"]:
            x = feats[f["ticker"]]
            rows.append({"week": w.index, "prob_up": f["prob_up"], "up_pct": f["up_pct"], "down_pct": f["down_pct"],
                         "weight": round(s["weights"].get(f["ticker"], 0), 3), "beat_odds": x["beat_odds"],
                         "volatility": x["volatility_60d_annual_pct"], "return_20d_pct": x["return_20d_pct"],
                         "actual_return_pct": round(100 * store.weekly_return(f["ticker"], w), 1)})
    if rows:
        payload = {"earlier_lessons": memory.lessons(run_id), "closed_trades": rows}
        memory.save_lessons(run_id, block, agent.ask("reviewer", prompts.REVIEWER, payload, Lessons)["lessons"])


def run(store, agent, memory, checkpointer, run_id, workers=6, log=print):
    weeks = store.weeks()
    by_decision = {w.decision: w for w in weeks}
    graph = build_graph(agent, lambda day: store.shortlist(by_decision[day]), checkpointer)
    states, reviewed = {}, set()
    for block in range(C.BLOCKS):
        todo = [w for w in weeks if w.block == block]
        lessons = memory.lessons(run_id)
        with ThreadPoolExecutor(workers) as ex:
            for w, s in zip(todo, ex.map(lambda w: run_week(graph, run_id, w, lessons), todo)):
                states[w.index] = s
                memory.save_week(run_id, w, s, {t: store.weekly_return(t, w) for t in s["weights"]})
        log(f"block {block + 1}/{C.BLOCKS}: {len(todo)} weeks, {len(lessons)} lessons used, "
            f"${memory.total_spend():.2f} spent")
        if block + 1 < C.BLOCKS:
            nxt = next(w for w in weeks if w.block == block + 1)
            closed = closed_weeks(weeks, nxt, reviewed)
            review(agent, memory, run_id, block, closed, states, store)
            reviewed |= {w.index for w in closed}

    result = evaluate(store, weeks, [states[w.index]["shortlist"] for w in weeks],
                      [states[w.index]["weights"] for w in weeks])
    result["weeks"] = [{"index": w.index, "block": w.block, "decision": w.decision, "buy": w.buy, "sell": w.sell,
                        **{k: states[w.index].get(k, []) for k in ("shortlist", "bull", "bear", "forecasts", "picks")},
                        "weights": states[w.index]["weights"], "stock_returns": result["stock_returns"][w.index]}
                       for w in weeks]
    del result["stock_returns"]
    result["lessons"] = memory.sql("select block, lesson from lessons where run_id=%s order by block, position", (run_id,))
    result["model"] = C.MODEL
    result["cost_usd"] = round(memory.total_spend(), 2)
    return result
