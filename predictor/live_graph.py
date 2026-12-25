"""The graphs for v2 and for the single agent. v1 runs on its own graph in graph.py.

    v2:      reviewer -> bull  \\
                      -> bear  -> judge -> sizer -> checker -> gate
    single:  analyst -> sizer -> gate

`sizer` and `gate` are plain code. The reviewer runs only when a pattern is reliable, and the
checker only when there is something to buy.
"""
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import live_config as L
from . import live_prompts as P
from .engine import risk_gate
from .graph import Arguments


class Chance(BaseModel):
    ticker: str
    reason: str = Field(description="One sentence weighing both sides, written before the number")
    prob_up: float = Field(ge=0, le=1, description="Probability the stock ends the holding week higher")


class Chances(BaseModel):
    forecasts: list[Chance]


class Lesson(BaseModel):
    id: str = Field(description="The id of the pattern")
    meaning: str = Field(description="One sentence without digits")


class Reading(BaseModel):
    lessons: list[Lesson]


class Block(BaseModel):
    ticker: str
    fault: str = Field(description="One sentence naming the fault")


class Blocks(BaseModel):
    blocked: list[Block]


class LiveState(TypedDict, total=False):
    decision_date: str
    shortlist: list
    evidence: dict      # empty for the version without lessons
    lessons: list
    bull: list
    bear: list
    forecasts: list
    proposed: dict
    blocked: list
    weights: dict


def size_positions(forecasts, shortlist):
    """Half-Kelly bets on the best forecasts. A stock must be expected to earn more than its costs."""
    move = {s["ticker"]: s["typical_move_pct"] for s in shortlist}
    bets = []
    for f in forecasts:
        m = move[f["ticker"]]
        gain = (2 * f["prob_up"] - 1) * m - L.ROUND_TRIP_PCT   # percent
        if gain > 0:
            bets.append((gain, {"ticker": f["ticker"], "weight": L.KELLY * 100 * gain / m**2}))
    best = [b for _, b in sorted(bets, key=lambda b: (-b[0], b[1]["ticker"]))[:3]]
    return risk_gate(best, set(move))


def build(agent, single=False, checkpointer=None):
    def names(s):
        return {r["ticker"] for r in s["shortlist"]}

    def table(s, **extra):
        out = {"decision_date": s["decision_date"], "stocks": s["shortlist"]}
        if s.get("evidence"):
            out["evidence"] = {**s["evidence"], "lessons": s.get("lessons", [])}
        return {**out, **extra}

    def system(s, text):
        return text + (P.EVIDENCE if s.get("evidence") else "")

    def reviewer(s):
        good = [p for p in s["evidence"]["patterns"] if p["reliable"]]
        ok = lambda out: (sorted(x.id for x in out.lessons) == sorted(p["id"] for p in good)
                          and not any(re.search(r"\d", x.meaning) for x in out.lessons))
        said = agent.ask("reviewer", P.REVIEWER, {"reliable_patterns": good}, Reading, ok)["lessons"]
        by_id = {p["id"]: p for p in good}
        fact = lambda p: (f"Stocks with {p['group']} returned {p['extra_return_pct']:+.1f} points against {p['compared_with']} "
                          f"({p['weeks']} weeks, {p['stocks']} stocks).")
        return {"lessons": [f"{fact(by_id[x['id']])} {x['meaning']}" for x in said]}

    def argue(side, text):
        def node(s):
            ok = lambda out: sorted(a.ticker for a in out.arguments) == sorted(names(s))
            return {side: agent.ask(side, system(s, text), table(s), Arguments, ok)["arguments"]}
        return node

    def forecast(name, text, *sides):
        def node(s):
            ok = lambda out: sorted(f.ticker for f in out.forecasts) == sorted(names(s))
            payload = table(s, **{side: s[side] for side in sides})
            return {"forecasts": agent.ask(name, system(s, text), payload, Chances, ok)["forecasts"]}
        return node

    def sizer(s):
        return {"proposed": size_positions(s["forecasts"], s["shortlist"])}

    def checker(s):
        chosen = [{**f, "weight": round(s["proposed"][f["ticker"]], 3)} for f in s["forecasts"] if f["ticker"] in s["proposed"]]
        stocks = [r for r in s["shortlist"] if r["ticker"] in s["proposed"]]
        ok = lambda out: {b.ticker for b in out.blocked} <= set(s["proposed"])
        return {"blocked": agent.ask("checker", P.CHECKER, {"stocks": stocks, "proposed": chosen}, Blocks, ok)["blocked"]}

    def gate(s):
        stop = {b["ticker"] for b in s.get("blocked", [])}
        return {"weights": {t: w for t, w in s.get("proposed", {}).items() if t not in stop}}

    g = StateGraph(LiveState)
    g.add_node("sizer", sizer)
    g.add_node("gate", gate)
    if single:
        g.add_node("analyst", forecast("analyst", P.SINGLE))
        g.add_conditional_edges(START, lambda s: "analyst" if s["shortlist"] else "gate", ["analyst", "gate"])
        g.add_edge("analyst", "sizer")
        g.add_edge("sizer", "gate")
    else:
        g.add_node("reviewer", reviewer)
        g.add_node("bull", argue("bull", P.BULL))
        g.add_node("bear", argue("bear", P.BEAR))
        g.add_node("judge", forecast("judge", P.JUDGE, "bull", "bear"))
        g.add_node("checker", checker)

        def first(s):
            if not s["shortlist"]:
                return "gate"
            reliable = any(p["reliable"] for p in s.get("evidence", {}).get("patterns", []))
            return "reviewer" if reliable else ["bull", "bear"]

        g.add_conditional_edges(START, first, ["reviewer", "bull", "bear", "gate"])
        g.add_edge("reviewer", "bull")
        g.add_edge("reviewer", "bear")
        g.add_edge(["bull", "bear"], "judge")
        g.add_edge("judge", "sizer")
        g.add_conditional_edges("sizer", lambda s: "checker" if s["proposed"] else "gate", ["checker", "gate"])
        g.add_edge("checker", "gate")
    g.add_edge("gate", END)
    return g.compile(checkpointer=checkpointer)
