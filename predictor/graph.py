"""The LangGraph workflow for one week:

    scout -> bull  \\
          -> bear  -> judge -> picker -> risk_gate

`scout` and `risk_gate` are plain code. The other four are model calls. The graph is compiled with
a Postgres checkpointer, so a stopped week resumes at the first unfinished node.
"""
import hashlib
import json
import threading
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import config as C
from . import prompts
from .engine import risk_gate


class Argument(BaseModel):
    ticker: str
    argument: str = Field(description="At most two sentences")


class Arguments(BaseModel):
    arguments: list[Argument]


class Forecast(BaseModel):
    ticker: str
    reason: str = Field(description="One sentence weighing both sides, written before the numbers")
    prob_up: float = Field(ge=0, le=1, description="Probability the stock ends the holding week higher")
    up_pct: float = Field(ge=0, description="Likely gain in percent if it rises, e.g. 8.5")
    down_pct: float = Field(ge=0, description="Likely loss in percent if it falls, as a positive number")


class Forecasts(BaseModel):
    forecasts: list[Forecast]


class Pick(BaseModel):
    ticker: str
    reason: str = Field(description="One sentence")
    weight: float = Field(ge=0, le=1, description="Share of the portfolio, at most 0.333")


class Picks(BaseModel):
    picks: list[Pick] = Field(max_length=C.MAX_PICKS, description="Empty means hold cash")


class Lessons(BaseModel):
    lessons: list[str] = Field(max_length=5)


class BudgetExceeded(RuntimeError):
    pass


class Agent:
    """Structured model calls with a reply cache and a hard spending cap, both kept in Postgres."""

    def __init__(self, llm, memory, run_id, model=C.MODEL, prices=(C.PRICE_IN, C.PRICE_OUT), **structured):
        self.llm, self.memory, self.run_id = llm, memory, run_id
        self.model, self.prices, self.structured = model, prices, structured
        self.lock = threading.Lock()

    def ask(self, name, system, payload, schema, check=lambda out: True):
        prompt = json.dumps(payload, indent=1, sort_keys=False)
        key = hashlib.sha256("\0".join([name, self.model, system, prompt]).encode()).hexdigest()
        cached = self.memory.cached_call(self.run_id, key)
        if cached is not None:
            return cached
        model = self.llm.with_structured_output(schema, include_raw=True, **self.structured)
        for _ in range(3):
            with self.lock:
                if self.memory.total_spend() >= C.API_CAP_USD:
                    raise BudgetExceeded(f"The ${C.API_CAP_USD:.0f} API cap is reached")
            out = model.invoke([("system", system), ("human", prompt)])
            u = out["raw"].usage_metadata or {"input_tokens": 0, "output_tokens": 0}
            tin, tout = u["input_tokens"], u["output_tokens"]
            cost = (tin * self.prices[0] + tout * self.prices[1]) / 1e6
            self.memory.add_spend(self.run_id, name, cost)
            if out["parsed"] is not None and check(out["parsed"]):
                reply = out["parsed"].model_dump()
                self.memory.save_call(self.run_id, key, name, prompt, reply, tin, tout, cost)
                return reply
        raise RuntimeError(f"{name} gave no usable reply in 3 tries: {out['parsing_error']}")


class WeekState(TypedDict, total=False):
    decision_date: str
    shortlist: list
    lessons: list
    bull: list
    bear: list
    forecasts: list
    picks: list
    weights: dict


def build_graph(agent, scout, checkpointer=None):
    def table(s, **extra):
        return {"decision_date": s["decision_date"], "stocks": s["shortlist"],
                "lessons_from_earlier_trades": s["lessons"], **extra}

    def names(s):
        return {r["ticker"] for r in s["shortlist"]}

    def run_scout(s):
        return {"shortlist": scout(s["decision_date"]), "forecasts": [], "picks": [], "weights": {}}

    def argue(side, system):
        def node(s):
            ok = lambda out: {a.ticker for a in out.arguments} == names(s)
            return {side: agent.ask(side, system, table(s), Arguments, ok)["arguments"]}
        return node

    def judge(s):
        ok = lambda out: sorted(f.ticker for f in out.forecasts) == sorted(names(s))
        payload = table(s, bull=s["bull"], bear=s["bear"])
        return {"forecasts": agent.ask("judge", prompts.JUDGE, payload, Forecasts, ok)["forecasts"]}

    def picker(s):
        return {"picks": agent.ask("picker", prompts.PICKER, table(s, forecasts=s["forecasts"]), Picks)["picks"]}

    g = StateGraph(WeekState)
    g.add_node("scout", run_scout)
    g.add_node("bull", argue("bull", prompts.BULL))
    g.add_node("bear", argue("bear", prompts.BEAR))
    g.add_node("judge", judge)
    g.add_node("picker", picker)
    g.add_node("risk_gate", lambda s: {"weights": risk_gate(s["picks"], names(s))})
    g.add_edge(START, "scout")
    # Fan out to both debaters at once, or go straight to the end when no company qualifies.
    g.add_conditional_edges("scout", lambda s: ["bull", "bear"] if s["shortlist"] else "risk_gate",
                            ["bull", "bear", "risk_gate"])
    g.add_edge(["bull", "bear"], "judge")      # the judge waits for both
    g.add_edge("judge", "picker")
    g.add_edge("picker", "risk_gate")
    g.add_edge("risk_gate", END)
    return g.compile(checkpointer=checkpointer)


def run_week(graph, run_id, week, lessons):
    """Run a week, or pick up where a stopped run left it."""
    cfg = {"configurable": {"thread_id": f"{run_id}:week-{week.index:02d}"}}
    snap = graph.get_state(cfg)
    if snap.values and not snap.next:
        return snap.values
    start = None if snap.next else {"decision_date": week.decision, "lessons": lessons}
    return graph.invoke(start, cfg)
