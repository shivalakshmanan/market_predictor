"""Run from GitHub Actions:  python -m scripts.run_backtest smoke|scored

smoke   one invented week with made-up companies: checks the key, the database and the graph.
scored  the one real test. It refuses to run twice or with uncommitted changes.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.postgres import PostgresSaver

from predictor import backtest, config as C
from predictor.data import Store, Week
from predictor.graph import Agent, build_graph, run_week
from predictor.memory import Memory, connect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "backtest.json"
LOCKED = ["predictor", "data", "scripts/run_backtest.py", "requirements.txt", "requirements-run.txt"]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def invented_stock(ticker, company, odds, vol):
    return {"ticker": ticker, "company": company, "expected_report": "2025-01-07", "eps_estimate": "$0.40",
            "beat_odds": odds, "beat_odds_3d_ago": odds, "volatility_60d_annual_pct": vol, "return_5d_pct": 2.0,
            "return_20d_pct": -6.0, "return_60d_pct": 11.0, "below_60d_high_pct": -9.0,
            "biggest_daily_moves_past_year_pct": [14.0, -12.0, 9.0, -8.0]}


def main(mode):
    commit = git("log", "-1", "--format=%H", "--", *LOCKED)
    if mode == "scored" and (OUT.exists() or git("status", "--porcelain", "--", *LOCKED)):
        raise SystemExit("Refusing: a scored result exists already, or the rules have uncommitted changes.")
    pool = connect(os.environ["DATABASE_URL"])
    memory, saver = Memory(pool), PostgresSaver(pool)
    saver.setup()
    # GitHub's run id keeps smoke tests apart. The scored run has one fixed name, so a retry resumes it.
    run_id = "scored-v1" if mode == "scored" else f"smoke-{os.environ.get('GITHUB_RUN_ID', 'local')}"
    memory.start_run(run_id, mode, commit)
    agent = Agent(ChatAnthropic(model=C.MODEL, max_tokens=8000, max_retries=6, timeout=120), memory, run_id)

    if mode == "smoke":
        stocks = [invented_stock("AAAA", "Example Robotics", 0.71, 92.0), invented_stock("BBBB", "Example Foods", 0.83, 38.0)]
        graph = build_graph(agent, lambda day: stocks, saver)
        s = run_week(graph, run_id, Week(0, 0, "2025-01-02", "2025-01-03", "2025-01-10"), [])
        print(json.dumps({k: s[k] for k in ("bull", "bear", "forecasts", "picks", "weights")}, indent=1))
        print(f"spent so far: ${memory.total_spend():.4f}")
        memory.finish_run(run_id, {"weights": s["weights"]})
        return

    result = {"rules_commit": commit, **backtest.run(Store.load(), agent, memory, saver, run_id)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, default=float))
    summary = {k: result[k] for k in ("returns", "win_bar", "alt_bar_from_aug_2025", "random_percentile", "won",
                                      "skill_claim", "cost_usd")}
    memory.finish_run(run_id, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] not in (["smoke"], ["scored"]):
        raise SystemExit(__doc__)
    main(sys.argv[1])
