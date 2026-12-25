"""Reads the saved weeks of the live test and scores them. The page uses it, so it needs no model library."""
import json
from pathlib import Path

from . import live_config as L
from .engine import score
from .evidence import forecast_score

WEEKS = Path(__file__).resolve().parents[1] / "live" / "weeks"


def load_weeks(path=WEEKS):
    return [json.loads(p.read_text()) for p in sorted(path.glob("*.json"))]


def report(weeks):
    """Scores for every closed week, for the page and for the final verdict."""
    closed = [w for w in weeks if "stock_returns" in w]
    if not closed:
        return None
    rows = [{"stock_returns": w["stock_returns"], "beat_odds": {s["ticker"]: s["beat_odds"] for s in w["shortlist"]}}
            for w in closed]
    out = score(rows, [w["qqq_return"] for w in closed],
                {v: [w["versions"][v]["weights"] for w in closed] for v in L.VERSIONS})
    out["dates"] = [closed[0]["buy"]] + [w["sell"] for w in closed]
    out["forecast_scores"] = {v: forecast_score(closed, v) for v in L.VERSIONS}
    return out
