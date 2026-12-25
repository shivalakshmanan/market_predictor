"""Statistics in code. The agents may interpret these numbers but never calculate them."""
import numpy as np

from . import live_config as L

PATTERNS = {   # fixed in advance; each compares two groups of stocks inside the same week
    "low_beat_odds": ("beat odds below 60%", "the rest", lambda s: s["beat_odds"] < 0.60),
    "high_beat_odds": ("beat odds above 85%", "the rest", lambda s: s["beat_odds"] > 0.85),
    "high_volatility": ("volatility above 60%", "the rest", lambda s: s["volatility_60d_annual_pct"] > 60),
    "low_volatility": ("volatility below 40%", "the rest", lambda s: s["volatility_60d_annual_pct"] < 40),
    "fell_20d": ("down more than 10% in 20 days", "the rest", lambda s: s["return_20d_pct"] < -10),
    "rose_20d": ("up more than 10% in 20 days", "the rest", lambda s: s["return_20d_pct"] > 10),
    "fell_60d": ("down more than 20% in 60 days", "the rest", lambda s: s["return_60d_pct"] < -20),
    "rose_60d": ("up more than 20% in 60 days", "the rest", lambda s: s["return_60d_pct"] > 20),
}


def t_stat(x):
    x = np.asarray(x, float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return 0.0
    return float(x.mean() / (x.std(ddof=1) / len(x) ** 0.5))


def patterns(weeks):
    """weeks: closed weeks, oldest first, each {"shortlist": [...], "stock_returns": {...}}.

    The unit is the week, not the stock, because stocks in the same week move together."""
    out = []
    for key, (group, rest, test) in PATTERNS.items():
        gaps, n = [], 0
        for w in weeks[-L.EVIDENCE_WEEKS:]:
            inside = [w["stock_returns"][s["ticker"]] for s in w["shortlist"] if test(s)]
            outside = [w["stock_returns"][s["ticker"]] for s in w["shortlist"] if not test(s)]
            if inside and outside:
                gaps.append(100 * (np.mean(inside) - np.mean(outside)))
                n += len(inside)
        t = t_stat(gaps)
        out.append({"id": key, "group": group, "compared_with": rest, "stocks": n, "weeks": len(gaps),
                    "extra_return_pct": round(float(np.mean(gaps)), 1) if gaps else None, "t": round(t, 1),
                    "reliable": len(gaps) >= L.MIN_WEEKS and abs(t) >= L.RELIABLE_T})
    return out


def track_record(weeks, version):
    """How this version's own closed forecasts turned out, by how likely it said a rise was."""
    rows = [(f["prob_up"], w["stock_returns"][f["ticker"]] > 0)
            for w in weeks[-L.EVIDENCE_WEEKS:] for f in w["versions"][version]["forecasts"]]
    out = []
    for label, low, high in (("below 45%", 0, .45), ("45% to 55%", .45, .55), ("above 55%", .55, 1.01)):
        hits = [up for p, up in rows if low <= p < high]
        if len(hits) >= 20:
            out.append({"forecast_chance_of_rise": label, "forecasts": len(hits), "actually_rose_pct": round(100 * np.mean(hits))})
    return out


def _ranks(x):
    x = np.asarray(x, float)
    return np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x])


def rank_match(probs, returns):
    """Spearman correlation: 1 is a perfect ranking, 0 is chance. None if the forecasts are all equal."""
    a, b = _ranks(probs), _ranks(returns)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None


def forecast_score(weeks, version):
    sq, ranks = [], []
    for w in weeks:
        f = w["versions"][version]["forecasts"]
        r = [w["stock_returns"][x["ticker"]] for x in f]
        sq += [(x["prob_up"] - (y > 0)) ** 2 for x, y in zip(f, r)]
        if len(f) >= L.RANK_MIN_STOCKS:
            # Identical forecasts rank nothing, so they count as chance instead of being skipped.
            ranks.append(rank_match([x["prob_up"] for x in f], r) or 0.0)
    return {"forecasts": len(sq), "brier": float(np.mean(sq)) if sq else None, "weeks_ranked": len(ranks),
            "rank_match": float(np.mean(ranks)) if ranks else None, "t": round(t_stat(ranks), 2)}
