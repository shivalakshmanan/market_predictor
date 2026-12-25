"""Portfolio maths, baselines and the verdict. No model calls in here."""
import numpy as np

from . import config as C


def risk_gate(picks, allowed):
    """Hard limits: shortlist only, no shorts, at most 3 names, at most a third each."""
    clean = {}
    for p in picks:
        t, w = p["ticker"], float(p["weight"])
        if t in allowed and t not in clean and w > 0 and np.isfinite(w):
            clean[t] = min(w, C.MAX_WEIGHT)
    return dict(sorted(clean.items(), key=lambda kv: (-kv[1], kv[0]))[:C.MAX_PICKS])


def week_growth(weights, returns):
    """Growth of $1 over a week. Each position pays COST to buy and COST to sell."""
    invested = sum(weights.values())
    return 1 - invested + sum(w * (1 - C.COST) * (1 + returns[t]) * (1 - C.COST) for t, w in weights.items())


def curve(growths):
    return [C.START_CASH] + list(C.START_CASH * np.cumprod(growths))


def equal(tickers):
    """Equal shares under the same one-third cap as the agents, so a thin week leaves cash."""
    return {t: min(C.MAX_WEIGHT, 1 / len(tickers)) for t in tickers}


def thirds(tickers):
    return {t: C.MAX_WEIGHT for t in tickers}


def max_drawdown(c):
    c = np.array(c)
    return float((c / np.maximum.accumulate(c) - 1).min())


def score(weeks, qqq, portfolios):
    """Score portfolios and baselines over the same weeks, under the same rules.

    weeks       one {"stock_returns": {ticker: return}, "beat_odds": {ticker: odds}} per week
    qqq         QQQ's return in each week
    portfolios  {name: [weights in each week]}

    Each portfolio is compared with random ones that hold the same position sizes in the same weeks,
    but in stocks drawn at random from that week's shortlist. Cash levels therefore match.
    """
    rets = [w["stock_returns"] for w in weeks]
    grow = lambda weights: curve([week_growth(w, r) for w, r in zip(weights, rets)])
    top = lambda odds: sorted(odds, key=lambda t: (-odds[t], t))[:C.MAX_PICKS]
    curves = {name: grow(w) for name, w in portfolios.items()}
    curves["Whole shortlist, equal"] = grow([equal(r) for r in rets])
    curves["No AI, highest odds"] = grow([thirds(top(w["beat_odds"])) for w in weeks])
    curves["QQQ"] = curve(1 + np.array(qqq))
    total = {k: v[-1] / C.START_CASH - 1 for k, v in curves.items()}
    bar = C.WIN_MULTIPLE * total["QQQ"]

    out = {"curves": curves, "returns": total, "drawdowns": {k: max_drawdown(v) for k, v in curves.items()},
           "win_bar": bar, "portfolios": {}}
    for name, weights in portfolios.items():
        rng, rand = np.random.default_rng(C.RANDOM_SEED), []
        for _ in range(C.RANDOM_PORTFOLIOS):
            rand.append(grow([dict(zip(map(str, rng.permutation(sorted(r))), w.values())) for w, r in zip(weights, rets)]))
        rand = np.array(rand)
        pct = float((rand[:, -1] < curves[name][-1]).mean() * 100)
        won = total[name] > 0 and total[name] >= bar
        out["portfolios"][name] = {
            "random_bands": {str(q): np.percentile(rand, q, axis=0).tolist() for q in (5, 50, 95)},
            "random_percentile": pct, "random_median_return": float(np.median(rand[:, -1]) / C.START_CASH - 1),
            "invested": float(np.mean([sum(w.values()) for w in weights])),
            "won": bool(won), "skill_claim": bool(won and pct > C.SKILL_PERCENTILE)}
    return out


def evaluate(store, weeks, shortlists, weights):
    """Score the backtest's single team of agents."""
    rets = [{r["ticker"]: store.weekly_return(r["ticker"], w) for r in s} for w, s in zip(weeks, shortlists)]
    rows = [{"stock_returns": r, "beat_odds": {x["ticker"]: x["beat_odds"] for x in s}} for r, s in zip(rets, shortlists)]
    s = score(rows, [store.weekly_return(C.BENCH, w) for w in weeks], {"Agents": weights})
    alt = store.open_price(C.BENCH, weeks[-1].sell) / store.open_price(C.BENCH, store.on_or_after(C.BENCH_ALT_START)) - 1
    return {"dates": [weeks[0].buy] + [w.sell for w in weeks], **s.pop("portfolios")["Agents"], **s,
            "alt_bar_from_aug_2025": C.WIN_MULTIPLE * alt, "stock_returns": rets}
