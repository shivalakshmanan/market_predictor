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
    return {t: 1 / len(tickers) for t in tickers}


def thirds(tickers):
    return {t: C.MAX_WEIGHT for t in tickers}


def max_drawdown(c):
    c = np.array(c)
    return float((c / np.maximum.accumulate(c) - 1).min())


def evaluate(store, weeks, shortlists, weights):
    """Score the agents and every baseline over the same weeks."""
    rets = [{r["ticker"]: store.weekly_return(r["ticker"], w) for r in s} for w, s in zip(weeks, shortlists)]
    grow = lambda choose: curve([week_growth(choose(i), rets[i]) for i in range(len(weeks))])
    top = lambda s: [r["ticker"] for r in sorted(s, key=lambda r: (-r["beat_odds"], r["ticker"]))[:C.MAX_PICKS]]
    curves = {
        "Agents": grow(lambda i: weights[i]),
        "Whole shortlist, equal": grow(lambda i: equal(list(rets[i])) if rets[i] else {}),
        "No AI, highest odds": grow(lambda i: thirds(top(shortlists[i]))),
    }
    q0 = store.open_price(C.BENCH, weeks[0].buy)
    curves["QQQ"] = [C.START_CASH] + [C.START_CASH * store.open_price(C.BENCH, w.sell) / q0 for w in weeks]

    rng, rand = np.random.default_rng(C.RANDOM_SEED), []
    for _ in range(C.RANDOM_PORTFOLIOS):
        pick = lambda i: thirds([str(t) for t in rng.choice(sorted(rets[i]), min(C.MAX_PICKS, len(rets[i])), replace=False)]
                                if rets[i] else [])
        rand.append(grow(pick))
    finals = np.array([c[-1] for c in rand])

    total = {k: v[-1] / C.START_CASH - 1 for k, v in curves.items()}
    pct = float((finals < curves["Agents"][-1]).mean() * 100)
    bar = C.WIN_MULTIPLE * total["QQQ"]
    alt = store.open_price(C.BENCH, weeks[-1].sell) / store.open_price(C.BENCH, store.on_or_after(C.BENCH_ALT_START)) - 1
    won = total["Agents"] > 0 and total["Agents"] >= bar
    return {
        "dates": [weeks[0].buy] + [w.sell for w in weeks], "curves": curves,
        "random_bands": {str(q): np.percentile(np.array(rand), q, axis=0).tolist() for q in (5, 50, 95)},
        "returns": total, "drawdowns": {k: max_drawdown(v) for k, v in curves.items()},
        "win_bar": bar, "alt_bar_from_aug_2025": C.WIN_MULTIPLE * alt,
        "random_percentile": pct, "random_median_return": float(np.median(finals) / C.START_CASH - 1),
        "won": bool(won), "skill_claim": bool(won and pct > C.SKILL_PERCENTILE),
        "stock_returns": rets,
    }
