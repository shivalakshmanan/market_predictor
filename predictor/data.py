"""Point-in-time data. Everything the agents see passes through `shortlist`, which only reads
rows dated on or before the decision."""
import copy
import datetime as dt
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import config as C

DATA = Path(__file__).resolve().parents[1] / "data"
NY = ZoneInfo("America/New_York")
BUCKET = 43200


@dataclass(frozen=True)
class Week:
    index: int
    block: int
    decision: str   # last trading day on or before Thursday; agents see its close
    buy: str        # first trading day on or after Friday; filled at the open
    sell: str       # first trading day on or after the next Friday; filled at the open


class Store:
    def __init__(self, markets, odds, prices):
        self.markets, self.odds = markets, odds
        self.prices = {t: g.set_index("date").sort_index() for t, g in prices.groupby("ticker")}
        self.calendar = list(self.prices[C.BENCH].index)

    @classmethod
    def load(cls, path=DATA):
        with gzip.open(path / "odds.json.gz", "rt") as f:
            odds = json.load(f)
        return cls(json.loads((path / "markets.json").read_text()), odds, pd.read_csv(path / "prices.csv.gz"))

    def with_markets(self, markets):
        """The same prices and odds with a different list of markets."""
        other = copy.copy(self)
        other.markets = markets
        return other

    def on_or_after(self, day):
        return next((d for d in self.calendar if d >= day), None)

    def weeks(self):
        out, friday = [], dt.date.fromisoformat(C.FIRST_BUY)
        while friday.isoformat() <= C.LAST_BUY:
            nxt = friday + dt.timedelta(days=7)
            decision = max(d for d in self.calendar if d < friday.isoformat())
            out.append((decision, self.on_or_after(friday.isoformat()), self.on_or_after(nxt.isoformat())))
            friday = nxt
        n = len(out)
        return [Week(i, i * C.BLOCKS // n, *w) for i, w in enumerate(out)]

    def open_price(self, ticker, day):
        """Opening price on `day`, or the last known close if the stock did not trade."""
        p = self.prices[ticker]
        if day in p.index:
            return float(p.at[day, "open"])
        return float(p[p.index < day]["close"].iloc[-1])

    def weekly_return(self, ticker, week):
        return self.open_price(ticker, week.sell) / self.open_price(ticker, week.buy) - 1

    def odds_at(self, event_id, cutoff):
        """Odds known at `cutoff`. A 12-hour point counts only once its whole bucket has passed."""
        pts = [p for t, p in self.odds.get(event_id, []) if t + BUCKET <= cutoff.timestamp()]
        return pts[-1] if pts else None

    def features(self, ticker, decision):
        p = self.prices.get(ticker)
        if p is None:
            return None
        p = p[p.index <= decision]
        if len(p) < C.VOL_DAYS + 1 or p.index[-1] != decision:
            return None
        if p["dollar_volume"].tail(C.LIQUID_DAYS).mean() < C.MIN_DOLLAR_VOLUME:
            return None
        c = p["close"]
        r = c.pct_change().dropna()
        ago = lambda n: round(float(100 * (c.iloc[-1] / c.iloc[-1 - n] - 1)), 1)
        return {
            "volatility_60d_annual_pct": round(100 * float(np.log1p(r.tail(C.VOL_DAYS)).std()) * 252**0.5, 1),
            "return_5d_pct": ago(5), "return_20d_pct": ago(20), "return_60d_pct": ago(60),
            "below_60d_high_pct": round(float(100 * (c.iloc[-1] / c.tail(60).max() - 1)), 1),
            "biggest_daily_moves_past_year_pct": [round(float(100 * x), 1) for x in
                                                  r.tail(250).loc[r.tail(250).abs().nlargest(4).index]],
        }

    def shortlist(self, week):
        """The scout: companies expected to report Monday to Thursday, most volatile first."""
        cutoff = dt.datetime.combine(dt.date.fromisoformat(week.decision), dt.time(16), NY)
        # Count from the calendar Friday, so a holiday-shifted buy keeps the same window.
        friday = dt.date.fromisoformat(C.FIRST_BUY) + dt.timedelta(days=7 * week.index)
        first, last = (friday + dt.timedelta(days=n) for n in (3, 6))
        rows = {}
        for m in self.markets:
            created = dt.datetime.fromisoformat(m["created_at"].replace("Z", "+00:00"))
            if created > cutoff - dt.timedelta(hours=C.LISTED_BEFORE_HOURS):
                continue
            if not first.isoformat() <= (m["est_report_date"] or "") <= last.isoformat():
                continue
            odds = self.odds_at(m["event_id"], cutoff)
            if odds is None or not C.ODDS_RANGE[0] <= odds <= C.ODDS_RANGE[1]:
                continue
            f = self.features(m["ticker"], week.decision)
            if f is None:
                continue
            before = self.odds_at(m["event_id"], cutoff - dt.timedelta(days=3))
            rows[m["ticker"]] = {   # the newest listing wins if a ticker appears twice
                "ticker": m["ticker"], "company": m["company"], "expected_report": m["est_report_date"],
                "eps_estimate": m["eps_estimate"], "beat_odds": round(odds, 3),
                "beat_odds_3d_ago": None if before is None else round(before, 3), **f}
        return sorted(rows.values(), key=lambda r: (-r["volatility_60d_annual_pct"], r["ticker"]))[:C.SHORTLIST]
