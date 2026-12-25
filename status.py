"""Where the live trades stand right now, for the page.

Display only: the official figures come from the weekly job, which settles each week after the sale.
Nothing here can change a decision or a score."""
import datetime as dt
import json
import urllib.request
from zoneinfo import ZoneInfo

from predictor import config as C
from predictor import live_config as L
from predictor.engine import week_growth

NY = ZoneInfo("America/New_York")
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{}?range=3mo&interval=1d"


def fetch_quote(ticker):
    """{"opens": {date: opening price}, "last": latest price}, or None if Yahoo gave no usable answer."""
    try:
        req = urllib.request.Request(YAHOO.format(ticker), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as f:
            r = json.load(f)["chart"]["result"][0]
        days = [dt.datetime.fromtimestamp(t, NY).date().isoformat() for t in r["timestamp"]]
        opens = {d: o for d, o in zip(days, r["indicators"]["quote"][0]["open"]) if o}
        return {"opens": opens, "last": float(r["meta"]["regularMarketPrice"])}
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def position(quote, friday):
    """One stock in one week: waiting for the buy, open, or sold but not yet settled."""
    if quote is None:
        return {"state": "No price", "bought": None, "now": None, "change": None}
    days = sorted(quote["opens"])
    sell_from = (dt.date.fromisoformat(friday) + dt.timedelta(days=7)).isoformat()
    buy = next((d for d in days if friday <= d < sell_from), None)
    if buy is None:
        return {"state": "Waiting to buy", "bought": None, "now": quote["last"], "change": None}
    sell = next((d for d in days if d >= sell_from), None)
    bought = quote["opens"][buy]
    now = quote["opens"][sell] if sell else quote["last"]
    return {"state": "Sold" if sell else "Open", "bought": bought, "now": now, "change": now / bought - 1}


def portfolio(weeks, version, quote):
    """(value, complete). `complete` is False when a price is missing, so the value leaves that week out."""
    value, complete = C.START_CASH, True
    for w in weeks:
        weights = w["versions"][version]["weights"]
        if "stock_returns" in w:
            value *= week_growth(weights, w["stock_returns"])
            continue
        held = {t: position(quote(t), w["friday"]) for t in weights}
        if any(p["state"] == "No price" for p in held.values()):
            complete = False
        elif all(p["change"] is not None for p in held.values()):
            change = {t: p["change"] for t, p in held.items()}
            growth = week_growth(weights, change)
            if any(p["state"] == "Open" for p in held.values()):
                growth += sum(x * (1 - C.COST) * (1 + change[t]) * C.COST for t, x in weights.items())  # not sold yet
            value *= growth
    return value, complete


def qqq_value(weeks, quote):
    value = C.START_CASH
    for w in weeks:
        if "qqq_return" in w:
            value *= 1 + w["qqq_return"]
        else:
            change = position(quote(C.BENCH), w["friday"])["change"]
            value *= 1 + (change or 0)
    return value


def decision_day(friday):
    day = friday - dt.timedelta(days=1)
    return day - dt.timedelta(days=1) if day.isoformat() in L.HOLIDAY_THURSDAYS else day


def schedule(weeks, now):
    """(next Friday still to be decided or None, Friday whose choice was missed or None)."""
    ny = now.astimezone(NY)
    have = {w["friday"] for w in weeks}
    friday, last = (dt.date.fromisoformat(d) for d in (L.FIRST_BUY, L.LAST_BUY))
    missed = None
    while friday <= last:
        if friday.isoformat() not in have:
            if ny < dt.datetime.combine(friday, dt.time(9, 30), NY):
                return friday, missed
            missed = friday
        friday += dt.timedelta(days=7)
    return None, missed
