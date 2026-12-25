"""Report dates from Nasdaq's public earnings calendar.

Used twice: to check the date in Polymarket's text, and to measure how far each stock moved in
its past reports. If Nasdaq is unreachable the test carries on with Polymarket's dates, and says so.
"""
import datetime as dt
import time

import numpy as np
import requests

from . import live_config as L

URL = "https://api.nasdaq.com/api/calendar/earnings"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


def fetch_day(day):
    """Tickers reporting on `day`, or None if Nasdaq gave no usable answer."""
    for attempt in range(3):
        try:
            r = requests.get(URL, params={"date": day}, headers=HEADERS, timeout=20)
            r.raise_for_status()
            data = r.json().get("data")
            if data is None:
                print("Nasdaq gave no data for", day, str(r.json().get("status"))[:200])
                return None
            return sorted({x["symbol"].strip().replace("/", "-").replace(".", "-") for x in data.get("rows") or []})
        except (requests.RequestException, ValueError, KeyError, AttributeError) as e:
            print("Nasdaq failed for", day, repr(e)[:200])
            time.sleep(2 * attempt)
    return None


def weekdays(first, last):
    days = (first + dt.timedelta(days=i) for i in range((last - first).days + 1))
    return [d.isoformat() for d in days if d.weekday() < 5]


def update(calendar, friday, days_back=750, fetch=fetch_day):
    """Refresh the coming two weeks and fill gaps in the past. Stops early if Nasdaq is down."""
    coming = weekdays(friday - dt.timedelta(days=1), friday + dt.timedelta(days=14))
    # The last two weeks are read again too, because companies move their dates.
    recent = weekdays(friday - dt.timedelta(days=14), friday - dt.timedelta(days=2))
    old = [d for d in weekdays(friday - dt.timedelta(days=days_back), friday - dt.timedelta(days=15)) if d not in calendar]
    calendar = {d: v for d, v in calendar.items() if d not in coming}   # never trust a stale future date
    failures = 0
    for day in coming + recent + old:
        found = fetch(day)
        if found is None:
            failures += 1
            if failures >= 5:
                break
        else:
            calendar[day] = found
    return dict(sorted(calendar.items()))


def check_dates(markets, calendar, friday):
    """Correct the report date of open markets where Nasdaq lists the company in the coming two weeks.

    Returns the markets and {ticker: how the date was settled}."""
    first, last = (friday - dt.timedelta(days=1)).isoformat(), (friday + dt.timedelta(days=14)).isoformat()
    listed = {}
    for day in sorted(calendar):
        if first <= day <= last:
            for t in calendar[day]:
                listed.setdefault(t, day)
    out, how = [], {}
    for m in markets:
        t, said = m["ticker"], m["est_report_date"]
        if said is None or not first <= said <= last:
            # A company that Polymarket places outside the window is left alone: its market may be for another quarter.
            out.append(m)
            continue
        if t in listed:
            how[t] = "confirmed" if listed[t] == said else f"moved from {said}"
            m = {**m, "est_report_date": listed[t]}
        else:
            how[t] = "not confirmed"
        out.append(m)
    return out, how


def typical_move(prices, ticker, calendar, decision, volatility):
    """Median size of the move around past reports, in percent, and how many reports that rests on.

    Measured from the close before the report day to the close after it, which covers reports made
    before the open and after the close alike."""
    p = prices[prices.index <= decision]["close"]
    days, moves = list(p.index), []
    for day in sorted(calendar, reverse=True):
        if ticker not in calendar[day] or day > decision or day not in p.index:
            continue
        i = days.index(day)
        if 0 < i < len(days) - 1:
            moves.append(abs(100 * (p.iloc[i + 1] / p.iloc[i - 1] - 1)))
        if len(moves) == L.MOVE_REPORTS:
            break
    if len(moves) >= L.MIN_REPORTS:
        return round(float(np.median(moves)), 1), len(moves)
    return round(float(L.FALLBACK_SIGMAS * volatility * (5 / 252) ** 0.5), 1), 0
