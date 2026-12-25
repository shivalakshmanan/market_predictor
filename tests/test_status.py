import datetime as dt

import pytest

import status
from predictor import config as C
from predictor.engine import week_growth

QUOTE = {"opens": {"2027-01-08": 100.0, "2027-01-11": 104.0}, "last": 110.0}
SOLD = {"opens": {**QUOTE["opens"], "2027-01-15": 120.0}, "last": 90.0}


def week(**kw):
    return {"friday": "2027-01-08", "versions": {"v2": {"weights": {"A": 0.3}}}, **kw}


def test_position_states():
    assert status.position(None, "2027-01-08")["state"] == "No price"
    assert status.position(QUOTE, "2027-01-15")["state"] == "Waiting to buy"
    p = status.position(QUOTE, "2027-01-08")
    assert p["state"] == "Open" and p["change"] == pytest.approx(0.10)
    p = status.position(SOLD, "2027-01-08")
    assert p["state"] == "Sold" and p["change"] == pytest.approx(0.20)      # the sale open, not today's price


def test_portfolio_value():
    value = lambda w, q: status.portfolio([w], "v2", lambda t: q)
    assert status.portfolio([], "v2", None) == (C.START_CASH, True)
    settled = C.START_CASH * week_growth({"A": 0.3}, {"A": 0.2})
    assert value(week(), SOLD)[0] == pytest.approx(settled)
    assert value(week(stock_returns={"A": 0.2}), None) == (pytest.approx(settled), True)
    still_open = C.START_CASH * (0.7 + 0.3 * (1 - C.COST) * 1.1)            # no selling cost yet
    assert value(week(), QUOTE)[0] == pytest.approx(still_open)
    assert value(week(), None) == (C.START_CASH, False)


def test_schedule():
    at = lambda *a: dt.datetime(*a, tzinfo=status.NY)
    first, second = dt.date(2027, 1, 8), dt.date(2027, 1, 15)
    assert status.schedule([], at(2026, 12, 25)) == (first, None)
    assert status.schedule([week()], at(2027, 1, 8, 12)) == (second, None)
    assert status.schedule([], at(2027, 1, 8, 12)) == (second, first)       # the first week was missed
    assert status.schedule([], at(2028, 1, 1))[0] is None
    assert status.decision_day(dt.date(2027, 11, 26)) == dt.date(2027, 11, 24)
