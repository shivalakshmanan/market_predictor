"""Past earnings reports, found in trading volume.

No free source of confirmed report dates answers GitHub's servers (Nasdaq's calendar times out). A report
is usually a stock's busiest day of the quarter, though, so past ones can be found in the prices we have.
"""
import numpy as np

from . import live_config as L


def volume_ratio(prices):
    """Each day's dollar volume over the median of the 20 days before it."""
    v = prices["dollar_volume"]
    return np.nan_to_num((v / v.rolling(20).median().shift(1)).to_numpy(dtype=float, copy=True), posinf=0)


def past_reports(prices):
    """Positions of the likely report days: the busiest days, at least 45 trading days apart."""
    ratio, found = volume_ratio(prices), []
    for i in np.argsort(-ratio, kind="stable"):
        if ratio[i] < L.REPORT_VOLUME or len(found) == L.MOVE_REPORTS:
            break
        if all(abs(i - j) >= L.REPORT_GAP_DAYS for j in found):
            found.append(int(i))
    return sorted(found)


def already_reported(prices, decision):
    """True if the last ten days hold a day so busy that the report is probably already out."""
    p = prices[prices.index <= decision]
    return bool((volume_ratio(p)[-10:] >= L.JUST_REPORTED_VOLUME).any())


def typical_move(prices, decision, volatility):
    """Likely size of an earnings-week move in percent, and how many past reports it rests on.

    The average of two estimates: the median move on past report days, and the stock's usual
    volatility. In the backtest's weeks the average came closer than either one."""
    p = prices[prices.index <= decision]
    close, days = p["close"].to_numpy(), [i for i in past_reports(p) if i > 0]
    usual = L.VOLATILITY_SCALE * volatility * (5 / 252) ** 0.5
    if len(days) < L.MIN_REPORTS:
        return round(float(usual), 1), 0
    moves = [abs(100 * (close[i] / close[i - 1] - 1)) for i in days]
    return round(float((np.median(moves) + usual) / 2), 1), len(days)
