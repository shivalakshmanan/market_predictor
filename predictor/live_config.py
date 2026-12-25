"""Rules of the live test. Locked before the first trade (see live/lock.json)."""
RUN_ID = "live-2027"
MODEL = "claude-haiku-5-5"          # one model for every version, so only the design differs
PRICE_IN, PRICE_OUT = 0.10, 0.50    # dollars per million tokens
EFFORT = "medium"

FIRST_BUY = "2027-01-08"            # a Friday
LAST_BUY = "2027-12-10"             # sold on 17 December 2027
# If the model is retired sooner, the test ends for all four versions in the same week.

VERSIONS = {
    "v1": "The backtest's agents and prompts, with the 20 lessons they ended with",
    "v2": "Code does the sums and sets position sizes; the agents get checked evidence",
    "v2 without lessons": "The same as v2, but with no evidence from past trades",
    "Single agent": "One agent makes the forecast; code sets the position sizes",
}

# Position sizes: half of the Kelly bet, inside the usual limits of 3 stocks and a third each.
KELLY = 0.5
ROUND_TRIP_PCT = 0.4

# Past reports, found in trading volume. All fitted on the backtest's weeks.
MOVE_REPORTS = 8                    # past reports used for the typical move
MIN_REPORTS = 3
REPORT_VOLUME = 1.8                 # times the usual volume
REPORT_GAP_DAYS = 45
VOLATILITY_SCALE = 1.25             # average earnings-week move over ordinary five-day volatility
JUST_REPORTED_VOLUME = 4.0          # a day this busy in the last ten means the report is probably out

# Evidence from closed trades
EVIDENCE_WEEKS = 64                 # older weeks drop out
MIN_WEEKS = 12
RELIABLE_T = 2.5                    # stricter than 2, because eight patterns are checked at once

# The main question, asked once at the end: do v2's forecasts rank stocks better than chance?
RANK_MIN_STOCKS = 4
RANK_T = 1.68                       # one-sided 5% for about 45 weeks

HOLIDAY_THURSDAYS = {"2027-11-25"}  # the market is closed, so Wednesday's close is used
