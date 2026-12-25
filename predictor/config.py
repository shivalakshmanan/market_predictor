"""Every rule of the backtest in one place. Locked by commit before the scored run."""
MODEL = "claude-haiku-4-5"          # training data ends July 2025, before the test starts
PRICE_IN, PRICE_OUT = 1.0, 5.0      # dollars per million tokens
API_CAP_USD = 25.0

FIRST_BUY = "2025-09-26"            # a Friday
LAST_BUY = "2026-12-11"             # the last Friday whose exit (18 Dec 2026) is in the data
START_CASH = 10_000.0
COST = 0.002                        # charged on each buy and on each sell
MAX_PICKS = 3
MAX_WEIGHT = 1 / 3
SHORTLIST = 10
VOL_DAYS = 60
LIQUID_DAYS = 20
MIN_DOLLAR_VOLUME = 20e6            # average per day over LIQUID_DAYS
LISTED_BEFORE_HOURS = 24
ODDS_RANGE = (0.05, 0.95)           # outside this the result is probably already known
BLOCKS = 5
RANDOM_PORTFOLIOS = 500
RANDOM_SEED = 20251225
WIN_MULTIPLE = 2.0
SKILL_PERCENTILE = 95
BENCH = "QQQ"
BENCH_ALT_START = "2025-08-01"      # the originally planned start; its bar is published too
