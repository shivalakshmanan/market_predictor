"""Download Polymarket earnings markets, their odds history and Yahoo daily prices into data/.

Settlement prices, final volumes and closing dates are never written to disk, so no later
step can use them by accident.
"""
import datetime as dt
import gzip
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parents[1] / "data"
GAMMA = "https://gamma-api.polymarket.com/events"
ODDS = "https://data-api.polymarket.com/v2/prices-history"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/"
BENCH = "QQQ"
BACKTEST_END = dt.datetime(2026, 12, 25, tzinfo=dt.UTC)


def get(url, **params):
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def parse_report_date(text, created):
    """The estimated earnings date written in the market's own text (not its end date)."""
    m = re.search(r"release earnings (?:on|by) (\d{4}-\d{2}-\d{2})", text)
    if m:
        return m.group(1)
    m = re.search(r"release earnings (?:on|by) ([A-Z][a-z]+) (\d{1,2})(?:st|nd|rd|th)?,? ?(\d{4})?", text)
    if not m:
        return None
    month, day, year = m.groups()
    for fmt in ("%B %d %Y", "%b %d %Y"):
        try:
            d = dt.datetime.strptime(f"{month} {day} {year or created[:4]}", fmt).date()
        except ValueError:
            continue
        if not year and d < dt.date.fromisoformat(created[:10]) - dt.timedelta(days=60):
            d = d.replace(year=d.year + 1)
        return d.isoformat()
    return None


def fetch_events(first=dt.date(2025, 8, 1), last=dt.date(2027, 2, 1)):
    out, start = {}, first
    while start < last:
        end = start + dt.timedelta(days=14)
        for closed in ("true", "false"):
            offset = 0
            while True:
                page = get(GAMMA, closed=closed, tag_slug="earnings", end_date_min=f"{start}T00:00:00Z",
                           end_date_max=f"{end}T00:00:00Z", limit=100, offset=offset)
                for e in page or []:
                    out[e["id"]] = e
                if not page or len(page) < 100:
                    break
                offset += 100
        start = end
    return list(out.values())


def slim(e):
    title = e["title"]
    ticker = re.search(r"\(([A-Z][A-Z0-9.\-]{0,6})\)", title)
    if "beat" not in title.lower() or not ticker or len(e.get("markets", [])) != 1:
        return None
    m = e["markets"][0]
    if json.loads(m["outcomes"]) != ["Yes", "No"]:
        return None
    text = m.get("description") or ""
    eps = re.search(r"EPS for the relevant quarter is (-?\(?-?\$?-?[\d.]+\)?)", text)
    return {
        "event_id": e["id"], "title": title, "ticker": ticker.group(1).replace(".", "-"),
        "company": re.sub(r"^Will ", "", title.split(" (")[0]),
        "created_at": m["createdAt"], "est_report_date": parse_report_date(text, m["createdAt"]),
        "eps_estimate": eps.group(1).rstrip(".") if eps else None,
        "token_yes": json.loads(m["clobTokenIds"])[0],
    }


def fetch_odds(m):
    d = get(ODDS, token_id=m["token_yes"], interval="max", bucketSeconds=43200) or {"data": []}
    return m["event_id"], [[p["timestamp"], p["price"]] for p in d["data"] if p["resolution_seconds"] > 0]


def fetch_prices(ticker, last=None):
    p1 = int(dt.datetime(2024, 8, 1, tzinfo=dt.UTC).timestamp())
    p2 = int((last or dt.datetime.now(dt.UTC)).timestamp())
    try:
        d = get(YAHOO + ticker, period1=p1, period2=p2, interval="1d")
    except requests.RequestException:
        d = None
    if not d or not d["chart"]["result"] or "timestamp" not in d["chart"]["result"][0]:
        return ticker, None
    r = d["chart"]["result"][0]
    df = pd.DataFrame(r["indicators"]["quote"][0])
    df["adj"] = r["indicators"]["adjclose"][0]["adjclose"]
    df["date"] = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("America/New_York").strftime("%Y-%m-%d")
    df = df.dropna(subset=["open", "close", "adj"]).drop_duplicates("date", keep="last")
    k = df["adj"] / df["close"]
    return ticker, pd.DataFrame({"date": df["date"], "ticker": ticker, "open": (df["open"] * k).round(5),
                                 "close": df["adj"].round(5), "dollar_volume": (df["close"] * df["volume"]).round(0)})


def main():
    DATA.mkdir(exist_ok=True)
    events = fetch_events()
    markets = sorted(filter(None, map(slim, events)), key=lambda m: (m["created_at"], m["event_id"]))
    print(len(events), "events,", len(markets), "earnings markets,",
          sum(m["est_report_date"] is None for m in markets), "without a readable report date")
    with ThreadPoolExecutor(12) as ex:
        odds = dict(ex.map(fetch_odds, markets))
        prices = list(ex.map(lambda t: fetch_prices(t, BACKTEST_END), sorted({m["ticker"] for m in markets} | {BENCH})))
    missing = [t for t, p in prices if p is None]
    print("no Yahoo prices:", missing)
    (DATA / "markets.json").write_text(json.dumps(markets, indent=1))
    (DATA / "missing_tickers.json").write_text(json.dumps(missing))
    with gzip.open(DATA / "odds.json.gz", "wt") as f:
        json.dump(odds, f)
    pd.concat([p for _, p in prices if p is not None]).to_csv(DATA / "prices.csv.gz", index=False)


if __name__ == "__main__":
    main()
