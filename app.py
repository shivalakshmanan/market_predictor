"""Streamlit page. It shows the saved backtest and the live test, and never calls a model."""
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import status
from predictor import config as C
from predictor import live_config as L
from predictor.engine import score
from predictor.live_report import WEEKS, load_weeks, report

ROOT = Path(__file__).parent
RESULT = ROOT / "results" / "backtest.json"
REPO = "https://github.com/shivalakshmanan/market_predictor"
# Colour-blind-checked order. A colour belongs to its series, whichever lines are shown.
LIVE_COLOURS = {"v2": "#257de0", "v1": "#8e5bd0", "v2 without lessons": "#00b894", "Single agent": "#f2a600", "QQQ": "#f47230"}
COLOURS = {"Agents": "#257de0", "QQQ": "#f47230", "Whole shortlist, equal": "#00b894", "No AI, highest odds": "#f2a600"}

st.set_page_config(page_title="Market predictor", page_icon="📈", layout="wide")


@st.cache_data
def load(stamp):
    """The saved run, scored against baselines that follow the agents' own limits."""
    r = json.loads(RESULT.read_text())
    q = r["curves"]["QQQ"]
    rows = [{"stock_returns": w["stock_returns"], "beat_odds": {s["ticker"]: s["beat_odds"] for s in w["shortlist"]}}
            for w in r["weeks"]]
    s = score(rows, [b / a - 1 for a, b in zip(q, q[1:])], {"Agents": [w["weights"] for w in r["weeks"]]})
    return {**r, **s.pop("portfolios")["Agents"], **s}


@st.cache_data
def load_live(stamp):
    weeks = load_weeks()
    return weeks, report(weeks)


@st.cache_data(ttl=900, show_spinner=False)
def quote(ticker):
    return status.fetch_quote(ticker)


def day(d):
    return f"{d:%A} {d.day} {d:%B %Y}"


def pct(x):
    return f"{x:+.1%}"


def growth_chart(r, shown, colours=COLOURS, bands=None):
    fig = go.Figure()
    d = pd.to_datetime(r["dates"])
    b = bands or r["random_bands"]
    fig.add_scatter(x=d, y=b["95"], mode="lines", line_width=0, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=d, y=b["5"], mode="lines", line_width=0, fill="tonexty", fillcolor="rgba(137,135,129,0.22)",
                    name="Middle 90% of random portfolios", hoverinfo="skip")
    for name in shown:
        fig.add_scatter(x=d, y=r["curves"][name], name=name, mode="lines",
                        line=dict(color=colours[name], width=2), hovertemplate="$%{y:,.0f}")
    fig.update_layout(height=430, hovermode="x unified", margin=dict(l=0, r=0, t=10, b=0),
                      legend=dict(orientation="h", y=-0.12), yaxis=dict(tickprefix="$", tickformat=",.0f"),
                      xaxis=dict(showgrid=False))
    return fig


@st.cache_data(ttl=600)
def database_counts(url):
    import psycopg
    with psycopg.connect(url, connect_timeout=15, prepare_threshold=None) as c:
        c.read_only = True
        q = """select (select count(*) from forecasts where run_id='scored-v1'), (select count(*) from trades where run_id='scored-v1'),
               (select count(*) from lessons where run_id='scored-v1'), (select count(*) from checkpoints where thread_id like 'scored-v1:%')"""
        return c.execute(q).fetchone()


st.title("Can AI agents trade earnings week?")
st.write("Claude agents read Polymarket odds and past prices, argue about each stock, then trade $10,000 of pretend money. "
         "Four versions are trading through 2027. The first version was tested once on 64 past weeks before that.")

live_tab, backtest_tab = st.tabs(["Live trades from January 2027", "Backtest"])

def live_page():
    weeks, rep = load_live(tuple(sorted((p.name, p.stat().st_mtime) for p in WEEKS.glob("*.json"))))
    upcoming, missed = status.schedule(weeks, dt.datetime.now(dt.UTC))
    if not weeks and upcoming:
        st.info(f"**Trading has not started.** The first choices are made on {day(status.decision_day(upcoming))} after "
                f"the market closes, and the first purchase is at the open the next morning.")
    elif upcoming:
        st.info(f"**The test is running.** {len(weeks)} weeks decided so far. The next choices are made on "
                f"{day(status.decision_day(upcoming))}.")
    else:
        st.info(f"**No more choices are due.** {len(weeks)} weeks were decided.")
    if missed:
        st.warning(f"No choice was recorded for the week starting {day(missed)}.")

    st.subheader("Where each portfolio stands")
    complete = True
    cols = st.columns(5)
    for c, v in zip(cols, L.VERSIONS):
        value, ok = status.portfolio(weeks, v, quote)
        complete &= ok
        c.metric(v, f"${value:,.0f}", pct(value / C.START_CASH - 1) if weeks else None)
        c.caption(L.VERSIONS[v])
    q = status.qqq_value(weeks, quote)
    cols[-1].metric("QQQ", f"${q:,.0f}", pct(q / C.START_CASH - 1) if weeks else None)
    cols[-1].caption("Bought once and held, for comparison")
    if not complete:
        st.warning("Yahoo did not answer for some stocks, so those weeks are left out of the values above.")

    st.subheader("Trades not yet settled")
    rows = []
    for w in (w for w in weeks if "stock_returns" not in w):
        reports = {s["ticker"]: s["expected_report"] for s in w["shortlist"]}
        for v in L.VERSIONS:
            for t, weight in w["versions"][v]["weights"].items():
                p = status.position(quote(t), w["friday"])
                money = lambda x: "-" if x is None else f"${x:,.2f}"
                rows.append({"Week": w["friday"], "Version": v, "Stock": t, "Share of money": f"{weight:.0%}",
                             "Status": p["state"], "Bought at": money(p["bought"]), "Latest or sale price": money(p["now"]),
                             "Change": "-" if p["change"] is None else pct(p["change"]), "Reports": reports[t]})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Prices are from Yahoo and refresh every 15 minutes when you reload the page. "
                   "Official figures are fixed after each week is sold.")
    else:
        st.write("None. " + ("All four versions held cash, or the latest week is settled." if weeks else
                             "Trades appear here once the first choices are made."))

    st.subheader("Finished trades")
    done = [{"Week": w["friday"], "Version": v, "Stock": t, "Share of money": f"{weight:.0%}",
             "Stock's move": pct(w["stock_returns"][t])}
            for w in reversed(weeks) if "stock_returns" in w for v in L.VERSIONS
            for t, weight in w["versions"][v]["weights"].items()]
    if done:
        st.dataframe(pd.DataFrame(done), hide_index=True, width="stretch")
        st.caption("Moves are before the 0.2% cost on each purchase and sale.")
    else:
        st.write("None yet.")

    if rep:
        st.subheader("How the versions compare")
        st.warning(f"**Early figures: {len(rep['dates']) - 1} weeks so far.** Luck decides most of this until the test ends.")
        st.table(pd.DataFrame({v: {
            "Return": pct(rep["returns"][v]), "Ahead of random": f"{p['random_percentile']:.0f}%",
            "Money invested": f"{p['invested']:.0%}",
            "Forecast error (0.25 is a coin flip)": "-" if f["brier"] is None else f"{f['brier']:.3f}",
            "Ranking skill (0 is chance)": "-" if f["rank_match"] is None else f"{f['rank_match']:+.2f}",
        } for v in L.VERSIONS for p, f in [(rep["portfolios"][v], rep["forecast_scores"][v])]}).T)
        st.plotly_chart(growth_chart(rep, list(LIVE_COLOURS), LIVE_COLOURS, rep["portfolios"]["v2"]["random_bands"]), width="stretch")
        st.caption(f"QQQ returned {pct(rep['returns']['QQQ'])}, so the bar is {pct(rep['win_bar'])}. "
                   "The grey band shows random portfolios with v2's position sizes.")
    if weeks:
        st.subheader("Each week's choices")
        n = st.selectbox("Live week", range(len(weeks))[::-1], format_func=lambda n: weeks[n]["friday"])
        w = weeks[n]
        st.caption(f"Decided {w['decided_at'].replace('T', ' ')[:16]} UTC.")
        if w["shortlist"]:
            chance = {v: {f["ticker"]: f["prob_up"] for f in w["versions"][v]["forecasts"]} for v in L.VERSIONS}
            st.dataframe(pd.DataFrame([{
                "Stock": s["ticker"], "Reports": s["expected_report"],
                "Typical move": f"{s['typical_move_pct']:.0f}%",
                **{v: f"{chance[v][s['ticker']]:.0%}" + (f", buys {w['versions'][v]['weights'][s['ticker']]:.0%}"
                                                       if s["ticker"] in w["versions"][v]["weights"] else "") for v in L.VERSIONS},
                "What happened": pct(w["stock_returns"][s["ticker"]]) if "stock_returns" in w else "Open"}
                for s in w["shortlist"]]), hide_index=True, width="stretch")
            st.caption("Each version's column shows its chance of a rise, and the share of its money it put in.")
        else:
            st.write("No company qualified, so all four versions held cash.")


def backtest_page():
    st.write("Version 1 traded 64 past weeks, from September 2025 to December 2026. It was run once, with the rules fixed beforehand.")
    if not RESULT.exists():
        st.info("The scored run has not finished yet, so there is no result to show.")
        return

    r = load(RESULT.stat().st_mtime)
    ret, bar = r["returns"], r["win_bar"]

    if r["won"]:
        st.success(f"**The agents won the backtest.** They returned {pct(ret['Agents'])}, against a bar of {pct(bar)} (twice QQQ).")
    else:
        st.error(f"**The agents lost the backtest.** They returned {pct(ret['Agents'])}. The bar was {pct(bar)}, twice QQQ's return.")
    st.write(f"They finished ahead of {r['random_percentile']:.0f}% of 500 random portfolios with the same position sizes. "
             + ("That clears the 95% needed to claim skill." if r["skill_claim"] else
                "A claim of skill needed a win and a place above 95%, so none is made."))

    cols = st.columns(5)
    for c, (label, value, note) in zip(cols, [
            ("Agents", ret["Agents"], f"${r['curves']['Agents'][-1]:,.0f} at the end"),
            ("QQQ", ret["QQQ"], "Bought once and held"),
            ("Whole shortlist, equal", ret["Whole shortlist, equal"], "Same stocks, a third each at most"),
            ("No AI, highest odds", ret["No AI, highest odds"], "Top 3 by beat odds"),
            ("Typical random portfolio", r["random_median_return"], "Median of 500, same cash level")]):
        c.metric(label, pct(value))
        c.caption(note)

    growth, week_tab, lessons_tab, how_tab = st.tabs(["Growth", "Week by week", "What the agents learned", "How it works"])

    with growth:
        shown = st.multiselect("Lines", list(COLOURS), default=list(COLOURS))
        st.plotly_chart(growth_chart(r, shown), width="stretch")
        held = sum(sum(w["weights"].values()) for w in r["weeks"]) / len(r["weeks"])
        st.caption(f"The agents kept {1 - held:.0%} of their money in cash on average. All lines except QQQ pay 0.2% on every purchase and every sale.")
        with st.expander("Show as a table"):
            st.dataframe(pd.DataFrame(r["curves"], index=r["dates"]).round(0), width="stretch")
        st.caption("Corrected on 25 December 2026. The first version of this page let the shortlist put all its money in one stock "
                   "(+54.1%) and compared the agents with fully invested random portfolios (ahead of 52%).")
        dd = pd.DataFrame({"Return": {k: pct(v) for k, v in ret.items()},
                           "Largest fall from a peak": {k: pct(v) for k, v in r["drawdowns"].items()}})
        st.table(dd)

    with week_tab:
        weeks = r["weeks"]
        i = st.selectbox("Week", range(len(weeks)), format_func=lambda i: f"{weeks[i]['buy']} to {weeks[i]['sell']}",
                         index=next((k for k, w in enumerate(weeks) if w["weights"]), 0))
        w = weeks[i]
        if not w["shortlist"]:
            st.write("No company qualified this week, so the portfolio stayed in cash.")
        else:
            f = {x["ticker"]: x for x in w["forecasts"]}
            st.dataframe(pd.DataFrame([{
                "Stock": s["ticker"], "Company": s["company"], "Beat odds": f"{s['beat_odds']:.0%}",
                "Chance of rising": f"{f[s['ticker']]['prob_up']:.0%}",
                "Weight": f"{w['weights'].get(s['ticker'], 0):.0%}",
                "What happened": pct(w["stock_returns"][s["ticker"]])} for s in w["shortlist"]]),
                hide_index=True, width="stretch")
            t = st.selectbox("Read the debate about", [s["ticker"] for s in w["shortlist"]])
            said = lambda side: next(a["argument"] for a in w[side] if a["ticker"] == t)
            a, b = st.columns(2)
            a.markdown("**Bull**")
            a.write(said("bull").replace("$", r"\$"))
            b.markdown("**Bear**")
            b.write(said("bear").replace("$", r"\$"))
            st.markdown("**Judge**")
            st.write(f[t]["reason"].replace("$", r"\$"))
            pick = next((p for p in w["picks"] if p["ticker"] == t and t in w["weights"]), None)
            st.markdown("**Stock picker**")
            st.write(pick["reason"].replace("$", r"\$") if pick else "Not bought.")

    with lessons_tab:
        st.write("After each block of about 13 weeks, a reviewer read the closed trades and wrote lessons for the next block. "
                 "These are the agents' own words.")
        st.warning("**Many of the numbers below are wrong.** The reviewer did its own arithmetic. After block 3 it wrote that "
                   "the picks averaged -0.6%, when they had averaged +3.2%. The new version calculates these in code.")
        for block in sorted({x["block"] for x in r["lessons"]}):
            st.subheader(f"After block {block + 1}")
            for x in r["lessons"]:
                if x["block"] == block:
                    st.markdown("- " + x["lesson"].replace("$", r"\$"))

    with how_tab:
        st.markdown(f"""
1. **Scout (code).** After Thursday's close, it lists up to 10 volatile companies expected to report next Monday to Thursday.
2. **Bull and bear (Claude).** They argue each side at the same time.
3. **Judge (Claude).** It weighs both and forecasts each stock's move.
4. **Stock picker (Claude).** It picks up to 3 stocks, or holds cash.
5. **Risk gate (code).** It caps each stock at a third of the money. There is no shorting or borrowing.

LangGraph runs the steps. Postgres stores each step, forecast, trade and lesson, so a stopped run can resume.

**Limits to keep in mind**
- The model is Claude Haiku 4.5, whose training data ends in July 2025, before the test begins.
- The test starts in September 2025 because Polymarket had almost no earnings markets earlier. Starting QQQ on
  1 August 2025 would put the bar at {pct(r['alt_bar_from_aug_2025'])}.
- Eight companies had no Yahoo prices and were left out.
- One run over 64 weeks is a small sample, and luck plays a large part.

Rules locked in commit [`{r['rules_commit'][:7]}`]({REPO}/commit/{r['rules_commit']}). Model cost: ${r['cost_usd']:.2f}. [Code on GitHub]({REPO}).

This is a learning project, not investment advice.""")
        try:
            url = st.secrets.get("DATABASE_URL")
        except FileNotFoundError:
            url = None
        if url:
            try:
                n = database_counts(url)
                st.caption(f"Live from Postgres: {n[0]} forecasts, {n[1]} trades, {n[2]} lessons and {n[3]} saved graph steps.")
            except Exception:
                st.caption("The database is not reachable right now. Everything above comes from the saved result file.")


with live_tab:
    live_page()

with backtest_tab:
    backtest_page()
