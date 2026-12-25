# Market predictor

Can a team of AI agents beat the Nasdaq-100 by trading around company earnings? This project tests it with $10,000 of pretend money over 64 weeks (26 September 2025 to 18 December 2026).

I built it to learn LangGraph, multi-agent design and persistent state. It is not investment advice.

**[Open the live page](https://shivalakshmanan-market-predictor-app-4xrkwa.streamlit.app)**

## Result: the agents lost

They made money and beat QQQ, but missed the bar of twice QQQ's return. They also did no better than chance.

| Portfolio | Return | Largest fall from a peak |
|---|---|---|
| **Agents** | **+19.9%** ($11,992) | -10.6% |
| Win bar (twice QQQ) | +24.8% | |
| QQQ | +12.4% | -15.8% |
| Whole shortlist, held equally | +54.1% | -19.0% |
| No AI, three highest beat odds | +58.9% | -29.1% |
| Median of 500 random portfolios | +17.7% | |

- **No sign of skill.** The agents finished ahead of 52% of random portfolios. Their forecasts were slightly worse than calling every stock a coin flip (Brier score 0.255, against 0.250).
- **They mostly sat in cash.** On average 76% of the money was uninvested, which explains both the smaller falls and the smaller gain.
- **The simple rules won, but that may be luck too.** They were almost always invested, and without its single best week the no-AI rule drops from +58.9% to +27.5%.
- **The agents taught themselves false lessons.** The reviewer did its own arithmetic and often got it wrong. After block 3 it wrote that the picks averaged -0.6%, when they had averaged +3.2%. After block 2 it wrote that stocks with volatility above 60% averaged -4.4%, when the true figure was +0.2%. The share of money invested fell from 36% in block 1 to 13% in block 4. The false lessons may have caused some of that, but one run can't prove it.

**What I would change:** calculate the statistics in code and let the reviewer only interpret them. That version needs new weeks to test on, because rerunning it on these weeks would be tuning to known answers.

## How a week works

```mermaid
flowchart LR
  S[Scout<br/>code] --> B[Bull<br/>Claude]
  S --> E[Bear<br/>Claude]
  B --> J[Judge<br/>Claude]
  E --> J
  J --> P[Stock picker<br/>Claude]
  P --> R[Risk gate<br/>code]
  R --> D[(Postgres)]
  D -. lessons .-> B & E & J & P
```

1. After Thursday's close, the **scout** finds companies with a Polymarket "will it beat earnings?" market that are expected to report next Monday to Thursday. It keeps the 10 most volatile.
2. The **bull** and **bear** argue about each stock at the same time.
3. The **judge** forecasts how each stock will move. It does not forecast the earnings beat, because most companies beat and the price often reflects that already.
4. The **stock picker** chooses up to 3 stocks, or holds cash.
5. The **risk gate** caps each stock at a third of the money. The portfolio buys at Friday's open and sells at the next Friday's open.

After each block of about 13 weeks, a **reviewer** agent reads the closed trades and writes lessons for the next block.

## What each part teaches

| Idea | Where | How it works |
|---|---|---|
| Graph of agents | [`predictor/graph.py`](predictor/graph.py) | Each agent is a node that reads shared state and returns only the fields it changes. |
| Parallel agents | `build_graph` | The scout has edges to both debaters. The edge from `["bull", "bear"]` makes the judge wait for both. |
| Conditional path | `build_graph` | If no company qualifies, the graph skips the agents and holds cash. |
| Structured replies | the Pydantic classes in `graph.py` | Claude must fill in a schema. Code rejects a reply that misses a stock and asks again. |
| Saved state | `PostgresSaver` in [`scripts/run_backtest.py`](scripts/run_backtest.py) | LangGraph saves state after every step. Each week has its own `thread_id`, so a crashed week resumes at the step that failed. |
| Long-term memory | [`predictor/memory.py`](predictor/memory.py) | Postgres keeps forecasts, trades, lessons and every model reply. |
| Limits on agents | `risk_gate` in [`predictor/engine.py`](predictor/engine.py), `Agent` in `graph.py` | Plain code enforces position limits and a $25 spending cap, whatever the agents say. |

## How the test avoids fooling itself

- **The model can't remember the answers.** Claude Haiku 4.5's training data ends in July 2025, before the test starts.
- **No hindsight in the data.** Final volumes, outcomes and closing dates are never saved. A test scrambles all later data and checks that the agents' view stays the same.
- **Rules came first.** Rules, prompts and data were committed before any return was calculated, and the runner refuses to score twice.
- **Lessons come only from closed trades.** A trade still open on decision day is left out.
- **Costs are charged.** Each purchase and each sale costs 0.2%.

**To win**, the agents must make money and return at least twice what QQQ does. **To claim skill**, they must also beat 95% of 500 random portfolios drawn from the same shortlists. The page also shows the whole shortlist held equally, and a no-AI rule that buys the three highest beat odds.

## Known limits

- 64 weeks is one small sample, and earnings come in seasons, so some weeks have few or no companies.
- Eight companies have no Yahoo price history and are missing ([list](data/missing_tickers.json)). If they were bought or delisted, that skews the results.
- The expected report date comes from the market's current text. I can't check whether Polymarket edited it later.
- Real companies sometimes report on a different day from the one expected.
- Fills at the opening price are optimistic for volatile stocks.
- When a Friday is a holiday, trades move to the next trading day.
- The AI assistant that helped write the code was trained on data covering most of the test period. Locking the rules early limits this risk but doesn't remove it.

## Run it

```bash
pip install -r requirements-run.txt
python -m pytest                          # add TEST_DATABASE_URL=postgresql://... for the Postgres tests
streamlit run app.py                      # shows the saved result
```

`python -m scripts.fetch_data` downloads the data again. `python -m scripts.run_backtest smoke` tries the agents on two made-up companies, and needs `ANTHROPIC_API_KEY` and `DATABASE_URL`. On GitHub, changing [`run_request.txt`](run_request.txt) starts the [Backtest workflow](.github/workflows/backtest.yml) with those two repository secrets.

Data comes from the public Polymarket and Yahoo Finance endpoints.
