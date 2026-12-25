"""Persistent state in Postgres: runs, forecasts, trades, lessons and every model reply.

LangGraph's own checkpoint tables live in the same database (see graph.py)."""
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

SCHEMA = """
create table if not exists runs (
  run_id text primary key, kind text not null, rules_commit text not null,
  started_at timestamptz default now(), finished_at timestamptz, summary jsonb);
create table if not exists forecasts (
  run_id text references runs, week int, ticker text, prob_up real, up_pct real, down_pct real,
  reason text, features jsonb, primary key (run_id, week, ticker));
create table if not exists trades (
  run_id text references runs, week int, ticker text, weight real, buy_date date, sell_date date,
  stock_return real, reason text, primary key (run_id, week, ticker));
create table if not exists lessons (
  run_id text references runs, block int, position int, lesson text, primary key (run_id, block, position));
create table if not exists llm_calls (
  run_id text references runs, call_key text, agent text, prompt text, reply jsonb,
  tokens_in int, tokens_out int, cost_usd real, created_at timestamptz default now(),
  primary key (run_id, call_key));
create table if not exists spend (
  id bigserial primary key, run_id text, agent text, cost_usd double precision, at timestamptz default now());
"""


def connect(url):
    # autocommit is what LangGraph's checkpointer needs; prepare_threshold=None suits pooled Neon URLs.
    return ConnectionPool(url, min_size=1, max_size=10, open=True,
                          kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row})


class Memory:
    def __init__(self, pool):
        self.pool = pool
        self.sql(SCHEMA)

    def sql(self, query, args=None):
        with self.pool.connection() as c:
            cur = c.execute(query, args)
            return cur.fetchall() if cur.description else []

    def start_run(self, run_id, kind, commit):
        """Create the run, or resume it. A run may not continue under different rules."""
        self.sql("insert into runs (run_id, kind, rules_commit) values (%s,%s,%s) on conflict do nothing",
                 (run_id, kind, commit))
        run = self.sql("select * from runs where run_id=%s", (run_id,))[0]
        if run["rules_commit"] != commit:
            raise SystemExit(f"{run_id} was started under rules {run['rules_commit']}, not {commit}")
        if run["finished_at"]:
            raise SystemExit(f"{run_id} is already finished. The test is run once.")

    def finish_run(self, run_id, summary):
        self.sql("update runs set finished_at=now(), summary=%s where run_id=%s", (Jsonb(summary), run_id))

    def cached_call(self, run_id, key):
        rows = self.sql("select reply from llm_calls where run_id=%s and call_key=%s", (run_id, key))
        return rows[0]["reply"] if rows else None

    def save_call(self, run_id, key, agent, prompt, reply, tin, tout, cost):
        self.sql("insert into llm_calls (run_id,call_key,agent,prompt,reply,tokens_in,tokens_out,cost_usd) "
                 "values (%s,%s,%s,%s,%s,%s,%s,%s) on conflict do nothing",
                 (run_id, key, agent, prompt, Jsonb(reply), tin, tout, cost))

    def add_spend(self, run_id, agent, cost):
        self.sql("insert into spend (run_id,agent,cost_usd) values (%s,%s,%s)", (run_id, agent, cost))

    def total_spend(self):
        return self.sql("select coalesce(sum(cost_usd),0) s from spend")[0]["s"]

    def save_week(self, run_id, week, state, returns):
        feats = {r["ticker"]: r for r in state["shortlist"]}
        for f in state["forecasts"]:
            self.sql("insert into forecasts values (%s,%s,%s,%s,%s,%s,%s,%s) on conflict do nothing",
                     (run_id, week.index, f["ticker"], f["prob_up"], f["up_pct"], f["down_pct"], f["reason"],
                      Jsonb(feats[f["ticker"]])))
        why = {p["ticker"]: p["reason"] for p in state["picks"]}
        for t, w in state["weights"].items():
            self.sql("insert into trades values (%s,%s,%s,%s,%s,%s,%s,%s) on conflict do nothing",
                     (run_id, week.index, t, w, week.buy, week.sell, returns[t], why.get(t)))

    def lessons(self, run_id):
        return [r["lesson"] for r in
                self.sql("select lesson from lessons where run_id=%s order by block, position", (run_id,))]

    def has_lessons(self, run_id, block):
        return bool(self.sql("select 1 from lessons where run_id=%s and block=%s limit 1", (run_id, block)))

    def save_lessons(self, run_id, block, lessons):
        for i, text in enumerate(lessons):
            self.sql("insert into lessons values (%s,%s,%s,%s) on conflict do nothing", (run_id, block, i, text))
