"""afe.ledger - a queryable SQLite run store.

The requirement is full process logging, not just final results: every prompt/response, every
candidate's code, every execution outcome, every fitness, every accept/reject - in a queryable format.
SQLite gives that: convergence and the comparison table are plain SELECTs (see analyze.py), and the raw
prompts/replies are retained for audit. One file per run; safe to re-open and append.

Schema (all rows carry strategy + fold so any slice is a WHERE):
  runs        one row per (strategy, outer fold): budget, totals, wall time
  calls       one row per LLM .complete(): prompt, reply, latency, the call index within the fold
  candidates  one row per proposed feature: source code, parsed name, generation/round, parent ids
  executions  one row per sandbox run of a candidate: ok, stage, error, which call produced it
  evals       one row per fitness evaluation: the fitness value and bank size at that point
  decisions   one row per accept/reject: accepted?, reason, the running best-so-far (for convergence)
  results     one row per (strategy, fold): the final held-out score, per-head JSON, bank size
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Dict, List, Optional, Sequence

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, strategy TEXT, fold TEXT, backbone TEXT,
  max_calls INT, max_seconds REAL, n_calls INT, n_candidates INT, wall_s REAL, ts REAL);
CREATE TABLE IF NOT EXISTS calls(
  id INTEGER PRIMARY KEY, strategy TEXT, fold TEXT, call_ix INT, kind TEXT,
  prompt TEXT, reply TEXT, latency_s REAL, ts REAL);
CREATE TABLE IF NOT EXISTS candidates(
  id INTEGER PRIMARY KEY, strategy TEXT, fold TEXT, gen INT, name TEXT,
  src_hash TEXT, source TEXT, parents TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS executions(
  id INTEGER PRIMARY KEY, strategy TEXT, fold TEXT, src_hash TEXT,
  ok INT, stage TEXT, error TEXT, repair_rounds INT, ts REAL);
CREATE TABLE IF NOT EXISTS evals(
  id INTEGER PRIMARY KEY, strategy TEXT, fold TEXT, src_hash TEXT,
  fitness REAL, bank_size INT, island INT, ts REAL);
CREATE TABLE IF NOT EXISTS decisions(
  id INTEGER PRIMARY KEY, strategy TEXT, fold TEXT, call_ix INT, src_hash TEXT,
  accepted INT, reason TEXT, best_so_far REAL, ts REAL);
CREATE TABLE IF NOT EXISTS results(
  id INTEGER PRIMARY KEY, strategy TEXT, fold TEXT, held TEXT,
  mean_acc REAL, per_head TEXT, bank_size INT, n_calls INT, wall_s REAL, ts REAL);
CREATE TABLE IF NOT EXISTS bank(
  id INTEGER PRIMARY KEY, strategy TEXT, fold TEXT, ord INT, src_hash TEXT, source TEXT, ts REAL);
"""


class Ledger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.executescript(_SCHEMA)
        self.db.commit()

    # -- writers -------------------------------------------------------------
    def run(self, strategy, fold, backbone, max_calls, max_seconds, n_calls, n_candidates, wall_s):
        self.db.execute(
            "INSERT INTO runs(strategy,fold,backbone,max_calls,max_seconds,n_calls,n_candidates,wall_s,ts)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (strategy, str(fold), backbone, max_calls, max_seconds, n_calls, n_candidates, wall_s, time.time()))
        self.db.commit()

    def call(self, strategy, fold, call_ix, kind, prompt, reply, latency_s):
        self.db.execute(
            "INSERT INTO calls(strategy,fold,call_ix,kind,prompt,reply,latency_s,ts) VALUES(?,?,?,?,?,?,?,?)",
            (strategy, str(fold), call_ix, kind, prompt, reply, latency_s, time.time()))
        self.db.commit()

    def candidate(self, strategy, fold, gen, name, src_hash, source, parents: Sequence[str] = ()):
        self.db.execute(
            "INSERT INTO candidates(strategy,fold,gen,name,src_hash,source,parents,ts) VALUES(?,?,?,?,?,?,?,?)",
            (strategy, str(fold), gen, name, src_hash, source, json.dumps(list(parents)), time.time()))
        self.db.commit()

    def execution(self, strategy, fold, src_hash, ok, stage, error, repair_rounds):
        self.db.execute(
            "INSERT INTO executions(strategy,fold,src_hash,ok,stage,error,repair_rounds,ts) VALUES(?,?,?,?,?,?,?,?)",
            (strategy, str(fold), src_hash, int(bool(ok)), stage, (error or "")[:500], repair_rounds, time.time()))
        self.db.commit()

    def evaluation(self, strategy, fold, src_hash, fitness, bank_size, island=-1):
        self.db.execute(
            "INSERT INTO evals(strategy,fold,src_hash,fitness,bank_size,island,ts) VALUES(?,?,?,?,?,?,?)",
            (strategy, str(fold), src_hash, _f(fitness), bank_size, island, time.time()))
        self.db.commit()

    def decision(self, strategy, fold, call_ix, src_hash, accepted, reason, best_so_far):
        self.db.execute(
            "INSERT INTO decisions(strategy,fold,call_ix,src_hash,accepted,reason,best_so_far,ts) VALUES(?,?,?,?,?,?,?,?)",
            (strategy, str(fold), call_ix, src_hash, int(bool(accepted)), reason, _f(best_so_far), time.time()))
        self.db.commit()

    def bank(self, strategy, fold, sources: Sequence[str]):
        """The final scored bank for a fold, in order - so it can be re-scored later with zero API calls."""
        from research_loop.afe.common import src_hash
        for i, s in enumerate(sources):
            self.db.execute("INSERT INTO bank(strategy,fold,ord,src_hash,source,ts) VALUES(?,?,?,?,?,?)",
                            (strategy, str(fold), i, src_hash(s), s, time.time()))
        self.db.commit()

    def result(self, strategy, fold, held, mean_acc, per_head: Dict[str, float], bank_size, n_calls, wall_s):
        self.db.execute(
            "INSERT INTO results(strategy,fold,held,mean_acc,per_head,bank_size,n_calls,wall_s,ts) VALUES(?,?,?,?,?,?,?,?,?)",
            (strategy, str(fold), str(held), _f(mean_acc), json.dumps(per_head), bank_size, n_calls, wall_s, time.time()))
        self.db.commit()

    # -- readers -------------------------------------------------------------
    def query(self, sql: str, args: Sequence = ()) -> List[tuple]:
        return list(self.db.execute(sql, args).fetchall())

    def close(self):
        self.db.close()


def _f(x) -> Optional[float]:
    try:
        x = float(x)
        return x if x == x else None      # drop NaN
    except (TypeError, ValueError):
        return None
