"""Named, content-hashed LLM feature banks (P0.3).

WHY THIS EXISTS. `exp_006.reconstruct_bank` read *mutable* run artifacts, so the same code
produced different banks at different times and nothing recorded which one a result used:

    run            tomato bank   tomato ICL                 milk bank   milk ICL
    earlier pilot  90            acc 0.719 / auc 0.769  (rank 1 of 9)   87   0.766 / 0.574
    paper run      476           acc 0.578 / auc 0.587  (rank 9 of 9)   89   0.758 / 0.529

The flip is not noise. `llm_icl_cold` selects the **top-10 features by TRAIN AUC** from whatever
bank it is handed, so the bank size decides what the model actually sees. A 476-column union has
far more chances to top-rank a spuriously high-train-AUC column that does not transfer. The
classical heads move ~3pp (they use every column and regularize); the ICL head moves **14pp**
because those 10 columns are its entire input. The two numbers are not two measurements of one
thing -- they are two different representations, and any comparison must name the bank.

WHAT IS AND IS NOT RECOVERABLE (established 2026-07-27, do not re-litigate):

* `tomato_union` (476) -- `programs_from_ledger` over exp_005's ledger returns 479 unique
  programs, 476 after the constant/row-dependence filter. This is the **union of everything the
  ledger mentions**, which its own docstring warns includes LLM over-emission (`parsed>n`) and
  unevaluated last-generation offspring. Reproducible.
* `tomato_persisted` (40) -- the feature strings actually committed in exp_005's `metrics.json`.
  All 40 are present in the ledger union. Reproducible.
* `tomato_gated90` -- **NOT RECOVERABLE.** exp_005 records `n_llm_features: 90` but persisted
  only 40 of the strings, and the ledger holds no `kind="evaluated"` records, so
  `evaluated_programs_from_records` returns 0. The gated bank behind the 0.719 pilot cannot be
  regenerated from committed artifacts. Do not claim to reproduce it; see A5.
* `milk_bank` (89) -- exp_003's `metrics.json` carries all 89 strings. Reproducible. Note the
  comment in `reconstruct_bank` said "full 87 (seed 1)" while the file on disk is **seed 9 with
  89**: a later exp_003 run overwrote it, and the 87-feature bank behind the earlier milk number
  is likewise gone.

Every bank returned here carries a content hash over its sorted `describe()` strings, so an
artifact can prove which representation produced it.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from tomato_fl.discovery.ledger import parse_describe, programs_from_ledger
from tomato_fl.discovery.program import column, is_row_independent

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "experiments")

#: name -> (task, human-readable provenance)
BANKS = {
    "tomato_union": ("tomato", "programs_from_ledger(exp_005 ledger.jsonl) -- union incl. "
                               "over-emission and unevaluated offspring"),
    "tomato_persisted": ("tomato", "exp_005 metrics.json['llm_features'] -- the 40 strings "
                                   "actually committed (of a claimed 90)"),
    "milk_bank": ("milk", "exp_003 metrics.json['llm_features'] -- 89 strings, seed 9"),
}

#: banks referenced by published numbers that cannot be regenerated from committed artifacts.
UNRECOVERABLE = {
    "tomato_gated90": "exp_005 claims n_llm_features=90 but persisted only 40 strings; the "
                      "ledger has no kind='evaluated' records. Behind the 0.719 pilot number.",
    "milk_bank87": "exp_003 metrics.json was overwritten by a later run (now seed 9, 89 feats). "
                   "Behind the earlier milk 0.766/0.574 number.",
}

#: what `exp_006.reconstruct_bank` resolves to today, per task -- kept so existing callers and
#: published numbers keep their meaning.
DEFAULT_BANK = {"tomato": "tomato_union", "milk": "milk_bank"}


def _raw_programs(name):
    task, _ = BANKS[name]
    if name == "tomato_union":
        return programs_from_ledger(os.path.join(EXP, "exp_005_tomato_bandmath_llm", "ledger.jsonl"))
    if name == "tomato_persisted":
        d = json.load(open(os.path.join(EXP, "exp_005_tomato_bandmath_llm", "metrics.json")))
        return [parse_describe(s) for s in d["llm_features"]]
    if name == "milk_bank":
        d = json.load(open(os.path.join(EXP, "exp_003_milk_llm", "metrics.json")))
        return [parse_describe(s) for s in d["llm_features"]]
    raise KeyError(name)


def _filter(progs, X, wl):
    """Drop unparseable, duplicate, constant, and row-DEPENDENT programs.

    Row-dependence is the leakage invariant (`docs/05`): a featurizer whose output for row i
    depends on any other row makes the featurize-then-split protocol unsound.
    """
    seen, keep = set(), []
    for p in progs:
        if p is None:
            continue
        dsc = p.describe()
        if dsc in seen:
            continue
        try:
            c = column(p, X, wl)
            if np.std(c) < 1e-12 or not is_row_independent(p, X, wl):
                continue
        except Exception:
            continue
        seen.add(dsc)
        keep.append(p)
    return keep


def bank_hash(progs):
    """sha256 over the sorted `describe()` strings -- order-independent, content-addressed."""
    h = hashlib.sha256()
    for d in sorted(p.describe() for p in progs):
        h.update(d.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def load_bank(name, X, wl):
    """Return `(programs, meta)`.

    `meta` is designed to be dropped straight into a result artifact so the representation behind
    a number is provable after the fact.
    """
    if name in UNRECOVERABLE:
        raise ValueError("bank %r is NOT recoverable from committed artifacts: %s"
                         % (name, UNRECOVERABLE[name]))
    if name not in BANKS:
        raise KeyError("unknown bank %r; known: %s" % (name, sorted(BANKS)))
    task, provenance = BANKS[name]
    progs = _filter(_raw_programs(name), X, wl)
    meta = {"bank": name, "bank_task": task, "bank_size": len(progs),
            "bank_hash": bank_hash(progs), "bank_provenance": provenance}
    return progs, meta


def default_bank_name(task):
    return DEFAULT_BANK[task]
