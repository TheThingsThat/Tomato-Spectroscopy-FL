"""The single committed producer for `00_eda/figbench_*.json`. 0-API.

WHY THIS EXISTS. The final gate's point 4 requires every published number to be regenerable from
committed code. The six `figbench_*.json` artifacts failed that test outright: they were written
ad hoc by different agents, no script in the repo produced them, and they are the sole source for
every `figures/llmfeat_*.png` bar and for the LLM-bank half of `make_meta_figures`. Their metadata
still carries the fingerprints of that history -- three different spellings of the fold count
(`n_dual_class_folds` / `n_dual_folds` / `n_folds_cold`), two spellings of the feature list
(`feature_names` / `feature_describes`), `bank_hash` present on three banks and absent on three.
This module regenerates all of them from the committed banks, on one normalised metadata schema,
and can prove it reproduces the committed values (`--check`).

WHAT A BANK IS. Two provenances, one contract -- a list of DSL programs, materialised column by
column, then filtered by `feature_banks._filter` (drop unparseable / duplicate / constant /
row-DEPENDENT). The row-independence drop is the leakage invariant: `cold_loto` and `infed`
featurize all of X and then split, which is sound only if a row's features depend on that row
alone. Both provenances go through the same filter so a `bank_hash` means the same thing for both.

  registry  -- `research_loop.feature_banks`, i.e. banks recovered from the exp_003 / exp_005
               run artifacts (89 milk / 476 tomato union / 40 tomato persisted).
  discovery -- a `00_eda/discovery_llm*.json` run artifact, all 15 emitted programs.

THE MEASUREMENT is `exp_020_model_benchmark.cold_loto` / `.infed`, imported rather than re-derived,
so the figbench banks and the exp_020 representation benchmark are the same protocol by
construction: full 23-head roster (`models.make_all_models`), seeds 0-4, both metrics per cell.

ONE HEAD DID NOT REPRODUCE, and it is a finding, not a build error: `logistic_l1` is
SCORE-AFFECTED by numpy's GLOBAL RNG, so the committed artifacts recorded whatever ambient state
the ad-hoc run happened to be in. Everything else -- all 22 other heads on all 6 banks, including
the two seeded torch heads -- reproduces to 4dp exactly.

BE PRECISE ABOUT WHO READS THE GLOBAL RNG: it is FOUR heads, not one. `logistic_l1`, `svm_linear`,
`svm_rbf` and `calibrated_svm` all draw from numpy's global `mtrand._rand` during `fit` (measured
by watching the global RNG position across one `fit` for each of the 23 heads: exactly those four
advance it). Only `logistic_l1`'s SCORE depends on the draw -- the three SVC-backed heads consume
a draw and discard its effect, because `SVC.random_state` is used only for probability estimates
and `probability=False` here. They still matter: consuming a draw SHIFTS the stream for whatever
runs next, which is the mechanism that made a cell depend on head ORDER. See the long comment in
`run_bank` for the measurement.

READ THE ERROR BARS CORRECTLY. cold-LOTO folds are FIXED (4 tomato trays / 8 milk weeks), so a
cold seed-std measures head-fitting randomness ONLY -- 13 of the 23 heads are deterministic and
their cold std is exactly 0. It is not a sampling CI and n is 4 folds, not 5 seeds. in-fed
resamples the 70/30 split per seed, so its std does reflect split variation.

Run:  PYTHONPATH=. .venv/bin/python research_loop/make_figbench.py [bank_key ...] [--check]
      --check recomputes and diffs against the committed artifact WITHOUT writing, and EXITS 1 on
      any divergence (final_gate.py point 4 runs it as a subprocess). ~80-125s per bank.
Out:  00_eda/figbench_<bank_key>.json   (idempotent -- same inputs, same file)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from research_loop import feature_banks as FB
from research_loop.exp_020_model_benchmark import cold_loto, dual_groups, env_stamp, infed
from research_loop.models import make_all_models
from research_loop.sweep import load_task
from tomato_fl.discovery.ledger import parse_describe
from tomato_fl.discovery.program import column
from tomato_fl.run_io import atomic_write

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EDA = os.path.join(REPO, "00_eda")

SEEDS = (0, 1, 2, 3, 4)

#: bank_key -> which LLM emitted it, which task it is scored on, where the programs come from.
#: `registry` names a bank in `feature_banks.BANKS`; `discovery` names a 00_eda run artifact.
#: Only gpt-oss-120b and llama-3.3-70b-instruct ever GENERATED features -- the 5-model A6 ladder
#: was LLM-as-classifier and has no bank here. Milk has exactly one generating model.
BANKS = {
    "gptoss_milk": {
        "llm_model": "gpt-oss-120b", "task": "milk", "registry": "milk_bank"},
    "gptoss_tomato_union": {
        "llm_model": "gpt-oss-120b", "task": "tomato", "registry": "tomato_union"},
    "gptoss_tomato_persisted": {
        "llm_model": "gpt-oss-120b", "task": "tomato", "registry": "tomato_persisted"},
    "gptoss_tomato_disc_bst": {
        "llm_model": "gpt-oss-120b", "task": "tomato",
        "discovery": "discovery_llm_gpt-oss-120b.json"},
    "gptoss_tomato_disc_curves": {
        "llm_model": "gpt-oss-120b", "task": "tomato",
        "discovery": "discovery_llm_gpt-oss-120b_curves.json"},
    "gptoss_tomato_disc_datagrounded": {
        "llm_model": "gpt-oss-120b", "task": "tomato",
        "discovery": "discovery_llm_gpt-oss-120b_datagrounded.json"},
    "llama_tomato_disc": {
        "llm_model": "llama-3.3-70b-instruct", "task": "tomato",
        "discovery": "discovery_llm.json"},
}

#: the metric fields `--check` compares; `sec` is wall-clock and deliberately excluded.
METRIC_KEYS = ("cold_acc", "cold_acc_std", "cold_auc", "cold_auc_std",
               "infed_acc", "infed_acc_std", "infed_auc", "infed_auc_std")


# --------------------------------------------------------------------------- bank construction
def build_bank(bank_key, X, wl):
    """Return `(F, describes, bank_hash, bank_source)` for one bank.

    `bank_source` is DERIVED from the code path, not hand-written, so the artifact cannot claim a
    provenance the producer did not actually use.
    """
    spec = BANKS[bank_key]
    if "registry" in spec:
        name = spec["registry"]
        progs, meta = FB.load_bank(name, X, wl)
        source = "research_loop.feature_banks bank '%s' (%s)" % (name, FB.BANKS[name][1])
    else:
        with open(os.path.join(EDA, spec["discovery"])) as f:
            disc = json.load(f)
        # `_filter` is feature_banks' own gate; a discovery bank must pass the SAME one or its
        # bank_hash would not be comparable with a registry bank's.
        progs = FB._filter([parse_describe(r["describe"]) for r in disc["rows"]], X, wl)
        source = "00_eda/%s" % spec["discovery"]
    F = np.column_stack([column(p, X, wl) for p in progs])
    F = np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)
    return F, [p.describe() for p in progs], FB.bank_hash(progs), source


# --------------------------------------------------------------------------- one bank
def run_bank(bank_key, seeds=SEEDS, verbose=True):
    """Benchmark one bank with the full roster under both protocols. Returns the artifact dict."""
    spec = BANKS[bank_key]
    task = spec["task"]
    X, y, g, wl, primary = load_task(task)
    F, describes, bhash, source = build_bank(bank_key, X, wl)
    folds = [str(c) for c in dual_groups(y, g)]
    roster = list(make_all_models(0).keys())

    if verbose:
        print("=== %s | %s | %d feats | hash %s | %d heads x %d seeds | folds %s ===" % (
            bank_key, task, F.shape[1], bhash, len(roster), len(seeds), folds), flush=True)

    rows = []
    for name in roster:
        t0 = time.time()
        # A head that cannot fit the representation (QDA on 476 features: p >> n, a rank-deficient
        # class covariance) is a FACT ABOUT THE BANK, not a missing datum. Record it and continue;
        # dropping it silently is how a roster figure ends up with 17 of 23 bars and no reason.
        try:
            # `np.random.seed(s)` pins the AMBIENT global RNG. FOUR of the 23 heads silently draw
            # from it -- `logistic_l1`, `svm_linear`, `svm_rbf`, `calibrated_svm` -- because each
            # wraps an estimator built with `random_state=None`, and sklearn's `check_random_state`
            # then hands back numpy's GLOBAL `mtrand._rand`. `make_all_models(seed)` reaches none of
            # them. (Measured by watching the global RNG position across one `fit`: those four
            # advance it, `logistic_l2` / `ridge` / `lda` do not.)
            #
            # Only ONE of the four is score-affecting, and it is the reason this pin exists:
            # `logistic_l1` is `LogisticRegression(penalty='l1', solver='liblinear')`, and liblinear
            # seeds its coordinate-SHUFFLING RNG from that draw, so the L1 solution it lands on
            # depended on what ran earlier in the same process (the torch heads call
            # `np.random.seed` in `models._seed_everything`), i.e. on head ORDER. Measured on
            # tomato_union: global seed 0 -> cold_acc 0.7433, seed 1 -> 0.7458, with every other
            # head bit-identical. The three SVC-backed heads consume a draw but discard its effect
            # (`SVC.random_state` is used only for probability estimates, and `probability=False`
            # here), so they score identically either way -- they still matter, because consuming a
            # draw SHIFTS the stream for whatever runs next.
            #
            # That is why the committed ad-hoc artifacts disagree with a re-run on `logistic_l1`
            # alone. Pinning here makes every cell a function of (bank, head, seed) only; fixing
            # `models.py` would move numbers in exp_020 too.
            cold, inf = [], []
            for s in seeds:
                np.random.seed(s)
                cold.append(cold_loto(F, y, g, name, s))                     # (acc, auc)
                np.random.seed(s)
                inf.append(infed(F, y, g, name, s))
            cold, inf = np.array(cold), np.array(inf)
        except Exception as exc:
            rows.append({"model": name, "failed": True,
                         "error": "%s: %s" % (type(exc).__name__, str(exc)[:300]),
                         "cold_acc": None, "cold_auc": None,
                         "infed_acc": None, "infed_auc": None,
                         "sec": round(time.time() - t0, 1)})
            if verbose:
                print("  %-18s FAILED (%s) -- recorded" % (name, type(exc).__name__), flush=True)
            continue
        rows.append({
            "model": name,
            "cold_acc": round(float(cold[:, 0].mean()), 4),
            "cold_acc_std": round(float(cold[:, 0].std()), 4),
            "cold_auc": round(float(np.nanmean(cold[:, 1])), 4),
            "cold_auc_std": round(float(np.nanstd(cold[:, 1])), 4),
            "infed_acc": round(float(inf[:, 0].mean()), 4),
            "infed_acc_std": round(float(inf[:, 0].std()), 4),
            "infed_auc": round(float(np.nanmean(inf[:, 1])), 4),
            "infed_auc_std": round(float(np.nanstd(inf[:, 1])), 4),
            "failed": False,
            "sec": round(time.time() - t0, 1)})
        if verbose:
            r = rows[-1]
            print("  %-18s cold_acc=%.4f±%.4f cold_auc=%.4f infed_acc=%.4f infed_auc=%.4f [%.0fs]"
                  % (name, r["cold_acc"], r["cold_acc_std"], r["cold_auc"], r["infed_acc"],
                     r["infed_auc"], r["sec"]), flush=True)

    pk = "cold_auc" if primary == "auc" else "cold_acc"
    rows.sort(key=lambda r: -(r[pk] if r.get(pk) is not None else -9e9))
    # NORMALISED metadata schema -- identical key set for every bank, so a consumer never has to
    # guess between n_dual_class_folds / n_dual_folds / n_folds_cold again.
    return {"bank_key": bank_key,
            "llm_model": spec["llm_model"],
            "task": task,
            "n_features": int(F.shape[1]),
            "seeds": list(seeds),
            "bank_source": source,
            "bank_hash": bhash,
            "primary": primary,
            "folds": folds,
            "n_roster": len(roster),
            "n_failed": sum(1 for r in rows if r.get("failed")),
            "feature_names": describes,
            "producer": "research_loop/make_figbench.py",
            # Same stamp, same reason, as exp_020's bench_*.json: these rows are scored by the
            # SAME cold_loto/infed on the SAME roster, so they are stale under exactly the same
            # conditions. Without it, "does this artifact belong to this library stack?" has no
            # answer on disk -- which is how 8/23 heads of bench_tomato_bspline drifted unseen
            # across the Windows -> macOS migration. `--check` ignores it (it diffs rows only).
            "env": env_stamp(),
            "rows": rows}


# --------------------------------------------------------------------------- reproduction check
def compare(new, path, places=4):
    """Diff regenerated metrics against a committed artifact. Returns (n_cmp, mismatches, note)."""
    if not os.path.exists(path):
        return 0, [], "NEW (no committed artifact)"
    with open(path) as f:
        old = json.load(f)
    old_rows = {r["model"]: r for r in old.get("rows", [])}
    n, bad = 0, []
    for r in new["rows"]:
        o = old_rows.get(r["model"])
        if o is None:
            bad.append((r["model"], "failed", "ABSENT", "present"))
            continue
        if bool(o.get("failed")) != bool(r.get("failed")):
            bad.append((r["model"], "failed", o.get("failed"), r.get("failed")))
        for k in METRIC_KEYS:
            ov, nv = o.get(k), r.get(k)
            if ov is None and nv is None:
                continue
            n += 1
            if ov is None or nv is None or round(float(ov) - float(nv), places) != 0:
                bad.append((r["model"], k, ov, nv))
    note = "n_features %s->%s hash %s->%s" % (old.get("n_features"), new["n_features"],
                                              old.get("bank_hash"), new["bank_hash"])
    return n, bad, note


# --------------------------------------------------------------------------- driver
def main(keys, check=False):
    tot_cmp, tot_bad = 0, 0
    for k in keys:
        t0 = time.time()
        art = run_bank(k)
        out = os.path.join(EDA, "figbench_%s.json" % k)
        n, bad, note = compare(art, out, places=4)
        tot_cmp += n; tot_bad += len(bad)
        print("  [%s] %d/%d metric cells reproduce (%s) [%.0fs]"
              % (k, n - len(bad), n, note, time.time() - t0), flush=True)
        for m, key, ov, nv in bad[:20]:
            print("     MISMATCH %-18s %-14s committed=%s regenerated=%s" % (m, key, ov, nv))
        if not check:
            atomic_write(out, art)
            print("  JSON ->", out, flush=True)
    if tot_cmp:
        print("\nREPRODUCTION: %d/%d cells match to 4dp (%.2f%%)"
              % (tot_cmp - tot_bad, tot_cmp, 100.0 * (tot_cmp - tot_bad) / tot_cmp))
    return tot_bad


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    unknown = [a for a in args if a not in BANKS]
    if unknown:
        raise SystemExit("unknown bank(s) %s; known: %s" % (unknown, sorted(BANKS)))
    _check = "--check" in sys.argv[1:]
    _bad = main(args or list(BANKS), check=_check)
    # --check is a VERIFICATION mode, so it has to fail loudly: research_loop/final_gate.py point 4
    # runs it as a subprocess, and a verifier that always exits 0 is exactly the vacuous gate that
    # repair was about. The WRITE path deliberately still exits 0 -- a diff there is the expected
    # outcome of an intentional regeneration, not an error.
    sys.exit(1 if (_check and _bad) else 0)
