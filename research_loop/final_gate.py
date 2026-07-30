"""The 8-point final gate from TODO_CLAIMS_PROGRAM.md, as a runnable check. 0-API.

Gate status was previously something the author asserted in prose. That is exactly the failure mode
this whole program was built to remove, so it is a script: run it, get a per-point PASS/FAIL, and
re-run it after any additional seeds land.

Point 3 is the one that currently fails, and it fails LOUDLY on purpose -- it enumerates every LLM
artifact below the >=5-seed bar rather than summarising. Those numbers are honest and their limits
are recorded in their Run Log rows; they are simply not paper-ready by the program's own standard.

POINT 4 USED TO BE VACUOUS and its repair is the reason this docstring is long. It globbed
PRODUCERS, asserted producer and artifact were both in `git ls-files`, and stopped -- it never
invoked a producer and never compared a value. Two consequences, both real rather than theoretical:
(a) none of the ten patterns matched the figure chain, so the 9 artifacts behind all 18 committed
figures (7x figbench_*.json, meta_top10.json, llmfeat_figures_index.json) were simply not examined,
and the gate reported PASS on a tree with all three figure producers deleted; (b) even for the 53
artifacts it did examine, "tracked" is a statement about git, not about numbers -- an artifact whose
values had silently drifted away from what its producer emits passed unchallenged. Point 4 now
reports three separate kinds of evidence and NEVER conflates them (see `check4_*` below):

  TRACKED    -- producer and artifact are in git AND present in the working tree. Necessary,
                nowhere near sufficient. Cheap.
  JOINED     -- every number in a DERIVED artifact equals the cell in the upstream artifact that
                derived artifact itself names as its source, plus the derivation is complete (no
                head dropped from a roster figure, nothing outside a top-10 that outscores it).
                Pure JSON, milliseconds. Verifies the figure chain, not the benchmark under it.
  RE-RUN     -- the producer is actually executed in its own verification mode and its output
                diffed against the committed artifact.

THREE MORE DEFECTS were found in the repaired point 4 by an adversarial re-read, all reproduced
before being fixed here, and all of the same family -- the gate describing itself as checking more
than it checked:

  (a) `git ls-files` is INDEX membership, not disk existence. It keeps listing a file that has been
      deleted from the working tree, so moving two of the three figure producers out of the tree
      still printed [PASS]. It also lists merely-STAGED files: of the 21 paths it reports under
      figures/, `git ls-tree -r HEAD` reports 3. "Tracked" therefore meant neither "on disk" nor
      "committed", and the gate conflated all three. `git_state()` now returns both sets, presence
      on disk is required, and staged-not-committed is reported separately rather than silently
      counted as verified. A tracked artifact MISSING from the tree is now a failure instead of a
      pattern that "matched nothing" and was skipped.
  (b) A source artifact named by a derived one but absent raised an uncaught FileNotFoundError out
      of `_art`, killing main() before points 5-8 ran -- a missing source SILENCED the gate rather
      than failing it, and the two join tiers disagreed about it (check4_join_meta degraded
      gracefully, check4_join_llmfeat crashed). Both tiers now report it as a finding, and every
      tier call is wrapped so that an unexpected exception is a [FAIL] with a reason.
  (c) The JOINED tier value-checked 40 of meta_top10.json's 1400 published `ranked` entries while
      the ledger called the artifact "joined to their sources above". Poisoning rank 39 to 0.9999
      went undetected. All 1400 are joined now -- measured at ~2 ms, because it is a dict lookup,
      not a re-fit -- and llmfeat's `n_heads_at_or_below_baseline` (R110's headline scientific
      correction, previously joined by nothing and covered by no test) is recomputed from the
      source rows. Coverage in the printed ledger is now measured counts, never an adjective.

RE-RUN IS THE EXPENSIVE ONE and the default deliberately does not do all of it: one figbench bank
costs ~80-125s (23 heads x 5 seeds x 2 protocols, torch heads dominating), so all 7 is ~10-15min
and exp_020's 24 bench_*.json have no check mode at all and would be far worse. The default
re-runs ONE declared bank (CHECK_BANK) and then SAYS SO -- the printed detail names what was
re-run and what was only tracked. `--deep` re-runs all 7 banks. A gate that claimed the whole
chain on the strength of one bank would be the same failure it was written to remove.

Run:  PYTHONPATH=. .venv/bin/python research_loop/final_gate.py [--deep] [--bank KEY]
"""
from __future__ import annotations

import fnmatch
import glob
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDA = os.path.join(REPO, "00_eda")

#: artifact glob (REPO-relative, so it can reach outside 00_eda) -> committed script that
#: regenerates it. A pattern that currently matches nothing is skipped, not failed, so this table
#: may name producers whose artifacts have not been generated on this checkout.
PRODUCERS = {
    "00_eda/b3_matched_k_*.json": "research_loop/run_b3_matched_k.py",
    "00_eda/b3_paired_stats.json": "research_loop/analyze_b3_paired.py",
    "00_eda/b2_pareto.json": "research_loop/make_b2_pareto.py",
    "00_eda/b6_interpretability.json": "research_loop/make_b6_interpretability.py",
    "00_eda/b7_grr_*.json": "scripts/run_feature_source_ab.py",
    "00_eda/b8_blinding_recovered.json": "research_loop/recover_b8_blinding.py",
    "00_eda/milk_discovery_sdaap.json": "scripts/run_milk_discovery.py",
    "00_eda/a3_infed_icl_*.json": "research_loop/run_a3_infed_icl.py",
    "00_eda/a5_bank_reconcile_*.json": "research_loop/run_a5_bank_reconcile.py",
    "00_eda/a6_ladder_*.json": "research_loop/run_a6_model_ladder.py",
    # --- the figure chain. Added because NONE of the ten patterns above matched any of it: the
    #     9 artifacts below feed all 18 committed PNGs and point 4 was not looking at them.
    "00_eda/figbench_*.json": "research_loop/make_figbench.py",
    "00_eda/meta_top10.json": "research_loop/make_meta_figures.py",
    "00_eda/llmfeat_figures_index.json": "research_loop/make_llmfeat_figures.py",
    "research_loop/experiments/exp_020_model_benchmark/bench_*.json":
        "research_loop/exp_020_model_benchmark.py",
}

#: producer -> argv that makes it RECOMPUTE and diff against the committed artifact without
#: writing. Only producers listed here can ever reach the RE-RUN tier; everything else is reported
#: as tracked-only, by name, so the ledger never implies more than was done.
VERIFY_MODE = {"research_loop/make_figbench.py": ["--check"]}

#: the one bank the default run re-executes. Fixed rather than rotating so two runs of the gate on
#: the same tree give the same answer; it is the cheapest measured bank (~82s wall, 184 metric
#: cells) and `--deep` covers the other six.
CHECK_BANK = "gptoss_tomato_persisted"

#: LLM-number artifacts subject to point 3 -> how seeds are counted
LLM_GLOBS = ["a3_infed_icl_*.json", "a5_bank_reconcile_*.json", "a6_ladder_*.json"]

MIN_SEEDS = 5
results = []


def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  -- " + detail) if detail else ""))
    return ok


# =========================================================================== point 4: regenerable
_ROWS_CACHE = {}

#: Measured coverage of the run, refilled by the tier functions on every `point4()` call and
#: printed verbatim in the ledger. It exists because the previous ledger described coverage with an
#: adjective ("joined to their sources above") that was wrong by a factor of 35. Numbers only.
COVERAGE = {}


class ArtifactMissing(Exception):
    """A named source artifact is absent from disk or unreadable.

    Formerly this surfaced as an uncaught FileNotFoundError from `_art`, which aborted `main()`
    before points 5-8 could run: deleting a source SILENCED the gate instead of failing it. It is
    an exception rather than a sentinel so no caller can forget to look at a return value.
    """


def _art(rel):
    """Load a repo-relative artifact, caching by path (the join walks each source many times).

    Raises ArtifactMissing -- never FileNotFoundError/ValueError -- so callers have one thing to
    catch and a message that names the artifact.
    """
    if rel not in _ROWS_CACHE:
        p = os.path.join(REPO, rel)
        if not rel or not os.path.exists(p):
            raise ArtifactMissing("source artifact %r is named but is not on disk" % rel)
        try:
            with open(p) as f:
                d = json.load(f)
        except (OSError, ValueError) as exc:
            raise ArtifactMissing("source artifact %s is unreadable (%s: %s)"
                                  % (rel, type(exc).__name__, str(exc)[:60]))
        _ROWS_CACHE[rel] = (d, {r["model"]: r for r in d.get("rows", [])})
    return _ROWS_CACHE[rel]


def _art_or_none(rel, bad, tag, missing):
    """`_art` with the failure recorded as a gate finding instead of raised.

    De-duplicated per source: one deleted bench_*.json is named by up to 293 published rows, and
    293 copies of one message is not a report -- it would push every other finding past the 8-line
    print budget, which is its own way of hiding a defect.
    """
    if rel in missing:
        return None
    try:
        return _art(rel)
    except ArtifactMissing as exc:
        missing.add(rel)
        bad.append("%s: %s" % (tag, exc))
        return None


def _eq(a, b, places=4):
    """4dp equality that treats None as a value, since `failed` rows carry None metrics."""
    if a is None or b is None:
        return a is None and b is None
    return round(float(a) - float(b), places) == 0


def _git(args):
    """A `git` query returning a set of paths, or None if the command itself failed.

    NUL-delimited (`-z`) rather than whitespace-split: a path containing a space would otherwise
    become two phantom entries, one of which is silently "untracked".
    """
    r = subprocess.run(["git"] + args, cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return {p for p in r.stdout.split("\0") if p}


def git_state():
    """(tracked, committed) -- two DIFFERENT facts the gate used to conflate into one.

    tracked   = `git ls-files`: INDEX membership. It lists merely-staged files, and it keeps
                listing a file after it is deleted from the working tree. That second property is
                what let two of the three figure producers be moved out of the tree while point 4
                printed [PASS]; membership here is therefore necessary but says nothing about disk.
    committed = `git ls-tree -r HEAD`: what a fresh clone would actually get. Of the 21 paths
                `ls-files` reports under figures/, `ls-tree HEAD` reports 3.

    Staged-but-not-committed is NOT treated as a failure -- staging without committing is the
    working convention here -- but it is reported, because "regenerable from committed code" is
    the literal claim of this gate point and a staged-only file does not satisfy it yet.
    """
    tracked, committed = _git(["ls-files", "-z"]), _git(["ls-tree", "-r", "-z", "--name-only",
                                                         "HEAD"])
    return (tracked or set()), (committed or set())


def check4_tracking(tracked, committed=None):
    """TRACKED tier: producer and artifact are in git AND present in the working tree.

    Three findings this tier now raises that it previously could not:
      * a producer git still lists but which is NOT on disk (the reproduced [PASS]-on-a-broken-tree
        bug -- `prod in tracked` was true for a file that had been moved away);
      * an artifact git lists that is NOT on disk. Before, such a file simply failed to match its
        glob, the pattern "matched nothing", and it was skipped rather than failed;
      * (reported, not failed) anything tracked but absent from HEAD, i.e. staged only.

    Returns (n_artifacts_examined, failures); the staged/skipped detail goes to COVERAGE so the
    two-value signature older callers use keeps working.
    """
    committed = set() if committed is None else committed
    bad, n, staged, skipped = [], 0, [], []
    for pattern, prod in PRODUCERS.items():
        on_disk = {os.path.relpath(h, REPO) for h in glob.glob(os.path.join(REPO, pattern))}
        # git's opinion of what this pattern covers, so a DELETED-but-tracked artifact is a
        # finding rather than an empty glob. fnmatch is enough: every pattern is dir-anchored.
        in_git = {p for p in tracked if fnmatch.fnmatch(p, pattern)}
        if not on_disk and not in_git:
            skipped.append(pattern)
            continue
        if not os.path.exists(os.path.join(REPO, prod)):
            bad.append("producer %s is NOT in the working tree (git may still list it -- "
                       "`git ls-files` is index membership, not disk existence)" % prod)
        elif prod not in tracked:
            bad.append("producer %s untracked" % prod)
        elif prod not in committed:
            staged.append(prod)
        for rel in sorted(on_disk | in_git):
            n += 1
            if rel not in on_disk:
                bad.append("artifact %s is tracked by git but MISSING from the working tree" % rel)
            elif rel not in tracked:
                bad.append("artifact %s untracked" % rel)
            elif rel not in committed:
                staged.append(rel)
    COVERAGE["tracked_artifacts"] = n
    COVERAGE["staged_not_committed"] = sorted(set(staged))
    COVERAGE["patterns_matching_nothing"] = sorted(skipped)
    return n, bad


def check4_join_llmfeat():
    """JOINED tier, roster figures. Every bar equals its source figbench cell.

    llmfeat_figures_index.json is the data actually rendered onto figures/llmfeat_*.png, and it
    names its own source in `artifact`, so this is a join and needs no second implementation of the
    producer. Completeness matters as much as the values: `n_heads` must equal the source roster
    (a figure that quietly drops a head is the failure mode exp_020 already hit once) and the
    ranking must be genuinely sorted, or "best_head" is decoration.

    THE DERIVED SCALARS ARE JOINED TOO, and that is new. `n_heads_at_or_below_baseline` is R110's
    headline scientific correction -- "N of 23 heads do not beat chance" is the sentence the paper
    leans on -- and it was recomputed by nothing and covered by no test: poisoning one from 14 to 0
    passed the gate and the whole suite. It is now recomputed straight from the source rows, under
    the producer's own definition of a scored head (`failed` OR a null metric counts as failed), as
    are `n_failed` and the per-figure `baseline`. The PNG each entry claims to have drawn must also
    be on disk -- an index describing figures that are not there is the deleted-producer scenario
    seen from the other end.
    """
    rel = "00_eda/llmfeat_figures_index.json"
    bad, n, n_scalar, missing = [], 0, 0, set()
    if not os.path.exists(os.path.join(REPO, rel)):
        COVERAGE["llmfeat"] = "artifact not present on this checkout -- nothing joined"
        return 0, []
    pair = _art_or_none(rel, bad, "llmfeat index", missing)
    if pair is None:
        COVERAGE["llmfeat"] = "index unreadable -- nothing joined"
        return 0, bad
    idx = pair[0]
    for fig in idx.get("figures", []):
        tag = "%s/%s" % (fig.get("bank_key"), fig.get("case"))
        case = idx.get("cases", {}).get(fig.get("case"))
        if case is None:
            bad.append("%s: case %r is not described by the index's own `cases`"
                       % (tag, fig.get("case")))
            continue
        pair = _art_or_none(fig.get("artifact"), bad, tag, missing)
        if pair is None:
            continue
        src, rows = pair
        if len(rows) != fig.get("n_heads"):
            bad.append("%s: n_heads %s but source has %d rows" % (tag, fig.get("n_heads"),
                                                                  len(rows)))
        if not _eq(src.get("n_features"), fig.get("n_features"), 6):
            bad.append("%s: n_features %s vs source %s" % (tag, fig.get("n_features"),
                                                           src.get("n_features")))
        # --- derived scalars, recomputed from the source rows (see docstring)
        key, base = case["key"], fig.get("baseline")
        n_scalar += 1
        if not _eq(case.get("baseline"), base, 6):
            bad.append("%s: baseline %s but the index's own case declares %s"
                       % (tag, base, case.get("baseline")))
        # the producer's definition: a head is failed if flagged OR its metric is null
        alive = [r for r in rows.values() if not r.get("failed") and r.get(key) is not None]
        n_scalar += 1
        want_failed = len(rows) - len(alive)
        if fig.get("n_failed") != want_failed:
            bad.append("%s: n_failed %s but source has %d failed/null-metric row(s)"
                       % (tag, fig.get("n_failed"), want_failed))
        n_scalar += 1
        want_below = (sum(1 for r in alive if float(r[key]) <= float(base))
                      if base is not None else 0)
        if fig.get("n_heads_at_or_below_baseline") != want_below:
            bad.append("%s: n_heads_at_or_below_baseline %s but %d of %d scored head(s) in the "
                       "source are at or below %s"
                       % (tag, fig.get("n_heads_at_or_below_baseline"), want_below, len(alive),
                          base))
        png = fig.get("figure")
        if png and not os.path.exists(os.path.join(REPO, png)):
            bad.append("%s: indexes %s, which is not in the working tree" % (tag, png))
        seen, prev = set(), None
        for e in fig.get("ranking", []):
            seen.add(e["model"])
            r = rows.get(e["model"])
            if r is None:
                bad.append("%s: head %s not in source" % (tag, e["model"]))
                continue
            n += 1
            if bool(r.get("failed")) != bool(e.get("failed")):
                bad.append("%s/%s: failed %s vs %s" % (tag, e["model"], e.get("failed"),
                                                       r.get("failed")))
            if not _eq(r.get(case["key"]), e.get("value")):
                bad.append("%s/%s: %s plotted %s, source %s" % (tag, e["model"], case["key"],
                                                                e.get("value"), r.get(case["key"])))
            v = e.get("value")
            if v is not None and prev is not None and v > prev + 1e-9:
                bad.append("%s: ranking not sorted at %s" % (tag, e["model"]))
            if v is not None:
                prev = v
        # NB `absent`, not `missing`: `missing` is the de-dup set threaded through _art_or_none
        # for the whole call, and rebinding it here would both lose that state and start testing
        # artifact paths for membership in a set of head names.
        absent = set(rows) - seen
        if absent:
            bad.append("%s: %d source head(s) absent from the figure: %s"
                       % (tag, len(absent), sorted(absent)[:3]))
        best = [e for e in fig.get("ranking", []) if e.get("value") is not None]
        if best and (fig.get("best_head") != best[0]["model"]
                     or not _eq(fig.get("best_value"), best[0]["value"])):
            bad.append("%s: best_head/%s disagrees with the ranking head" % (tag,
                                                                            fig.get("best_head")))
    COVERAGE["llmfeat"] = ("%d figure(s): %d plotted bar(s) + %d derived scalar(s) "
                           "(baseline, n_failed, n_heads_at_or_below_baseline) joined to "
                           "figbench_*.json" % (len(idx.get("figures", [])), n, n_scalar))
    return n + n_scalar, bad


def _pool_path(task, rep, origin):
    """Reproduce meta_top10's own `sources` templates so the pool can be re-enumerated."""
    if origin == "classical":
        return "research_loop/experiments/exp_020_model_benchmark/bench_%s_%s.json" % (task, rep)
    return "00_eda/figbench_%s.json" % rep


def check4_join_meta():
    """JOINED tier, leaderboard. Values join to source AND the top-10 is not cherry-picked.

    The value join alone would not catch the interesting lie: a top-10 whose every entry is
    faithfully copied but which omits a higher-scoring method. So the pool named in
    `representations` is re-enumerated from the same artifacts and nothing outside the table may
    score strictly above rank 10. Ties are fine -- the artifact's declared tie-break is n_features
    ASC, which this check deliberately does not re-implement (a second copy of a tie-break rule is
    a thing that drifts); it only forbids a strict outscore, which no tie-break can excuse.

    EVERY PUBLISHED ENTRY IS JOINED, not only the ten on each figure. This tier used to walk
    `top10` alone -- 40 of the 1400 entries in the four `ranked` lists -- while the gate's ledger
    called the artifact "joined to their sources above". Rewriting rank 39 to 0.9999 was therefore
    invisible. `ranked` is the published table (make_claim_tables.py and the paper's rank quotes
    read it), so it is all joined; the measured cost of the extra 1360 is ~2 ms, because a join is
    a dict lookup and not a re-fit. `top10` is additionally required to be the literal head of
    `ranked`, which is the cheapest way to keep the figure and the table from drifting apart.
    """
    rel = "00_eda/meta_top10.json"
    bad, missing = [], set()
    if not os.path.exists(os.path.join(REPO, rel)):
        COVERAGE["meta"] = "artifact not present on this checkout -- nothing joined"
        return 0, []
    pair = _art_or_none(rel, bad, "meta_top10", missing)
    if pair is None:
        COVERAGE["meta"] = "artifact unreadable -- nothing joined"
        return 0, bad
    meta = pair[0]
    pools = {}          # task -> {(rep, head): score} for the case metric, rebuilt per case below
    for rep in meta.get("representations", []):
        p = _pool_path(rep["task"], rep["representation"], rep["origin"])
        src_pair = _art_or_none(p, bad, "pool member %s/%s" % (rep["task"],
                                                               rep["representation"]), missing)
        if src_pair is None:
            continue
        src = src_pair[0]
        if not _eq(src.get("n_features"), rep.get("n_features"), 6):
            bad.append("%s: n_features %s vs source %s" % (rep["representation"],
                                                           rep.get("n_features"),
                                                           src.get("n_features")))
        pools.setdefault(rep["task"], []).append((rep["representation"], p))

    n_published = n_joined = 0
    for ck, case in meta.get("cases", {}).items():
        key = case["metric"]
        # the published table is `ranked`; `top10` is its head and is checked to be exactly that.
        published = list(case.get("ranked") or case.get("top10") or [])
        n_published += len(published)
        prev, rank_bad = None, False
        for i, e in enumerate(published, 1):
            # `n` counts entries that ACTUALLY joined, not entries attempted: reporting an
            # attempted count would let a run with every source deleted still print a large
            # "cells joined" number, which is the overstatement this tier keeps relapsing into.
            src_pair = _art_or_none(e.get("artifact"), bad,
                                    "%s rank%s %s" % (ck, e.get("rank"), e.get("method")), missing)
            if src_pair is None:
                continue
            src, rows = src_pair
            r = rows.get(e["head"])
            if r is None:
                bad.append("%s rank%s: head %s not in %s" % (ck, e["rank"], e["head"],
                                                             e["artifact"]))
                continue
            n_joined += 1
            if not _eq(r.get(key), e.get("score")):
                bad.append("%s rank%s %s: %s tabled %s, source %s" % (ck, e["rank"], e["method"],
                                                                      key, e.get("score"),
                                                                      r.get(key)))
            if not _eq(r.get(key + "_std"), e.get("std")):
                bad.append("%s rank%s %s: std tabled %s, source %s" % (ck, e["rank"], e["method"],
                                                                       e.get("std"),
                                                                       r.get(key + "_std")))
            if not _eq(src.get("n_features"), e.get("n_features"), 6):
                bad.append("%s rank%s %s: n_features %s vs source %s"
                           % (ck, e["rank"], e["method"], e.get("n_features"),
                              src.get("n_features")))
            # the rank column is itself a published number: it must count 1..N, and the scores it
            # orders must not improve as the rank worsens. One finding per case, not per row.
            if not rank_bad and e.get("rank") != i:
                bad.append("%s: rank column is not 1..%d (position %d carries rank %s)"
                           % (ck, len(published), i, e.get("rank")))
                rank_bad = True
            s = e.get("score")
            if s is not None and prev is not None and float(s) > float(prev) + 1e-9 and not rank_bad:
                bad.append("%s: `ranked` is not sorted -- rank%s %s scores above the entry before it"
                           % (ck, e.get("rank"), e.get("method")))
                rank_bad = True
            if s is not None:
                prev = s
        if case.get("ranked") and case.get("top10"):
            head = case["ranked"][:len(case["top10"])]
            if head != case["top10"]:
                bad.append("%s: top10 is not the first %d entries of `ranked` -- the figure and "
                           "the table disagree" % (ck, len(case["top10"])))
        # --- completeness of the pool this table claims to rank
        scored, failed = {}, 0
        for rep_name, p in pools.get(case["task"], []):
            src_pair = _art_or_none(p, bad, "%s pool %s" % (ck, rep_name), missing)
            if src_pair is None:
                continue
            rows = src_pair[1]
            for m, r in rows.items():
                if r.get("failed") or r.get(key) is None:
                    failed += 1
                else:
                    scored[(rep_name, m)] = float(r[key])
        if case.get("n_methods_ranked") != len(scored):
            bad.append("%s: n_methods_ranked %s but pool has %d scored methods"
                       % (ck, case.get("n_methods_ranked"), len(scored)))
        if case.get("n_excluded_failed") is not None and case["n_excluded_failed"] != failed:
            bad.append("%s: n_excluded_failed %s but pool has %d"
                       % (ck, case["n_excluded_failed"], failed))
        top = {(e["representation"], e["head"]) for e in case.get("top10", [])}
        if case.get("top10"):
            floor = min(e["score"] for e in case["top10"])
            over = sorted(((s, k) for k, s in scored.items() if k not in top and s > floor + 1e-9),
                          reverse=True)
            if over:
                bad.append("%s: %d method(s) outscore rank10 (%.4f) yet are absent, worst %s=%.4f"
                           % (ck, len(over), floor, over[0][1], over[0][0]))
    COVERAGE["meta"] = ("%d of %d published `ranked` entries value-joined (score, std, n_features) "
                        "across %d case(s); rank column and sort order checked; top-10 checked to "
                        "be the head of `ranked`; pool re-enumerated for cherry-picking"
                        % (n_joined, n_published, len(meta.get("cases", {}))))
    return n_joined, bad


def check4_rerun(banks):
    """RE-RUN tier. Execute the producer's own --check and parse its reproduction line.

    The exit status is checked AND the summary line is parsed: relying on the status alone would
    make this gate hostage to the producer remembering to set it, which is the class of bug being
    fixed here. `n_cells == 0` counts as a failure -- a check that compared nothing is not a pass.
    """
    prod = "research_loop/make_figbench.py"
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    cmd = [sys.executable, prod] + list(banks) + VERIFY_MODE[prod]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env)
    m = re.search(r"REPRODUCTION: (\d+)/(\d+) cells match", r.stdout)
    if not m:
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or ["no output"]
        return 0, 0, ["%s --check produced no reproduction line: %s" % (prod, tail[0][:120])]
    good, tot = int(m.group(1)), int(m.group(2))
    bad = []
    if tot == 0:
        bad.append("%s --check compared 0 cells" % prod)
    if good != tot:
        bad += [l.strip() for l in r.stdout.splitlines() if "MISMATCH" in l][:5]
        bad.append("%s --check: %d/%d cells reproduce" % (prod, good, tot))
    elif r.returncode != 0:
        bad.append("%s --check exited %d despite a clean diff" % (prod, r.returncode))
    return good, tot, bad


def _guarded(label, fn, *args):
    """Run one tier so that an unexpected exception becomes a FINDING, never an abort.

    The gate's job is to report; a tier that raises makes `main()` exit before points 5-8 run, so
    a single missing file could take out the second half of the gate and leave the operator with a
    traceback that reads like tooling noise. That happened: an uncaught FileNotFoundError from
    `_art`. Anything unexpected is reported as a failure of the tier, which is the safe direction.
    """
    try:
        return fn(*args)
    except Exception as exc:                                    # noqa: BLE001 - deliberate
        return 0, ["%s tier raised %s: %s -- treated as a FAILURE, not a pass"
                   % (label, type(exc).__name__, str(exc)[:120])]


def point4(deep=False, bank=None):
    """Run the three tiers and print an explicit ledger of what was verified, and how."""
    COVERAGE.clear()
    try:
        from research_loop.make_figbench import BANKS as FIGBENCH_BANKS
    except Exception as exc:
        # A deleted or broken producer is the headline scenario this repair exists for, so it must
        # come out as a FAILED gate point, not as a traceback that could be read as tooling noise.
        return check("4. every number regenerable from committed code", False,
                     "cannot import the figbench producer: %s" % str(exc)[:100])
    tracked, committed = git_state()
    if not tracked:
        # `git ls-files` returning nothing means the query failed or this is not a checkout. Either
        # way the tracking tier below would vacuously pass, which is the bug being fixed.
        return check("4. every number regenerable from committed code", False,
                     "`git ls-files` returned no paths -- cannot establish tracking")
    n_art, bad_track = _guarded("tracking", check4_tracking, tracked, committed)
    n_lf, bad_lf = _guarded("llmfeat join", check4_join_llmfeat)
    n_mt, bad_mt = _guarded("meta join", check4_join_meta)
    banks = list(FIGBENCH_BANKS) if deep else [bank or CHECK_BANK]
    rr = _guarded("re-run", check4_rerun, banks)
    n_good, n_cells, bad_run = rr if len(rr) == 3 else (0, 0, rr[1])

    bad = bad_track + bad_lf + bad_mt + bad_run
    detail = ("%d artifact(s) tracked+on-disk; %d derived cell(s) join to source; %d/%d cell(s) "
              "re-run from %s" % (n_art, n_lf + n_mt, n_good, n_cells, ", ".join(banks)))
    ok = check("4. every number regenerable from committed code", not bad, detail)
    for b in bad[:8]:
        print("        - %s" % b)
    if len(bad) > 8:
        print("        - ... and %d more" % (len(bad) - 8))

    # ---- the ledger. Both halves are MEASURED COUNTS. The previous version said meta_top10.json
    # was "joined to their sources above" while joining 40 of its 1400 published entries; an
    # adjective is exactly how a gate ends up overstating itself, which is what it exists to stop.
    print("        VERIFIED BY VALUE-JOIN this run (pure JSON, no producer executed):")
    for k in ("meta", "llmfeat"):
        if COVERAGE.get(k):
            print("          - %s: %s" % ({"meta": "meta_top10.json",
                                           "llmfeat": "llmfeat_figures_index.json"}[k],
                                          COVERAGE[k]))
    staged = COVERAGE.get("staged_not_committed") or []
    if staged:
        print("        STAGED BUT NOT COMMITTED (in `git ls-files`, absent from `git ls-tree HEAD`;"
              " reported, not failed):")
        print("          - %d path(s), e.g. %s" % (len(staged), ", ".join(staged[:2])))
        print("            this point's claim is 'regenerable from COMMITTED code' -- until these "
              "are committed a fresh clone does not have them")
    skipped = COVERAGE.get("patterns_matching_nothing") or []
    not_run = [k for k in FIGBENCH_BANKS if k not in banks]
    print("        NOT VERIFIED by this run (tracked + joined only, no producer re-executed):")
    if not_run:
        print("          - %d/%d figbench bank(s): %s%s"
              % (len(not_run), len(FIGBENCH_BANKS), ", ".join(sorted(not_run)[:3]),
                 " ..." if len(not_run) > 3 else ""))
        print("            re-run them with --deep (~10-15 min) or --bank KEY")
    n_bench = len(glob.glob(os.path.join(
        REPO, "research_loop/experiments/exp_020_model_benchmark/bench_*.json")))
    print("          - %d exp_020 bench_*.json: producer has no --check mode, so their VALUES are "
          "asserted, not verified" % n_bench)
    print("          - the PNGs themselves: only their PRESENCE and the index's numbers are "
          "checked; no pixel was compared and no figure producer was re-executed")
    if skipped:
        print("          - %d PRODUCERS pattern(s) matched nothing on disk or in git, so nothing "
              "was examined for them: %s" % (len(skipped), ", ".join(skipped[:2])))
    return ok


def main(deep=False, bank=None):
    print("=== FINAL GATE (TODO_CLAIMS_PROGRAM.md) ===\n")

    # 1 -- test suite
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=REPO,
                       capture_output=True, text=True)
    line = [l for l in r.stdout.strip().splitlines() if "passed" in l]
    check("1. pytest green", r.returncode == 0, line[-1] if line else "no summary line")

    # 2 -- numeric canary
    try:
        from tomato_fl.domain import TomatoSpectraDomain
        from tomato_fl.evaluation import fedavg_logistic_cold_transfer
        c = fedavg_logistic_cold_transfer(TomatoSpectraDomain())
        check("2. 0.738 canary", c["MEAN"] == 0.738, "MEAN=%s" % c["MEAN"])
    except Exception as exc:
        check("2. 0.738 canary", False, str(exc)[:80])

    # 3 -- every LLM number has a non-null parse_rate AND >= MIN_SEEDS
    #     Seeds are counted per (experiment, model, variant) group, since each artifact is one seed.
    groups, bad_parse = {}, []
    for g in LLM_GLOBS:
        for p in glob.glob(os.path.join(EDA, g)):
            # Deliberately retained non-canonical artifacts: the pre-P0.2 run, the run that lost
            # to a cleaner one, and the degraded re-run recovered from git. They are kept for
            # comparison and must not be counted as cells -- the substring guard also stops them
            # forming phantom groups, since the `_s\d+` strip below does not match their names.
            if any(t in p for t in (".PRE-GUARD.", ".DEGRADED-", ".LOWER-PARSE-RATE.")):
                continue
            d = json.load(open(p))
            pr = d.get("parse_rate")
            base = re.sub(r"_s\d+\.json$", "", os.path.basename(p))
            key = (base, d.get("bank", ""))
            groups.setdefault(key, []).append((os.path.basename(p), pr))
            if pr is None:
                bad_parse.append(os.path.basename(p))
    under = {k: v for k, v in groups.items()
             if len([1 for _, pr in v if pr is not None and pr >= 0.95]) < MIN_SEEDS}
    ok3 = not under and not bad_parse
    check("3. every LLM number: non-null parse_rate AND >=%d clean seeds" % MIN_SEEDS, ok3,
          "%d group(s) under the bar" % len(under) if under else "")
    for k, v in sorted(under.items()):
        clean = len([1 for _, pr in v if pr is not None and pr >= 0.95])
        print("        - %-46s %d clean of %d" % (k[0] + (" [%s]" % k[1] if k[1] else ""),
                                                  clean, len(v)))
    for b in bad_parse:
        print("        - %s has NULL parse_rate" % b)

    # 4 -- regenerability: tracked (necessary) + derived values join to source + producer re-run
    point4(deep=deep, bank=bank)

    # 5 -- R-number + Run Log row for each new experiment, mirrored in docs/09
    log = open(os.path.join(EDA, "RESULTS_LOG.md")).read()
    d09 = open(os.path.join(REPO, "docs", "09_FINDINGS_AND_DECISIONS.md")).read()
    rows = sorted({int(m) for m in re.findall(r"^\| R(9[3-9]|1\d\d) \|", log, re.M)})
    absent = [n for n in rows if not re.search(r"^\| R%d \|" % n, d09, re.M)]
    check("5. R-number + Run Log row, mirrored in docs/09", not absent,
          "R93-R%d logged; missing from docs/09: %s" % (rows[-1] if rows else 0, absent or "none"))

    # 6/7 -- no unconditional strong claim survives anywhere
    pat = re.compile(r"(LLMs? (are|is) (a )?(good|bad|strong|poor) (feature )?(generator|classifier))",
                     re.I)
    offenders = []
    for root, _, files in os.walk(REPO):
        if any(s in root for s in (".git", ".venv", "_prefix_backup", "node_modules")):
            continue
        for f in files:
            if not f.endswith((".md", ".tex")):
                continue
            fp = os.path.join(root, f)
            for i, line in enumerate(open(fp, errors="ignore"), 1):
                if pat.search(line) and not re.search(
                        r"retract|refut|not supported|~~|overstat|downgrad|RETRACTED|R100|"
                        r"NOT supported|claimed|former", line, re.I):
                    offenders.append("%s:%d" % (os.path.relpath(fp, REPO), i))
    check("6/7. no unconditional 'LLMs are <good|bad> ...' survives", not offenders,
          "; ".join(offenders[:3]) if offenders else "")

    # 8 -- 5-page budget
    figs = glob.glob(os.path.join(REPO, "figures", "*.png"))
    check("8. Claim-B figure present (5-page budget)",
          any("b2_pareto" in f for f in figs), "%d figure(s) in figures/" % len(figs))

    n_pass = sum(1 for _, ok, _ in results if ok)
    print("\n  %d/%d gate points PASS" % (n_pass, len(results)))
    if n_pass < len(results):
        print("  Gate is NOT closed. The failing points above are the remaining work.")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    argv = sys.argv[1:]
    _bank = argv[argv.index("--bank") + 1] if "--bank" in argv else None
    sys.exit(main(deep="--deep" in argv, bank=_bank))
