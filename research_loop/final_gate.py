"""The 8-point final gate from TODO_CLAIMS_PROGRAM.md, as a runnable check. 0-API.

Gate status was previously something the author asserted in prose. That is exactly the failure mode
this whole program was built to remove, so it is a script: run it, get a per-point PASS/FAIL, and
re-run it after any additional seeds land.

Point 3 is the one that currently fails, and it fails LOUDLY on purpose -- it enumerates every LLM
artifact below the >=5-seed bar rather than summarising. Those numbers are honest and their limits
are recorded in their Run Log rows; they are simply not paper-ready by the program's own standard.

Run:  PYTHONPATH=. .venv/bin/python research_loop/final_gate.py
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDA = os.path.join(REPO, "00_eda")

#: artifact glob -> the committed script that regenerates it
PRODUCERS = {
    "b3_matched_k_*.json": "research_loop/run_b3_matched_k.py",
    "b3_paired_stats.json": "research_loop/analyze_b3_paired.py",
    "b2_pareto.json": "research_loop/make_b2_pareto.py",
    "b6_interpretability.json": "research_loop/make_b6_interpretability.py",
    "b7_grr_*.json": "scripts/run_feature_source_ab.py",
    "b8_blinding_recovered.json": "research_loop/recover_b8_blinding.py",
    "milk_discovery_sdaap.json": "scripts/run_milk_discovery.py",
    "a3_infed_icl_*.json": "research_loop/run_a3_infed_icl.py",
    "a5_bank_reconcile_*.json": "research_loop/run_a5_bank_reconcile.py",
    "a6_ladder_*.json": "research_loop/run_a6_model_ladder.py",
}

#: LLM-number artifacts subject to point 3 -> how seeds are counted
LLM_GLOBS = ["a3_infed_icl_*.json", "a5_bank_reconcile_*.json", "a6_ladder_*.json"]

MIN_SEEDS = 5
results = []


def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  -- " + detail) if detail else ""))
    return ok


def main():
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

    # 4 -- regenerability: artifact committed AND producer committed
    tracked = set(subprocess.run(["git", "ls-files"], cwd=REPO,
                                 capture_output=True, text=True).stdout.split())
    missing = []
    for pattern, prod in PRODUCERS.items():
        hits = glob.glob(os.path.join(EDA, pattern))
        if not hits:
            continue
        if prod not in tracked:
            missing.append("producer %s untracked" % prod)
        for h in hits:
            rel = os.path.relpath(h, REPO)
            if rel not in tracked:
                missing.append("artifact %s untracked" % rel)
    check("4. every number regenerable from committed code", not missing,
          "; ".join(missing[:3]) if missing else "")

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
    sys.exit(main())
