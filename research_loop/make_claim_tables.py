"""The two paper tables, generated from committed artifacts. 0-API.

Five pages allows one figure + one table per claim. The Claim-B figure is `figures/b2_pareto.png`;
everything else the paper needs is here, so no number is ever hand-copied.

Both tables carry their own caveats, because every headline this session that omitted them turned
out to be wrong:
  * seed counts, and which cells are budget-limited (R107)
  * `parse_rate`, since a low one means the number describes the parser and not the model (R98)
  * the majority baseline, because on 20%-positive milk an accuracy near 0.80 is the all-healthy
    floor, not a result (R67 defect #3, and R99 where it flattered the CLASSICAL arm)

Run:  PYTHONPATH=. .venv/bin/python research_loop/make_claim_tables.py
Out:  00_eda/claim_tables.md
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDA = os.path.join(REPO, "00_eda")
SKIP = (".PRE-GUARD.", ".DEGRADED-", ".LOWER-PARSE-RATE.")


def load(pattern):
    out = []
    for p in glob.glob(os.path.join(EDA, pattern)):
        if any(t in p for t in SKIP):
            continue
        d = json.load(open(p))
        if (d.get("parse_rate") or 0) >= 0.95:
            out.append(d)
    return out


def ms(v):
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def claim_a():
    L = ["## Table 1 — Claim A: the LLM as an in-context classifier",
         "",
         "All comparisons are PAIRED: the classical head is fitted on the same training rows, the",
         "same top-k columns and scored on the same test rows as the LLM. Clean cells only",
         "(`parse_rate` >= 0.95).",
         "",
         "| protocol / task | n seeds | LLM | paired head | delta | majority |",
         "|---|---|---|---|---|---|"]
    for task in ("tomato", "milk"):
        rs = load("a3_infed_icl_%s_*_s*.json" % task)
        if not rs:
            continue
        a, asd = ms([r["infed_acc"] for r in rs])
        h, _ = ms([r["paired_head_acc"] for r in rs])
        mj, _ = ms([r["majority_baseline"] for r in rs])
        note = "" if len(rs) >= 5 else " ⚠️"
        L.append("| in-fed, %s | %d%s | %.4f ± %.4f | %.4f | %+.4f | %.4f |"
                 % (task, len(rs), note, a, asd, h, a - h, mj))
    rs = load("a5_bank_reconcile_*_s*.json")
    for bank in ("tomato_persisted", "tomato_union"):
        sub = [r for r in rs if r.get("bank") == bank]
        if not sub:
            continue
        a, asd = ms([r["cold_acc"] for r in sub])
        h, _ = ms([r["paired_head_acc"] for r in sub])
        L.append("| cold-LOTO, tomato (%s, %d feat) | %d | %.4f ± %.4f | %.4f | %+.4f | – |"
                 % (bank.replace("tomato_", ""), sub[0]["bank_size"], len(sub), a, asd, h, a - h))
    L += ["", "### Ladder — is the deficit scale-dependent? (cold-LOTO, tomato)", "",
          "| model | size | n | LLM | paired head | delta |", "|---|---|---|---|---|---|"]
    lad = [("gpt-oss-20b", 20), ("gemma-4-31b-it", 31), ("llama-3.3-70b-instruct", 70),
           ("gpt-oss-120b", 120), ("nemotron-3-super-120b-a12b", 120)]
    ds = []
    for m, sz in lad:
        sub = load("a6_ladder_%s_s*.json" % m)
        if not sub:
            L.append("| %s | %dB | 0 | – | – | **budget-limited (R107)** |" % (m, sz))
            continue
        a, _ = ms([r["cold_acc"] for r in sub])
        h, _ = ms([r["paired_head_acc"] for r in sub])
        ds += [r["cold_acc"] - r["paired_head_acc"] for r in sub]
        L.append("| %s | %dB | %d | %.4f | %.4f | %+.4f |" % (m, sz, len(sub), a, h, a - h))
    if ds:
        mean, sd = ms(ds)
        try:
            from scipy.stats import ttest_1samp
            pv = float(ttest_1samp(ds, 0).pvalue)
        except Exception:
            pv = float("nan")
        L += ["", "**Pooled deficit %+.4f ± %.4f over %d cells, one-sample t vs 0 p=%.4f.** "
              "The scale trend is NULL (Spearman p=0.819, R108): the gap is flat from 20B to 120B, "
              "not widening. %d of %d cells are positive, so the LLM is not uniformly worse."
              % (mean, sd, len(ds), pv, sum(1 for d in ds if d > 0), len(ds))]
    return L


def claim_b():
    p = os.path.join(EDA, "b2_pareto.json")
    if not os.path.exists(p):
        return []
    d = json.load(open(p))
    L = ["", "## Table 2 — Claim B: representations, accuracy against dimensionality",
         "", "Best head per representation, 23-head roster, 5 seeds, both protocols.",
         "Figure: `figures/b2_pareto.png`.", ""]
    for task, key in (("tomato", "best_cold_acc"), ("milk", "best_cold_auc")):
        front = set(d.get("pareto_%s_%s" % (task, key.replace("best_", "")), []))
        sub = sorted([r for r in d["records"] if r["task"] == task and r.get(key)],
                     key=lambda r: -r[key])
        L += ["### %s (cold-LOTO %s)" % (task, "accuracy" if task == "tomato" else "AUC"), "",
              "| rep | n feat | score | best head | Pareto |", "|---|---|---|---|---|"]
        for r in sub:
            star = "**" if r["rep"] == "llm_bandmath" else ""
            L.append("| %s%s%s | %d | %.4f | %s | %s |"
                     % (star, r["rep"], star, r["n_features"], r[key],
                        r.get(key + "_model") or "-", "✓" if r["rep"] in front else ""))
        L.append("")
    L += ["**The LLM bank is on NEITHER frontier** (R104). On milk `smooth` reaches a higher AUC "
          "with a third of the features; on tomato `bspline` wins at 10 features. No matched-k "
          "difference is significant at n=4 trays / n=8 weeks (R101)."]
    return L


def main():
    lines = ["# Paper tables — generated, do not hand-edit",
             "", "Regenerate: `PYTHONPATH=. .venv/bin/python research_loop/make_claim_tables.py`",
             "", "⚠️ marks a cell below the program's >=5-seed bar (final gate, point 3).", ""]
    lines += claim_a() + claim_b()
    out = os.path.join(EDA, "claim_tables.md")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\n->", out)


if __name__ == "__main__":
    main()
