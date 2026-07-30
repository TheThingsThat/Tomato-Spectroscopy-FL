# New paper — IEEE MIT URTC 2026

Working directory for the new submission. The previous submission and all its figure scraps are
archived in [`../old_paper/`](../old_paper/) and are **not** a base for this one.

## The claim — LOCKED, do not reword

> On milk NIR mastitis classification, an LLM prompted with domain physics produces a compact bank
> of 89 symbolic band-math features that is statistically indistinguishable from standard
> chemometric preprocessing (SNV, Savitzky–Golay, Gaussian smoothing) under both federated in-fed
> and leave-one-week-out protocols, while significantly outperforming B-splines and a hand-curated
> literature index set. It achieves this at 89 interpretable features against 2460 for brute-force
> pairwise enumeration, with each feature expressible as a 1–6 operation program over named
> absorption bands.

Locked by the author 2026-07-28. The operation count was corrected from 3–7 to **1–6** on
2026-07-29, measured over the 89 committed programs (median 4, mean 3.42, five single-operation
programs). The original 3–7 came from a tomato measurement and never applied to milk. One clause
still needs a decision — see **Open corrections** below.

## Scope — milk only

Tomato and every non-milk run are **out**. Five pages does not hold two datasets, and the claim is
scoped to milk by construction. Do not cite tomato evidence for anything, including
interpretability. (For the record, not for the paper: the claim *inverts* on tomato — `bspline`
wins the whole tomato benchmark at 0.8887 with 10 features against the best LLM bank's 0.8029 with
476.)

Also out: the A6 five-model classifier ladder, LLM-as-classifier work (a3/a5/a6), and the federated
compactness result (refuted — the compact bank is worst-half in 6/6 head×weighting combinations).

## Venue requirements (URTC; 2025 guidelines in `reference/`, confirm against the 2026 CFP)

- ≤ 5 pages including references · 10 pt · two-column · US-letter · single-spaced
- `\documentclass[conference]{IEEEtran}` · named authors, not anonymous
- Abstract ≤ 500 words, and **no math or symbols in the abstract** (flagged CRITICAL in 2025)
- **Third person throughout the body** — no "we"/"our" (URTC 9(d))
- Abbreviations defined at first use · figures Arabic, tables Roman · "et al." only for ≥ 6 authors

House grammar rules are in [`reference/GRAMMAR_REQUIREMENTS.md`](reference/GRAMMAR_REQUIREMENTS.md).
They cover word choice, active voice, sentence length, and punctuation. They apply to all prose.

## Evidence status

Paired contrasts, deterministic heads, computed 2026-07-28:

| contrast | protocol | delta | CI₉₅ | paired-t | wins |
|---|---|---|---|---|---|
| LLM vs `bspline` | cold-LOTO | +0.0471 | [+0.0205, +0.0737] | **0.0041** | 7/8 folds |
| LLM vs `known` | cold-LOTO | +0.0775 | [+0.0325, +0.1226] | **0.0048** | 8/8 folds |
| LLM vs `bspline` | in-fed | +0.0539 | [−0.0025, +0.1102] | 0.0569 | 5/5 seeds |
| LLM vs `known` | in-fed | +0.0868 | [+0.0581, +0.1154] | **0.0011** | 5/5 seeds |

Replication units: cold-LOTO = **8 week folds** (folds fixed, seeds add nothing — never write
"5 seeds" for cold); in-fed = 5 seeds, which redraw the 70/30 split.

## Open corrections — both required before submission

1. **"significantly outperforming B-splines … under both protocols" does not hold in-fed** —
   p = 0.0569, CI crosses zero by 0.0025. It is a power problem, not an absent effect: 5/5 seeds,
   +0.0539, and Wilcoxon at n=5 has a hard floor of p=0.0625 so it *cannot* reach 0.05. Fix by
   running 15–20 in-fed seeds (cheap, 0-API), or scope the significance claim to cold-LOTO.

## Mandatory disclosures — these are controls on the claim, not optional extras

Omitting any of these leaves the paper asserting something its own evidence contradicts. They
compress to one table plus ~3 sentences.

1. A deterministic enumeration of the same grammar **ties in-fed** (0.7491 vs 0.7498) and **beats
   cold** (0.7965 vs 0.7505). The LLM is a cheap route to a compact bank, not necessary for the accuracy.
2. The LLM's band choices are **no better than random** within its own grammar (49.5th pct, p=0.51).
3. **62%** of emitted band slots fall within 15 nm of a band printed in the prompt.
4. n=1 generating model, n=1 published bank. The 12 ledger draws give in-fed sd 0.0110 and the
   committed bank (`e420795d852a8a51`) is the **worst** of the 12 — so the claim under-states.
5. Cow-prior control: **0.8750** in-fed with no spectra. Defense: it needs the lab SCC that NIR
   exists to replace, so it is a diagnostic of subject structure, not a deployable competitor.

"Statistically indistinguishable" needs an **equivalence test (TOST)** with a pre-registered margin,
not the absence of a significant difference. At n=8 the smallest supportable margin is ~±0.05 AUC.

## Where the numbers come from

`00_eda/figbench_gptoss_milk.json` (the bank, 89 features, hash `e420795d852a8a51`, gpt-oss-120b —
the only LLM with any milk artifact) · `research_loop/experiments/exp_020_model_benchmark/bench_milk_*.json`
(12 classical representations) · `00_eda/meta_top10.json` (rankings).

Every inferential statistic in Section V is recomputable from one committed file,
[`artifacts/per_replicate_milk.json`](artifacts/per_replicate_milk.json). It holds the 8 per-fold
cold-transfer AUCs and the 5 per-seed in-fed AUCs for **all 13** representations, with the head
used for each recorded next to them, plus the 24 contrasts derived from them. Produced and
verified by [`scripts/make_per_replicate.py`](scripts/make_per_replicate.py):

    make replicates     # refit and rewrite the artifact (~2 min, 0-API)
    make verify         # refit and check it still reproduces, exits 1 on drift
    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_per_replicate.py   # print + audit only

The default run recomputes every statistic from the file and audits it against what Section V
prints. As of 2026-07-29 that audit reports **0 disagreements** over 45 checks, `make verify`
reports **0 drifted cells** over 26 cells and 168 statistics, and the 6 replicate vectors shared
with `figures/fig1_contrasts.json` are identical.

⚠️ The `bench_*.json` artifacts are **stale** against the current library stack for the 10 stochastic
heads. Every number in the claim uses seed-deterministic heads, which were verified to regenerate
identically — but re-verify before submission. `bspline` and `known` are the two claim-bearing
representations not yet re-verified.
