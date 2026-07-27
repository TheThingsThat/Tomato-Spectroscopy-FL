# Claims Program — execution state

Append one line per task: `<TASK-ID> | DONE|BLOCKED|PARTIAL | <commit sha> | <result or blocker>`.
Read this first each loop iteration to find the next unstarted task.
Program spec: [`TODO_CLAIMS_PROGRAM.md`](../TODO_CLAIMS_PROGRAM.md).

## Baseline verified at program start (2026-07-27)

- `pytest` → **392 passed, 1 skipped**
- 0.738 canary → Tray1 0.292 / Tray3 0.919 / Tray4 0.912 / Tray5 0.828 / **MEAN 0.738** ✓
- HEAD at start: `0bef30b`

## Log

P0.1 | DONE | d76f241 | 5 fwd-slash Windows paths fixed; load_task('milk')=(1224,256) OK, tomato (469,300) unchanged; suite 392/1
P0.2 | DONE | b6bec12 | ICL parser fixed: Q required + line-anchored, n now drops out-of-range, arrow form recovered; parse_rate/n_fallback/n_api_errors/folds added to output; +14 tests, suite 406/1
P0.3 | DONE | d370a01 | feature_banks.py: named+hashed banks (tomato_union 476, tomato_persisted 40, milk_bank 89). FINDING: gated-90 + milk-87 are UNRECOVERABLE (exp_005 persisted 40/90; no 'evaluated' ledger records) -> constrains A5. exp_006 gained --bank/--nseeds/--force + downgrade guard. +11 tests, suite 417/1
P0.4 | DONE | cf6bae6 | run_io.py (atomic_write/run_tag/resolve_out/guard_overwrite) adopted at 4 collision sites; seed+variant now in tags and in artifacts; semantic_blinding no longer deletes ledgers; 22 artifacts + 9 ledgers backed up to 00_eda/_prefix_backup/; +14 tests, suite 431/1
B1 | PARTIAL | 2b5a049 | 5 new reps (snv/sg1/sg2/contrem/pairwise_brute) + 4 never-run existing (known/wavelet/smooth/gsmooth); row-independence mechanically tested for all 12; MSC/PCA held out for fold-local path (B1b). +45 tests, suite 476/1. PANEL RUN IN FLIGHT -> 00_eda/b1_panel.log
C1 | DONE | 82e711f | GRR discovery claim retracted in all 7 sites incl. R26's own Run Log row + its detail section (append-only: original preserved, retraction appended). No unqualified claim remains.
A1+A2 | DONE (code) | 78a24d3 | LLM row now multiseeded via exp_006 (was always seed 0 despite advertising 5); paired_head scored on IDENTICAL rows + McNemar; is_reasoning_model replaces the 'oss' substring budget heuristic (A6 prereq). Verified offline: LLM 0.3125 vs same-rows head 0.9062, p=6.6e-05. +6 tests, suite 482/1. LIVE RE-RUN still pending (needs API).
C4+C5 | DONE | c2ef0b8 | docs/09 master table extended R69-R92 (+24 rows); LIVE/STALE ledger +5 rows incl. the GRR refutation and Claim-B-strong-form (both previously absent). 4 phantom file citations annotated as deleted across docs/00,09,10.
B1-fix | DONE | cdafb55 | FINDING: exp_020 aborted a whole rep when one model couldn't fit (QDA p>>n); 6 reps were stuck at 7/23 models with artifacts that looked complete. Now recorded as failed:true + n_failed, rep continues. atomic_write adopted. Panel relaunched.
B3 | PARTIAL | cd1c51a | matched-k control built: 10 reps x k{5,10,20,40,80} x 5 seeds, per-fold TRAIN-ONLY selection, adversarial leakage test (scramble held-out rows -> ranking must not move). Cache keyed per fold. +6 tests, suite 488/1. FULL RUN pending.
B2 | PARTIAL | f14afce | pareto analysis+figure script built (reads committed artifacts, excludes failed models from per-rep max). B3 tomato DONE: bspline@k10 0.862 dominates all reps at all k; llm 0.714 > brute 0.658 > raw 0.494 at k=10, but llm plateaus ~0.72-0.73. FINDING: cold_acc_std is exactly 0 everywhere -- cold-LOTO folds+head are deterministic, so '5 seeds' on cold = 1 replicate; replication unit is the tray (n=4).
B3 | DONE | ca7c632 | R93 logged. MILK matched k=10: bspline 0.7010 > llm 0.6903 -> the 13/23 win was DIMENSIONALITY (89 vs 10 feats). LLM leads at no matched budget; needs k=40 to match bspline@10. TOMATO: bspline@10 0.8622 dominates all. LLM does beat brute-force+raw at matched k. Ledger row added vs the 13/23 claim.
C2 | DONE | 75ee7c9 | 4 research_loop markdown sites + 2 paper/OUTLINE claims brought down to the .tex position, backed by R93. Noted LEADERBOARD was already self-contradicted by FINAL_SUMMARY (SNV:bspline+smooth PLS-DA 0.79 > 0.769).
B7 | DONE | 5bb5473 | R94 logged. GRR ablation: ex-Tray1 cold 0.8543->0.8566 (BETTER without), in-sample +0.0007 => no accuracy attributable. cold(4) delta is entirely Tray1 (sub-chance, not meaningful). --drop added to run_feature_source_ab. Fixed a provenance bug where the artifact listed a dropped feature.
B6 | DONE | f39e719 | R95 logged. HEADLINE: novelty<->usefulness ANTI-correlated (promoted novels 0.329-0.674; best-in-set 0.847 is a 'family' rediscovery; PRI 0.820). Reframes the Claim-B null into a positive finding. Interpretability measured: 4/4 grounded, complexity 3-7, band citation 11/18 zero-nonsensical. R42-vs-R48 capability split recorded.
C3 | DONE | 4f23491 | R96 logged: research_loop (43 exps) registered with crosswalk + R6 ID-collision warning + track-wide reliability caveats (pre-P0.2 parser, unseeded LLM row, truncated exp_020). paper/BUILD.md calls it the ONLY numeric source while CLAUDE.md points at RESULTS_LOG - defect recorded.
B5 | PARTIAL | c34a10d | R97 logged. 0-API half done: R74 re-run 5 seeds all preserved -> hybrid-known +0.0030±0.0044 (no lift); novel_only worst AND most variable (SD 0.0339). REFINED R93: seeds pointless for fixed-rep cold-LOTO, ESSENTIAL for stochastic discovery. LIVE half (R77,R79-R83) still seed-0, needs API.
A4 | DONE | 3731095 | R47+R49 annotated UNREPRODUCIBLE (LUMIR-repro absent, unlicensed; prose-only, seeds unstated) + docs/09 ledger row. Consequence recorded: every reproducible LLM-classifier number is cold-LOTO only -> Claim A's 'at either protocol' needs A3.
A3 | PARTIAL | 04af80b | CRITICAL FINDING: max_tokens=6000 truncated gpt-oss-120b mid-reasoning -> EMPTY content -> all rows p=0.5 -> acc~0.80/AUC~0.50 on milk = EXACTLY the published 0.7578/0.5291. Claim A's numbers measured a truncation artifact. Measured requirement 13551 tok; REASONING_MAX_TOKENS now 20000. Re-probe: parse_rate 1.0, LLM acc 0.750 vs head 0.781 (delta -0.031), majority 0.594. Model emits hard 0/1 not probabilities -> AUC degenerate by construction. Full tomato run in flight.
A3-tomato | DONE | f890688 | in-fed LLM acc 0.7801 vs majority 0.5390 (+0.241) vs paired head 0.8440 (delta -0.064); parse_rate 1.000, 9 calls. NOT a collapse. AUC gap larger but model emits hard 0/1 -> ranking coarse by construction. Discovery arc verified UNAFFECTED by truncation (98-100% authored) -> R93/R95/R97 stand. Milk run in flight.
A6-prereq | DONE | fa6f60e | tomato_fl/llm_budget.py centralizes the reasoning predicate + measured budget; all 6 remaining 'oss'-substring call sites migrated. Without this the A6 ladder would have produced all-0.5 artifacts for nemotron (reasoning model, no 'oss' in id) and read them as model failure.
A3 | DONE (tomato) | f5e2b7f | R98 logged: truncation bug identified + corrected tomato in-fed (0.7801 vs head 0.8440, parse_rate 1.0). docs/09 ledger marks ALL published Claim-A numbers INVALID. Milk cell still running.
B1-panel | IN PROGRESS | - | tomato COMPLETE (12 reps): bspline@10feat 0.8887 BEST > gsmooth 0.8666 > raw 0.8533 > snv 0.8415 > sg1 0.8204 > pairwise_brute@1890 0.7996 > dsl_bank 0.7564 > known 0.7354. Milk cells pending.
A3 | DONE | 38c814f | R99 logged. MILK clean (parse_rate 1.000): LLM AUC 0.6730 vs head 0.6708 = TIE at the mastitis ceiling; head's acc 0.812 is the 0.7984 majority baseline (R67 defect #3 in reverse). Published 0.5291 was the truncation artifact. Combined with R98 tomato: 'LLMs are bad classifiers' NOT supported by either corrected cell.
