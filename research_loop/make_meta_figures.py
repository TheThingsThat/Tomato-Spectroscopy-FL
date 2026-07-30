"""META figures — the 10 HIGHEST-SCORING (representation x head) methods, per evaluation case.

Every other figure in this repo answers "how good is representation R?" by collapsing the 23-head
roster to its best head. That hides the question a reviewer actually asks: *do LLM-generated
features show up at the top at all, next to the classical preprocessing pipelines?* So here a
"method" is a (representation x head) PAIR, classical and LLM banks compete in one pool, and we
plot the ten best.

READ THE FIGURE AS A LEADERBOARD, NOT A TEST. The bars are point estimates ranked by score. No
contrast drawn here is fold-paired and none carries a confidence interval, and R101 found no
matched-k difference significant at n = 4 trays / n = 8 weeks. So "rank 1 above rank 2" is
"scored higher", never "is better". Three deliberate presentation choices enforce that reading:

  * the x-axis STARTS AT 0, so bar length is proportional to the score. A truncated axis
    manufactures visual gulfs between near-identical numbers (milk cold-LOTO spans 0.7654-0.7865:
    a 0.021 range that a zoomed axis renders as a landslide). The scores really are this close.
  * a majority-class / chance reference line is drawn per case (see BASELINES in CASES), so the
    reader can see how much of each bar is above chance rather than above an arbitrary window.
  * the subtitle says in words that no difference is established.

Four cases, each with the metric that modality is judged on:

    milk_loto_auc     milk    cold-LOTO (leave-one-week-out)   AUC       key cold_auc
    milk_infed_auc    milk    in-fed (per-client 70/30)        AUC       key infed_auc
    tomato_loto_acc   tomato  cold-LOTO (leave-one-tray-out)   accuracy  key cold_acc
    tomato_infed_acc  tomato  in-fed (per-client 70/30)        accuracy  key infed_acc

PURE ANALYSIS — no model is fit here. Everything is read from artifacts already on disk:

  classical reps : research_loop/experiments/exp_020_model_benchmark/bench_<task>_<rep>.json
                   (the 12 _BASE_SETS representations, 23 heads, 5 seeds)
  LLM banks      : 00_eda/figbench_*.json  (same row shape, same roster, same seeds)

exp_038_llm_model_sweep is DELIBERATELY NOT READ. Its `llm_bandmath` rep is the *same* two banks
already covered by figbench_gptoss_milk (89 feats) and figbench_gptoss_tomato_union (476 feats), so
including it would double-count one bank into the top 10.

    THE EVIDENCE FOR "same bank", re-derived from the artifacts on disk on 2026-07-28. This
    docstring used to justify the exclusion with "spot-checked identical to 3 decimals". That was
    FALSE and is retracted: 19 of 92 milk cells and 26 of 88 tomato cells disagree at 3 dp, the
    worst by 0.0724 (sgd_log infed_auc: 0.5542 in exp_038 vs 0.6266 in figbench). The exclusion
    decision is still right; only its stated evidence was wrong.

    What actually proves it is the DETERMINISTIC heads — the 13 whose cold-LOTO SD is exactly 0.
    Of those, 11/13 on tomato and 10/13 on milk reproduce to the last recorded digit on all four
    metrics. A different feature bank could not do that. The exceptions are informative, not
    contrary:
      * hgb drifts on both tasks (tomato cold_acc 0.6924 vs 0.6766) — for hgb, "SD 0 across the 5
        seeds" is not the same claim as "reproducible across runs";
      * milk svm_rbf and voting_soft differ only in the 4th decimal (<= 2e-4, cold_auc only);
      * tomato qda: exp_038 records cold_acc 0.6994, figbench correctly records `failed: true`
        (LinAlgError — 476 features, class 0 has 157 samples). exp_038's number is the wrong one,
        which is a second reason not to let that artifact into the pool.
    The 10 stochastic heads disagree freely between the two artifacts; that is seed/RNG plumbing,
    not a different bank, and it is why a naive "identical to 3 dp" check was never going to pass.

Colour encodes ORIGIN, which is the whole point of the figure: classical vs LLM-generated, and
within LLM which model generated the features. Only gpt-oss-120b and llama-3.3-70b-instruct ever
generated features (the 5-model A6 ladder was LLM-as-classifier, a different experiment).

Each bar is annotated with the representation's feature count, because dimensionality is a live
issue here (R104): a top-10 slot bought with 1890 pairwise features is not the same result as one
bought with 10 B-spline coefficients.

Rows carrying `failed: true` (e.g. QDA on 1890 features) are excluded, never allowed to rank.

Run:  PYTHONPATH=. .venv/bin/python research_loop/make_meta_figures.py
Out:  figures/meta_top10_<case>.png   x4
      00_eda/meta_top10.json          the full ranked table for all four cases
"""
from __future__ import annotations

import glob
import json
import os

from tomato_fl.run_io import atomic_write

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BENCH = os.path.join(HERE, "experiments", "exp_020_model_benchmark")
EDA = os.path.join(REPO, "00_eda")
FIGDIR = os.path.join(REPO, "figures")

TOP_N = 10

#: case -> everything the ranking and the figure need. Keys:
#:   task, key           which artifacts to read and which metric column
#:   label               human label for the title
#:   baseline            the reference line's y-value (see the provenance comment on each)
#:   baseline_label      how the line is annotated in place on the figure
#:   resampled           True when the 5 seeds resample the EVALUATION SPLIT (in-fed), False when
#:                       the folds are fixed and the seeds only reshuffle head fitting (cold-LOTO)
#:   folds               what the evaluation folds actually are, stated on the axis
#:
#: BASELINES — provenance matters more than the digits, because the fold set is the whole trick:
#:   tomato cold_acc 0.5867 = majority-class accuracy averaged over ONLY the 4 dual-class trays
#:       that cold-LOTO actually scores (Tray1 0.5000, Tray3 0.6036, Tray4 0.6373, Tray5 0.6061).
#:       Tray2 is single-class (counts [37]) and is correctly never scored. Averaging the majority
#:       rate over all 5 trays gives 0.4694 — that is the WRONG fold set; do not use it here.
#:   tomato infed_acc 0.5390 = majority-class accuracy on the same per-client 70/30 in-fed splits
#:       the artifacts score, mirroring research_loop/sweep.py:infed over seeds 0-4.
#:   milk cold_auc / infed_auc 0.5 = AUC chance. AUC's chance level is 0.5 by construction,
#:       independent of class imbalance, so it is the same line under both protocols. (Milk's
#:       majority-class ACCURACY would be 0.7984, but no milk figure plots accuracy — do not
#:       import that number onto an AUC axis.)
CASES = {
    "milk_loto_auc": {
        "task": "milk", "key": "cold_auc",
        "label": "milk — cold-LOTO (leave-one-week-out), AUC",
        "baseline": 0.5, "baseline_label": "chance AUC = 0.500",
        "resampled": False, "folds": "8 fixed week folds", "n_eff": "8 weeks",
    },
    "milk_infed_auc": {
        "task": "milk", "key": "infed_auc",
        "label": "milk — in-fed (per-client 70/30), AUC",
        "baseline": 0.5, "baseline_label": "chance AUC = 0.500",
        "resampled": True, "folds": "per-client 70/30 splits",
    },
    "tomato_loto_acc": {
        "task": "tomato", "key": "cold_acc",
        "label": "tomato — cold-LOTO (leave-one-tray-out), accuracy",
        "baseline": 0.5867, "baseline_label": "majority-class baseline = 0.5867",
        "resampled": False, "n_eff": "4 trays",
        "folds": "4 fixed dual-class tray folds (Tray1/3/4/5; Tray2 is single-class, not scored)",
    },
    "tomato_infed_acc": {
        "task": "tomato", "key": "infed_acc",
        "label": "tomato — in-fed (per-client 70/30), accuracy",
        "baseline": 0.5390, "baseline_label": "majority-class baseline = 0.5390",
        "resampled": True, "folds": "per-client 70/30 splits",
    },
}

#: origin key -> (legend label, colour). ORIGIN — where the features came from — is the ONLY
#: variable colour encodes in this figure, and the legend says so out loud. (make_llmfeat_figures.py
#: uses a red of its own for a different meaning, "best head"; these two palettes are independent
#: and neither file's colours may be read as the other's.)
ORIGINS = {
    "classical":              ("classical representation", "#34495e"),
    "gpt-oss-120b":           ("LLM-generated (gpt-oss-120b)", "#c0392b"),
    "llama-3.3-70b-instruct": ("LLM-generated (llama-3.3-70b-instruct)", "#8e44ad"),
}

#: neutral grey, matching the reference-line convention in make_llmfeat_figures.py. Deliberately
#: NOT one of the ORIGINS colours: this line is an annotation, not a method.
REF_COLOUR = "#7f8c8d"


# ----------------------------------------------------------------------------- collection

def _rows(path):
    d = json.load(open(path))
    return d, d.get("rows", [])


def collect():
    """Every (representation x head) method, from both artifact families.

    Returns a flat list of records; ranking and filtering happen downstream so that the JSON
    table and the figures cannot disagree about what a number is.
    """
    out, problems = [], []

    for path in sorted(glob.glob(os.path.join(BENCH, "bench_*.json"))):
        d, rows = _rows(path)
        rep, task, nfeat = d.get("rep"), d.get("task"), d.get("n_features")
        if not rep or not task:
            problems.append("classical artifact missing rep/task: %s" % os.path.basename(path))
            continue
        if len(rows) != 23:
            problems.append("%s has %d rows, expected the 23-head roster" % (os.path.basename(path), len(rows)))
        for r in rows:
            out.append({"task": task, "rep": rep, "head": r.get("model"),
                        "n_features": nfeat, "origin": "classical", "llm_model": None,
                        "failed": bool(r.get("failed")), "artifact": os.path.relpath(path, REPO),
                        "scores": {k: r.get(k) for k in ("cold_acc", "cold_auc", "infed_acc", "infed_auc")},
                        "stds": {k: r.get(k + "_std") for k in ("cold_acc", "cold_auc", "infed_acc", "infed_auc")}})

    for path in sorted(glob.glob(os.path.join(EDA, "figbench_*.json"))):
        d, rows = _rows(path)
        rep = d.get("bank_key") or os.path.basename(path)[len("figbench_"):-len(".json")]
        task, nfeat = d.get("task"), d.get("n_features")
        llm = d.get("llm_model")
        if llm not in ORIGINS:
            problems.append("%s: unknown generating model %r — not a known feature generator"
                            % (os.path.basename(path), llm))
            continue
        if len(rows) != 23:
            problems.append("%s has %d rows, expected the 23-head roster" % (os.path.basename(path), len(rows)))
        for r in rows:
            out.append({"task": task, "rep": rep, "head": r.get("model"),
                        "n_features": nfeat, "origin": llm, "llm_model": llm,
                        "failed": bool(r.get("failed")), "artifact": os.path.relpath(path, REPO),
                        "scores": {k: r.get(k) for k in ("cold_acc", "cold_auc", "infed_acc", "infed_auc")},
                        "stds": {k: r.get(k + "_std") for k in ("cold_acc", "cold_auc", "infed_acc", "infed_auc")}})

    return out, problems


def rank(records, task, key):
    """All usable methods for one case, best first. Failed heads and missing scores drop out.

    Scores are stored rounded to 4 dp, so exact ties are common AND they land inside the plotted
    top 10 — which is why the tie-break is load-bearing rather than cosmetic. THE RULE: equal
    scores are ordered by feature count ASC, then representation, then head. That makes the
    ordering deterministic across runs *and* breaks toward the cheaper representation, the
    direction this project already argues for (R104). Without it the top 10 shuffles with
    filesystem glob order.

    Live example, re-derived from 00_eda/meta_top10.json at the time of writing (2026-07-28):
    tomato in-fed has a FOUR-way tie at 0.9390 occupying ranks 6-9 — wavelet+calibrated_svm
    (d=298) first on the cheaper bank, then contrem+logistic_l1, sg1+logistic_l2,
    snv+calibrated_svm (all d=300, alphabetical). Treat the count and the ordering as an
    illustration, not a fact to rely on: any upstream change to a head's numbers can grow, shrink
    or reorder the group. Re-derive it from the artifact before quoting it anywhere.
    """
    pool = [r for r in records
            if r["task"] == task and not r["failed"] and r["scores"].get(key) is not None]
    ranked = sorted(pool, key=lambda r: (-r["scores"][key], r["n_features"] or 0,
                                         r["rep"], r["head"] or ""))
    return [{"rank": i + 1,
             # `head` is None only if an artifact row lost its "model" key; render the gap rather
             # than printing the string "None" onto a figure.
             "method": "%s + %s" % (r["rep"], r["head"] or "?"),
             "representation": r["rep"], "head": r["head"],
             "score": r["scores"][key], "std": r["stds"].get(key),
             "n_features": r["n_features"],
             "origin": "classical" if r["origin"] == "classical" else "llm",
             "generating_model": r["llm_model"],
             "colour_key": r["origin"], "artifact": r["artifact"]}
            for i, r in enumerate(ranked)]


# ----------------------------------------------------------------------------- figure

def _axis_caption(case):
    """Two-line x-axis caption that is honest about what the 5 seeds do under THIS protocol.

    The old caption said "(5 seeds; ...)" for every panel, which reads as replication. It is not,
    on cold-LOTO: those folds are FIXED (4 trays / 8 weeks), so a seed only reshuffles head
    fitting. 13 of the 23 heads are fully deterministic and their whisker is exactly zero; the
    other 10 (passive_aggressive, sgd_log, cnn1d_torch, mlp_torch, bagging, rf, extra_trees,
    gradient_boosting, logistic_l1, adaboost) have a real but purely algorithmic spread. Under
    in-fed the 70/30 split IS redrawn per seed, so there the spread does include split variation.
    """
    c = CASES[case]
    metric = "AUC" if c["key"].endswith("auc") else "accuracy"
    protocol = "in-fed" if c["resampled"] else "cold-LOTO"
    head = "%s %s — evaluated on %s.   d = feature count." % (protocol, metric, c["folds"])
    if c["resampled"]:
        whisk = ("whiskers = +/-1 SD over 5 seeds; in-fed redraws the 70/30 split per seed, "
                 "so this spread does include split variation")
    else:
        whisk = ("whiskers = +/-1 SD over 5 seeds of head-fitting randomness ONLY (folds are "
                 "fixed, so this is not a sampling CI: n_effective = %s, not 5 seeds)"
                 % c["n_eff"])
    return head, whisk


def make_figure(case, table, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception as exc:                                    # pragma: no cover - env dependent
        print("  (no figure: %s)" % exc)
        return None

    c = CASES[case]
    top = table[:TOP_N]
    if not top:
        print("  (no figure for %s: empty table)" % case)
        return None

    ypos = list(range(len(top)))[::-1]                          # rank 1 at the top
    colours = [ORIGINS[r["colour_key"]][1] for r in top]
    scores = [r["score"] for r in top]
    errs = [r["std"] or 0.0 for r in top]
    baseline = c["baseline"]

    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.barh(ypos, scores, color=colours, height=0.68, zorder=3)

    # A ZERO SD MUST DRAW NOTHING. Passing the full `errs` vector to barh's xerr= stamps an
    # error-bar CAP at every bar end, including the ones whose SD is exactly 0.0 — a ~13px tick
    # that reads as a whisker. That is not cosmetic: on BOTH cold-LOTO panels all 10 top-10
    # methods have std exactly 0.0 (bspline+svm_linear 0.8887, gptoss_milk+lda 0.7671, ...), so
    # the old code drew 20 whiskers on rows that have no spread at all, contradicting this panel's
    # own caption ("whiskers = +/-1 SD"). The vanishing whisker is the honest signal: that head is
    # deterministic, so re-seeding it changes nothing. Same guard as
    # make_llmfeat_figures.py's `xerr=(e if e > 0 else None)`, batched here because this panel
    # draws its bars in one call.
    #
    # Mid grey: a whisker straddles the bar end, so it must read against BOTH the dark bar (its
    # inner arm) and the white background (its outer arm).
    wx = [(s, y, e) for s, y, e in zip(scores, ypos, errs) if e > 0]
    if wx:
        ax.errorbar([w[0] for w in wx], [w[1] for w in wx], xerr=[w[2] for w in wx],
                    fmt="none", ecolor="#95a5a6", elinewidth=1.0, capsize=2.5, zorder=4)

    # THE AXIS IS 0 -> 1 — non-negotiable, and it is the whole point of this revision. Bar length
    # is now proportional to the score, so near-identical methods LOOK near-identical, which is
    # the actual finding (R101: no matched-k contrast here is significant at n = 4 trays /
    # 8 weeks). The old window started at min(score) - a hair, which turned the 0.021-wide milk
    # cold-LOTO spread into a visual landslide. Rank order and the printed number carry the
    # ordering; length carries the magnitude, truthfully.
    #
    # 1.0 is the natural right edge: both metrics here are bounded by 1, so every panel shares one
    # scale and no space is wasted past the maximum attainable score. (The max() is a guard only —
    # if a score+whisker ever exceeded 1 we would still show it rather than clip it.)
    hi = max(max(s + e for s, e in zip(scores, errs)), baseline)
    right = max(1.0, hi * 1.02)

    # Value labels ride INSIDE the bar, just left of the lower whisker cap. That keeps the axis at
    # 0..1 instead of padding a text gutter onto the right (which would have pushed accuracy panels
    # out to x = 1.25, showing dead space beyond the metric's maximum). Short bars — none today,
    # but the ranking is data-driven — fall back to an outside label in dark ink.
    for y, r, e in zip(ypos, top, errs):
        d = "d=%d" % r["n_features"] if r["n_features"] is not None else "d=?"
        txt = "%.4f  (%s)" % (r["score"], d)
        inside = (r["score"] - e) > 0.30 * right
        if inside:
            ax.text(r["score"] - e - 0.012 * right, y, txt, va="center", ha="right",
                    fontsize=7.6, color="white", zorder=6)
        else:
            ax.text(r["score"] + e + 0.012 * right, y, txt, va="center", ha="left",
                    fontsize=7.6, color="#2c3e50", zorder=6)

    # Majority-class / chance reference, labelled in place (a legend entry would make it look like
    # one more method). Drawn above the bars so it stays visible where it crosses a dark bar.
    ax.axvline(baseline, ls="--", lw=1.3, color=REF_COLOUR, zorder=4)

    ax.set_yticks(ypos)
    ax.set_yticklabels([r["method"] for r in top], fontsize=8)
    ax.set_xlim(0.0, right)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)

    present = [k for k in ORIGINS if any(r["colour_key"] == k for r in top)]
    absent = [k for k in ORIGINS if k != "classical" and k not in present
              and any(r["colour_key"] == k for r in table)]
    handles = [Patch(facecolor=ORIGINS[k][1], label=ORIGINS[k][0]) for k in present]
    for k in absent:                                            # say it out loud when LLM misses
        handles.append(Patch(facecolor="white", edgecolor=ORIGINS[k][1], hatch="///",
                             label=ORIGINS[k][0] + " — none in top %d" % TOP_N))
    # Reserve blank rows under the last bar so the legend never sits on a bar's annotation, and a
    # blank strip above the top bar for the reference-line label.
    ax.set_ylim(-0.9 - 0.62 * len(handles), len(top) - 0.02)
    leg = ax.legend(handles=handles, fontsize=7.4, loc="lower right", framealpha=0.95,
                    title="bar colour = FEATURE ORIGIN (not rank, not head)")
    leg.get_title().set_fontsize(7.4)

    # Reference-line label sits in the blank strip above the top bar, on whichever side of the
    # line has more room, so it never runs off the frame.
    flip = baseline > 0.62 * right
    ax.text(baseline + (-0.010 if flip else 0.010) * right, len(top) - 0.58, c["baseline_label"],
            fontsize=7.4, color="#5d6d7e", ha="right" if flip else "left", va="bottom", zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85})

    # Headings and captions are drawn in FIGURE coordinates, not on the axes: the y-tick column is
    # ~2 inches wide, so an axes-centred title starts off-centre and the long ones ran off the
    # right edge. tight_layout gets an explicit rect reserving those bands.
    fig.tight_layout(rect=(0.0, 0.115, 1.0, 0.895))

    # A leaderboard, not a test. Both heading lines are load-bearing: the title must not imply an
    # established ranking ("Top 10 methods overall" did), and the subtitle names exactly what is
    # missing before any "better than" claim would be allowed (fold pairing + CIs).
    fig.text(0.5, 0.975, "The %d highest-scoring (representation x head) methods — %s"
             % (len(top), c["label"]), ha="center", va="top", fontsize=10.5)
    fig.text(0.5, 0.928,
             "A leaderboard of point estimates, not a test: no contrast shown is fold-paired and "
             "none carries a CI, so a longer bar is NOT evidence of a better method (R101).",
             ha="center", va="top", fontsize=7.4, color="#7f8c8d")

    head, whisk = _axis_caption(case)
    fig.text(0.5, 0.072, head, ha="center", va="top", fontsize=7.8, color="#2c3e50")
    fig.text(0.5, 0.034, whisk, ha="center", va="top", fontsize=7.4, color="#7f8c8d")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- driver

def main():
    records, problems = collect()
    if not records:
        print("no benchmark artifacts found — run exp_020 / the figbench sweeps first")
        return

    reps = sorted({(r["task"], r["rep"], r["origin"]) for r in records})
    print("collected %d (rep x head) records over %d representations" % (len(records), len(reps)))

    out = {"exp": "meta_top10",
           "note": "a 'method' is a (representation x head) pair; classical reps and LLM feature "
                   "banks ranked in one pool; rows with failed:true excluded",
           "top_n": TOP_N,
           "reading": "a leaderboard of point estimates, not a test: no contrast here is "
                      "fold-paired and none carries a CI, so rank order is 'scored higher', "
                      "never 'is better' (R101). The figures plot bars from x=0 for that reason.",
           "tie_break": "equal scores ordered by n_features ASC, then representation, then head",
           "sources": {"classical": os.path.relpath(BENCH, REPO) + "/bench_<task>_<rep>.json",
                       "llm_banks": "00_eda/figbench_*.json"},
           "excluded_sources": {
               "research_loop/experiments/exp_038_llm_model_sweep":
                   "rep 'llm_bandmath' duplicates the banks already in figbench_gptoss_milk (89 "
                   "feats) and figbench_gptoss_tomato_union (476 feats); including it would "
                   "double-count one bank"},
           "representations": [{"task": t, "representation": rp, "origin": o,
                                "n_features": next(r["n_features"] for r in records
                                                   if r["task"] == t and r["rep"] == rp)}
                               for t, rp, o in reps],
           "problems": problems,
           "cases": {}}

    figs = []
    for case, c in CASES.items():
        task, key = c["task"], c["key"]
        table = rank(records, task, key)
        n_llm_top = sum(1 for r in table[:TOP_N] if r["origin"] == "llm")
        out["cases"][case] = {"task": task, "metric": key, "label": c["label"],
                              "baseline": c["baseline"],
                              "baseline_kind": ("AUC chance (0.5 by construction)"
                                                if key.endswith("auc")
                                                else "majority-class accuracy on the scored folds"),
                              "evaluation_folds": c["folds"],
                              "seed_semantics": ("in-fed: the 70/30 split is redrawn per seed"
                                                 if c["resampled"] else
                                                 "cold-LOTO: folds are fixed (%s); seed spread is "
                                                 "head-fitting randomness only, not a sampling CI"
                                                 % c["n_eff"]),
                              "n_methods_ranked": len(table),
                              "n_excluded_failed": sum(1 for r in records
                                                       if r["task"] == task and r["failed"]),
                              "n_llm_in_top%d" % TOP_N: n_llm_top,
                              "best_llm_rank": next((r["rank"] for r in table
                                                     if r["origin"] == "llm"), None),
                              "top%d" % TOP_N: table[:TOP_N],
                              "ranked": table}
        p = make_figure(case, table, os.path.join(FIGDIR, "meta_top10_%s.png" % case))
        if p:
            figs.append(p)
        print("  %-17s %d methods ranked, %d LLM in top %d, best LLM rank %s, top scorer %s (%.4f)"
              % (case, len(table), n_llm_top, TOP_N,
                 out["cases"][case]["best_llm_rank"] or "none",
                 table[0]["method"] if table else "-",
                 table[0]["score"] if table else float("nan")))

    jpath = os.path.join(EDA, "meta_top10.json")
    atomic_write(jpath, out)
    print("wrote %s" % jpath)
    for f in figs:
        print("wrote %s" % f)
    for p in problems:
        print("PROBLEM: %s" % p)


if __name__ == "__main__":
    main()
