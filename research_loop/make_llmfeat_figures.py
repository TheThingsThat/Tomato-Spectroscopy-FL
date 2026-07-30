"""Per-bank head rosters for the LLM-generated feature banks. 0-API, figures only.

Each `00_eda/figbench_<bank>.json` is one LLM feature bank benchmarked with the full 23-head
roster (`research_loop.models.make_all_models`) under both protocols. The point of these figures is
that the *representation* is the experimental unit: one bank, many heads, so a reader can see
whether the bank's score is a property of the features or an artefact of one lucky classifier.

Four evaluation cases exist project-wide, but a bank only has the two that belong to its task:

    milk    -> milk_loto_auc     (cold-LOTO, leave-one-week-out, AUC)
               milk_infed_auc    (in-fed per-client 70/30, AUC)
    tomato  -> tomato_loto_acc   (cold-LOTO, leave-one-tray-out, accuracy)
               tomato_infed_acc  (in-fed per-client 70/30, accuracy)

A head that cannot fit a wide representation (QDA on 476 features) is carried in the artifact as
`failed: true` with null metrics. Its ROW is kept and labelled "(could not fit)" rather than
dropped -- a head that breaks on the bank is a fact about the bank, not a missing datum. No bar is
drawn for it (a null score has no length), and the legend says so.

READ EACH PANEL AS A LEADERBOARD, NOT A TEST -- the same caution the meta figures carry, and the
same reason: 23 heads are ranked on n_effective = 4 fixed tray folds (or 8 milk weeks), unpaired
and without CIs, which is exactly the regime R101 found cannot support a significance claim. Four
presentation choices enforce that reading:

  * the x-axis STARTS AT 0, so bar length is proportional to the score;
  * every panel of the same CASE shares ONE x-limit, so bar length is comparable ACROSS the six
    sibling tomato panels a reader lays side by side, not only within one of them (see case_xmax);
  * a majority-class / chance reference line is drawn per case (see BASELINES below);
  * EXACT TIES are drawn as ties -- every head sharing the top score gets the highlight colour and
    a "(tie)" marker, so the highlight can never read as "this head beat that one" when the two
    numbers are identical to every stored digit (see best_group / tied_models).

COLOUR HERE MEANS RANK WITHIN THE PANEL, and the figure carries a legend saying so. That matters
because the sibling meta figures (make_meta_figures.py) use colour for FEATURE ORIGIN; a reader
holding both families must not read one palette as the other. The legend states the difference in
words rather than leaving it in this docstring, where the page never sees it.

Pure analysis: every number is read from the artifacts, nothing is refitted and nothing is
hand-placed -- with the single exception of the per-case BASELINES table below, which is a
constant of the dataset (not of any bank) and is documented at its definition.

Re-running is idempotent.

Run:  PYTHONPATH=. .venv/bin/python research_loop/make_llmfeat_figures.py
Out:  figures/llmfeat_<bank_key>_<case>.png  (one per bank x case)
      00_eda/llmfeat_figures_index.json      (what was drawn, from what, with what values)
"""
from __future__ import annotations

import glob
import json
import os
import textwrap

from tomato_fl.run_io import atomic_write

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EDA = os.path.join(REPO, "00_eda")
FIGDIR = os.path.join(REPO, "figures")

# --------------------------------------------------------------------------- reference lines
#
# WHY THIS TABLE EXISTS. Every panel needs a "what does zero skill look like" line, and for an
# ACCURACY panel that line is emphatically not 0 and not 0.5 -- it is the majority-class rate on
# the exact fold set the artifact scored. Without it a head at 0.51 accuracy reads as modest but
# real skill when it is in fact *below* what predicting the majority class everywhere would get.
# That is not hypothetical for these banks: the lowest plotted tomato cold values (rf 0.5131,
# gaussian_nb 0.5147, bagging 0.5194, extra_trees 0.5223) are all under the 0.5867 baseline.
#
# Each number below is a property of the DATASET + PROTOCOL, not of any feature bank, so it is the
# same on every bank's panel and is written here once rather than recomputed per figure.
#
#   tomato cold-LOTO 0.5867 -- majority-class accuracy averaged over the FOUR DUAL-CLASS TRAYS
#       ONLY (Tray1 0.5000, Tray3 0.6036, Tray4 0.6373, Tray5 0.6061), because cold-LOTO scores
#       exactly those folds. Tray2 is single-class (counts [37]) and is correctly never scored.
#       Averaging over all five trays instead gives 0.4694 -- that is the WRONG fold set and must
#       not be used here.
#   tomato in-fed  0.5390 -- majority-class accuracy under the per-client stratified 70/30 split,
#       mirroring research_loop/sweep.py:infed over seeds 0-4.
#   milk (both)    0.5    -- the milk panels plot AUC, whose chance level is 0.5 by construction
#       regardless of class imbalance. So this is a genuine *chance* line, and is labelled as such;
#       the tomato lines are majority-class *baselines* and are labelled differently on purpose.
#       (Milk's majority-class ACCURACY would be 0.7984, but no milk panel plots accuracy.)
BASE_TOMATO_COLD = 0.5867
BASE_TOMATO_INFED = 0.5390
BASE_MILK_AUC = 0.5

#: case key -> which task it applies to, which artifact fields it reads, how it is labelled.
#: `baseline` is None only if a case genuinely has no defined zero-skill level (none currently do).
#: `n_eff` names what the ranking's effective sample actually is, in the reader's words -- it feeds
#: the "leaderboard, not a test" caution. `cites_r101` is True only for the cold protocols, because
#: R101's null result was measured at n = 4 trays / n = 8 weeks; the in-fed panels get the same
#: caution without borrowing a citation that was not run on them.
CASES = {
    "milk_loto_auc": {
        "task": "milk",
        "key": "cold_auc",
        "std": "cold_auc_std",
        "metric": "AUC",
        "protocol": "cold-LOTO (leave-one-week-out)",
        "n_eff": "8 fixed week folds",
        "cites_r101": True,
        "baseline": BASE_MILK_AUC,
        "baseline_short": "AUC chance 0.50",
        "baseline_long": "dashed line = AUC chance level 0.50 (chance for AUC is 0.5 whatever the "
                         "class balance)",
    },
    "milk_infed_auc": {
        "task": "milk",
        "key": "infed_auc",
        "std": "infed_auc_std",
        "metric": "AUC",
        "protocol": "in-fed (per-client 70/30)",
        "n_eff": "the per-client 70/30 splits",
        "cites_r101": False,
        "baseline": BASE_MILK_AUC,
        "baseline_short": "AUC chance 0.50",
        "baseline_long": "dashed line = AUC chance level 0.50 (chance for AUC is 0.5 whatever the "
                         "class balance)",
    },
    "tomato_loto_acc": {
        "task": "tomato",
        "key": "cold_acc",
        "std": "cold_acc_std",
        "metric": "accuracy",
        "protocol": "cold-LOTO (leave-one-tray-out)",
        "n_eff": "4 fixed tray folds",
        "cites_r101": True,
        "baseline": BASE_TOMATO_COLD,
        "baseline_short": "majority baseline %.3f" % BASE_TOMATO_COLD,
        "baseline_long": "dashed line = majority-class baseline %.4f, averaged over the same four "
                         "dual-class trays this protocol scores (Tray1/3/4/5; single-class Tray2 "
                         "is not scored). Bars left of it are worse than always predicting the "
                         "majority class." % BASE_TOMATO_COLD,
    },
    "tomato_infed_acc": {
        "task": "tomato",
        "key": "infed_acc",
        "std": "infed_acc_std",
        "metric": "accuracy",
        "protocol": "in-fed (per-client 70/30)",
        "n_eff": "the per-client 70/30 splits",
        "cites_r101": False,
        "baseline": BASE_TOMATO_INFED,
        "baseline_short": "majority baseline %.3f" % BASE_TOMATO_INFED,
        "baseline_long": "dashed line = majority-class baseline %.4f on the per-client stratified "
                         "70/30 split. Bars left of it are worse than always predicting the "
                         "majority class." % BASE_TOMATO_INFED,
    },
}


def caution_text(case_key, n_heads):
    """The "leaderboard of point estimates, not a test" line, in this case's own numbers.

    make_meta_figures.py prints the same caution on every meta panel; these per-bank panels rank
    MORE things (23 heads, not 10 methods) on the SAME tiny evaluation, so the caution is if
    anything more load-bearing here. It is drawn on the page, not left in a docstring.
    """
    c = CASES[case_key]
    tail = ("R101 found no contrast significant at this n, so a longer bar means 'scored higher', "
            "never 'is better'." if c.get("cites_r101") else
            "No head-vs-head contrast here is paired or carries a CI, so a longer bar means "
            "'scored higher', never 'is better'.")
    return ("A LEADERBOARD OF POINT ESTIMATES, NOT A TEST: %d heads ranked on %s. %s"
            % (n_heads, c["n_eff"], tail))

def _shrink_to_fit(fig, artists, floor=6.0):
    """Shrink left-anchored heading text until it stops running off the figure.

    Bank keys and model ids vary a lot in length ("llama-3.3-70b-instruct --
    'llama_tomato_disc'" is ~70 characters), and a clipped title silently loses the n_features the
    figure is supposed to report. Measuring is safer than guessing a font size per bank.
    """
    fig.canvas.draw()
    limit = fig.bbox.x1 - 4
    for art in artists:
        while art.get_fontsize() > floor:
            if art.get_window_extent(fig.canvas.get_renderer()).x1 <= limit:
                break
            art.set_fontsize(art.get_fontsize() - 0.5)
            fig.canvas.draw()


def _seat_legend(fig, ax, leg, hi, floor_y=-0.55):
    """Grow the blank band under the last bar until the legend stops covering a bar.

    The legend is anchored in AXES fraction (lower right) but the bars live in DATA coordinates, so
    how many bar-rows the legend swallows depends on the axes height, which in turn depends on the
    footnote length -- it varies panel to panel. Guessing a constant number of blank rows put the
    box over the worst heads' bars on the shorter-footnote panels. Measure the drawn legend
    instead, and extend the y-limit until its top clears `floor_y` (just under the last bar, which
    reaches -0.36 at height 0.72). Must run AFTER tight_layout, since that moves the axes box.
    """
    lo = ax.get_ylim()[0]
    for _ in range(12):
        ax.set_ylim(lo, hi)
        fig.canvas.draw()
        top = leg.get_window_extent(fig.canvas.get_renderer()).transformed(
            ax.transData.inverted()).y1
        if top <= floor_y:
            return
        lo -= max(top - floor_y, 0.25) * 1.15
    ax.set_ylim(lo, hi)


BAR_OK = "#34495e"
#: The "best head" highlight deliberately AVOIDS #c0392b. These panels are read next to
#: make_meta_figures.py, whose palette is semantic-by-origin: #34495e = classical representation,
#: #c0392b = gpt-oss-120b, #8e44ad = llama-3.3-70b-instruct. Reusing the red here would make a
#: within-bank ranking highlight look like a claim about which LLM produced the bank. Teal is
#: outside that palette, and its greyscale luminance (~116) sits clearly between BAR_OK (~69) and
#: BAR_FAILED (~190), so the three stay distinguishable in a black-and-white print.
#:
#: THE PALETTE WARNING MUST REACH THE PAGE. Keeping it here only protects an author reading the
#: source; a reader holding an llmfeat panel and a meta panel side by side sees two files that use
#: colour for two different variables and only one of which says which. LEGEND_TITLE below is that
#: warning in the reader's hands, and legend_handles() puts it on every panel.
BAR_BEST = "#16a085"
BAR_FAILED = "#bdc3c7"

#: Two lines, because both halves are load-bearing: what colour DOES mean here, and what it does
#: NOT mean (the sibling figures' encoding).
LEGEND_TITLE = ("bar colour = RANK WITHIN THIS PANEL\n"
                "(NOT feature origin -- that is the meta figures' encoding)")

#: heads whose fit is a deterministic function of the training data -- no RNG anywhere in the
#: estimator -- so their seed-to-seed spread on FIXED folds is exactly 0 by construction. Kept only
#: as documentation of *why* many whiskers are absent; the figure never uses this list to decide
#: anything, it reads the actual std from the artifact.
DETERMINISTIC_HEADS = frozenset({
    "calibrated_svm", "gaussian_nb", "hgb", "knn", "lda", "logistic_l2", "nearest_centroid",
    "plsda", "qda", "ridge", "svm_linear", "svm_rbf", "voting_soft",
})


def n_cold_folds(bank):
    """How many folds cold-LOTO actually scored, or None if the artifact does not say.

    ONE KEY, `folds`, HOLDING THE FOLD IDS THEMSELVES -- verified 2026-07-28 by reading all seven
    00_eda/figbench_*.json: ['Tray1','Tray3','Tray4','Tray5'] on the six tomato banks and
    ['W1'..'W8'] on figbench_gptoss_milk. research_loop/make_figbench.py now writes every artifact,
    so the schema is uniform by construction rather than by luck.

    This function used to probe four extra aliases (`n_dual_folds`, `n_dual_class_folds`,
    `n_folds_cold`, `dual_class_folds`) left over from when the artifacts were written ad hoc by
    different agents. NONE of those keys exists on disk any more, so every one of those branches
    was dead code that also documented a schema that no longer exists -- worse than useless, since
    a reader would trust the docstring. Both are gone. The one surviving guard is the None return:
    an artifact that lost `folds` should degrade to "unstated" on the figure, not crash the run or
    silently print a wrong n.
    """
    v = bank.get("folds")
    return len(v) if isinstance(v, (list, tuple)) and v else None


def seed_note(bank, case_key, ranked):
    """Protocol-accurate sentence about what the whiskers mean. Never the bare phrase "N seeds".

    This is the fix for a real misreading: "| 5 seeds" on a cold-LOTO panel implies five
    replications, and a reader then treats the whisker as a sampling CI. It is not one.

      * cold-LOTO folds are FIXED (the 4 dual-class trays / the 8 milk weeks). Re-seeding cannot
        redraw them, so a cold seed-std measures ONLY head-fitting randomness. n_effective is the
        fold count, not the seed count -- and 13 of the 23 heads have no RNG at all, so their cold
        std is exactly 0 and they show no whisker.
      * in-fed DOES redraw the per-client 70/30 split per seed, so there the spread genuinely
        reflects split variation.

    Robust to the artifact not recording `seeds`, recording an int, or recording a different
    number of them than any other artifact (defect 3): the count is always taken from what is
    actually there.
    """
    seeds = bank.get("seeds")
    if isinstance(seeds, int):
        n_seeds = seeds
    elif isinstance(seeds, (list, tuple, set)):
        n_seeds = len(seeds)
    else:
        n_seeds = None
    seed_phrase = ("%d seeds" % n_seeds) if n_seeds else "the seeds recorded in the artifact"

    # NB: "no whisker" is the claim, not "is a deterministic estimator". A stochastic head can land
    # on std 0.0000 on one bank by luck; only the DETERMINISTIC_HEADS are 0 by construction. Report
    # the observed count and attribute the by-construction part separately.
    n_zero = sum(1 for d in ranked if not d["failed"] and not (d["std"] or 0.0) > 0)
    n_ok = sum(1 for d in ranked if not d["failed"])
    n_det = sum(1 for d in ranked if not d["failed"] and d["model"] in DETERMINISTIC_HEADS)

    if case_key.endswith("infed_auc") or case_key.endswith("infed_acc"):
        return ("whiskers = SD over %s; each seed redraws the per-client 70/30 split, so this "
                "spread does reflect split variation." % seed_phrase)
    folds = n_cold_folds(bank)
    fold_txt = ("%d fixed folds" % folds) if folds else "a fixed fold set"
    return ("whiskers = SD over %s of head-fitting randomness ONLY -- cold-LOTO holds %s, so "
            "re-seeding cannot resample the data and this is NOT a sampling CI (n_effective = the "
            "folds, not the seeds). %d of %d fitted heads show no whisker; %d of those have no RNG "
            "at all, so their spread is exactly 0 by construction."
            % (seed_phrase, fold_txt, n_zero, n_ok, n_det))


def load_banks():
    """Every figbench artifact, newest-name-order, as (path, dict)."""
    out = []
    for path in sorted(glob.glob(os.path.join(EDA, "figbench_*.json"))):
        with open(path) as f:
            out.append((path, json.load(f)))
    return out


#: The documented tie-break, in words, for the figure footnote and the index JSON.
#: make_meta_figures.py:rank() breaks ties by "n_features ASC, then representation, then head".
#: Every row of ONE of these panels comes from ONE bank, so n_features and representation are
#: constant within a panel and that rule degenerates to its last term: head name A-Z. Same rule,
#: same direction, deliberately not a second convention.
TIE_BREAK = ("equal scores ordered by head name A-Z -- the same rule make_meta_figures.py uses "
             "(n_features ASC, then representation, then head), which inside a single bank can "
             "only reach its last term")


def rank(rows, key, std_key):
    """Rows ranked best-to-worst on `key`; failed / null-metric heads pushed to the bottom.

    TIES ARE BROKEN EXPLICITLY, by head name (see TIE_BREAK). Scores are stored rounded to 4 dp and
    exact ties are common -- e.g. gptoss_tomato_union / tomato_infed_acc has calibrated_svm and
    logistic_l1 both at 0.8851, and gptoss_tomato_disc_datagrounded / tomato_infed_acc has svm_rbf
    and calibrated_svm both at 0.8113. A bare `sort(key=-value)` left those in artifact row order,
    which made the top-of-panel highlight land on whichever head an unrelated sweep happened to
    write first. Sorting is now deterministic; making the tie VISIBLE is a separate job, done by
    best_group() / tied_models() and enforced in make_figure -- a stable order alone would still
    have shown one head "winning".

    Returns dicts carrying only what the figure needs, so the drawing code cannot reach past the
    artifact and invent a number.
    """
    scored, failed = [], []
    for r in rows:
        v = r.get(key)
        if r.get("failed") or v is None:
            failed.append({"model": r.get("model"), "value": None, "std": None,
                           "failed": True, "error": r.get("error")})
        else:
            scored.append({"model": r.get("model"), "value": float(v),
                           "std": float(r.get(std_key) or 0.0), "failed": False,
                           "error": None})
    scored.sort(key=lambda d: (-d["value"], d["model"] or ""))
    failed.sort(key=lambda d: d["model"] or "")
    return scored + failed


def tie_groups(ranked):
    """Every set of >1 fitted heads sharing an EXACT stored score, best group first.

    Exactness is the point: these are equal to all four stored decimals, not merely close. A pair
    that differs in the 4th dp (0.6710 vs 0.6708) is NOT a tie and must not be marked as one, which
    is also why the value labels print 4 dp -- at the old 3 dp several non-ties rendered as equal
    numbers (gptoss_tomato_disc_bst cold has 0.6413 / 0.6408, both "0.641") and a reader had no way
    to tell a real tie from a rounding collision.
    """
    order, seen = [], {}
    for d in ranked:
        if d["failed"]:
            continue
        if d["value"] not in seen:
            seen[d["value"]] = []
            order.append(d["value"])
        seen[d["value"]].append(d["model"])
    return [{"value": v, "models": seen[v]} for v in order if len(seen[v]) > 1]


def tied_models(ranked):
    """Set of head names that share their exact score with at least one other fitted head."""
    return {m for g in tie_groups(ranked) for m in g["models"]}


def best_group(ranked):
    """The fitted heads sharing the TOP score. Length 1 unless the best score is tied.

    Every member is highlighted, so the panel says "these scored highest" instead of picking one.
    """
    scored = [d for d in ranked if not d["failed"]]
    if not scored:
        return []
    top = scored[0]["value"]
    return [d for d in scored if d["value"] == top]


def tie_note(ranked):
    """Footnote sentence naming the ties, or "" when the panel has none.

    A tie at the TOP is spelled out head by head, because that is the one the highlight colour
    touches and the one a reader would otherwise read as a win. Ties further down are counted
    rather than listed -- they are already marked "(tie)" on their own rows, and listing them would
    crowd out the baseline and whisker notes, which are what a reader gets wrong more often.
    """
    groups = tie_groups(ranked)
    if not groups:
        return ""
    top_val = next((d["value"] for d in ranked if not d["failed"]), None)
    head = groups[0] if groups[0]["value"] == top_val else None
    lower = groups[1:] if head else groups
    parts = []
    if head:
        ms = head["models"]
        names = " and ".join(ms) if len(ms) == 2 else ", ".join(ms[:-1]) + " and " + ms[-1]
        parts.append("TIE FOR TOP SCORE: %s %s score %.4f -- identical to every stored digit. %s "
                     "carry the highlight colour, and neither the order between them nor the "
                     "highlight means one beat another; that order is only the tie-break (%s)."
                     % (names, "both" if len(ms) == 2 else "all", head["value"],
                        "Both" if len(ms) == 2 else "All of them", TIE_BREAK))
        if lower:
            parts.append("%d further exact tie%s lower in the ranking %s marked \"(tie)\" and "
                         "ordered by the same rule."
                         % (len(lower), "" if len(lower) == 1 else "s",
                            "is" if len(lower) == 1 else "are"))
    else:
        # Say the top is CLEAR as well as saying where the ties are: a reader who has seen a
        # "(tie)" marker further down needs to know the highlight at the top is not one of them.
        parts.append("The top score is not tied. %d exact tie%s lower in the ranking %s marked "
                     "\"(tie)\"; equal scores are ordered by the tie-break (%s)."
                     % (len(lower), "" if len(lower) == 1 else "s",
                        "is" if len(lower) == 1 else "are", TIE_BREAK))
    return " ".join(parts)


def panel_xmax(case_key, ranked):
    """The x upper bound THIS panel would need on its own, before the per-case max is taken.

    Same rule as before -- top score + the widest whisker + a hair, floored so the reference line
    can never be clipped (a clipped baseline is worse than none: the panel then looks as if it has
    no baseline at all) and capped at 1.0, which both metrics are bounded by.
    """
    case = CASES[case_key]
    vals = [(d["value"] or 0.0) for d in ranked]
    errs = [(d["std"] or 0.0) for d in ranked]
    top = max([v for v, d in zip(vals, ranked) if not d["failed"]] or [1.0])
    xmax = min(1.0, top + max(errs) + 0.02) if top < 0.98 else 1.0
    base = case.get("baseline")
    if base is not None:
        xmax = min(1.0, max(xmax, base + 0.04))
    return xmax


def case_xmax(plans):
    """case key -> ONE x upper bound shared by every panel of that case.

    WHY THIS IS NOT PER-PANEL. The six tomato cold-LOTO panels are siblings: same task, same
    protocol, same metric, same 23 heads, same 4 folds, differing only in which LLM feature bank
    they scored. A reader lays them out together -- that comparison IS the experiment. With a
    per-panel limit, bar length was proportional to score only WITHIN a panel: gaussian_nb 0.6710
    on disc_bst drew 665 px while adaboost 0.6708 on llama_tomato_disc drew 591 px, the same
    accuracy rendered 12.5% longer, purely because disc_bst's own top score was lower. Taking the
    max over the case makes one pixel mean one accuracy across the whole family. The cost is dead
    space in the panels whose scores are lower, which is exactly the honest picture.

    Panels of DIFFERENT cases are not unified: milk plots AUC and tomato plots accuracy, and the
    two protocols are different experiments, so a shared length between them would assert a
    comparability that does not exist.
    """
    out = {}
    for _src, _bank, case_key, ranked in plans:
        out[case_key] = max(out.get(case_key, 0.0), panel_xmax(case_key, ranked))
    return out


def make_figure(bank, case_key, ranked, path, xmax):
    """One panel. `xmax` is the CASE-wide limit from case_xmax(), never a panel-local one."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    case = CASES[case_key]
    n = len(ranked)
    ys = list(range(n))[::-1]          # index 0 (best) at the top
    vals = [(d["value"] or 0.0) for d in ranked]
    errs = [(d["std"] or 0.0) for d in ranked]
    base = case.get("baseline")
    right = xmax * 1.12                # the 12% is the gutter the value labels are printed into

    best = {d["model"] for d in best_group(ranked)}
    tied = tied_models(ranked)
    n_best_tied = len(best)

    fig, ax = plt.subplots(figsize=(5.9, 7.4))
    for y, d, v, e in zip(ys, ranked, vals, errs):
        # EVERY member of the top group gets the highlight, not just ranked[0]. When two heads are
        # equal to all four stored digits, painting one of them differently asserts a result that
        # the numbers do not contain.
        color = BAR_FAILED if d["failed"] else (BAR_BEST if d["model"] in best else BAR_OK)
        ax.barh(y, v, height=0.72, color=color, zorder=3,
                xerr=(e if e > 0 else None), error_kw={"ecolor": "#7f8c8d", "elinewidth": 0.9,
                                                       "capsize": 2, "zorder": 4})
        if d["failed"]:
            label = "(could not fit)"
        else:
            # 4 dp, matching what the artifact stores and what make_meta_figures.py prints: at 3 dp
            # two heads that differ in the 4th place printed the same number, so a reader could not
            # separate a real tie from a rounding collision. "(tie)" then marks only real ones.
            label = "%.4f%s" % (v, "  (tie)" if d["model"] in tied else "")
        # A head sitting just under the baseline puts its value label right on top of the dashed
        # line (nearest_centroid 0.570 vs baseline 0.587). The white halo keeps both readable
        # without a bbox, which would punch a visible hole in the line.
        ax.text(v + e + xmax * 0.012, y, label, va="center", ha="left", fontsize=7,
                color="#7f8c8d" if d["failed"] else "#2c3e50", zorder=5,
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])

    # ---- legend: what the colours mean, on the page rather than in this file's comments
    handles = [Patch(facecolor=BAR_BEST,
                     label=("highest score -- TIED, %d heads" % n_best_tied) if n_best_tied > 1
                           else "highest score in this panel"),
               Patch(facecolor=BAR_OK, label="every other head, same bank and folds")]
    if any(d["failed"] for d in ranked):
        # A failed head has a null score, so its bar has zero length and nothing grey is visible on
        # the page. A solid grey swatch would therefore point at nothing; the hollow hatched swatch
        # (the convention make_meta_figures.py already uses for "absent") names the text label the
        # reader can actually see.
        handles.append(Patch(facecolor="white", edgecolor="#95a5a6", hatch="///",
                             label='"(could not fit)" -- errored, no bar drawn'))

    if base is not None:
        # Drawn OVER the bars (not behind) so it stays legible where heads straddle it -- on the
        # tomato cold panels several bars are genuinely to its left.
        ax.axvline(base, ls="--", lw=1.1, color="#7f8c8d", zorder=3.5)
        # OFFSET off the line and given a white bbox. Centred on the line, the full-height axvline
        # ran straight through the text ("majority ba|seline 0.587") on all 12 panels. Same fix as
        # make_meta_figures.py: nudge to whichever side has room, and punch the line out behind the
        # words. `flip` only matters if a baseline ever lands near the right edge; none does today.
        flip = base > 0.62 * right
        ax.text(base + (-0.010 if flip else 0.010) * right, n - 0.45, case["baseline_short"],
                fontsize=7, color="#5d6d7e", ha="right" if flip else "left", va="bottom", zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.9})

    ax.set_yticks(ys)
    ax.set_yticklabels([d["model"] for d in ranked], fontsize=7.5)
    # Headroom above the top bar for the reference-line label. The blank band BELOW the last bar
    # that keeps the legend off the bars is only a starting guess here -- _seat_legend measures the
    # real box after layout and grows it as needed.
    ytop = n - 0.2 + (0.6 if base is not None else 0.0)
    ax.set_ylim(-0.8 - 0.62 * (len(handles) + 2), ytop)
    ax.set_xlim(0, right)
    ax.set_xlabel("%s  --  %s, %s" % (case["metric"], bank["task"], case["protocol"]), fontsize=8.5)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    leg = ax.legend(handles=handles, fontsize=7.0, loc="lower right", framealpha=0.95,
                    title=LEGEND_TITLE)
    leg.get_title().set_fontsize(7.0)
    leg.set_zorder(6)

    n_failed = sum(1 for d in ranked if d["failed"])
    folds = n_cold_folds(bank)
    is_cold = not (case_key.endswith("infed_auc") or case_key.endswith("infed_acc"))
    # Three-tier heading. The subtitle carries task/protocol/roster size and is set separately so a
    # long bank name cannot push it past the figure edge; the caution under it is the meta figures'
    # "leaderboard, not a test" line. Both are placed in POINTS above the axes so the title pad can
    # be sized to exactly what they occupy. The seed COUNT deliberately appears in none of them --
    # on its own it reads as replication; what the seeds actually vary is spelled out in the
    # footnote instead (see seed_note).
    # 78 chars, not the footnote's 122: this band starts at the AXES left edge, which sits ~2 in in
    # from the figure edge behind the head-name column, so it has far less room than the
    # figure-width footnote. At 100 the first line ran off the right edge of the page.
    caution = textwrap.fill(caution_text(case_key, sum(1 for d in ranked if not d["failed"])), 78)
    n_caution = caution.count("\n") + 1
    # Stacked bottom-up in POINTS off the axes top: caution nearest the plot, then the subtitle,
    # then the title -- so the title pad can be sized to exactly what the two of them occupy
    # instead of guessing a constant that a 3-line caution would overflow.
    cap_off, cap_line = 4.0, 8.0
    sub_off = cap_off + cap_line * n_caution + 3.0
    ax.annotate(caution, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, cap_off),
                textcoords="offset points", ha="left", va="bottom", fontsize=6.4,
                color="#7f8c8d", linespacing=1.25)
    sub = "%s | %s | %d heads%s%s" % (
        bank["task"], case["protocol"], n,
        (", %d could not fit" % n_failed) if n_failed else "",
        (" | %d fixed folds" % folds) if (is_cold and folds) else "")
    subtitle = ax.annotate(sub, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, sub_off),
                           textcoords="offset points", ha="left", va="bottom", fontsize=7.2,
                           color="#7f8c8d")
    title = ax.set_title("%s -- feature bank '%s' (%d features)"
                         % (bank.get("llm_model"), bank.get("bank_key"), bank.get("n_features")),
                         fontsize=9, loc="left", pad=sub_off + 10.0)

    # Footnote: the things a reader would otherwise get wrong -- what the dashed line is, what the
    # whiskers are (and are not), and how equal scores were ordered. Wrapped by character count
    # rather than matplotlib's wrap=True, which measures against the whole figure and reflows
    # unpredictably at save time.
    foot = "\n".join(textwrap.fill(s, 122) for s in
                     (case["baseline_long"], seed_note(bank, case_key, ranked),
                      tie_note(ranked)) if s)
    n_foot_lines = foot.count("\n") + 1
    bottom = 0.026 + 0.0150 * n_foot_lines     # room for the footnote, sized to what it says
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.text(0.010, 0.009, foot, fontsize=6.0, color="#7f8c8d", ha="left", va="bottom",
             linespacing=1.35)
    _shrink_to_fit(fig, (title, subtitle))
    _seat_legend(fig, ax, leg, ytop)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    banks = load_banks()
    if not banks:
        raise SystemExit("no 00_eda/figbench_*.json artifacts found -- nothing to plot")

    # PASS 1 -- rank everything first. Nothing is drawn yet, because the x-limit of any one panel
    # is a property of its whole CASE (see case_xmax), which is not known until every bank of that
    # case has been ranked.
    plans = []
    for src, bank in banks:
        task = bank.get("task")
        cases = [k for k, c in CASES.items() if c["task"] == task]
        if not cases:
            print("skip %s: unknown task %r" % (os.path.basename(src), task))
            continue
        for case_key in sorted(cases):
            case = CASES[case_key]
            ranked = rank(bank.get("rows", []), case["key"], case["std"])
            if not any(not d["failed"] for d in ranked):
                print("skip %s/%s: no head produced a %s" % (bank["bank_key"], case_key, case["key"]))
                continue
            plans.append((src, bank, case_key, ranked))

    xlims = case_xmax(plans)

    # PASS 2 -- draw.
    index = []
    for src, bank, case_key, ranked in plans:
        case = CASES[case_key]
        out = os.path.join(FIGDIR, "llmfeat_%s_%s.png" % (bank["bank_key"], case_key))
        make_figure(bank, case_key, ranked, out, xlims[case_key])
        bg = best_group(ranked)
        best = bg[0]
        groups = tie_groups(ranked)
        index.append({
            "bank_key": bank.get("bank_key"), "llm_model": bank.get("llm_model"),
            "task": bank.get("task"), "n_features": bank.get("n_features"),
            "case": case_key, "metric": case["metric"], "protocol": case["protocol"],
            "bank_source": bank.get("bank_source"),
            "artifact": os.path.relpath(src, REPO),
            "figure": os.path.relpath(out, REPO),
            "n_heads": len(ranked),
            "n_failed": sum(1 for d in ranked if d["failed"]),
            "baseline": case["baseline"],
            # how many heads a reader should discount outright -- the honest headline number
            "n_heads_at_or_below_baseline": sum(
                1 for d in ranked
                if not d["failed"] and case["baseline"] is not None
                and d["value"] <= case["baseline"]),
            # `best_head` is kept for continuity but is NOT a claim of a unique winner: read
            # `best_head_tied` first. When the top score is tied, `best_head` is merely the
            # tie-break's first name and `best_heads` lists everyone who scored it.
            "best_head": best["model"], "best_value": best["value"],
            "best_head_tied": len(bg) > 1,
            "best_heads": [d["model"] for d in bg],
            "n_tied_at_best": len(bg),
            "ties": groups,
            "x_limit": xlims[case_key],
            "ranking": [{"model": d["model"], "value": d["value"], "failed": d["failed"],
                         "tied": (not d["failed"]) and d["model"] in tied_models(ranked)}
                        for d in ranked],
        })
        print("%-28s %-16s best %-16s %.4f%s -> %s"
              % (bank["bank_key"], case_key, best["model"], best["value"],
                 ("  TIED with %s" % ", ".join(d["model"] for d in bg[1:])) if len(bg) > 1 else "",
                 os.path.relpath(out, REPO)))

    idx = os.path.join(EDA, "llmfeat_figures_index.json")
    atomic_write(idx, {"exp": "llmfeat_figures",
                       "note": "one horizontal head-roster figure per (LLM feature bank, case); "
                               "all values read from 00_eda/figbench_*.json, none recomputed",
                       "reading": "a leaderboard of point estimates, not a test: 23 heads are "
                                  "ranked on n_effective = 4 fixed tray folds (8 milk weeks), "
                                  "unpaired and without CIs, so a higher score is 'scored higher', "
                                  "never 'is better' (R101).",
                       "tie_break": TIE_BREAK,
                       "best_head_semantics": "best_head is the FIRST name after the tie-break, "
                                              "not necessarily a unique winner -- check "
                                              "best_head_tied / best_heads before quoting it.",
                       "x_limit_semantics": "all panels of one case share x_limit so bar length is "
                                            "comparable across sibling panels, not only within one",
                       "case_x_limits": xlims,
                       "cases": CASES, "figures": index})
    print("\n%d figures -> %s" % (len(index), FIGDIR))
    print("INDEX ->", idx)


if __name__ == "__main__":
    main()
