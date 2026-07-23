"""Phase A make-or-break: does the novelty gate separate planted KNOWN indices (must be
flagged as rediscoveries) from synthetic NOVEL features (must pass), on the real tomato data?

Planted set:
  KNOWN  (expect rediscovery, is_novel=False): the 30 named indices; GRR=R573/R696; band-offset
         greenness variants (R48's "novel" indices were exactly these); a few random ratios/NDs.
  NOVEL  (expect is_novel=True): structurally-rich, grounded features the simple-ratio/named
         catalogue cannot express -- 2nd-derivative curvatures at chromophore bands and a
         ratio-of-continuum-depths. The curvature at the ~940 nm disease dip is the "synthetic
         novel with a controlled signal" that should also clear Stage 4/5 -> PROMOTED.

Reports the Stage-3 rediscovery-detection confusion matrix (the gate's core job) via
evaluation.confusion_metrics, the false-rediscovery rate, and the promoted set. Writes
00_eda/gate_acceptance.json and prints an R-row summary to paste into RESULTS_LOG.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_gate_acceptance.py
"""

from __future__ import annotations

import json
import os

import numpy as np

from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import confusion_metrics
from tomato_fl.discovery import canonicalize as cz
from tomato_fl.discovery import catalogue as cat
from tomato_fl.discovery.gate import Candidate, NoveltyGate
from tomato_fl.discovery.program import Combine, Ratio, column

# Composites that are ALGEBRAICALLY a simple 2-band ratio in disguise (improvement #11). Pre-fix
# these had spec=None (Combine.to_spec inherited None) so the STRUCTURAL tier never saw them and a
# monotone reparameterization could escape as 'novel'; canonical_spec() collapses them so the gate
# flags them. Planted in the KNOWN set (they ARE rediscoveries).
COLLAPSIBLE_COMPOSITES = [
    Combine("ratio", Ratio(800, 670), Ratio(700, 670)),   # (R800/R670)/(R700/R670) = R800/R700
    Combine("ratio", Ratio(550, 670), Ratio(700, 670)),   # shared denominator          = R550/R700
    Combine("ratio", Ratio(800, 680), Ratio(800, 700)),   # shared numerator            = R700/R680
    Combine("nd", Ratio(930, 700), Ratio(700, 930)),      # reciprocal pair (discovery.json) ~ R930/R700
]

# operative bands for the numeric-only named indices (grounding + reporting)
NUMERIC_ONLY_BANDS = {
    "PSRI": (670, 450, 710), "Cl_rededge": (750, 720), "CIgreen": (750, 550),
    "mNDVI705": (750, 705, 445), "REP_nm": (680, 750), "rededge_slope": (680, 750),
    "nir_plateau_norm": (780, 900), "green_peak_norm": (540, 560), "nir_slope_900_1000": (900, 1000),
    "SIPI": (800, 445, 680), "CRI": (510, 550), "ARI": (550, 700),
}


def _band(X, wl, nm):
    return X[:, int(np.argmin(np.abs(wl - nm)))]


def _curv(X, wl, lo, c, hi):
    return _band(X, wl, lo) - 2 * _band(X, wl, c) + _band(X, wl, hi)


def build_candidates(X, wl):
    K, names = cat.known_index_matrix(X, wl)
    known, novel = [], []
    # 30 named indices
    spec_by = {s.name: s for s in cat.KNOWN_INDEX_SPECS}
    for nm in names:
        col = K[:, names.index(nm)]
        spec = spec_by.get(nm)
        bands = spec.bands_nm if spec else NUMERIC_ONLY_BANDS.get(nm, ())
        known.append(Candidate(nm, col, spec=spec, bands_nm=tuple(float(b) for b in bands)))
    # GRR + band-offset greenness variants + random simple forms (R48-style "novel" that aren't)
    known.append(Candidate("GRR", _band(X, wl, 573) / (_band(X, wl, 696) + 1e-9),
                            spec=cz.to_canonical("R573/R696")))
    known.append(Candidate("mrNDVI680", (_band(X, wl, 800) - _band(X, wl, 680)) /
                           (_band(X, wl, 800) + _band(X, wl, 680) + 1e-9),
                           spec=cz.to_canonical("(R800-R680)/(R800+R680)")))
    known.append(Candidate("mrSR680", _band(X, wl, 800) / (_band(X, wl, 680) + 1e-9),
                            spec=cz.to_canonical("R800/R680")))
    known.append(Candidate("rand_ratio_620_500", _band(X, wl, 620) / (_band(X, wl, 500) + 1e-9),
                            spec=cz.to_canonical("R620/R500")))
    known.append(Candidate("rand_nd_740_505", (_band(X, wl, 740) - _band(X, wl, 505)) /
                           (_band(X, wl, 740) + _band(X, wl, 505) + 1e-9),
                           spec=cz.to_canonical("(R740-R505)/(R740+R505)")))
    # KNOWN (disguised): composites that algebraically collapse to a simple ratio (#11).
    for comp in COLLAPSIBLE_COMPOSITES:
        known.append(Candidate(comp.describe()[:32], column(comp, X, wl),
                               spec=comp.canonical_spec(), bands_nm=comp.bands()))
    # NOVEL: structurally-rich, grounded
    novel.append(Candidate("curv940_dip", _curv(X, wl, 900, 940, 980), bands_nm=(900., 940., 980.)))
    novel.append(Candidate("curv680_well", _curv(X, wl, 660, 680, 700), bands_nm=(660., 680., 700.)))
    novel.append(Candidate("curv550_green", _curv(X, wl, 530, 550, 570), bands_nm=(530., 550., 570.)))
    novel.append(Candidate("curv705_rededge", _curv(X, wl, 685, 705, 725), bands_nm=(685., 705., 725.)))
    novel.append(Candidate("curv970_water", _curv(X, wl, 940, 970, 1000), bands_nm=(940., 970., 1000.)))
    # ratio of two continuum depths (a genuine composite the simple grammar can't span)
    rtd = K[:, names.index("red_trough_depth")]
    n940 = K[:, names.index("nir940_depth")]
    novel.append(Candidate("depth_ratio", rtd / (np.abs(n940) + 1e-6),
                           bands_nm=(680., 940.)))
    return known, novel


def adversarial_numeric_recall(gate, X, wl):
    """HONEST measurement of the numeric tier's power boundary (review finding H2): plant
    structurally-opaque (spec=None) NOISY twins of NDVI at increasing noise and record whether
    the screen still flags them. Shows exactly where a noisy near-rediscovery starts passing as
    novel — the collinearity limitation, measured not claimed."""
    K, names = cat.known_index_matrix(X, wl)
    ndvi = K[:, names.index("NDVI")]
    rng = np.random.default_rng(0)
    rows = []
    for sd in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2]:
        twin = ndvi + sd * float(np.std(ndvi)) * rng.standard_normal(ndvi.size)
        r = gate.screen.score(twin, spec=None)            # spec=None: structural can't help
        corr = abs(float(np.corrcoef(twin, ndvi)[0, 1]))
        rows.append({"noise_sd": sd, "corr_with_ndvi": round(corr, 3),
                     "flagged_rediscovery": bool(r.is_rediscovery),
                     "category": r.category, "named_sim": round(r.named_similarity, 3)})
    return rows


def algebraic_simplification_ab(gate, X, wl):
    """The #11 deliverable: for each disguised composite, score it PRE-fix (spec=None, the view the
    screen had before Combine.canonical_spec existed) vs POST-fix (canonical spec). Shows how many
    escaped as 'novel' before -> zero after."""
    rows = []
    for comp in COLLAPSIBLE_COMPOSITES:
        col = column(comp, X, wl)
        before = gate.screen.score(col, spec=None)
        after = gate.screen.score(col, spec=comp.canonical_spec())
        sp = comp.canonical_spec()
        rows.append({"program": comp.describe(),
                     "collapses_to": "R%d/R%d" % (int(sp.bands_nm[0]), int(sp.bands_nm[1])),
                     "category_before": before.category, "escaped_before": not before.is_rediscovery,
                     "category_after": after.category, "escaped_after": not after.is_rediscovery})
    return rows


def main():
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    y = np.asarray(y).astype(int)

    gate = NoveltyGate(X, wl, y, groups, n_perm=1000, seed=0)
    known, novel = build_candidates(X, wl)
    reports = gate.evaluate(known + novel)
    by = {r.name: r for r in reports}

    # Stage-3 confusion: positive = "is a rediscovery". KNOWN should be positive, NOVEL negative.
    y_true, pred, rows = [], [], []
    for kind, group in (("known", known), ("novel", novel)):
        for c in group:
            r = by[c.name]
            is_redisc_pred = 0 if r.is_novel else 1
            truth = 1 if kind == "known" else 0
            y_true.append(truth); pred.append(is_redisc_pred)
            rows.append({"name": c.name, "planted": kind, "category": r.category,
                         "is_novel": r.is_novel, "promoted": r.promoted,
                         "nearest": r.novelty.nearest,
                         "named_sim": round(r.novelty.named_similarity, 3),
                         "family_sim": round(r.novelty.family_similarity, 3),
                         "grounded": r.grounding.passed,
                         "bh_q": r.robustness.detail.get("bh_q"),
                         "nested_cv_auc": r.robustness.detail.get("nested_cv_auc"),
                         "replicates": r.replication.passed,
                         "n_agree": r.replication.detail.get("n_agree")})

    cm = confusion_metrics(np.array(pred), np.array(y_true), positive=1)
    n_novel = sum(1 for k in novel)
    fp = cm["fp"]; tn = cm["tn"]
    far = fp / (fp + tn) if (fp + tn) else 0.0
    promoted = [r.name for r in reports if r.promoted]

    adv = adversarial_numeric_recall(gate, X, wl)
    alg = algebraic_simplification_ab(gate, X, wl)
    n_esc_before = sum(a["escaped_before"] for a in alg)
    n_esc_after = sum(a["escaped_after"] for a in alg)
    summary = {
        "n_known": len(known), "n_novel": len(novel),
        "stage3_confusion": cm,
        "rediscovery_recall": cm["recall"], "rediscovery_precision": cm["precision"],
        "false_rediscovery_rate": round(far, 3),
        "promoted_novels": promoted,
        "named_threshold": round(gate.screen.named_threshold, 4),
        "adversarial_numeric_recall": adv,
        "algebraic_simplification": {"n_composites": len(alg), "escaped_as_novel_before": n_esc_before,
                                     "escaped_as_novel_after": n_esc_after, "rows": alg},
        "rows": rows,
    }
    out = os.path.join(os.path.dirname(__file__), "..", "00_eda", "gate_acceptance.json")
    with open(os.path.abspath(out), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== Phase A gate acceptance (tomato) ===")
    print("known=%d novel=%d  named_threshold=%.4f" % (len(known), len(novel), gate.screen.named_threshold))
    print("Stage-3 rediscovery detection: recall=%.3f precision=%.3f  false-rediscovery-rate=%.3f" % (
        cm["recall"] or 0, cm["precision"] or 0, far))
    print("confusion tp/fp/tn/fn = %d/%d/%d/%d" % (cm["tp"], cm["fp"], cm["tn"], cm["fn"]))
    print("promoted novels:", promoted)
    print("\n-- ALGEBRAIC SIMPLIFICATION (#11): disguised composites, pre-fix vs canonical spec --")
    print("escaped as novel: before=%d  after=%d  (of %d planted composites)" % (
        n_esc_before, n_esc_after, len(alg)))
    print("program                                   collapses_to  cat_before      cat_after")
    for a in alg:
        print("  %-38s %-12s %-15s %s" % (a["program"][:38], a["collapses_to"],
                                          a["category_before"], a["category_after"]))
    print("\n-- ADVERSARIAL numeric-tier recall on structurally-opaque NOISY NDVI twins (H2) --")
    print("noise_sd  corr_ndvi  flagged?  category      named_sim")
    for a in adv:
        print("  %-7s %-9s %-8s %-13s %s" % (a["noise_sd"], a["corr_with_ndvi"],
                                             a["flagged_rediscovery"], a["category"], a["named_sim"]))
    print("\nname                         planted  category           novel promoted grounded bh_q   ncv_auc replic")
    for r in rows:
        print("%-28s %-8s %-18s %-5s %-8s %-8s %-6s %-7s %s(%s)" % (
            r["name"][:28], r["planted"], r["category"], r["is_novel"], r["promoted"],
            r["grounded"], r["bh_q"], r["nested_cv_auc"], r["replicates"], r["n_agree"]))
    print("\nJSON ->", os.path.abspath(out))


if __name__ == "__main__":
    main()
