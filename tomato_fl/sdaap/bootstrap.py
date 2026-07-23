"""Central-server bootstrap orchestration.

Two stages, deliberately separated so the expensive LLM stage runs ONCE:

  * run_rag(need)  -> RagResult   (LLM1 -> retrieve -> LLM2; cached to JSON)
  * gate_and_template(candidates, data, train split) -> transfer-safe survivors
    + per-index CoT worked-examples. This is cheap and DATA-DEPENDENT, so it runs
    per federation/fold (leakage-clean): the gate only ever sees training trays.

The gate reuses anchors.consistent_features (unanimous cross-tray AUC-sign) — the
same machinery that excludes CTR2/NDRE (invert on Tray1) and keeps PRI. Thresholds
reuse the median-of-per-tray-class-median logic from anchors.build_anchor_ruleset.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl import features as featmod
from tomato_fl.anchors import consistent_features, per_tray_feature_auc
from tomato_fl.sdaap.corpus import DEFAULT_CORPUS, build_retrieval_docs, load_corpus
from tomato_fl.sdaap.index_bridge import (IndexSpec, compute_new_columns,
                                          finalize_candidates)
from tomato_fl.sdaap.rag import RagResult, sdaap_query
from tomato_fl.sdaap.retrieval import TfidfRetriever


# ---------------------------------------------------------------------------
# stage 1: RAG (run once, cache to JSON)
# ---------------------------------------------------------------------------
def run_rag(need: str, corpus_path: str = DEFAULT_CORPUS, llm1=None, llm2=None,
            mock: bool = False, fewshot: Optional[Sequence[str]] = None) -> RagResult:
    papers = load_corpus(corpus_path)
    retriever = TfidfRetriever(build_retrieval_docs(papers))
    return sdaap_query(need, papers, retriever, llm1=llm1, llm2=llm2, mock=mock, fewshot=fewshot)


def save_rag(rag: RagResult, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(asdict(rag), fh, indent=2)


def load_rag(path: str) -> RagResult:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    return RagResult(need=d["need"], entities=d.get("entities", {}),
                     retrieved=d.get("retrieved", []), techniques=d.get("techniques", []),
                     raw_indices=d.get("raw_indices", []), provenance=d.get("provenance", {}))


# ---------------------------------------------------------------------------
# feature plan: RAG recommendations -> computable candidate basis
# ---------------------------------------------------------------------------
def build_feature_plan(rag: RagResult, wavelengths: Sequence[float]):
    """-> (candidate_names, new_specs, meanings, dropped, all_specs)."""
    specs, dropped = finalize_candidates(rag.raw_indices, wavelengths, rag.techniques)
    candidate_names = [s.name for s in specs]
    new_specs = [s for s in specs if s.kind == "new"]
    meanings = {s.name: s.meaning for s in specs}
    return candidate_names, new_specs, meanings, dropped, specs


# ---------------------------------------------------------------------------
# stage 2: transfer-safety gate + CoT worked-example templating (per fold)
# ---------------------------------------------------------------------------
def derive_threshold(feature: str, dual_train: Dict[str, Tuple[np.ndarray, np.ndarray]],
                     names: Sequence[str]) -> Tuple[float, bool, float, float]:
    """(threshold, diseased_is_high, made_up_diseased_value, class_gap).

    threshold = median over trays of the per-tray (diseased-median, healthy-median)
    midpoint; direction = sign of median(diseased)-median(healthy). Mirrors
    anchors.build_anchor_ruleset. made_up value sits half a class-gap into the
    diseased side so the worked example lands solidly on 'diseased'."""
    col = list(names).index(feature)
    thrs, dirs, gaps = [], [], []
    for _t, (F, y) in dual_train.items():
        y = np.asarray(y)
        if len(set(y.tolist())) < 2:
            continue
        x = F[:, col]
        md, mh = np.median(x[y == 1]), np.median(x[y == 0])
        thrs.append((md + mh) / 2.0)
        dirs.append(np.sign(md - mh))
        gaps.append(abs(md - mh))
    if not thrs:
        return 0.0, True, 0.0, 0.0
    thr = float(np.median(thrs))
    diseased_is_high = bool(np.sign(sum(dirs)) >= 0)
    gap = float(np.median(gaps)) if gaps else 0.0
    if gap <= 0:   # zero class-gap: keep the made-up value STRICTLY on the diseased side so the
        gap = abs(thr) * 0.1 + 1e-3   # worked example never renders a false 'X > X => diseased'
    made_up = thr + (gap / 2.0 if diseased_is_high else -gap / 2.0)
    return thr, diseased_is_high, float(made_up), gap


def build_worked_example(name: str, meaning: str, threshold: float,
                         diseased_is_high: bool, made_up: float, sigfigs: int = 3,
                         labels: Tuple[str, str] = ("healthy", "diseased")) -> str:
    """A fully worked CALCULATION example for one index, in EITHER direction — the dynamic,
    literature-derived analogue of insight_prompt._WORKED_CALC_EXAMPLE. `labels`=(neg, pos) so
    composition targets read low_fat/high_fat instead of healthy/diseased."""
    pos = labels[1]
    v = featmod._round_sig(made_up, sigfigs)
    t = featmod._round_sig(threshold, sigfigs)
    if diseased_is_high:
        cmp = f"{v} > {t}"
        side = "above"
        rule = f"{name} > {t} -> {pos}"
        why = f"{name} {v} exceeds the ~{t} {pos} threshold."
    else:
        cmp = f"{v} < {t}"
        side = "below"
        rule = f"{name} <= {t} -> {pos}"
        why = f"{name} {v} is below the ~{t} {pos} threshold."
    return (f"WORKED CALCULATION EXAMPLE for {name} (illustrative — a made-up sample):\n"
            f"Suppose this sample's {name} = {v}. {name} = {meaning}. Across the training "
            f"sites, {pos} samples sit {side} about {t}. So: {cmp} => this sample points "
            f"toward {pos.upper()}. Written out:\n"
            f"CALCULATION:\n"
            f"- {name} = {v} ({meaning}); threshold {t}; {cmp} => {pos}\n"
            f"LABEL: {pos}\n"
            f"RULES:\n"
            f"- {rule}\n"
            f"WHY: {why}")


def gate_flagged_inverters(rag_path: str, *, min_margin: float = 0.05) -> List[str]:
    """Names of RAG-recommended indices whose cross-tray AUC-SIGN INVERTS on the current federation
    (the transfer gate flags them 'inverted/inconsistent') — the evidence-based AVOID signal for the
    discovery prompt (#8, docs/12 §7.7). 0-API (cached RAG + pure-numpy gate). MONOTONE by contract:
    it returns ONLY inverters, so the caller can append them to the avoid-list and never re-list a
    surviving index FORM (which would invite rediscoveries / anchor the generator on generic
    vegetation-index priors that R42/R30/R40 show the LLM ignores)."""
    from tomato_fl.domain import SDAAPDomain
    from tomato_fl.evaluation import _core_matrix
    dom = SDAAPDomain(rag_path)
    F, names, subset, _Fc, y, groups, _ci = _core_matrix(dom)
    train_idx = {t: np.where(groups == t)[0] for t in sorted(set(groups.tolist()))}
    _surv, _we, _thr, report = gate_and_template(subset, F, y, names, train_idx, dom.meanings(),
                                                 min_margin=min_margin)
    return [r["feature"] for r in report if r["verdict"] != "survived"]


def augment_avoid_list(base: str, inverters: Sequence[str], catalogued: Sequence[str]
                       ) -> Tuple[str, List[str]]:
    """Pure MONOTONE augmentation of the discovery prompt's avoid-slot (#8): append every
    gate-flagged inverter that is NOT already catalogued (and not already in ``base``) to ``base``.
    Returns ``(new_avoid_string, added_names)``. It can ONLY expand the avoid-list — never remove a
    name and never add a copyable index MENU — so it cannot introduce rediscoveries."""
    have = {n.strip().lower() for n in base.split(",") if n.strip()}
    cat_lower = {c.strip().lower() for c in catalogued}
    added = []
    for n in inverters:
        key = n.strip().lower()
        if key and key not in have and key not in cat_lower:
            have.add(key)
            added.append(n.strip())
    new = base + (", " + ", ".join(added) if added else "")
    return new, added


def gate_and_template(candidate_subset: Sequence[str], F: np.ndarray, y: np.ndarray,
                      names: Sequence[str], train_idx: Dict[str, np.ndarray],
                      meanings: Dict[str, str], min_margin: float = 0.05,
                      labels: Tuple[str, str] = ("healthy", "diseased")
                      ) -> Tuple[List[str], Optional[str], Dict[str, dict], List[dict]]:
    """Gate candidates through cross-tray AUC-sign consistency, then template one CoT
    worked-example per survivor. Returns (survivors, worked_example_block, thresholds, report).

    `report` records EVERY candidate's per-tray AUC and verdict (survived / inverted) so
    the literature->gate story is auditable. worked_example_block is None if no survivor."""
    y = np.asarray(y)
    dual_train = {t: (F[idx], y[idx]) for t, idx in train_idx.items()
                  if len(idx) > 0 and len(set(y[idx].tolist())) == 2}
    candidate_subset = [f for f in candidate_subset if f in names]
    if not dual_train or not candidate_subset:
        return list(candidate_subset), None, {}, []

    survivors = consistent_features(dual_train, names, candidate_subset, min_margin=min_margin)
    aucs = {t: per_tray_feature_auc(Fd, yd, names, candidate_subset)
            for t, (Fd, yd) in dual_train.items()}
    report: List[dict] = []
    for f in candidate_subset:
        report.append({"feature": f, "verdict": "survived" if f in survivors else "inverted/inconsistent",
                       "per_tray_auc": {t: round(float(aucs[t][f]), 3) for t in aucs}})

    blocks, thresholds = [], {}
    for f in survivors:
        thr, dhi, made_up, gap = derive_threshold(f, dual_train, names)
        blocks.append(build_worked_example(f, meanings.get(f, "(scalar feature)"), thr, dhi, made_up, labels=labels))
        thresholds[f] = {"threshold": round(thr, 6), "diseased_is_high": dhi}
    worked_example = "\n\n".join(blocks) if blocks else None
    return survivors, worked_example, thresholds, report
