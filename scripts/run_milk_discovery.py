"""Run the LLM feature-discovery pipeline on MILK MASTITIS (SCC>200) — a second modality and a
near-NULL task (NIR has no somatic-cell band; ~0.70 AUC ceiling, R32/R34/R36). Good null test:
the discovered features should land at the ceiling, not beat the known milk NIR features.

Head fixed = standardised balanced L2 logistic; metric = AUC (mastitis is 20% positive).
Protocol = leave-one-WEEK-out (milk cold-transfer) + in-fed; novel discovery is per-fold on the
training weeks only (leakage-clean). Grounding is relaxed (require_grounded=False): the whole
960-1690 nm NIR window is chemically meaningful for milk, so we do not impose the tomato
chromophore table. Selection = top-fitness discovered programs (a full milk novelty gate would
need a milk catalogue; here we ask only "do the LLM features classify mastitis?").

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_milk_discovery.py [model]
"""

from __future__ import annotations

import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")   # LLM 'evidence' text may carry non-cp1252 chars (e.g. U+2011)
except Exception:
    pass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from tomato_fl import milk_features as mf
from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import MilkNIRDomain
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.program import column
from tomato_fl.paths import MILK_CSV as CSV
from tomato_fl import llm_budget as LB


TASK = "distinguish milk with MASTITIS (elevated somatic cell count, SCC>200) from healthy milk"
MODALITY = "milk NIR transmittance spectra (960-1690 nm)"
PHYSICS = ("In this NIR window the main absorptions are: fat C-H overtones ~1210 nm & ~1400 nm; "
           "water O-H ~1450 nm; protein N-H and lactose O-H combination bands ~1500-1600 nm; the "
           "960-1060 nm 2nd/3rd-overtone region. CRUCIAL: somatic cells (the mastitis marker) have "
           "NO direct molecular absorption band in NIR, so mastitis is inferable ONLY indirectly "
           "via subtle composition/scattering shifts (elevated chloride & protein, altered fat "
           "globule scattering, lowered lactose) - expect a weak signal.")


def logistic_auc(Ftr, ytr, Fte, yte):
    if Ftr.shape[1] == 0 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Ftr), ytr)
    return float(roc_auc_score(yte, clf.predict_proba(sc.transform(Fte))[:, 1]))


def infed_masks(y, groups, seed=0, test_frac=0.3):
    rng = np.random.default_rng(seed)
    test = np.zeros(len(y), dtype=bool)
    for g in np.unique(groups):
        for c in (0, 1):
            idx = np.where((groups == g) & (y == c))[0]
            if len(idx):
                test[rng.choice(idx, size=max(1, int(round(test_frac * len(idx)))), replace=False)] = True
    return ~test, test


def _cols(progs, X, wl):
    return (np.column_stack([column(p, X, wl) for p in progs]) if progs
            else np.zeros((X.shape[0], 0)))


def discover_milk(Xtr, wl, ytr, gtr, operator, cfg):
    disc = evolve(Xtr, wl, ytr, gtr, operator=operator, config=cfg, top_k=12)
    return [d.program for d in disc]                 # top-fitness (no milk novelty gate)


def generate_sdaap_scc(llm, X, wl, target="SCC", k=8, n_max=8):
    """FULL SDAAP+LLM feature generation for the known arm, de-hardcoded prompt (~1 LLM call):
    TF-IDF retrieve milk-NIR literature -> inject as context -> LLM proposes SCC index specs (each
    with an 'evidence' line) -> validate/range-check. Returns (MilkFeature specs, provenance dict)."""
    from tomato_fl import milk_index_proposer as mip
    from tomato_fl.sdaap.rag import _extract_json
    lo, hi = float(np.min(wl)), float(np.max(wl))
    retrieved = mip.retrieve_milk_context(target, k=k)                     # TF-IDF top-k paper snippets
    context = "\n\n".join("[%d] %s" % (i + 1, d) for i, d in enumerate(retrieved))
    prompt = mip._prompt([], target, n_max, context=context, allow_bands=True, wl_range=(lo, hi))
    reply = llm.complete(prompt)
    parsed = _extract_json(reply) or {}
    raw = parsed.get("indices", []) if isinstance(parsed, dict) else []
    used = set(mf.FEATURE_NAMES)
    feats = [v for v in (mip.validate_index_dict(d, used, wl_range=(lo, hi), allow_bands=True)
                         for d in raw) if v]
    prov = {"target": target, "query": mip._MILK_QUERIES.get(target), "k_retrieved": len(retrieved),
            "retrieved_docs": retrieved, "prompt": prompt, "raw_reply": reply,
            "n_raw_proposals": len(raw), "n_validated": len(feats), "features": feats}
    return mf.from_bank(feats), prov


def main(model="gpt-oss-120b", seed=0, central=False, sdaap=False, fresh_sdaap=False):
    dom = MilkNIRDomain(CSV, group="SET", target="SCC", scc_thresh=200.0, feature_mode="named")
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)

    # LLM is SHARED by the (optional) FRESH SDAAP proposal AND the novel-feature discovery
    llm = None
    if model and model != "mock":
        from tomato_fl.black_box_llm import BlackBoxLLM
        reasoning = LB.is_reasoning_model(model)
        llm = BlackBoxLLM(mock=False, model=model, temperature=0.8,
                          max_tokens=LB.REASONING_MAX_TOKENS if reasoning else 2000, timeout=LB.REASONING_TIMEOUT if reasoning else 90)

    # --- known / literature arm ---
    Fk, knames = dom.compute_features(X, meta)       # 15 HARDCODED literature MILK_FEATURES (default)
    known_source = "hardcoded_MILK_FEATURES(%d)" % Fk.shape[1]
    avoid_names = ", ".join(mf.FEATURE_NAMES)
    sdaap_prov = None
    if sdaap:  # known arm = SDAAP-retrieved SCC features; NO hardcoded MILK_FEATURES
        if fresh_sdaap and llm is not None:          # FULL live pipeline: TF-IDF retrieve -> LLM propose
            scc_specs, sdaap_prov = generate_sdaap_scc(llm, X, wl)
            known_source = "sdaap_SCC_FRESH_live(%d)" % len(scc_specs)
        else:                                        # cached bank
            bank = json.load(open(os.path.abspath(os.path.join(
                os.path.dirname(__file__), "..", "00_eda", "milk_sdaap_bank.json"))))
            scc_specs = mf.from_bank(bank["SCC"])
            known_source = "sdaap_SCC_cached(%d)" % len(scc_specs)
        Fk, knames = mf.compute_milk_feature_matrix(X, wl, scc_specs)
        avoid_names = ", ".join(knames)              # LLM avoids the SDAAP names, not the hardcoded ones
    Fb, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")

    # --- novel-feature discovery operator (same shared llm) ---
    operator = None
    cfg = DiscoveryConfig(generations=6, require_grounded=False, seed=seed)
    if llm is not None:
        from tomato_fl.discovery.llm_operator import LLMOperator
        operator = LLMOperator(llm, task=TASK, modality=MODALITY, physics=PHYSICS,
                               avoid_names=avoid_names)
        cfg = DiscoveryConfig(n_islands=2, pop=6, generations=1, require_grounded=False, seed=seed)

    weeks = sorted(np.unique(groups).tolist())
    arms = ("raw", "bspline", "known_milk", "novel_llm")

    tr, te = infed_masks(y, groups, seed=seed)
    prog_if = discover_milk(X[tr], wl, y[tr], groups[tr], operator, cfg)
    Rif = {"raw": X, "bspline": Fb, "known_milk": Fk, "novel_llm": _cols(prog_if, X, wl)}
    infed = {a: logistic_auc(Rif[a][tr], y[tr], Rif[a][te], y[te]) for a in arms}

    if central:
        # CENTRALIZED: one pooled in-federation discovery + split only, NO leave-one-week-out folds
        # (drops ~36 gpt-oss calls -> ~4). cold left null; this is the fast interim run.
        cold_mean = {a: None for a in arms}
        n_novel = [len(prog_if)]
    else:
        cold = {a: [] for a in arms}
        n_novel = []
        # Progress per fold. The first print used to be AFTER the whole loop, so a run that died
        # mid-way left a 0-byte log and no way to tell how far it got -- which is exactly what
        # happened on the first B9 attempt.
        print("cold-transfer: %d leave-one-week-out folds, ~%d LLM calls total"
              % (len(weeks), len(weeks) * 4), flush=True)
        for fi, held in enumerate(weeks, 1):
            m_tr, m_te = groups != held, groups == held
            progs = discover_milk(X[m_tr], wl, y[m_tr], groups[m_tr], operator, cfg)
            n_novel.append(len(progs))
            print("  fold %d/%d  held=%s  n_novel=%d  (llm_calls so far: %s)"
                  % (fi, len(weeks), held, len(progs),
                     getattr(llm, "n_calls", "n/a")), flush=True)
            Rf = {"raw": X, "bspline": Fb, "known_milk": Fk, "novel_llm": _cols(progs, X, wl)}
            for a in arms:
                auc = logistic_auc(Rf[a][m_tr], y[m_tr], Rf[a][m_te], y[m_te])
                if auc is not None:
                    cold[a].append(auc)
        cold_mean = {a: round(float(np.mean(cold[a])), 3) for a in arms}

    summary = {"seed": seed, "model": (llm.model if llm else "mock"), "task": "milk mastitis SCC>200",
               "central": central, "sdaap": sdaap, "fresh_sdaap": fresh_sdaap,
               "known_source": known_source, "known_features": list(knames),
               "metric": "AUC", "head": "balanced L2 logistic",
               "infed": {a: round(infed[a], 3) for a in arms},
               "cold_mean_leave_one_week_out": cold_mean, "avg_n_novel": float(np.mean(n_novel)),
               "llm_query_calls": (llm.n_calls if llm else 0)}
    tag = ("_sdaap_fresh" if fresh_sdaap else "_sdaap") if sdaap else ""
    seed_sfx = ("_s%d" % seed) if fresh_sdaap else ""    # per-seed files so multi-seed runs don't clobber
    fname = (("milk_discovery_central%s%s.json" % (tag, seed_sfx)) if central
             else ("milk_discovery%s%s.json" % (tag, seed_sfx)))
    out = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "00_eda", fname))
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    prov_out = None
    if sdaap_prov is not None:                        # FULL provenance: query, retrieved docs, prompt, reply, evidence
        prov_out = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "00_eda",
                                                "milk_sdaap_scc_provenance%s.json" % seed_sfx))
        with open(prov_out, "w") as f:
            json.dump(sdaap_prov, f, indent=2, default=str)

    mode = "CENTRALIZED (pooled in-fed only)" if central else "federated (in-fed + leave-one-week-out)"
    print("=== Milk MASTITIS feature discovery (%s, AUC), model=%s ===" % (mode, llm.model if llm else "mock"))
    print("near-null task: NIR has no somatic-cell band -> ~0.70 AUC ceiling. novel arm: %d LLM calls"
          % (llm.n_calls if llm else 0))
    print("known arm = %s%s\n" % (known_source, "  [SDAAP-RETRIEVED, no hardcoded bank]" if sdaap else ""))
    disp = {"known_milk": ("known_sdaap" if sdaap else "known_milk")}
    print("representation        in-fed AUC   cold (leave-one-week-out) mean AUC")
    for a in arms:
        print("  %-18s  %-11s  %s" % (disp.get(a, a), round(infed[a], 3) if infed[a] else None, cold_mean[a]))
    if sdaap_prov is not None:
        print("\n--- SDAAP+LLM known-arm provenance (de-hardcoded prompt, TF-IDF -> LLM) ---")
        print("retrieved (TF-IDF top-%d) for query %r:" % (sdaap_prov["k_retrieved"], sdaap_prov["query"]))
        for i, d in enumerate(sdaap_prov["retrieved_docs"][:6], 1):
            print("  [%d] %s" % (i, " ".join(d.split())[:96]))
        print("LLM proposed %d -> %d validated features (each with cited 'evidence'):"
              % (sdaap_prov["n_raw_proposals"], sdaap_prov["n_validated"]))
        for ft in sdaap_prov["features"]:
            print("  %-32s %-22s %-16s ev: %s" % (ft["name"], ft["kind"], ft["bands_nm"],
                                                  (ft.get("evidence") or "")[:58]))
        print("full provenance ->", prov_out)
    print("\nJSON ->", out)
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    central = "central" in args
    sdaap = "sdaap" in args
    fresh_sdaap = ("fresh" in args) or ("live" in args)
    seed = next((int(a) for a in args if a.isdigit()), 0)
    m = next((a for a in args if a not in ("central", "sdaap", "fresh", "live") and not a.isdigit()),
             "gpt-oss-120b")
    main(model=m, central=central, sdaap=sdaap, fresh_sdaap=fresh_sdaap, seed=seed)
