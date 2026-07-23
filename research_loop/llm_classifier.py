"""Bounded LLM-as-classifier: few-shot in-context classification on the LLM-generated feature values.

The md's "LLM-based classifier" arm. For each cold fold we pick the top-k most discriminative LLM
features (by TRAIN univariate AUC), standardize with TRAIN stats (leakage-clean), give the model k_shot
labeled TRAIN examples, and ask it to output P(class=1) for a bounded batch of TEST rows in ONE call
(≈ 1 call/fold → ≤ ~8 calls total). Temp 0 for classification stability.

Prior (Thesis B, R47/R49/R67): the LLM is representation-bound and its in-context numeric classification
collapses toward chance/weak. This measures it honestly on a bounded subset.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from tomato_fl.discovery.stats import feature_auc

_LABELS = {"milk": ("mastitis (elevated somatic cell count)", "healthy"),
           "tomato": ("diseased (bacterial spot)", "healthy")}


def _parse_probs(text, n):
    out = {}
    for m in re.finditer(r'Q?(\d+)\s*[:=]\s*([01](?:\.\d+)?|0?\.\d+)', text):
        i = int(m.group(1))
        try:
            out[i] = float(m.group(2))
        except ValueError:
            pass
    return out


def llm_icl_cold(task, F, y, g, feat_names, model, k_feats=10, k_shot=10, n_per_fold=16, seed=0):
    from tomato_fl.black_box_llm import BlackBoxLLM
    llm = BlackBoxLLM(mock=False, model=model, temperature=0.0,
                      max_tokens=6000 if "oss" in model.lower() else 1500,
                      timeout=150 if "oss" in model.lower() else 90)
    pos, neg = _LABELS.get(task, ("class 1", "class 0"))
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    rng = np.random.default_rng(seed)
    P, T = [], []

    def row_str(z):
        return ", ".join("f%d=%.2f" % (i + 1, z[i]) for i in range(len(z)))

    for h in dual:
        tr, te = g != h, g == h
        Ftr, ytr, Fte, yte = F[tr], y[tr], F[te], y[te]
        aucs = np.array([abs(feature_auc(Ftr[:, j], ytr) - 0.5) for j in range(F.shape[1])])
        top = np.argsort(-aucs)[:k_feats]
        mu, sd = Ftr[:, top].mean(0), Ftr[:, top].std(0) + 1e-9
        Ztr = (Ftr[:, top] - mu) / sd
        Zte = (Fte[:, top] - mu) / sd
        i0, i1 = np.where(ytr == 0)[0], np.where(ytr == 1)[0]
        shot = np.concatenate([rng.choice(i0, min(k_shot // 2, len(i0)), replace=False),
                               rng.choice(i1, min(k_shot // 2, len(i1)), replace=False)])
        te_idx = np.arange(len(yte))
        if len(te_idx) > n_per_fold:
            te_idx = rng.choice(te_idx, n_per_fold, replace=False)
        ex = "\n".join("EX: %s -> %d" % (row_str(Ztr[s]), int(ytr[s])) for s in shot)
        q = "\n".join("Q%d: %s" % (i, row_str(Zte[j])) for i, j in enumerate(te_idx))
        prompt = (f"You are a spectroscopy classifier. Each sample is described by {k_feats} standardized "
                  f"spectral features f1..f{k_feats}. Class 1 = {pos}; class 0 = {neg}. Learn the pattern "
                  f"from these labeled examples:\n{ex}\n\nNow, for each Q line below, output exactly "
                  f"'Qi: p' where p = P(class=1) in [0,1] — one per line, NO other text:\n{q}")
        try:
            txt = llm.complete(prompt)
        except Exception:
            txt = ""
        probs = _parse_probs(txt, len(te_idx))
        for i, j in enumerate(te_idx):
            P.append(float(probs.get(i, 0.5))); T.append(int(yte[j]))

    T = np.array(T); P = np.array(P)
    acc = float(accuracy_score(T, (P > 0.5).astype(int)))
    try:
        auc = float(roc_auc_score(T, P)) if len(np.unique(T)) == 2 else float("nan")
    except Exception:
        auc = float("nan")
    return {"classifier": "llm_icl_fewshot", "family": "LLM", "cold_acc": round(acc, 4),
            "cold_auc": round(auc, 4), "infed_acc": None, "infed_auc": None,
            "n_classified": int(len(T)), "llm_calls": int(llm.n_calls)}
