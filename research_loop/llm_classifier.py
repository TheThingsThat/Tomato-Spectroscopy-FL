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


# The `Q` prefix is REQUIRED and the match is anchored to the start of a line.
#
# It was previously optional (`Q?`), which made the pattern match any `<digits><:|=><number>`
# ANYWHERE in the reply -- including the feature values of a row the model echoed back. That did
# not merely fail to parse, it assigned FEATURE VALUES as probabilities to the WRONG question
# indices while discarding the real answer:
#     "Q0: f1=-0.53, f2=0.91, f3=0.20 -> 0.8"  ->  {2: 0.91, 3: 0.2}
# Reasoning models restate rows routinely, so this was live. See tests/test_llm_classifier_parse.py.
#
# The value alternatives admit only [0,1] (`1`, `1.0`, `0`, `0.83`, `.75`); the trailing lookahead
# stops `1.5` from being read as `1`.
# Two answer shapes are accepted, both anchored to the start of a line:
#   canonical  "Q0: 0.8"                              -- what the prompt asks for
#   arrow      "Q0: f1=-0.53, f2=0.91 -> 0.8"         -- what the prompt's own demos TEACH
# The few-shot block is rendered as `EX: <features> -> <label>`, so a model that imitates the
# demonstrated format answers with the row restated and the probability after an arrow. That is
# prompt-induced, not misbehaviour, and the answer is unambiguous because the arrow marks it.
# A restated row with NO arrow and no leading value stays unparsed on purpose -- guessing "the
# last number on the line" would reintroduce exactly the feature-value-as-probability corruption
# this pattern exists to prevent.
_ANSWER_RE = re.compile(
    r'^[ \t]*Q(\d+)[ \t]*[:=][ \t]*(?:[^\n]*?(?:->|=>)[ \t]*)?'
    r'(1(?:\.0+)?|0(?:\.\d+)?|\.\d+)(?![\d.])',
    re.MULTILINE)


def _parse_probs(text, n):
    """Parse `Qi: p` answers out of an LLM reply.

    `n` is the number of questions asked; indices outside `[0, n)` are DROPPED (the argument was
    previously accepted and ignored, so a hallucinated `Q99` silently entered the results). A
    duplicated index keeps the LAST value, so a model that drafts and then revises is scored on
    its final answer.
    """
    out = {}
    for m in _ANSWER_RE.finditer(text or ""):
        i = int(m.group(1))
        if 0 <= i < n:
            out[i] = float(m.group(2))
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
    n_asked = n_parsed = n_api_errors = 0
    fold_log = []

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
        # An API failure and an unparseable reply both used to collapse to txt="" and were
        # indistinguishable in the output. Record which happened -- an all-0.5 fold caused by a
        # dead endpoint is not evidence about the model's ability to classify.
        try:
            txt = llm.complete(prompt)
            api_error = None
        except Exception as exc:
            txt, api_error = "", "%s: %s" % (type(exc).__name__, exc)
            n_api_errors += 1
        probs = _parse_probs(txt, len(te_idx))
        n_asked += len(te_idx)
        n_parsed += len(probs)
        fold_log.append({"client": str(h), "n_asked": int(len(te_idx)), "n_parsed": int(len(probs)),
                         "api_error": api_error, "reply_head": (txt or "")[:400]})
        for i, j in enumerate(te_idx):
            P.append(float(probs.get(i, 0.5))); T.append(int(yte[j]))

    T = np.array(T); P = np.array(P)
    acc = float(accuracy_score(T, (P > 0.5).astype(int)))
    try:
        auc = float(roc_auc_score(T, P)) if len(np.unique(T)) == 2 else float("nan")
    except Exception:
        auc = float("nan")
    # parse_rate is LOAD-BEARING: every unparsed row was scored at p=0.5, which counts as class 0.
    # On an imbalanced target that manufactures a plausible-looking accuracy at chance AUC, so a
    # low parse_rate means the number describes the parser, not the model. Never quote a result
    # from this function without reading parse_rate alongside it.
    return {"classifier": "llm_icl_fewshot", "family": "LLM", "cold_acc": round(acc, 4),
            "cold_auc": round(auc, 4), "infed_acc": None, "infed_auc": None,
            "n_classified": int(len(T)), "llm_calls": int(llm.n_calls),
            "model": str(model), "seed": int(seed),
            "k_feats": int(k_feats), "k_shot": int(k_shot), "n_per_fold": int(n_per_fold),
            "n_asked": int(n_asked), "n_parsed": int(n_parsed),
            "n_fallback": int(n_asked - n_parsed),
            "parse_rate": round(n_parsed / max(n_asked, 1), 4),
            "n_api_errors": int(n_api_errors),
            "folds": fold_log}
