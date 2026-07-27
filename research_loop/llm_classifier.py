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


#: Models that emit separate reasoning tokens before `content`. With too small a `max_tokens` the
#: reply comes back EMPTY, `_parse_probs` returns {}, every row falls back to 0.5, and the result
#: is indistinguishable from "the model cannot classify". Substring-matched against the model id.
#: Widen this before pointing the ladder (A6) at any new model. `parse_rate` is the tell.
_REASONING_HINTS = ("oss", "nemotron", "qwq", "deepseek-r1", "-r1", "thinking", "reason")

#: MEASURED, not guessed. gpt-oss-120b needs ~13,551 completion tokens to answer a 16-question
#: batch -- almost all of it reasoning. The previous budget was 6000, i.e. LESS THAN HALF, so the
#: model hit `finish_reason: "length"` mid-reasoning and returned EMPTY content. Every row then
#: fell back to p=0.5 and scored class 0, which on milk's 20%-positive target manufactures
#: acc ~= 0.80 and AUC ~= 0.50 -- exactly the published 0.7578 / 0.5291. The headline Claim-A
#: numbers were measuring a truncated response, not a classification attempt. See R98.
#: Verified: 6000 -> content_len 0; 16000 -> finish "stop", 13551 tokens, all 16 answers present.
REASONING_MAX_TOKENS = 20000
NONREASONING_MAX_TOKENS = 1500


def is_reasoning_model(model):
    m = str(model).lower()
    return any(h in m for h in _REASONING_HINTS)


def _build_prompt(k_feats, pos, neg, Ztr, ytr, shot, Zte, te_idx, row_str):
    """The ICL prompt. Shared by the cold and in-fed paths so they cannot drift apart.

    NOTE the demo lines are `EX: <features> -> <label>`; models imitate that shape and answer
    `Qi: <features> -> p`, which is why `_ANSWER_RE` accepts the arrow form.
    """
    ex = "\n".join("EX: %s -> %d" % (row_str(Ztr[s]), int(ytr[s])) for s in shot)
    q = "\n".join("Q%d: %s" % (i, row_str(Zte[j])) for i, j in enumerate(te_idx))
    return (f"You are a spectroscopy classifier. Each sample is described by {k_feats} standardized "
            f"spectral features f1..f{k_feats}. Class 1 = {pos}; class 0 = {neg}. Learn the pattern "
            f"from these labeled examples:\n{ex}\n\nNow, for each Q line below, output exactly "
            f"'Qi: p' where p = P(class=1) in [0,1] — one per line, NO other text:\n{q}")


def llm_icl_infed(task, F, y, g, feat_names, model, k_feats=10, k_shot=10, seed=0,
                  batch=16, max_batches=None, paired_head="logistic_l2", labels=None):
    """IN-FEDERATION in-context classification (A3) — the cell that did not exist.

    `llm_icl_cold` hard-coded `infed_acc/infed_auc = None` and there was NO in-fed LLM path anywhere
    in the repo, so every reproducible LLM-as-classifier number was cold-LOTO only. Combined with
    R47/R49 being unverifiable (their LUMIR-repro artifacts are absent), Claim A's "at either
    protocol" rested on nothing checkable. This closes that.

    The split is `sweep.infed`'s per-client stratified 70/30 mask, reused verbatim so the LLM and
    the classical heads are scored on the same protocol. Test rows are batched across calls because
    a single prompt holding ~367 milk rows would blow the token budget and silently truncate --
    which `parse_rate` would then report as a model failure.
    """
    from tomato_fl.black_box_llm import BlackBoxLLM
    reasoning = is_reasoning_model(model)
    llm = BlackBoxLLM(mock=False, model=model, temperature=0.0,
                      max_tokens=REASONING_MAX_TOKENS if reasoning else NONREASONING_MAX_TOKENS,
                      timeout=600 if reasoning else 90)
    pos, neg = labels or _LABELS.get(task, ("class 1", "class 0"))
    rng = np.random.default_rng(seed)

    # --- sweep.infed's mask, verbatim: per-client, per-class, stratified 30% held out ---
    te_mask = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te_mask[rng.choice(idx, max(1, int(round(0.3 * len(idx)))), replace=False)] = True
    tr = ~te_mask

    Ftr, ytr, Fte, yte = F[tr], y[tr], F[te_mask], y[te_mask]
    aucs = np.array([abs(feature_auc(Ftr[:, j], ytr) - 0.5) for j in range(F.shape[1])])
    top = np.argsort(-aucs)[:k_feats]
    mu, sd = Ftr[:, top].mean(0), Ftr[:, top].std(0) + 1e-9
    Ztr, Zte = (Ftr[:, top] - mu) / sd, (Fte[:, top] - mu) / sd

    i0, i1 = np.where(ytr == 0)[0], np.where(ytr == 1)[0]
    shot = np.concatenate([rng.choice(i0, min(k_shot // 2, len(i0)), replace=False),
                           rng.choice(i1, min(k_shot // 2, len(i1)), replace=False)])

    def row_str(z):
        return ", ".join("f%d=%.2f" % (i + 1, z[i]) for i in range(len(z)))

    order = rng.permutation(len(yte))
    batches = [order[i:i + batch] for i in range(0, len(order), batch)]
    if max_batches:
        batches = batches[:max_batches]

    P, T, batch_log = [], [], []
    n_asked = n_parsed = n_api_errors = 0
    for bi, te_idx in enumerate(batches):
        prompt = _build_prompt(k_feats, pos, neg, Ztr, ytr, shot, Zte, te_idx, row_str)
        try:
            txt = llm.complete(prompt)
            api_error = None
        except Exception as exc:
            txt, api_error = "", "%s: %s" % (type(exc).__name__, exc)
            n_api_errors += 1
        probs = _parse_probs(txt, len(te_idx))
        n_asked += len(te_idx); n_parsed += len(probs)
        batch_log.append({"batch": bi, "n_asked": int(len(te_idx)), "n_parsed": int(len(probs)),
                          "parse_rate": round(len(probs) / max(len(te_idx), 1), 4),
                          "api_error": api_error, "reply_head": (txt or "")[:300]})
        for i, j in enumerate(te_idx):
            P.append(float(probs.get(i, 0.5))); T.append(int(yte[j]))

    T, P = np.array(T), np.array(P)
    acc = float(accuracy_score(T, (P > 0.5).astype(int)))
    try:
        auc = float(roc_auc_score(T, P)) if len(np.unique(T)) == 2 else float("nan")
    except Exception:
        auc = float("nan")

    out = {"classifier": "llm_icl_infed", "family": "LLM", "protocol": "in-fed (per-client 70/30)",
           "infed_acc": round(acc, 4), "infed_auc": round(auc, 4),
           "cold_acc": None, "cold_auc": None,
           "model": str(model), "seed": int(seed), "reasoning_model": bool(reasoning),
           "k_feats": int(k_feats), "k_shot": int(k_shot), "batch": int(batch),
           "n_classified": int(len(T)), "n_test_total": int(te_mask.sum()),
           "n_asked": int(n_asked), "n_parsed": int(n_parsed),
           "n_fallback": int(n_asked - n_parsed),
           "parse_rate": round(n_parsed / max(n_asked, 1), 4),
           "n_api_errors": int(n_api_errors), "llm_calls": int(llm.n_calls),
           "majority_baseline": round(float(max(np.mean(T), 1 - np.mean(T))), 4),
           "batches": batch_log}

    if paired_head:
        from research_loop.sweep import _fit_score, make_classifiers
        rows = np.concatenate(batches) if batches else np.array([], int)
        try:
            _, sc = _fit_score(make_classifiers(seed)[paired_head], paired_head,
                               Ztr, ytr, Zte[rows])
            sc = np.asarray(sc, float)
            pc_acc = float(accuracy_score(T, (sc > 0.5).astype(int)))
            pc_auc = float(roc_auc_score(T, sc)) if len(np.unique(T)) == 2 else float("nan")
            out.update({"paired_head": paired_head,
                        "paired_head_acc": round(pc_acc, 4), "paired_head_auc": round(pc_auc, 4),
                        "paired_delta_acc": round(acc - pc_acc, 4)})
        except Exception as exc:
            out["paired_head_error"] = str(exc)[:200]
    return out


def llm_icl_cold(task, F, y, g, feat_names, model, k_feats=10, k_shot=10, n_per_fold=16, seed=0,
                 paired_head="logistic_l2"):
    """Bounded few-shot in-context classification, cold-LOTO.

    `paired_head` (A2) fits a classical head on the SAME training rows and scores it on the SAME
    bounded test subset the LLM sees. Without it the published table compared the LLM at
    n_per_fold=16 rows x 1 seed against classical heads at FULL folds x 5 seeds -- the repo's own
    inventory flags those rows as "not sample-comparable". Set to None to disable.
    """
    from tomato_fl.black_box_llm import BlackBoxLLM
    reasoning = is_reasoning_model(model)
    llm = BlackBoxLLM(mock=False, model=model, temperature=0.0,
                      max_tokens=REASONING_MAX_TOKENS if reasoning else NONREASONING_MAX_TOKENS,
                      timeout=600 if reasoning else 90)
    pos, neg = _LABELS.get(task, ("class 1", "class 0"))
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    rng = np.random.default_rng(seed)
    P, T = [], []
    PC = []                                  # paired classical scores on the IDENTICAL rows (A2)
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
                         "parse_rate": round(len(probs) / max(len(te_idx), 1), 4),
                         "api_error": api_error, "reply_head": (txt or "")[:400]})
        for i, j in enumerate(te_idx):
            P.append(float(probs.get(i, 0.5))); T.append(int(yte[j]))

        # A2 -- the paired comparator. Same training rows, same k_feats columns, same standardization,
        # and crucially the same `te_idx` subset, so LLM vs classical is a like-for-like contest
        # rather than 16-rows-1-seed against full-folds-5-seeds.
        if paired_head:
            from research_loop.sweep import _fit_score, make_classifiers
            try:
                _, sc = _fit_score(make_classifiers(seed)[paired_head], paired_head,
                                   Ztr, ytr, Zte[te_idx])
                PC.extend(np.asarray(sc, float).tolist())
            except Exception:
                PC.extend([0.5] * len(te_idx))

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
    out = {"classifier": "llm_icl_fewshot", "family": "LLM", "cold_acc": round(acc, 4),
           "cold_auc": round(auc, 4), "infed_acc": None, "infed_auc": None,
           "n_classified": int(len(T)), "llm_calls": int(llm.n_calls),
           "model": str(model), "seed": int(seed), "reasoning_model": bool(reasoning),
           "k_feats": int(k_feats), "k_shot": int(k_shot), "n_per_fold": int(n_per_fold),
           "n_asked": int(n_asked), "n_parsed": int(n_parsed),
           "n_fallback": int(n_asked - n_parsed),
           "parse_rate": round(n_parsed / max(n_asked, 1), 4),
           "n_api_errors": int(n_api_errors),
           "folds": fold_log}

    # A2: the paired classical head, scored on the IDENTICAL rows. `paired_*` is the only
    # like-for-like comparison in this artifact -- the classical rows elsewhere in the table use
    # full folds and 5 seeds and are NOT sample-comparable to the LLM row.
    if paired_head and len(PC) == len(T):
        PCa = np.array(PC)
        pc_acc = float(accuracy_score(T, (PCa > 0.5).astype(int)))
        try:
            pc_auc = float(roc_auc_score(T, PCa)) if len(np.unique(T)) == 2 else float("nan")
        except Exception:
            pc_auc = float("nan")
        # McNemar on the paired 0/1 correctness vectors: does the LLM differ from the head on the
        # SAME rows? b/c are the discordant counts (one right where the other is wrong).
        llm_ok = (np.array(P) > 0.5).astype(int) == T
        head_ok = (PCa > 0.5).astype(int) == T
        b = int(np.sum(llm_ok & ~head_ok))          # LLM right, head wrong
        c = int(np.sum(~llm_ok & head_ok))          # head right, LLM wrong
        try:
            from scipy.stats import binomtest
            p_val = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else float("nan")
        except Exception:
            p_val = float("nan")
        out.update({"paired_head": paired_head,
                    "paired_head_acc": round(pc_acc, 4), "paired_head_auc": round(pc_auc, 4),
                    "paired_delta_acc": round(acc - pc_acc, 4),
                    "mcnemar_b_llm_only_right": b, "mcnemar_c_head_only_right": c,
                    "mcnemar_p": (round(p_val, 6) if p_val == p_val else None)})
    return out
