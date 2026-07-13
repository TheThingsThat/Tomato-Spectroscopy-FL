"""Auto-CoT demonstration block for the client prompt.

Adapts amazon-science/auto-cot (Apache-2.0, vendored under third_party/auto-cot) to our
numeric spectral leaves. The four Auto-CoT steps, reimplemented natively (no
sentence-transformers — our leaves are already numeric vectors):

  1. cluster the client's OWN training leaves: KMeans on z-scored core-feature vectors;
  2. pick each cluster's leaf nearest the centroid (the representative "question");
  3. generate a reasoning chain for it via Zero-Shot-CoT ("think step by step") on the
     CLIENT llm — in mock mode via the deterministic mock_client_answer (0-API);
  4. keep only demos whose predicted label matches ground truth (we have labels; upstream
     does not), then assemble the surviving (leaf, reasoning, LABEL/RULES/WHY) into one
     prependable block.

Privacy-preserving: each client's demos are built only from its own training split. Built
ONCE per run (the caller invokes this before the round loop), so no cross-round caching.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.cluster import KMeans

from tomato_fl import features as featmod
from tomato_fl.insight_prompt import (VERBALIZER, build_insight_prompt, mock_client_answer,
                                      parse_classification)

def _zero_shot_cot_prompt(feats: Dict[str, float], subset: Sequence[str], sigfigs: int) -> str:
    """The classification prompt with the reasoning-FIRST (CoT) output contract, so the weak
    client emits its reasoning BEFORE the label (a cue after the strict contract is ignored)."""
    return build_insight_prompt(feats, subset, sigfigs=sigfigs, cot=True)


def build_cot_demo_block(Fc_train: np.ndarray, y_train: np.ndarray,
                         feats_by_row: List[Dict[str, float]], subset: Sequence[str],
                         client_llm, k: int, rng, mock: bool, seed: int = 0,
                         sigfigs: int = 3) -> str:
    """Cluster -> centroid representative -> zero-shot-CoT rationale -> label-correct filter
    -> assembled demo block. `Fc_train` (n,d) core-feature vectors align row-for-row with
    `feats_by_row` and `y_train`. Returns '' if no demo survives (caller falls back to
    baseline for that client)."""
    n = len(feats_by_row)
    if n == 0 or k <= 0:
        return ""
    kk = int(min(k, n))
    X = np.asarray(Fc_train, dtype=float)
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
    km = KMeans(n_clusters=kk, random_state=int(seed), n_init=10).fit(Xz)
    blocks: List[str] = []
    for c in range(kk):
        members = np.where(km.labels_ == c)[0]
        if members.size == 0:
            continue
        dists = np.linalg.norm(Xz[members] - km.cluster_centers_[c], axis=1)
        r = int(members[int(dists.argmin())])
        feats, true = feats_by_row[r], int(y_train[r])
        line = featmod.render_features(feats, sigfigs=sigfigs, only=list(subset))
        if mock:
            ans = mock_client_answer(feats, subset)     # 0-API, deterministic
            if parse_classification(ans) != true:
                continue
            blocks.append(f"LEAF FEATURES: {line}\nREASONING: features indicate "
                          f"{VERBALIZER[true]}.\n{ans}")
        else:
            out = client_llm.complete(_zero_shot_cot_prompt(feats, subset, sigfigs))
            if parse_classification(out) != true:
                continue                                  # keep only label-correct demos
            # reasoning-first contract -> `out` already begins "REASONING: ... LABEL: ..."
            blocks.append(f"LEAF FEATURES: {line}\n{out.strip()}")
    return "\n\n".join(blocks)
