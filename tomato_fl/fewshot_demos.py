"""Few-shot demonstration block for the client prompt (label-only, class-balanced).

Draws K class-balanced labeled exemplars from a client's OWN training split
(privacy-preserving) and renders them in the same feature layout the query uses. No LLM
calls, deterministic given the RNG. Prepended to build_insight_prompt via its `demo_block`
param when RoundConfig.fewshot is on.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from tomato_fl import features as featmod
from tomato_fl.data_spectra import balanced_sample
from tomato_fl.insight_prompt import VERBALIZER


def build_fewshot_demo_block(train_rows: Sequence[int], F: np.ndarray, y: np.ndarray,
                             names: Sequence[str], subset: Sequence[str], k: int,
                             rng, sigfigs: int = 3) -> str:
    """K class-balanced, label-only exemplars from `train_rows` (indices into F/y), each
    rendered `LEAF FEATURES: <...> => LABEL: <healthy|diseased>`. Returns '' if empty."""
    rows = np.asarray(list(train_rows), dtype=int)
    if rows.size == 0 or k <= 0:
        return ""
    idx = balanced_sample(rows, y, k, rng)
    demos = []
    for i in idx:
        i = int(i)
        feats = {n: float(F[i, j]) for j, n in enumerate(names)}
        line = featmod.render_features(feats, sigfigs=sigfigs, only=list(subset))
        demos.append(f"LEAF FEATURES: {line} => LABEL: {VERBALIZER[int(y[i])]}")
    return "\n".join(demos)
