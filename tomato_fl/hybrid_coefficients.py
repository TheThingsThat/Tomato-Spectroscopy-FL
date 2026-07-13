"""Parameter-space analysis for the PSH hybrid: read per-client LOGISTIC coefficients to
detect the concept-inverted client and pick transfer-safe features.

The key idea (see plan / [[tomato-fl-r22-dense-ceiling]]): each client trains a supervised local
logistic, so its coefficients encode P(y|x). The concept-inverted Tray1's coefficients are SIGN-FLIPPED
on the inverting features (CTR2/NDRE/red_trough) relative to every other client — so we can detect the
inversion FROM PARAMETERS ALONE, no raw data shared and no test labels needed for seen clients. This is
the label-free-at-the-server detection the covariate descriptor (regime.py) provably could not do.

Two detectors, compared honestly in the runner:
  * DETERMINISTIC: `detect_inverted_clients` (leave-one-out coefficient-sign disagreement) +
    `anchors.consistent_features` (per-tray AUC-sign agreement).
  * LLM: `build_coef_analysis_prompt` renders the per-client named-feature coefficient table; the
    aggregator LLM returns INVERTED sites + transfer-SAFE features + rules. `parse_coef_analysis` reads it.

In BOTH paths the transfer-safe *feature selection* is the output; the numeric thresholds + grounding come
from `anchors.build_anchor_ruleset` (the LLM never invents thresholds from standardized coefficients).
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from tomato_fl.federated_nn import federated_standardizer
from tomato_fl.insight_prompt import parse_explanation
from tomato_fl.rules import Rule

EPS = 1e-9


# ---------------------------------------------------------------------------
# per-client coefficient extraction (named features; standardized; diseased-positive)
# ---------------------------------------------------------------------------
def extract_per_client_coefficients(
    Fc: np.ndarray, y: np.ndarray, train_idx: Dict[str, np.ndarray],
    clients: Sequence[str], subset: Sequence[str],
    gmean: Optional[np.ndarray] = None, gstd: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], Tuple[np.ndarray, np.ndarray]]:
    """Fit a per-client logistic on GLOBALLY-standardized core features.

    Returns ({client: {feature: coef}}, {client: intercept}, (gmean, gstd)). Coefficients are for class 1
    (diseased), so a POSITIVE coef means "higher feature -> more diseased" at that site. Standardizing with
    the shared (gmean,gstd) makes signs and magnitudes comparable across clients. Single-class clients are
    skipped (can't fit a logistic). The only client-shared artifacts are the coefficient vectors + intercept.
    """
    if gmean is None or gstd is None:
        gmean, gstd = federated_standardizer(Fc, train_idx, clients)
    y = np.asarray(y)
    coefs: Dict[str, Dict[str, float]] = {}
    intercepts: Dict[str, float] = {}
    for c in clients:
        idx = train_idx[c]
        if len(set(y[idx].tolist())) < 2:
            continue
        lr = LogisticRegression(max_iter=5000).fit((Fc[idx] - gmean) / gstd, y[idx])
        coefs[c] = {f: float(lr.coef_[0][i]) for i, f in enumerate(subset)}
        intercepts[c] = float(lr.intercept_[0])
    return coefs, intercepts, (gmean, gstd)


# ---------------------------------------------------------------------------
# deterministic inversion detector (leave-one-out coefficient-sign disagreement)
# ---------------------------------------------------------------------------
def detect_inverted_clients(per_client_coefs: Dict[str, Dict[str, float]],
                            subset: Sequence[str], flag_threshold: float = 0.35) -> dict:
    """A client is INVERTED if its coefficient SIGNS disagree with the leave-one-out consensus of the
    OTHER clients on the features that MATTER — weighted by (consensus strength * this client's magnitude).

    A plain fraction-of-features-flipped misses the real signal, because the inverted tray KEEPS the
    consistent features (PRI) and only flips the discriminative ones (CTR2/red_trough) — see the smoke
    test. Weighting each flip by how strongly the others agree on that feature AND how heavily this client
    weights it makes the high-magnitude CTR2 flip dominate, which is the true inversion signature.

    Returns {scores, flagged, consensus_sign, flips:{client:[features that flip]}}. Leave-one-out
    isolates the odd-one-out cleanly (the inverted client doesn't pollute its own baseline).
    """
    clients = list(per_client_coefs)
    scores: Dict[str, float] = {}
    flips: Dict[str, List[str]] = {}
    for c in clients:
        others = [o for o in clients if o != c]
        num, den, flist = 0.0, 0.0, []
        for f in subset:
            cons_mean = float(np.mean([per_client_coefs[o][f] for o in others])) if others else 0.0
            w = abs(cons_mean) * abs(per_client_coefs[c][f])       # both sides must be significant
            den += w
            if w > 0 and np.sign(per_client_coefs[c][f]) != np.sign(cons_mean):
                num += w
                flist.append(f)
        scores[c] = (num / den) if den > 0 else 0.0
        flips[c] = flist
    flagged = [c for c, s in scores.items() if s > flag_threshold]
    consensus_sign = {f: float(np.sign(sum(per_client_coefs[c][f] for c in clients))) for f in subset}
    return {"scores": {c: round(s, 4) for c, s in scores.items()}, "flagged": flagged,
            "consensus_sign": consensus_sign, "flips": flips}


def consensus_coefficients(per_client_coefs: Dict[str, Dict[str, float]],
                           subset: Sequence[str], sizes: Dict[str, int],
                           exclude: Sequence[str] = ()) -> Tuple[np.ndarray, List[str]]:
    """Size-weighted FedAvg of per-client coefficient vectors, EXCLUDING flagged clients so the
    inverted site stops dragging the consensus. Returns (coef_vector aligned to subset, used_clients)."""
    used = [c for c in per_client_coefs if c not in set(exclude)]
    if not used:
        used = list(per_client_coefs)                          # fall back to all if all excluded
    w = np.array([sizes.get(c, 1) for c in used], float)
    M = np.array([[per_client_coefs[c][f] for f in subset] for c in used])
    return np.average(M, axis=0, weights=w), used


# ---------------------------------------------------------------------------
# render the coefficient table for the LLM + parse its analysis
# ---------------------------------------------------------------------------
def render_coef_table_for_llm(per_client_coefs: Dict[str, Dict[str, float]],
                              subset: Sequence[str], sigfigs: int = 2) -> str:
    """Compact per-client named-feature coefficient table (diseased-positive, standardized)."""
    lines = []
    for c, cf in per_client_coefs.items():
        parts = [f"{f}={cf[f]:+.{sigfigs}f}" for f in subset]
        lines.append(f"  {c}: " + ", ".join(parts))
    return "\n".join(lines)


def build_coef_analysis_prompt(per_client_coefs: Dict[str, Dict[str, float]],
                               subset: Sequence[str], consistent_hint: Sequence[str],
                               k: int = 4) -> str:
    """Ask the aggregator LLM to flag inverted sites, name transfer-safe features, and draft rules.
    The LLM selects FEATURES + directions only; thresholds are set downstream by build_anchor_ruleset."""
    table = render_coef_table_for_llm(per_client_coefs, subset)
    hint = ", ".join(consistent_hint) if consistent_hint else "(none pre-computed)"
    return (
        "You are analyzing per-client LOGISTIC REGRESSION coefficients from federated tomato leaf-disease "
        "sites (healthy vs diseased). Coefficients are for the DISEASED class on STANDARDIZED spectral "
        "features, so a positive coefficient means 'higher feature => more diseased' at that site, and "
        "signs/magnitudes are comparable across sites. If ONE site's coefficient SIGNS are flipped versus "
        "the others on several features, that site's disease relationship is INVERTED (a concept shift).\n\n"
        "Per-site coefficients:\n" + table + "\n\n"
        f"Features whose direction already looks consistent across sites: {hint}\n\n"
        "TASK:\n"
        "1) Identify any site whose signs are INVERTED versus the majority (and which features flip).\n"
        "2) Name the TRANSFER-SAFE features — those with a CONSISTENT sign across the NON-inverted sites "
        "(safe to apply on an unseen site).\n"
        f"3) Propose up to {k} diagnostic rules using ONLY transfer-safe features.\n\n"
        "RESPOND EXACTLY:\n"
        "INVERTED: <comma-separated site names, or none>\n"
        "SAFE: <comma-separated transfer-safe feature names>\n"
        "RULES:\n"
        "- <FEATURE> <OP> <THRESHOLD> -> <healthy|diseased>\n"
        "WHY: <one sentence>")


_INVERTED_RE = re.compile(r"INVERTED:\s*(?P<v>.+)", re.IGNORECASE)
_SAFE_RE = re.compile(r"SAFE:\s*(?P<v>.+)", re.IGNORECASE)


def parse_coef_analysis(text: str, clients: Sequence[str], subset: Sequence[str],
                        names: Sequence[str]) -> dict:
    """Parse the LLM's INVERTED / SAFE / RULES response into structured, whitelisted fields.
    Returns {inverted:[clients], safe:[features], rules:[Rule], why:str} — all whitelisted to real names."""
    inverted: List[str] = []
    m = _INVERTED_RE.search(text or "")
    if m and "none" not in m.group("v").lower():
        toks = re.split(r"[,\s]+", m.group("v").strip())
        inverted = [c for c in clients if c in toks]            # whitelist to real client names
    safe: List[str] = []
    m = _SAFE_RE.search(text or "")
    if m:
        toks = [t.strip() for t in re.split(r"[,\s]+", m.group("v").strip())]
        safe = [f for f in subset if f in toks]                 # whitelist to real feature names
    rules: List[Rule] = []
    why = ""
    try:
        rules, why = parse_explanation(text or "", names)
    except Exception:
        rules, why = [], ""
    return {"inverted": inverted, "safe": safe, "rules": rules, "why": why}
