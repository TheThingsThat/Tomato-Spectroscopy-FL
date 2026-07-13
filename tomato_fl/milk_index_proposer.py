"""LLM proposer of COMPLEX composite milk-NIR indices (ratios / normalized-differences / continuum-depths)
to use as the RuleFit feature basis — the "LLM picks the axes, RuleFit fits the thresholds" experiment.

A decision tree can only split a raw band column; it cannot synthesize `A/B`, `(A-B)/(A+B)`, or a 3-band
continuum-depth. So we let an LLM (from spectroscopy LITERATURE + OBSERVATION of what the show_work LLM
already cited) propose such composites, materialize them via the dormant `milk_features.from_bank`, and hand
them to RuleFit. The proposal is LABEL-FREE (formulas over wavelengths); RuleFit does all threshold fitting.

Output dicts follow the `from_bank` schema: {name, kind, bands_nm, window_nm, meaning_for_llm, relevance}
with kind in {ratio, normalized_difference, continuum_depth}. Validation here replaces the tomato
`index_bridge` role for milk (explicit kind+bands, so no formula-string parsing).
"""
from __future__ import annotations

import json
import os
import re
from typing import List, Optional, Sequence

from tomato_fl import milk_features as MF
from tomato_fl.sdaap.rag import _extract_json     # reuse the robust reasoning-model JSON extractor

# Literature band -> compound map (the "literature" half of the prompt), from milk_features provenance.
_BAND_REF = (
    "Known milk NIR bands (absorbance A = -log10 transmittance): "
    "fat C-H 1150 & 1210 nm; protein N-H 1020 (2nd-overtone, water-clean) & 1500 nm; "
    "lactose O-H 1060 nm; water O-H 970 & 1450 nm; free/bound water 1412 & 1472 nm; "
    "mastitis-sensitive water 1440 nm; clear scatter/baseline window 1300 nm."
)
_KINDS = {"ratio", "normalized_difference", "continuum_depth"}

# Deterministic 0-API fallback / smoke set — valid composites over real milk bands (target-agnostic).
MOCK_INDICES: List[dict] = [
    {"name": "llmx_fat_water_ratio_1210_1450", "kind": "ratio", "bands_nm": [1210, 1450], "window_nm": 10,
     "meaning_for_llm": "fat C-H 1210 over water 1450; rises with fat relative to water", "relevance": "fat"},
    {"name": "llmx_protein_lactose_nd_1500_1060", "kind": "normalized_difference", "bands_nm": [1500, 1060],
     "window_nm": 10, "meaning_for_llm": "protein N-H 1500 vs lactose O-H 1060 normalized difference",
     "relevance": "protein"},
    {"name": "llmx_lactose_depth_1060", "kind": "continuum_depth", "bands_nm": [1060, 1000, 1150], "window_nm": 10,
     "meaning_for_llm": "depth of the 1060 lactose band below its 1000-1150 nm continuum", "relevance": "lactose"},
    {"name": "llmx_fat_protein_ratio_1210_1500", "kind": "ratio", "bands_nm": [1210, 1500], "window_nm": 10,
     "meaning_for_llm": "fat C-H 1210 over protein N-H 1500", "relevance": "fat"},
]


def _slug(name: str, used: set) -> Optional[str]:
    s = re.sub(r"[^0-9a-zA-Z_]", "_", str(name)).strip("_").lower()
    if not s or s[0].isdigit():
        s = "llmx_" + s
    if s in used:
        i = 2
        while f"{s}_{i}" in used:
            i += 1
        s = f"{s}_{i}"
    return s


def validate_index_dict(d: dict, used: set, wl_range=(960.0, 1690.0)) -> Optional[dict]:
    """Return a cleaned from_bank dict, or None (logging why) if malformed / out of range."""
    lo, hi = wl_range
    kind = str(d.get("kind", "")).strip().lower()
    if kind not in _KINDS:
        print(f"  [proposer] drop {d.get('name')!r}: bad kind {kind!r}", flush=True); return None
    try:
        bands = [float(b) for b in (d.get("bands_nm") or [])]
    except (TypeError, ValueError):
        print(f"  [proposer] drop {d.get('name')!r}: non-numeric bands", flush=True); return None
    need = 3 if kind == "continuum_depth" else 2
    if len(bands) != need:
        print(f"  [proposer] drop {d.get('name')!r}: {kind} needs {need} bands, got {len(bands)}", flush=True); return None
    if any(b < lo or b > hi for b in bands):
        print(f"  [proposer] drop {d.get('name')!r}: band out of {lo}-{hi} nm range {bands}", flush=True); return None
    if kind == "continuum_depth":
        c, sh_lo, sh_hi = bands                              # from_bank/MilkFeature order = (center, lo, hi)
        if not (sh_lo < c < sh_hi):
            print(f"  [proposer] drop {d.get('name')!r}: continuum needs lo<center<hi, got {bands}", flush=True); return None
    name = _slug(d.get("name", kind), used)
    used.add(name)
    return {"name": name, "kind": kind, "bands_nm": bands,
            "window_nm": float(d.get("window_nm", 8.0) or 8.0),
            "meaning_for_llm": str(d.get("meaning_for_llm", "") or f"{kind} over {bands} nm"),
            "relevance": str(d.get("relevance", "general") or "general")}


def _prompt(observed_seed: Sequence[str], target: str, n_max: int) -> str:
    obs = ", ".join(observed_seed) if observed_seed else "(none supplied)"
    seedtxt = (f"OBSERVATION — a prior analysis found these named features most discriminating for {target}: "
               f"{obs}. Prefer composites that CONTRAST these bands against references.")
    return (
        "You are a dairy-NIR chemometrics expert. Milk is measured as transmittance over 960-1690 nm; "
        f"the useful signal is absorbance A = -log10(T). {_BAND_REF}\n\n"
        f"TASK: propose up to {n_max} COMPLEX composite spectral indices that best separate HIGH vs LOW "
        f"{target} in milk. Each MUST be a composite a simple decision tree cannot build from a single band "
        "— i.e. a ratio of two bands, a normalized-difference of two bands, or a 3-band continuum-depth. "
        "Do NOT propose bare single-band features. Choose bands from the known list (or nearby, in range).\n\n"
        f"{seedtxt}\n\n"
        "RESPOND with EXACTLY one JSON object:\n"
        '{"indices": [{"name": "<snake_case>", "kind": "ratio|normalized_difference|continuum_depth", '
        '"bands_nm": [<numerator/center>, <denominator/lo>, <hi only for continuum_depth>], '
        '"window_nm": 8, "meaning_for_llm": "<one line>", "relevance": "<fat|protein|lactose|water|general>"}]}\n'
        "For ratio/normalized_difference give 2 bands [a, b]; for continuum_depth give 3 as [center, lo, hi] "
        "with lo < center < hi. Only the JSON, no prose.")


def propose_milk_indices(observed_seed: Sequence[str], target: str, llm=None, mock: bool = False,
                         n_max: int = 8, wl_range=(960.0, 1690.0)) -> List[dict]:
    """Propose composite index dicts (from_bank schema). mock=True -> deterministic MOCK_INDICES."""
    used: set = set()
    if mock or llm is None:
        raw = list(MOCK_INDICES)
    else:
        resp = llm.complete(_prompt(observed_seed, target, n_max))
        parsed = _extract_json(resp) or {}
        raw = parsed.get("indices", []) if isinstance(parsed, dict) else []
        if not raw:
            print("  [proposer] LLM returned no parseable indices; falling back to MOCK_INDICES", flush=True)
            raw = list(MOCK_INDICES)
    out: List[dict] = []
    for d in raw[: max(n_max, len(MOCK_INDICES))]:
        v = validate_index_dict(d, used, wl_range)
        if v:
            out.append(v)
    return out


def observed_bands_from_showwork(path: str, menu: Sequence[str] = None, target: Optional[str] = None) -> List[str]:
    """Substring-scan the grounded rule text (`cells[*].infed.rules`) for cited feature names — the
    'observation' seed. `target` (e.g. 'Fat') filters to that target's cells when keys are 'method|target|seed'."""
    menu = list(menu) if menu is not None else list(MF.FEATURE_NAMES)
    if not os.path.exists(path):
        return []
    cells = (json.load(open(path)) or {}).get("cells", {})
    keys = [k for k in cells if target is None or f"|{target}|" in f"|{k}|"]
    keys = keys or list(cells)                      # single-target file (keys not target-tagged) -> use all
    cited: set = set()
    for k in keys:
        for r in (cells[k].get("infed", {}) or {}).get("rules", []) or []:
            for feat in menu:
                if feat in str(r):
                    cited.add(feat)
    return sorted(cited)


def load_or_propose(cache_path: str, target: str, observed_seed: Sequence[str], llm=None, mock: bool = False,
                    n_max: int = 8, force: bool = False) -> List[dict]:
    """Per-target cache of proposed indices in one JSON {target: [dicts]} — run the LLM step once.
    `force` re-proposes ONLY `target`; other targets in the cache are PRESERVED. Raises rather than
    silently returning MOCK_INDICES when a proposal is needed but no llm was supplied (and not mock)."""
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}   # always load (force preserves others)
    if target in cache and not force:
        return cache[target]
    if llm is None and not mock:
        raise RuntimeError(f"no cached composites for {target!r} and no llm supplied "
                           f"(pass --mock for the offline set, or drop --skip-preflight to propose live)")
    idx = propose_milk_indices(observed_seed, target, llm=llm, mock=mock, n_max=n_max)
    cache[target] = idx
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    json.dump(cache, open(cache_path, "w"), indent=2)
    return idx
