"""The REAL LLM mutation/crossover operator (LLM-FE / FunSearch style) — the actual
LLM-driven search, as opposed to the deterministic mock used for CI.

The LLM (NaviGator black-box client) is prompted with the disease task, the chromophore/physics
context, the KNOWN indices to avoid rediscovering, and the current best programs + their transfer
scores; it returns feature-transformation programs as a small JSON DSL that maps 1:1 onto the
typed ``program.Program`` grammar (so its proposals are still row-independent + canonicalizable +
gate-adjudicated). Parsing is defensive: malformed / out-of-range / degenerate nodes are dropped,
and a short batch is topped up by grammar mutation so a generation always has a full population.

This operator implements the same ``initialize`` / ``propose`` interface as MockOperator, so
``evolve`` is agnostic to which one it holds. Every LLM call is counted (``llm.n_calls``) so a
run's query budget is auditable.
"""

from __future__ import annotations

import json
from typing import List, Optional, Sequence

import numpy as np

from tomato_fl.discovery import catalogue as cat
from tomato_fl.discovery.mock_operator import mutate, random_program
from tomato_fl.discovery.program import (Combine, Continuum, Curvature, NormDiff, Program, Ratio)

def spectral_summary(X, wl, y, groups, n_points: int = 28) -> str:
    """A compact per-wavelength BST-vs-healthy discriminability profile for the prompt — gives
    the LLM WHERE the classes separate and which regions TRANSFER, without exposing raw spectra.
    MUST be computed on TRAINING rows only in any leakage-sensitive setting (per fold)."""
    from tomato_fl.discovery.stats import feature_auc
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    dual = [g for g in np.unique(groups) if len(np.unique(y[groups == g])) == 2]
    idx = np.unique(np.linspace(0, len(wl) - 1, n_points).astype(int))
    header = ("DATA (training seedlings only) — per-wavelength BST-vs-healthy separation. "
              "d = standardized mean difference (+ = higher in DISEASED), AUC = single-band "
              "discriminability (0.5 = none), cons = cross-site direction agreement (higher = "
              "more transferable). Target wavelengths where |d| and AUC are large AND cons is high:")
    lines = ["nm | d | AUC | cons"]
    for j in idx:
        col = X[:, j]
        m1, m0 = col[y == 1], col[y == 0]
        sd = float(np.sqrt((m1.var() + m0.var()) / 2.0)) + 1e-9
        d = (m1.mean() - m0.mean()) / sd
        auc = feature_auc(col, y)
        signs = [np.sign(feature_auc(col[groups == g], y[groups == g]) - 0.5) for g in dual]
        cons = "%d/%d" % (max(sum(s > 0 for s in signs), sum(s < 0 for s in signs)), len(dual)) \
            if dual else "-"
        lines.append("%d | %+.2f | %.2f | %s" % (int(wl[j]), d, auc, cons))
    return header + "\n" + "\n".join(lines)


def class_mean_curves(X, wl, y, n_points: int = 56) -> str:
    """Option (b): the actual CLASS-MEAN reflectance SHAPE (each spectrum self-normalised to its
    own mean, then averaged per class) at a coarse grid — the richest feasible 'give the LLM the
    data' short of raw spectra. Train-only in leakage-sensitive settings."""
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int)
    norm = X / (X.mean(axis=1, keepdims=True) + 1e-9)          # normalise each spectrum to SHAPE
    h = norm[y == 0].mean(axis=0); d = norm[y == 1].mean(axis=0)
    idx = np.unique(np.linspace(0, len(wl) - 1, n_points).astype(int))
    header = ("DATA (training seedlings only) — CLASS-MEAN reflectance SHAPE (each spectrum "
              "normalised to its own mean, then averaged per class), so you can read the whole "
              "curve and see exactly where HEALTHY and DISEASED diverge:")
    lines = ["nm | healthy | diseased"]
    for j in idx:
        lines.append("%d | %.3f | %.3f" % (int(wl[j]), h[j], d[j]))
    return header + "\n" + "\n".join(lines)


_DSL = """Each program is a JSON object (a tree). Node types:
  {"type":"ratio","a":<nm>,"b":<nm>}                 -> R_a / R_b
  {"type":"norm_diff","a":<nm>,"b":<nm>}             -> (R_a-R_b)/(R_a+R_b)
  {"type":"continuum","c":<nm>,"lo":<nm>,"hi":<nm>}  -> continuum-removed depth at c (lo<c<hi)
  {"type":"curvature","lo":<nm>,"c":<nm>,"hi":<nm>}  -> R_lo - 2*R_c + R_hi (2nd derivative)
  {"type":"combine","op":"ratio|diff|nd","left":<node>,"right":<node>}  -> combine two sub-programs
All wavelengths must be integers in the instrument window (stated in the task)."""


def _node(d: dict, lo: float, hi: float, depth: int = 0) -> Optional[Program]:
    if not isinstance(d, dict) or depth > 6:
        return None
    t = d.get("type")

    def ok(*bs):
        try:
            return all(lo - 1e-6 <= float(b) <= hi + 1e-6 for b in bs)
        except (TypeError, ValueError):
            return False
    try:
        if t == "ratio" and ok(d["a"], d["b"]):
            return Ratio(float(d["a"]), float(d["b"]))
        if t == "norm_diff" and ok(d["a"], d["b"]):
            return NormDiff(float(d["a"]), float(d["b"]))
        if t == "continuum":
            c, l, h = float(d["c"]), float(d["lo"]), float(d["hi"])
            return Continuum(c, l, h) if (l < c < h and ok(c, l, h)) else None
        if t == "curvature" and ok(d["lo"], d["c"], d["hi"]):
            return Curvature(float(d["lo"]), float(d["c"]), float(d["hi"]))
        if t == "combine" and d.get("op") in ("ratio", "diff", "nd"):
            left = _node(d.get("left", {}), lo, hi, depth + 1)
            right = _node(d.get("right", {}), lo, hi, depth + 1)
            return Combine(d["op"], left, right) if (left and right) else None
    except (KeyError, TypeError, ValueError):
        return None
    return None


def _extract_json_array(text: str) -> list:
    """Pull the first top-level JSON array out of an LLM reply (tolerant of markdown/preamble)."""
    s = text.find("[")
    if s < 0:
        return []
    depth, in_str, esc = 0, False, False
    for i in range(s, len(text)):
        ch = text[i]
        if in_str:
            esc = (ch == "\\" and not esc)
            if ch == '"' and not esc:
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[s:i + 1])
                    except json.JSONDecodeError:
                        return []
    return []


def parse_programs(text: str, wl: np.ndarray) -> List[Program]:
    lo, hi = float(np.min(wl)), float(np.max(wl))
    out = []
    for d in _extract_json_array(text):
        p = _node(d, lo, hi)
        if p is not None:
            out.append(p)
    return out


class LLMOperator:
    """The real LLM-driven operator. `llm` is any object with `.complete(prompt)->str` (the
    NaviGator BlackBoxLLM). Set its `max_tokens` high enough for a JSON batch (>=1500)."""

    name = "llm"

    def __init__(self, llm,
                 task: str = "distinguish tomato SEEDLINGS with Bacterial Spot of Tomato (BST, "
                             "caused by the bacterium Xanthomonas perforans) from HEALTHY seedlings",
                 modality: str = None, physics: str = None, avoid_names: str = None,
                 ledger=None):
        self.llm = llm
        self.task = task
        self.modality = modality        # e.g. "VIS/NIR tomato-seedling leaf reflectance (380-1021 nm)"
        self.physics = physics          # domain physics block (chromophores / mechanism)
        self.avoid_names = avoid_names   # known-index names to avoid (comma string)
        self.data_context = ""          # optional discriminability profile / curves (train-only)
        self.ledger = ledger            # optional discovery.ledger.RunLedger -> persist prompts+replies
        self.stats = {"llm_parsed": 0, "fallback": 0, "calls": 0}

    def _data_block(self) -> str:
        # data_context is a self-describing block (spectral_summary / class_mean_curves)
        return (self.data_context + "\n\n") if self.data_context else ""

    def _known_context(self) -> str:
        names = [s.name for s in cat.KNOWN_INDEX_SPECS] + cat.NUMERIC_ONLY_NAMES
        return ", ".join(names)

    def _prompt(self, n: int, parents: Sequence[Program], scores: dict) -> str:
        if self.physics is not None:
            physics_block = self.physics
        else:                                       # tomato / BST default
            physics_block = (
                "BST is a BACTERIAL infection producing water-soaked lesions (water ~970 nm, NIR "
                "scattering ~780-1000 nm), pheophytinization/necrotic browning (chlorophyll "
                "breakdown -> deeper/shifted red well ~670-690 nm, blue-shifted red edge ~700-750 "
                "nm), and carotenoid/anthocyanin stress (~510, ~550, ~700 nm). Physically-meaningful "
                "bands: chlorophyll red well ~670-690; red edge ~700-750; xanthophyll/PRI ~531 & "
                "570; carotenoid ~510; green ~550; NIR plateau ~780-900; ~940 nm dip; water ~970 nm.")
        modality = self.modality or "VIS/NIR tomato-SEEDLING leaf reflectance (380-1021 nm)"
        avoid = self.avoid_names if self.avoid_names is not None else self._known_context()
        head = (f"You are discovering spectral feature-transformation programs to {self.task}, from "
                f"{modality}. {physics_block}\n\n"
                f"{self._data_block()}"
                f"Propose {n} feature programs that are GENUINELY NOVEL: they must NOT be equivalent "
                f"to these already-known indices ({avoid}), and should prefer STRUCTURALLY RICH forms "
                f"(curvature, continuum depth, ratios-of-ratios, combined sub-programs) over plain "
                f"2-band ratios, which are already known.\n\n{_DSL}\n\n")
        if parents:
            lines = "\n".join(f"  score {scores.get(p.describe(), 0.0):.3f}: {p.describe()}"
                              for p in parents[:8])
            head += ("Current best programs and their cross-site transfer scores (0.5=chance, "
                     f"1.0=perfect):\n{lines}\n\nImprove on them: mutate a band, combine two, or "
                     "propose a better new one.\n\n")
        head += (f"Return ONLY a JSON array of exactly {n} program objects, no prose.")
        return head

    def _call(self, n, parents, scores, rng, wl, topup) -> List[Program]:
        self.stats["calls"] += 1
        prompt = self._prompt(n, parents, scores)
        text = ""
        try:
            text = self.llm.complete(prompt)
            parsed = parse_programs(text, np.asarray(wl, dtype=float))
        except Exception:
            parsed = []
        self.stats["llm_parsed"] += len(parsed)
        progs, fallback = list(parsed), []
        while len(progs) < n:                                   # top up a short/failed batch
            fb = topup(rng)
            fallback.append(fb)
            progs.append(fb)
            self.stats["fallback"] += 1
        if self.ledger is not None:                             # persist prompt+reply+programs (#2)
            self.ledger.log_call(prompt=prompt, reply=text, parsed=parsed, fallback=fallback,
                                 model=getattr(self.llm, "model", None))
        return progs[:n]

    def initialize(self, n: int, rng, wl) -> List[Program]:
        return self._call(n, [], {}, rng, wl, topup=lambda r: random_program(r, wl))

    def propose(self, parents: Sequence[Program], n: int, rng, wl, context: dict = None
                ) -> List[Program]:
        scores = (context or {}).get("parent_scores", {})
        parents = list(parents) or [random_program(rng, wl)]
        return self._call(n, parents, scores, rng, wl,
                          topup=lambda r: mutate(parents[r.integers(len(parents))], r, wl))
