"""The 5-stage spectral novelty-verification gate (Phase A, the publishable core).

A candidate feature is a PROMOTED NOVEL DISCOVERY only if it clears all five, IN ORDER of
cost/importance:

  1. executable validity   -- finite, non-degenerate; row-independent (reuse sandbox/contracts
                              when a code source is present; guardrail: dispatch the TRUE kind
                              so NoLabelLeak runs on label-using programs).
  2. physical grounding     -- every operative band is in-range AND near a known chromophore
                              absorption feature (``catalogue.CHROMOPHORE_BANDS``); a proposal
                              citing an unreachable SWIR band or a physically meaningless band
                              is flagged.
  3. non-rediscovery        -- NOT a named index (structural/numeric) and NOT a trivially
                              enumerable band ratio (``canonicalize.RediscoveryScreen``, G2).
                              This is the stage the acceptance test scores.
  4. statistical robustness -- within-client permutation p, then Benjamini-Hochberg across the
                              FULL candidate set (G3); plus a leakage-clean nested-CV transfer
                              AUC. Pass = BH q <= alpha.
  5. cross-site replication -- per-client AUC-sign agreement (reuse ``anchors.consistent_features``,
                              soft: the count is REPORTED, not hard-restricted) + a Tray1-robust
                              ACAT p over per-client permutation p-values.

Stages 1 & 5 reuse existing machinery; 2-4 are new. A KNOWN index fails at Stage 3 (it IS a
rediscovery) -> correctly NOT promoted as novel, even though it is valid/grounded/significant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl import anchors
from tomato_fl.agent.spec import SpectralIndexSpec
from tomato_fl.discovery import catalogue as cat
from tomato_fl.discovery import stats as st
from tomato_fl.discovery.canonicalize import RediscoveryResult, RediscoveryScreen, to_canonical


@dataclass
class Candidate:
    """A feature to adjudicate. ``column`` (its values on the gate's X) is required; ``spec``
    / ``bands_nm`` enable the structural + grounding stages. Stage-1 validity uses, in order:
    ``source`` (arbitrary LLM code -> sandbox/contracts; not yet wired -> fails closed), else
    ``program`` (a typed grammar program -> row-independence re-checked + pre-sanitize non-finite
    fraction), else the bare column (finite + non-degenerate only, the weakest check)."""
    name: str
    column: np.ndarray
    spec: Optional[SpectralIndexSpec] = None
    bands_nm: Tuple[float, ...] = ()
    source: Optional[str] = None
    kind: str = "feature"
    program: object = None            # Optional grammar Program -> enables a real Stage 1

    def operative_bands(self) -> Tuple[float, ...]:
        if self.bands_nm:
            return tuple(float(b) for b in self.bands_nm)
        if self.spec is not None:
            return tuple(float(b) for b in self.spec.bands_nm)
        return ()


@dataclass
class StageVerdict:
    passed: bool
    detail: dict = field(default_factory=dict)


@dataclass
class GateReport:
    name: str
    validity: StageVerdict
    grounding: StageVerdict
    novelty: RediscoveryResult
    robustness: StageVerdict
    replication: StageVerdict
    category: str                 # from Stage 3
    is_novel: bool                # Stage 3: not a rediscovery
    promoted: bool                # all five stages pass

    def to_dict(self) -> dict:
        return {
            "name": self.name, "category": self.category, "is_novel": self.is_novel,
            "promoted": self.promoted,
            "validity": self.validity.detail | {"passed": self.validity.passed},
            "grounding": self.grounding.detail | {"passed": self.grounding.passed},
            "novelty": {"category": self.novelty.category, "nearest": self.novelty.nearest,
                        "named_similarity": round(self.novelty.named_similarity, 4),
                        "family_similarity": round(self.novelty.family_similarity, 4)},
            "robustness": self.robustness.detail | {"passed": self.robustness.passed},
            "replication": self.replication.detail | {"passed": self.replication.passed},
        }


def provenance_line(describe: str, grounding_map: Optional[dict]) -> str:
    """Deterministic, MACHINE-CHECKED physics-provenance one-liner for a feature (#6, docs/12 §7.5):
    its ``describe()`` annotated with each operative band's grounded chromophore label (the
    ``{band -> chromophore}`` map gate Stage 2 already computes via ``cat.band_grounding`` and
    ``GateReport.to_dict`` already emits, but the drivers discarded). This is the audit line CAAFE's
    free-text ``# Usefulness`` wants, without the brittleness — every label is computed, not written
    by the LLM. Report-only: it MUST NOT influence promotion (or the model learns to write
    grounding-flavored prose to game the gate)."""
    if not grounding_map:
        return "%s: (no grounded operative bands)" % describe

    def _fmt(b):
        f = float(b)
        return str(int(f)) if f == int(f) else ("%.1f" % f)
    parts = ", ".join("%s nm->%s" % (_fmt(b), lab or "ungrounded")
                      for b, lab in grounding_map.items())
    return "%s: %s" % (describe, parts)


class NoveltyGate:
    def __init__(self, X: np.ndarray, wavelengths: Sequence[float], y: Sequence,
                 groups: Sequence, *, screen: Optional[RediscoveryScreen] = None,
                 alpha: float = 0.05, n_perm: int = 1000, min_replication: Optional[int] = None,
                 min_margin: float = 0.05, seed: int = 0):
        self.X = np.asarray(X, dtype=float)
        self.wl = np.asarray(wavelengths, dtype=float)
        self.y = np.asarray(y).astype(int)
        self.groups = np.asarray(groups)
        self.wl_lo, self.wl_hi = float(self.wl.min()), float(self.wl.max())
        self.alpha = float(alpha)
        self.n_perm = int(n_perm)
        self.min_margin = float(min_margin)
        self.seed = int(seed)
        self.screen = screen or RediscoveryScreen(self.X, self.wl, seed=seed)
        # dual-class clients only (single-class clients cannot vote on direction)
        self._dual = [g for g in np.unique(self.groups)
                      if len(np.unique(self.y[self.groups == g])) == 2]
        self.min_replication = (min_replication if min_replication is not None
                                else max(2, (len(self._dual) + 1) // 2))   # soft majority

    # -- stages -------------------------------------------------------------
    def _stage1_validity(self, c: Candidate) -> StageVerdict:
        col = np.asarray(c.column, dtype=float)
        finite = bool(np.isfinite(col).all())
        nondeg = bool(np.std(col) > 1e-12)
        detail = {"finite": finite, "non_degenerate": nondeg, "kind": c.kind}
        if c.source is not None:
            # arbitrary LLM-written code MUST go through sandbox.evaluate_sandboxed +
            # default_suite(kind) (RowIndependent + NoLabelLeak). Not yet wired -> FAIL CLOSED
            # (never silently pass untrusted code).
            detail["reason"] = "source candidate: sandbox/contracts validation not wired -> rejected"
            return StageVerdict(False, detail)
        if c.program is not None:
            from tomato_fl.discovery.program import is_row_independent
            ri = bool(is_row_independent(c.program, self.X, self.wl))
            raw = np.asarray(c.program.to_column(self.X, self.wl), dtype=float)   # PRE-sanitize
            nf_frac = float(np.mean(~np.isfinite(raw)))                            # not vacuous
            detail.update({"row_independent": ri, "nonfinite_fraction": round(nf_frac, 4)})
            # a class-correlated non-finite pattern would be masked to 0 by column() and could
            # manufacture separation, so bound the non-finite fraction.
            return StageVerdict(finite and nondeg and ri and nf_frac < 0.02, detail)
        return StageVerdict(finite and nondeg, detail)

    def _stage2_grounding(self, c: Candidate) -> StageVerdict:
        bands = c.operative_bands()
        if not bands:
            return StageVerdict(False, {"reason": "no declared operative bands"})
        out_of_range = [b for b in bands if cat.is_out_of_range(b, self.wl_lo, self.wl_hi)]
        labels = {b: cat.band_grounding(b) for b in bands}
        ungrounded = [b for b, lab in labels.items() if lab is None]
        grounded = (not out_of_range) and (not ungrounded)
        return StageVerdict(grounded, {"bands": list(bands),
                                       "grounding": {str(b): labels[b] for b in bands},
                                       "out_of_range": out_of_range, "ungrounded": ungrounded})

    def _stage3_novelty(self, c: Candidate) -> RediscoveryResult:
        return self.screen.score(c.column, c.spec)

    def _stage5_replication(self, c: Candidate) -> StageVerdict:
        col = np.asarray(c.column, dtype=float)
        dual_train = {g: (col[self.groups == g][:, None], self.y[self.groups == g])
                      for g in self._dual}
        # reuse the project's transfer gate (single-column matrix, name "cand")
        consistent = anchors.consistent_features(dual_train, ["cand"], ["cand"],
                                                 min_margin=self.min_margin,
                                                 min_agree=self.min_replication)
        per_client_auc = {g: float(st.feature_auc(col[self.groups == g], self.y[self.groups == g]))
                          for g in self._dual}
        signs = [np.sign(a - 0.5) for a in per_client_auc.values()
                 if abs(a - 0.5) >= self.min_margin]
        n_agree = max(sum(s > 0 for s in signs), sum(s < 0 for s in signs)) if signs else 0
        pcs = st.per_client_pvalues(col, self.y, self.groups, n_perm=self.n_perm, seed=self.seed)
        acat_p = st.acat_combine(list(pcs.values()))
        passed = bool(consistent) and n_agree >= self.min_replication
        return StageVerdict(passed, {"n_agree": int(n_agree), "n_dual": len(self._dual),
                                     "min_replication": self.min_replication,
                                     "per_client_auc": {str(k): round(v, 3) for k, v in per_client_auc.items()},
                                     "acat_p": round(acat_p, 5), "consistent": bool(consistent)})

    # -- batch evaluation ---------------------------------------------------
    def evaluate(self, candidates: Sequence[Candidate]) -> List[GateReport]:
        # per-candidate stages 1,2,3,5 + raw permutation p for stage 4
        pre, raw_p = [], []
        for c in candidates:
            v1 = self._stage1_validity(c)
            v2 = self._stage2_grounding(c)
            nv = self._stage3_novelty(c)
            v5 = self._stage5_replication(c)
            p, obs = st.permutation_pvalue(c.column, self.y, self.groups,
                                           n_perm=self.n_perm, seed=self.seed)
            pre.append((c, v1, v2, nv, v5, obs))
            raw_p.append(p)
        # Stage 4: BH across the FULL candidate set (guardrail G3)
        q, rejected = st.benjamini_hochberg(raw_p, alpha=self.alpha)
        reports = []
        for i, (c, v1, v2, nv, v5, obs) in enumerate(pre):
            ncv = st.nested_cv_auc(c.column, self.y, self.groups)
            v4 = StageVerdict(bool(rejected[i]),
                              {"perm_p": round(float(raw_p[i]), 5), "bh_q": round(float(q[i]), 5),
                               "observed_stat": round(float(obs), 4),
                               "nested_cv_auc": round(float(ncv), 4)})
            is_novel = not nv.is_rediscovery
            promoted = v1.passed and v2.passed and is_novel and v4.passed and v5.passed
            reports.append(GateReport(
                name=c.name, validity=v1, grounding=v2, novelty=nv, robustness=v4,
                replication=v5, category=nv.category, is_novel=is_novel, promoted=promoted))
        return reports
