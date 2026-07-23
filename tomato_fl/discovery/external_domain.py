"""ExternalTomatoDomain — a swappable adapter for an EXTERNAL public tomato-disease VIS/NIR set
as an independent cross-site replication cohort (Phase D).

Target set (verified downloadable, CC BY 4.0): Sci Rep 2023 / PMC10175501 — tabular ASD point
spectra, 5 diseases + control, 2 cultivars x 3 replicate rounds, 350-2500 nm. It is DATA-PENDING
here: downloading it needs the user's action (the OneDrive share blocks automated fetchers and
file downloads require explicit permission). Once the CSV is local, point this domain at it.

Design (guardrail G4): the spectra are CROPPED to ~380-1021 nm on load so ``registry.resolve``
accepts the grid (it refuses grids outside +/-80 nm of the tomato window) and so the SAME 30
``features.py`` indices are comparable to the internal tomato domain. ``compute_features``
RECOMPUTES from X (never identity-passthrough — the domain.py landmine), so degradation/probe
paths are honest.

Expected CSV: one row per sample; spectral columns named by wavelength in nm (e.g. "700" or
"700.0"); a categorical disease label column; an optional grouping column (cultivar /
replicate round / plant) used as the federated client key.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl import features as featmod


def _is_band(colname: str, lo: float = 300.0, hi: float = 2600.0) -> Optional[float]:
    try:
        v = float(str(colname).strip())
    except (TypeError, ValueError):
        return None
    return v if lo <= v <= hi else None


class ExternalTomatoDomain:
    """DataDomain-compatible adapter over an external tabular VIS/NIR tomato-disease CSV."""

    def __init__(self, csv_path: str, label_col: str, group_col: Optional[str] = None,
                 positive_labels: Sequence[str] = ("diseased",), wl_lo: float = 380.0,
                 wl_hi: float = 1021.0, healthy_labels: Sequence[str] = ("control", "healthy")):
        self.csv_path = csv_path
        self.label_col = label_col
        self.group_col = group_col
        self.positive_labels = tuple(str(s).lower() for s in positive_labels)
        self.healthy_labels = tuple(str(s).lower() for s in healthy_labels)
        self.wl_lo, self.wl_hi = float(wl_lo), float(wl_hi)
        self._loaded = None

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        import pandas as pd
        df = pd.read_csv(self.csv_path)
        band_cols = [(c, nm) for c in df.columns if (nm := _is_band(c)) is not None
                     and self.wl_lo - 1e-6 <= nm <= self.wl_hi + 1e-6]      # crop to window (G4)
        band_cols.sort(key=lambda t: t[1])
        if len(band_cols) < 2:
            raise ValueError("no spectral band columns in [%.0f, %.0f] nm found in %s"
                             % (self.wl_lo, self.wl_hi, self.csv_path))
        wl = np.array([nm for _c, nm in band_cols], dtype=float)
        X = df[[c for c, _nm in band_cols]].to_numpy(dtype=float)
        lab = df[self.label_col].astype(str).str.lower()
        y = np.where(lab.isin(self.positive_labels), 1,
                     np.where(lab.isin(self.healthy_labels), 0, -1))
        keep = y >= 0                                                       # drop other classes
        X, y = X[keep], y[keep].astype(int)
        if self.group_col and self.group_col in df.columns:
            groups = df[self.group_col].astype(str).to_numpy()[keep]
        else:
            groups = np.array(["ext"] * X.shape[0])
        finite = np.isfinite(X).all(axis=1)
        X, y, groups = X[finite], y[finite], groups[finite]
        self._loaded = (X, y, groups, {"wavelengths": wl})
        return self._loaded

    def compute_features(self, X: np.ndarray, meta: dict) -> Tuple[np.ndarray, List[str]]:
        # RECOMPUTE from X (never identity-passthrough)
        return featmod.compute_feature_matrix(np.asarray(X, dtype=float),
                                              np.asarray(meta["wavelengths"], dtype=float))

    def feature_subset(self) -> List[str]:
        return list(featmod.CORE_FEATURES)

    def class_names(self) -> Dict[int, str]:
        return {0: "healthy", 1: "diseased"}
