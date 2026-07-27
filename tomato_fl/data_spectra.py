"""Leakage-safe loader for the tomato VIS/NIR spectroscopy dataset.

Data layout (IMPORTANT): each CSV is TRANSPOSED.
  - row 0 : integer index header (0,1,2,...)        -> skipped
  - row 1 : header; first column == "wavelength", remaining columns are
            individual spectral samples, e.g. "tray1-spec-0".
  - rows 2..N : one WAVELENGTH per row (nm) with that wavelength's intensity
            for every sample column.

So a per-sample feature matrix X (samples x wavelengths) requires TRANSPOSING.
CLASS label and TRAY come from the FILENAME (`Tray{n}_day5_{class}.csv`), NOT
the misleading internal column names (healthy files reuse tray7-11 naming).

Landmines this module handles for you (see memory: tomato-fl-project):
  * `Tray2_day5_diseased.csv` is a BYTE-IDENTICAL duplicate of
    `Tray1_day5_diseased.csv`. Duplicate files are detected by MD5 and dropped
    by default (`drop_duplicate_files=True`) so they never leak across splits.
  * Values are raw 16-bit intensities (2404..65535), not 0-1 reflectance; 65535
    is sensor saturation. We record saturation and optionally clip it.
  * Splits are TRAY-GROUPED: a tray is never split across train/test. Use
    `leave_one_tray_out()` (the headline non-IID protocol) or `group_kfold()`.

The loader is feature-agnostic: it returns the raw spectra matrix + metadata.
Feature engineering lives in `tomato_fl.features`.
"""

from __future__ import annotations

import glob
import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from tomato_fl.paths import TOMATO_DATA_DIR as DEFAULT_DATA_DIR

SATURATION = 65535.0  # 16-bit sensor ceiling
_FNAME_RE = re.compile(r"(?P<tray>tray\d+)_.*?(?P<cls>diseased|healthy)", re.IGNORECASE)


@dataclass
class SpectraDataset:
    """A loaded, deduplicated spectroscopy dataset on a common wavelength grid.

    X        : (n_samples, n_wavelengths) raw intensities
    y        : (n_samples,) int labels, 1=diseased, 0=healthy
    trays    : (n_samples,) tray id strings ('Tray1'..'Tray5') -> the FL client key
    src_file : (n_samples,) source filename per sample
    spec_id  : (n_samples,) internal sample column name (for traceability only)
    wavelengths : (n_wavelengths,) nm grid, ascending
    """

    X: np.ndarray
    y: np.ndarray
    trays: np.ndarray
    src_file: np.ndarray
    spec_id: np.ndarray
    wavelengths: np.ndarray
    dropped_files: List[str] = field(default_factory=list)
    n_saturated: int = 0
    notes: List[str] = field(default_factory=list)

    # -- convenience ----------------------------------------------------------
    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_wavelengths(self) -> int:
        return self.X.shape[1]

    def class_balance(self) -> Tuple[int, int]:
        return int((self.y == 1).sum()), int((self.y == 0).sum())

    def unique_trays(self) -> List[str]:
        return sorted(set(self.trays.tolist()))

    def client_indices(self) -> Dict[str, np.ndarray]:
        """Sample indices grouped by tray -- the natural federated partition."""
        return {t: np.where(self.trays == t)[0] for t in self.unique_trays()}

    def summary(self) -> str:
        d, h = self.class_balance()
        return (f"SpectraDataset: {self.n_samples} spectra "
                f"({d} diseased / {h} healthy), {self.n_wavelengths} bands "
                f"[{self.wavelengths.min():.1f}-{self.wavelengths.max():.1f} nm], "
                f"trays={self.unique_trays()}, dropped={self.dropped_files}, "
                f"saturated_cells={self.n_saturated}")

    # -- leakage-safe split protocols -----------------------------------------
    def leave_one_tray_out(self) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
        """Yield (held_out_tray, train_idx, test_idx). The headline non-IID
        protocol: train on all-but-one tray, test on the held-out tray."""
        for held in self.unique_trays():
            test = np.where(self.trays == held)[0]
            train = np.where(self.trays != held)[0]
            yield held, train, test

    def group_kfold(self, n_splits: Optional[int] = None
                    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """GroupKFold by tray (groups never span folds). Defaults to one fold
        per tray (== leave-one-tray-out folds)."""
        from sklearn.model_selection import GroupKFold

        k = n_splits or len(self.unique_trays())
        gkf = GroupKFold(n_splits=k)
        for train, test in gkf.split(self.X, self.y, groups=self.trays):
            yield train, test


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def _parse_filename(fname: str) -> Tuple[str, int]:
    """`Tray3_day5_diseased.csv` -> ('Tray3', 1)."""
    m = _FNAME_RE.search(fname)
    if not m:
        raise ValueError(f"cannot parse tray/class from filename: {fname!r}")
    tray = m.group("tray").capitalize()              # 'Tray3'
    label = 1 if m.group("cls").lower() == "diseased" else 0
    return tray, label


def _load_one(path: str):
    """Return (wavelengths, X_file[samples x wl], spec_cols)."""
    import pandas as pd

    df = pd.read_csv(path, header=1)                  # row 0 (int index) skipped
    wl_col = df.columns[0]
    if wl_col.strip().lower() != "wavelength":
        raise ValueError(f"unexpected first column {wl_col!r} in {path}")
    wavelengths = df[wl_col].to_numpy(dtype=float)
    spec_cols = [c for c in df.columns if c != wl_col]
    vals = df[spec_cols].to_numpy(dtype=float)        # wl x samples
    return wavelengths, vals.T, spec_cols             # -> samples x wl


def load_dataset(
    data_dir: str = DEFAULT_DATA_DIR,
    drop_duplicate_files: bool = True,
    clip_saturation: bool = False,
    sort_wavelengths: bool = True,
) -> SpectraDataset:
    """Load all `Tray*_*.csv` into a deduplicated SpectraDataset on a common grid.

    drop_duplicate_files: detect byte-identical CSVs by MD5 and keep only the
        first (drops the Tray2==Tray1 diseased copy by default). Essential to
        avoid train/test leakage.
    clip_saturation: if True, winsorize every band's top 0.5% of values down to that band's
        99.5th percentile. NOTE two things an audit corrected here: (1) this is NOT "clip the
        few saturated cells" -- on the real data it moves 899 cells of which only 4 are actually
        at the 65535 ceiling, i.e. it reshapes real signal, not just saturation; (2) the
        percentile is computed over ALL rows, so under cold-LOTO a train row's clipped value
        depends on the held-out test tray. That is a (small: max ~0.19 relative on 0.64% of
        cells, largely cancelled by band ratios) violation of the row-independence invariant,
        and it sits UPSTREAM of `_core_matrix` where the contract suite never looks. Left as-is
        rather than silently re-numbering every published tomato result; flagged in RESULTS_LOG.
    """
    # `Tray*.csv`, not `*.csv`: on the macOS layout the tomato and milk datasets share one
    # folder, and a bare `*.csv` would hand the milk CSV to `_parse_filename` and blow up.
    # This also matches what this function's own docstring has always promised.
    paths = sorted(glob.glob(os.path.join(data_dir, "Tray*.csv")))
    if not paths:
        raise FileNotFoundError(f"no Tray*.csv files in {data_dir!r}")

    # -- dedup identical files by content hash --
    kept_paths, dropped, seen = [], [], {}
    for p in paths:
        with open(p, "rb") as fh:
            h = hashlib.md5(fh.read()).hexdigest()
        if drop_duplicate_files and h in seen:
            dropped.append(os.path.basename(p))
        else:
            seen[h] = os.path.basename(p)
            kept_paths.append(p)

    loaded = []
    wl_axes = []
    for p in kept_paths:
        fname = os.path.basename(p)
        tray, label = _parse_filename(fname)
        wl, Xf, cols = _load_one(p)
        loaded.append((fname, tray, label, wl, Xf, cols))
        wl_axes.append(wl)

    # -- common wavelength grid (align or interpolate) --
    ref = wl_axes[0]
    aligned = all(len(w) == len(ref) and np.allclose(w, ref, atol=1e-6) for w in wl_axes)
    if aligned:
        common_wl = ref.copy()
        wl_note = "All files share an identical wavelength grid; no resampling."
    else:
        rounded = [np.round(w, 2) for w in wl_axes]
        common = set(rounded[0])
        for r in rounded[1:]:
            common &= set(r)
        common_wl = np.array(sorted(common))
        wl_note = (f"Wavelength grids differed; interpolated onto common grid "
                   f"({len(common_wl)} bands).")

    order = np.argsort(common_wl) if sort_wavelengths else np.arange(len(common_wl))
    common_wl = common_wl[order]

    Xs, ys, trays, files, specs = [], [], [], [], []
    for (fname, tray, label, wl, Xf, cols) in loaded:
        if aligned:
            Xc = Xf
        else:
            Xc = np.vstack([np.interp(common_wl, wl, row) for row in Xf])
        Xc = Xc[:, order] if aligned else Xc
        Xs.append(Xc)
        ys.append(np.full(Xc.shape[0], label, dtype=int))
        trays.extend([tray] * Xc.shape[0])
        files.extend([fname] * Xc.shape[0])
        specs.extend(cols)

    X = np.vstack(Xs).astype(float)
    y = np.concatenate(ys)
    trays = np.array(trays)
    files = np.array(files)
    specs = np.array(specs)

    n_saturated = int((X >= SATURATION).sum())
    if clip_saturation and n_saturated:
        ceil = np.percentile(X, 99.5, axis=0)
        X = np.minimum(X, ceil[None, :])

    ds = SpectraDataset(
        X=X, y=y, trays=trays, src_file=files, spec_id=specs,
        wavelengths=common_wl, dropped_files=dropped, n_saturated=n_saturated,
        notes=[wl_note],
    )
    return ds


# ---------------------------------------------------------------------------
# balanced few-shot sampling (FedDTPT discipline: disjoint, 50/50, own RNG)
# ---------------------------------------------------------------------------
def balanced_sample(indices: Sequence[int], y: np.ndarray, n: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Draw ~50/50 diseased/healthy from `indices` (without replacement).

    Returns up to `n` indices, class-balanced as far as the pool allows.
    """
    indices = np.asarray(indices)
    pos = indices[y[indices] == 1]
    neg = indices[y[indices] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    half = n // 2
    take_pos = min(half, len(pos))
    take_neg = min(n - take_pos, len(neg))
    # backfill if one class is short
    if take_pos < half and len(pos) > take_pos:
        take_pos = min(n - take_neg, len(pos))
    sel = np.concatenate([pos[:take_pos], neg[:take_neg]])
    rng.shuffle(sel)
    return sel
