"""Phase D — the external-cohort adapter loads, crops to the tomato window (G4), and is
row-independent + registry-resolvable."""

from __future__ import annotations

import numpy as np

from tomato_fl import features as featmod
from tomato_fl.discovery.external_domain import ExternalTomatoDomain


def _write_csv(path, n=40, seed=0):
    """A synthetic external CSV: bands 350..2500 nm (so cropping is exercised), a disease label,
    a cultivar group column."""
    rng = np.random.default_rng(seed)
    bands = list(range(350, 2501, 10))
    header = ",".join([str(b) for b in bands] + ["label", "cultivar"])
    lines = [header]
    for i in range(n):
        cls = i % 2
        spec = 10000 + 2000 * np.sin(np.linspace(0, 6, len(bands))) + 500 * cls \
            + rng.normal(0, 100, len(bands))
        row = ",".join(["%.1f" % v for v in spec] +
                       ["diseased" if cls else "control", "Benito" if i % 4 < 2 else "Polfast"])
        lines.append(row)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_external_domain_loads_crops_and_featurizes(tmp_path):
    csv = _write_csv(tmp_path / "ext.csv")
    dom = ExternalTomatoDomain(str(csv), label_col="label", group_col="cultivar",
                               positive_labels=("diseased",), healthy_labels=("control",))
    X, y, groups, meta = dom.load()
    wl = np.asarray(meta["wavelengths"])
    # cropped to the tomato window (G4): no SWIR bands survive
    assert wl.min() >= 380.0 - 1e-6 and wl.max() <= 1021.0 + 1e-6
    assert set(np.unique(y)) <= {0, 1} and set(np.unique(groups)) == {"Benito", "Polfast"}
    # compute_features recomputes from X (not identity passthrough) and yields the 30 indices
    F, names = dom.compute_features(X, meta)
    assert F.shape == (X.shape[0], 30) and names == list(featmod.FEATURE_NAMES)
    # row-independence: featurizing one row == the matching row of the full featurization
    F1, _ = dom.compute_features(X[[0]], meta)
    assert np.allclose(F1[0], F[0], rtol=1e-9, atol=1e-9)
    assert set(dom.feature_subset()) <= set(names)


def test_external_grid_is_registry_resolvable(tmp_path):
    """The cropped grid must sit inside the tomato modality window so registry.resolve accepts
    it (it refuses grids outside +/-80 nm — the reason SWIR-native external sets are cropped)."""
    from tomato_fl.agent.registry import resolve
    csv = _write_csv(tmp_path / "ext2.csv")
    dom = ExternalTomatoDomain(str(csv), label_col="label")
    _X, _y, _g, meta = dom.load()
    m = resolve(np.asarray(meta["wavelengths"]))          # must not raise NoBankForGrid
    assert m.grid_lo == 380.0 and m.grid_hi == 1021.0
