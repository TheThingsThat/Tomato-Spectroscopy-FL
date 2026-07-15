"""Data-agnostic interface — the generalization contribution.

The round loop talks only to a `DataDomain`; tomato specifics live in
`TomatoSpectraDomain`. A new dataset = a new DataDomain (load + feature
engineering + render + names), with the loop unchanged.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from tomato_fl import bspline_features, data_spectra, features, milk_features


class DataDomain:
    """Protocol (duck-typed). Implement these for any feature-serializable dataset."""
    name: str = "abstract"

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """-> (X, y, groups, meta). groups = the federated client key per sample."""
        raise NotImplementedError

    def compute_features(self, X: np.ndarray, meta: dict) -> Tuple[np.ndarray, List[str]]:
        raise NotImplementedError

    def feature_subset(self) -> List[str]:
        raise NotImplementedError

    def class_names(self) -> Dict[int, str]:
        return {0: "healthy", 1: "diseased"}


class TomatoSpectraDomain(DataDomain):
    name = "tomato"

    def __init__(self, clip_saturation: bool = True):
        self.ds = data_spectra.load_dataset(clip_saturation=clip_saturation)

    def load(self):
        ds = self.ds
        return ds.X, ds.y, ds.trays, {"wavelengths": ds.wavelengths}

    def compute_features(self, X, meta):
        return features.compute_feature_matrix(X, meta["wavelengths"])

    def feature_subset(self):
        return list(features.CORE_FEATURES)

    def class_names(self):
        return {0: "healthy", 1: "diseased"}


class RandomPartitionDomain(TomatoSpectraDomain):
    """TomatoSpectraDomain with the TRAY grouping replaced by a seeded, class-stratified
    RANDOM assignment to n_clients simulated clients (the Zhou et al. homogeneous partition,
    see [[prior-lab-paper-zhou2025]]). Raw X, the 23 features, and the CORE subset are all
    identical to the tray domain — ONLY load()'s `groups` change, so the exact same in-fed
    pipeline runs on random clients. Used by the random-partition control: spreading Tray1's
    inverted samples across every client removes the concept-inverted CLIENT, isolating how
    much of our gap is the tray STRUCTURE (client-correlated shift) vs the data itself.
    """
    name = "tomato_random"

    def __init__(self, n_clients: int = 4, seed: int = 0, clip_saturation: bool = True):
        super().__init__(clip_saturation=clip_saturation)
        self.n_clients, self.seed = n_clients, seed
        self._groups = self._assign(self.ds.y, n_clients, seed)

    @staticmethod
    def _assign(y: np.ndarray, n_clients: int, seed: int) -> np.ndarray:
        """Class-stratified round-robin -> balanced, all-dual-class clients (R0..R{K-1})."""
        rng = np.random.default_rng(seed)
        groups = np.empty(len(y), dtype=object)
        for c in (0, 1):
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            for j, i in enumerate(idx):
                groups[i] = f"R{j % n_clients}"
        return groups.astype(str)

    def load(self):
        ds = self.ds
        return ds.X, ds.y, self._groups, {"wavelengths": ds.wavelengths}


class TomatoBSplineDomain(DataDomain):
    """The lab-standard B-spline functional representation (see bspline_features).

    A drop-in `DataDomain` where the dense per-sample input is the B-spline
    COEFFICIENT vector (n_basis-dim) rather than the raw 300-band spectrum. Because
    `load()` returns the coefficient matrix, the canonical baselines that key off
    `domain.load()` (e.g. `evaluation.fedavg_logistic_cold_transfer`) run FedAvg
    directly on the functional representation — matching the prior lab paper's
    B-spline(10) pipeline. `compute_features` returns the same coefficients (with
    names `bspline_c0..`) so the rule/conformal path can also consume them.
    """
    name = "tomato_bspline"

    def __init__(self, n_basis: int = bspline_features.DEFAULT_N_BASIS,
                 degree: int = bspline_features.DEFAULT_DEGREE,
                 spectrum_norm: str = "mean", clip_saturation: bool = True):
        self.ds = data_spectra.load_dataset(clip_saturation=clip_saturation)
        self.n_basis, self.degree, self.spectrum_norm = n_basis, degree, spectrum_norm
        self._C, self._names = bspline_features.compute_bspline_matrix(
            self.ds.X, self.ds.wavelengths, n_basis=n_basis, degree=degree,
            spectrum_norm=spectrum_norm)

    def load(self):
        ds = self.ds
        meta = {"wavelengths": ds.wavelengths, "raw_X": ds.X,
                "bspline_names": self._names, "spectrum_norm": self.spectrum_norm}
        return self._C, ds.y, ds.trays, meta

    def compute_features(self, X, meta):
        # Coefficients are precomputed and shared; return them verbatim (identity).
        return self._C, list(self._names)

    def feature_subset(self):
        return list(self._names)

    def class_names(self):
        return {0: "healthy", 1: "diseased"}


class FeatureSourceDomain(TomatoSpectraDomain):
    """A/B-selectable feature basis: named indices, B-spline coefficients, or both.

    One domain, three conditions on the `source` axis:
      * "indices"  -> the CORE index subset (identical to the plain TomatoSpectraDomain);
      * "bspline"  -> the n_basis B-spline COEFFICIENTS (bspline_c0..) — the lab-standard
                      functional summary of the whole curve (see bspline_features);
      * "both"     -> the CORE indices AND the B-spline coefficients concatenated.

    The FULL feature matrix ALWAYS carries both blocks (23 indices + n_basis coefficients);
    only feature_subset()/meanings()/worked_example() change with `source`. So the round loop,
    grounding, rendering, and eval path are byte-identical across the three conditions — the only
    thing that differs is which named scalars the client is SHOWN and allowed to cite, which is
    exactly the A/B contrast. Row order matches TomatoSpectraDomain (shared load()), so a cidx/y
    computed on the base domain lines up 1:1 (the same assumption the SDAAP A/B already relies on).
    Pair with show_work=True and RoundConfig.restrict_whitelist=True (so a client shown only the
    B-spline block cannot cite an index it never saw).
    """
    name = "tomato_featsrc"
    SOURCES = ("indices", "bspline", "both")

    def __init__(self, source: str = "both", n_basis: int = 12,
                 degree: int = bspline_features.DEFAULT_DEGREE, spectrum_norm: str = "mean",
                 index_subset=None, clip_saturation: bool = True):
        if source not in self.SOURCES:
            raise ValueError(f"source must be one of {self.SOURCES}, got {source!r}")
        super().__init__(clip_saturation=clip_saturation)
        self.source = source
        self.n_basis, self.degree, self.spectrum_norm = n_basis, degree, spectrum_norm
        self.index_subset = list(index_subset or features.CORE_FEATURES)
        self._bnames = bspline_features.bspline_feature_names(n_basis)
        self._bmeanings = bspline_features.bspline_coef_meanings(
            self.ds.wavelengths, n_basis=n_basis, degree=degree, spectrum_norm=spectrum_norm)
        self._bpeak = dict(zip(self._bnames, bspline_features.bspline_peak_wavelengths(
            self.ds.wavelengths, n_basis=n_basis, degree=degree)))

    def compute_features(self, X, meta):
        F, names = features.compute_feature_matrix(X, meta["wavelengths"])
        C, bnames = bspline_features.compute_bspline_matrix(
            X, meta["wavelengths"], n_basis=self.n_basis, degree=self.degree,
            spectrum_norm=self.spectrum_norm)
        return np.hstack([F, C]), list(names) + list(bnames)

    def feature_subset(self):
        if self.source == "indices":
            return list(self.index_subset)
        if self.source == "bspline":
            return list(self._bnames)
        return list(self.index_subset) + list(self._bnames)

    def meanings(self):
        """name -> formula/meaning for every feature (23 indices + B-spline coefficients)."""
        base = {f.name: f.meaning for f in features.FEATURE_SPECS}
        base.update(self._bmeanings)
        return base

    def worked_example(self):
        """Show-work anchor. None -> the loop keeps the default PRI example (valid whenever PRI
        is shown, i.e. the 'indices'/'both' conditions). For 'bspline' (PRI not shown) return a
        coefficient-anchored, made-up example so the client never cites an unshown feature."""
        if self.source != "bspline":
            return None
        c = self._bnames[len(self._bnames) // 2]      # a mid-band coefficient
        peak = float(self._bpeak[c])
        norm_phrase = {"none": "raw", "mean": "mean-normalised", "l2": "L2-normalised",
                       "snv": "SNV-standardised"}.get(self.spectrum_norm, self.spectrum_norm)
        return (
            "WORKED CALCULATION EXAMPLE (illustrative — a different, made-up leaf):\n"
            f"Suppose this leaf's {c} = 1.20. {c} is the weight of a smooth B-spline basis peaking "
            f"near {peak:.0f} nm on the {norm_phrase} curve, so it tracks the smoothed reflectance level "
            f"around {peak:.0f} nm. Healthy leaves tend to hold a higher level across the NIR; a depressed "
            f"value there can signal stress. Suppose the healthy side here is >= 1.00, then 1.20 >= 1.00 "
            f"=> healthy. Written out:\n"
            "CALCULATION:\n"
            f"- {c} = 1.20 (smoothed level near {peak:.0f} nm, {norm_phrase}); healthy >= 1.00; "
            f"1.20 >= 1.00 => healthy\n"
            "LABEL: healthy\n"
            "RULES:\n"
            f"- {c} >= 1.00 -> healthy\n"
            f"WHY: {c} 1.20 is at/above the ~1.00 level near {peak:.0f} nm.")


class SDAAPDomain(TomatoSpectraDomain):
    """TomatoSpectraDomain augmented by a one-time SDAAP RAG bootstrap.

    Given a cached RagResult artifact (produced by scripts/run_sdaap_bootstrap.py), the
    feature basis becomes the SDAAP-recommended indices: `compute_features` appends any
    NEW literature index columns computed from raw spectra (user decision Q2), and
    `feature_subset` returns the full RAG candidate set. The cross-tray transfer-safety
    GATE (Q3) is applied downstream in round_loop.run_insight_refinement (which holds the
    training split), so this wrapper stays fold-agnostic and leakage-free — it only adds
    computable features, it does not select among them.

    Falls back to CORE_FEATURES if the RAG produced no computable candidate.
    """
    name = "tomato_sdaap"

    def __init__(self, rag_artifact: str, clip_saturation: bool = True,
                 fallback_subset=None, novel_only: bool = False):
        super().__init__(clip_saturation=clip_saturation)
        from tomato_fl.sdaap import bootstrap as _bs
        self.rag = _bs.load_rag(rag_artifact)
        wl = self.ds.wavelengths
        (self.candidate_subset, self.new_specs, self._sdaap_meanings,
         self.dropped, self.specs) = _bs.build_feature_plan(self.rag, wl)
        if novel_only:
            # keep ONLY the genuinely-NEW literature-synthesized indices; DROP the canonical/pre-existing
            # named indices the retrieval surfaced (NDVI/PRI/CTR2/...). Forces the show_work LLM onto the
            # novel features instead of defaulting to the familiar canonical crutch. No CORE fallback here
            # (that would re-introduce canonical indices) — the whole point is to remove them.
            self.candidate_subset = [s.name for s in self.new_specs]
        elif not self.candidate_subset:
            self.candidate_subset = list(fallback_subset or features.CORE_FEATURES)

    def compute_features(self, X, meta):
        from tomato_fl.sdaap import index_bridge as _ib
        F, names = features.compute_feature_matrix(X, meta["wavelengths"])
        M, new_names, _m = _ib.compute_new_columns(self.new_specs, X, meta["wavelengths"])
        if M.shape[1]:
            F = np.hstack([F, M])
            names = list(names) + list(new_names)
        return F, names

    def feature_subset(self):
        return list(self.candidate_subset)

    def meanings(self):
        """name -> formula/meaning for every feature (existing + new SDAAP indices)."""
        base = {f.name: f.meaning for f in features.FEATURE_SPECS}
        base.update(self._sdaap_meanings)
        return base


class Custom28Domain(DataDomain):
    """The LUMIR 'all-engines' 28-feature representation, reconstructed NATIVELY in tomato_fl.

    `recreate_tomato_allengines.py` concatenated 6 discovery-engine banks into a 28-D vector on which a
    CENTRALIZED RBF-SVM hit 97.7% (LUMIR's easy random split). This domain rebuilds that exact vector so
    it can be run through the FEDERATED cross-tray harness (does the win survive federation + Tray1
    inversion?). 26/28 columns reuse `features.compute_feature_matrix` + `bspline_features`; only MTVI1
    and Red_Edge_Index (R800/R680) are ported closed forms. Concat order + duplicate COLUMNS (NDRE,
    nir_ratio_930_860 each appear twice) are preserved to match the SVM's input; duplicate NAMES are
    suffixed `#k` so `_core_matrix`'s name->column lookup stays 1:1.

    load() returns the 28-matrix AS X (the TomatoBSplineDomain identity-passthrough pattern), so
    `evaluation.fedavg_logistic_cold_transfer(dom)` and the federated NN/RuleFit fit functions run on it
    unchanged. Same tray grouping as TomatoSpectraDomain (Tray1/3/4/5 dual-class; Tray2 single-class).
    """
    name = "tomato_allengines28"
    _REDEDGE = ["NDRE", "Cl_rededge", "mNDVI705", "REP_nm", "rededge_slope"]   # bank2 (5)

    def __init__(self, n_basis: int = 10, spectrum_norm: str = "mean", clip_saturation: bool = True):
        self.ds = data_spectra.load_dataset(clip_saturation=clip_saturation)
        wl = self.ds.wavelengths
        F, names = features.compute_feature_matrix(self.ds.X, wl)
        col = {n: i for i, n in enumerate(names)}
        seen: set = set()

        def _uniq(nm):                       # keep duplicate VALUES, give each a unique NAME
            if nm not in seen:
                seen.add(nm); return nm
            k = 2
            while f"{nm}#{k}" in seen:
                k += 1
            seen.add(f"{nm}#{k}"); return f"{nm}#{k}"

        blocks: List[np.ndarray] = []
        bnames: List[str] = []
        # bank1 veg-core (10) + bank2 red-edge (5); NDRE is shared -> appears twice, second suffixed
        for nm in list(features.CORE_FEATURES) + self._REDEDGE:
            blocks.append(F[:, col[nm]][:, None]); bnames.append(_uniq(nm))
        # bank3 B-spline coefficients (10)
        C, cnames = bspline_features.compute_bspline_matrix(
            self.ds.X, wl, n_basis=n_basis, spectrum_norm=spectrum_norm)
        blocks.append(C); bnames.extend(_uniq(n) for n in cnames)
        # bank4 synthesized Red_Edge_Index = R800/R680 (1)
        rei = np.array([features._R(s, wl, 800) / (features._R(s, wl, 680) + features.EPS) for s in self.ds.X])
        blocks.append(rei[:, None]); bnames.append(_uniq("Red_Edge_Index"))
        # bank5 codegen survivor MTVI1 (1) — sole genuinely-codegen-only formula
        mtvi1 = np.array([self._mtvi1(s, wl) for s in self.ds.X])
        blocks.append(mtvi1[:, None]); bnames.append(_uniq("MTVI1"))
        # bank6 codegen survivor nir_ratio_930_860 (1) — duplicate column of bank1
        blocks.append(F[:, col["nir_ratio_930_860"]][:, None]); bnames.append(_uniq("nir_ratio_930_860"))

        self._F = np.hstack(blocks).astype(float)
        self._names = bnames
        assert self._F.shape[1] == 28, f"expected 28 cols, got {self._F.shape}"

    @staticmethod
    def _mtvi1(spec, wl):
        R = lambda nm: features._R(spec, wl, nm)
        r800, r550, r670 = R(800), R(550), R(670)
        return 1.2 * (1.2 * (r800 - r550) - 2.5 * (r670 - r550))

    def load(self):
        return self._F, self.ds.y, self.ds.trays, {"wavelengths": self.ds.wavelengths}

    def compute_features(self, X, meta):
        return self._F, list(self._names)         # identity passthrough (ignores X)

    def feature_subset(self):
        return list(self._names)

    def class_names(self):
        return {0: "healthy", 1: "diseased"}


class MilkNIRDomain(DataDomain):
    """A SECOND, unrelated spectroscopy dataset — the DataDomain generalization contribution.

    Milk NIR transmittance (Diaz-Olivares et al., Data in Brief 51, 2023; Zenodo 10.5281/zenodo.8263430):
    1224 raw-milk samples, 256-band normalized transmittance `Trans_Tot` = (Sample-Dark)/(White-Dark)
    over 960-1690 nm, with lab references (fat/protein/lactose/urea/SCC). The paper's own task is
    composition REGRESSION; here we frame the clinically-standard BINARY label = subclinical mastitis
    (SCC > `scc_thresh` cells/uL; 200 = the 200k cells/mL cutoff), so the entire tomato classifier stack
    (federated logistic/NN, RuleFit, conformal) runs unchanged. Federated clients = collection week
    (`SET`, 8) or cow (`Cow_ID`, 41) — the milk analogue of trays.

    The tomato named vegetation indices do NOT apply (no chlorophyll/red-edge at 960-1690 nm), so the
    feature basis is the domain-agnostic B-spline functional representation (bspline_features). Regression
    targets are kept on `.targets` for the faithful follow-up task.
    """
    name = "milk_nir"

    def __init__(self, csv_path: str, group: str = "SET", scc_thresh: float = 200.0,
                 n_basis: int = 10, degree: int = bspline_features.DEFAULT_DEGREE,
                 spectrum_norm: str = "mean", log_absorbance: bool = False,
                 cow_clients: int = 0, feature_mode: str = "bspline", named_subset=None,
                 target: str = "SCC", target_thresh=None, extra_specs=()):
        import csv as _csv
        rows = list(_csv.reader(open(csv_path)))
        header, data = rows[0], rows[1:]
        col = {c: i for i, c in enumerate(header)}
        spec = sorted((i for c, i in col.items() if c.startswith("Trans_Tot_")),
                      key=lambda i: int(header[i].rsplit("_", 1)[1]))
        if not spec:
            raise ValueError("no Trans_Tot_* spectral columns found in " + csv_path)

        def f(s):
            try:
                return float(s)
            except (ValueError, TypeError):
                return np.nan

        X = np.array([[f(r[i]) for i in spec] for r in data], dtype=float)
        scc = np.array([f(r[col["SCC"]]) for r in data], dtype=float)
        grp = np.array([str(r[col[group]]) for r in data], dtype=object)
        raw_targets = {t: np.array([f(r[col[t]]) for r in data], dtype=float)
                       for t in ("Fat", "Prot", "Lact", "Urea", "SCC") if t in col}
        if target not in raw_targets:
            raise ValueError(f"target {target!r} not among {list(raw_targets)}")
        tv_full = raw_targets[target]
        ok = np.isfinite(X).all(axis=1) & np.isfinite(tv_full)      # drop missing spectra/target
        self.X = X[ok]
        self.scc = scc[ok]
        self.targets = {t: v[ok] for t, v in raw_targets.items()}   # all compound refs, row-aligned to X
        tv = self.targets[target]
        # binary threshold: explicit > SCC-mastitis default (200) > class-balancing median (composition)
        if target_thresh is not None:
            thr = float(target_thresh)
        elif target == "SCC":
            thr = float(scc_thresh)
        else:
            thr = float(np.median(tv))
        self.target, self.target_thresh_val = target, thr
        self.y = (tv > thr).astype(int)
        grp_ok = grp[ok]
        self.cow_to_client = None
        if group == "Cow_ID" and cow_clients and cow_clients > 0:
            # bin the distinct COWS into cow_clients clients, keeping each cow whole (no cow split
            # across clients -> cross-client = generalization to UNSEEN cows). Greedy sample-count
            # balancing (biggest cows first to the lightest client) -> deterministic, ~equal sizes.
            cows, counts = np.unique(grp_ok, return_counts=True)
            load = np.zeros(int(cow_clients))
            c2c = {}
            for j in np.argsort(-counts):
                k = int(np.argmin(load))
                c2c[cows[j]] = k
                load[k] += counts[j]
            self.cow_to_client = c2c
            self.groups = np.array([f"G{c2c[c]}" for c in grp_ok]).astype(str)
        else:
            pfx = "W" if group == "SET" else ("cow" if group == "Cow_ID" else group + ":")
            self.groups = np.array([pfx + g for g in grp_ok], dtype=object).astype(str)
        self.wavelengths = np.linspace(960.0, 1690.0, self.X.shape[1])
        self.n_basis, self.degree = n_basis, degree
        self.spectrum_norm, self.log_absorbance = spectrum_norm, log_absorbance
        self.group_by, self.scc_thresh = group, scc_thresh
        self.feature_mode = feature_mode          # "bspline" (dense/RuleFit) | "named" (show_work LLM path)
        self.named_subset = (list(named_subset) if named_subset          # which named features are SHOWN
                             else list(milk_features.CORE_MILK_FEATURES))
        # LLM-proposed composite MilkFeature specs appended to the named basis (empty = original bank).
        self.extra_specs = list(extra_specs)

    def load(self):
        return self.X, self.y, self.groups, {"wavelengths": self.wavelengths}

    def compute_features(self, X, meta):
        if self.feature_mode == "named":
            # literature-grounded named milk NIR bands/ratios (interpretable; for the show_work LLM path);
            # extra_specs = LLM-proposed composite indices appended to the fixed 15-feature bank.
            specs = list(milk_features.MILK_FEATURES) + list(self.extra_specs)
            return milk_features.compute_milk_feature_matrix(X, meta["wavelengths"], specs)
        Xs = -np.log10(np.clip(np.asarray(X, float), 1e-6, None)) if self.log_absorbance else X
        return bspline_features.compute_bspline_matrix(
            Xs, meta["wavelengths"], n_basis=self.n_basis, degree=self.degree,
            spectrum_norm=self.spectrum_norm)

    def feature_subset(self):
        if self.feature_mode == "named":
            return list(self.named_subset)
        return bspline_features.bspline_feature_names(self.n_basis)

    def class_names(self):
        if self.target == "SCC" and abs(self.target_thresh_val - 200.0) < 1e-9:
            return {0: "healthy", 1: "mastitis"}          # subclinical-mastitis framing (back-compat)
        t = self.target.lower()
        return {0: f"low_{t}", 1: f"high_{t}"}            # composition framing: below/above the split

    def _is_mastitis(self):
        return self.target == "SCC" and abs(self.target_thresh_val - 200.0) < 1e-9

    def _compound_word(self):
        return {"Fat": "milk fat", "Prot": "milk protein", "Lact": "milk lactose",
                "Urea": "milk urea", "SCC": "somatic cell count"}.get(self.target, self.target)

    def client_labels(self):
        """Client-prompt label WORDS (class0, class1). Mastitis keeps healthy/diseased (continuity with the
        mastitis sweep); composition targets use natural low_x/high_x so the weak 8B reasons about the
        COMPOUND itself, not 'disease' — which would prime the band-citation interpretability test."""
        if self._is_mastitis():
            return ("healthy", "diseased")
        t = self.target.lower()
        return (f"low_{t}", f"high_{t}")

    # --- show_work hooks (used only in feature_mode="named") --------------------------------------
    def meanings(self):
        m = dict(milk_features.meanings())
        for s in self.extra_specs:                        # append LLM-proposed composite meanings
            pre = s.name + " = "
            m[s.name] = s.meaning[len(pre):] if s.meaning.startswith(pre) else s.meaning
        return m

    def instruction(self):
        """Persona override for the show_work prompt (replaces the tomato-leaf plant-pathologist line)."""
        if self._is_mastitis():
            return ("You are an expert dairy scientist screening a RAW MILK sample for subclinical MASTITIS, "
                    "described ONLY by the named near-infrared spectral features below (physically meaningful "
                    "scalars). 'diseased' means high somatic-cell-count subclinical mastitis; 'healthy' means "
                    "a normal low-SCC sample.")
        comp = self._compound_word()
        neg, pos = self.client_labels()
        return (f"You are a dairy-milk NIR chemometrics analyst. A raw-milk sample is described ONLY by the "
                f"named near-infrared spectral features below (physically meaningful scalars). Decide whether "
                f"this sample is HIGH or LOW in {comp} (above vs below the herd median). '{pos}' is the "
                f"HIGH-{comp} class and '{neg}' the LOW-{comp} class — these are just the two class names, with "
                f"NO health meaning; reason ONLY about which of the named spectral bands track {comp}.")

    def worked_example(self):
        if self._is_mastitis():
            return (
                "WORKED CALCULATION EXAMPLE (illustrative — a different, made-up milk sample):\n"
                "Suppose mastitis_lactose_depletion_nd = -0.15. It is the lactose-vs-water contrast; it FALLS "
                "when milk lactose drops, which happens in subclinical mastitis. Healthy milk sits higher (say "
                ">= -0.10); -0.15 < -0.10, so it points toward DISEASED. Written out:\n"
                "CALCULATION:\n"
                "- mastitis_lactose_depletion_nd = -0.15 (lactose-vs-water contrast; falls with mastitis); "
                "healthy >= -0.10; -0.15 < -0.10 => diseased\n"
                "LABEL: diseased\n"
                "RULES:\n"
                "- mastitis_lactose_depletion_nd <= -0.10 -> diseased\n"
                "WHY: a low lactose-water contrast indicates lactose loss from subclinical mastitis.")
        # COMPOSITION: a FORMAT-ONLY example on a MADE-UP placeholder feature (NOT in the menu), so it teaches
        # the CALCULATION/LABEL/RULES shape WITHOUT revealing which real band separates this compound — keeping
        # the "does the LLM pick the physically-correct band?" test unbiased. The client must use REAL features.
        comp = self._compound_word()
        neg, pos = self.client_labels()
        return (
            "WORKED CALCULATION EXAMPLE (illustrative FORMAT ONLY — 'example_band' is a PLACEHOLDER, NOT one of "
            "your features; you MUST instead use the real named features listed above):\n"
            f"Suppose example_band = 0.42 and higher example_band went with more {comp}; if the in-range "
            f"threshold is 0.30, then 0.42 > 0.30, so it points toward {pos}. Written out:\n"
            "CALCULATION:\n"
            f"- example_band = 0.42 (placeholder); threshold 0.30; 0.42 > 0.30 => {pos}\n"
            f"LABEL: {pos}\n"
            "RULES:\n"
            f"- <one of the real features above> <op> <threshold> -> {pos}\n"
            f"WHY: cite the real band whose value most separates {pos} from {neg}.")
