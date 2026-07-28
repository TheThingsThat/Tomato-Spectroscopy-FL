# 01 — Data & Features

**One-line:** The leakage-safe spectra loaders and every feature family (VIS/NIR named indices, B-spline functional basis, brute-force pairwise indices, milk-NIR bands) plus the `DataDomain` wrappers that hand the rest of the pipeline a `(X, y, groups, meta)` + `compute_features` interface.
**Source files:**
- `tomato_fl/data_spectra.py` — leakage-safe tomato CSV loader + tray-grouped split protocols
- `tomato_fl/features.py` — 30 named VIS/NIR vegetation/disease indices for tomato
- `tomato_fl/bspline_features.py` — shared cubic B-spline functional representation
- `tomato_fl/pairwise_features.py` — brute-force enumerated band ratios / normalized differences (no-LLM control)
- `tomato_fl/milk_features.py` — named NIR bands/ratios for the milk dataset
- `tomato_fl/domain.py` — `DataDomain` protocol + 7 concrete domain wrappers
- `tomato_fl/spectra_task.py` — feature dict -> LLM prompt + answer parsing
- `tomato_fl/spectra_evaluator.py` — LLM vs no-LLM rule accuracy scorers

**Read this when:**
- You need to add a new dataset (implement a new `DataDomain`) or a new feature family.
- You are debugging a suspected train/test leak, an off-by-one feature-column mismatch, or a cross-tray transfer collapse.
- You need to know the exact tuple/dict shapes that flow into evaluation/federation.
- You need to know which features are "shown" to the LLM vs which live in the full matrix.

**Related guides:**
- `docs/02_EVALUATION_AND_FEDERATION.md` — `evaluation._core_matrix` (the boundary consumer of everything here), FedAvg/cold-LOTO protocols, RuleFit, conformal. (Consumes this subsystem.)
- `docs/03_RULES_AND_ROUND_LOOP.md` (rules / anchors / round_loop / insight_prompt) — `RuleSet`, `consistent_features` (used by `pairwise_features.select_consistent`), `RoundConfig.attach_ranges`/`restrict_whitelist`. (Downstream of this subsystem; names referenced here.)
- `docs/04_AGENT_AND_CONTRACTS.md` (`tomato_fl/agent/*`) — the row-independence CONTRACT suite that formally checks the invariant this subsystem assumes.

---

## Purpose & role in the project

This subsystem is the entire "data in, named scalars out" front of the pipeline. Everything downstream (federated logistic/NN baselines, RuleFit, the LLM rule-prompt classifier, conformal) consumes a **feature matrix of named columns**, never raw spectra. Two jobs live here:

1. **Load spectra without leaking** (`data_spectra.py`, and the milk loader inside `domain.py`): transposed CSVs, MD5 dedup of the byte-identical `Tray2==Tray1` duplicate, tray-grouped splits so a tray never spans train/test.
2. **Featurize** raw spectra into small, named, physically-meaningful scalars, via several interchangeable feature families, all funneled through the `DataDomain` interface so the round loop is dataset-agnostic (`domain.py:17-33`).

The load-bearing design choice: **featurize ALL of X first, then split by row index** (`evaluation._core_matrix`, `tomato_fl/evaluation.py:28-33`). This is only leakage-safe because every featurizer here is **row-independent** — feature of row `i` depends only on row `i`. This invariant is what the whole subsystem quietly rests on; `clip_saturation` is the one documented violation.

---

## Module-by-module

### `tomato_fl/data_spectra.py`

- **What it does:** Loads all `Tray*_*.csv` from the read-only data dir into a single deduplicated `SpectraDataset` on a common wavelength grid, and provides tray-grouped split iterators + a balanced few-shot sampler. Feature-agnostic: returns raw intensities + metadata only (`data_spectra.py:23-24`).

- **Key public API:**
  - `class SpectraDataset` (`:44-111`) — dataclass holding `X (n_samples, n_wavelengths)` raw intensities, `y` (1=diseased/0=healthy), `trays` (the FL client key, e.g. `'Tray1'`), `src_file`, `spec_id`, `wavelengths` (ascending nm grid), plus `dropped_files`, `n_saturated`, `notes`.
    - `.n_samples` / `.n_wavelengths` (`:67-73`) — shape properties.
    - `.class_balance() -> (n_diseased, n_healthy)` (`:75-76`).
    - `.unique_trays() -> List[str]` sorted (`:78-79`).
    - `.client_indices() -> Dict[str, np.ndarray]` (`:81-83`) — sample indices grouped by tray; the natural federated partition.
    - `.summary() -> str` (`:85-91`) — human-readable one-liner.
    - `.leave_one_tray_out() -> Iterator[(held_tray, train_idx, test_idx)]` (`:94-100`) — the headline non-IID protocol.
    - `.group_kfold(n_splits=None) -> Iterator[(train_idx, test_idx)]` (`:102-111`) — sklearn `GroupKFold` by tray; defaults to one fold per tray.
  - `load_dataset(data_dir=DEFAULT_DATA_DIR, drop_duplicate_files=True, clip_saturation=False, sort_wavelengths=True) -> SpectraDataset` (`:141-233`) — the main entry point.
  - `balanced_sample(indices, y, n, rng) -> np.ndarray` (`:239-258`) — draw ~50/50 diseased/healthy without replacement, own RNG, backfills if one class is short.
  - `_parse_filename(fname) -> (tray, label)` (`:117-124`) — tray/class come from the FILENAME via `_FNAME_RE` (`:41`), NOT internal column names.
  - `_load_one(path)` (`:127-138`) — reads one transposed CSV, returns `(wavelengths, X_file[samples x wl], spec_cols)`.
  - Module constants: `DEFAULT_DATA_DIR` (`:38`, re-exported from `tomato_fl/paths.py`; env-overridable), `SATURATION = 65535.0` (`:40`).

- **Invariants / gotchas:**
  - **CSVs are TRANSPOSED** (`:3-11`): row 0 is an int index (skipped via `header=1`), row 1 header (`wavelength` + sample columns), rows 2..N are one wavelength per row. `_load_one` transposes with `.T` to get samples×wavelengths (`:137-138`). The first column MUST be named `wavelength` or it raises (`:133-134`).
  - **Labels/trays come from the FILENAME**, not the misleading internal column names (healthy files reuse tray7-11 naming) (`:11-12`, `:117-124`). `_FNAME_RE` matches `tray\d+` + `diseased|healthy`, case-insensitive; tray is `.capitalize()`-d to `'Tray3'`.
  - **MD5 dedup** (`:166-175`): byte-identical files are hashed; with `drop_duplicate_files=True` (default) only the first is kept — this drops the `Tray2_day5_diseased.csv == Tray1_day5_diseased.csv` copy, which would otherwise leak Tray1 into every split. The dropped basename is recorded in `dropped_files`.
  - **Raw 16-bit intensities**, not 0-1 reflectance; `65535` is sensor saturation (`:18-19`). `n_saturated` counts cells `>= SATURATION` (`:223`).
  - **`clip_saturation` is a LEAK, left in on purpose** (`:150-160`, `:224-226`): when True it winsorizes each band's top 0.5% down to that band's 99.5th percentile — but the percentile is computed over ALL rows (`np.percentile(X, 99.5, axis=0)`), so a train row's clipped value can depend on the held-out test tray under cold-LOTO. It also reshapes real signal (899 cells moved, only 4 truly at the ceiling), i.e. NOT just "clip saturation". It's a small, documented row-independence violation that sits UPSTREAM of `_core_matrix` where the contract suite never looks; kept as-is to avoid re-numbering published results, flagged in RESULTS_LOG. **NOTE the default mismatch:** `load_dataset` defaults `clip_saturation=False`, but every tomato `DataDomain` in `domain.py` defaults it to `True` — so in practice the leak IS on for tomato runs.
  - **Common-grid logic** (`:186-210`): if all files share an identical wavelength grid (the real case), no resampling; else it intersects rounded grids and `np.interp`s each row onto the common grid. `sort_wavelengths=True` argsorts the grid and applies `order` to columns. The interp branch assumes each file's `wl` is ascending (np.interp requirement) — untested in practice since files are aligned.
  - `X` is always `float64` (`:217`); `y` is int; `trays`/`src_file`/`spec_id` are object/str arrays aligned row-wise.

- **Depends on / used by:** stdlib (`glob`, `hashlib`, `os`, `re`), numpy; `pandas` and `sklearn.model_selection.GroupKFold` imported lazily inside functions. Used by `domain.TomatoSpectraDomain`, `RandomPartitionDomain`, `TomatoBSplineDomain`, `FeatureSourceDomain`, `SDAAPDomain`, `Custom28Domain` (all call `load_dataset`). `balanced_sample` is the few-shot sampler for the round loop.

---

### `tomato_fl/features.py`

- **What it does:** Computes 30 named, rounded, physically-meaningful VIS/NIR scalars per spectrum for the tomato dataset — the inputs rules reference and the compact text rendered into LLM prompts. All features stay within the data's 380-1021 nm range (no SWIR) and prefer scale-invariant forms because raw per-tray magnitude does not transfer (`:7-16`).

- **Key public API:**
  - `@dataclass(frozen=True) FeatureSpec(name, scale_invariant, meaning)` (`:32-36`).
  - `FEATURE_SPECS: List[FeatureSpec]` (`:40-77`) — **the ordered registry of 30 features**; order defines feature-matrix column order and prompt order (`:39`). Families: greenness/red-edge (NDVI, NDRE, GNDVI, PSRI, SR, GI, Cl_rededge, CIgreen, PRI, BRI2, CTR2, mNDVI705, REP_nm, rededge_slope, red_trough_depth, water970_depth, nir_plateau_norm, green_peak_norm), NIR-shape dip features (nir940_depth, nir_ratio_930_860, nir_ratio_950_800, WBI, nir_slope_900_1000), and bacterial-spot pigment/water indices (NPQI, SIPI, NPCI, NDWI970, PSSRb, CRI, ARI).
  - `FEATURE_NAMES: List[str]` (`:79`) — the 30 names in order.
  - `SCALE_INVARIANT: List[str]` (`:80`) — names flagged scale-invariant (all except `nir_plateau_norm`, `green_peak_norm`).
  - `CORE_FEATURES: List[str]` (`:86-92`) — the curated 10-feature interpretable subset (PRI, CTR2, nir_ratio_930_860, NDRE, nir_plateau_norm, WBI, nir_ratio_950_800, red_trough_depth, ARI, NDWI970). **This is what `TomatoSpectraDomain.feature_subset()` returns** — the default set shown to the LLM / used by rules.
  - `compute_features(spec, wavelengths) -> Dict[str, float]` (`:151-196`) — single-spectrum feature dict; returns exactly `FEATURE_NAMES` keys in order.
  - `compute_feature_matrix(X, wavelengths) -> (F[n_samples, 30], FEATURE_NAMES)` (`:199-204`) — vectorized over rows; **row-independent** (row-by-row list comp).
  - `render_features(feats, sigfigs=3, only=None) -> str` (`:207-222`) — compact LLM-safe encoding, e.g. `"NDVI=0.61, ..., REP_nm=718"`; rounds to few sig figs (`_round_sig`, `:225-229`), REP printed as integer nm.
  - Band helpers: `_bi(wl, target_nm)` nearest-band index (`:98-100`), `_R(spec, wl, nm)` reflectance at nearest band (`:103-104`), `_window_mean` (`:107-109`), `_continuum_depth(spec, wl, shoulder_lo, feature_nm, shoulder_hi)` straight-line continuum removal (`:112-123`), `_red_edge` -> `(REP_nm, normalized slope)` from 1st derivative over 680-750 (`:126-135`), `_slope_norm` least-squares slope normalized by window mean (`:138-145`).
  - `EPS = 1e-9` (`:29`).

- **Invariants / gotchas:**
  - **Order is contractual.** `FEATURE_SPECS` order == column order of `compute_feature_matrix` == prompt order. Appending mid-list would silently renumber every stored feature index. Add at the END.
  - `compute_features` returns `{k: float(feats[k]) for k in FEATURE_NAMES}` (`:196`) — the dict is re-keyed strictly to `FEATURE_NAMES`, so any stray key inside `feats` is dropped and any missing one would `KeyError`. Keep the internal `feats` dict and `FEATURE_SPECS` in lockstep.
  - **Nearest-band lookup** (`_bi`) means the "670 nm" band is whatever grid band is closest; features never interpolate between bands (except the window/slope aggregates).
  - `REP_nm` and `rededge_slope` return `nan` if fewer than 3 bands in 680-750 (`:129-130`); `_slope_norm` returns `nan` if <2 bands (`:141-142`). Downstream must tolerate NaN (they are floats, not dropped).
  - `CRI`/`ARI` multiply reciprocal differences by `spec_mean` to self-normalize (`:193-194`), so they are scale-free despite using raw levels; `nir_plateau_norm`/`green_peak_norm` divide window mean by `spec_mean` (`:180-181`) and are the only two flagged non-scale-invariant.
  - `_round_sig` returns `0.0` for exact zero and passes non-finite through unchanged (`:225-229`).

- **Depends on / used by:** numpy only. Used everywhere: `domain.TomatoSpectraDomain.compute_features` (`domain.py:46`), `FeatureSourceDomain`, `SDAAPDomain`, `Custom28Domain`, `pairwise_features` (imports `_ft._bi`, `_ft.EPS`), `spectra_task.render`/`SpectraTask.feature_subset` default, `evaluation`.

---

### `tomato_fl/bspline_features.py`

- **What it does:** Represents each spectrum as a smooth function of wavelength and projects it onto a FIXED cubic B-spline basis shared across all samples; the per-sample basis coefficients are the features (`:11-15`). Mirrors the prior lab paper's B-spline(10) preprocessing (Zhou et al. 2025). Optionally normalizes each spectrum to SHAPE first so per-tray magnitude does not leak into `c0` (`:16-26`).

- **Key public API:**
  - `bspline_design(wavelengths, n_basis=10, degree=3) -> (B[n_wl, n_basis], knots)` (`:42-59`) — clamped cubic B-spline design matrix; each COLUMN is one basis function on the grid; interior knots uniformly spaced, endpoints repeated `degree+1` times. Raises if `n_basis < degree+1` (`:51-52`).
  - `compute_bspline_matrix(X, wavelengths, n_basis=10, degree=3, spectrum_norm="mean") -> (C[n_samples, n_basis], names)` (`:113-128`) — least-squares fit `B @ c = s` for every sample; deterministic, pure numpy/scipy, no network. `C[i]` are the coefficients for row `i`. **Row-independent per column** (lstsq solves each sample's RHS independently). `names = ["bspline_c0", ...]`.
  - `bspline_feature_names(n_basis=10) -> List[str]` (`:77-78`) — `bspline_c0..c{n-1}`.
  - `bspline_peak_wavelengths(wavelengths, n_basis, degree) -> np.ndarray(n_basis,)` (`:81-89`) — the nm where each basis function peaks; anchors each abstract coefficient to a band.
  - `bspline_coef_meanings(wavelengths, n_basis, degree, spectrum_norm="mean") -> Dict[name, str]` (`:92-110`) — plain-language meaning per coefficient for the show-work prompt.
  - `reconstruction_error(X, wavelengths, ...) -> float` (`:131-142`) — mean relative L1 reconstruction error; a diagnostic of curve detail retained.
  - `_normalize(X, mode)` (`:62-74`) — per-spectrum shape normalization; modes `NORM_MODES = ("none","mean","l2","snv")` (`:39`). `"mean"` (default) divides by the row mean (matches `features.py` self-normalization); `"none"` reproduces the paper's raw curve.
  - Constants: `DEFAULT_N_BASIS = 10`, `DEFAULT_DEGREE = 3`, `EPS = 1e-9` (`:36-38`).

- **Invariants / gotchas:**
  - Basis is FIXED and SHARED (deterministic knots), which is the entire reason coefficients are comparable across trays/samples (`:47-49`). Do not refit knots per-sample.
  - `spectrum_norm` choice is a research knob with a known effect: `"mean"` lifts normal trays but **does not fix the Tray1 concept inversion** (representation-invariant) (`:22-26`). `"none"` bakes per-tray magnitude in and transfers worse under LOTO.
  - `design_matrix` clamps wavelengths into `[wl0, wl1]` (`:58`) so out-of-range points don't blow up.
  - `n_basis` default 10 is the grid-searched optimum from the lab paper; `FeatureSourceDomain`/`MilkNIRDomain` use 12/10 respectively — do not assume 10 everywhere.
  - `_normalize("snv")` centers AND scales (mean 0, std 1) — changes coefficient scale meaning vs `"mean"`.

- **Depends on / used by:** numpy, `scipy.interpolate.BSpline`. Used by `TomatoBSplineDomain`, `FeatureSourceDomain`, `Custom28Domain`, `MilkNIRDomain` (default milk basis), and the SDAAP/agent paths.

---

### `tomato_fl/pairwise_features.py`

- **What it does:** The **no-LLM control**. Brute-force enumerates the same class of composite the LLM proposes — band ratios `R_a/R_b` and normalized differences `(R_a-R_b)/(R_a+R_b)` — over a coarse wavelength grid, then materializes/selects them, so you can test whether the LLM's *choice* of composite beats dumb enumeration + classical selection (experiment E1) (`:1-8`).

- **Key public API:**
  - `@dataclass(frozen=True) PairSpec(kind, a, b)` (`:38-53`) — `kind ∈ {"ratio","nd"}`, `a`/`b` are nm; `.name` e.g. `r_670_800` / `nd_670_800`, `.meaning` a human string.
  - `band_grid(wavelengths, step=18.0) -> List[float]` (`:59-70`) — evenly spaced grid over [min,max], each point snapped to the nearest ACTUAL band (via `_ft._bi`) so ratios use real measurements.
  - `enumerate_pairwise(wavelengths, step=18.0) -> (specs, names)` (`:73-86`) — all ordered ratios (`a!=b`) and unordered normalized differences (`a<b`); ~1500-1900 candidates.
  - `materialize(specs, X, wavelengths) -> (M[n_samples, n_specs], names)` (`:89-105`) — vectorized; caches one column per distinct band; **inherently scale-invariant** (per-sample gain cancels in both forms), so no self-normalization needed; `nan_to_num`s the output.
  - `effective_rank(F) -> float` (`:119-127`) — participation-ratio effective rank over the correlation-matrix eigenvalues (diversity probe).
  - `mean_abs_corr(F) -> float` (`:130-136`) — mean |off-diagonal correlation| (redundancy probe).
  - `rank_by_auc(F, names, y, train_idx) -> List[str]` (`:153-159`) — names sorted by descending `|AUC-0.5|` on TRAINING rows only (deterministic tie-break by name).
  - `select_by_auc(F, names, y, train_idx, K) -> List[str]` (`:162-165`) — naive top-K (overfits K-of-many on small n).
  - `select_consistent(F, names, y, train_idx, dual_train, K, min_margin=0.05) -> (chosen, n_consistent)` (`:168-184`) — steelman selector: keep only cross-tray-sign-consistent features (via `anchors.consistent_features`), then top-K by AUC, padding to matched-K if fewer than K are consistent.
  - `select_random(names, K, rng) -> List[str]` (`:187-192`) — null floor.
  - `EPS = _ft.EPS` (`:35`).

- **Invariants / gotchas:**
  - **All selectors operate on TRAINING rows only** (`:139-141`) — leakage-clean by construction; `select_consistent` additionally applies the cross-tray transfer gate on training trays.
  - `materialize` output columns align 1:1 with `specs`/`names` order; NaN/Inf coerced to 0 (`:104`).
  - `_auc_sep` returns 0 for a single-class column and swallows exceptions (`:142-150`) — a degenerate feature ranks last, never crashes.
  - `select_consistent` returns a **2-tuple** `(chosen, n_consistent)` — the second element is the true count of consistent features BEFORE padding; callers must unpack both.
  - Grid `step` is a real overfitting-test knob: coarse enough that top-K selection can overfit (`:63`).

- **Depends on / used by:** numpy, `sklearn.metrics.roc_auc_score`, `tomato_fl.features as _ft` (`_bi`, `EPS`), and `tomato_fl.anchors.consistent_features` (`:32-33`) — see `docs/03`. Used by the pairwise/brute-force experiment scripts.

---

### `tomato_fl/milk_features.py`

- **What it does:** Named, interpretable NIR band/ratio features for the MILK dataset (960-1690 nm) — the milk analogue of the tomato vegetation indices, so the show-work LLM path can reason over physically named scalars on milk too (`:1-8`). Provides a domain-agnostic evaluator (band-average, ratio, normalized-difference, continuum-depth) plus a populated literature bank.

- **Key public API:**
  - `@dataclass(frozen=True) MilkFeature(name, kind, bands, window=6.0, meaning="", relevance="general")` (`:24-32`) — `kind ∈ {"band","ratio","normalized_difference","continuum_depth"}`; `bands` tuple order is `band=(c,)`, `ratio/nd=(a,b)`, `continuum_depth=(center, lo, hi)`; `window` = ±nm averaged around each band.
  - `absorbance(T) -> np.ndarray` (`:34-36`) — transmittance -> `A = -log10(clip(T, EPS, None))`. All milk formulas act on ABSORBANCE.
  - `compute_milk_feature_matrix(T, wavelengths, specs) -> (F[n_samples, n_specs], names)` (`:63-70`) — the featurizer; converts T->A once, evaluates each spec. Returns `(len(T), 0)` matrix if `specs` empty. **Row-independent.**
  - `from_bank(features: Sequence[dict]) -> List[MilkFeature]` (`:73-81`) — build specs from the literature-workflow bank dicts (`name`/`kind`/`bands_nm`/`window_nm`/`meaning_for_llm`/`relevance`).
  - `meanings() -> Dict[name, str]` (`:168-175`) — name->meaning with the leading `"name = "` prefix stripped (prompt already prints the name).
  - `MILK_FEATURES: List[MilkFeature]` (`:90-124`) — the 15-feature literature bank (fat/protein/lactose/water bands + mastitis ratios/nd/continuum-depth).
  - `CORE_MILK_FEATURES: List[str]` (`:127-131`) — the 8 features shown to the show-work LLM (4 mastitis-priority + composition anchors). Default `MilkNIRDomain.named_subset`.
  - `FEATURE_NAMES: List[str]` (`:133`) — all 15 names.
  - `MILK_SUBSETS: dict` (`:136-143`) — nested size-sweep subsets `core4 ⊂ core8 ⊂ core12 ⊂ all15`.
  - `MILK_COMPOUND_RANGES: dict` (`:149-165`) — literature normal/mastitis ranges per compound (fat/protein/lactose/urea/SCC) with source citations; describes the COMPONENTS, not the spectral-feature numeric scale (that comes at runtime via `RoundConfig.attach_ranges`).
  - Internal: `_band` (`:39-44`), `_eval` (`:47-60`). `EPS = 1e-6` (`:21`).

- **Invariants / gotchas:**
  - Input is TRANSMITTANCE (`Trans_Tot`); features are computed on `-log10(T)`. Passing absorbance in would double-log.
  - `_band` averages over `[center±window]`, falling back to the nearest single pixel if the window is empty (`:41-43`); `_eval` `nan_to_num`s every result (`:60`).
  - `continuum_depth` interprets `bands=(center, lo, hi)` and returns absorbance depth above a linear baseline between the two shoulders (`:53-57`) — sign convention: positive = a peak above baseline.
  - The module was written to be inert until `MILK_FEATURES` was filled; it is now populated (`:90-124`) but the docstring line "inert until MILK_FEATURES is filled" (`:11-12`) is stale.
  - `meanings()` strips only an EXACT `"<name> = "` prefix; specs whose `meaning` doesn't start that way are returned verbatim.

- **Depends on / used by:** numpy only. Used by `domain.MilkNIRDomain` (`feature_mode="named"` path calls `compute_milk_feature_matrix`, `meanings`, `CORE_MILK_FEATURES`) and the milk index/RuleFit scripts.

---

### `tomato_fl/domain.py`

- **What it does:** Defines the `DataDomain` protocol — the data-agnostic interface the round loop talks to — and 7 concrete wrappers (`class` defs at `:17,35,55,88,127,209,260,334` — `DataDomain` base + 7). A new dataset = a new `DataDomain` with the loop unchanged (`:1-6`).

- **Key public API:**
  - `class DataDomain` (`:17-32`) — duck-typed protocol. Methods to implement:
    - `load() -> (X, y, groups, meta)` (`:21-23`) — `groups` = federated client key per sample; `meta` is a dict (must carry `"wavelengths"` for spectra featurizers).
    - `compute_features(X, meta) -> (F, feature_names)` (`:25-26`).
    - `feature_subset() -> List[str]` (`:28-29`) — which named features are SHOWN to the LLM / used by rules.
    - `class_names() -> Dict[int, str]` (`:31-32`, default `{0:"healthy",1:"diseased"}`).
  - `TomatoSpectraDomain(clip_saturation=True)` (`:35-52`) — the canonical tomato domain. `load` returns raw `ds.X`, `ds.y`, `ds.trays`, `meta={"wavelengths": ...}`; `compute_features` -> `features.compute_feature_matrix` (all 30); `feature_subset` -> `features.CORE_FEATURES` (10).
  - `RandomPartitionDomain(n_clients=4, seed=0, clip_saturation=True)` (`:55-85`) — subclass that replaces tray grouping with a seeded, class-stratified round-robin random assignment to `R0..R{K-1}` clients (Zhou homogeneous partition control). Only `load()`'s `groups` change; X/features/subset identical to tray domain.
  - `TomatoBSplineDomain(n_basis=10, degree=3, spectrum_norm="mean", clip_saturation=True)` (`:88-124`) — B-spline functional representation. **`load()` returns the coefficient matrix `self._C` AS X** (`:110-114`), with `meta` also carrying `raw_X`, `bspline_names`, `spectrum_norm`. `compute_features` **returns the precomputed `self._C` verbatim, IGNORING its `X` arg** (identity passthrough, `:116-118`). `feature_subset` -> `bspline_c0..`.
  - `FeatureSourceDomain(source="both", n_basis=12, degree=3, spectrum_norm="mean", index_subset=None, clip_saturation=True)` (`:127-206`) — A/B feature basis. `SOURCES=("indices","bspline","both")` (`:146`). The FULL matrix ALWAYS carries both blocks (30 indices + n_basis coefficients, `compute_features` `:163-168`); only `feature_subset()`/`meanings()`/`worked_example()` change with `source` (`:170-206`). Extra hooks: `meanings()` (`:177-181`), `worked_example()` (`:183-206`, returns a coefficient-anchored example only for `source="bspline"`, else `None`).
  - `SDAAPDomain(rag_artifact, clip_saturation=True, fallback_subset=None, novel_only=False)` (`:209-257`) — augments tomato with a one-time SDAAP RAG bootstrap. `compute_features` appends NEW literature index columns computed from raw spectra (`:241-248`); `feature_subset` returns the RAG candidate set (or novel-only, or CORE fallback). Extra `meanings()` hook (`:253-257`). Imports `tomato_fl.sdaap.bootstrap`/`index_bridge` lazily.
  - `Custom28Domain(n_basis=10, spectrum_norm="mean", clip_saturation=True)` (`:260-331`) — rebuilds the LUMIR "all-engines" 28-feature vector natively (26/28 cols reuse `features`+`bspline_features`; only `MTVI1` and `Red_Edge_Index=R800/R680` are ported closed forms, `:303-319`). Preserves concat order and **duplicate COLUMNS** (`NDRE`, `nir_ratio_930_860` appear twice); duplicate NAMES suffixed `#k` via `_uniq` (`:285-291`) so `_core_matrix`'s name->column lookup stays 1:1. `load()` returns the 28-matrix AS X; `compute_features` **identity-passthrough, ignores X** (`:324-325`). Asserts 28 columns (`:313`).
  - `MilkNIRDomain(csv_path, group="SET", scc_thresh=200.0, n_basis=10, degree=3, spectrum_norm="mean", log_absorbance=False, cow_clients=0, feature_mode="bspline", named_subset=None, target="SCC", target_thresh=None, extra_specs=())` (`:334-514`) — the second, unrelated dataset. Parses milk CSV inline (`:356-411`): reads `Trans_Tot_*` columns sorted by band index, builds binary label `(target_value > thr)`, drops rows with non-finite spectra/target, keeps all compound refs on `.targets`. Clients = collection week `SET` (prefix `W`), or cow (`Cow_ID`, prefix `cow`, or binned into `cow_clients` whole-cow clients `G{k}`). `wavelengths = linspace(960, 1690, n_bands)` (`:411`). `compute_features` (`:424-433`): `feature_mode="named"` -> `milk_features.compute_milk_feature_matrix` (bank + `extra_specs`); else B-spline coefficients (optionally on `-log10` absorbance). Extra show-work hooks: `class_names`/`client_labels`/`meanings`/`instruction`/`worked_example` (`:440-514`), all branching on `_is_mastitis()` (SCC target at threshold 200).

- **Invariants / gotchas:**
  - **Two domains ignore their `compute_features(X, ...)` argument** — `TomatoBSplineDomain` (`:116-118`) and `Custom28Domain` (`:324-325`) return a precomputed matrix regardless of `X`. This is safe ONLY because they also return that same matrix from `load()`, so the standard `_core_matrix` path (`load()` then `compute_features(X, meta)`) sees consistent rows. **Latent landmine:** any caller that featurizes a DIFFERENT `X` (e.g. a subset, a perturbed/robustness `X`, an agent that re-featurizes a held-out slice) will get the FULL precomputed matrix back, silently mismatched in row count/content. `FeatureSourceDomain`/`SDAAPDomain`/`TomatoSpectraDomain`/`MilkNIRDomain` do NOT have this problem — they honestly recompute from `X`. See `scripts/run_robustness.py` `build_ctx` and the agent's `task.py:219` twin, which re-featurize.
  - `FeatureSourceDomain` full matrix is `hstack([F(30 indices), C(n_basis)])` and the corresponding names concatenated (`:168`); a subset name must exist in that combined list or `_core_matrix`'s `names.index(n)` will `ValueError`. Pair with `RoundConfig.restrict_whitelist=True` so a client shown only the B-spline block cannot cite an index it never saw (`:142-144`).
  - `RandomPartitionDomain._assign` guarantees every client is dual-class (round-robin per class), unlike real trays where Tray2 is single-class (`:71-81`).
  - `MilkNIRDomain` threshold precedence: explicit `target_thresh` > SCC-default 200 > class-balancing median for composition targets (`:385-390`). `class_names`/`client_labels`/`instruction`/`worked_example` all change wording between the mastitis framing (healthy/diseased) and composition framing (low_x/high_x) — do not assume "diseased" language on non-SCC targets.
  - All tomato domains default `clip_saturation=True` (the documented leak), overriding `load_dataset`'s `False` default.
  - `Custom28Domain` keeps duplicate feature VALUES intentionally (to match the SVM input) — the `#k`-suffixed names are the only thing distinguishing them.

- **Depends on / used by:** imports `bspline_features`, `data_spectra`, `features`, `milk_features` (`:14`); `sdaap.bootstrap`/`index_bridge` lazily. Consumed by `evaluation._core_matrix` (`evaluation.py:28-33`), `round_loop.run_insight_refinement`, `agent/task.py`, and every `scripts/run_*.py`.

---

### `tomato_fl/spectra_task.py`

- **What it does:** Turns a per-sample feature dict + optional ruleset + optional few-shot into a NaviGator prompt, and parses the free-text answer back to a 1/0 label. Realizes the hybrid design: the black-box LLM is the classifier, driven by a discrete rule-prompt (`:1-9`).

- **Key public API:**
  - `@dataclass Example(features: Dict[str,float], label: int, tray: str="")` (`:25-29`).
  - `make_examples(F, y, feature_names, indices, trays=None) -> List[Example]` (`:32-40`) — builds `Example`s for a list of row indices; `features` dict is keyed by `feature_names` in matrix-column order.
  - `@dataclass SpectraTask(feature_subset=CORE_FEATURES, sigfigs=3, instruction=...)` (`:43-72`):
    - `.render(feats) -> str` (`:53-54`) — `features.render_features` restricted to `feature_subset`.
    - `.build_prompt(feats, ruleset=None, fewshot=None, bare=False) -> str` (`:56-72`) — assembles instruction + (ruleset text unless `bare`) + few-shot examples + the target features + `"Answer (one word, healthy or diseased):"`.
    - `.parse(text) -> Optional[int]` (`:74-88`, staticmethod) — maps free text to 1=diseased/0=healthy; looks after the last `"answer:"`, scans lines in reverse, "last mention wins"; returns `None` if neither word appears.
  - Constants: `VERBALIZER = {0:"healthy",1:"diseased"}`, `LABEL_WORDS = ("healthy","diseased")` (`:21-22`).

- **Invariants / gotchas:**
  - `feature_subset` defaults to `features.CORE_FEATURES` (`:46`); rendering only includes those names, so a rule referencing an unshown feature won't appear in the prompt.
  - `parse` heuristics: a line with both words resolves by which appears LAST (`rfind`, `:87`); `None` when unparseable — callers treat `None` as wrong (`spectra_evaluator.py:48`).
  - Tomato-specific instruction string is hardcoded (`:49-51`); milk uses `MilkNIRDomain.instruction()` instead (the round loop swaps it in).

- **Depends on / used by:** `tomato_fl.features` (render), `tomato_fl.rules` (`CLASS_NAMES`, `RuleSet`). Used by `SpectraEvaluator` and the round loop / live-experiment scripts.

---

### `tomato_fl/spectra_evaluator.py`

- **What it does:** Bridges `SpectraTask` + a black-box LLM into accuracy signals. Two scorers: the LLM classifier (costs queries, concurrent) and the cheap no-LLM `RuleSet` scorer that the inner-loop optimizer drives (`:1-13`).

- **Key public API:**
  - `SpectraEvaluator(task, llm, concurrency=4)` (`:26-30`).
  - `.llm_accuracy(examples, ruleset=None, fewshot=None) -> float` (`:38-49`) — builds a prompt per example, calls `llm.complete`, parses, scores; uses a `ThreadPoolExecutor` when `concurrency>1`. `None` predictions count as wrong.
  - `.make_llm_eval_fn(examples, fewshot=None) -> (ruleset -> acc)` (`:51-54`) — closure for an LLM-in-the-loop search step.
  - `rule_accuracy(ruleset, examples) -> float` (`:57-62`, staticmethod) — no-LLM scorer via `ruleset.predict_one(ex.features)`.
  - `make_rule_eval_fn(examples) -> (ruleset -> acc)` (`:64-67`, staticmethod) — the bandit/optimizer objective.
  - `_predict_one(ex, ruleset, fewshot)` (`:33-36`) — one LLM prompt+parse.

- **Invariants / gotchas:**
  - The LLM interface contract is just `llm.complete(prompt) -> str` (`:36`); any object with that method works (real NaviGator client or a mock).
  - Empty `examples` -> `0.0` (`:41-42`, `:59-60`), not NaN.
  - Only `llm_accuracy` costs queries; `rule_accuracy` is the inner-loop objective so LLM calls are spent validating, not searching (`:6-9`). `llm_accuracy` therefore costs latency and rate-limit headroom, not a scarce dollar budget (there is no ~$25 cap — see [10](10_LANDMINES_AND_CONSTRAINTS.md) §2). ⚠️ **REVERTED 2026-07-28 — the cap is REAL.** The API returns `budget_exceeded: Current cost 125.40, Max budget 25.0`. The 2026-07-27 retraction below was wrong; see CLAUDE.md constraint 2 and R107.

- **Depends on / used by:** `tomato_fl.rules.RuleSet`, `tomato_fl.spectra_task.{Example, SpectraTask}`. Used by the round loop and live-experiment scripts.

---

## Data structures & contracts

- **`SpectraDataset`** (`data_spectra.py:44-64`): `X (n,W) float`, `y (n,) int {0,1}`, `trays (n,) str`, `src_file (n,) str`, `spec_id (n,) str`, `wavelengths (W,) float ascending`, `dropped_files List[str]`, `n_saturated int`, `notes List[str]`.
- **`DataDomain.load()` return**: `(X: np.ndarray, y: np.ndarray, groups: np.ndarray, meta: dict)`. `groups` = federated client key per row; `meta["wavelengths"]` required by spectra featurizers. B-spline/Custom28 return their feature matrix AS `X`.
- **`DataDomain.compute_features()` return**: `(F: np.ndarray[n, n_features], feature_names: List[str])`. `len(feature_names) == F.shape[1]`, and every `feature_subset()` name MUST be in `feature_names`.
- **`_core_matrix(domain)` 7-tuple** (`evaluation.py:28-33`) — the boundary every consumer unpacks: `(F, names, subset, Fc, y, groups, ci)` where `subset = domain.feature_subset()`, `ci = [names.index(n) for n in subset]`, `Fc = F[:, ci]`. **This is the contract to match for any new domain or featurizer.**
- **`FeatureSpec(name, scale_invariant, meaning)`** and **`MilkFeature(name, kind, bands, window, meaning, relevance)`** — the two feature-registry record types.
- **`PairSpec(kind, a, b)`** with `.name`/`.meaning` — brute-force index record.
- **`Example(features: Dict[str,float], label: int, tray: str)`** — the per-sample prompt payload.
- **Milk CSV contract** (`domain.py:356-372`): header row + data rows; spectral columns named `Trans_Tot_<idx>`; reference columns `Fat/Prot/Lact/Urea/SCC`; grouping columns `SET`/`Cow_ID`.

---

## How it connects to the rest of the system

**Inbound:** `scripts/run_*.py` and tests construct a `DataDomain` (usually `TomatoSpectraDomain()` or a variant) and pass it to `evaluation._core_matrix` or `round_loop.run_insight_refinement`.

**The boundary function** `evaluation._core_matrix(domain)` (`evaluation.py:28-33`) calls `domain.load()` then `domain.compute_features(X, meta)` **on the full X**, then splits by row index downstream. This "featurize-all-then-split" is leakage-safe **only because every featurizer here is row-independent** — the feature of row `i` uses only row `i` (verified per-family above; the one exception is `clip_saturation`, applied inside `load_dataset` upstream of `_core_matrix`). The agent's `contracts.py`/`task.py` formalize and re-check this invariant (`agent/contracts.py:345`, `agent/task.py:219`).

**Outbound:**
- Feature matrices flow into `evaluation`'s FedAvg/cold-LOTO baselines, `rulefit`, and `conformal` (see `docs/02`).
- Named features + `feature_subset` + `meanings()`/`instruction()`/`worked_example()` flow into `round_loop` -> `insight_prompt` -> `spectra_task.build_prompt` -> the LLM (see `docs/03`).
- `spectra_task`/`spectra_evaluator` are the LLM-facing scorers used by the round loop and `scripts/run_live_experiment.py`.
- `pairwise_features.select_consistent` reaches into `anchors.consistent_features` (the cross-tray transfer gate, `docs/03`).
- `RoundConfig.attach_ranges` (`round_loop.py:91`, `:372`) reads training-data ranges + (for milk) `MILK_COMPOUND_RANGES`; `restrict_whitelist` (`round_loop.py:86`, `:408-413`) gates cited rules to the shown `subset`.

---

## Gotchas & landmines specific to this subsystem

- **`clip_saturation` is a real (small) leakage** and it is ON by default for every tomato `DataDomain` (`domain.py` defaults `True`) even though `load_dataset` defaults it `False`. It reshapes ~899 cells (only 4 truly saturated) and its per-band 99.5th percentile is computed over all rows including the held-out tray (`data_spectra.py:150-160`, `:224-226`). It sits upstream of `_core_matrix`, so the contract suite never catches it.
- **`TomatoBSplineDomain` and `Custom28Domain` `compute_features` ignore their `X` argument** and return a precomputed matrix (`domain.py:116-118`, `:324-325`). Any code that expects `compute_features(X_subset)` to featurize just `X_subset` (robustness perturbations, agent re-featurization of a slice, a caller passing a different X) will silently get the full original matrix, mismatched in rows. Only these two identity-passthrough domains have this trap.
- **Feature order is a contract.** `features.FEATURE_SPECS` order == column order == prompt order; `FeatureSourceDomain`/`Custom28`/`SDAAP` concatenate blocks in a fixed order. Inserting a feature mid-list renumbers stored indices. Append at the end.
- **`Custom28Domain` deliberately has duplicate feature columns** (NDRE, nir_ratio_930_860 appear twice); only the `#k` name suffix disambiguates them for `names.index()` lookups (`domain.py:285-291`). Do not "dedupe" them.
- **Tray/label come from the FILENAME**, and internal spectrum column names are deliberately misleading (healthy files reuse tray7-11 naming). Never trust `spec_id` for label/tray (`data_spectra.py:11-12`).
- **The `Tray2==Tray1` byte-identical duplicate** is only dropped when `drop_duplicate_files=True` (the default). Turning it off silently leaks Tray1 into every split (`data_spectra.py:14-18`, `:166-175`).
- **`_bi` nearest-band lookup** means a "670 nm" feature silently uses whatever band is closest; on a coarse or shifted grid the "670" band may be several nm off. Same rule in `features`, `pairwise_features`, `Custom28`.
- **Milk features act on absorbance** `-log10(T)`; feeding absorbance in (or forgetting `Trans_Tot` is transmittance) double-logs (`milk_features.py:34-36`).
- **`MilkNIRDomain` label wording flips** between mastitis (healthy/diseased) and composition (low_x/high_x) framings — every prompt hook branches on `_is_mastitis()` (SCC target at exactly threshold 200). Don't hardcode "diseased" for non-SCC milk targets.
- **`FeatureSourceDomain` always carries both index and B-spline blocks in the full matrix**; only `feature_subset()` changes across `indices`/`bspline`/`both`. Forgetting `restrict_whitelist=True` lets a "bspline-only" client cite an index it was never shown (`domain.py:142-144`).

## Open questions / TODO / dead-code observed

- **Stale docstring:** `milk_features.py:11-12` still says the module "is inert until MILK_FEATURES is filled," but `MILK_FEATURES` is now fully populated with 15 specs (`:90-124`).
- **`data_spectra.py` non-aligned interp branch** (`:193-210`) is effectively dead in practice (all real files share an identical grid, `aligned=True`), and it assumes each per-file `wl` is ascending for `np.interp` — untested against a genuinely misaligned/descending grid.
- **`clip_saturation` leak is knowingly retained** (documented in the docstring and RESULTS_LOG) rather than fixed, to avoid re-numbering published tomato results (`data_spectra.py:150-160`). A future agent re-running from scratch should decide whether to keep it.
- **`spectra_task.py` imports `CLASS_NAMES`** from `tomato_fl.rules` (`:19`) but does not use it in this module (only `RuleSet` is used) — a harmless unused import.
- **`from_bank` / `MILK_COMPOUND_RANGES`** exist to be wired by the milk feature-bank + ranges workflows; confirm the current caller path (round loop `attach_ranges`) actually consumes `MILK_COMPOUND_RANGES` before relying on it — I traced `attach_ranges` to `round_loop.py:91/372` but did not read that block in full for this guide (see `docs/03`).

## Uncertainties

- I did not open the actual tomato CSV files or the milk CSV; the transposed layout, the `Tray2==Tray1` duplicate, and the `Trans_Tot_*` column scheme are taken from the code + docstrings, not verified against the raw data (the data dir is read-only and out of scope to re-derive here).
- The exact number of tomato wavelength bands (referred to loosely as "~300 bands" / "300-band" in docstrings) is not asserted anywhere I read; `n_wavelengths` is whatever the CSVs contain. Feature counts I state (30 tomato indices, 15 milk features, 28 Custom28 columns) are counted directly from the source lists.
- `RoundConfig.attach_ranges`/`restrict_whitelist` behavior is summarized from grep hits (`round_loop.py:86,91,372,408-413`), not a full read of `round_loop.py`; treat the precise range-injection semantics as owned by `docs/03`.
