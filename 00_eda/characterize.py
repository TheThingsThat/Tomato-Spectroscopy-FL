"""
EDA / characterization of the tomato leaf VIS-NIR spectroscopy dataset.

Data layout (IMPORTANT): each CSV is TRANSPOSED.
  - row 0 : integer index header (0,1,2,...)
  - row 1 : header row; first column == "wavelength", remaining columns are
            individual spectral samples e.g. "tray1-spec-0".
  - rows 2..N : one WAVELENGTH per row (nm) with that wavelength's intensity
            for every sample column.

So a per-sample feature matrix X (samples x wavelengths) requires TRANSPOSING:
  wavelength column -> feature axis, each "spec" column -> one sample (row of X).

CLASS label comes from the FILENAME (diseased vs healthy), NOT the internal
column names (healthy files internally reuse tray7-11 naming -> ignore).
Files have DIFFERENT numbers of sample columns.
"""

import os
import glob
import json
import sys
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

warnings.filterwarnings("ignore")
np.random.seed(0)

from tomato_fl.paths import EDA_DIR as OUT_DIR, TOMATO_DATA_DIR as DATA_DIR  # noqa: E402
os.makedirs(OUT_DIR, exist_ok=True)

results = {}  # collected for JSON dump


def load_file(path):
    """Return (wavelengths np.array, X_file samples x wavelengths, n_samples, colnames)."""
    # row 0 is the integer index header -> use as header then drop, OR just read
    # raw with header=None and handle manually. We read with header=1 so the
    # "wavelength"/spec names become column headers, skipping the integer row.
    df = pd.read_csv(path, header=1)
    # first column is 'wavelength'
    wl_col = df.columns[0]
    assert wl_col.strip().lower() == "wavelength", f"unexpected first col {wl_col} in {path}"
    wavelengths = df[wl_col].to_numpy(dtype=float)
    spec_cols = [c for c in df.columns if c != wl_col]
    # values: wavelengths (rows) x samples (cols)
    vals = df[spec_cols].to_numpy(dtype=float)
    # transpose -> samples x wavelengths
    Xf = vals.T
    return wavelengths, Xf, len(spec_cols), spec_cols


files = sorted(glob.glob(os.path.join(DATA_DIR, "Tray*.csv")))
print("Found %d CSV files" % len(files))

per_file = []
all_wl = []
loaded = []  # (fname, tray, label, wavelengths, Xf, spec_cols)

for path in files:
    fname = os.path.basename(path)
    base = fname.replace(".csv", "")
    # parse Tray{n}_day5_{class}
    parts = base.split("_")
    tray = parts[0]                      # 'Tray1'
    label_str = parts[-1].lower()        # 'diseased' / 'healthy'
    label = 1 if label_str == "diseased" else 0
    wl, Xf, n, cols = load_file(path)
    all_wl.append(wl)
    loaded.append((fname, tray, label, label_str, wl, Xf, cols))
    per_file.append({
        "filename": fname,
        "class": label_str,
        "tray": tray,
        "n_spectra": int(n),
        "n_wavelengths": int(len(wl)),
        "wl_min_nm": float(np.min(wl)),
        "wl_max_nm": float(np.max(wl)),
        "internal_naming_example": cols[0] if cols else None,
    })
    print(f"{fname:32s} class={label_str:9s} n_spectra={n:3d} "
          f"n_wl={len(wl)} wl=[{wl.min():.2f},{wl.max():.2f}] e.g.{cols[0]}")

# ---- wavelength alignment check across files ----
ref_wl = all_wl[0]
aligned = all(len(w) == len(ref_wl) and np.allclose(w, ref_wl, atol=1e-6) for w in all_wl)
print("\nWavelength axes identical across all files:", aligned)
if aligned:
    common_wl = ref_wl.copy()
    wl_note = "All 10 files share an IDENTICAL wavelength grid; no resampling needed."
else:
    # intersect to common grid by rounding to 2 decimals and taking intersection
    rounded = [np.round(w, 2) for w in all_wl]
    common = set(rounded[0])
    for r in rounded[1:]:
        common &= set(r)
    common_wl = np.array(sorted(common))
    wl_note = ("Wavelength grids differed; intersected on rounded(2dp) common grid "
               f"-> {len(common_wl)} wavelengths kept.")
print(wl_note)

# ---- build full feature matrix on common grid ----
X_list, y_list, tray_list, file_list = [], [], [], []
for (fname, tray, label, label_str, wl, Xf, cols) in loaded:
    if aligned:
        Xc = Xf
    else:
        # map each sample onto common grid via interpolation
        Xc = np.vstack([np.interp(common_wl, wl, row) for row in Xf])
    X_list.append(Xc)
    y_list.append(np.full(Xc.shape[0], label))
    tray_list.append([tray] * Xc.shape[0])
    file_list.append([fname] * Xc.shape[0])

X = np.vstack(X_list)
y = np.concatenate(y_list)
trays = np.array([t for sub in tray_list for t in sub])
src_files = np.array([f for sub in file_list for f in sub])
wavelengths = common_wl

n_total, n_wl = X.shape
n_dis = int((y == 1).sum())
n_hea = int((y == 0).sum())
print(f"\nFull matrix X = {X.shape}  (samples x wavelengths)")
print(f"Class balance: {n_dis} diseased / {n_hea} healthy")

# ---- data quirks ----
import hashlib
n_nan = int(np.isnan(X).sum())
n_neg = int((X < 0).sum())
xmin, xmax, xmean = float(np.nanmin(X)), float(np.nanmax(X)), float(np.nanmean(X))
# duplicate sample rows?
uniq_rows = np.unique(X, axis=0).shape[0]
n_dup_rows = int(n_total - uniq_rows)
n_saturated = int((X >= 65535).sum())
print(f"\nQuirks: NaNs={n_nan}  negatives={n_neg}  "
      f"value range=[{xmin:.1f},{xmax:.1f}] mean={xmean:.1f}  dup_rows={n_dup_rows}  "
      f"saturated(>=65535)={n_saturated}")

# ---- DUPLICATE FILE detection (md5 of raw bytes) ----
file_md5 = {}
for path in files:
    with open(path, "rb") as fh:
        file_md5[os.path.basename(path)] = hashlib.md5(fh.read()).hexdigest()
dup_pairs = []
seen = {}
for fn, h in file_md5.items():
    if h in seen:
        dup_pairs.append((seen[h], fn))
    else:
        seen[h] = fn
if dup_pairs:
    print("  !! DUPLICATE FILES (identical bytes):")
    for a, b in dup_pairs:
        print(f"     {a}  ==  {b}")

quirks = {
    "n_nan": n_nan,
    "n_negative_values": n_neg,
    "value_min": xmin,
    "value_max": xmax,
    "value_mean": xmean,
    "n_duplicate_sample_rows": n_dup_rows,
    "n_saturated_at_65535": n_saturated,
    "duplicate_file_pairs": dup_pairs,
    "internal_naming_note": ("Healthy files internally reuse tray7-11 spec names; "
                             "Tray2_diseased reuses tray1-spec names AND is a byte-"
                             "identical copy of Tray1_diseased."),
}

# =====================================================================
# 3. BASELINES with StratifiedKFold CV
# =====================================================================
N_SPLITS = 5
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=0)


def cv_report(name, est, Xmat, yvec):
    scores = cross_val_score(est, Xmat, yvec, cv=skf, scoring="accuracy")
    # in-sample (fit on all, score on all) for overfit-gap
    est_full = est
    est_full.fit(Xmat, yvec)
    insample = accuracy_score(yvec, est_full.predict(Xmat))
    print(f"  {name:34s} CV acc = {scores.mean():.4f} +/- {scores.std():.4f}"
          f"   in-sample={insample:.4f}  gap={insample - scores.mean():+.4f}")
    return {
        "cv_mean": float(scores.mean()),
        "cv_std": float(scores.std()),
        "cv_folds": [float(s) for s in scores],
        "in_sample": float(insample),
        "gap": float(insample - scores.mean()),
    }


print("\n=== BASELINES (StratifiedKFold k=%d) ===" % N_SPLITS)
baselines = {}

# (a) Logistic on standardized raw spectra
log_raw = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000, C=1.0))
baselines["logistic_raw"] = cv_report("(a) Logistic / standardized raw", log_raw, X, y)

# (b) RandomForest on raw spectra
rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
baselines["randomforest_raw"] = cv_report("(b) RandomForest / raw", rf, X, y)

# (c) Logistic on a handful of computed indices / band ratios
def band(wl_target):
    return int(np.argmin(np.abs(wavelengths - wl_target)))

idx_green = band(550)
idx_red = band(670)
idx_rededge = band(710)
idx_nir = band(800)
idx_nir2 = band(900)
idx_blue = band(450)
print(f"  [index bands] green={wavelengths[idx_green]:.1f} red={wavelengths[idx_red]:.1f} "
      f"rededge={wavelengths[idx_rededge]:.1f} nir={wavelengths[idx_nir]:.1f} "
      f"nir900={wavelengths[idx_nir2]:.1f} blue={wavelengths[idx_blue]:.1f}")

R_green = X[:, idx_green]
R_red = X[:, idx_red]
R_rededge = X[:, idx_rededge]
R_nir = X[:, idx_nir]
R_nir2 = X[:, idx_nir2]
R_blue = X[:, idx_blue]
eps = 1e-9

ndvi = (R_nir - R_red) / (R_nir + R_red + eps)               # NDVI-like
ndre = (R_nir - R_rededge) / (R_nir + R_rededge + eps)        # red-edge NDVI
gndvi = (R_nir - R_green) / (R_nir + R_green + eps)           # green NDVI
psri = (R_red - R_blue) / (R_rededge + eps)                   # plant senescence
sr = R_nir / (R_red + eps)                                    # simple ratio
gi = R_green / (R_red + eps)                                  # greenness index

idx_names = ["NDVI", "NDRE", "GNDVI", "PSRI", "SR", "GI"]
idx_mat = np.column_stack([ndvi, ndre, gndvi, psri, sr, gi])
log_idx = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000))
baselines["logistic_on_indices"] = cv_report("(c) Logistic / 6 spectral indices",
                                              log_idx, idx_mat, y)
baselines["logistic_on_indices"]["indices_used"] = idx_names

# (d) PCA(.95) + Logistic
pca_log = make_pipeline(StandardScaler(),
                        PCA(n_components=0.95, random_state=0),
                        LogisticRegression(max_iter=5000))
baselines["pca95_logistic"] = cv_report("(d) PCA(.95) + Logistic", pca_log, X, y)
# how many comps
_pca = make_pipeline(StandardScaler(), PCA(n_components=0.95, random_state=0))
_pca.fit(X)
n_pcs = _pca.named_steps["pca"].n_components_
baselines["pca95_logistic"]["n_components"] = int(n_pcs)
print(f"      PCA(.95) kept {n_pcs} components")

# extra: 1-NN on raw (requested as alternative)
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
baselines["knn1_raw"] = cv_report("(extra) 1-NN / standardized raw", knn, X, y)

# =====================================================================
# 4. LEAVE-ONE-TRAY-OUT CV (raw-spectra logistic)
# =====================================================================
print("\n=== LEAVE-ONE-TRAY-OUT CV (Logistic / standardized raw) ===")
unique_trays = sorted(set(trays))
loto = {}
loto_accs = []
for held in unique_trays:
    test_mask = trays == held
    train_mask = ~test_mask
    ytr, yte = y[train_mask], y[test_mask]
    # need both classes present in test
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000))
    clf.fit(X[train_mask], ytr)
    pred = clf.predict(X[test_mask])
    acc = accuracy_score(yte, pred)
    loto[held] = {
        "accuracy": float(acc),
        "n_test": int(test_mask.sum()),
        "test_diseased": int((yte == 1).sum()),
        "test_healthy": int((yte == 0).sum()),
    }
    loto_accs.append(acc)
    print(f"  hold-out {held:6s} acc={acc:.4f}  "
          f"(test n={test_mask.sum()}, dis={int((yte==1).sum())}, hea={int((yte==0).sum())})")
loto_mean = float(np.mean(loto_accs))
loto_std = float(np.std(loto_accs))
loto["MEAN"] = loto_mean
loto["STD"] = loto_std
print(f"  LOTO mean acc = {loto_mean:.4f} +/- {loto_std:.4f}")

# =====================================================================
# 5. Top discriminative wavelengths (|t-stat| and single-feature AUC)
# =====================================================================
print("\n=== TOP DISCRIMINATIVE WAVELENGTHS ===")
Xd = X[y == 1]
Xh = X[y == 0]
md, mh = Xd.mean(0), Xh.mean(0)
vd, vh = Xd.var(0, ddof=1), Xh.var(0, ddof=1)
nd, nh = Xd.shape[0], Xh.shape[0]
se = np.sqrt(vd / nd + vh / nh) + 1e-12
tstat = (md - mh) / se
abs_t = np.abs(tstat)

# single-feature AUC per wavelength
aucs = np.array([roc_auc_score(y, X[:, j]) for j in range(n_wl)])
auc_sep = np.abs(aucs - 0.5) + 0.5  # separability magnitude

order = np.argsort(abs_t)[::-1][:10]
top_wl = []
for j in order:
    top_wl.append({
        "wavelength_nm": float(wavelengths[j]),
        "abs_t_stat": float(abs_t[j]),
        "t_stat": float(tstat[j]),
        "auc": float(aucs[j]),
        "mean_diseased": float(md[j]),
        "mean_healthy": float(mh[j]),
    })
    print(f"  {wavelengths[j]:8.2f} nm  |t|={abs_t[j]:7.2f}  AUC={aucs[j]:.3f}  "
          f"mean_dis={md[j]:.1f} mean_hea={mh[j]:.1f}")

# best by AUC too
auc_order = np.argsort(auc_sep)[::-1][:10]
top_auc_wl = [{"wavelength_nm": float(wavelengths[j]),
               "auc": float(aucs[j]),
               "auc_separability": float(auc_sep[j])} for j in auc_order]
print("  Best single-feature AUC wavelength: %.2f nm AUC=%.3f"
      % (wavelengths[auc_order[0]], aucs[auc_order[0]]))

# =====================================================================
# 6. Vegetation / spectral indices: range, available bands, AUC
# =====================================================================
print("\n=== SPECTRAL RANGE & VEGETATION INDICES ===")
wl_min, wl_max = float(wavelengths.min()), float(wavelengths.max())
print(f"  Available wavelength range: {wl_min:.2f} - {wl_max:.2f} nm "
      f"({n_wl} bands, mean spacing {(wl_max-wl_min)/(n_wl-1):.2f} nm)")

bands_of_interest = {
    "blue_450": 450, "green_550": 550, "red_670": 670, "red_680": 680,
    "rededge_705": 705, "rededge_720": 720, "nir_750": 750,
    "nir_800": 800, "nir_900": 900, "water_970": 970,
}
bands_available = {}
for name, target in bands_of_interest.items():
    inside = wl_min <= target <= wl_max
    nearest = float(wavelengths[band(target)])
    bands_available[name] = {"target_nm": target, "available": bool(inside),
                             "nearest_actual_nm": nearest}
    print(f"  {name:12s} target={target} -> {'IN' if inside else 'OUT'} range "
          f"(nearest {nearest:.1f} nm)")

def auc_of(vec):
    return float(roc_auc_score(y, vec))

veg = {}
index_vectors = {"NDVI": ndvi, "NDRE": ndre, "GNDVI": gndvi,
                 "PSRI": psri, "SR": sr, "GI": gi}
for name, vec in index_vectors.items():
    a = auc_of(vec)
    veg[name] = {"auc": a, "auc_separability": float(abs(a - 0.5) + 0.5)}
    print(f"  index {name:6s} AUC={a:.3f}")

veg["_meta"] = {
    "wl_min_nm": wl_min, "wl_max_nm": wl_max, "n_bands": n_wl,
    "bands_available": bands_available,
    "note": ("Range is VIS through NIR up to ~1021 nm. Water band ~970 nm IS "
             "inside range. Classic NIR plateau (750-900) and red-edge (700-720) "
             "present, enabling NDVI/NDRE/GNDVI/PSRI/SR/GI."),
}

# =====================================================================
# DEDUPLICATED re-analysis (drop the byte-identical Tray2_diseased copy)
# so baselines / LOTO are not leakage-inflated.
# =====================================================================
print("\n=== DEDUPLICATED ANALYSIS (Tray2_day5_diseased removed as exact dup of Tray1) ===")
dup_files_to_drop = set(b for (_a, b) in dup_pairs)
keep_mask = np.array([f not in dup_files_to_drop for f in src_files])
Xdd, ydd, traysdd = X[keep_mask], y[keep_mask], trays[keep_mask]
print(f"  kept {keep_mask.sum()} / {n_total} spectra after dropping {sorted(dup_files_to_drop)}")
print(f"  dedup class balance: {(ydd==1).sum()} diseased / {(ydd==0).sum()} healthy")

dd_baselines = {}
log_raw_dd = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
dd_baselines["logistic_raw"] = cv_report("[dedup](a) Logistic / raw", log_raw_dd, Xdd, ydd)
rf_dd = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
dd_baselines["randomforest_raw"] = cv_report("[dedup](b) RandomForest / raw", rf_dd, Xdd, ydd)

# dedup LOTO
print("  [dedup] Leave-one-tray-out:")
dd_loto = {}
dd_accs = []
for held in sorted(set(traysdd)):
    tm = traysdd == held
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    clf.fit(Xdd[~tm], ydd[~tm])
    acc = accuracy_score(ydd[tm], clf.predict(Xdd[tm]))
    dd_loto[held] = {"accuracy": float(acc), "n_test": int(tm.sum()),
                     "test_diseased": int((ydd[tm]==1).sum()),
                     "test_healthy": int((ydd[tm]==0).sum())}
    dd_accs.append(acc)
    print(f"    hold-out {held:6s} acc={acc:.4f} (n={tm.sum()})")
dd_loto["MEAN"] = float(np.mean(dd_accs))
dd_loto["STD"] = float(np.std(dd_accs))
print(f"    [dedup] LOTO mean acc = {np.mean(dd_accs):.4f} +/- {np.std(dd_accs):.4f}")

dedup = {
    "dropped_files": sorted(dup_files_to_drop),
    "n_spectra_kept": int(keep_mask.sum()),
    "n_diseased": int((ydd==1).sum()),
    "n_healthy": int((ydd==0).sum()),
    "baselines": dd_baselines,
    "leave_one_tray_out": dd_loto,
}

# =====================================================================
# assemble results
# =====================================================================
results = {
    "n_files": len(files),
    "per_file": per_file,
    "wavelength_alignment_note": wl_note,
    "wavelengths_identical": bool(aligned),
    "total_spectra": int(n_total),
    "n_diseased": n_dis,
    "n_healthy": n_hea,
    "n_wavelengths": int(n_wl),
    "wl_min_nm": wl_min,
    "wl_max_nm": wl_max,
    "quirks": quirks,
    "baselines": baselines,
    "leave_one_tray_out": loto,
    "top_wavelengths_by_tstat": top_wl,
    "top_wavelengths_by_auc": top_auc_wl,
    "vegetation_indices": veg,
    "deduplicated_analysis": dedup,
}

with open(os.path.join(OUT_DIR, "eda_results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
print("\nWrote eda_results.json")
print("DONE")
