"""Bullet 5 robustness (review must-fix #3): repeat the selection comparison on the Tray1-BLIND B-spline basis
(the paper's main tomato rep, NOT curated for Tray1's inversion) to confirm the coverage>balance>uncertainty
ordering and the k=2 recovery are not an artifact of the hand-curated named-index features.
Self-contained: pooled logistic global on other trays' B-spline; label-free selection; local re-fit. 50 seeds.
"""
import json, sys
import numpy as np
sys.path.insert(0, r"C:/Users/ziyou.tian/Desktop/Tomato Data FL")
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from tomato_fl import data_spectra
from tomato_fl.bspline_features import compute_bspline_matrix

ds = data_spectra.load_dataset(clip_saturation=True)
wl = np.asarray(ds.wavelengths, float)
F, _ = compute_bspline_matrix(np.asarray(ds.X, float), wl, n_basis=10, spectrum_norm="mean")
F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
y = np.asarray(ds.y).astype(int)
cidx = ds.client_indices()
trays = [t for t in sorted(cidx) if len(set(y[cidx[t]].tolist())) == 2]

def global_model(held):
    tr = np.concatenate([np.array(cidx[t]) for t in trays if t != held])
    gm, gs = F[tr].mean(0), F[tr].std(0) + 1e-9
    lr = LogisticRegression(max_iter=5000).fit((F[tr] - gm) / gs, y[tr])
    return gm, gs, lr

def score(held, idx, M):
    gm, gs, lr = M
    return lr.decision_function((F[idx] - gm) / gs)

def gpred(held, idx, M):
    gm, gs, lr = M
    return lr.predict((F[idx] - gm) / gs).astype(int)

def select(strategy, held, pool, k, rng, M):
    pool = np.asarray(pool); sc = score(held, pool, M)
    if strategy == "random":
        return rng.choice(pool, size=min(k, len(pool)), replace=False)
    if strategy == "balanced_true":
        return data_spectra.balanced_sample(pool, y, k, rng)
    if strategy == "uncertainty":
        return pool[np.argsort(np.abs(sc))[:k]]
    if strategy == "diverse":
        gm, gs, _ = M; Z = (F[pool] - gm) / gs
        km = KMeans(n_clusters=min(k, len(pool)), n_init=3, random_state=0).fit(Z)
        return np.array([pool[np.argmin(((Z - c) ** 2).sum(1))] for c in km.cluster_centers_], int)
    raise ValueError

def recover(held, demo, test, M):
    gm, gs, _ = M
    if len(demo) >= 2 and len(set(y[demo].tolist())) == 2:
        lr = LogisticRegression(max_iter=5000).fit((F[demo] - gm) / gs, y[demo])
        pred = lr.predict((F[test] - gm) / gs).astype(int)
    else:
        pred = gpred(held, test, M)
    return float((pred == y[test]).mean())

STRATS = ["random", "balanced_true", "uncertainty", "diverse"]
KS = [2, 3, 5, 8, 10]; SEEDS = list(range(50))
Ms = {t: global_model(t) for t in trays}
zshot = {t: float((gpred(t, cidx[t], Ms[t]) == y[cidx[t]]).mean()) for t in trays}
print("B-spline zero-shot:", {t: round(v, 3) for t, v in zshot.items()})
out = {"rep": "bspline10", "zshot": zshot, "recovery": {}}
for HELD in trays:
    res = {s: {k: [] for k in KS} for s in STRATS}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); idx = np.array(cidx[HELD]); rng.shuffle(idx)
        cut = int(0.6 * len(idx)); ev, pool = idx[:cut], idx[cut:]
        for s in STRATS:
            for k in KS:
                d = select(s, HELD, pool, k, np.random.default_rng(seed * 100 + k), Ms[HELD])
                res[s][k].append(recover(HELD, d, ev, Ms[HELD]))
    out["recovery"][HELD] = {s: {k: round(float(np.mean(res[s][k])), 4) for k in KS} for s in STRATS}
    if HELD == "Tray1":
        print("\n%s (zero-shot %.3f) recovery by selection (B-spline, 50 seeds):" % (HELD, zshot[HELD]))
        print("%-13s | %s" % ("strategy", "  ".join("k=%-2d" % k for k in KS)))
        for s in STRATS:
            print("%-13s | %s" % (s, "  ".join("%.3f" % out["recovery"][HELD][s][k] for k in KS)))
# cross-tray ordering check at k=2
print("\ncross-tray k=2 (diverse vs random vs balanced_true vs uncertainty):")
for t in trays:
    r = out["recovery"][t]
    print("  %s: diverse=%.3f random=%.3f bal_true=%.3f uncert=%.3f  (zshot %.3f)" %
          (t, r["diverse"][2], r["random"][2], r["balanced_true"][2], r["uncertainty"][2], zshot[t]))
json.dump(out, open(r"C:/Users/ZIYOU~1.TIA/AppData/Local/Temp/claude/C--Users-ziyou-tian-Desktop-Feature-Generation/37c5de40-ffc4-4683-9738-724875c0eb05/scratchpad/active_bspline_result.json", "w"), indent=2)
print("saved.")
