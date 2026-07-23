"""Bullet 5: does label-free active SELECTION of which target points to diagnose recover the shifted client
with fewer labels than random?

On a concept-inverted client the global model is CONFIDENTLY WRONG, so the points it is most confident about
are the ones that reveal the flip -> hypothesis: 'confident' selection beats 'uncertainty' sampling (the
opposite of standard active learning). All selection is LABEL-FREE (uses only the global decision score /
features); true labels are revealed only for the k selected points, then a local logistic is re-fit.
Strategies: random, uncertainty (min|score|), confident-balanced (max|score| per predicted class), diverse (k-means).
Primary client = Tray1 (the shifted wall). 50 seeds, eval 60% / pool 40%.
"""
import json, sys
import numpy as np
sys.path.insert(0, r"C:/Users/ziyou.tian/Desktop/Tomato Data FL")
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from tomato_fl import data_spectra, features
from tomato_fl.hybrid_coefficients import consensus_coefficients, extract_per_client_coefficients

def build_consensus(Fc, y, cidx, tr, subset):
    coefs, intr, (gm, gs) = extract_per_client_coefficients(Fc, y, {t: cidx[t] for t in tr}, tr, subset)
    sizes = {t: len(cidx[t]) for t in tr}
    cc, used = consensus_coefficients(coefs, subset, sizes)
    cb = sum(intr[t] * sizes[t] for t in used) / (sum(sizes[t] for t in used) or 1)
    return gm, gs, np.asarray(cc, float), float(cb)

ds = data_spectra.load_dataset(clip_saturation=True)
Fc_all, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
subset = list(features.CORE_FEATURES); ci = [names.index(n) for n in subset]
Fc, y = Fc_all[:, ci], np.asarray(ds.y).astype(int)
cidx = ds.client_indices()
trays = [t for t in sorted(cidx) if len(set(y[cidx[t]].tolist())) == 2]
cons = {t: build_consensus(Fc, y, cidx, [x for x in trays if x != t], subset) for t in trays}

def score(held, idx):
    gm, gs, cc, cb = cons[held]
    return ((Fc[idx] - gm) / gs) @ cc + cb

def dense_pred(held, idx):
    return (score(held, idx) > 0).astype(int)

def select(strategy, held, pool, k, rng):
    pool = np.asarray(pool)
    sc = score(held, pool)
    if strategy == "random":
        return rng.choice(pool, size=min(k, len(pool)), replace=False)
    if strategy == "balanced_random":                              # k/2 random per PREDICTED class (label-free)
        pos, neg = pool[sc > 0], pool[sc <= 0]
        out = []
        for i in range(k):
            src = pos if (i % 2 == 0) else neg
            if len(src) == 0:
                src = neg if (i % 2 == 0) else pos
            if len(src):
                pick = rng.choice(src); out.append(int(pick))
                (pos, neg) = (pos[pos != pick], neg[neg != pick])
        return np.array(out[:k], int) if out else rng.choice(pool, size=min(k, len(pool)), replace=False)
    if strategy == "balanced_true":                                # ORACLE: k/2 per TRUE class (uses labels)
        return data_spectra.balanced_sample(pool, y, k, rng)
    if strategy == "uncertainty":
        return pool[np.argsort(np.abs(sc))[:k]]
    if strategy == "confident":                                   # balanced across predicted class, most confident
        pos, neg = pool[sc > 0], pool[sc <= 0]
        pos = pos[np.argsort(-np.abs(score(held, pos)))] if len(pos) else pos
        neg = neg[np.argsort(-np.abs(score(held, neg)))] if len(neg) else neg
        out = []
        for i in range(k):
            src = pos if (i % 2 == 0 and len(pos) > i // 2) else neg
            j = i // 2
            if j < len(src): out.append(src[j])
        return np.array(out[:k], int) if out else pool[:k]
    if strategy == "diverse":
        Z = (Fc[pool] - cons[held][0]) / cons[held][1]
        km = KMeans(n_clusters=min(k, len(pool)), n_init=3, random_state=0).fit(Z)
        idx = [pool[np.argmin(((Z - c) ** 2).sum(1))] for c in km.cluster_centers_]
        return np.array(idx, int)
    raise ValueError(strategy)

def recover(held, demo, test):
    gm, gs, cc, cb = cons[held]
    if len(demo) >= 2 and len(set(y[demo].tolist())) == 2:
        lr = LogisticRegression(max_iter=5000).fit((Fc[demo] - gm) / gs, y[demo])
        pred = lr.predict((Fc[test] - gm) / gs).astype(int)
    else:
        pred = dense_pred(held, test)
    return float((pred == y[test]).mean())

STRATS = ["random", "balanced_random", "balanced_true", "uncertainty", "confident", "diverse"]
KS = [2, 3, 4, 5, 8, 10]
HELD = "Tray1"
SEEDS = list(range(50))
res = {s: {k: [] for k in KS} for s in STRATS}
frac_single = {s: {k: [] for k in KS} for s in STRATS}     # how often selection yields <2 classes (fit fails)
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    idx = np.array(cidx[HELD]); rng.shuffle(idx); cut = int(0.6 * len(idx))
    ev, pool = idx[:cut], idx[cut:]
    for s in STRATS:
        for k in KS:
            demo = select(s, HELD, pool, k, np.random.default_rng(seed * 100 + k))
            frac_single[s][k].append(0 if len(set(y[demo].tolist())) == 2 else 1)
            res[s][k].append(recover(HELD, demo, ev))

def ms(xs): return (round(float(np.mean(xs)), 4), round(float(np.std(xs)), 4))
print("Shifted client %s recovery by selection strategy (mean+-sd over %d seeds)\n" % (HELD, len(SEEDS)))
print("%-13s | %s" % ("strategy", "  ".join("k=%-2d" % k for k in KS)))
print("-" * 70)
out = {"held": HELD, "ks": KS, "seeds": len(SEEDS), "recovery": {}, "frac_single_class": {}}
for s in STRATS:
    row = [ms(res[s][k]) for k in KS]
    out["recovery"][s] = {k: ms(res[s][k]) for k in KS}
    out["frac_single_class"][s] = {k: round(float(np.mean(frac_single[s][k])), 3) for k in KS}
    print("%-13s | %s" % (s, "  ".join("%.3f" % m for m, _ in row)))
print("\nfraction of seeds with single-class selection (fit falls back to global):")
for s in STRATS:
    print("  %-13s %s" % (s, "  ".join("%.2f" % out["frac_single_class"][s][k] for k in KS)))
json.dump(out, open(r"C:/Users/ZIYOU~1.TIA/AppData/Local/Temp/claude/C--Users-ziyou-tian-Desktop-Feature-Generation/37c5de40-ffc4-4683-9738-724875c0eb05/scratchpad/active_result.json", "w"), indent=2)
print("\nsaved.")
