"""exp_040 — does the coverage-selection result survive beyond the single shifted client?

Adversarial review: the "coverage beats random ~4x" result rests on one inverted tray (Tray1), so it is a
case study, not a demonstrated lever. This replicates it across every dual-class tomato client under two
conditions:

  real      — labels as collected (only Tray1 is genuinely concept-inverted)
  inverted  — the held client's labels are flipped, which is exactly what a P(y|x) sign inversion does to a
              federated model: the consensus model (fit on the OTHER, unflipped clients) becomes confidently
              wrong on this client. This induces Tray1's mechanism on independent clients.

Flipping Tray1 is the control in the other direction: it removes the real inversion, so the coverage
advantage should shrink if the advantage is genuinely inversion-driven.

Selection is label-free (uses only the consensus decision score / features); true labels are revealed only
for the k selected points, then a local logistic is re-fit. Same machinery, strategies, k grid and seed
count as exp_037.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_040_labeleff_multiclient.py [nseeds]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tomato_fl import data_spectra, features                                    # noqa: E402
from tomato_fl.hybrid_coefficients import (consensus_coefficients,              # noqa: E402
                                           extract_per_client_coefficients)

OUT = os.path.join(os.path.dirname(__file__), "experiments", "exp_040_labeleff_multiclient")
STRATS = ["random", "uncertainty", "diverse", "balanced_true"]
KS = [2, 3, 5, 8, 10]


def build_consensus(Fc, y, cidx, tr, subset):
    coefs, intr, (gm, gs) = extract_per_client_coefficients(Fc, y, {t: cidx[t] for t in tr}, tr, subset)
    sizes = {t: len(cidx[t]) for t in tr}
    cc, used = consensus_coefficients(coefs, subset, sizes)
    cb = sum(intr[t] * sizes[t] for t in used) / (sum(sizes[t] for t in used) or 1)
    return gm, gs, np.asarray(cc, float), float(cb)


def main(nseeds=50):
    ds = data_spectra.load_dataset(clip_saturation=True)
    Fc_all, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
    subset = list(features.CORE_FEATURES)
    Fc = Fc_all[:, [names.index(n) for n in subset]]
    y0 = np.asarray(ds.y).astype(int)
    cidx = ds.client_indices()
    trays = [t for t in sorted(cidx) if len(set(y0[cidx[t]].tolist())) == 2]
    # consensus is always built from the OTHER trays with their ORIGINAL labels
    cons = {t: build_consensus(Fc, y0, cidx, [x for x in trays if x != t], subset) for t in trays}
    print("trays:", trays, "| features:", len(subset), "| seeds:", nseeds)

    def score(held, idx):
        gm, gs, cc, cb = cons[held]
        return ((Fc[idx] - gm) / gs) @ cc + cb

    def select(strategy, held, pool, k, rng, yv):
        pool = np.asarray(pool)
        sc = score(held, pool)
        if strategy == "random":
            return rng.choice(pool, size=min(k, len(pool)), replace=False)
        if strategy == "uncertainty":
            return pool[np.argsort(np.abs(sc))[:k]]
        if strategy == "balanced_true":
            return data_spectra.balanced_sample(pool, yv, k, rng)
        if strategy == "diverse":
            Z = (Fc[pool] - cons[held][0]) / cons[held][1]
            km = KMeans(n_clusters=min(k, len(pool)), n_init=3, random_state=0).fit(Z)
            return np.array([pool[np.argmin(((Z - c) ** 2).sum(1))] for c in km.cluster_centers_], int)
        raise ValueError(strategy)

    def recover(held, demo, test, yv):
        gm, gs, cc, cb = cons[held]
        if len(demo) >= 2 and len(set(yv[demo].tolist())) == 2:
            lr = LogisticRegression(max_iter=5000).fit((Fc[demo] - gm) / gs, yv[demo])
            pred = lr.predict((Fc[test] - gm) / gs).astype(int)
        else:
            pred = (score(held, test) > 0).astype(int)
        return float((pred == yv[test]).mean())

    out = {"ks": KS, "seeds": nseeds, "strategies": STRATS, "clients": {}}
    for held in trays:
        for cond in ("real", "inverted"):
            yv = y0.copy()
            if cond == "inverted":
                yv[cidx[held]] = 1 - yv[cidx[held]]           # induce the P(y|x) sign inversion
            zero = float(((score(held, np.array(cidx[held])) > 0).astype(int) == yv[cidx[held]]).mean())
            res = {s: {k: [] for k in KS} for s in STRATS}
            for seed in range(nseeds):
                rng = np.random.default_rng(seed)
                idx = np.array(cidx[held]); rng.shuffle(idx); cut = int(0.6 * len(idx))
                ev, pool = idx[:cut], idx[cut:]
                for s in STRATS:
                    for k in KS:
                        demo = select(s, held, pool, k, np.random.default_rng(seed * 100 + k), yv)
                        res[s][k].append(recover(held, demo, ev, yv))
            cell = {"zero_shot": round(zero, 4),
                    "recovery": {s: {str(k): [round(float(np.mean(res[s][k])), 4),
                                              round(float(np.std(res[s][k])), 4)] for k in KS} for s in STRATS}}
            cell["diverse_minus_random_k2"] = round(
                cell["recovery"]["diverse"]["2"][0] - cell["recovery"]["random"]["2"][0], 4)
            out["clients"]["%s|%s" % (held, cond)] = cell
            print("  %-6s %-8s zero=%.3f  div@2=%.3f rand@2=%.3f unc@2=%.3f  (div-rand=%+.3f)" % (
                held, cond, zero, cell["recovery"]["diverse"]["2"][0], cell["recovery"]["random"]["2"][0],
                cell["recovery"]["uncertainty"]["2"][0], cell["diverse_minus_random_k2"]))

    # headline: on SHIFTED clients (real Tray1 + all synthetic inversions), does coverage beat random at k=2?
    shifted = [k for k in out["clients"] if k.endswith("|inverted") and not k.startswith("Tray1")]
    shifted += ["Tray1|real"]
    gaps = [out["clients"][k]["diverse_minus_random_k2"] for k in shifted]
    out["shifted_summary"] = {"clients": shifted, "gaps_k2": gaps,
                              "mean_gap": round(float(np.mean(gaps)), 4),
                              "n_positive": int(sum(g > 0 for g in gaps)), "n": len(gaps)}
    print("\nSHIFTED clients (%d): coverage-minus-random at k=2 = %s | mean %+.4f | positive %d/%d" % (
        len(gaps), [round(g, 3) for g in gaps], out["shifted_summary"]["mean_gap"],
        out["shifted_summary"]["n_positive"], len(gaps)))

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "metrics.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print("JSON ->", p)
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
