"""Reproduce Arnab Debnath's IN-FEDERATION evaluation protocol (ESI6617 deck) on our
data — NO leave-one-tray-out cold transfer. Every client participates in training; we
test on each client's OWN held-out split (his slides 7-13).

  - clients = dual-class trays (Tray1, Tray3, Tray4, Tray5); stratified train/test split.
  - LOCAL models   : ridge logistic per client; train/test acc + F1            (his slide 9)
  - CROSS matrix    : model_i tested on client_j's test split                   (his slide 10)
  - FedAvg in-fed   : federated-standardized weights averaged; eval each client (his slide 13)

Repeated over R stratified splits (he used one) for stability. Features: our 8 CORE INDICES
(low-dim, ~his 13 B-spline coeffs) AND the full raw spectrum. B-spline coefficients = a later
experiment (deferred). Deterministic, no API.

Run:  PYTHONPATH=<root> python scripts/run_arnab_protocol.py
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix

R = 10
TEST_FRAC = 0.3


def run_protocol(featmat, y, cidx, dual, C):
    local = {t: [] for t in dual}            # (train_acc, test_acc, f1) per repeat
    cross = {i: {j: [] for j in dual} for i in dual}
    fed = {t: [] for t in dual}              # (test_acc, f1) per repeat
    for r in range(R):
        splits = {}
        for t in dual:
            idx = cidx[t]
            tr, te = next(StratifiedShuffleSplit(1, test_size=TEST_FRAC, random_state=r).split(idx, y[idx]))
            splits[t] = (idx[tr], idx[te])
        # --- local models + cross-client matrix ---
        models = {}
        for i in dual:
            tri, tei = splits[i]
            sc = StandardScaler().fit(featmat[tri])
            m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(featmat[tri]), y[tri])
            models[i] = (m, sc)
            local[i].append((accuracy_score(y[tri], m.predict(sc.transform(featmat[tri]))),
                             accuracy_score(y[tei], m.predict(sc.transform(featmat[tei]))),
                             f1_score(y[tei], m.predict(sc.transform(featmat[tei])))))
        for i in dual:
            m, sc = models[i]
            for j in dual:
                tej = splits[j][1]
                cross[i][j].append(accuracy_score(y[tej], m.predict(sc.transform(featmat[tej]))))
        # --- FedAvg in-federation (federated standardization + weight averaging) ---
        trains = {t: splits[t][0] for t in dual}
        cnt = np.array([len(trains[t]) for t in dual], float)
        means = np.array([featmat[trains[t]].mean(0) for t in dual])
        vars = np.array([featmat[trains[t]].var(0) for t in dual])
        gmean = np.average(means, 0, weights=cnt)
        gstd = np.sqrt(np.average(vars, 0, weights=cnt) +
                       np.average((means - gmean) ** 2, 0, weights=cnt)) + 1e-9
        coefs, ints, wts = [], [], []
        for t in dual:
            lr = LogisticRegression(C=C, max_iter=5000).fit((featmat[trains[t]] - gmean) / gstd, y[trains[t]])
            coefs.append(lr.coef_[0]); ints.append(lr.intercept_[0]); wts.append(len(trains[t]))
        gc = np.average(coefs, 0, weights=np.array(wts, float))
        gi = float(np.average(ints, weights=np.array(wts, float)))
        for t in dual:
            tej = splits[t][1]
            pred = (((featmat[tej] - gmean) / gstd) @ gc + gi > 0).astype(int)
            fed[t].append((accuracy_score(y[tej], pred), f1_score(y[tej], pred)))
    return local, cross, fed


def main():
    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    X = dom.load()[0]                                     # full raw spectrum
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t in sorted(cidx) if len(set(y[cidx[t]].tolist())) == 2]
    print(f"clients (dual-class trays) = {dual}   (Tray2 healthy-only excluded; "
          f"Arnab had 5, we have {len(dual)} after dropping the byte-identical Tray2 dup)")
    print(f"per-tray n = {{{', '.join(f'{t}:{len(cidx[t])}' for t in dual)}}};  "
          f"diseased frac = {{{', '.join(f'{t}:{y[cidx[t]].mean():.2f}' for t in dual)}}}\n")

    for label, mat, C in [("CORE INDICES (10-dim, ~Arnab's 13 B-spline coeffs)", Fc, 10.0),
                          ("FULL SPECTRUM (raw bands)", X, 1.0)]:
        print("=" * 78)
        print(f"FEATURES: {label}   (ridge logistic C={C}, mean over {R} stratified splits)")
        print("=" * 78)
        local, cross, fed = run_protocol(mat, y, cidx, dual, C)

        print("\n-- LOCAL models (his slide 9): train acc / test acc / F1 --")
        print("  tray      train   test    F1")
        for t in dual:
            a = np.mean(local[t], 0)
            print(f"  {t:8s}  {a[0]*100:5.0f}   {a[1]*100:5.0f}   {a[2]*100:5.0f}")

        print("\n-- CROSS-tray matrix (his slide 10): model_row tested on tray_col (test acc %) --")
        print("           " + "".join(f"{j:>8s}" for j in dual))
        for i in dual:
            print(f"  M({i:5s})" + "".join(f"{np.mean(cross[i][j])*100:8.0f}" for j in dual))

        print("\n-- FedAvg IN-FEDERATION (his slide 13): test acc / F1 per client --")
        print("  tray      acc     F1")
        accs, f1s = [], []
        for t in dual:
            a = np.mean(fed[t], 0); accs.append(a[0]); f1s.append(a[1])
            print(f"  {t:8s}  {a[0]*100:5.0f}   {a[1]*100:5.0f}")
        print(f"  {'GENERAL':8s}  {np.mean(accs)*100:5.0f}   {np.mean(f1s)*100:5.0f}")
        print()


if __name__ == "__main__":
    main()
