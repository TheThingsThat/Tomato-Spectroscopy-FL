"""Bullet 4 (v3, bug-fixed per adversarial review): across-client label allocation, HONEST negative.

Fixes: D2 flagged tray reuses its probe labels + fresh extras (exact budget); D3 add a FAIR uniform with
global fallback (route each tray via the inversion gate) alongside blind uniform; D4 stable integer seeds
(no hash()); D6 oracle labeled non-realizable + threshold sensitivity; save detection flag rates.
Reports: per-client value of a 5-shot local head (hedged, headroom-confounded), and labels-to-target for
uniform(blind/fair)/gated/oracle at 0.80/0.82/0.84 (to expose the reversal). 50 seeds, paired CIs.
"""
import json, sys
import numpy as np
sys.path.insert(0, r"C:/Users/ziyou.tian/Desktop/Tomato Data FL")
from sklearn.linear_model import LogisticRegression
from tomato_fl import data_spectra, features
from tomato_fl.hybrid_coefficients import consensus_coefficients, extract_per_client_coefficients

def build_consensus(Fc, y, cidx, tr, subset):
    coefs, intr, (gm, gs) = extract_per_client_coefficients(Fc, y, {t: cidx[t] for t in tr}, tr, subset)
    sizes = {t: len(cidx[t]) for t in tr}
    cc, used = consensus_coefficients(coefs, subset, sizes)
    cb = sum(intr[t] * sizes[t] for t in used) / (sum(sizes[t] for t in used) or 1)
    return gm, gs, np.asarray(cc, float), float(cb)

def dpred(rows, gm, gs, coef, b): return (((np.asarray(rows, float) - gm) / gs) @ coef + b > 0).astype(int)
def invsc(lc, cc):
    num = den = 0.0
    for i in range(len(cc)):
        w = abs(cc[i]) * abs(lc[i]); den += w
        if w > 0 and np.sign(lc[i]) != np.sign(cc[i]): num += w
    return (num / den) if den > 0 else 0.0

ds = data_spectra.load_dataset(clip_saturation=True)
Fc_all, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
subset = list(features.CORE_FEATURES); ci = [names.index(n) for n in subset]
Fc, y = Fc_all[:, ci], np.asarray(ds.y).astype(int)
cidx = ds.client_indices()
trays = [t for t in sorted(cidx) if len(set(y[cidx[t]].tolist())) == 2]
TI = {t: i for i, t in enumerate(trays)}                       # stable integer seed per tray (fixes D4)
cons = {t: build_consensus(Fc, y, cidx, [x for x in trays if x != t], subset) for t in trays}

def fit_local(held, demo, test):
    gm, gs, cc, cb = cons[held]
    if len(demo) >= 2 and len(set(y[demo].tolist())) == 2:
        lr = LogisticRegression(max_iter=5000).fit((Fc[demo] - gm) / gs, y[demo])
        return lr.predict((Fc[test] - gm) / gs).astype(int), lr.coef_[0]
    return dpred(Fc[test], gm, gs, cc, cb), None
def glob(held, test):
    gm, gs, cc, cb = cons[held]; return dpred(Fc[test], gm, gs, cc, cb)
def bsample(pool, k, rng): return data_spectra.balanced_sample(pool, y, k, rng) if k > 0 else np.array([], int)

SEEDS = list(range(50)); TAU = 0.35; KP = 3
budgets = [0, 4, 8, 12, 16, 20, 28, 40]
zshot = {t: float((glob(t, cidx[t]) == y[cidx[t]]).mean()) for t in trays}
shifted75 = [t for t in trays if zshot[t] < 0.75]; shifted76 = [t for t in trays if zshot[t] < 0.76]
marg = {t: [] for t in trays}
res = {p: {B: [] for B in budgets} for p in ("uniform_blind", "uniform_fair", "gated", "oracle")}
flag_rate = {t: [] for t in trays}

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    ev, pool = {}, {}
    for t in trays:
        idx = np.array(cidx[t]); rng.shuffle(idx); cut = int(0.6 * len(idx)); ev[t], pool[t] = idx[:cut], idx[cut:]
    # marginal value: 5-shot local head vs global (same eval)
    for t in trays:
        d5 = bsample(pool[t], 5, np.random.default_rng(seed * 71 + 5))
        p5, _ = fit_local(t, d5, ev[t]); marg[t].append((p5 == y[ev[t]]).mean() - (glob(t, ev[t]) == y[ev[t]]).mean())
    # gated probe (KP) -> flags; reuse this probe as part of the flagged tray's training set (fixes D2)
    probe = {t: bsample(pool[t], KP, np.random.default_rng(seed * 51 + KP)) for t in trays}
    flags = {}
    for t in trays:
        _, lc = fit_local(t, probe[t], ev[t]); flags[t] = (invsc(lc, cons[t][2]) if lc is not None else 0.0) > TAU
        flag_rate[t].append(int(flags[t]))
    flagged = [t for t in trays if flags[t]]
    for B in budgets:
        ku = B // len(trays)
        # UNIFORM (blind): always local refit
        res["uniform_blind"][B].append(float(np.mean([(fit_local(t, bsample(pool[t], ku, np.random.default_rng(seed * 13 + TI[t])), ev[t])[0] == y[ev[t]]).mean() for t in trays])))
        # UNIFORM (fair): refit only if the ku-label local fit looks inverted, else global (steelman, fixes D3)
        accs = []
        for t in trays:
            d = bsample(pool[t], ku, np.random.default_rng(seed * 13 + TI[t]))
            pr, lc = fit_local(t, d, ev[t])
            if lc is not None and invsc(lc, cons[t][2]) <= TAU:
                pr = glob(t, ev[t])
            accs.append((pr == y[ev[t]]).mean())
        res["uniform_fair"][B].append(float(np.mean(accs)))
        # GATED: exact budget = KP*n_trays(probe) + extra on flagged; flagged trains on probe UNION fresh extras
        pc = KP * len(trays)
        if B < pc:
            res["gated"][B].append(np.nan)
        else:
            extra = ((B - pc) // len(flagged)) if flagged else 0
            accs = []
            for t in trays:
                if flags[t]:
                    rest = np.array([i for i in pool[t] if i not in set(probe[t].tolist())], int)
                    add = bsample(rest, extra, np.random.default_rng(seed * 29 + TI[t])) if extra > 0 else np.array([], int)
                    d = np.concatenate([probe[t], add]).astype(int)
                    pr, _ = fit_local(t, d, ev[t])
                else:
                    pr = glob(t, ev[t])
                accs.append((pr == y[ev[t]]).mean())
            res["gated"][B].append(float(np.mean(accs)))
        # ORACLE (non-realizable): B to the ground-truth shifted tray(s), others global
        per = (B // len(shifted75)) if shifted75 else 0
        accs = []
        for t in trays:
            if t in shifted75:
                pr, _ = fit_local(t, bsample(pool[t], per, np.random.default_rng(seed * 31 + TI[t])), ev[t])
            else:
                pr = glob(t, ev[t])
            accs.append((pr == y[ev[t]]).mean())
        res["oracle"][B].append(float(np.mean(accs)))

def ms(xs):
    xs = [x for x in xs if not (isinstance(x, float) and np.isnan(x))]
    return (round(float(np.mean(xs)), 4), round(float(np.std(xs) / np.sqrt(len(xs))), 4)) if xs else (float("nan"), 0.0)
print("zshot:", {t: round(v, 3) for t, v in zshot.items()}, "| shifted(<0.75):", shifted75, "| shifted(<0.76):", shifted76)
print("\nvalue of a 5-shot local head per client (mean, SE):")
for t in trays: print("  %s: %+.3f (SE %.3f)" % (t, *ms(marg[t])))
print("\nflag rate (KP=%d, tau=%.2f):" % (KP, TAU), {t: round(float(np.mean(flag_rate[t])), 2) for t in trays})
print("\nfleet acc vs total labels (mean, SE, 50 seeds):")
print("%-6s | %-13s | %-13s | %-13s | %-13s" % ("B", "uni_blind", "uni_fair", "gated", "oracle"))
out = {"zshot": zshot, "shifted_lt75": shifted75, "shifted_lt76": shifted76, "kp": KP, "tau": TAU,
       "marginal": {t: ms(marg[t]) for t in trays}, "flag_rate": {t: round(float(np.mean(flag_rate[t])), 3) for t in trays}, "curves": {}}
for B in budgets:
    r = {p: ms(res[p][B]) for p in res}
    out["curves"][B] = r
    g = "%.3f (%.3f)" % r["gated"] if not np.isnan(r["gated"][0]) else "   --   "
    print("%-6d | %.3f (%.3f) | %.3f (%.3f) | %-13s | %.3f (%.3f)" % (B, *r["uniform_blind"], *r["uniform_fair"], g, *r["oracle"]))
def lto(p, tgt):
    for B in budgets:
        v = ms(res[p][B])[0]
        if not np.isnan(v) and v >= tgt: return B
    return None
print("\nlabels to reach target (exposes reversal):")
out["labels_to"] = {}
for tgt in (0.80, 0.82, 0.84):
    row = {p: lto(p, tgt) for p in res}; out["labels_to"][tgt] = row
    print("  %.2f: uni_blind=%s uni_fair=%s gated=%s oracle=%s" % (tgt, row["uniform_blind"], row["uniform_fair"], row["gated"], row["oracle"]))
json.dump(out, open(r"C:/Users/ZIYOU~1.TIA/AppData/Local/Temp/claude/C--Users-ziyou-tian-Desktop-Feature-Generation/37c5de40-ffc4-4683-9738-724875c0eb05/scratchpad/gated_result.json", "w"), indent=2)
print("saved.")
