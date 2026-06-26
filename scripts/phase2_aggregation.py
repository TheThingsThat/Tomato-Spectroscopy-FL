"""Phase 2 evaluation (zero-API): does SEMANTIC rule clustering + personalization
beat the v0 structural consensus and recover the Tray1 transfer gap?

Protocol A -- cross-client transfer (leave-one-tray-out over dual-class trays):
  clients = the OTHER dual-class trays -> aggregate -> global consensus ruleset
  -> evaluate on the held-out tray. Pure transfer (held-out never seen).
  Compares: v0 structural | semantic consensus | raw-logistic baseline.

Protocol B -- federated personalization (within-client test split):
  split each dual-class tray train/test; fit per-client oracle on TRAIN;
  aggregate across clients -> global consensus; for each client evaluate on its
  TEST under: global-only | local-only | personalized (global + own rules).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tomato_fl import data_spectra, features
from tomato_fl.rules import RuleSet, fit_rule_oracle
from tomato_fl.server_rules import aggregate_rules
from tomato_fl.server_semantic import aggregate_rules_semantic, personalize


def union_rules(client_rulesets):
    """Baseline aggregator: pool ALL client rules (weighted vote sorts it out)."""
    rules, defaults = [], []
    for rs in client_rulesets:
        rules.extend(rs.rules)
        defaults.append(rs.default_cls)
    default = 1 if sum(defaults) * 2 > len(defaults) else 0
    return RuleSet(rules, default)

ds = data_spectra.load_dataset(clip_saturation=True)
F, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
core = features.CORE_FEATURES
ci = [names.index(n) for n in core]
Fc = F[:, ci]
clients = ds.client_indices()
DUAL = [t for t in clients if len(set(ds.y[clients[t]].tolist())) == 2]   # Tray1,3,4,5
print(ds.summary())
print("dual-class clients:", DUAL, "\n")


def oracle(idx):
    return fit_rule_oracle(Fc[idx], ds.y[idx], core, max_depth=2)


# ============ Protocol A: cross-client transfer (LOTO) ============
print("=" * 68)
print("PROTOCOL A -- cross-client transfer (held-out tray never seen)")
print("=" * 68)
print(f"{'held-out':10s} {'v0 struct':>10s} {'semantic':>10s} {'union':>8s} {'raw-logreg':>11s}")
A = {"v0": [], "sem": [], "uni": [], "raw": []}
for held in DUAL:
    train_clients = [oracle(clients[t]) for t in DUAL if t != held]
    g_v0 = aggregate_rules(train_clients, min_clients=2)
    g_sem = aggregate_rules_semantic(train_clients, core, min_samples=2).global_ruleset
    g_uni = union_rules(train_clients)
    te = clients[held]
    acc_v0 = g_v0.accuracy(Fc[te], ds.y[te], core)
    acc_sem = g_sem.accuracy(Fc[te], ds.y[te], core)
    acc_uni = g_uni.accuracy(Fc[te], ds.y[te], core)
    tr = np.concatenate([clients[t] for t in DUAL if t != held])
    raw = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(ds.X[tr], ds.y[tr])
    acc_raw = accuracy_score(ds.y[te], raw.predict(ds.X[te]))
    for k, v in (("v0", acc_v0), ("sem", acc_sem), ("uni", acc_uni), ("raw", acc_raw)):
        A[k].append(v)
    print(f"{held:10s} {acc_v0:>10.3f} {acc_sem:>10.3f} {acc_uni:>8.3f} {acc_raw:>11.3f}")
print(f"{'MEAN':10s} {np.mean(A['v0']):>10.3f} {np.mean(A['sem']):>10.3f} "
      f"{np.mean(A['uni']):>8.3f} {np.mean(A['raw']):>11.3f}")

# show what the semantic server actually synthesized (all dual clients)
allc = [oracle(clients[t]) for t in DUAL]
res = aggregate_rules_semantic(allc, core, min_samples=2)
print("\nSemantic aggregation over all dual-class clients:")
print(f"  in={res.diagnostics['n_rules_in']} clusters={res.diagnostics['n_clusters']} "
      f"noise={res.diagnostics['n_noise']} supports={res.diagnostics['cluster_supports']} "
      f"eps={res.diagnostics['eps']:.3f}")
print("  GLOBAL CONSENSUS ruleset:")
for r in res.global_ruleset.rules:
    print("    " + r.text())
print("  per-client-only (noise / low-consensus) rules:")
for r in res.noise_rules:
    print("    " + r.text())


# ============ Protocol B: federated personalization ============
print("\n" + "=" * 68)
print("PROTOCOL B -- federated personalization (within-client test split)")
print("=" * 68)
tr_idx, te_idx, local_rs = {}, {}, {}
for t in DUAL:
    idx = clients[t]
    a, b = train_test_split(idx, test_size=0.4, random_state=0, stratify=ds.y[idx])
    tr_idx[t], te_idx[t] = a, b
    local_rs[t] = oracle(a)

global_rs = aggregate_rules_semantic([local_rs[t] for t in DUAL], core, min_samples=2).global_ruleset
print(f"{'client':10s} {'global-only':>12s} {'local-only':>11s} {'personalized':>13s}")
B = {"g": [], "l": [], "p": []}
for t in DUAL:
    te = te_idx[t]
    pers = personalize(global_rs, local_rs[t])
    g = global_rs.accuracy(Fc[te], ds.y[te], core)
    l = local_rs[t].accuracy(Fc[te], ds.y[te], core)
    p = pers.accuracy(Fc[te], ds.y[te], core)
    for k, v in (("g", g), ("l", l), ("p", p)):
        B[k].append(v)
    print(f"{t:10s} {g:>12.3f} {l:>11.3f} {p:>13.3f}")
print(f"{'MEAN':10s} {np.mean(B['g']):>12.3f} {np.mean(B['l']):>11.3f} {np.mean(B['p']):>13.3f}")
