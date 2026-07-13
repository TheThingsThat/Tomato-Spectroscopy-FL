"""Tests for the iterative federated NN/logistic trainer (deterministic, CPU, no network)."""
import numpy as np
from sklearn.linear_model import LogisticRegression

from tomato_fl.federated_nn import (FedConfig, FittedGlobalModel, federated_standardizer,
                                    federated_train, flatten_state)


def _synth_clients(k=4, n_per=60, d=8, seed=0):
    """IID linearly-separable-ish 2-class data partitioned into k clients + a 70/30 split each."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    X = rng.normal(size=(k * n_per, d))
    logit = X @ w + 0.3 * rng.normal(size=k * n_per)
    y = (logit > np.median(logit)).astype(int)
    order = rng.permutation(len(y))
    cidx = {f"c{c}": order[c * n_per:(c + 1) * n_per] for c in range(k)}
    clients = list(cidx)
    train_idx, test_idx = {}, {}
    for c in clients:
        idx = cidx[c]
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        rng.shuffle(pos); rng.shuffle(neg)
        cut_p, cut_n = int(0.7 * len(pos)), int(0.7 * len(neg))
        train_idx[c] = np.concatenate([pos[:cut_p], neg[:cut_n]])
        test_idx[c] = np.concatenate([pos[cut_p:], neg[cut_n:]])
    return X, y, clients, train_idx, test_idx


def _fitted_weights(fm: FittedGlobalModel):
    return flatten_state(fm.module.state_dict())


# ---- FedProx(mu=0) is byte-identical to FedAvg ----
def test_fedprox_mu0_equals_fedavg():
    X, y, clients, tr, _ = _synth_clients(seed=1)
    base = dict(model="logistic", rounds=8, local_epochs=2, seed=3)
    fa = federated_train(X, y, tr, clients, FedConfig(strategy="fedavg", **base))
    fp = federated_train(X, y, tr, clients, FedConfig(strategy="fedprox", mu=0.0, **base))
    assert np.allclose(_fitted_weights(fa).numpy(), _fitted_weights(fp).numpy(), atol=1e-6)


# ---- determinism: same cfg/seed -> identical predictions and weights ----
def test_determinism_two_runs():
    X, y, clients, tr, te = _synth_clients(seed=2)
    cfg = FedConfig(strategy="fedprox", model="mlp", rounds=6, local_epochs=2, seed=7)
    a = federated_train(X, y, tr, clients, cfg)
    b = federated_train(X, y, tr, clients, cfg)
    Xte = X[np.concatenate([te[c] for c in clients])]
    assert np.array_equal(a.predict(Xte), b.predict(Xte))
    assert np.allclose(_fitted_weights(a).numpy(), _fitted_weights(b).numpy(), atol=0)


# ---- torch-logistic FedAvg roughly matches the standard one-shot weight-average on IID data ----
def test_torch_fedavg_matches_oneshot_logistic_on_iid():
    X, y, clients, tr, te = _synth_clients(k=4, n_per=90, seed=4)
    gmean, gstd = federated_standardizer(X, tr, clients)
    # one-shot reference: per-client sklearn logistic on globally-standardized data, weights averaged
    coefs, ints, wts = [], [], []
    for c in clients:
        lr = LogisticRegression(max_iter=5000).fit((X[tr[c]] - gmean) / gstd, y[tr[c]])
        coefs.append(lr.coef_[0]); ints.append(lr.intercept_[0]); wts.append(len(tr[c]))
    gc = np.average(coefs, 0, weights=wts); gi = float(np.average(ints, weights=wts))
    teidx = np.concatenate([te[c] for c in clients])
    ref = (((X[teidx] - gmean) / gstd) @ gc + gi > 0).astype(int)
    ref_acc = (ref == y[teidx]).mean()

    fm = federated_train(X, y, tr, clients,
                         FedConfig(strategy="fedavg", model="logistic", rounds=60, local_epochs=5, seed=0),
                         gmean=gmean, gstd=gstd)
    torch_acc = (fm.predict(X[teidx]) == y[teidx]).mean()
    assert abs(torch_acc - ref_acc) < 0.08          # anchored to the trusted one-shot number
    assert torch_acc > 0.75                          # both should classify the easy IID task well


# ---- the NN actually trains (rounds>0 beats random init) ----
def test_nn_trains_and_improves():
    X, y, clients, tr, te = _synth_clients(seed=5)
    teidx = np.concatenate([te[c] for c in clients])
    base = dict(strategy="fedavg", model="mlp", local_epochs=3, seed=0)
    untrained = federated_train(X, y, tr, clients, FedConfig(rounds=0, **base))
    trained = federated_train(X, y, tr, clients, FedConfig(rounds=40, **base))
    acc0 = (untrained.predict(X[teidx]) == y[teidx]).mean()
    acc1 = (trained.predict(X[teidx]) == y[teidx]).mean()
    assert acc1 > acc0 + 0.1 and acc1 > 0.7


# ---- federated standardization == pooled mean/std when clients partition the data ----
def test_federated_standardization_correctness():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6)) * rng.uniform(1, 5, 6) + rng.uniform(-3, 3, 6)
    y = rng.integers(0, 2, 200)
    order = rng.permutation(200)
    tr = {f"c{c}": order[c * 50:(c + 1) * 50] for c in range(4)}   # equal partition of all 200
    clients = list(tr)
    gmean, gstd = federated_standardizer(X, tr, clients)
    assert np.allclose(gmean, X.mean(0), atol=1e-9)
    assert np.allclose(gstd, X.std(0), atol=1e-6)                   # law of total variance == pooled std


# ---- FedOpt server optimizer state persists across rounds ----
def test_fedopt_server_state_persists():
    X, y, clients, tr, _ = _synth_clients(seed=6)
    base = dict(model="logistic", rounds=10, local_epochs=2, seed=1)
    fa = federated_train(X, y, tr, clients, FedConfig(strategy="fedavg", **base))
    # FedOpt with momentum=0, server_lr=1 collapses to FedAvg
    fo0 = federated_train(X, y, tr, clients,
                          FedConfig(strategy="fedopt", server_momentum=0.0, server_lr=1.0, **base))
    assert np.allclose(_fitted_weights(fa).numpy(), _fitted_weights(fo0).numpy(), atol=1e-6)
    # FedOpt with momentum!=0 accumulates -> differs from FedAvg
    fom = federated_train(X, y, tr, clients,
                          FedConfig(strategy="fedopt", server_momentum=0.9, server_lr=1.0, **base))
    assert not np.allclose(_fitted_weights(fa).numpy(), _fitted_weights(fom).numpy(), atol=1e-4)


# ---- predict / predict_proba interface takes RAW input and returns correct shapes ----
def test_predict_interface():
    X, y, clients, tr, te = _synth_clients(seed=8)
    fm = federated_train(X, y, tr, clients, FedConfig(model="mlp", rounds=5, seed=0))
    Xte = X[te[clients[0]]]
    pred = fm.predict(Xte)
    proba = fm.predict_proba(Xte)
    assert pred.shape == (len(Xte),) and pred.dtype == int
    assert proba.shape == (len(Xte), 2)
    assert np.allclose(proba.sum(1), 1.0, atol=1e-5)
