"""Phase D — federated wire contract (G5), exact Gram aggregation, and survival logic."""

from __future__ import annotations

import numpy as np

from tomato_fl.discovery import federated as fed


def _client(cols, y, names, seed=0):
    return fed.make_client_report("c", cols, y, names, n_perm=300, seed=seed)


def test_client_report_is_wire_safe():
    rng = np.random.default_rng(0)
    n, k = 100, 4
    cols = rng.standard_normal((n, k))
    y = (rng.random(n) < 0.5).astype(int)
    names = [f"f{i}" for i in range(k)]
    rep = _client(cols, y, names)
    fed.assert_wire_safe(rep, n_samples=n)
    assert rep.gram.shape == (k, k)                      # feature-space, not (n,n)
    assert rep.moments[1].shape == (k,) and rep.moments[2].shape == (k,)
    assert set(rep.per_candidate_auc) == set(names)


def test_federated_gram_equals_pooled():
    rng = np.random.default_rng(1)
    M = rng.standard_normal((200, 5))
    groups = np.array([i % 4 for i in range(200)])
    y = (rng.random(200) < 0.5).astype(int)
    names = [f"f{i}" for i in range(5)]
    reports = [_client(M[groups == g], y[groups == g], names) for g in range(4)]
    fed_gram = fed.aggregate_gram(reports)
    assert np.allclose(fed_gram, M.T @ M, rtol=1e-9, atol=1e-9)   # exact


def test_holdout_survival_separates_failure_modes():
    rng = np.random.default_rng(2)
    n = 140
    names = ["pred", "inv", "noise"]

    def make(client_y, invert_holdout=False, is_holdout=False):
        pred = client_y + 0.3 * rng.standard_normal(client_y.size)
        if invert_holdout and is_holdout:
            inv = (1 - client_y) + 0.3 * rng.standard_normal(client_y.size)   # flips direction
        else:
            inv = client_y + 0.3 * rng.standard_normal(client_y.size)
        noise = rng.standard_normal(client_y.size)                            # ~ chance
        return np.column_stack([pred, inv, noise])

    train_reports = []
    for _ in range(4):
        yc = (rng.random(n) < 0.5).astype(int)
        train_reports.append(fed.make_client_report("t", make(yc), yc, names, n_perm=400))
    yh = (rng.random(n) < 0.5).astype(int)
    holdout = fed.make_client_report("h", make(yh, invert_holdout=True, is_holdout=True), yh,
                                     names, n_perm=400)
    surv = {s.name: s for s in fed.holdout_survival(train_reports, holdout, names)}
    assert surv["pred"].survives
    assert not surv["inv"].survives and surv["inv"].failure_mode == "inverts_on_holdout"
    assert not surv["noise"].survives
