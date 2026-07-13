"""Tests for the federated RuleFit head (tomato_fl/rulefit.py). Deterministic, 0-API."""
import numpy as np

from tomato_fl import rulefit as RF
from tomato_fl.hybrid_coefficients import consensus_coefficients
from tomato_fl.rules import Predicate, Rule
from tomato_fl import conformal as C

NAMES = ["PRI", "CTR2"]


def _rule(f, op, thr, cls=1):
    return Rule((Predicate(f, op, thr),), cls)


# ---- activation matrix == manual Rule.fires, strictly 0/1 ------------------------------------
def test_activation_matrix_correct():
    vocab = [_rule("PRI", "<=", -0.005), _rule("CTR2", ">", 0.7)]
    F = np.array([[-0.01, 0.8], [0.02, 0.5], [-0.2, 0.9]])
    A = RF.build_activation_matrix(F, NAMES, vocab)
    assert A.shape == (3, 2)
    assert set(np.unique(A).tolist()) <= {0.0, 1.0}
    for i, row in enumerate(F):
        d = dict(zip(NAMES, row))
        for j, r in enumerate(vocab):
            assert A[i, j] == (1.0 if r.fires(d) else 0.0)


# ---- vocabulary dedup granularity: class-free, threshold-aware, conjunctions kept -------------
def test_vocab_dedup_granularity():
    r_dis = _rule("PRI", "<=", -0.005, cls=1)
    r_hlt = _rule("PRI", "<=", -0.005, cls=0)          # same predicate, opposite vote -> one column
    r_thr = _rule("PRI", "<=", 0.010, cls=1)           # distinct threshold -> distinct column
    conj = Rule((Predicate("PRI", "<=", -0.005), Predicate("CTR2", ">", 0.7)), 1)
    vocab = RF.assemble_vocabulary([[r_dis, r_hlt, r_thr]], tree_rules=[conj])
    keys = [RF.predicate_key(r) for r in vocab]
    assert len(vocab) == 3                              # r_dis==r_hlt collapse; r_thr + conj distinct
    assert "PRI <= -0.005" in keys and "PRI <= 0.01" in keys
    assert "CTR2 > 0.7 AND PRI <= -0.005" in keys        # conjunction preserved, predicates sorted
    assert keys == sorted(keys)                          # deterministic column order


def test_threshold_grid():
    F = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    grid = RF._threshold_grid_rules(["x"], F, ["x"], k=3)
    assert len(grid) == 3 and all(len(r.predicates) == 1 and r.predicates[0].op == "<=" for r in grid)
    thrs = sorted(r.predicates[0].threshold for r in grid)
    assert thrs == [1.0, 2.0, 3.0]                       # interior quartiles of 0..4


# ---- predict == sigmoid(A @ coef + b); proba sums to 1; predict == argmax --------------------
def test_predict_matches_manual():
    vocab = [_rule("PRI", "<=", -0.005), _rule("CTR2", ">", 0.7)]
    keys = [RF.predicate_key(r) for r in vocab]
    rf = RF.FederatedRuleFit(vocab, keys, NAMES, np.array([2.0, -1.5]), 0.3, 0)
    F = np.array([[-0.01, 0.8], [0.02, 0.5]])
    A = RF.build_activation_matrix(F, NAMES, vocab)
    p = rf.predict_proba(F)
    z = A @ rf.coef + rf.intercept
    manual = 1.0 / (1.0 + np.exp(-z))
    assert np.allclose(p[:, 1], manual) and np.allclose(p.sum(axis=1), 1.0)
    assert np.array_equal(rf.predict(F), p.argmax(axis=1))
    # readout is |w|-sorted with learned direction (w>0 -> diseased)
    ro = rf.readout()
    assert ro[0].startswith("IF PRI <= -0.005 THEN diseased") and "w=+2" in ro[0]
    assert "THEN healthy" in ro[1]                       # negative-weight rule -> healthy direction


# ---- federated fit: determinism + consensus == size-weighted FedAvg of per-client L1 ----------
def _toy_fed():
    rng = np.random.default_rng(0)
    n = 80
    F = np.column_stack([rng.normal(0, 1, n), rng.normal(0, 1, n)])
    y = (F[:, 0] + 0.5 * F[:, 1] > 0).astype(int)
    clients = ["A", "B"]
    train_idx = {"A": np.arange(0, 30), "B": np.arange(30, 80)}   # different sizes -> weighting matters
    vocab = RF.assemble_vocabulary(
        [[_rule("PRI", "<=", 0.0), _rule("PRI", ">", 0.5), _rule("CTR2", "<=", 0.0),
          _rule("CTR2", ">", -0.5)]])
    return F, y, clients, train_idx, vocab


def test_federated_determinism_and_size_weighting():
    F, y, clients, train_idx, vocab = _toy_fed()
    rf1 = RF.fit_federated_rulefit(F, NAMES, y, train_idx, clients, vocab, C=1.0)
    rf2 = RF.fit_federated_rulefit(F, NAMES, y, train_idx, clients, vocab, C=1.0)
    assert np.array_equal(rf1.coef, rf2.coef)            # byte-identical (fixed data + liblinear)

    keys = [RF.predicate_key(r) for r in vocab]
    A = RF.build_activation_matrix(F, NAMES, vocab)
    coefs, _b = RF.extract_per_client_rule_coefficients(A, y, train_idx, clients, keys, C=1.0)
    sizes = {c: len(train_idx[c]) for c in clients}
    coef_manual, used = consensus_coefficients(coefs, keys, sizes)
    assert set(used) == set(clients)
    assert np.allclose(rf1.coef, coef_manual)            # fit uses the size-weighted consensus


def test_exclude_changes_consensus():
    F, y, clients, train_idx, vocab = _toy_fed()
    full = RF.fit_federated_rulefit(F, NAMES, y, train_idx, clients, vocab, C=1.0)
    excl = RF.fit_federated_rulefit(F, NAMES, y, train_idx, clients, vocab, C=1.0, exclude=["A"])
    assert not np.allclose(full.coef, excl.coef)         # dropping a client moves the consensus


# ---- leakage guard: a rule firing ONLY on held-out rows gets ~0 weight ------------------------
def test_leakage_guard():
    n = 60
    x = np.zeros(n)                                      # train rows: feature x == 0
    test = np.arange(50, 60)
    x[test] = 1.0                                        # only held-out rows have x == 1
    rng = np.random.default_rng(1)
    F = np.column_stack([x, rng.normal(0, 1, n)])
    y = (F[:, 1] > 0).astype(int)
    names = ["x", "z"]
    clients = ["A"]
    train_idx = {"A": np.arange(0, 50)}                  # test rows 50..59 excluded from fitting
    leak = _rule("x", ">", 0.5)                          # fires ONLY on the held-out rows
    vocab = RF.assemble_vocabulary([[leak, _rule("z", ">", 0.0), _rule("z", "<=", 0.0)]])
    rf = RF.fit_federated_rulefit(F, names, y, train_idx, clients, vocab, C=1.0)
    j = rf.vocab_keys.index(RF.predicate_key(leak))
    assert abs(rf.coef[j]) < 1e-9                        # never fires in train -> zero weight


# ---- conformal-ready: predict_proba -> nonconformity -> sets -> coverage in [0,1] -------------
def test_conformal_ready():
    F, y, clients, train_idx, vocab = _toy_fed()
    rf = RF.fit_federated_rulefit(F, NAMES, y, train_idx, clients, vocab, C=1.0)
    cal_idx, te_idx = np.arange(0, 40), np.arange(40, 80)
    ncal = C.prob_nonconformity_matrix(rf.predict_proba(F[cal_idx]))
    nte = C.prob_nonconformity_matrix(rf.predict_proba(F[te_idx]))
    cal = C.calibrate(ncal, y[cal_idx], alpha=0.1, scorer="prob")
    cov = C.coverage(C.predict_sets(nte, cal), y[te_idx])
    assert 0.0 <= cov <= 1.0


# ---- end-to-end on the real random partition (mock LLM, 0-API) --------------------------------
def test_end_to_end_mock_random_partition():
    from tomato_fl.domain import RandomPartitionDomain
    from tomato_fl.evaluation import _core_matrix
    from tomato_fl.round_loop import RoundConfig

    dom = RandomPartitionDomain(n_clients=4, seed=0)
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    # simple 70/30 train/test per client
    train_idx = {c: cidx[c][: int(0.7 * len(cidx[c]))] for c in clients}
    test_idx = {c: cidx[c][int(0.7 * len(cidx[c])):] for c in clients}
    train_pool = np.concatenate([train_idx[c] for c in clients])

    cfg = RoundConfig(strategy="llm", mock=True, show_work=True, restrict_whitelist=True,
                      eval_examples_per_client=6, seed=0)
    llm_rules = RF.harvest_candidate_rules(dom, cfg, include_groups=clients, include_indices=train_pool)
    tree_rules = RF.tree_rules_per_client(Fc, y, subset, train_idx, clients)
    vocab = RF.assemble_vocabulary(list(llm_rules.values()), tree_rules=tree_rules,
                                   threshold_grid=2, F_train=Fc[train_pool], names=subset)
    assert len(vocab) >= 1                                # at least the tree/grid rules exist

    rf = RF.fit_federated_rulefit(Fc, subset, y, train_idx, clients, vocab, C=1.0)
    te = np.concatenate([test_idx[c] for c in clients])
    acc = float((rf.predict(Fc[te]) == y[te]).mean())
    assert 0.0 <= acc <= 1.0
    assert rf.n_active() >= 0 and isinstance(rf.readout(), list)
