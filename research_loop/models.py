"""Extended model roster for the paper benchmark + universal-model search.

Adds to sweep.make_classifiers: LDA, QDA, GaussianNB, ExtraTrees, GradientBoosting, Ridge, AdaBoost, and
two torch deep models (MLP / 1D-CNN) wrapped in a minimal sklearn-compatible interface (fit / predict /
predict_proba / decision_function) so they drop into the existing cold_loto / infed harness. Deep models
standardize inside fit (train stats only → leakage-clean), use a stratified val split for early stopping,
and class-weighted cross-entropy (milk is ~20% positive). CPU, seeded for reproducibility.
"""
from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVC

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- torch base
def _seed_everything(seed):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 31))


class _TorchClf:
    """Minimal sklearn-compatible wrapper. Subclasses build .net in _build(n_features)."""
    is_torch = True

    def __init__(self, seed=0, epochs=300, lr=1e-3, weight_decay=1e-4, batch=64, patience=25,
                 val_frac=0.2, hidden=(128, 64), dropout=0.3, channels=(16, 32), kernel=7, augment=0.0):
        self.seed = seed; self.epochs = epochs; self.lr = lr; self.weight_decay = weight_decay
        self.batch = batch; self.patience = patience; self.val_frac = val_frac
        self.hidden = hidden; self.dropout = dropout; self.channels = channels; self.kernel = kernel
        self.augment = augment

    # -- to be provided by subclass
    def _build(self, n_features):
        raise NotImplementedError

    def _prep(self, X):
        Xs = (np.asarray(X, np.float32) - self.mu_) / self.sd_
        return np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, X, y):
        _seed_everything(self.seed)
        X = np.asarray(X, np.float32); y = np.asarray(y).astype(np.int64)
        self.mu_ = X.mean(0, keepdims=True); self.sd_ = X.std(0, keepdims=True) + 1e-6
        self.n_features_ = X.shape[1]
        self.net = self._build(X.shape[1])
        # stratified val split for early stopping
        rng = np.random.default_rng(self.seed)
        val = np.zeros(len(y), bool)
        for c in (0, 1):
            idx = np.where(y == c)[0]
            k = max(1, int(round(self.val_frac * len(idx)))) if len(idx) > 4 else 0
            if k:
                val[rng.choice(idx, k, replace=False)] = True
        tr = ~val
        Xtr = torch.tensor(self._prep(X[tr])); ytr = torch.tensor(y[tr])
        Xva = torch.tensor(self._prep(X[val])) if val.any() else None
        yva = torch.tensor(y[val]) if val.any() else None
        # class weights (milk imbalance)
        cw = np.bincount(y[tr], minlength=2).astype(np.float32)
        cw = (cw.sum() / (2 * np.maximum(cw, 1)))
        lossfn = nn.CrossEntropyLoss(weight=torch.tensor(cw))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best, best_state, bad = -1.0, None, 0
        n = len(ytr)
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n)
            for i in range(0, n, self.batch):
                bi = perm[i:i + self.batch]
                xb = Xtr[bi]
                if self.augment > 0:                       # spectral scatter/baseline/noise augmentation
                    a = self.augment
                    xb = xb * (1 + a * torch.randn(xb.shape[0], 1)) + a * torch.randn(xb.shape[0], 1) \
                        + a * torch.randn_like(xb)
                opt.zero_grad()
                out = self.net(xb)
                loss = lossfn(out, ytr[bi])
                loss.backward(); opt.step()
            # early stopping on val AUC-ish (accuracy proxy); fall back to train
            self.net.eval()
            with torch.no_grad():
                if Xva is not None and len(np.unique(yva.numpy())) == 2:
                    s = torch.softmax(self.net(Xva), 1)[:, 1].numpy()
                    from sklearn.metrics import roc_auc_score
                    score = roc_auc_score(yva.numpy(), s)
                else:
                    score = -float(lossfn(self.net(Xtr), ytr))
            if score > best + 1e-4:
                best, best_state, bad = score, {k: v.clone() for k, v in self.net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def _logits(self, X):
        with torch.no_grad():
            return self.net(torch.tensor(self._prep(np.asarray(X, np.float32)))).numpy()

    def predict(self, X):
        return self._logits(X).argmax(1).astype(int)

    def predict_proba(self, X):
        z = self._logits(X); z = z - z.max(1, keepdims=True)
        e = np.exp(z); return e / e.sum(1, keepdims=True)

    def decision_function(self, X):
        z = self._logits(X); return z[:, 1] - z[:, 0]


class TorchMLP(_TorchClf):
    def _build(self, n_features):
        layers, d = [], n_features
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(self.dropout)]
            d = h
        layers += [nn.Linear(d, 2)]
        return nn.Sequential(*layers)


class _CNN(nn.Module):
    def __init__(self, n_bands, channels, kernel, dropout):
        super().__init__()
        convs, cin = [], 1
        for cout in channels:
            convs += [nn.Conv1d(cin, cout, kernel, padding=kernel // 2), nn.ReLU(),
                      nn.BatchNorm1d(cout), nn.MaxPool1d(2)]
            cin = cout
        self.conv = nn.Sequential(*convs)
        reduced = n_bands // (2 ** len(channels))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(cin * max(1, reduced), 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 2))

    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1)))


class TorchCNN1D(_TorchClf):
    def _build(self, n_features):
        return _CNN(n_features, self.channels, self.kernel, self.dropout)


# --------------------------------------------------------------------------- factory
def make_all_models(seed):
    """The full roster. Classical get a StandardScaler pipeline; torch models scale internally."""
    return {
        "logistic_l2": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "logistic_l1": make_pipeline(StandardScaler(),
                                     LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=3000)),
        "ridge": make_pipeline(StandardScaler(), RidgeClassifier()),
        "svm_linear": make_pipeline(StandardScaler(), SVC(kernel="linear", probability=False)),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma="scale")),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "lda": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
        "qda": make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=0.1)),
        "gaussian_nb": make_pipeline(StandardScaler(), GaussianNB()),
        "plsda": PLSRegression(n_components=8),
        "rf": RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1),
        "extra_trees": ExtraTreesClassifier(n_estimators=400, random_state=seed, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
        "hgb": HistGradientBoostingClassifier(random_state=seed),
        "adaboost": AdaBoostClassifier(n_estimators=200, random_state=seed),
        "mlp_torch": TorchMLP(seed=seed),
        "cnn1d_torch": TorchCNN1D(seed=seed),
        **_supplementary(seed),
    }


def _supplementary(seed):
    """Additional classical families for benchmark completeness."""
    from sklearn.linear_model import SGDClassifier, PassiveAggressiveClassifier
    from sklearn.neighbors import NearestCentroid
    from sklearn.ensemble import BaggingClassifier, VotingClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.tree import DecisionTreeClassifier
    return {
        "sgd_log": make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", max_iter=3000,
                                                                 random_state=seed)),
        "passive_aggressive": make_pipeline(StandardScaler(),
                                            PassiveAggressiveClassifier(max_iter=3000, random_state=seed)),
        "nearest_centroid": make_pipeline(StandardScaler(), NearestCentroid()),
        "bagging": BaggingClassifier(n_estimators=150, random_state=seed, n_jobs=-1),
        "voting_soft": make_pipeline(StandardScaler(), VotingClassifier(estimators=[
            ("lr", LogisticRegression(max_iter=3000)),
            ("lda", LinearDiscriminantAnalysis()),
            ("gnb", GaussianNB())], voting="soft")),
        "calibrated_svm": make_pipeline(StandardScaler(),
                                        CalibratedClassifierCV(SVC(kernel="linear"), cv=3)),
    }


DEEP = {"mlp_torch", "cnn1d_torch"}
NEW_THIS_GOAL = {"ridge", "lda", "qda", "gaussian_nb", "extra_trees", "gradient_boosting",
                 "adaboost", "mlp_torch", "cnn1d_torch"}
