"""Iterative, weight-based federated trainer — the DENSE ceiling arm (FedAvg/FedProx/FedOpt/FedAdam).

Why this exists: every existing FedAvg helper in the repo is ONE-SHOT (each client trains a full
sklearn logistic once, weights averaged once). FedProx needs a proximal term (mu/2)||w - w_global||^2
INSIDE the local objective, and FedOpt/FedAdam keep server-side optimizer state ACROSS communication
rounds — neither is expressible one-shot. So this is a small, deterministic PyTorch trainer (CPU) that
runs genuine rounds: broadcast -> local SGD/Adam on GLOBALLY-standardized features -> size-weighted
server aggregation -> repeat. It backs both a torch logistic (to validate against the logged one-shot
FedAvg-logistic 0.836) and the paper's MLP (Zhou et al. 2025 got ~0.93 with NN + FedProx).

Design decisions (see 00_eda/RESULTS_LOG.md R22 / the plan):
  * FEDERATED STANDARDIZATION reuses the exact law-of-total-variance math from
    evaluation.fedavg_logistic_cold_transfer / run_arnab_multiseed.fedavg_logistic_infed, so a
    torch-logistic FedAvg run is directly comparable to the existing helpers.
  * BatchNorm running stats do NOT federate (they are buffers, and Tray1 is concept-inverted so its
    stats are the wrong sign). Default norm = LayerNorm (no cross-batch buffers); global input
    standardization does the activation-scaling BN was there for. `norm="batch"` kept only as an ablation.
  * Aggregation happens in a flat weight vector (sorted state_dict keys); with LayerNorm everything is a
    float parameter, so there are no integer buffers to special-case.
  * Fully deterministic (seeded torch+numpy, CPU, deterministic algorithms) -> byte-identical reruns.

The fitted model exposes .predict / .predict_proba on RAW (un-standardized) input, matching the
`_FedLogit` interface in scripts/run_conformal.py, so it can later feed the conformal layer for free.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------
def _set_determinism(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32 - 1))
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    torch.backends.cudnn.deterministic = True  # harmless on CPU


# ---------------------------------------------------------------------------
# models (torch, CPU) — both output 2-class logits; loss = CrossEntropy (== softmax + NLL)
# ---------------------------------------------------------------------------
def _norm_layer(kind: str, dim: int) -> nn.Module:
    if kind == "layer":
        return nn.LayerNorm(dim)
    if kind == "batch":
        return nn.BatchNorm1d(dim)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {kind!r}")


class LogisticModule(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 2):
        super().__init__()
        self.lin = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        return self.lin(x)


class MLPModule(nn.Module):
    """Paper NN: 2 hidden layers + norm + dropout + softmax/CE (BN -> LayerNorm under federation)."""

    def __init__(self, in_dim: int, hidden=(64, 32), n_classes: int = 2,
                 dropout: float = 0.3, norm: str = "layer"):
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), _norm_layer(norm, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
@dataclass
class FedConfig:
    strategy: str = "fedavg"        # fedavg | fedprox | fedopt | fedadam
    model: str = "mlp"              # logistic | mlp
    rounds: int = 30
    local_epochs: int = 5
    lr: Optional[float] = None      # default resolved per-model (logistic 0.05 / mlp 0.01)
    batch_size: int = 32
    mu: float = 0.01                # FedProx proximal coeff (used only when strategy == "fedprox")
    server_lr: float = 1.0          # FedOpt/FedAdam server step
    server_momentum: float = 0.9    # FedOpt
    server_beta1: float = 0.9       # FedAdam
    server_beta2: float = 0.99
    server_eps: float = 1e-3
    weight_decay: float = 1e-3
    hidden: tuple = (64, 32)
    dropout: float = 0.3
    norm: str = "layer"
    seed: int = 0

    def resolved_lr(self) -> float:
        if self.lr is not None:
            return float(self.lr)
        return 0.05 if self.model == "logistic" else 0.01


# ---------------------------------------------------------------------------
# federated standardization — byte-identical to the existing one-shot helpers
# ---------------------------------------------------------------------------
def federated_standardizer(X: np.ndarray, train_idx: Dict[str, np.ndarray],
                           clients: Sequence[str]):
    """Global mean/std from per-client (count, mean, var) via the law of total variance."""
    cnt = np.array([len(train_idx[c]) for c in clients], float)
    means = np.array([X[train_idx[c]].mean(0) for c in clients])
    vars_ = np.array([X[train_idx[c]].var(0) for c in clients])
    gmean = np.average(means, 0, weights=cnt)
    within = np.average(vars_, 0, weights=cnt)
    between = np.average((means - gmean) ** 2, 0, weights=cnt)
    gstd = np.sqrt(within + between) + 1e-9
    return gmean, gstd


# ---------------------------------------------------------------------------
# flat weight <-> state_dict (fixed sorted-key order)
# ---------------------------------------------------------------------------
def flatten_state(sd: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([sd[k].reshape(-1).float() for k in sorted(sd.keys())])


def unflatten_into(template: Dict[str, torch.Tensor], flat: torch.Tensor) -> Dict[str, torch.Tensor]:
    out, off = {}, 0
    for k in sorted(template.keys()):
        t = template[k]
        n = t.numel()
        out[k] = flat[off:off + n].reshape(t.shape).to(t.dtype)
        off += n
    # preserve original insertion order for load_state_dict
    return {k: out[k] for k in template.keys()}


# ---------------------------------------------------------------------------
# fitted global model — RAW-input interface (mirrors _FedLogit)
# ---------------------------------------------------------------------------
class FittedGlobalModel:
    def __init__(self, gmean, gstd, module: nn.Module):
        self.gmean = np.asarray(gmean, float)
        self.gstd = np.asarray(gstd, float)
        self.module = module.eval()

    def _logits(self, X_raw: np.ndarray) -> torch.Tensor:
        Xn = (np.asarray(X_raw, float) - self.gmean) / self.gstd
        with torch.no_grad():
            return self.module(torch.tensor(Xn, dtype=torch.float32))

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        return self._logits(X_raw).argmax(1).numpy().astype(int)

    def predict_proba(self, X_raw: np.ndarray) -> np.ndarray:
        return torch.softmax(self._logits(X_raw), dim=1).numpy()


# ---------------------------------------------------------------------------
# the iterative trainer
# ---------------------------------------------------------------------------
def _build_model(cfg: FedConfig, in_dim: int) -> nn.Module:
    if cfg.model == "logistic":
        return LogisticModule(in_dim)
    if cfg.model == "mlp":
        return MLPModule(in_dim, hidden=cfg.hidden, dropout=cfg.dropout, norm=cfg.norm)
    raise ValueError(f"unknown model {cfg.model!r}")


def _local_train(module: nn.Module, Xc: torch.Tensor, yc: torch.Tensor,
                 cfg: FedConfig, mu_eff: float, seed: int) -> Dict[str, torch.Tensor]:
    _set_determinism(seed)
    lr = cfg.resolved_lr()
    if cfg.model == "logistic":
        opt = torch.optim.SGD(module.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    else:
        opt = torch.optim.Adam(module.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    ce = nn.CrossEntropyLoss()
    prox_ref = [p.detach().clone() for p in module.parameters()] if mu_eff > 0 else None
    gen = torch.Generator().manual_seed(int(seed))
    n = Xc.shape[0]
    module.train()
    bs = max(1, min(cfg.batch_size, n))
    for _ in range(cfg.local_epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if idx.numel() < 2 and cfg.norm == "batch":
                continue                                   # BN needs >=2 in a batch
            opt.zero_grad()
            loss = ce(module(Xc[idx]), yc[idx])
            if mu_eff > 0:
                loss = loss + 0.5 * mu_eff * sum(((p - g) ** 2).sum()
                                                 for p, g in zip(module.parameters(), prox_ref))
            loss.backward()
            opt.step()
    return copy.deepcopy(module.state_dict())


def federated_train(X: np.ndarray, y: np.ndarray, train_idx: Dict[str, np.ndarray],
                    clients: Sequence[str], cfg: FedConfig,
                    gmean=None, gstd=None) -> FittedGlobalModel:
    """Iterative weight-based FL. Returns a FittedGlobalModel (RAW-input .predict/.predict_proba)."""
    _set_determinism(cfg.seed)
    if gmean is None or gstd is None:
        gmean, gstd = federated_standardizer(X, train_idx, clients)
    in_dim = X.shape[1]
    module = _build_model(cfg, in_dim)
    template = copy.deepcopy(module.state_dict())
    global_flat = flatten_state(template)

    # standardized per-client training tensors (float32)
    Xc = {c: torch.tensor((X[train_idx[c]] - gmean) / gstd, dtype=torch.float32) for c in clients}
    yc = {c: torch.tensor(np.asarray(y)[train_idx[c]], dtype=torch.long) for c in clients}
    sizes = np.array([len(train_idx[c]) for c in clients], float)
    N = float(sizes.sum())

    mu_eff = cfg.mu if cfg.strategy == "fedprox" else 0.0
    m = torch.zeros_like(global_flat)   # server momentum / 1st moment
    v = torch.zeros_like(global_flat)   # server 2nd moment (FedAdam)

    for t in range(1, cfg.rounds + 1):
        delta = torch.zeros_like(global_flat)
        for ci, c in enumerate(clients):
            module.load_state_dict(unflatten_into(template, global_flat))
            cseed = int(cfg.seed) * 100003 + t * 97 + ci
            client_sd = _local_train(module, Xc[c], yc[c], cfg, mu_eff, cseed)
            delta += (sizes[ci] / N) * (flatten_state(client_sd) - global_flat)

        if cfg.strategy in ("fedavg", "fedprox"):
            global_flat = global_flat + delta                       # server_lr = 1 -> weighted average
        elif cfg.strategy == "fedopt":
            m = cfg.server_momentum * m + delta
            global_flat = global_flat + cfg.server_lr * m
        elif cfg.strategy == "fedadam":
            m = cfg.server_beta1 * m + (1 - cfg.server_beta1) * delta
            v = cfg.server_beta2 * v + (1 - cfg.server_beta2) * (delta * delta)
            mhat = m / (1 - cfg.server_beta1 ** t)
            vhat = v / (1 - cfg.server_beta2 ** t)
            global_flat = global_flat + cfg.server_lr * mhat / (torch.sqrt(vhat) + cfg.server_eps)
        else:
            raise ValueError(f"unknown strategy {cfg.strategy!r}")

    module.load_state_dict(unflatten_into(template, global_flat))
    return FittedGlobalModel(gmean, gstd, module)
