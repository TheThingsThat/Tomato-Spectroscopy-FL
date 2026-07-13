"""End-to-end MOCK run of the federated insight-refinement loop — ZERO API.

Prints per-round history for one strategy, the four-aggregator comparison, the
size-vs-accuracy Pareto, baseline references, and per-tray personalization.

Run:  PYTHONPATH=<project root> python scripts/run_insight_loop_mock.py
"""
import numpy as np

from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.round_loop import RoundConfig, run_insight_refinement, _build_validation_fold
from tomato_fl.rules import RuleSet
from tomato_fl.evaluation import (compare_aggregators, pareto_size_vs_accuracy,
                                  compare_baselines, loto_cold_transfer,
                                  loto_cold_transfer_regime, loto_personalized_eval)

dom = TomatoSpectraDomain()

print("=== single-strategy run (hybrid, mock) — per-round history ===")
cfg = RoundConfig(strategy="hybrid", mock=True, max_rounds=5, seed=0)
res = run_insight_refinement(dom, cfg)
for h in res.history:
    print(f"  round {h['round']}: K={h['k']} val_acc={h['val_acc']} "
          f"agg_calls={h['aggregator_calls']} client_acc={h['client_llm_acc']}")
print(f"  best held-out acc={res.best_acc:.3f}, K={len(res.best_selected)}, "
      f"total aggregator calls={res.aggregator_calls}")
print("  selected global insights:")
for s in res.best_selected:
    print(f"    - {s.rule.text()}  (count {s.count}, grounded {s.grounded_acc:.2f})")

print("\n=== four-aggregator comparison (mock, seeds 0,1) ===")
for row in compare_aggregators(dom, RoundConfig(mock=True, max_rounds=5)):
    print(f"  {row['strategy']:8s} val_acc={row['val_acc_mean']:.3f}±{row['val_acc_std']:.3f} "
          f"K={row['K_mean']} agg_calls={row['agg_calls']}")

print("\n=== size-vs-accuracy Pareto (final hybrid store) ===")
X, y, groups, meta = dom.load()
F, names = dom.compute_features(X, meta)
ci = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
val_idx, _ = _build_validation_fold(ci, y, cfg.val_frac, cfg.seed)
for p in pareto_size_vs_accuracy(res.store.all(), F[val_idx], y[val_idx], names):
    print(f"  K={p['k']}: val_acc={p['val_acc']}")

print("\n=== baselines (same val fold) ===")
print(" ", compare_baselines(dom))

print("\n=== HEADLINE: cold transfer to an UNSEEN tray (leave-one-tray-out, no peeking) ===")
print("    insights derived from the OTHER trays, applied COLD to the held-out tray")
ct = loto_cold_transfer(dom, RoundConfig(mock=True, max_rounds=4))
trays = ct["trays"]
hdr = "  " + "strategy".ljust(14) + "".join(t.ljust(8) for t in trays) + "MEAN"
print(hdr)
for s, row in ct["aggregators"].items():
    print("  " + s.ljust(14) + "".join(f"{row[t]:<8}" for t in trays) + str(row["MEAN"]))
b = ct["baselines"]
for name in ("tree_core", "raw_logistic"):
    print("  " + name.ljust(14) + "".join(f"{b[t][name]:<8}" for t in trays) + str(b["MEAN"][name]))
print("  ^ this is the metric that matters: does the insight set work on a NEW tray?")

print("\n=== REGIME-CONDITIONAL ablation (flat vs regime-routed + anchors), mock ===")
print("    each held-out tray -> nearest training regime's branch + cross-tray anchors")
rc = loto_cold_transfer_regime(dom, RoundConfig(mock=True, max_rounds=4),
                               strategies=("cluster", "llm", "expel"), also_flat=True)
rtrays = rc["trays"]
print("  " + "strategy/arm".ljust(18) + "".join(t.ljust(8) for t in rtrays) + "MEAN")
for s, r in rc["results"].items():
    print("  " + f"{s}:flat".ljust(18) + "".join(f"{r['flat'][t]:<8}" for t in rtrays) + str(r["flat"]["MEAN"]))
    print("  " + f"{s}:regime".ljust(18) + "".join(f"{r['regime'][t]:<8}" for t in rtrays) + str(r["regime"]["MEAN"]))
print("  per-fold regime match (expel): " +
      " | ".join(f"{t}:{tl['regime']}(d={tl['distance']},branch={tl['n_branch']},anch={tl['n_anchors']})"
                 for t, tl in rc["results"]["expel"]["telemetry"].items()))
print("  ^ transparency: which regime each cold tray matched + branch/anchor rule counts")

print("\n=== ORACLE upper bound (peeks at the new tray's labels; NOT the metric) ===")
default = 1 if (y == 1).mean() >= 0.5 else 0
global_rs = RuleSet([s.rule for s in res.best_selected], default)
for t, r in loto_personalized_eval(dom, global_rs).items():
    print(f"  {t}: {r}")

assert res.aggregator_calls == 0, "mock run must spend zero API calls"
print("\nMOCK OK: full insight-refinement loop runs end-to-end with zero queries.")
