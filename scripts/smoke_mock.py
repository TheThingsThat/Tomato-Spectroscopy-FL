"""End-to-end MOCK smoke test -- runs the full client->server->prompt loop with
ZERO live API queries (FEDDTPT_MOCK / mock=True). Proves the pieces interlock
before we spend any NaviGator calls.

Pipeline exercised:
  load+dedup -> features -> partition by tray (clients) -> per-client no-LLM rule
  oracle -> server rule aggregation -> evaluate global ruleset (no-LLM) under
  leave-one-tray-out -> render prompts + classify a few samples with the MOCK LLM.

Run:  PYTHONPATH=<project root> python scripts/smoke_mock.py
"""

import numpy as np

from tomato_fl import data_spectra, features
from tomato_fl.black_box_llm import BlackBoxLLM
from tomato_fl.rules import fit_rule_oracle
from tomato_fl.server_rules import aggregate_rules
from tomato_fl.spectra_evaluator import SpectraEvaluator
from tomato_fl.spectra_task import SpectraTask, make_examples

ds = data_spectra.load_dataset(clip_saturation=True)
F, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
core = features.CORE_FEATURES
core_idx = [names.index(n) for n in core]
print(ds.summary())
print(f"core features: {core}\n")

clients = ds.client_indices()         # tray -> indices (natural FL partition)
task = SpectraTask(feature_subset=core)

# ---- per-client no-LLM rule oracle (trained on the client's OWN data) ----
client_rulesets = {}
print("=== per-client rule oracles (no LLM) ===")
for tray, idx in clients.items():
    yloc = ds.y[idx]
    if len(set(yloc.tolist())) < 2:
        print(f"  {tray}: single-class client (n={len(idx)}, "
              f"{'healthy-only' if yloc[0]==0 else 'diseased-only'}) -> no rules")
        continue
    rs = fit_rule_oracle(F[np.ix_(idx, core_idx)], yloc, core, max_depth=2)
    client_rulesets[tray] = rs
    acc = rs.accuracy(F[np.ix_(idx, core_idx)], yloc, core)
    print(f"  {tray}: {len(rs.rules)} rules, in-client acc={acc:.3f}")
    for r in rs.rules:
        print(f"      {r.text()}  (w={r.weight:.2f})")

# ---- server aggregation: synthesize a global ruleset ----
print("\n=== server rule synthesis (v0 structural consensus) ===")
global_rs = aggregate_rules(list(client_rulesets.values()), min_clients=2)
print(global_rs.text())

# ---- evaluate global ruleset (no-LLM) under leave-one-tray-out ----
print("\n=== global ruleset (no-LLM) under leave-one-tray-out ===")
Fc = F[:, core_idx]
accs = []
for held, _tr, te in ds.leave_one_tray_out():
    m = global_rs.metrics(Fc[te], ds.y[te], core)
    accs.append(m["accuracy"])
    print(f"  {held}: acc={m['accuracy']:.3f} recall_dis={m['recall_diseased']:.3f} "
          f"spec_hea={m['specificity_healthy']:.3f}")
print(f"  LOTO mean (global rules, no-LLM) = {np.mean(accs):.3f}")

# ---- MOCK black-box LLM classification with the ruleset as prompt content ----
print("\n=== MOCK LLM classification (ruleset as prompt content), zero queries ===")
llm = BlackBoxLLM(provider="navigator", mock=True)
ev = SpectraEvaluator(task, llm, concurrency=1)
held_idx = clients["Tray1"]
fewshot = make_examples(F, ds.y, names, clients["Tray3"][:6], ds.trays)
eval_ex = make_examples(F, ds.y, names, held_idx[:20], ds.trays)
llm_acc = ev.llm_accuracy(eval_ex, ruleset=global_rs, fewshot=fewshot)
rule_acc = ev.rule_accuracy(global_rs, eval_ex)
print(f"  sample prompt:\n  " + task.build_prompt(eval_ex[0].features, ruleset=global_rs,
                                                   fewshot=fewshot).replace("\n", "\n  "))
print(f"\n  MOCK llm_accuracy (meaningless, mock)={llm_acc:.3f}  "
      f"no-LLM rule_accuracy={rule_acc:.3f}")
print(f"  llm.n_calls={llm.n_calls}  (mock -> 0 live queries)")

assert llm.mock and llm.api_key is None, "smoke test must not hit the live API"
print("\nSMOKE OK: full client->server->prompt loop runs end-to-end with zero queries.")
