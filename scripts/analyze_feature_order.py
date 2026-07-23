"""Analyze the feature-ordering confound test (run_ab_multiseed --feature-order {pri-first,pri-last,random}).

Primary outcome: citation stability -- does rb_showwork cite the SAME feature (PRI) regardless of its
position in the menu? Secondary: is any accuracy spread across orders larger than seed noise?

    python scripts/analyze_feature_order.py
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EDA = os.path.join(os.path.dirname(HERE), "00_eda")
ORDERS = [("pri-first", "sdaap_order_prifirst.json"),
          ("pri-last", "sdaap_order_prilast.json"),
          ("random", "sdaap_order_random.json")]
SEEDS = [0, 1, 2]


def cited_features(rules, menu):
    """Which menu features appear in the grounded rules (order preserved, deduped)."""
    out = []
    for r in rules or []:
        for f in sorted(menu, key=len, reverse=True):        # longest-first so substrings don't shadow
            if re.search(rf"\b{re.escape(f)}\b", r) and f not in out:
                out.append(f)
    return out


def main():
    rows, accs = [], []
    for order, fname in ORDERS:
        p = os.path.join(EDA, fname)
        if not os.path.exists(p):
            print(f"[{order}] MISSING {fname} (run not finished?)"); continue
        st = json.load(open(p))
        cfg = st.get("config", {})
        menu = cfg.get("sdaap_menu_order", [])
        pri_idx = cfg.get("pri_index")
        for s in SEEDS:
            c = st["cells"].get(f"rb_showwork|sdaap|{s}")
            if not c:
                continue
            cf = cited_features((c.get("infed") or {}).get("rules", []), menu)
            rows.append((order, pri_idx, s, cf))
            accs.append((order, s, c["infed"]["general"], c["cold"]["MEAN_all"]))

    print("\n===== FEATURE-ORDERING CONFOUND TEST (rb_showwork, full SDAAP bactspot menu) =====")
    print("PRIMARY OUTCOME -- citation stability (does it cite PRI regardless of PRI's menu position?)\n")
    print(f"{'order':<11}{'PRI pos':<9}{'seed':<6}{'cited feature(s)':<28}{'cited PRI?'}")
    for order, pri_idx, s, cf in rows:
        pos = "n/a" if pri_idx is None else f"{pri_idx + 1}/14"
        print(f"{order:<11}{pos:<9}{s:<6}{(', '.join(cf) or '(none)'):<28}{'YES' if 'PRI' in cf else 'no'}")

    n_pri = sum('PRI' in cf for *_ , cf in rows); n = len(rows)
    print(f"\n  -> PRI cited in {n_pri}/{n} cells across all positions "
          f"({'position-INVARIANT / merit-driven' if n_pri == n else 'position may matter'}).")

    print("\nSECONDARY -- accuracy (order effect vs seed noise):")
    print(f"{'order':<11}{'in-fed (mean|sd)':<20}{'cold-LOTO (mean|sd)'}")
    per_order = {}
    for order, _f in ORDERS:
        inf = [a[2] for a in accs if a[0] == order]; cold = [a[3] for a in accs if a[0] == order]
        if not inf:
            continue
        per_order[order] = (np.mean(inf), np.mean(cold))
        print(f"{order:<11}{f'{np.mean(inf):.3f} | {np.std(inf):.3f}':<20}{f'{np.mean(cold):.3f} | {np.std(cold):.3f}'}")
    if len(per_order) > 1:
        between_inf = np.std([v[0] for v in per_order.values()])
        between_cold = np.std([v[1] for v in per_order.values()])
        within_cold = np.mean([np.std([a[3] for a in accs if a[0] == o]) for o in per_order])
        print(f"\n  between-order SD: in-fed {between_inf:.3f}, cold {between_cold:.3f}  |  "
              f"within-order (seed) SD cold {within_cold:.3f}")
        print(f"  -> order effect is {'SMALLER than' if between_cold <= within_cold else 'larger than'} "
              f"seed noise (cold).")


if __name__ == "__main__":
    main()
