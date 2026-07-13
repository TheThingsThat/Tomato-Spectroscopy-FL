"""One-time central-server bootstrap: NL diagnosis need -> literature-grounded,
transfer-gated CoT anchors for the federated clients.

    python scripts/run_sdaap_bootstrap.py --need "tomato leaf disease, VIS-NIR reflectance, unspecified disease"
    python scripts/run_sdaap_bootstrap.py --need "..." --mock      # 0-API deterministic smoke

Writes two JSON artifacts under 00_eda/:
  * sdaap_rag.json        - the RAG output (entities, retrieved papers, raw index
                            recommendations). This is the cacheable "once" artifact the
                            eval consumes (round_loop gates it per-fold).
  * sdaap_bootstrap.json  - the RAG output APPLIED to the current federation: computed
                            candidate features, per-candidate gate verdicts (survived /
                            inverted, with per-tray AUC), thresholds, and the per-index CoT
                            worked-examples the central server would send to clients.
"""

import argparse
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")  # em-dashes in worked examples
except Exception:
    pass

from tomato_fl.domain import SDAAPDomain, TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix
from tomato_fl.sdaap import bootstrap as bs
from tomato_fl.sdaap.corpus import DEFAULT_CORPUS


def _load_fewshot(path, n=4):
    """A few 'question -> entities' JSON demos from the released Questions-with-labels
    file (columns: Question, Entity1:Object, Entity2:Spectrum type) to ground LLM1
    entity extraction. Best-effort; empty if the file/columns are absent."""
    if not os.path.exists(path):
        return []
    import csv
    import json as _json
    out = []
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower(): c for c in (reader.fieldnames or [])}
        qcol = cols.get("question") or next((cols[c] for c in cols if c.startswith("question")), None)
        ocol = next((cols[c] for c in cols if "object" in c), None)
        scol = next((cols[c] for c in cols if "spectrum" in c or "spectral" in c), None)
        for row in reader:
            q = (row.get(qcol) or "").strip() if qcol else ""
            o = (row.get(ocol) or "").strip() if ocol else ""
            s = (row.get(scol) or "").strip() if scol else ""
            if q and (o or s):
                out.append(f'Question: "{q}"\nJSON: ' + _json.dumps(
                    {"research_object": o, "spectral_technique": s, "question_type": "method_selection"}))
            if len(out) >= n:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--need", required=True, help="natural-language diagnosis need")
    ap.add_argument("--corpus", default=DEFAULT_CORPUS)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")   # LLM1 entity extractor
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")        # LLM2 synthesizer
    ap.add_argument("--agg-max-tokens", type=int, default=4096,          # gpt-oss reasoning model:
                    help="LLM2 token budget; gpt-oss returns EMPTY content below ~256 and needs "
                         "headroom for reasoning + the JSON (1024 was too low -> silent fallback).")
    ap.add_argument("--min-margin", type=float, default=0.05)
    ap.add_argument("--rag-out", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rag_out = args.rag_out or os.path.join(root, "00_eda", "sdaap_rag.json")
    out = args.out or os.path.join(root, "00_eda", "sdaap_bootstrap.json")

    llm1 = llm2 = None
    if not args.mock:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key (~/.navigator_key). Use --mock for an offline smoke.")
        llm1 = BlackBoxLLM(provider="navigator", model=args.client_model, max_tokens=256)
        llm2 = BlackBoxLLM(provider="navigator", model=args.aggregator_model, max_tokens=args.agg_max_tokens)

    fewshot = _load_fewshot(os.path.join(os.path.dirname(args.corpus), "questions_with_labels.csv"))

    # ---- stage 1: RAG (once) ----
    print(f"[rag] need={args.need!r}  mock={args.mock}", flush=True)
    rag = bs.run_rag(args.need, corpus_path=args.corpus, llm1=llm1, llm2=llm2,
                     mock=args.mock, fewshot=fewshot)
    bs.save_rag(rag, rag_out)
    print(f"[rag] entities={rag.entities}")
    print(f"[rag] recommended indices: {[i.get('name') for i in rag.raw_indices]}")
    print(f"[rag] wrote {rag_out}")

    # ---- stage 2: apply to the current federation (compute + gate + template) ----
    dom = SDAAPDomain(rag_out)
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    train_idx = {t: np.where(groups == t)[0] for t in sorted(set(groups.tolist()))}
    survivors, worked_example, thresholds, report = bs.gate_and_template(
        subset, F, y, names, train_idx, dom.meanings(), min_margin=args.min_margin)

    specs = [{"name": s.name, "kind": s.kind, "feature": s.feature, "template": s.template,
              "wavelengths_nm": list(s.wavelengths), "meaning": s.meaning,
              "rationale": s.rationale, "source": s.source} for s in dom.specs]
    artifact = {
        "need": args.need,
        "entities": rag.entities,
        "retrieved": rag.retrieved[:10],
        "techniques": rag.techniques,
        "candidate_features": subset,
        "computable_specs": specs,
        "dropped": dom.dropped,
        "gate": {"survivors": survivors, "thresholds": thresholds, "report": report,
                 "min_margin": args.min_margin},
        "cot_worked_examples": worked_example,
        "provenance": {**rag.provenance, "n_trays_gated": len(train_idx)},
    }
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2)

    # ---- human summary ----
    print("\n==================== SDAAP BOOTSTRAP SUMMARY ====================")
    print(f"need         : {args.need}")
    print(f"entities     : {rag.entities}")
    print(f"candidates   : {subset}")
    if dom.dropped:
        print(f"dropped (OOR): {[d.get('name') for d in dom.dropped]}")
    print("\ngate verdicts (per-tray single-feature AUC; consistent sign => survives):")
    for row in report:
        mark = "KEEP" if row["verdict"] == "survived" else "drop"
        print(f"  [{mark}] {row['feature']:<20} {row['per_tray_auc']}")
    print(f"\nTRANSFER-SAFE ANCHORS -> clients: {survivors}")
    print(f"thresholds   : {thresholds}")
    print(f"\nwrote {out}")
    if worked_example:
        print("\n----- CoT worked-examples sent to clients -----")
        print(worked_example)


if __name__ == "__main__":
    main()
