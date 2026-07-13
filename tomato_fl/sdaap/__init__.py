"""SDAAP central-server bootstrap.

A one-time initialization layer that turns a natural-language diagnosis need into a
literature-grounded, transfer-gated feature basis + per-index chain-of-thought
worked-examples for the federated clients.

Pipeline (see bootstrap.run_rag / round_loop):
  NL need
    -> LLM1 entity extraction        (rag.extract_entities, BlackBoxLLM/NaviGator)
    -> TF-IDF retrieval over labels   (retrieval.TfidfRetriever, reproduces SDAAP)
    -> LLM2 synthesis                 (rag.synthesize, structured index recommendation)
    -> index bridge                   (index_bridge: map to our features / compute new)
    -> transfer-safety gate           (bootstrap.gate_and_template, anchors.consistent_features)
    -> per-index CoT worked-examples  (bootstrap.build_worked_example)

We reproduce SDAAP's METHOD (arXiv 2408.11557) with our black-box NaviGator models in
the LLM seats — their fine-tuned LoRA weights are unreleased and fine-tuning conflicts
with our inference-only design. The retrieval and the SDAAP label database are their own.
"""
