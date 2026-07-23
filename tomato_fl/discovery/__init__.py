"""Feature-discovery subsystem: the novelty-verification harness + evolutionary generator.

Layered so Phase A (the novelty gate) stands alone, 0-API, before any generator/federation:

    catalogue    -- the canonical known-index catalogue + chromophore-band grounding table
    canonicalize -- expression -> canonical form + the data-driven rediscovery screen (G2)
    stats        -- within-client permutation null + Benjamini-Hochberg FDR + nested CV (G3)
    gate         -- the 5-stage novelty-verification gate orchestrator
    program      -- parseable index/expression templates the generator mutates
    mock_operator-- deterministic CODE-emitting mock (never the label mock; guardrail G1)
    evolve       -- the LLM-as-mutation-operator evolutionary loop
    federated    -- the federated feature-discovery protocol (wire contract G5)

See the approved plan and `docs/11_PIVOT_HYBRID_PIPELINE.md`.
"""
