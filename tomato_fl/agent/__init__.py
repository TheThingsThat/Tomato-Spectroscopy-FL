"""Native, task-agnostic spectral agent (contracts, task adapter, codegen).

Built natively in `tomato_fl` rather than extending the unlicensed LUMIR clone. Going
native also deletes four structural defects the clone carries by construction: the
(n_classes, n_per_class, n_bands) cube (which forces balanced classes and makes the
clone discard real rows), the `list(features.values())[0]` one-feature-bank cap, the
total absence of a federated-groups path, and a grid guard that fails OPEN.

See paper/RESEARCH_PLAN.md and the plan file for the phased design.
"""
