"""Federated black-box discrete rule-prompt learning for tomato VIS/NIR
spectroscopy disease classification.

Phase 0 (this milestone, zero API spend): a leakage-safe data foundation,
literature-grounded feature engineering, and locked non-LLM baselines that the
LLM/rule system must justify itself against.

Reuses the prior project's UF NaviGator black-box LLM client and FedDTPT
server aggregation (see C:/Users/ziyou.tian/Desktop/LLM-Federated-Learning).
"""

__all__ = ["data_spectra", "features"]
