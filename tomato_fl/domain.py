"""Data-agnostic interface — the generalization contribution.

The round loop talks only to a `DataDomain`; tomato specifics live in
`TomatoSpectraDomain`. A new dataset = a new DataDomain (load + feature
engineering + render + names), with the loop unchanged.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from tomato_fl import data_spectra, features


class DataDomain:
    """Protocol (duck-typed). Implement these for any feature-serializable dataset."""
    name: str = "abstract"

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """-> (X, y, groups, meta). groups = the federated client key per sample."""
        raise NotImplementedError

    def compute_features(self, X: np.ndarray, meta: dict) -> Tuple[np.ndarray, List[str]]:
        raise NotImplementedError

    def feature_subset(self) -> List[str]:
        raise NotImplementedError

    def class_names(self) -> Dict[int, str]:
        return {0: "healthy", 1: "diseased"}


class TomatoSpectraDomain(DataDomain):
    name = "tomato"

    def __init__(self, clip_saturation: bool = True):
        self.ds = data_spectra.load_dataset(clip_saturation=clip_saturation)

    def load(self):
        ds = self.ds
        return ds.X, ds.y, ds.trays, {"wavelengths": ds.wavelengths}

    def compute_features(self, X, meta):
        return features.compute_feature_matrix(X, meta["wavelengths"])

    def feature_subset(self):
        return list(features.CORE_FEATURES)

    def class_names(self):
        return {0: "healthy", 1: "diseased"}
