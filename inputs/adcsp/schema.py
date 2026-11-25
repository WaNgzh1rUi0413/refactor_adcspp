"""Model contracts for online AdCSPP inference and training."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass(frozen=True)
class UserProfile:
    user_id: str
    features: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExposureContext:
    impression_id: str
    event_timestamp: int
    slot_id: str
    features: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UserState:
    user_id: str
    static_features: Dict[str, Any]
    static_embedding: np.ndarray
    latent_state: np.ndarray
    last_update_timestamp: int
    dynamic_features: Dict[str, Any] = field(default_factory=dict)
    sequence_features: Dict[str, list] = field(default_factory=dict)
    initial_sequence_features: Dict[str, list] = field(default_factory=dict)
    sequence_value_sources: Dict[str, list] = field(default_factory=dict)

    def clone(self) -> "UserState":
        static = self.static_features
        if isinstance(static, dict):
            static_copy = dict(static)
            if isinstance(static_copy.get("features"), dict):
                static_copy["features"] = dict(static_copy["features"])
        else:
            static_copy = copy.deepcopy(static)
        return UserState(
            user_id=self.user_id,
            static_features=static_copy,
            static_embedding=self.static_embedding.copy(),
            latent_state=self.latent_state.copy(),
            last_update_timestamp=self.last_update_timestamp,
            dynamic_features=dict(self.dynamic_features),
            sequence_features={key: list(value) for key, value in self.sequence_features.items()},
            initial_sequence_features=self.initial_sequence_features,
            sequence_value_sources={key: list(value) for key, value in self.sequence_value_sources.items()},
        )

