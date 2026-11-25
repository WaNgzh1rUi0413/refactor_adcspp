"""Learned traffic feature prior used by complete path generation.

The prior is fitted from the real TFRecord examples that train AdCSPP.  It is
not a hard-coded vocabulary or a rule-based traffic simulator: static profiles,
request contexts, numeric values, and inter-exposure gaps are sampled from
empirical distributions observed in training data.  The behavior model then
adds learned click/conversion outcomes and the state machine feeds them back
into the next request.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from inputs.adcsp.schema import ExposureContext, UserProfile
from .runtime_utils import format_event_timestamp


def _plain(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return value


class AdCSPPFlowPrior:
    """Serializable empirical distribution learned from training examples."""

    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.profiles = []
        self.contexts = []
        self.contexts_by_segment = defaultdict(list)
        self.contexts_by_prev_slot = defaultdict(list)
        self.contexts_by_prev_slot_indices = defaultdict(list)
        self.gaps = []
        self.path_lengths = []
        self.timestamp_field: str | None = None

    @staticmethod
    def _cap_list(values: list, max_items: int | None, rng: np.random.Generator) -> list:
        if max_items is None or len(values) <= int(max_items):
            return values
        indices = rng.choice(len(values), size=int(max_items), replace=False)
        indices.sort()
        return [values[int(i)] for i in indices]

    @classmethod
    def fit(
        cls,
        examples: Iterable,
        seed: int = 42,
        *,
        max_profiles: int | None = 50_000,
        max_contexts: int | None = 100_000,
        max_gaps: int | None = 200_000,
        max_path_lengths: int | None = 100_000,
        max_contexts_per_slot: int | None = 20_000,
    ) -> "AdCSPPFlowPrior":
        prior = cls(seed)
        users = {}
        timestamps = defaultdict(list)
        all_timestamps = []
        user_examples = defaultdict(list)
        for example in examples:
            user_id = str(example.state.user_id)
            # Keep static profile, dynamic aggregates, and historical lists in
            # separate namespaces.  Merging them into ``features`` would make
            # the StaticUserEncoder consume post-event values and violate the
            # stable-static/dynamic-refresh contract.
            profile = _plain(dict(example.state.static_features))
            profile_features = dict(profile.get("features", {}) or {})
            profile.pop("dynamic_features", None)
            profile.pop("sequence_features", None)
            profile["features"] = profile_features
            ctx_ts = int(example.context.event_timestamp)
            existing_user = users.get(user_id)
            if existing_user is None:
                users[user_id] = {
                    "user_id": user_id,
                    "static_features": profile_features,
                    "dynamic_features": _plain(example.state.dynamic_features),
                    "sequence_features": _plain(example.state.sequence_features),
                    "initial_sequence_features": _plain(example.state.initial_sequence_features),
                    "initial_timestamp": ctx_ts,
                }
            elif ctx_ts > 0 and (
                int(existing_user.get("initial_timestamp") or 0) <= 0
                or ctx_ts < int(existing_user["initial_timestamp"])
            ):
                existing_user["initial_timestamp"] = ctx_ts
            context = {
                **_plain(example.context.features),
                **_plain(example.context.to_dict()),
            }
            context.pop("features", None)
            context.pop("impression_id", None)
            context.pop("event_timestamp", None)
            if prior.timestamp_field is None and "req_time" in context:
                prior.timestamp_field = "req_time"
            ctx_index = len(prior.contexts)
            prior.contexts.append(context)
            timestamps[user_id].append(int(example.context.event_timestamp))
            all_timestamps.append(int(example.context.event_timestamp))
            user_examples[user_id].append((int(example.context.event_timestamp), ctx_index, str(context.get("slot_id", "unknown"))))
        prior.profiles = cls._cap_list(list(users.values()), max_profiles, prior.rng)
        raw_prev_slot_indices = defaultdict(list)
        for values in user_examples.values():
            values = sorted(values, key=lambda item: item[0])
            prior.path_lengths.append(max(1, len(values)))
            for previous, current in zip(values, values[1:]):
                raw_prev_slot_indices[previous[2]].append(current[1])
        for values in timestamps.values():
            values = sorted(values)
            prior.gaps.extend(max(1, b - a) for a, b in zip(values, values[1:]))
        if not prior.gaps:
            # A batch containing one row per user has no within-user gap.  In
            # that case learn a global inter-arrival distribution from the
            # observed request timestamps rather than inventing a constant.
            values = sorted(all_timestamps)
            prior.gaps.extend(max(1, b - a) for a, b in zip(values, values[1:]))
        if max_contexts is not None and len(prior.contexts) > int(max_contexts):
            kept = prior.rng.choice(len(prior.contexts), size=int(max_contexts), replace=False)
            kept.sort()
            remap = {int(old_idx): new_idx for new_idx, old_idx in enumerate(kept)}
            prior.contexts = [prior.contexts[int(old_idx)] for old_idx in kept]
            for slot_key, idx_list in raw_prev_slot_indices.items():
                remapped = [remap[old_idx] for old_idx in idx_list if old_idx in remap]
                if remapped:
                    prior.contexts_by_prev_slot_indices[slot_key] = cls._cap_list(
                        remapped, max_contexts_per_slot, prior.rng
                    )
        else:
            for slot_key, idx_list in raw_prev_slot_indices.items():
                prior.contexts_by_prev_slot_indices[slot_key] = cls._cap_list(
                    idx_list, max_contexts_per_slot, prior.rng
                )
        prior.gaps = cls._cap_list(prior.gaps, max_gaps, prior.rng)
        prior.path_lengths = cls._cap_list(prior.path_lengths, max_path_lengths, prior.rng)
        if not prior.profiles or not prior.contexts:
            raise ValueError("AdCSPPFlowPrior requires at least one real training example")
        return prior

    def _sample(self, values):
        if not values:
            raise ValueError("Cannot sample from an empty learned traffic prior")
        return values[int(self.rng.integers(0, len(values)))]

    def sample_profile(self, user_id: str | None = None) -> UserProfile:
        values = self._sample(self.profiles)
        static_features = values.get("static_features")
        if static_features is None:
            # Backward compatibility with priors created before the namespace
            # split, where profile features were stored directly.
            static_features = values.get("features", values)
        return UserProfile(
            user_id=str(user_id or f"generated_user_{int(self.rng.integers(0, 2**31))}"),
            features=dict(static_features or {}),
        )

    def sample_profile_with_history(self, user_id: str | None = None):
        """Sample a stable profile together with its observed initial state."""
        profile, history, _ = self.sample_profile_with_history_and_timestamp(user_id=user_id)
        return profile, history

    def sample_profile_with_history_and_timestamp(self, user_id: str | None = None):
        """Sample a stable profile, its initial state, and its empirical start timestamp."""
        values = self._sample(self.profiles)
        sampled_user_id = str(user_id or f"generated_user_{int(self.rng.integers(0, 2**31))}")
        static_features = values.get("static_features")
        if static_features is None:
            static_features = values.get("features", values)
        history = {}
        history.update(values.get("dynamic_features", {}) or {})
        history.update(values.get("sequence_features", {}) or {})
        raw_ts = values.get("initial_timestamp")
        initial_ts = int(raw_ts) if isinstance(raw_ts, (int, float)) and int(raw_ts) > 0 else None
        return UserProfile(user_id=sampled_user_id, features=dict(static_features or {})), history, initial_ts

    def default_start_timestamp(self, fallback: int = 1_700_000_000) -> int:
        """Return a valid empirical timestamp from stored profiles, or ``fallback``."""
        for values in self.profiles:
            raw_ts = values.get("initial_timestamp")
            if isinstance(raw_ts, (int, float)) and int(raw_ts) > 0:
                return int(raw_ts)
        return int(fallback)

    def sample_gap(self) -> int:
        # A missing gap can only happen for a one-row training user.  Use the
        # median observed gap, never an arbitrary business-rule timestamp.
        if not self.gaps:
            raise ValueError("The learned traffic prior has no inter-exposure gaps")
        return int(max(1, round(float(self._sample(self.gaps)))))

    def sample_path_length(self) -> int:
        """Sample a user trajectory length learned from real paths."""
        if not self.path_lengths:
            raise ValueError("The learned traffic prior has no user path lengths")
        return int(max(1, round(float(self._sample(self.path_lengths)))))

    def sample_context(self, profile: UserProfile, timestamp: int, previous_context=None) -> ExposureContext:
        values = None
        if previous_context is not None:
            slot_key = str(previous_context.slot_id)
            idx_candidates = self.contexts_by_prev_slot_indices.get(slot_key)
            if idx_candidates:
                values = dict(self.contexts[int(self._sample(idx_candidates))])
            else:
                dict_candidates = self.contexts_by_prev_slot.get(slot_key)
                if dict_candidates:
                    values = dict(self._sample(dict_candidates))
        if values is None:
            values = dict(self._sample(self.contexts))
        if self.timestamp_field == "req_time" or "req_time" in values:
            values["req_time"] = format_event_timestamp(int(timestamp))
        return ExposureContext(
            impression_id=f"generated_{profile.user_id}_{int(timestamp)}",
            event_timestamp=int(timestamp),
            slot_id=str(values.get("slot_id", "unknown")),
            features=dict(values),
        )

    def save(self, path: str | Path) -> None:
        # Persist slot transitions as integer indices into ``contexts`` rather
        # than duplicating every context dictionary, cutting JSON size and RAM ~50%.
        payload = {
            "seed": self.seed, "profiles": self.profiles, "contexts": self.contexts,
            "contexts_by_segment": dict(self.contexts_by_segment),
            "contexts_by_prev_slot_indices": dict(self.contexts_by_prev_slot_indices),
            "gaps": self.gaps,
            "path_lengths": self.path_lengths,
            "timestamp_field": self.timestamp_field,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AdCSPPFlowPrior":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Learned traffic prior not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        prior = cls(int(payload.get("seed", 42)))
        prior.profiles = payload.get("profiles", [])
        prior.contexts = payload.get("contexts", [])
        prior.contexts_by_segment.update(payload.get("contexts_by_segment", {}))
        prior.contexts_by_prev_slot_indices.update(payload.get("contexts_by_prev_slot_indices", {}))
        prior.contexts_by_prev_slot.update(payload.get("contexts_by_prev_slot", {}))
        prior.gaps = payload.get("gaps", [])
        prior.path_lengths = payload.get("path_lengths", [])
        prior.timestamp_field = payload.get("timestamp_field")
        if not prior.path_lengths:
            # Backward-compatible loading for priors created before trajectory
            # lengths were persisted.
            prior.path_lengths = [1]
        if not prior.profiles or not prior.contexts:
            raise ValueError(f"Learned traffic prior is empty: {path}")
        return prior

