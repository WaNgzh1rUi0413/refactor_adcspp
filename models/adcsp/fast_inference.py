"""Compiled pure-NumPy inference engine for AdCSPPModel.

Extracts trained TensorFlow/Keras weights once into contiguous float32 NumPy
arrays so high-volume generation (10^6+ exposures) avoids TensorFlow eager
per-op dispatch overhead and can run across CPU worker processes without
allocating GPU memory in child workers.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from inputs.adcsp.schema import ExposureContext, UserProfile, UserState
from .runtime_utils import CONTEXT_TEMPORAL_DIM, extract_temporal_features_scalar
from .runtime_utils import hash_feature_value as _hash_index_fast
from .runtime_utils import safe_event_timestamp as _safe_event_timestamp
from .state_updater import DynamicStateUpdater


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def _softplus(x: np.ndarray | float) -> np.ndarray | float:
    return np.logaddexp(np.float32(0.0), np.asarray(x, dtype=np.float32))


def _dense(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return x @ weight + bias


def _extract_dense(layer) -> tuple[np.ndarray, np.ndarray]:
    w, b = layer.get_weights()
    return np.ascontiguousarray(w, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)


def _extract_projection(seq_layer) -> dict[str, Any]:
    # Projection is Sequential([Dense, LayerNormalization, Activation("tanh")]).
    dense_w, dense_b = _extract_dense(seq_layer.layers[0])
    ln = seq_layer.layers[1]
    ln_weights = ln.get_weights()
    gamma = np.ascontiguousarray(ln_weights[0], dtype=np.float32)
    beta = np.ascontiguousarray(ln_weights[1], dtype=np.float32)
    return {
        "w": dense_w,
        "b": dense_b,
        "gamma": gamma,
        "beta": beta,
        "eps": float(getattr(ln, "epsilon", 1e-3)),
    }


def _apply_projection(vector: np.ndarray, proj: Mapping[str, Any]) -> np.ndarray:
    hidden = _dense(vector, proj["w"], proj["b"])
    normed = _layer_norm(hidden, proj["gamma"], proj["beta"], proj["eps"])
    return np.tanh(normed).astype(np.float32, copy=False)


def _extract_two_layer_mlp(seq_layer) -> dict[str, np.ndarray]:
    w1, b1 = _extract_dense(seq_layer.layers[0])
    w2, b2 = _extract_dense(seq_layer.layers[1])
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def _apply_two_layer_mlp(x: np.ndarray, mlp: Mapping[str, np.ndarray]) -> np.ndarray:
    h = np.tanh(_dense(x, mlp["w1"], mlp["b1"]))
    return _dense(h, mlp["w2"], mlp["b2"]).astype(np.float32, copy=False)


def _scalar_float(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (list, tuple)):
        value = value[0] if value else 0.0
    if value is None:
        return 0.0
    return float(value)


def _extract_embedding(layer) -> np.ndarray:
    weights = layer.get_weights()
    if not weights:
        layer.build((None,))
        weights = layer.get_weights()
    return np.ascontiguousarray(weights[0], dtype=np.float32)


def export_compiled_weights(model) -> dict[str, Any]:
    """Extract all trained AdCSPPModel layer parameters into a picklable dict."""
    static_enc = model.static_encoder
    context_enc = model.context_encoder
    seq_enc = model.sequence_encoder

    static_embeddings = {
        field: _extract_embedding(getattr(static_enc, f"embedding_{field}"))
        for field in static_enc.fields
    }
    interest_emb = _extract_embedding(static_enc.interest_embedding)

    context_embeddings = {
        field: _extract_embedding(getattr(context_enc, f"embedding_{field}"))
        for field in context_enc.fields
    }
    seq_embeddings = {
        name: _extract_embedding(getattr(seq_enc, f"embedding_{name}"))
        for name in seq_enc.sequence_names
    }

    backbone_w, backbone_b = _extract_dense(model.backbone.fusion.layers[0])
    decay_rate = float(np.asarray(model.backbone.decay_rate.numpy(), dtype=np.float32))

    payload: dict[str, Any] = {
        "latent_dim": int(model.latent_dim),
        "policy_dim": int(model.policy_dim),
        "static": {
            "hash_buckets": int(static_enc.hash_buckets),
            "fields": list(static_enc.fields),
            "numeric_fields": list(static_enc.numeric_fields),
            "embeddings": static_embeddings,
            "interest_embedding": interest_emb,
            "projection": _extract_projection(static_enc.projection),
        },
        "context": {
            "hash_buckets": int(context_enc.hash_buckets),
            "fields": list(context_enc.fields),
            "numeric_fields": list(context_enc.numeric_fields),
            "temporal_dim": int(getattr(context_enc, "temporal_dim", CONTEXT_TEMPORAL_DIM)),
            "embeddings": context_embeddings,
            "projection": _extract_projection(context_enc.projection),
        },
        "sequence": {
            "num_embeddings": int(seq_enc.num_embeddings),
            "sequence_names": list(seq_enc.sequence_names),
            "embeddings": seq_embeddings,
            "projection": _extract_projection(seq_enc.projection),
        },
        "backbone": {
            "decay_rate": decay_rate,
            "w": backbone_w,
            "b": backbone_b,
        },
        "click_head": {
            **_extract_two_layer_mlp(model.click_head.network),
            "time_scale_seconds": float(model.click_head.time_scale_seconds),
        },
        "conversion_head": {
            **_extract_two_layer_mlp(model.conversion_head.network),
            "time_scale_seconds": float(model.conversion_head.time_scale_seconds),
        },
        "state_transition": _extract_two_layer_mlp(model.state_transition.network),
    }

    if model.opportunity_head.built:
        payload["opportunity_head"] = _extract_two_layer_mlp(model.opportunity_head.network)
    else:
        payload["opportunity_head"] = None

    if model.ad_selection_head.built:
        payload["ad_selection_head"] = _extract_two_layer_mlp(model.ad_selection_head.network)
    else:
        payload["ad_selection_head"] = None

    return payload


class FastAdCSPPModel:
    """Drop-in pure-NumPy inference adapter for ``AdCSPPModel``.

    Provides the same inference and event-transition contract consumed by
    ``UnifiedEventEngine``, ``HierarchicalEventGenerator``,
    ``AdCSPPPathGenerator``, and ``JointTrafficGenerator``, while caching
    immutable per-user static embeddings and per-impression context embeddings.
    """

    def __init__(
        self,
        weights: Mapping[str, Any],
        max_sequence_length: int = 20,
        *,
        click_hazard_scale: float = 1.0,
        conversion_hazard_scale: float = 1.0,
    ):
        self.weights = weights
        self.latent_dim = int(weights["latent_dim"])
        self.policy_dim = int(weights["policy_dim"])
        self.click_hazard_scale = max(1e-6, float(click_hazard_scale))
        self.conversion_hazard_scale = max(1e-6, float(conversion_hazard_scale))
        self.state_updater = DynamicStateUpdater(max_sequence_length=max_sequence_length)
        self._static_cache: dict[str, np.ndarray] = {}
        self._context_cache: dict[str, np.ndarray] = {}
        self._context_cache_limit = 8192

    @classmethod
    def from_keras_model(cls, model, max_sequence_length: int = 20) -> "FastAdCSPPModel":
        return cls(export_compiled_weights(model), max_sequence_length=max_sequence_length)

    def clear_caches(self) -> None:
        self._static_cache.clear()
        self._context_cache.clear()

    def encode_static(self, profile: UserProfile | Mapping[str, Any], user_id: Optional[str] = None) -> np.ndarray:
        cache_key = user_id
        if cache_key is not None and cache_key in self._static_cache:
            return self._static_cache[cache_key]

        cfg = self.weights["static"]
        values = profile.to_dict() if isinstance(profile, UserProfile) else dict(profile)
        inner = values.get("features")
        if isinstance(inner, Mapping):
            merged = {**inner, **values}
        else:
            merged = values

        hash_buckets = cfg["hash_buckets"]
        embeddings = cfg["embeddings"]
        parts: list[np.ndarray] = []
        for field in cfg["fields"]:
            idx = _hash_index_fast(field, merged.get(field, "unknown"), hash_buckets)
            parts.append(embeddings[field][idx])

        interest_table = cfg["interest_embedding"]
        interests = merged.get("unifiled_tag_level3", ()) or ()
        interests = interests if isinstance(interests, (list, tuple)) else [interests]
        if interests and interests != [None]:
            indices = [_hash_index_fast("unifiled_tag_level3", item, hash_buckets) for item in interests]
            interest = interest_table[indices].mean(axis=0, dtype=np.float32)
        else:
            interest = np.zeros((interest_table.shape[1],), dtype=np.float32)
        parts.append(interest)

        numeric_fields = cfg["numeric_fields"]
        if numeric_fields:
            numeric = np.asarray([_scalar_float(merged.get(field, 0.0)) for field in numeric_fields], dtype=np.float32)
            parts.append(numeric)

        vector = np.concatenate(parts, axis=0)
        result = _apply_projection(vector, cfg["projection"])
        if cache_key is not None:
            if len(self._static_cache) >= self._context_cache_limit:
                self._static_cache.clear()
            self._static_cache[cache_key] = result
        return result

    def encode_context(self, context: ExposureContext | Mapping[str, Any]) -> np.ndarray:
        cache_key = (
            (context.impression_id, int(context.event_timestamp))
            if isinstance(context, ExposureContext)
            else None
        )
        if cache_key is not None and cache_key in self._context_cache:
            return self._context_cache[cache_key]

        cfg = self.weights["context"]
        values = context.to_dict() if isinstance(context, ExposureContext) else dict(context)
        inner = values.get("features")
        if isinstance(inner, Mapping):
            merged = {**inner, **values}
        else:
            merged = values

        hash_buckets = cfg["hash_buckets"]
        embeddings = cfg["embeddings"]
        parts: list[np.ndarray] = []
        for field in cfg["fields"]:
            idx = _hash_index_fast(field, merged.get(field, "unknown"), hash_buckets)
            parts.append(embeddings[field][idx])

        numeric_fields = cfg["numeric_fields"]
        numeric_values = [_scalar_float(merged.get(field, 0.0)) for field in numeric_fields]
        ts_val = _safe_event_timestamp(merged.get("event_timestamp", merged.get("logid", 0)))
        if int(cfg.get("temporal_dim", 1)) == CONTEXT_TEMPORAL_DIM:
            numeric_values.extend(extract_temporal_features_scalar(ts_val))
        else:
            ts = np.float32(ts_val)
            numeric_values.append(float((ts % np.float32(86400.0)) / np.float32(86400.0)))
        parts.append(np.asarray(numeric_values, dtype=np.float32))

        vector = np.concatenate(parts, axis=0)
        result = _apply_projection(vector, cfg["projection"])
        if cache_key is not None:
            if len(self._context_cache) >= self._context_cache_limit:
                self._context_cache.clear()
            self._context_cache[cache_key] = result
        return result

    def encode_sequence(self, sequence_features: Mapping[str, Sequence[object]] | None) -> np.ndarray:
        cfg = self.weights["sequence"]
        values = sequence_features or {}
        num_embeddings = cfg["num_embeddings"]
        embeddings = cfg["embeddings"]
        parts: list[np.ndarray] = []
        for name in cfg["sequence_names"]:
            items = values.get(name)
            table = embeddings[name]
            if items:
                indices = [_hash_index_fast("sequence", item, num_embeddings) for item in items]
                parts.append(table[indices].mean(axis=0, dtype=np.float32))
            else:
                parts.append(np.zeros((table.shape[1],), dtype=np.float32))
        vector = np.concatenate(parts, axis=0)
        return _apply_projection(vector, cfg["projection"])

    def _backbone(
        self,
        latent_state: np.ndarray,
        static_embedding: np.ndarray,
        combined_context: np.ndarray,
        delta_seconds: float = 0.0,
    ) -> np.ndarray:
        bb = self.weights["backbone"]
        decay = np.float32(np.exp(-max(bb["decay_rate"], 1e-6) * float(max(delta_seconds, 0.0))))
        latent = np.asarray(latent_state, dtype=np.float32) * decay
        vector = np.concatenate([latent, static_embedding, combined_context], axis=-1)
        return np.tanh(_dense(vector, bb["w"], bb["b"])).astype(np.float32, copy=False)

    def _hazard_probability(
        self,
        head_cfg: Mapping[str, Any],
        state_embedding: np.ndarray,
        context_embedding: np.ndarray,
        window_seconds: int,
        event_embedding: Optional[Sequence[float]] = None,
        hazard_scale: float = 1.0,
    ) -> float:
        parts = [state_embedding, context_embedding]
        if event_embedding is not None:
            parts.append(np.asarray(event_embedding, dtype=np.float32).reshape(-1))
        vector = np.concatenate(parts, axis=-1)
        logit = _apply_two_layer_mlp(vector, head_cfg)[0]
        rate = float(_softplus(logit)) * float(hazard_scale)
        return float(1.0 - np.exp(-rate * float(window_seconds) / head_cfg["time_scale_seconds"]))

    def _encoded_inputs(self, state: UserState, context: ExposureContext) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        static_emb = self.encode_static(state.static_features, user_id=state.user_id)
        context_emb = self.encode_context(context)
        history_emb = self.encode_sequence(state.sequence_features)
        return static_emb, context_emb, history_emb

    def click_probability(self, state: UserState, context: ExposureContext, window_seconds: int) -> float:
        static_emb, context_emb, history_emb = self._encoded_inputs(state, context)
        state_emb = self._backbone(state.latent_state, static_emb, context_emb + history_emb, 0.0)
        return self._hazard_probability(
            self.weights["click_head"],
            state_emb,
            context_emb,
            window_seconds,
            hazard_scale=self.click_hazard_scale,
        )

    def conversion_probability(
        self,
        state: UserState,
        context: ExposureContext,
        window_seconds: int,
        click_outcome: int = 0,
    ) -> float:
        static_emb, context_emb, history_emb = self._encoded_inputs(state, context)
        state_emb = self._backbone(state.latent_state, static_emb, context_emb + history_emb, 0.0)
        return self._hazard_probability(
            self.weights["conversion_head"],
            state_emb,
            context_emb,
            window_seconds,
            event_embedding=[float(click_outcome)],
            hazard_scale=self.conversion_hazard_scale,
        )

    def predict_click_and_conversion(
        self,
        state: UserState,
        context: ExposureContext,
        click_window_seconds: int,
        conversion_window_seconds: int,
    ) -> tuple[float, float, float]:
        """Single-pass computation returning (p_click, p_conv_if_no_click, p_conv_if_click)."""
        static_emb, context_emb, history_emb = self._encoded_inputs(state, context)
        delta_seconds = 0.0
        if state.last_update_timestamp > 0:
            delta_seconds = float(max(0, int(context.event_timestamp) - int(state.last_update_timestamp)))
        state_emb = self._backbone(state.latent_state, static_emb, context_emb + history_emb, delta_seconds)
        p_click = self._hazard_probability(
            self.weights["click_head"],
            state_emb,
            context_emb,
            click_window_seconds,
            hazard_scale=self.click_hazard_scale,
        )
        p_conv_0 = self._hazard_probability(
            self.weights["conversion_head"],
            state_emb,
            context_emb,
            conversion_window_seconds,
            [0.0],
            hazard_scale=self.conversion_hazard_scale,
        )
        p_conv_1 = self._hazard_probability(
            self.weights["conversion_head"],
            state_emb,
            context_emb,
            conversion_window_seconds,
            [1.0],
            hazard_scale=self.conversion_hazard_scale,
        )
        return p_click, p_conv_0, p_conv_1

    def differentiable_probabilities(
        self,
        state: UserState,
        context: ExposureContext,
        click_window_seconds: int,
        conversion_window_seconds: int,
        latent_state=None,
        click_outcome=None,
    ):
        static_emb, context_emb, history_emb = self._encoded_inputs(state, context)
        latent = state.latent_state if latent_state is None else np.asarray(latent_state, dtype=np.float32)
        delta_seconds = 0.0
        if state.last_update_timestamp > 0:
            delta_seconds = float(max(0, int(context.event_timestamp) - int(state.last_update_timestamp)))
        state_emb = self._backbone(latent, static_emb, context_emb + history_emb, delta_seconds)
        p_click = self._hazard_probability(
            self.weights["click_head"], state_emb, context_emb, click_window_seconds
        )
        click_cond = 0.0 if click_outcome is None else float(click_outcome)
        p_conv = self._hazard_probability(
            self.weights["conversion_head"], state_emb, context_emb, conversion_window_seconds, [click_cond]
        )
        return np.float32(p_click), np.float32(p_conv)

    def _policy_embedding(self, policy_embedding=None) -> np.ndarray:
        if policy_embedding is None:
            return np.zeros((self.policy_dim,), dtype=np.float32)
        policy = np.asarray(policy_embedding, dtype=np.float32).reshape(-1)
        if policy.shape[0] < self.policy_dim:
            policy = np.pad(policy, (0, self.policy_dim - policy.shape[0]))
        return policy[: self.policy_dim]

    def exposure_opportunity_rate(self, state: UserState, context: ExposureContext, policy_embedding=None) -> float:
        opp_cfg = self.weights.get("opportunity_head")
        if opp_cfg is None:
            raise ValueError("FastAdCSPPModel opportunity_head weights are not initialized")
        static_emb, context_emb, history_emb = self._encoded_inputs(state, context)
        state_emb = self._backbone(state.latent_state, static_emb, context_emb + history_emb, 0.0)
        policy = self._policy_embedding(policy_embedding)
        features = np.concatenate([state_emb, context_emb, policy], axis=-1)
        logit = _apply_two_layer_mlp(features, opp_cfg)[0]
        return float(_softplus(logit)) + 1e-6

    def select_candidate(self, state: UserState, candidates, policy_embedding=None, valid_mask=None):
        sel_cfg = self.weights.get("ad_selection_head")
        if sel_cfg is None:
            raise ValueError("FastAdCSPPModel ad_selection_head weights are not initialized")
        candidates = list(candidates)
        if not candidates:
            raise ValueError("candidate pool must not be empty")
        static_emb = self.encode_static(state.static_features, user_id=state.user_id)
        history_emb = self.encode_sequence(state.sequence_features)
        context_embs = np.stack([self.encode_context(candidate) for candidate in candidates], axis=0)
        state_emb = self._backbone(state.latent_state, static_emb, context_embs[0] + history_emb, 0.0)
        policy = self._policy_embedding(policy_embedding)

        num = len(candidates)
        state_mat = np.broadcast_to(state_emb, (num, state_emb.shape[0]))
        policy_mat = np.broadcast_to(policy, (num, policy.shape[0]))
        features = np.concatenate([state_mat, context_embs, policy_mat], axis=-1)
        logits = _apply_two_layer_mlp(features, sel_cfg).reshape(-1)
        if valid_mask is not None:
            mask = np.asarray(valid_mask, dtype=bool)
            logits = np.where(mask, logits, np.float32(-1e9))
        shifted = logits - np.max(logits)
        exp_logits = np.exp(shifted)
        probabilities = (exp_logits / np.sum(exp_logits)).astype(np.float32)
        selected_index = int(np.argmax(probabilities))
        return selected_index, logits, probabilities

    def transition_event(
        self,
        state: UserState,
        context: ExposureContext,
        event_type: str,
        timestamp: Optional[int] = None,
    ) -> UserState:
        event_type = str(event_type).upper()
        if event_type not in {"EXPOSURE", "CLICK", "CONVERSION", "CONVERSION_EXPIRED", "NO_CLICK_EXPIRED"}:
            raise ValueError(f"Unsupported event type: {event_type}")
        is_click = np.float32(1.0 if event_type == "CLICK" else 0.0)
        is_conversion = np.float32(1.0 if event_type == "CONVERSION" else 0.0)

        static_emb, context_emb, history_emb = self._encoded_inputs(state, context)
        latent = np.asarray(state.latent_state, dtype=np.float32)
        event_vec = np.array([is_click, is_conversion], dtype=np.float32)
        vector = np.concatenate([latent, static_emb, context_emb, history_emb, event_vec], axis=-1)
        next_latent = _apply_two_layer_mlp(vector, self.weights["state_transition"])

        next_state = state.clone()
        next_state.latent_state = np.asarray(next_latent, dtype=np.float32)
        event_timestamp = int(timestamp if timestamp is not None else context.event_timestamp)
        next_state.last_update_timestamp = event_timestamp
        if event_type == "EXPOSURE":
            self.state_updater.apply_exposure(next_state, context)
        elif event_type == "CLICK":
            self.state_updater.apply_click(next_state, context)
        elif event_type == "CONVERSION":
            self.state_updater.apply_conversion(next_state, context)
        elif event_type == "NO_CLICK_EXPIRED":
            self.state_updater.apply_no_click(next_state, context)
        return next_state
