"""GPU-accelerated batched @tf.function trainers for AdCSPPModel.

Replaces sample-by-sample Python eager loops with length-bucketed user batches
and a single statically-signed ``@tf.function`` graph so GPU compute and VRAM
are utilized efficiently while updating the exact same ``AdCSPPModel`` layers
and weights.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np
import tensorflow as tf

from .fast_inference import _hash_index_fast, _scalar_float
from .runtime_utils import safe_event_timestamp


def _extract_profile_dict(static_features: Mapping[str, Any]) -> dict[str, Any]:
    inner = static_features.get("features")
    if isinstance(inner, Mapping):
        return {**inner, **static_features}
    return dict(static_features)


def _extract_context_dict(context) -> dict[str, Any]:
    values = context.to_dict() if hasattr(context, "to_dict") else dict(context)
    inner = values.get("features")
    if isinstance(inner, Mapping):
        return {**inner, **values}
    return values


def _pack_example_features(model, example, max_seq_len: int) -> tuple:
    """Hash and extract numeric arrays for one AdCSPPExample in pure Python/NumPy."""
    static_enc = model.static_encoder
    ctx_enc = model.context_encoder
    seq_enc = model.sequence_encoder

    profile = _extract_profile_dict(example.state.static_features)
    s_cat = [
        _hash_index_fast(field, profile.get(field, "unknown"), static_enc.hash_buckets)
        for field in static_enc.fields
    ]
    interests = profile.get("unifiled_tag_level3", ()) or ()
    interests = interests if isinstance(interests, (list, tuple)) else [interests]
    if interests and interests != [None]:
        s_int = [_hash_index_fast("unifiled_tag_level3", item, static_enc.hash_buckets) for item in interests]
    else:
        s_int = []
    s_num = [_scalar_float(profile.get(field, 0.0)) for field in static_enc.numeric_fields]

    ctx = _extract_context_dict(example.context)
    c_cat = [
        _hash_index_fast(field, ctx.get(field, "unknown"), ctx_enc.hash_buckets)
        for field in ctx_enc.fields
    ]
    c_num = [_scalar_float(ctx.get(field, 0.0)) for field in ctx_enc.numeric_fields]
    ts = np.float32(safe_event_timestamp(ctx.get("event_timestamp", ctx.get("logid", 0))))
    c_num.append(float((ts % np.float32(86400.0)) / np.float32(86400.0)))

    seq_vals = example.state.sequence_features or {}
    q_lists = []
    for name in seq_enc.sequence_names:
        items = list(seq_vals.get(name, []))[-max_seq_len:]
        q_lists.append([_hash_index_fast("sequence", item, seq_enc.num_embeddings) for item in items])

    return s_cat, s_int, s_num, c_cat, c_num, q_lists


def build_behavior_batches(
    model,
    grouped: Mapping[str, Sequence],
    *,
    user_batch_size: int = 512,
    max_steps_per_chunk: int = 64,
    max_seq_len: int = 20,
) -> list[dict[str, np.ndarray]]:
    """Pre-hash and pack length-bucketed user trajectories into GPU-ready batches."""
    s_cat_dim = len(model.static_encoder.fields)
    s_num_dim = len(model.static_encoder.numeric_fields)
    c_cat_dim = len(model.context_encoder.fields)
    c_num_dim = len(model.context_encoder.numeric_fields) + 1
    q_dim = len(model.sequence_encoder.sequence_names)
    max_steps_per_chunk = max(1, int(max_steps_per_chunk))
    user_batch_size = max(1, int(user_batch_size))

    # Split very long user trajectories into bounded chunks and bucket by length
    # so padded batches waste almost zero GPU compute.
    trajectories: list[list[tuple]] = []
    for user_examples in grouped.values():
        prev_ts = None
        encoded_steps = []
        for example in user_examples:
            cur_ts = int(example.context.event_timestamp)
            if prev_ts is not None:
                delta = float(max(0, cur_ts - prev_ts))
            elif example.state.last_update_timestamp > 0:
                delta = float(max(0, cur_ts - int(example.state.last_update_timestamp)))
            else:
                delta = 0.0
            prev_ts = cur_ts
            packed = _pack_example_features(model, example, max_seq_len)
            encoded_steps.append((
                packed,
                delta,
                float(example.is_click),
                float(example.is_conversion),
                float(1.0 - getattr(example, "click_censored", 0.0)),
                float(1.0 - getattr(example, "conversion_censored", 0.0)),
            ))
        for start in range(0, len(encoded_steps), max_steps_per_chunk):
            trajectories.append(encoded_steps[start : start + max_steps_per_chunk])

    trajectories.sort(key=len)

    batches: list[dict[str, np.ndarray]] = []
    for start in range(0, len(trajectories), user_batch_size):
        chunk = trajectories[start : start + user_batch_size]
        bsz = len(chunk)
        max_t = max(len(traj) for traj in chunk)
        max_k = max(
            1,
            max((len(step[0][1]) for traj in chunk for step in traj), default=1),
        )
        max_l = max(
            1,
            max((len(seq) for traj in chunk for step in traj for seq in step[0][5]), default=1),
        )

        static_cat = np.zeros((bsz, max_t, s_cat_dim), dtype=np.int32)
        static_int = np.zeros((bsz, max_t, max_k), dtype=np.int32)
        static_int_mask = np.zeros((bsz, max_t, max_k), dtype=np.float32)
        static_num = np.zeros((bsz, max_t, s_num_dim), dtype=np.float32)
        ctx_cat = np.zeros((bsz, max_t, c_cat_dim), dtype=np.int32)
        ctx_num = np.zeros((bsz, max_t, c_num_dim), dtype=np.float32)
        seq_ids = np.zeros((bsz, max_t, q_dim, max_l), dtype=np.int32)
        seq_masks = np.zeros((bsz, max_t, q_dim, max_l), dtype=np.float32)
        deltas = np.zeros((bsz, max_t), dtype=np.float32)
        click_labels = np.zeros((bsz, max_t), dtype=np.float32)
        conv_labels = np.zeros((bsz, max_t), dtype=np.float32)
        valid_mask = np.zeros((bsz, max_t), dtype=np.float32)
        click_obs = np.ones((bsz, max_t), dtype=np.float32)
        conv_obs = np.ones((bsz, max_t), dtype=np.float32)
        valid_count = 0

        for b_idx, traj in enumerate(chunk):
            for t_idx, (packed, delta, y_clk, y_conv, c_obs, v_obs) in enumerate(traj):
                s_cat, s_int, s_num, c_cat, c_num, q_lists = packed
                if s_cat_dim:
                    static_cat[b_idx, t_idx, :] = s_cat
                if s_int:
                    k_len = len(s_int)
                    static_int[b_idx, t_idx, :k_len] = s_int
                    static_int_mask[b_idx, t_idx, :k_len] = 1.0
                if s_num_dim:
                    static_num[b_idx, t_idx, :] = s_num
                if c_cat_dim:
                    ctx_cat[b_idx, t_idx, :] = c_cat
                ctx_num[b_idx, t_idx, :] = c_num
                for q_idx, q_items in enumerate(q_lists):
                    if q_items:
                        l_len = len(q_items)
                        seq_ids[b_idx, t_idx, q_idx, :l_len] = q_items
                        seq_masks[b_idx, t_idx, q_idx, :l_len] = 1.0
                deltas[b_idx, t_idx] = delta
                click_labels[b_idx, t_idx] = y_clk
                conv_labels[b_idx, t_idx] = y_conv
                valid_mask[b_idx, t_idx] = 1.0
                click_obs[b_idx, t_idx] = c_obs
                conv_obs[b_idx, t_idx] = v_obs
                valid_count += 1

        batches.append({
            "static_cat": static_cat,
            "static_int": static_int,
            "static_int_mask": static_int_mask,
            "static_num": static_num,
            "ctx_cat": ctx_cat,
            "ctx_num": ctx_num,
            "seq_ids": seq_ids,
            "seq_masks": seq_masks,
            "deltas": deltas,
            "click_labels": click_labels,
            "conv_labels": conv_labels,
            "valid_mask": valid_mask,
            "click_obs": click_obs,
            "conv_obs": conv_obs,
            "valid_count": valid_count,
        })
    return batches


def _ensure_all_embeddings_built(model) -> None:
    """Ensure lazily-built Keras Embedding layers create variables before tracing."""
    for field in model.static_encoder.fields:
        layer = getattr(model.static_encoder, f"embedding_{field}")
        if not layer.built:
            layer.build((None,))
    if not model.static_encoder.interest_embedding.built:
        model.static_encoder.interest_embedding.build((None,))
    for field in model.context_encoder.fields:
        layer = getattr(model.context_encoder, f"embedding_{field}")
        if not layer.built:
            layer.build((None,))
    for name in model.sequence_encoder.sequence_names:
        layer = getattr(model.sequence_encoder, f"embedding_{name}")
        if not layer.built:
            layer.build((None,))


class BatchedBehaviorTrainer:
    """Single-graph @tf.function GPU trainer for AdCSPP behavior & transition weights."""

    def __init__(self, model, optimizer, loss_fn, click_window_seconds: int, conversion_window_seconds: int):
        _ensure_all_embeddings_built(model)
        if hasattr(optimizer, "build") and not getattr(optimizer, "built", False):
            optimizer.build(model.trainable_variables)
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.click_window = float(click_window_seconds)
        self.conversion_window = float(conversion_window_seconds)

        s_cat_dim = len(model.static_encoder.fields)
        s_num_dim = len(model.static_encoder.numeric_fields)
        c_cat_dim = len(model.context_encoder.fields)
        c_num_dim = len(model.context_encoder.numeric_fields) + 1
        q_dim = len(model.sequence_encoder.sequence_names)

        signature = [
            tf.TensorSpec(shape=[None, None, s_cat_dim], dtype=tf.int32),
            tf.TensorSpec(shape=[None, None, None], dtype=tf.int32),
            tf.TensorSpec(shape=[None, None, None], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None, s_num_dim], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None, c_cat_dim], dtype=tf.int32),
            tf.TensorSpec(shape=[None, None, c_num_dim], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None, q_dim, None], dtype=tf.int32),
            tf.TensorSpec(shape=[None, None, q_dim, None], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.float32),
        ]

        @tf.function(input_signature=signature)
        def _train_step(
            static_cat,
            static_int,
            static_int_mask,
            static_num,
            ctx_cat,
            ctx_num,
            seq_ids,
            seq_masks,
            deltas,
            click_labels,
            conv_labels,
            valid_mask,
            click_obs,
            conv_obs,
        ):
            with tf.GradientTape() as tape:
                click_probs, conv_probs = self.model.forward_behavior_sequence_batch(
                    static_cat,
                    static_int,
                    static_int_mask,
                    static_num,
                    ctx_cat,
                    ctx_num,
                    seq_ids,
                    seq_masks,
                    deltas,
                    click_labels,
                    conv_labels,
                    valid_mask,
                    self.click_window,
                    self.conversion_window,
                    training=True,
                )
                losses = self.loss_fn(
                    click_probs,
                    click_labels,
                    conv_probs,
                    conv_labels,
                    mask=valid_mask,
                    conversion_mask=valid_mask * tf.stop_gradient(click_labels),
                    click_observed_fraction=click_obs,
                    conversion_observed_fraction=conv_obs,
                )
            variables = self.model.trainable_variables
            gradients = tape.gradient(losses["loss"], variables)
            pairs = [(g, v) for g, v in zip(gradients, variables) if g is not None]
            self.optimizer.apply_gradients(pairs)
            return losses["loss"], losses["click_loss"], losses["conversion_loss"]

        self._train_step = _train_step

    def run_epoch(
        self,
        batches: Sequence[Mapping[str, Any]],
        *,
        epoch: int,
        epochs: int,
        log_every_examples: int,
        total_examples: int,
    ) -> dict[str, float]:
        metric_sums = {"loss": 0.0, "click_loss": 0.0, "conversion_loss": 0.0}
        metric_count = 0
        processed = 0
        next_log = max(1, int(log_every_examples))

        for batch in batches:
            loss_t, click_t, conv_t = self._train_step(
                tf.convert_to_tensor(batch["static_cat"], dtype=tf.int32),
                tf.convert_to_tensor(batch["static_int"], dtype=tf.int32),
                tf.convert_to_tensor(batch["static_int_mask"], dtype=tf.float32),
                tf.convert_to_tensor(batch["static_num"], dtype=tf.float32),
                tf.convert_to_tensor(batch["ctx_cat"], dtype=tf.int32),
                tf.convert_to_tensor(batch["ctx_num"], dtype=tf.float32),
                tf.convert_to_tensor(batch["seq_ids"], dtype=tf.int32),
                tf.convert_to_tensor(batch["seq_masks"], dtype=tf.float32),
                tf.convert_to_tensor(batch["deltas"], dtype=tf.float32),
                tf.convert_to_tensor(batch["click_labels"], dtype=tf.float32),
                tf.convert_to_tensor(batch["conv_labels"], dtype=tf.float32),
                tf.convert_to_tensor(batch["valid_mask"], dtype=tf.float32),
                tf.convert_to_tensor(batch["click_obs"], dtype=tf.float32),
                tf.convert_to_tensor(batch["conv_obs"], dtype=tf.float32),
            )
            weight = int(batch["valid_count"])
            metric_sums["loss"] += float(loss_t.numpy()) * weight
            metric_sums["click_loss"] += float(click_t.numpy()) * weight
            metric_sums["conversion_loss"] += float(conv_t.numpy()) * weight
            metric_count += weight
            processed += weight
            if processed >= next_log or processed >= total_examples:
                logging.info(
                    "AdCSPP training: epoch %d/%d processed %d/%d behavior examples (loss=%.6f)",
                    epoch + 1,
                    epochs,
                    processed,
                    total_examples,
                    float(loss_t.numpy()),
                )
                while next_log <= processed:
                    next_log += max(1, int(log_every_examples))

        return {name: value / max(1, metric_count) for name, value in metric_sums.items()}


def train_opportunity_head_batched(
    model,
    grouped: Mapping[str, Sequence],
    loss_fn,
    *,
    epochs: int = 1,
    learning_rate: float = 1e-3,
    batch_size: int = 2048,
    max_seq_len: int = 20,
) -> dict[str, Any]:
    """Train ExposureOpportunityHead with batched @tf.function GPU steps."""
    pairs = []
    for user_examples in grouped.values():
        ordered = sorted(user_examples, key=lambda item: item.context.event_timestamp)
        for current, following in zip(ordered, ordered[1:]):
            gap = float(max(1, int(following.context.event_timestamp) - int(current.context.event_timestamp)))
            pairs.append((current, gap))
    if not pairs:
        logging.warning("Opportunity training skipped: no within-user exposure gaps")
        return {"opportunity_loss": None, "opportunity_pairs": 0}

    model.differentiable_opportunity_rate(pairs[0][0].state, pairs[0][0].context)

    s_cat_dim = len(model.static_encoder.fields)
    s_num_dim = len(model.static_encoder.numeric_fields)
    c_cat_dim = len(model.context_encoder.fields)
    c_num_dim = len(model.context_encoder.numeric_fields) + 1
    q_dim = len(model.sequence_encoder.sequence_names)
    latent_dim = int(model.latent_dim)

    packed_pairs = [(_pack_example_features(model, ex, max_seq_len), ex.state.latent_state, gap) for ex, gap in pairs]
    max_k = max(1, max(len(item[0][1]) for item in packed_pairs))
    max_l = max(1, max((len(seq) for item in packed_pairs for seq in item[0][5]), default=1))

    optimizer = tf.keras.optimizers.Adam(learning_rate=float(learning_rate))
    signature = [
        tf.TensorSpec(shape=[None, s_cat_dim], dtype=tf.int32),
        tf.TensorSpec(shape=[None, max_k], dtype=tf.int32),
        tf.TensorSpec(shape=[None, max_k], dtype=tf.float32),
        tf.TensorSpec(shape=[None, s_num_dim], dtype=tf.float32),
        tf.TensorSpec(shape=[None, c_cat_dim], dtype=tf.int32),
        tf.TensorSpec(shape=[None, c_num_dim], dtype=tf.float32),
        tf.TensorSpec(shape=[None, q_dim, max_l], dtype=tf.int32),
        tf.TensorSpec(shape=[None, q_dim, max_l], dtype=tf.float32),
        tf.TensorSpec(shape=[None, latent_dim], dtype=tf.float32),
        tf.TensorSpec(shape=[None], dtype=tf.float32),
    ]

    @tf.function(input_signature=signature)
    def _opp_step(s_cat, s_int, s_int_m, s_num, c_cat, c_num, q_ids, q_m, latents, gaps):
        with tf.GradientTape() as tape:
            rates = model.forward_opportunity_batch(
                s_cat, s_int, s_int_m, s_num, c_cat, c_num, q_ids, q_m, latents, training=True
            )
            loss = loss_fn(rates, gaps)
        variables = model.opportunity_head.trainable_variables
        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients([(g, v) for g, v in zip(gradients, variables) if g is not None])
        return loss

    step_bsz = max(1, int(batch_size))
    last_loss = None
    for _ in range(max(1, int(epochs))):
        loss_sum = 0.0
        count = 0
        for start in range(0, len(packed_pairs), step_bsz):
            chunk = packed_pairs[start : start + step_bsz]
            n = len(chunk)
            s_cat = np.zeros((n, s_cat_dim), dtype=np.int32)
            s_int = np.zeros((n, max_k), dtype=np.int32)
            s_int_m = np.zeros((n, max_k), dtype=np.float32)
            s_num = np.zeros((n, s_num_dim), dtype=np.float32)
            c_cat = np.zeros((n, c_cat_dim), dtype=np.int32)
            c_num = np.zeros((n, c_num_dim), dtype=np.float32)
            q_ids = np.zeros((n, q_dim, max_l), dtype=np.int32)
            q_m = np.zeros((n, q_dim, max_l), dtype=np.float32)
            latents = np.zeros((n, latent_dim), dtype=np.float32)
            gaps = np.zeros((n,), dtype=np.float32)
            for idx, (packed, latent, gap) in enumerate(chunk):
                ps_cat, ps_int, ps_num, pc_cat, pc_num, pq = packed
                if s_cat_dim:
                    s_cat[idx] = ps_cat
                if ps_int:
                    s_int[idx, : len(ps_int)] = ps_int
                    s_int_m[idx, : len(ps_int)] = 1.0
                if s_num_dim:
                    s_num[idx] = ps_num
                if c_cat_dim:
                    c_cat[idx] = pc_cat
                c_num[idx] = pc_num
                for q_i, q_items in enumerate(pq):
                    if q_items:
                        q_ids[idx, q_i, : len(q_items)] = q_items
                        q_m[idx, q_i, : len(q_items)] = 1.0
                latents[idx] = latent
                gaps[idx] = gap
            batch_loss = float(_opp_step(s_cat, s_int, s_int_m, s_num, c_cat, c_num, q_ids, q_m, latents, gaps).numpy())
            loss_sum += batch_loss * n
            count += n
        last_loss = loss_sum / max(1, count)
    return {"opportunity_loss": last_loss, "opportunity_pairs": len(pairs)}
