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
from .runtime_utils import (
    extract_temporal_features_array,
    extract_temporal_features_scalar,
    hash_feature_array,
    parse_event_timestamp,
    safe_event_timestamp,
)


def build_timestamp_lookup(feature_map_decoder, timestamp_field: str) -> dict[int, int]:
    """Pre-parse all FeatureMap timestamp strings once into ``{index: utc_epoch_int}``."""
    if feature_map_decoder is None:
        return {}
    by_feat = getattr(feature_map_decoder, "reverse_map_by_feature", None) or {}
    raw_map = by_feat.get(timestamp_field)
    if not raw_map:
        return {}
    lut: dict[int, int] = {}
    for idx_int, value_str in raw_map.items():
        lut[int(idx_int)] = parse_event_timestamp(value_str, default=0)
    return lut


def decode_timestamps_vectorized(
    raw_col: np.ndarray | None,
    n_rows: int,
    ts_lut: Mapping[int, int] | None = None,
) -> np.ndarray:
    """Decode an entire chunk's timestamp column into ``int64[N]`` UTC seconds."""
    if raw_col is None or n_rows == 0:
        return np.zeros((n_rows,), dtype=np.int64)
    arr = np.asarray(raw_col)
    if arr.ndim == 2:
        arr = arr[:, 0]
    elif arr.ndim == 0:
        arr = np.full((n_rows,), arr.item())
    uniq, inv = np.unique(arr, return_inverse=True)
    if np.issubdtype(arr.dtype, np.integer) and arr.dtype != np.bool_:
        if ts_lut:
            decoded_uniq = np.fromiter(
                (ts_lut.get(int(u), parse_event_timestamp(int(u), default=0)) for u in uniq),
                dtype=np.int64,
                count=len(uniq),
            )
        else:
            decoded_uniq = np.fromiter(
                (parse_event_timestamp(int(u), default=0) for u in uniq),
                dtype=np.int64,
                count=len(uniq),
            )
    else:
        decoded_uniq = np.fromiter(
            (
                parse_event_timestamp(
                    u.decode("utf-8", errors="ignore") if isinstance(u, (bytes, np.bytes_)) else u,
                    default=0,
                )
                for u in uniq
            ),
            dtype=np.int64,
            count=len(uniq),
        )
    return decoded_uniq[inv]


def _col_1d_or_none(container: Mapping[str, np.ndarray], name: str | None) -> np.ndarray | None:
    if not name or name not in container:
        return None
    arr = np.asarray(container[name])
    if arr.ndim == 2:
        return arr[:, 0] if arr.shape[1] > 0 else None
    return arr


def _extract_numeric_1d(container: Mapping[str, np.ndarray], name: str, n_rows: int) -> np.ndarray:
    arr = _col_1d_or_none(container, name)
    if arr is None:
        return np.zeros((n_rows,), dtype=np.float32)
    if np.issubdtype(arr.dtype, np.number) and arr.dtype != np.bool_:
        out = arr.astype(np.float32, copy=False)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros((n_rows,), dtype=np.float32)
    for i, v in enumerate(arr):
        out[i] = _scalar_float(v)
    return out


def _extract_cat_1d_hashed(
    container: Mapping[str, np.ndarray],
    field: str,
    source_name: str,
    n_rows: int,
    num_buckets: int,
) -> np.ndarray:
    arr = _col_1d_or_none(container, source_name)
    if arr is None:
        return np.full((n_rows,), _hash_index_fast(field, "unknown", num_buckets), dtype=np.int32)
    return hash_feature_array(field, arr, num_buckets)


def build_behavior_batches_from_chunk_arrays(
    model,
    adapter,
    features_np: Mapping[str, np.ndarray],
    labels_np: Mapping[str, np.ndarray],
    timestamps_i64: np.ndarray,
    *,
    user_batch_size: int = 2048,
    max_steps_per_chunk: int = 64,
    max_seq_len: int = 20,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized zero-Python-object chunk packer: raw NumPy batch arrays -> GPU batches.

    Avoids constructing per-row ``UserState`` / ``ExposureContext`` / ``AdCSPPExample``
    objects and hashes all integer categorical & sequence columns in C-speed NumPy.
    Returns ``(batches, sort_order, run_starts, run_lengths)`` so the streaming prior
    can reuse the exact same user grouping without re-sorting.
    """
    n_rows = int(timestamps_i64.shape[0])
    if n_rows == 0:
        empty = np.empty((0,), dtype=np.int64)
        return [], empty, empty, empty

    static_enc = model.static_encoder
    ctx_enc = model.context_encoder
    seq_enc = model.sequence_encoder

    s_cat_dim = len(static_enc.fields)
    s_num_dim = len(static_enc.numeric_fields)
    c_cat_dim = len(ctx_enc.fields)
    c_num_dim = len(ctx_enc.numeric_fields) + int(ctx_enc.temporal_dim)
    q_dim = len(seq_enc.sequence_names)
    max_steps_per_chunk = max(1, int(max_steps_per_chunk))
    user_batch_size = max(1, int(user_batch_size))
    max_seq_len = max(1, int(max_seq_len))

    mapping_static = adapter.mapping.get("static", {})
    mapping_state = adapter.mapping.get("state", {})
    mapping_ctx = adapter.mapping.get("context", {})
    mapping_seq = adapter.mapping.get("sequence", {})
    mapping_labels = adapter.mapping.get("labels", {})

    # 1. Vectorized feature extraction across all N rows in one shot.
    flat_s_cat = np.zeros((n_rows, s_cat_dim), dtype=np.int32)
    for idx, field in enumerate(static_enc.fields):
        src = mapping_static.get(field, mapping_state.get(field, field))
        flat_s_cat[:, idx] = _extract_cat_1d_hashed(features_np, field, src, n_rows, static_enc.hash_buckets)

    # Profile interest list (unifiled_tag_level3) only enters StaticUserEncoder if mapped in static/state.
    int_src = mapping_static.get("unifiled_tag_level3") or mapping_state.get("unifiled_tag_level3")
    if int_src and int_src in features_np:
        raw_int = np.asarray(features_np[int_src])
        if raw_int.ndim == 1:
            raw_int = raw_int[:, None]
        max_k = max(1, int(raw_int.shape[1]))
        if np.issubdtype(raw_int.dtype, np.integer) and raw_int.dtype != np.bool_:
            int_valid = raw_int != 0
        else:
            int_valid = (raw_int != b"") & (raw_int != "") & (raw_int != None)  # noqa: E711
        flat_s_int = np.where(int_valid, hash_feature_array("unifiled_tag_level3", raw_int, static_enc.hash_buckets), 0).astype(np.int32)
        flat_s_int_mask = int_valid.astype(np.float32)
    else:
        max_k = 1
        flat_s_int = np.zeros((n_rows, 1), dtype=np.int32)
        flat_s_int_mask = np.zeros((n_rows, 1), dtype=np.float32)

    flat_s_num = np.zeros((n_rows, s_num_dim), dtype=np.float32)
    for idx, field in enumerate(static_enc.numeric_fields):
        src = mapping_state.get(field, mapping_static.get(field, field))
        flat_s_num[:, idx] = _extract_numeric_1d(features_np, src, n_rows)

    flat_c_cat = np.zeros((n_rows, c_cat_dim), dtype=np.int32)
    for idx, field in enumerate(ctx_enc.fields):
        src = mapping_ctx.get(field, field)
        flat_c_cat[:, idx] = _extract_cat_1d_hashed(features_np, field, src, n_rows, ctx_enc.hash_buckets)

    flat_c_num = np.zeros((n_rows, c_num_dim), dtype=np.float32)
    for idx, field in enumerate(ctx_enc.numeric_fields):
        src = mapping_ctx.get(field, field)
        flat_c_num[:, idx] = _extract_numeric_1d(features_np, src, n_rows)
    flat_c_num[:, len(ctx_enc.numeric_fields):] = extract_temporal_features_array(timestamps_i64)

    # Vectorized sequence extraction & hashing across all Q sequence columns.
    seq_cols_hashed: list[tuple[np.ndarray, np.ndarray]] = []
    max_l = 1
    for name in seq_enc.sequence_names:
        src = mapping_seq.get(name, name)
        if src in features_np:
            raw_seq = np.asarray(features_np[src])
            if raw_seq.ndim == 1:
                raw_seq = raw_seq[:, None]
            if raw_seq.shape[1] > max_seq_len:
                raw_seq = raw_seq[:, -max_seq_len:]
            l_cur = int(raw_seq.shape[1])
            if l_cur > max_l:
                max_l = l_cur
            if np.issubdtype(raw_seq.dtype, np.integer) and raw_seq.dtype != np.bool_:
                valid = raw_seq != 0
            else:
                valid = (raw_seq != b"") & (raw_seq != "") & (raw_seq != None)  # noqa: E711
            hashed = np.where(valid, hash_feature_array("sequence", raw_seq, seq_enc.num_embeddings), 0).astype(np.int32)
            seq_cols_hashed.append((hashed, valid.astype(np.float32)))
        else:
            seq_cols_hashed.append((np.zeros((n_rows, 0), dtype=np.int32), np.zeros((n_rows, 0), dtype=np.float32)))

    flat_seq_ids = np.zeros((n_rows, q_dim, max_l), dtype=np.int32)
    flat_seq_masks = np.zeros((n_rows, q_dim, max_l), dtype=np.float32)
    for q_idx, (h_arr, m_arr) in enumerate(seq_cols_hashed):
        l_cur = h_arr.shape[1]
        if l_cur > 0:
            flat_seq_ids[:, q_idx, :l_cur] = h_arr
            flat_seq_masks[:, q_idx, :l_cur] = m_arr

    # Labels & optional right-censoring masks
    clk_key = mapping_labels.get("click", "label")
    conv_key = mapping_labels.get("conversion", "label_keyaction")
    flat_clk = _extract_numeric_1d(labels_np if clk_key in labels_np else features_np, clk_key, n_rows)
    flat_conv = _extract_numeric_1d(labels_np if conv_key in labels_np else features_np, conv_key, n_rows)

    clk_cen_key = mapping_labels.get("click_censor")
    conv_cen_key = mapping_labels.get("conversion_censor")
    if clk_cen_key:
        flat_clk_obs = 1.0 - _extract_numeric_1d(labels_np if clk_cen_key in labels_np else features_np, clk_cen_key, n_rows)
    else:
        flat_clk_obs = np.ones((n_rows,), dtype=np.float32)
    if conv_cen_key:
        flat_conv_obs = 1.0 - _extract_numeric_1d(labels_np if conv_cen_key in labels_np else features_np, conv_cen_key, n_rows)
    else:
        flat_conv_obs = np.ones((n_rows,), dtype=np.float32)

    # 2. Vectorized chronological grouping by user_id (C-speed np.lexsort).
    uid_col = _col_1d_or_none(features_np, adapter.mapping.get("user_id", "auid"))
    if uid_col is None:
        uid_col = np.zeros((n_rows,), dtype=np.int64)
    sort_order = np.lexsort((timestamps_i64, uid_col))
    sorted_uids = uid_col[sort_order]
    sorted_ts = timestamps_i64[sort_order]

    change_points = np.flatnonzero(sorted_uids[1:] != sorted_uids[:-1]) + 1
    run_starts = np.concatenate(([0], change_points))
    run_ends = np.concatenate((change_points, [n_rows]))
    run_lengths = run_ends - run_starts

    # Per-row deltas in sorted order (0 at the start of every user trajectory)
    sorted_deltas = np.zeros((n_rows,), dtype=np.float32)
    if n_rows > 1:
        sorted_deltas[1:] = np.maximum(0, sorted_ts[1:] - sorted_ts[:-1]).astype(np.float32)
        sorted_deltas[run_starts] = 0.0

    batches: list[dict[str, Any]] = []

    # 3A. Fast zero-padding path for single-step users (T = 1, >90% of online traffic!).
    single_mask = run_lengths == 1
    if np.any(single_mask):
        single_sorted_pos = run_starts[single_mask]
        single_orig_rows = sort_order[single_sorted_pos]
        for start in range(0, len(single_orig_rows), user_batch_size):
            rows_idx = single_orig_rows[start : start + user_batch_size]
            bsz = int(len(rows_idx))
            batches.append({
                "static_cat": flat_s_cat[rows_idx][:, None, :],
                "static_int": flat_s_int[rows_idx][:, None, :],
                "static_int_mask": flat_s_int_mask[rows_idx][:, None, :],
                "static_num": flat_s_num[rows_idx][:, None, :],
                "ctx_cat": flat_c_cat[rows_idx][:, None, :],
                "ctx_num": flat_c_num[rows_idx][:, None, :],
                "seq_ids": flat_seq_ids[rows_idx][:, None, :, :],
                "seq_masks": flat_seq_masks[rows_idx][:, None, :, :],
                "deltas": np.zeros((bsz, 1), dtype=np.float32),
                "click_labels": flat_clk[rows_idx][:, None],
                "conv_labels": flat_conv[rows_idx][:, None],
                "valid_mask": np.ones((bsz, 1), dtype=np.float32),
                "click_obs": flat_clk_obs[rows_idx][:, None],
                "conv_obs": flat_conv_obs[rows_idx][:, None],
                "valid_count": bsz,
            })

    # 3B. Multi-step users (T >= 2): split long trajectories & bucket by length.
    multi_indices = np.flatnonzero(~single_mask)
    if multi_indices.size > 0:
        multi_chunks: list[tuple[int, int]] = []  # (sorted_start, length)
        for u_idx in multi_indices:
            r_start = int(run_starts[u_idx])
            r_len = int(run_lengths[u_idx])
            for offset in range(0, r_len, max_steps_per_chunk):
                multi_chunks.append((r_start + offset, min(max_steps_per_chunk, r_len - offset)))
        multi_chunks.sort(key=lambda item: item[1])

        for start in range(0, len(multi_chunks), user_batch_size):
            chunk = multi_chunks[start : start + user_batch_size]
            bsz = len(chunk)
            max_t = max(item[1] for item in chunk)
            valid_count = sum(item[1] for item in chunk)

            b_idx_arr = np.empty((valid_count,), dtype=np.int64)
            t_idx_arr = np.empty((valid_count,), dtype=np.int64)
            s_pos_arr = np.empty((valid_count,), dtype=np.int64)
            cursor = 0
            for b_i, (s_start, length) in enumerate(chunk):
                nxt = cursor + length
                b_idx_arr[cursor:nxt] = b_i
                t_idx_arr[cursor:nxt] = np.arange(length, dtype=np.int64)
                s_pos_arr[cursor:nxt] = np.arange(s_start, s_start + length, dtype=np.int64)
                cursor = nxt
            orig_rows = sort_order[s_pos_arr]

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

            if s_cat_dim:
                static_cat[b_idx_arr, t_idx_arr] = flat_s_cat[orig_rows]
            static_int[b_idx_arr, t_idx_arr] = flat_s_int[orig_rows]
            static_int_mask[b_idx_arr, t_idx_arr] = flat_s_int_mask[orig_rows]
            if s_num_dim:
                static_num[b_idx_arr, t_idx_arr] = flat_s_num[orig_rows]
            if c_cat_dim:
                ctx_cat[b_idx_arr, t_idx_arr] = flat_c_cat[orig_rows]
            ctx_num[b_idx_arr, t_idx_arr] = flat_c_num[orig_rows]
            seq_ids[b_idx_arr, t_idx_arr] = flat_seq_ids[orig_rows]
            seq_masks[b_idx_arr, t_idx_arr] = flat_seq_masks[orig_rows]
            deltas[b_idx_arr, t_idx_arr] = sorted_deltas[s_pos_arr]
            click_labels[b_idx_arr, t_idx_arr] = flat_clk[orig_rows]
            conv_labels[b_idx_arr, t_idx_arr] = flat_conv[orig_rows]
            valid_mask[b_idx_arr, t_idx_arr] = 1.0
            click_obs[b_idx_arr, t_idx_arr] = flat_clk_obs[orig_rows]
            conv_obs[b_idx_arr, t_idx_arr] = flat_conv_obs[orig_rows]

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

    return batches, sort_order, run_starts, run_lengths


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
    ts_val = safe_event_timestamp(ctx.get("event_timestamp", ctx.get("logid", 0)))
    c_num.extend(extract_temporal_features_scalar(ts_val))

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
    c_num_dim = len(model.context_encoder.numeric_fields) + int(model.context_encoder.temporal_dim)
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


def ensure_all_embeddings_built(model) -> None:
    """Ensure lazily-built Keras Embedding layers create properly scoped variables via __call__.

    Calling ``layer(dummy)`` instead of ``layer.build((None,))`` ensures Keras 2.x
    enters each layer's ``name_scope`` so HDF5 ``save_weights`` never hits duplicate
    ``embeddings:0`` dataset names.
    """
    dummy = tf.zeros((1,), dtype=tf.int32)
    for field in model.static_encoder.fields:
        layer = getattr(model.static_encoder, f"embedding_{field}")
        if not layer.built:
            layer(dummy)
    if not model.static_encoder.interest_embedding.built:
        model.static_encoder.interest_embedding(dummy)
    for field in model.context_encoder.fields:
        layer = getattr(model.context_encoder, f"embedding_{field}")
        if not layer.built:
            layer(dummy)
    for name in model.sequence_encoder.sequence_names:
        layer = getattr(model.sequence_encoder, f"embedding_{name}")
        if not layer.built:
            layer(dummy)


_ensure_all_embeddings_built = ensure_all_embeddings_built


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
        c_num_dim = len(model.context_encoder.numeric_fields) + int(model.context_encoder.temporal_dim)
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

    def run_batches(
        self,
        batches: Sequence[Mapping[str, Any]],
        *,
        epoch: int = 0,
        epochs: int = 1,
        log_every_examples: int = 1000,
        total_examples: int | None = None,
        processed_offset: int = 0,
        next_log_threshold: int | None = None,
    ) -> dict[str, Any]:
        """Run one chunk of vectorized GPU batches and return weighted loss sums."""
        metric_sums = {"loss": 0.0, "click_loss": 0.0, "conversion_loss": 0.0}
        metric_count = 0
        processed = int(processed_offset)
        step_log = max(1, int(log_every_examples))
        next_log = int(next_log_threshold) if next_log_threshold is not None else max(step_log, processed + step_log)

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
            loss_val = float(loss_t.numpy())
            metric_sums["loss"] += loss_val * weight
            metric_sums["click_loss"] += float(click_t.numpy()) * weight
            metric_sums["conversion_loss"] += float(conv_t.numpy()) * weight
            metric_count += weight
            processed += weight
            if processed >= next_log or (total_examples is not None and processed >= total_examples):
                total_label = str(total_examples) if total_examples is not None else "stream"
                logging.info(
                    "AdCSPP training: epoch %d/%d processed %d/%s behavior examples (loss=%.6f)",
                    epoch + 1,
                    epochs,
                    processed,
                    total_label,
                    loss_val,
                )
                while next_log <= processed:
                    next_log += step_log

        return {
            "metric_sums": metric_sums,
            "count": metric_count,
            "processed": processed,
            "next_log": next_log,
        }

    def run_epoch(
        self,
        batches: Sequence[Mapping[str, Any]],
        *,
        epoch: int,
        epochs: int,
        log_every_examples: int,
        total_examples: int,
    ) -> dict[str, float]:
        res = self.run_batches(
            batches,
            epoch=epoch,
            epochs=epochs,
            log_every_examples=log_every_examples,
            total_examples=total_examples,
            processed_offset=0,
            next_log_threshold=max(1, int(log_every_examples)),
        )
        count = max(1, int(res["count"]))
        return {name: value / count for name, value in res["metric_sums"].items()}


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
    c_num_dim = len(model.context_encoder.numeric_fields) + int(model.context_encoder.temporal_dim)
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
