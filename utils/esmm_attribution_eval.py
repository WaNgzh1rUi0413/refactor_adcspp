"""ESMM counterfactual attribution evaluator and Shapley comparison utilities.

Provides:
1. Sample-level counterfactual evaluation directly over TFRecord exposure batches
   (Leave-One-Out delta, Monte Carlo Shapley over historical click slot_id sequence,
   and Target Attention weight attribution), with FeatureMapDecoder support so
   slot indices from both ``slot_id`` and ``click_slot_seq`` decode and merge onto
   their real ``slot_id`` values.
2. Path-level counterfactual rollout over multi-touch user journeys
   (V(C) = 1 - prod(1 - pCTCVR_t(H^{(C)})) with LOO and exact/MC Shapley).
3. Quantitative alignment comparison against external attribution Shapley values
   (Spearman, Kendall, Pearson, Cosine, normalized share MAE/L1, Top-K overlap,
   and quantile bucket monotonicity).
"""

from __future__ import annotations

import itertools
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import tensorflow as tf

from inputs.adcsp.feature_map_decoder import FeatureMapDecoder


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, tf.Tensor):
        return value.numpy()
    return np.asarray(value)


def _rank_average(values: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-based) handling ties without requiring scipy."""
    series = pd.Series(values, dtype=np.float64)
    return series.rank(method="average").to_numpy(dtype=np.float64)


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    x_c = x - np.mean(x)
    y_c = y - np.mean(y)
    denom = float(np.linalg.norm(x_c) * np.linalg.norm(y_c))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(x_c, y_c) / denom)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return _pearson_corr(_rank_average(x), _rank_average(y))


def _kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Kendall's tau-b correlation."""
    n = len(x)
    if n < 2:
        return float("nan")
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        prod = dx * dy
        concordant += int(np.sum(prod > 0))
        discordant += int(np.sum(prod < 0))
        ties_x += int(np.sum((dx == 0) & (dy != 0)))
        ties_y += int(np.sum((dy == 0) & (dx != 0)))
    denom = np.sqrt(float((concordant + discordant + ties_x) * (concordant + discordant + ties_y)))
    if denom <= 1e-12:
        return float("nan")
    return float((concordant - discordant) / denom)


def _cosine_similarity(x: np.ndarray, y: np.ndarray) -> float:
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(x, y) / denom)


def _normalize_share(values: np.ndarray) -> np.ndarray:
    total = float(np.sum(np.abs(values)))
    if total <= 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return values.astype(np.float64) / total


def build_slot_feature_map_decoder(
    featuremap_path: Optional[Union[str, Path]],
    current_slot_name: str = "slot_id",
    click_slot_seq_name: str = "auid_hwdsp_clk_slotid_seq_time_365d",
) -> Optional[FeatureMapDecoder]:
    """Load a memory-efficient FeatureMapDecoder scoped strictly to slot features."""
    if not featuremap_path:
        return None
    path = Path(featuremap_path)
    if not path.exists():
        logging.warning("FeatureMap file not found: %s. Slot IDs will remain encoded indices.", path)
        return None
    slot_features = {name for name in (current_slot_name, click_slot_seq_name) if name}
    decoder = FeatureMapDecoder.from_file(
        path,
        known_feature_names=slot_features,
        only_feature_names=slot_features,
        build_global_reverse_map=False,
    )
    logging.info(
        "Loaded slot FeatureMapDecoder from %s (features=%s, sizes=%s)",
        path,
        sorted(slot_features),
        {k: len(v) for k, v in decoder.reverse_map_by_feature.items()},
    )
    return decoder


class ESMMCounterfactualEvaluator:
    """Counterfactual evaluator for ESMM models producing real slot_id attributions."""

    def __init__(
        self,
        model: tf.keras.Model,
        click_slot_seq_name: Optional[str] = None,
        click_ts_seq_name: Optional[str] = None,
        current_slot_name: Optional[str] = None,
        feature_map_decoder: Optional[FeatureMapDecoder] = None,
        featuremap_path: Optional[Union[str, Path]] = None,
        inference_batch_size: int = 1024,
        seed: int = 42,
    ):
        self.model = model
        feature_op = getattr(model, "feature_op", None)
        self.click_slot_seq_name = (
            click_slot_seq_name
            or getattr(feature_op, "click_slot_seq_name", None)
            or "auid_hwdsp_clk_slotid_seq_time_365d"
        )
        self.click_ts_seq_name = (
            click_ts_seq_name
            or getattr(feature_op, "click_ts_seq_name", None)
            or "auid_hwdsp_clk_ts_seq_time_365d"
        )
        self.current_slot_name = (
            current_slot_name
            or getattr(feature_op, "current_slot_name", None)
            or "slot_id"
        )
        if feature_map_decoder is not None:
            self.feature_map_decoder = feature_map_decoder
        elif featuremap_path:
            self.feature_map_decoder = build_slot_feature_map_decoder(
                featuremap_path,
                current_slot_name=self.current_slot_name,
                click_slot_seq_name=self.click_slot_seq_name,
            )
        else:
            self.feature_map_decoder = None

        self.inference_batch_size = max(int(inference_batch_size), 1)
        self.seed = int(seed)

    def decode_current_slot(self, raw_idx: int) -> str:
        """Decode an encoded current ``slot_id`` index back to its real value."""
        if self.feature_map_decoder is None:
            return str(int(raw_idx))
        decoded = self.feature_map_decoder.decode_feature_value(
            self.current_slot_name,
            int(raw_idx),
            fallback_feature_names=(self.click_slot_seq_name,),
        )
        return str(decoded)

    def decode_history_slot(self, raw_idx: int) -> str:
        """Decode an encoded historical click slot index back to its real value."""
        if self.feature_map_decoder is None:
            return str(int(raw_idx))
        decoded = self.feature_map_decoder.decode_feature_value(
            self.click_slot_seq_name,
            int(raw_idx),
            fallback_feature_names=(self.current_slot_name,),
        )
        return str(decoded)

    def _predict_batch(
        self,
        features: Mapping[str, np.ndarray],
        return_attention: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Run batched forward pass on numpy feature dictionary."""
        if not features:
            return {}
        n_samples = len(next(iter(features.values())))
        if n_samples == 0:
            return {
                "ctr_prob": np.zeros((0,), dtype=np.float32),
                "cvr_prob": np.zeros((0,), dtype=np.float32),
                "ctcvr_prob": np.zeros((0,), dtype=np.float32),
            }

        chunks: Dict[str, List[np.ndarray]] = defaultdict(list)
        for start in range(0, n_samples, self.inference_batch_size):
            end = min(start + self.inference_batch_size, n_samples)
            sub_inputs = {k: tf.convert_to_tensor(v[start:end]) for k, v in features.items()}
            if return_attention and hasattr(self.model, "predict_with_attribution"):
                out = self.model.predict_with_attribution(sub_inputs)
            else:
                out = self.model(sub_inputs, training=False)
            for key, tensor in out.items():
                arr = _to_numpy(tensor)
                if arr.ndim == 2 and arr.shape[1] == 1:
                    arr = arr.reshape(-1)
                chunks[key].append(arr)

        return {k: np.concatenate(v, axis=0) for k, v in chunks.items()}

    def _mask_history_for_rows(
        self,
        features: Mapping[str, np.ndarray],
        row_indices: Sequence[int],
        slot_masks: Sequence[np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Build a counterfactual batch by indexing rows and masking click history."""
        idx = np.asarray(row_indices, dtype=np.int64)
        cf_features = {k: v[idx].copy() for k, v in features.items()}
        mask_arr = np.asarray(slot_masks, dtype=bool)

        if self.click_slot_seq_name in cf_features:
            slot_seq = cf_features[self.click_slot_seq_name]
            cf_features[self.click_slot_seq_name] = np.where(mask_arr, slot_seq, 0)
        if self.click_ts_seq_name in cf_features:
            ts_seq = cf_features[self.click_ts_seq_name]
            cf_features[self.click_ts_seq_name] = np.where(mask_arr, ts_seq, 0)
        return cf_features

    def evaluate_samples(
        self,
        features: Mapping[str, Any],
        labels: Optional[Mapping[str, Any]] = None,
        modes: Sequence[str] = ("loo", "shapley"),
        num_permutations: int = 8,
        target_slot_ids: Optional[Iterable[Any]] = None,
        ctr_label_name: Optional[str] = None,
        conversion_label_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute sample-level counterfactual attributions aggregated per real slot_id.

        For each exposure sample ``i`` with current slot ``s_cur`` and historical click
        slot sequence ``H_i``:
        - Direct baseline credit of ``s_cur`` is ``pCTCVR(empty_history, s_cur)``.
        - LOO assisting delta of each historical ``s in H_i`` is
          ``pCTCVR(H_i) - pCTCVR(H_i \\ {s})`` (also tracked for CTR and CVR).
        - Monte Carlo Shapley assisting value ``phi_assist(s)`` satisfies exact
          per-sample efficiency: ``sum_{s in H_i} phi_assist(s) == pCTCVR(H_i) - pCTCVR(empty)``.
        - When a FeatureMapDecoder is attached, ``s_cur`` and historical ``s`` are both
          decoded to their real ``slot_id`` strings so direct and assisting credits merge
          accurately even when the two features have different index spaces.
        """
        np_features = {k: _to_numpy(v) for k, v in features.items()}
        if self.click_slot_seq_name not in np_features:
            raise KeyError(
                f"Click history sequence '{self.click_slot_seq_name}' not found in features."
            )
        if self.current_slot_name not in np_features:
            raise KeyError(
                f"Current slot feature '{self.current_slot_name}' not found in features."
            )

        slot_seq = np_features[self.click_slot_seq_name]
        if slot_seq.ndim == 1:
            slot_seq = slot_seq.reshape(-1, 1)
            np_features[self.click_slot_seq_name] = slot_seq
        cur_slots = np_features[self.current_slot_name].reshape(-1).astype(np.int64)
        n_samples, seq_len = slot_seq.shape

        allowed_targets = {str(s).strip() for s in target_slot_ids} if target_slot_ids is not None else None
        enabled_modes = {m.lower() for m in modes}

        # 1. Baseline forward pass (with target attention weights if supported)
        base_out = self._predict_batch(np_features, return_attention=True)
        base_ctr = base_out["ctr_prob"].astype(np.float64)
        base_cvr = base_out["cvr_prob"].astype(np.float64)
        base_ctcvr = base_out["ctcvr_prob"].astype(np.float64)
        attn_weights = base_out.get("clk_slot_attn_weights")

        # 2. Empty-history baseline forward pass: p(empty_history, s_cur)
        empty_features = {k: v.copy() for k, v in np_features.items()}
        empty_features[self.click_slot_seq_name] = np.zeros_like(slot_seq)
        if self.click_ts_seq_name in empty_features:
            empty_features[self.click_ts_seq_name] = np.zeros_like(empty_features[self.click_ts_seq_name])
        empty_out = self._predict_batch(empty_features, return_attention=False)
        empty_ctr = empty_out["ctr_prob"].astype(np.float64)
        empty_cvr = empty_out["cvr_prob"].astype(np.float64)
        empty_ctcvr = empty_out["ctcvr_prob"].astype(np.float64)

        # Optional label tracking for reference against Last-Touch
        ctr_key = ctr_label_name or getattr(self.model, "ctr_label_name", "label")
        conv_key = conversion_label_name or getattr(self.model, "conversion_label_name", "label_register")
        np_labels = {k: _to_numpy(v).reshape(-1).astype(np.float64) for k, v in (labels or {}).items()}
        ctr_labels = np_labels.get(ctr_key)
        conv_labels = np_labels.get(conv_key)
        ctcvr_labels = (
            np_labels["ctcvr"]
            if "ctcvr" in np_labels
            else (ctr_labels * conv_labels if (ctr_labels is not None and conv_labels is not None) else None)
        )

        # Per real-slot_id accumulators
        stats: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

        # Precompute per-sample real_slot -> boolean mask over sequence positions
        sample_real_slot_masks: List[Dict[str, np.ndarray]] = []
        for i in range(n_samples):
            cur_raw = int(cur_slots[i])
            if cur_raw != 0:
                cur_real = self.decode_current_slot(cur_raw)
                if allowed_targets is None or cur_real in allowed_targets or str(cur_raw) in allowed_targets:
                    s_rec = stats[cur_real]
                    s_rec["imp_cnt"] += 1.0
                    s_rec["baseline_ctcvr_sum"] += float(base_ctcvr[i])
                    s_rec["direct_ctcvr_credit"] += float(empty_ctcvr[i])
                    s_rec["direct_ctr_credit"] += float(empty_ctr[i])
                    s_rec["direct_cvr_credit"] += float(empty_cvr[i])
                    if ctr_labels is not None:
                        s_rec["click_cnt"] += float(ctr_labels[i])
                    if ctcvr_labels is not None:
                        s_rec["last_touch_conv_cnt"] += float(ctcvr_labels[i])

            row = slot_seq[i]
            real_to_positions: Dict[str, List[int]] = defaultdict(list)
            for pos in range(seq_len):
                hist_raw = int(row[pos])
                if hist_raw == 0:
                    continue
                hist_real = self.decode_history_slot(hist_raw)
                real_to_positions[hist_real].append(pos)

                if attn_weights is not None and (
                    allowed_targets is None or hist_real in allowed_targets or str(hist_raw) in allowed_targets
                ):
                    w = float(attn_weights[i, pos])
                    history_lift = float(base_ctcvr[i] - empty_ctcvr[i])
                    stats[hist_real]["attn_weight_sum"] += w
                    stats[hist_real]["attn_lift_credit"] += w * history_lift

            pos_masks: Dict[str, np.ndarray] = {}
            for real_s, positions in real_to_positions.items():
                m = np.zeros(seq_len, dtype=bool)
                m[positions] = True
                pos_masks[real_s] = m
            sample_real_slot_masks.append(pos_masks)

        # 3. Leave-One-Out (LOO) counterfactual deltas
        if "loo" in enabled_modes:
            loo_rows: List[int] = []
            loo_masks: List[np.ndarray] = []
            loo_slots: List[str] = []

            for i in range(n_samples):
                row_valid = slot_seq[i] != 0
                for real_s, s_mask in sample_real_slot_masks[i].items():
                    if allowed_targets is not None and real_s not in allowed_targets:
                        continue
                    keep_mask = row_valid & (~s_mask)
                    loo_rows.append(i)
                    loo_masks.append(keep_mask)
                    loo_slots.append(real_s)

            if loo_rows:
                cf_features = self._mask_history_for_rows(np_features, loo_rows, loo_masks)
                cf_out = self._predict_batch(cf_features, return_attention=False)
                cf_ctr = cf_out["ctr_prob"].astype(np.float64)
                cf_cvr = cf_out["cvr_prob"].astype(np.float64)
                cf_ctcvr = cf_out["ctcvr_prob"].astype(np.float64)

                for idx_k, (row_i, slot_s) in enumerate(zip(loo_rows, loo_slots)):
                    s_rec = stats[slot_s]
                    s_rec["history_appear_cnt"] += 1.0
                    s_rec["loo_delta_ctcvr"] += float(base_ctcvr[row_i] - cf_ctcvr[idx_k])
                    s_rec["loo_delta_cvr"] += float(base_cvr[row_i] - cf_cvr[idx_k])
                    s_rec["loo_delta_ctr"] += float(base_ctr[row_i] - cf_ctr[idx_k])

        # 4. Monte Carlo Shapley over historical click real slot_id set
        if "shapley" in enabled_modes and num_permutations > 0:
            rng = np.random.default_rng(self.seed)
            coalition_rows: List[int] = []
            coalition_masks: List[np.ndarray] = []
            perm_records: List[Tuple[int, List[str], List[int]]] = []

            for i in range(n_samples):
                pos_masks = sample_real_slot_masks[i]
                unique_slots = list(pos_masks.keys())
                if not unique_slots:
                    continue
                if len(unique_slots) == 1:
                    s_only = unique_slots[0]
                    if allowed_targets is None or s_only in allowed_targets:
                        stats[s_only]["shapley_assist_ctcvr"] += float(base_ctcvr[i] - empty_ctcvr[i])
                        stats[s_only]["shapley_assist_cvr"] += float(base_cvr[i] - empty_cvr[i])
                        stats[s_only]["shapley_assist_ctr"] += float(base_ctr[i] - empty_ctr[i])
                    continue

                for _ in range(num_permutations):
                    order = rng.permutation(len(unique_slots))
                    perm = [unique_slots[int(idx_p)] for idx_p in order]
                    eval_indices: List[int] = []
                    cur_mask = np.zeros(seq_len, dtype=bool)
                    for step_idx in range(len(perm) - 1):
                        cur_mask = cur_mask | pos_masks[perm[step_idx]]
                        eval_indices.append(len(coalition_rows))
                        coalition_rows.append(i)
                        coalition_masks.append(cur_mask.copy())
                    perm_records.append((i, perm, eval_indices))

            if coalition_rows:
                coal_features = self._mask_history_for_rows(np_features, coalition_rows, coalition_masks)
                coal_out = self._predict_batch(coal_features, return_attention=False)
                coal_ctr = coal_out["ctr_prob"].astype(np.float64)
                coal_cvr = coal_out["cvr_prob"].astype(np.float64)
                coal_ctcvr = coal_out["ctcvr_prob"].astype(np.float64)

                inv_p = 1.0 / float(num_permutations)
                for row_i, perm, eval_indices in perm_records:
                    prev_ctcvr = float(empty_ctcvr[row_i])
                    prev_cvr = float(empty_cvr[row_i])
                    prev_ctr = float(empty_ctr[row_i])
                    for step_idx, slot_s in enumerate(perm):
                        if step_idx < len(eval_indices):
                            c_idx = eval_indices[step_idx]
                            cur_ctcvr_val = float(coal_ctcvr[c_idx])
                            cur_cvr_val = float(coal_cvr[c_idx])
                            cur_ctr_val = float(coal_ctr[c_idx])
                        else:
                            cur_ctcvr_val = float(base_ctcvr[row_i])
                            cur_cvr_val = float(base_cvr[row_i])
                            cur_ctr_val = float(base_ctr[row_i])

                        if allowed_targets is None or slot_s in allowed_targets:
                            stats[slot_s]["shapley_assist_ctcvr"] += (cur_ctcvr_val - prev_ctcvr) * inv_p
                            stats[slot_s]["shapley_assist_cvr"] += (cur_cvr_val - prev_cvr) * inv_p
                            stats[slot_s]["shapley_assist_ctr"] += (cur_ctr_val - prev_ctr) * inv_p

                        prev_ctcvr = cur_ctcvr_val
                        prev_cvr = cur_cvr_val
                        prev_ctr = cur_ctr_val

        slot_summary = self._build_slot_summary_df(stats)
        slot_outputs = self.extract_slot_output_map(slot_summary, score_col="esmm_total_shapley")
        global_stats = {
            "num_samples": int(n_samples),
            "num_slots": int(len(slot_summary)),
            "decoded_with_featuremap": self.feature_map_decoder is not None,
            "total_baseline_ctcvr": float(np.sum(base_ctcvr)),
            "total_direct_ctcvr": float(np.sum(empty_ctcvr)),
            "total_history_lift_ctcvr": float(np.sum(base_ctcvr - empty_ctcvr)),
            "total_shapley_assist_ctcvr": float(slot_summary["shapley_assist_ctcvr"].sum()) if len(slot_summary) else 0.0,
            "total_esmm_shapley": float(slot_summary["esmm_total_shapley"].sum()) if len(slot_summary) else 0.0,
            "total_loo_delta_ctcvr": float(slot_summary["loo_delta_ctcvr"].sum()) if len(slot_summary) else 0.0,
            "modes": sorted(enabled_modes),
            "num_permutations": int(num_permutations),
        }
        return {
            "slot_summary": slot_summary,
            "slot_outputs": slot_outputs,
            "global_stats": global_stats,
        }

    def evaluate_dataset(
        self,
        dataset: tf.data.Dataset,
        max_batches: Optional[int] = None,
        modes: Sequence[str] = ("loo", "shapley"),
        num_permutations: int = 8,
        target_slot_ids: Optional[Iterable[Any]] = None,
        ctr_label_name: Optional[str] = None,
        conversion_label_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Iterate over a tf.data.Dataset and compute aggregated real slot_id counterfactual stats."""
        collected_features: Dict[str, List[np.ndarray]] = defaultdict(list)
        collected_labels: Dict[str, List[np.ndarray]] = defaultdict(list)

        for batch_idx, batch in enumerate(dataset):
            if max_batches is not None and batch_idx >= max_batches:
                break
            if isinstance(batch, (tuple, list)):
                batch_x = batch[0]
                batch_y = batch[1] if len(batch) > 1 else None
            else:
                batch_x = batch
                batch_y = None

            for k, v in batch_x.items():
                collected_features[k].append(_to_numpy(v))
            if isinstance(batch_y, Mapping):
                for k, v in batch_y.items():
                    collected_labels[k].append(_to_numpy(v))

        if not collected_features:
            empty_df = self._build_slot_summary_df({})
            return {
                "slot_summary": empty_df,
                "slot_outputs": {},
                "global_stats": {"num_samples": 0, "num_slots": 0},
            }

        merged_features = {k: np.concatenate(v, axis=0) for k, v in collected_features.items()}
        merged_labels = {k: np.concatenate(v, axis=0) for k, v in collected_labels.items()} if collected_labels else None
        return self.evaluate_samples(
            features=merged_features,
            labels=merged_labels,
            modes=modes,
            num_permutations=num_permutations,
            target_slot_ids=target_slot_ids,
            ctr_label_name=ctr_label_name,
            conversion_label_name=conversion_label_name,
        )

    def evaluate_paths(
        self,
        paths: Sequence[Sequence[Mapping[str, Any]]],
        modes: Sequence[str] = ("loo", "shapley"),
        exact_shapley_max_slots: int = 5,
        num_permutations: int = 16,
    ) -> Dict[str, Any]:
        """Path-level counterfactual rollout over multi-touch user journeys.

        Each path is an ordered list of exposure feature dicts ``[e_1, ..., e_T]``.
        Slot matching is performed on decoded real ``slot_id`` values so exposures
        and historical click sequences align even across separate featureMap spaces.
        """
        enabled_modes = {m.lower() for m in modes}
        rng = np.random.default_rng(self.seed)
        path_stats: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        total_path_value = 0.0

        def _extract_real_slot(step: Mapping[str, Any]) -> Optional[str]:
            val = int(_to_numpy(step[self.current_slot_name]).reshape(-1)[0])
            if val == 0:
                return None
            return self.decode_current_slot(val)

        def _evaluate_coalitions_for_path(
            path: Sequence[Mapping[str, Any]],
            coalitions: Sequence[frozenset[str]],
        ) -> Dict[frozenset[str], float]:
            unique_coals = list(dict.fromkeys(coalitions))
            all_step_dicts: List[Dict[str, np.ndarray]] = []
            coal_slices: Dict[frozenset[str], Tuple[int, int]] = {}

            path_all_slots = {s for s in (_extract_real_slot(st) for st in path) if s is not None}
            for coal in unique_coals:
                if not coal:
                    coal_slices[coal] = (0, 0)
                    continue
                removed_slots = path_all_slots - set(coal)
                start_idx = len(all_step_dicts)
                for step in path:
                    step_slot = _extract_real_slot(step)
                    if step_slot is None or step_slot not in coal:
                        continue
                    step_copy = {k: _to_numpy(v).copy() for k, v in step.items()}
                    if removed_slots and self.click_slot_seq_name in step_copy:
                        seq = step_copy[self.click_slot_seq_name]
                        flat = seq.reshape(-1)
                        keep_flat = np.array(
                            [
                                (int(raw_v) != 0) and (self.decode_history_slot(int(raw_v)) not in removed_slots)
                                for raw_v in flat
                            ],
                            dtype=bool,
                        )
                        keep = keep_flat.reshape(seq.shape)
                        step_copy[self.click_slot_seq_name] = np.where(keep, seq, 0)
                        if self.click_ts_seq_name in step_copy:
                            step_copy[self.click_ts_seq_name] = np.where(
                                keep, step_copy[self.click_ts_seq_name], 0
                            )
                    all_step_dicts.append(step_copy)
                coal_slices[coal] = (start_idx, len(all_step_dicts))

            results: Dict[frozenset[str], float] = {}
            if not all_step_dicts:
                return {c: 0.0 for c in unique_coals}

            keys = list(all_step_dicts[0].keys())
            batched: Dict[str, np.ndarray] = {}
            for k in keys:
                arrs = [d[k] if d[k].ndim >= 1 else d[k].reshape(1) for d in all_step_dicts]
                normalized = [a[0] if (a.ndim >= 2 and a.shape[0] == 1) else a for a in arrs]
                batched[k] = np.stack(normalized, axis=0)

            preds = self._predict_batch(batched, return_attention=False)["ctcvr_prob"].astype(np.float64)
            preds = np.clip(preds, 0.0, 1.0)

            for coal in unique_coals:
                s_idx, e_idx = coal_slices[coal]
                if e_idx <= s_idx:
                    results[coal] = 0.0
                else:
                    surv = float(np.prod(1.0 - preds[s_idx:e_idx]))
                    results[coal] = 1.0 - surv
            return results

        for path in paths:
            if not path:
                continue
            unique_slots = sorted({s for s in (_extract_real_slot(st) for st in path) if s is not None})
            if not unique_slots:
                continue
            full_set = frozenset(unique_slots)
            for st in path:
                st_slot = _extract_real_slot(st)
                if st_slot is not None:
                    path_stats[st_slot]["path_imp_cnt"] += 1.0
            for s in unique_slots:
                path_stats[s]["path_appear_cnt"] += 1.0

            needed_coalitions: List[frozenset[str]] = [full_set]
            if "loo" in enabled_modes:
                for s in unique_slots:
                    needed_coalitions.append(full_set - {s})

            exact_mode = "shapley" in enabled_modes and len(unique_slots) <= exact_shapley_max_slots
            mc_perms: List[List[str]] = []
            if "shapley" in enabled_modes:
                if exact_mode:
                    for r in range(len(unique_slots) + 1):
                        for comb in itertools.combinations(unique_slots, r):
                            needed_coalitions.append(frozenset(comb))
                else:
                    for _ in range(num_permutations):
                        order = rng.permutation(len(unique_slots))
                        perm = [unique_slots[int(idx_p)] for idx_p in order]
                        mc_perms.append(perm)
                        cur: set[str] = set()
                        for s in perm:
                            cur.add(s)
                            needed_coalitions.append(frozenset(cur))

            val_map = _evaluate_coalitions_for_path(path, needed_coalitions)
            v_full = val_map[full_set]
            total_path_value += v_full

            if "loo" in enabled_modes:
                for s in unique_slots:
                    path_stats[s]["path_loo_delta"] += v_full - val_map[full_set - {s}]

            if "shapley" in enabled_modes:
                n_s = len(unique_slots)
                if exact_mode:
                    n_fact = math.factorial(n_s)
                    for s in unique_slots:
                        others = [x for x in unique_slots if x != s]
                        phi = 0.0
                        for r in range(len(others) + 1):
                            weight = math.factorial(r) * math.factorial(n_s - r - 1) / float(n_fact)
                            for comb in itertools.combinations(others, r):
                                c_set = frozenset(comb)
                                phi += weight * (val_map[c_set | {s}] - val_map[c_set])
                        path_stats[s]["path_shapley"] += phi
                else:
                    inv_p = 1.0 / float(len(mc_perms))
                    for perm in mc_perms:
                        prev_v = 0.0
                        cur_set: set[str] = set()
                        for s in perm:
                            cur_set.add(s)
                            cur_v = val_map[frozenset(cur_set)]
                            path_stats[s]["path_shapley"] += (cur_v - prev_v) * inv_p
                            prev_v = cur_v

        rows = []
        for slot_id, rec in sorted(path_stats.items()):
            rows.append({
                "slot_id": str(slot_id),
                "path_appear_cnt": int(rec.get("path_appear_cnt", 0.0)),
                "path_imp_cnt": int(rec.get("path_imp_cnt", 0.0)),
                "path_loo_delta": float(rec.get("path_loo_delta", 0.0)),
                "path_shapley": float(rec.get("path_shapley", 0.0)),
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df["path_shapley_share"] = _normalize_share(df["path_shapley"].to_numpy())
            df["path_loo_share"] = _normalize_share(df["path_loo_delta"].to_numpy())
            df = df.sort_values("path_shapley", ascending=False).reset_index(drop=True)

        slot_outputs = self.extract_slot_output_map(df, score_col="path_shapley")
        return {
            "slot_summary": df,
            "slot_outputs": slot_outputs,
            "global_stats": {
                "num_paths": int(len(paths)),
                "num_slots": int(len(df)),
                "decoded_with_featuremap": self.feature_map_decoder is not None,
                "total_path_conversion_value": float(total_path_value),
                "total_path_shapley": float(df["path_shapley"].sum()) if not df.empty else 0.0,
                "total_path_loo_delta": float(df["path_loo_delta"].sum()) if not df.empty else 0.0,
            },
        }

    @staticmethod
    def extract_slot_output_map(
        slot_df: pd.DataFrame,
        score_col: str = "esmm_total_shapley",
    ) -> Dict[str, float]:
        """Extract clean ordered ``{real_slot_id: output_score}`` dict for comparison."""
        if slot_df.empty or score_col not in slot_df.columns:
            return {}
        ordered = slot_df.sort_values(score_col, ascending=False)
        return {
            str(row["slot_id"]): float(row[score_col])
            for _, row in ordered.iterrows()
        }

    @staticmethod
    def _build_slot_summary_df(stats: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
        columns = [
            "slot_id",
            "imp_cnt",
            "click_cnt",
            "last_touch_conv_cnt",
            "history_appear_cnt",
            "baseline_ctcvr_sum",
            "direct_ctcvr_credit",
            "direct_ctr_credit",
            "direct_cvr_credit",
            "loo_delta_ctcvr",
            "loo_delta_cvr",
            "loo_delta_ctr",
            "loo_mean_delta_ctcvr",
            "shapley_assist_ctcvr",
            "shapley_assist_cvr",
            "shapley_assist_ctr",
            "esmm_total_shapley",
            "esmm_total_loo",
            "attn_weight_sum",
            "attn_lift_credit",
            "esmm_shapley_share",
            "esmm_loo_share",
        ]
        if not stats:
            return pd.DataFrame(columns=columns)

        rows = []
        for slot_id, rec in sorted(stats.items()):
            hist_cnt = float(rec.get("history_appear_cnt", 0.0))
            direct_ctcvr = float(rec.get("direct_ctcvr_credit", 0.0))
            shapley_assist = float(rec.get("shapley_assist_ctcvr", 0.0))
            loo_delta = float(rec.get("loo_delta_ctcvr", 0.0))
            rows.append({
                "slot_id": str(slot_id),
                "imp_cnt": int(rec.get("imp_cnt", 0.0)),
                "click_cnt": float(rec.get("click_cnt", 0.0)),
                "last_touch_conv_cnt": float(rec.get("last_touch_conv_cnt", 0.0)),
                "history_appear_cnt": int(hist_cnt),
                "baseline_ctcvr_sum": float(rec.get("baseline_ctcvr_sum", 0.0)),
                "direct_ctcvr_credit": direct_ctcvr,
                "direct_ctr_credit": float(rec.get("direct_ctr_credit", 0.0)),
                "direct_cvr_credit": float(rec.get("direct_cvr_credit", 0.0)),
                "loo_delta_ctcvr": loo_delta,
                "loo_delta_cvr": float(rec.get("loo_delta_cvr", 0.0)),
                "loo_delta_ctr": float(rec.get("loo_delta_ctr", 0.0)),
                "loo_mean_delta_ctcvr": loo_delta / hist_cnt if hist_cnt > 0 else 0.0,
                "shapley_assist_ctcvr": shapley_assist,
                "shapley_assist_cvr": float(rec.get("shapley_assist_cvr", 0.0)),
                "shapley_assist_ctr": float(rec.get("shapley_assist_ctr", 0.0)),
                "esmm_total_shapley": direct_ctcvr + shapley_assist,
                "esmm_total_loo": direct_ctcvr + loo_delta,
                "attn_weight_sum": float(rec.get("attn_weight_sum", 0.0)),
                "attn_lift_credit": float(rec.get("attn_lift_credit", 0.0)),
            })

        df = pd.DataFrame(rows)
        df["esmm_shapley_share"] = _normalize_share(df["esmm_total_shapley"].to_numpy())
        df["esmm_loo_share"] = _normalize_share(df["esmm_total_loo"].to_numpy())
        df = df.sort_values("esmm_total_shapley", ascending=False).reset_index(drop=True)
        return df


def load_attribution_shapley(
    source: Union[str, Path, Mapping[Any, float], pd.DataFrame],
    slot_col: str = "slot_id",
    value_col: str = "shapley_value",
) -> pd.DataFrame:
    """Load external attribution Shapley table into standardized DataFrame(slot_id: str, attr_shapley)."""
    if isinstance(source, pd.DataFrame):
        df = source[[slot_col, value_col]].copy()
    elif isinstance(source, Mapping):
        df = pd.DataFrame(
            [{"slot_id": str(k).strip(), "attr_shapley": float(v)} for k, v in source.items()]
        )
        return df
    else:
        path = Path(source)
        if path.suffix.lower() == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                return pd.DataFrame(
                    [{"slot_id": str(k).strip(), "attr_shapley": float(v)} for k, v in raw.items()]
                )
            df = pd.DataFrame(raw)[[slot_col, value_col]].copy()
        else:
            df = pd.read_csv(path, dtype={slot_col: str})[[slot_col, value_col]].copy()

    df = df.rename(columns={slot_col: "slot_id", value_col: "attr_shapley"})
    df["slot_id"] = df["slot_id"].astype(str).str.strip()
    df["attr_shapley"] = df["attr_shapley"].astype(np.float64)
    return df.groupby("slot_id", as_index=False)["attr_shapley"].sum()


def compare_with_attribution_shapley(
    esmm_slot_df: pd.DataFrame,
    attribution_shapley: Union[str, Path, Mapping[Any, float], pd.DataFrame],
    esmm_score_cols: Optional[Sequence[str]] = None,
    slot_col: str = "slot_id",
    attr_value_col: str = "shapley_value",
    top_k_list: Sequence[int] = (5, 10, 20),
    num_buckets: int = 5,
) -> Dict[str, Any]:
    """Compare ESMM counterfactual slot credits against external attribution Shapley values."""
    attr_df = load_attribution_shapley(
        attribution_shapley, slot_col=slot_col, value_col=attr_value_col
    )
    if esmm_slot_df.empty or attr_df.empty:
        return {
            "aligned_slot_count": 0,
            "coverage_vs_attribution": 0.0,
            "metrics_by_column": {},
            "merged_df": pd.DataFrame(),
        }

    left_df = esmm_slot_df.copy()
    left_df["slot_id"] = left_df["slot_id"].astype(str).str.strip()
    merged = pd.merge(left_df, attr_df, on="slot_id", how="inner")
    if merged.empty:
        return {
            "aligned_slot_count": 0,
            "coverage_vs_attribution": 0.0,
            "metrics_by_column": {},
            "merged_df": merged,
        }

    merged["attr_shapley_share"] = _normalize_share(merged["attr_shapley"].to_numpy())

    if esmm_score_cols is None:
        candidate_cols = [
            "esmm_total_shapley",
            "shapley_assist_ctcvr",
            "esmm_total_loo",
            "loo_delta_ctcvr",
            "attn_lift_credit",
            "path_shapley",
            "path_loo_delta",
        ]
        esmm_score_cols = [c for c in candidate_cols if c in merged.columns]

    attr_vals = merged["attr_shapley"].to_numpy(dtype=np.float64)
    attr_share = merged["attr_shapley_share"].to_numpy(dtype=np.float64)
    metrics_by_col: Dict[str, Dict[str, Any]] = {}

    for col in esmm_score_cols:
        if col not in merged.columns:
            continue
        esmm_vals = merged[col].to_numpy(dtype=np.float64)
        esmm_share = _normalize_share(esmm_vals)

        top_k_overlap = {}
        for k in top_k_list:
            eff_k = min(int(k), len(merged))
            if eff_k <= 0:
                continue
            top_attr = set(merged.nlargest(eff_k, "attr_shapley")["slot_id"].tolist())
            top_esmm = set(merged.nlargest(eff_k, col)["slot_id"].tolist())
            top_k_overlap[f"top_{k}"] = float(len(top_attr & top_esmm) / float(eff_k))

        bucket_stats = []
        is_monotonic = None
        if len(merged) >= 2:
            eff_buckets = min(int(num_buckets), len(merged))
            order = np.argsort(attr_vals)
            splits = np.array_split(order, eff_buckets)
            bucket_means = []
            for b_idx, b_rows in enumerate(splits):
                if len(b_rows) == 0:
                    continue
                b_attr_mean = float(np.mean(attr_vals[b_rows]))
                b_esmm_mean = float(np.mean(esmm_vals[b_rows]))
                bucket_means.append(b_esmm_mean)
                bucket_stats.append({
                    "bucket": b_idx,
                    "count": int(len(b_rows)),
                    "attr_shapley_mean": b_attr_mean,
                    "esmm_score_mean": b_esmm_mean,
                })
            if len(bucket_means) >= 2:
                is_monotonic = bool(
                    all(bucket_means[j] <= bucket_means[j + 1] + 1e-12 for j in range(len(bucket_means) - 1))
                )

        metrics_by_col[col] = {
            "spearman": _spearman_corr(attr_vals, esmm_vals),
            "kendall_tau": _kendall_tau_b(attr_vals, esmm_vals),
            "pearson": _pearson_corr(attr_vals, esmm_vals),
            "cosine_similarity": _cosine_similarity(attr_vals, esmm_vals),
            "share_mae": float(np.mean(np.abs(attr_share - esmm_share))),
            "share_l1": float(np.sum(np.abs(attr_share - esmm_share))),
            "top_k_overlap": top_k_overlap,
            "bucket_monotonic": is_monotonic,
            "bucket_stats": bucket_stats,
        }

    return {
        "aligned_slot_count": int(len(merged)),
        "coverage_vs_attribution": float(len(merged) / float(len(attr_df))),
        "metrics_by_column": metrics_by_col,
        "merged_df": merged,
    }
