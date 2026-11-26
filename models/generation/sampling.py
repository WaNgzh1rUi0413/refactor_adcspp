"""生成/采样逻辑：条件生成 + classifier-free guidance + VAE 解码"""

import logging
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf


class GenerationSampler:
    """封装生成/采样逻辑：条件生成 + classifier-free guidance + VAE 解码"""

    def __init__(self, model: "GenerationModel"):
        self.model = model

    def _idx_to_value(self, col: str, idx: int) -> str:
        model = self.model
        if col not in model.vocab_items:
            raise ValueError(f"Invalid column: {col}")
        items = model.vocab_items[col]
        if 0 <= idx < len(items):
            return str(items[idx])
        if len(items) == 0:
            return ""
        return str(np.random.choice(items, p=model.vocab_prob[col]))

    def generate(self, n: int, conditions: Dict[str, Any] = None,
                 guidance_scale: float = None) -> pd.DataFrame:
        """生成流量数据 — 支持条件生成和 classifier-free guidance

        Args:
            n: 生成数量
            conditions: 条件字典，支持所有条件字段，包括 dow/hour
            guidance_scale: classifier-free guidance 强度，默认用 model.guidance_scale
                           1.0 = 无引导，>1.0 = 增强条件影响
        """
        model = self.model
        guidance_scale = guidance_scale or model.guidance_scale
        conditions = conditions or {}

        cond_col_order = getattr(model, '_cond_col_order', [])
        allocation, cond_distributions = self._allocate_time_conditions(
            n, conditions
        )
        cond_inputs_all, combo_meta = self._build_condition_tensors(
            allocation, cond_col_order, conditions, cond_distributions
        )

        if not combo_meta:
            raise ValueError("No records to generate")

        z_all = self._sample_latent(total_count=sum(allocation.values()),
                                    cond_inputs_all=cond_inputs_all,
                                    guidance_scale=guidance_scale)

        parts = self._decode_by_combo(z_all, cond_inputs_all, combo_meta, cond_col_order)

        if not parts:
            raise ValueError("No records generated")
        return pd.concat(parts, ignore_index=True)

    def _get_time_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取训练集 dow/hour 数组，缺省时返回零数组"""
        model = self.model
        dow_all_train = model._trainer._dow_all  # pylint: disable=W0212
        hour_all_train = model._trainer._hour_all  # pylint: disable=W0212
        if dow_all_train is None or hour_all_train is None:
            return np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.int32)
        return dow_all_train, hour_all_train

    def _allocate_time_conditions(
            self, n: int, conditions: Dict[str, Any],
    ) -> Tuple[Dict, Dict]:
        """Allocate (dow, hour) combos and build categorical condition distributions."""
        from collections import Counter as _Ctr

        dow_all_train, hour_all_train = self._get_time_arrays()
        combo_counts = {}
        for d, h in zip(dow_all_train, hour_all_train):
            key = (int(d), int(h))
            combo_counts[key] = combo_counts.get(key, 0) + 1
        total_train = len(dow_all_train)

        allocation = self._resolve_allocation(combo_counts, total_train, n, conditions)

        logging.info("[Generate] %d (dow,hour) combos allocated, sum=%d, dow=%s, hour=%s",
                     len(allocation), sum(allocation.values()),
                     conditions.get("dow"), conditions.get("hour"))

        cond_distributions = self._build_cond_distributions(conditions)

        return allocation, cond_distributions

    def _resolve_allocation(self, combo_counts, total_train, n, conditions):
        """根据条件确定 (dow, hour) 分配方案"""
        cond_dow = conditions.get("dow")
        cond_hour = conditions.get("hour")

        if cond_dow is not None and cond_hour is not None:
            return {(int(cond_dow), int(cond_hour)): n}
        if cond_dow is not None:
            return self._filter_combo_by_dow(combo_counts, int(cond_dow), n)
        if cond_hour is not None:
            return self._filter_combo_by_hour(combo_counts, int(cond_hour), n)
        return {
            (d, h): int(round(cnt / total_train * n))
            for (d, h), cnt in combo_counts.items()
        }

    def _build_cond_distributions(self, conditions: Dict[str, Any]) -> Dict:
        """构建非条件列的采样分布"""
        from collections import Counter as _Ctr

        cond_distributions = {}
        cond_col_order = getattr(self.model, '_cond_col_order', [])
        cond_tr_data = getattr(self.model, '_cond_tr_data', {})
        for ck in cond_col_order:
            if ck in conditions:
                continue
            if ck in cond_tr_data:
                val_counts = _Ctr(cond_tr_data[ck].tolist())
                items_list = [x[0] for x in val_counts.most_common()]
                probs_arr = np.array([x[1] for x in val_counts.most_common()], dtype=np.float64)
                probs_arr = probs_arr / probs_arr.sum()
                cond_distributions[ck] = (items_list, probs_arr)
            else:
                probs = self.model.vocab_prob.get(ck)
                items = self.model.vocab_items.get(ck, [])
                if probs is not None and len(items) > 0:
                    cond_distributions[ck] = (np.arange(len(items)), probs)
        return cond_distributions

    @staticmethod
    def _filter_combo_by_dow(combo_counts, dow_val, n):
        filtered = {(d, h): cnt for (d, h), cnt in combo_counts.items() if d == dow_val}
        if not filtered:
            logging.warning("[Generate] dow=%d not found in training data, using uniform hour allocation", dow_val)
            filtered = {(dow_val, h): 1 for h in range(24)}
        total_filtered = sum(filtered.values())
        return {(d, h): int(round(cnt / total_filtered * n)) for (d, h), cnt in filtered.items()}

    @staticmethod
    def _filter_combo_by_hour(combo_counts, hour_val, n):
        filtered = {(d, h): cnt for (d, h), cnt in combo_counts.items() if h == hour_val}
        if not filtered:
            logging.warning("[Generate] hour=%d not found in training data, using uniform dow allocation", hour_val)
            filtered = {(d, hour_val): 1 for d in range(7)}
        total_filtered = sum(filtered.values())
        return {(d, h): int(round(cnt / total_filtered * n)) for (d, h), cnt in filtered.items()}

    def _build_condition_tensors(
            self, allocation: Dict, cond_col_order: List[str],
            conditions: Dict[str, Any], cond_distributions: Dict,
    ) -> Tuple[Dict[str, tf.Tensor], List]:
        """Build tf.Tensor condition inputs from allocation and distributions."""
        dow_list = []
        hour_list = []
        cond_col_arrays = {ck: [] for ck in cond_col_order}
        combo_meta = []

        for (dow_val, hour_val), count in allocation.items():
            if count <= 0:
                continue
            dow_list.append(tf.fill((count,), dow_val))
            hour_list.append(tf.fill((count,), hour_val))

            for ck in cond_col_order:
                if ck in conditions:
                    cond_col_arrays[ck].append(tf.fill((count,), conditions[ck]))
                else:
                    items, probs = cond_distributions[ck]
                    sampled_vals = np.random.choice(items, size=count, p=probs).astype(np.int32)
                    cond_col_arrays[ck].append(tf.constant(sampled_vals))

            combo_meta.append((dow_val, hour_val, count))

        dow_all = tf.concat(dow_list, axis=0)
        hour_all = tf.concat(hour_list, axis=0)
        cond_inputs_all = {"dow": dow_all, "hour": hour_all}
        for ck in cond_col_order:
            cond_inputs_all[ck] = tf.concat(cond_col_arrays[ck], axis=0)

        return cond_inputs_all, combo_meta

    def _sample_latent(self, total_count: int,
                       cond_inputs_all: Dict[str, tf.Tensor],
                       guidance_scale: float) -> tf.Tensor:
        """采样隐向量并执行 DDPM 反向去噪 + z 反归一化"""
        model = self.model
        z_all = tf.random.normal((total_count, model.z_dim), dtype=tf.float32)

        cond_mask_all = model.build_ones_mask(cond_inputs_all)
        z_all = model.ddpm_reverse_sample(
            z_all, cond_inputs_all, cond_mask_all, guidance_scale
        )

        if hasattr(model, '_z_mean') and hasattr(model, '_z_std'):
            z_all = z_all * tf.constant(model.z_std, dtype=tf.float32) + tf.constant(
                model.z_mean, dtype=tf.float32
            )
            logging.info("[Z_DENORM] z after denorm: mean=%.4f, std=%.4f",
                         float(tf.reduce_mean(z_all).numpy()), float(tf.math.reduce_std(z_all).numpy()))
        return z_all

    def _decode_by_combo(self, z_all: tf.Tensor,
                         cond_inputs_all: Dict[str, tf.Tensor],
                         combo_meta: List, cond_col_order: List[str]) -> List[pd.DataFrame]:
        """按 (dow, hour) 组合分块解码"""
        parts = []
        offset = 0
        for dow_val, hour_val, count in combo_meta:
            z_part = z_all[offset:offset + count]
            cond_inputs_part = {"dow": tf.fill((count,), dow_val), "hour": tf.fill((count,), hour_val)}
            for ck in cond_col_order:
                cond_inputs_part[ck] = cond_inputs_all[ck][offset:offset + count]
            parts.append(self._decode_typed(z_part, cond_inputs_part))
            offset += count
        return parts

    def _decode_typed(self, z: tf.Tensor, condition_inputs: Dict[str, tf.Tensor]) -> pd.DataFrame:
        """解码生成的隐向量为 DataFrame（分批处理以避免OOM）"""
        model = self.model
        n_total = int(z.shape[0])
        sampled: Dict[str, List[str]] = {c: [] for c in model.core_model_cols}

        freq_sampled_cols, cond_col_set, skip_cols = self._prepare_decode_context()

        batch_size = getattr(model, 'vae_batch', 512)
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            z_batch = z[start:end]
            batch_size_actual = end - start

            cond_inputs_batch = self._slice_condition_batch(
                condition_inputs, start, end, n_total
            )
            logits = model.vae.decode(z_batch, cond_inputs_batch, training=False,
                                      skip_cols=skip_cols)
            self._sample_columns(sampled, model, logits, condition_inputs,
                                 batch_size_actual, start, end,
                                 freq_sampled_cols, cond_col_set)

        return self._finalize_dataframe(sampled, model)

    def _prepare_decode_context(self):
        """准备解码上下文信息"""
        model = self.model
        freq_sampled_cols = getattr(model, '_freq_sampled_cols', set())
        cond_col_set = set(getattr(model, '_cond_col_order', []))
        skip_cols = freq_sampled_cols | cond_col_set

        gen_cols = getattr(model, '_gen_cols', [])
        vae_col_temps = {}
        for c in gen_cols:
            if c in model.vocabs:
                cat_sz = len(model.vocab_items[c]) + 1
                vae_col_temps[c] = round(0.2 + 0.4 * math.log10(max(cat_sz, 2)), 3)

        logging.info("[DECODE_DEBUG] freq_sampled_cols=%s, cond_cols=%s",
                     freq_sampled_cols, cond_col_set)
        logging.info("[DECODE_DEBUG] VAE gen column temperatures (adaptive): %s",
                     vae_col_temps)
        return freq_sampled_cols, cond_col_set, skip_cols

    @staticmethod
    def _slice_condition_batch(condition_inputs, start, end, n_total):
        """按批次切片条件输入"""
        cond_inputs_batch = {}
        for ck, cv in condition_inputs.items():
            if isinstance(cv, tf.Tensor) and cv.shape.rank > 0 and cv.shape[0] == n_total:
                cond_inputs_batch[ck] = cv[start:end]
            else:
                cond_inputs_batch[ck] = cv
        return cond_inputs_batch

    def _sample_columns(self, sampled, model, logits, condition_inputs,
                        batch_size_actual, start, end,
                        freq_sampled_cols, cond_col_set):
        """对每列执行采样逻辑"""
        for c in model.core_model_cols:
            if c in freq_sampled_cols:
                self._sample_freq_col(sampled, model, c, batch_size_actual)
            elif c in cond_col_set:
                self._sample_cond_col(sampled, c, condition_inputs,
                                      batch_size_actual, start, end)
            elif c in logits:
                self._sample_logit_col(sampled, model, c, logits)

    def _sample_freq_col(self, sampled, model, col, batch_size_actual):
        """对频率采样列进行随机采样"""
        items = model.vocab_items.get(col, [])
        probs = model.vocab_prob.get(col)
        if items and probs is not None and len(items) > 0:
            sampled[col].extend(np.random.choice(items, size=batch_size_actual, p=probs).tolist())
        else:
            sampled[col].extend([""] * batch_size_actual)

    def _sample_cond_col(self, sampled, col, condition_inputs,
                         batch_size_actual, start, end):
        """对条件列进行采样"""
        cond_val_tensor = condition_inputs.get(col)
        if cond_val_tensor is None:
            sampled[col].extend([""] * batch_size_actual)
            return
        if isinstance(cond_val_tensor, tf.Tensor):
            vals = self._extract_cond_values(cond_val_tensor, batch_size_actual, start, end)
        else:
            vals = np.full(batch_size_actual, cond_val_tensor)
        for v in vals:
            sampled[col].append(self._idx_to_value(col, int(v)))

    @staticmethod
    def _extract_cond_values(tensor, batch_size_actual, start, end):
        """从条件张量中提取值"""
        if batch_size_actual == 1 and tensor.shape.rank == 0:
            return tensor.numpy()
        if tensor.shape.rank > 0:
            return tensor[start:end].numpy()
        return np.full(batch_size_actual, tensor.numpy())

    def _sample_logit_col(self, sampled, model, col, logits):
        """对 logits 列进行采样"""
        if hasattr(model, '_logit_bias') and col in model._logit_bias:  # pylint: disable=W0212
            bias_t = tf.constant(model._logit_bias[col], dtype=tf.float32)  # pylint: disable=W0212
            logits[col] = logits[col] + bias_t
        cat_size = logits[col].shape[-1]
        temp = 0.2 + 0.4 * math.log10(max(cat_size, 2))
        p = tf.nn.softmax(logits[col] / temp, axis=-1)
        idx = tf.random.categorical(tf.math.log(tf.clip_by_value(p, 1e-12, 1.0)), 1)
        idx_np = tf.squeeze(idx, axis=-1).numpy()
        sampled[col].extend([self._idx_to_value(col, int(t)) for t in idx_np])

    @staticmethod
    def _finalize_dataframe(sampled, model) -> pd.DataFrame:
        """构建最终 DataFrame 并补齐缺失列"""
        out = pd.DataFrame(sampled)
        for c in model.schema:
            if c not in out.columns:
                out[c] = ""
        logging.info("[DECODE_DEBUG] Generated row count=%d", len(out))
        for c in model.schema:
            empty_count = (out[c] == "").sum() if out[c].dtype == object else 0
            sample_vals = [type(v).__name__ for v in out[c].head(3)]
            logging.info("[DECODE_DEBUG]   %s: empty=%d/%d, sample=%s",
                         c, empty_count, len(out), sample_vals)
        return out[model.schema]
