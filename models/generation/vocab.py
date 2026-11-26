"""词表构建与数据编码：流式构建 vocab、编码数据集"""

import logging
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf


class VocabBuilder:
    """管理 GenerationModel 的词表构建、编码与 artifact 管理"""

    def __init__(self, vocabs=None, oov_idx=None, vocab_items=None, vocab_prob=None):
        self.vocabs: Dict[str, Dict[str, int]] = vocabs or {}
        self.oov_idx: Dict[str, int] = oov_idx or {}
        self.vocab_items: Dict[str, List[str]] = vocab_items or {}
        self.vocab_prob: Dict[str, np.ndarray] = vocab_prob or {}

    def cat_to_idx(self, col: str, value: Any) -> int:
        if pd.isna(value):
            value = ""
        return self.vocabs[col].get(str(value), self.oov_idx.get(col, len(self.vocabs[col])))

    def idx_to_value(self, col: str, idx: int) -> str:
        items = self.vocab_items[col]
        if 0 <= idx < len(items):
            return str(items[idx])
        if len(items) == 0:
            return ""
        return str(np.random.choice(items, p=self.vocab_prob[col]))

    @staticmethod
    def build_vocab(series: pd.Series, topk: int) -> Tuple[Dict[str, int], int, List[str], np.ndarray]:
        vc = series.fillna("").astype(str).value_counts()
        items = vc.index.tolist()[:topk]
        vocab = {s: i for i, s in enumerate(items)}
        oov = len(items)
        probs = (vc.loc[items].values.astype(np.float64) + 1e-8) if items else np.array([1.0], dtype=np.float64)
        probs = probs / probs.sum()
        return vocab, oov, items, probs

    @staticmethod
    def build_vocab_from_counter(counter: Counter, topk: int) -> Tuple[Dict[str, int], int, List[str], np.ndarray]:
        most_common = counter.most_common(topk)
        items = [s for s, _ in most_common]
        freqs = np.array([c for _, c in most_common], dtype=np.float64) + 1e-8
        vocab = {s: i for i, s in enumerate(items)}
        oov = len(items)
        probs = freqs / freqs.sum()
        return vocab, oov, items, probs

    @staticmethod
    def stream_vocabs(dataset: tf.data.Dataset, cols: List[str], label: str = "dataset") -> Dict[str, Counter]:
        """流式遍历数据集，按列聚合 Counter，不构建完整 DataFrame"""
        logging.info("Streaming %s for vocab building (columns=%d)...", label, len(cols))

        col_set = set(cols)
        counters: Dict[str, Counter] = {c: Counter() for c in cols}
        total_rows = 0
        logged_first_batch = False

        batched_ds = dataset.batch(4096).prefetch(tf.data.AUTOTUNE)

        for batch in batched_ds:
            features = batch[0] if isinstance(batch, tuple) else batch
            if isinstance(features, dict):
                if not logged_first_batch:
                    logged_first_batch = True
                    VocabBuilder._log_first_batch(features, cols)

                for k, v in features.items():
                    if k not in col_set:
                        continue
                    v_np = v.numpy() if hasattr(v, 'numpy') else v
                    VocabBuilder._accumulate_counter(counters, k, v_np)

                batch_size = len(next(iter(features.values()))) if features else 0
            else:
                batch_size = 1

            total_rows += batch_size
            if total_rows % 1000000 < batch_size:
                logging.info("Streaming progress: %d rows from %s", total_rows, label)

        logging.info("Streamed %d rows from %s", total_rows, label)
        return counters

    @staticmethod
    def _log_first_batch(features: dict, cols: List[str]):
        """记录第一个 batch 的调试信息"""
        sample_keys = sorted(features.keys())
        logging.info("[STREAM_DEBUG] First batch keys (%d): %s", len(sample_keys), sample_keys)
        for k in sorted(cols):
            if k not in features:
                logging.info("[STREAM_DEBUG]   %s: NOT IN features dict", k)
                continue
            v_np = features[k].numpy() if hasattr(features[k], 'numpy') else features[k]
            if isinstance(v_np, np.ndarray) and v_np.size > 0:
                logging.info("[STREAM_DEBUG]   %s: dtype=%s, shape=%s, sample=%s",
                             k, v_np.dtype, v_np.shape, v_np.flat[:3])
            else:
                logging.info("[STREAM_DEBUG]   %s: type=%s, value=%s", k, type(v_np).__name__, v_np)

    @staticmethod
    def _accumulate_counter(counters: Dict[str, Counter], key: str, v_np):
        """将一个特征值累加到对应列的 Counter 中"""
        if not isinstance(v_np, np.ndarray):
            counters[key][str(v_np)] += 1
            return
        if v_np.ndim == 0:
            counters[key][str(v_np.item())] += 1
            return
        if v_np.dtype.kind in ('O', 'S', 'U'):
            VocabBuilder._accumulate_str_counter(counters, key, v_np)
        else:
            for val, cnt in zip(*np.unique(v_np, return_counts=True)):
                counters[key][str(val)] += int(cnt)

    @staticmethod
    def _accumulate_str_counter(counters: Dict[str, Counter], key: str, v_np):
        """累加字符串类型特征到 Counter"""
        s = pd.Series(v_np)
        if len(s) > 0 and isinstance(s.iloc[0], bytes):
            s = s.str.decode('utf-8', errors='replace')
        else:
            s = s.astype(str)
        for val, cnt in s.value_counts().items():
            counters[key][val] += int(cnt)

    def encode_dataset(
            self,
            dataset: tf.data.Dataset,
            core_model_cols: List[str],
            id_sampling: Dict[str, str],
            label: str = "dataset",
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """流式编码数据集为 {col: int_array}, dow_array, hour_array"""
        from .timestamp_utils import parse_dow_hour_vec

        logging.info("Encoding %s to integer arrays...", label)

        freq_sampled_cols = {k for k, v in id_sampling.items() if v == "frequency"}
        encode_cols = [c for c in core_model_cols if c in self.vocabs and c not in freq_sampled_cols]
        col_chunks = {c: [] for c in encode_cols}
        dow_chunks = []
        hour_chunks = []
        total_rows = 0

        batched_ds = dataset.batch(4096).prefetch(tf.data.AUTOTUNE)

        for batch in batched_ds:
            features = batch[0] if isinstance(batch, tuple) else batch
            if not isinstance(features, dict):
                continue

            dow_batch, hour_batch = self._extract_time_batch(features)
            dow_chunks.append(dow_batch)
            hour_chunks.append(hour_batch)

            self._encode_batch_columns(features, encode_cols, col_chunks)

            total_rows += len(dow_batch)
            if total_rows % 1000000 < 4096:
                logging.info("Encoding progress: %d rows from %s", total_rows, label)

        encoded_cols = {c: np.concatenate(chunks) for c, chunks in col_chunks.items() if chunks}
        dow_all = np.concatenate(dow_chunks) if dow_chunks else np.zeros(0, dtype=np.int32)
        hour_all = np.concatenate(hour_chunks) if hour_chunks else np.zeros(0, dtype=np.int32)

        logging.info("Encoded %d rows from %s", total_rows, label)
        return encoded_cols, dow_all, hour_all

    @staticmethod
    def _extract_time_batch(features: dict) -> Tuple[np.ndarray, np.ndarray]:
        """从 batch 中提取 dow/hour 数组"""
        from .timestamp_utils import parse_dow_hour_vec

        if "sim_timestamp" in features:
            ts_np = features["sim_timestamp"].numpy()
            if ts_np.dtype.kind in ('O', 'S', 'U'):
                ts_np = pd.Series(ts_np).astype(str).values
            return parse_dow_hour_vec(ts_np.astype(str))

        batch_size = len(next(iter(features.values()))) if features else 0
        return np.zeros(batch_size, dtype=np.int32), np.zeros(batch_size, dtype=np.int32)

    def _encode_batch_columns(self, features: dict, encode_cols: List[str],
                              col_chunks: Dict[str, list]):
        """对单个 batch 的指定列进行编码"""
        for c in encode_cols:
            if c not in features:
                continue
            v_np = features[c].numpy()
            v_np = self._decode_str_column(v_np)
            vocab = self.vocabs[c]
            oov = self.oov_idx[c]
            str_arr = v_np.astype(str)
            unique_vals, inv_idx = np.unique(str_arr, return_inverse=True)
            unique_mapped = np.array([vocab.get(v, oov) for v in unique_vals], dtype=np.int32)
            col_chunks[c].append(unique_mapped[inv_idx])

    @staticmethod
    def _decode_str_column(v_np):
        """将 bytes/Object 类型的列解码为 str 数组"""
        if v_np.dtype.kind in ('O', 'S', 'U'):
            s = pd.Series(v_np)
            if len(s) > 0 and isinstance(s.iloc[0], bytes):
                return s.str.decode('utf-8', errors='replace').values
            return s.astype(str).values
        return v_np

    def prepare_df_for_vae(self, df: pd.DataFrame, core_model_cols: List[str],
                           id_sampling: Dict[str, str]) -> Dict[str, np.ndarray]:
        """将 DataFrame 转换为 VAE 训练所需的格式 — 向量化加速"""
        from .timestamp_utils import parse_dow_hour_vec

        freq_sampled_cols = {k for k, v in id_sampling.items() if v == "frequency"}
        encoded_cols = {}
        for c in core_model_cols:
            if c in freq_sampled_cols:
                continue
            if c in self.vocabs:
                vocab = self.vocabs[c]
                oov = self.oov_idx[c]
                str_series = df[c].astype(str)
                encoded_cols[c] = str_series.map(vocab).fillna(oov).astype(np.int32).values

        if "sim_timestamp" in df.columns:
            raw_ts = df["sim_timestamp"].astype(str).values
            dow_arr, hour_arr = parse_dow_hour_vec(raw_ts)
        else:
            dow_arr = np.zeros(len(df), dtype=np.int32)
            hour_arr = np.zeros(len(df), dtype=np.int32)
        result = {c: encoded_cols[c] for c in encoded_cols.keys()}
        result["dow"] = dow_arr
        result["hour"] = hour_arr
        return result

    @staticmethod
    def collect_dataset_to_df(dataset: tf.data.Dataset, label: str = "dataset") -> pd.DataFrame:
        """将 tf.data.Dataset 收集为 DataFrame（仅用于 valid/test 等小数据集）"""
        logging.info("Collecting data from %s...", label)

        batched_ds = dataset.batch(4096).prefetch(tf.data.AUTOTUNE)

        all_data = {}
        total_rows = 0

        for batch in batched_ds:
            features = batch[0] if isinstance(batch, tuple) else batch
            if isinstance(features, dict):
                VocabBuilder._collect_dict_features(all_data, features)
                batch_size = len(next(iter(features.values()))) if features else 0
            else:
                VocabBuilder._collect_raw_features(all_data, features)
                batch_size = 1

            total_rows += batch_size
            if total_rows % 1000000 < batch_size:
                logging.info("Collecting progress: %d rows from %s", total_rows, label)

        VocabBuilder._flatten_collected_data(all_data)

        df = pd.DataFrame(all_data)
        logging.info("Collected %d rows from %s", len(df), label)
        return df

    @staticmethod
    def _collect_dict_features(all_data: dict, features: dict):
        """将 dict 类型的 features 收集到 all_data"""
        for k, v in features.items():
            v_np = v.numpy() if hasattr(v, 'numpy') else v
            if k not in all_data:
                all_data[k] = []
            if isinstance(v_np, np.ndarray):
                VocabBuilder._collect_ndarray_value(all_data, k, v_np)
            else:
                if isinstance(v_np, bytes):
                    v_np = v_np.decode("utf-8", errors="ignore")
                all_data[k].append(v_np)

    @staticmethod
    def _collect_ndarray_value(all_data: dict, key: str, v_np):
        """收集一个 ndarray 值到 all_data"""
        if v_np.ndim == 0:
            all_data[key].append(v_np.item())
        elif v_np.dtype.kind in ('O', 'S', 'U'):
            s = pd.Series(v_np)
            if len(s) > 0 and isinstance(s.iloc[0], bytes):
                decoded = s.str.decode('utf-8', errors='replace').values
            else:
                decoded = s.astype(str).values
            all_data[key].append(decoded)
        else:
            all_data[key].append(v_np)

    @staticmethod
    def _collect_raw_features(all_data: dict, features):
        """收集非 dict 类型的 features"""
        if 'features' not in all_data:
            all_data['features'] = []
        features_np = features.numpy() if hasattr(features, 'numpy') else features
        if isinstance(features_np, bytes):
            features_np = features_np.decode("utf-8", errors="ignore")
        all_data['features'].append(features_np)

    @staticmethod
    def _flatten_collected_data(all_data: dict):
        """将收集的列表数据展平为 numpy 数组"""
        for k in all_data:
            arr = all_data[k]
            if len(arr) == 0:
                continue
            if isinstance(arr[0], (str, bytes)):
                all_data[k] = np.array(arr, dtype=object)
            else:
                all_data[k] = np.concatenate(arr) if isinstance(arr[0], np.ndarray) and arr[0].ndim > 0 else np.array(
                    arr)

    def to_meta_dict(self) -> Dict[str, Any]:
        return {
            "vocabs": {k: {str(kk): int(vi) for kk, vi in v.items()} for k, v in self.vocabs.items()},
            "oov_idx": {k: int(v) for k, v in self.oov_idx.items()},
            "vocab_items": {k: [str(x) for x in v] for k, v in self.vocab_items.items()},
            "vocab_prob": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in self.vocab_prob.items()},
        }

    def restore_from_meta(self, meta: Dict[str, Any]) -> None:
        self.vocabs = {k: {str(kk): int(vi) for kk, vi in v.items()} for k, v in meta["vocabs"].items()}
        self.oov_idx = {k: int(v) for k, v in meta["oov_idx"].items()}
        self.vocab_items = {k: list(v) for k, v in meta["vocab_items"].items()}
        self.vocab_prob = {k: np.asarray(v, dtype=np.float64) for k, v in meta["vocab_prob"].items()}
