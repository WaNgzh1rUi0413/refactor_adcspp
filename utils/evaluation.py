"""评估指标：分布比较 + 排序评估"""

import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from metrics.metric_funcs.distribution_metric_funcs import get_metric_calculator as _get_metric_calculator

_DEFAULT_GENERATIVE_METRICS = [
    {"type": "js_divergence", "name": "JS"},
    {"type": "tv_distance", "name": "TV"},
    {"type": "ks_stat", "name": "KS"},
]


def evaluate_distributions(
        real_df: pd.DataFrame,
        gen_df: pd.DataFrame,
        columns: List[str],
        metrics: Optional[List[dict]] = None,
) -> pd.DataFrame:
    """评估分布指标（JS散度、TV距离、KS统计量等）"""
    if metrics is None:
        metrics = _DEFAULT_GENERATIVE_METRICS
    n = min(len(real_df), len(gen_df))
    sample_n = min(n, 100_000)
    rows = []
    sample_indices = np.random.choice(n, size=sample_n, replace=False)
    for col in columns:
        if col not in real_df.columns or col not in gen_df.columns:
            logging.debug("Column %s missing in real or gen df, skipped", col)
            continue
        y_true = real_df[col].iloc[sample_indices].values
        y_pred = gen_df[col].iloc[sample_indices].values
        col_metrics = _calc_metrics(y_true, y_pred, metrics, col)
        rows.append({"feature": col, **col_metrics})
    return pd.DataFrame(rows)


def _calc_metrics(y_true, y_pred, metrics, col_name):
    """计算单列的所有指标"""
    col_metrics = {}
    for metric in metrics:
        tag = metric["type"]
        name = metric["name"]
        try:
            calc_func = _get_metric_calculator(tag)
            value = calc_func(y_true, y_pred)
            col_metrics[name] = round(value, 6) if isinstance(value, float) else value
        except Exception as e:
            logging.warning("Failed to calculate %s for %s: %s", name, col_name, e)
            col_metrics[name] = None
    return col_metrics


def evaluate_ranking_metrics(
        real_df: pd.DataFrame,
        gen_df: pd.DataFrame,
        id_col: str = "slot_id",
        k: int = 20,
        reverse_map: dict = None,
        output_path: str = None,
) -> dict:
    """
    针对指定列的排序评估指标
    - Top-K 命中率
    - Spearman 秩相关
    - Kendall τ
    - NDCG@K
    - Top-K 曝光量比值
    """
    if id_col not in real_df.columns or id_col not in gen_df.columns:
        logging.warning("Column %s not found for ranking evaluation", id_col)
        return {}

    real_ids = _to_str_array(real_df[id_col].values)
    gen_ids = _to_str_array(gen_df[id_col].values)

    if reverse_map and id_col in reverse_map:
        real_ids = _apply_reverse_map(real_ids, reverse_map[id_col])
        gen_ids = _apply_reverse_map(gen_ids, reverse_map[id_col])

    real_counts, gen_counts = _count_ids(real_ids), _count_ids(gen_ids)
    real_sorted = sorted(real_counts.items(), key=lambda x: x[1], reverse=True)
    gen_sorted = sorted(gen_counts.items(), key=lambda x: x[1], reverse=True)

    _log_top_k_comparison(k, id_col, real_sorted, gen_sorted)

    if output_path:
        _save_top_k_csv(output_path, k, id_col, real_sorted, gen_sorted)

    return _calc_ranking_metrics(id_col, real_ids, gen_ids)


def _to_str_array(arr):
    """将数组转为 str 类型"""
    if len(arr) > 0 and isinstance(arr[0], bytes):
        return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in arr])
    return np.array([str(v) for v in arr])


def _apply_reverse_map(arr, rev_map):
    """应用 reverse_map 转换 ID"""
    if rev_map is None:
        return arr
    result = []
    for v in arr:
        s = str(v)
        if s.startswith("b'") and s.endswith("'"):
            key = int(s[2:-1])
        else:
            try:
                key = int(float(s))
            except (ValueError, TypeError):
                result.append(str(v))
                continue
        result.append(str(rev_map.get(key, str(v))))
    return np.array(result)


def _count_ids(ids):
    """统计 ID 出现次数"""
    counts = {}
    for id_ in ids:
        counts[id_] = counts.get(id_, 0) + 1
    return counts


def _log_top_k_comparison(k, id_col, real_sorted, gen_sorted):
    """打印 Top-K 对比日志"""
    real_total = sum(cnt for _, cnt in real_sorted)
    gen_total = sum(cnt for _, cnt in gen_sorted)
    logging.info("Top %d %s exposure comparison (real total=%d, gen total=%d):",
                 k, id_col, real_total, gen_total)
    logging.info("%-20s %-15s %-10s | %-20s %-15s %-10s",
                 "real_value", "count", "ratio", "gen_value", "count", "ratio")
    for i in range(min(k, len(real_sorted), len(gen_sorted))):
        real_id, real_cnt = real_sorted[i]
        gen_id, gen_cnt = gen_sorted[i]
        logging.info("%-20s %-15d %-10.4f | %-20s %-15d %-10.4f",
                     real_id, real_cnt, real_cnt / real_total, gen_id, gen_cnt, gen_total)


def _save_top_k_csv(output_path, k, id_col, real_sorted, gen_sorted):
    """保存 Top-K 曝光对比到 CSV"""
    csv_data = []
    max_rows = max(k, len(real_sorted), len(gen_sorted))
    for i in range(max_rows):
        row = {}
        if i < len(real_sorted):
            row[f"real_{id_col}"] = real_sorted[i][0]
            row["real_count"] = real_sorted[i][1]
            row["real_ratio"] = real_sorted[i][1] / sum(c for _, c in real_sorted)
        if i < len(gen_sorted):
            row[f"gen_{id_col}"] = gen_sorted[i][0]
            row["gen_count"] = gen_sorted[i][1]
            row["gen_ratio"] = gen_sorted[i][1] / sum(c for _, c in gen_sorted)
        csv_data.append(row)
    pd.DataFrame(csv_data).to_csv(output_path, index=False)
    logging.info("Saved top-%d %s exposure to %s", k, id_col, output_path)


def _calc_ranking_metrics(id_col, real_ids, gen_ids):
    """计算所有排序指标"""
    calc_funcs = {
        "TopK_HitRate": "top_k_hit_rate",
        "Spearman": "spearman_rank_corr",
        "Kendall": "kendall_tau",
        "NDCG@K": "ndcg_at_k",
        "TopK_Ratio": "top_k_exposure_ratio",
    }
    results = {}
    for metric_name, metric_type in calc_funcs.items():
        try:
            calc_func = _get_metric_calculator(metric_type)
            value = calc_func(real_ids, gen_ids)
            results[f"{id_col}_{metric_name}"] = round(value, 6) if isinstance(value, float) else value
        except Exception as e:
            logging.warning("Failed to calculate %s for %s: %s", metric_name, id_col, e)
            results[f"{id_col}_{metric_name}"] = None
    return results
