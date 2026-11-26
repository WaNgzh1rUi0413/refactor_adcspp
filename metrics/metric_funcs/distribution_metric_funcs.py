import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr, kendalltau


def top_k_hit_rate(real_ids, gen_ids, k=20):
    """
    Top-K 命中率：生成 Top-K ID 与真实 Top-K ID 的重合比例
    分母取 min(k, 实际unique数)，避免类别数 < k 时命中率被低估
    """
    real_ids = np.array(real_ids).flatten()
    gen_ids = np.array(gen_ids).flatten()
    real_counts = _count_by_id(real_ids)
    gen_counts = _count_by_id(gen_ids)
    real_sorted = sorted(real_counts.items(), key=lambda x: x[1], reverse=True)
    gen_sorted = sorted(gen_counts.items(), key=lambda x: x[1], reverse=True)
    real_top_k = set([id_ for id_, _ in real_sorted[:k]])
    gen_top_k = set([id_ for id_, _ in gen_sorted[:k]])
    denominator = min(k, len(real_top_k))
    if denominator == 0:
        return 0.0
    return len(real_top_k & gen_top_k) / denominator


def spearman_rank_corr(real_ids, gen_ids):
    """
    Spearman 秩相关：按曝光量排序后，真实 vs 生成 ID 排名的相关系数
    """
    real_ids = np.array(real_ids).flatten()
    gen_ids = np.array(gen_ids).flatten()
    real_counts = _count_by_id(real_ids)
    gen_counts = _count_by_id(gen_ids)
    all_ids = list(real_counts.keys() | gen_counts.keys())
    real_ranks = _get_ranks(real_counts, all_ids)
    gen_ranks = _get_ranks(gen_counts, all_ids)
    corr, _ = spearmanr(real_ranks, gen_ranks)
    return float(corr)


def kendall_tau(real_ids, gen_ids):
    """
    Kendall τ：对微小排名变化更稳健的排序相关系数
    """
    real_ids = np.array(real_ids).flatten()
    gen_ids = np.array(gen_ids).flatten()
    real_counts = _count_by_id(real_ids)
    gen_counts = _count_by_id(gen_ids)
    all_ids = list(real_counts.keys() | gen_counts.keys())
    real_ranks = _get_ranks(real_counts, all_ids)
    gen_ranks = _get_ranks(gen_counts, all_ids)
    tau, _ = kendalltau(real_ranks, gen_ranks)
    return float(tau)


def ndcg_at_k(real_ids, gen_ids, k=20):
    """
    NDCG@K：侧重头部排序正确性
    分母 IDCG 取 min(k, 实际unique数)，避免类别数 < k 时 NDCG 被低估
    """
    real_ids = np.array(real_ids).flatten()
    gen_ids = np.array(gen_ids).flatten()
    real_counts = _count_by_id(real_ids)
    gen_counts = _count_by_id(gen_ids)
    real_sorted = sorted(real_counts.items(), key=lambda x: x[1], reverse=True)
    gen_sorted = sorted(gen_counts.items(), key=lambda x: x[1], reverse=True)
    real_top_k = [id_ for id_, _ in real_sorted[:k]]
    gen_top_k = [id_ for id_, _ in gen_sorted[:k]]
    effective_k = min(k, len(real_top_k))
    idcg = sum((np.log(2) / np.log(i + 2)) for i in range(effective_k))
    dcg = 0.0
    for i, id_ in enumerate(gen_top_k):
        rel = real_counts.get(id_, 0)
        dcg += rel * (np.log(2) / np.log(i + 2)) if rel > 0 else 0.0
    return dcg / idcg if idcg > 0 else 0.0


def top_k_exposure_ratio(real_ids, gen_ids, k=20):
    """
    Top-K 总曝光量比值：真实 Top-K ID 在生成数据中的总曝光量 / 真实总曝光量
    """
    real_ids = np.array(real_ids).flatten()
    gen_ids = np.array(gen_ids).flatten()
    real_counts = _count_by_id(real_ids)
    gen_counts = _count_by_id(gen_ids)
    real_sorted = sorted(real_counts.items(), key=lambda x: x[1], reverse=True)
    real_top_k = [id_ for id_, _ in real_sorted[:k]]
    real_total = sum(real_counts.get(id_, 0) for id_ in real_top_k)
    gen_total = sum(gen_counts.get(id_, 0) for id_ in real_top_k)
    return gen_total / real_total if real_total > 0 else 0.0


def _count_by_id(ids):
    """统计每个 ID 的出现次数"""
    return pd.Series(ids).astype(str).value_counts().to_dict()


def _get_ranks(count_dict, all_ids):
    """根据计数生成排名列表"""
    id_to_rank = {}
    sorted_items = sorted(count_dict.items(), key=lambda x: x[1], reverse=True)
    for rank, (id_, _) in enumerate(sorted_items, 1):
        id_to_rank[id_] = rank
    return [id_to_rank.get(id_, len(sorted_items) + 1) for id_ in all_ids]


def js_divergence(y_true, y_pred, eps: float = 1e-12):
    """
    JS散度（Jensen-Shannon Divergence）
    用于比较两个离散分布的相似度
    """
    s_true = pd.Series(y_true).astype(str)
    s_pred = pd.Series(y_pred).astype(str)
    if len(s_true) == 0 or len(s_pred) == 0:
        return 0.0

    p = s_true.value_counts(normalize=True)
    q = s_pred.value_counts(normalize=True)

    all_keys = p.index.union(q.index)
    p = p.reindex(all_keys, fill_value=0.0).values.astype(np.float64)
    q = q.reindex(all_keys, fill_value=0.0).values.astype(np.float64)

    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)

    kl_p_m = np.sum(p * np.log(p / m))
    kl_q_m = np.sum(q * np.log(q / m))
    return float(0.5 * (kl_p_m + kl_q_m))


def tv_distance(y_true, y_pred, eps: float = 1e-12):
    """
    Total Variation Distance（总变差距离）
    用于比较两个离散分布的差异
    """
    s_true = pd.Series(y_true).astype(str)
    s_pred = pd.Series(y_pred).astype(str)
    if len(s_true) == 0 or len(s_pred) == 0:
        return 0.0

    p = s_true.value_counts(normalize=True)
    q = s_pred.value_counts(normalize=True)

    all_keys = p.index.union(q.index)
    p = p.reindex(all_keys, fill_value=0.0).values.astype(np.float64)
    q = q.reindex(all_keys, fill_value=0.0).values.astype(np.float64)

    return float(0.5 * np.sum(np.abs(p - q)))


def ks_stat(y_true, y_pred):
    """
    Kolmogorov-Smirnov统计量
    用于比较两个连续分布的差异
    """
    y_true = np.array(y_true).flatten().astype(float)
    y_pred = np.array(y_pred).flatten().astype(float)
    if len(y_true) == 0 or len(y_pred) == 0:
        return 0.0

    ks_value, _ = ks_2samp(y_true, y_pred)
    return float(ks_value)


_METRIC_CALCULATORS = {
    "js_divergence": js_divergence,
    "tv_distance": tv_distance,
    "ks_stat": ks_stat,
    "top_k_hit_rate": top_k_hit_rate,
    "spearman_rank_corr": spearman_rank_corr,
    "kendall_tau": kendall_tau,
    "ndcg_at_k": ndcg_at_k,
    "top_k_exposure_ratio": top_k_exposure_ratio,
}


def get_metric_calculator(metric_type: str):
    """根据metric_type获取计算函数"""
    if metric_type not in _METRIC_CALCULATORS:
        raise ValueError(f"Unknown metric type: {metric_type}. Available: {list(_METRIC_CALCULATORS.keys())}")
    return _METRIC_CALCULATORS[metric_type]
