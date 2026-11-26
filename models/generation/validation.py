"""分布验证：JS 散度、频率分布"""

from typing import Dict

import numpy as np
import pandas as pd


class DistributionValidator:
    """分布验证工具：JS 散度、频率分布"""

    @staticmethod
    def js_div(p, q, eps: float = 1e-12):
        """JS 散度计算"""
        keys = set(p.keys()) | set(q.keys())
        if not keys:
            return 0.0

        p_vec = np.array([p.get(k, 0.0) for k in keys], dtype=np.float64)
        q_vec = np.array([q.get(k, 0.0) for k in keys], dtype=np.float64)

        p_sum = p_vec.sum()
        q_sum = q_vec.sum()
        if p_sum <= 0 or q_sum <= 0:
            return 0.0

        p_vec = p_vec / p_sum
        q_vec = q_vec / q_sum
        m_vec = 0.5 * (p_vec + q_vec)

        p_vec = np.clip(p_vec, eps, 1.0)
        q_vec = np.clip(q_vec, eps, 1.0)
        m_vec = np.clip(m_vec, eps, 1.0)

        kl_pm = np.sum(p_vec * np.log(p_vec / m_vec))
        kl_qm = np.sum(q_vec * np.log(q_vec / m_vec))
        return float(0.5 * (kl_pm + kl_qm))

    @staticmethod
    def freq_dist(series: pd.Series, topk: int = 50) -> Dict[str, float]:
        vc = series.fillna("").astype(str).value_counts(normalize=True)
        return vc.head(topk).to_dict()

    def validate(self, real_df: pd.DataFrame, gen_df: pd.DataFrame) -> pd.DataFrame:
        """只计算 JS 散度"""
        js_rows = []
        all_cols = set(real_df.columns) & set(gen_df.columns)

        for col in all_cols:
            pr = self.freq_dist(real_df[col], topk=300)
            pg = self.freq_dist(gen_df[col], topk=300)
            js_rows.append({"feature": col, "JS_Divergence": self.js_div(pr, pg)})

        js_df = pd.DataFrame(js_rows).sort_values("JS_Divergence", ascending=False)
        return js_df
