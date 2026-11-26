import tensorflow as tf
from typing import Dict, Optional

from networks.layers.condition_layers import ConditionalEncoder, TimeEmbed


class CondDenoiserLight(tf.keras.Model):
    """条件降噪器 (MLP 版本)：时间步嵌入 + FiLM 条件（共享 ConditionalEncoder）"""

    def __init__(self, zdim: int, cond_encoder: ConditionalEncoder, tdim: int = 64, hidden: int = 256, **kwargs):
        super().__init__(**kwargs)
        self.cond_encoder = cond_encoder  # 共享 ConditionalEncoder 实例
        self.t_emb = TimeEmbed(tdim)
        self.t_fc = tf.keras.layers.Dense(hidden)
        self.inp = tf.keras.layers.Dense(hidden)
        self.fc2 = tf.keras.layers.Dense(hidden)
        self.fc3 = tf.keras.layers.Dense(hidden)
        self.out = tf.keras.layers.Dense(zdim)

    def call(self, zt: tf.Tensor, t: tf.Tensor,
             condition_inputs: Dict[str, tf.Tensor] = None,
             condition_mask: Dict[str, tf.Tensor] = None,
             training: bool = False) -> tf.Tensor:
        """去噪一步

        Args:
            zt: 带噪隐向量 (batch, zdim)
            t: 时间步 (batch,)
            condition_inputs: 条件字段值 dict（传给 ConditionalEncoder）
            condition_mask: 条件字段 mask dict
            training: 是否训练模式
        """
        tvec = self.t_emb(t)
        tc = self.t_fc(tvec)

        scale, shift = self.cond_encoder(condition_inputs, condition_mask)

        h = self.inp(zt, training=training)
        h = h + tc
        h = h * (1.0 + scale) + shift
        h = tf.nn.relu(h)
        h = self.fc2(h, training=training)
        h = tf.nn.relu(h)
        res = tf.nn.relu(self.fc3(h, training=training))
        h = h + res
        return self.out(h, training=training)
