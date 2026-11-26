import math
import tensorflow as tf
from tensorflow.keras.layers import Layer
from typing import Dict, Tuple


class TimeEmbed(Layer):
    """简化的 Time Embedding - Transformer风格正弦位置编码"""

    def __init__(self, dim: int, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim

    def call(self, t: tf.Tensor) -> tf.Tensor:
        t = tf.cast(t, tf.float32)
        half = self.dim // 2
        if half == 0:
            return tf.zeros((tf.shape(t)[0], 0), dtype=tf.float32)

        freqs = tf.exp(-math.log(10000.0) * tf.cast(tf.range(half), tf.float32) / float(max(1, half)))
        args = tf.expand_dims(t, axis=1) * tf.expand_dims(freqs, axis=0)
        emb = tf.concat([tf.sin(args), tf.cos(args)], axis=-1)
        if self.dim % 2 == 1:
            emb = tf.concat([emb, tf.zeros_like(emb[:, :1])], axis=-1)
        return emb


class FilmConditioner(Layer):
    """[DEPRECATED] 将 (dow, hour) 映射为 FiLM 的 scale 和 shift

    保留用于向后兼容加载旧模型，新代码请使用 ConditionalEncoder
    """

    def __init__(self, cond_dim: int = 32, out_dim: int = 256, **kwargs):
        super().__init__(**kwargs)
        self.dow_emb = tf.keras.layers.Embedding(7, cond_dim // 2)
        self.hour_emb = tf.keras.layers.Embedding(24, cond_dim // 2)
        self.out_dim = out_dim
        self.proj = tf.keras.layers.Dense(2 * out_dim, activation=None)

    def call(self, dow: tf.Tensor, hour: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        de = self.dow_emb(dow)
        he = self.hour_emb(hour)
        cond = tf.concat([de, he], axis=-1)
        ss = self.proj(cond)
        scale, shift = tf.split(ss, 2, axis=-1)
        return scale, shift


class ConditionalEncoder(Layer):
    """多条件字段编码器 → FiLM scale/shift

    支持两种条件类型：
    - cyclic: 周期编码 (sin/cos)，用于 hour, dow 等周期性字段
    - categorical: Embedding 编码，用于 scenario, device_type 等类别字段

    支持 condition_mask：训练时随机丢弃条件用于 classifier-free guidance。
    丢弃时使用可学习的 null embedding。

    Args:
        condition_specs: Dict[str, dict]，每个条件字段的编码配置
            例: {"hour": {"type": "cyclic", "period": 24},
                 "scenario": {"type": "categorical", "vocab_size": 5}}
        cond_dim: 条件中间维度（仅用于 categorical embedding 维度计算基准）
        out_dim: FiLM 输出维度（scale/shift 各 out_dim）
    """

    def __init__(self, condition_specs: Dict[str, dict], cond_dim: int = 32, out_dim: int = 256, **kwargs):
        super().__init__(**kwargs)
        self.condition_specs = condition_specs
        self.cond_dim = cond_dim
        self.out_dim = out_dim
        self.cond_keys = list(condition_specs.keys())

        # 为每个条件字段构建编码层
        self.encoders = {}
        self.null_embs = {}
        total_emb_dim = 0

        for key, spec in condition_specs.items():
            if spec["type"] == "cyclic":
                # 周期编码：sin + cos = 2 维
                emb_dim = 2
                self.encoders[key] = None  # 周期编码无需学习层
                self.null_embs[key] = self.add_weight(
                    name=f"null_emb_{key}", shape=(emb_dim,),
                    initializer="zeros", trainable=True
                )
                total_emb_dim += emb_dim
            elif spec["type"] == "categorical":
                vocab_size = spec["vocab_size"]
                emb_dim = min(cond_dim, max(4, int(math.log2(max(vocab_size, 2)) * 3)))
                self.encoders[key] = tf.keras.layers.Embedding(
                    vocab_size, emb_dim, name=f"cond_emb_{key}"
                )
                self.null_embs[key] = self.add_weight(
                    name=f"null_emb_{key}", shape=(emb_dim,),
                    initializer="zeros", trainable=True
                )
                total_emb_dim += emb_dim
            else:
                raise ValueError(f"Unknown condition type: {spec['type']} for key {key}")

        # 拼接所有条件 embedding 后投影到 FiLM 参数
        self.proj = tf.keras.layers.Dense(2 * out_dim, activation=None)

    def call(self, condition_inputs: Dict[str, tf.Tensor],
             condition_mask: Dict[str, tf.Tensor] = None) -> Tuple[tf.Tensor, tf.Tensor]:
        """编码条件字段为 FiLM scale/shift

        Args:
            condition_inputs: Dict[str, tf.Tensor]，每个条件字段的值
                cyclic 字段: int tensor (batch,)
                categorical 字段: int tensor (batch,)
            condition_mask: Dict[str, tf.Tensor]，每个字段是否有效
                1 = 有效，0 = 丢弃（使用 null embedding）
                如果 None，所有条件视为有效

        Returns:
            scale, shift: 各 shape=(batch, out_dim)
        """
        parts = []
        for key in self.cond_keys:
            val = condition_inputs[key]
            mask = condition_mask.get(key, None) if condition_mask else None

            if self.condition_specs[key]["type"] == "cyclic":
                period = self.condition_specs[key]["period"]
                val_f = tf.cast(val, tf.float32)
                emb = tf.stack([
                    tf.sin(2.0 * math.pi * val_f / period),
                    tf.cos(2.0 * math.pi * val_f / period)
                ], axis=-1)  # (batch, 2)
            else:  # categorical
                emb = self.encoders[key](val)  # (batch, emb_dim)

            # 应用 mask：mask=0 时用 null embedding 替换
            if mask is not None:
                mask_f = tf.cast(mask, tf.float32)  # (batch,)
                null_emb = self.null_embs[key]  # (emb_dim,)
                null_expanded = tf.expand_dims(null_emb, 0)  # (1, emb_dim)
                emb = mask_f[:, tf.newaxis] * emb + (1.0 - mask_f[:, tf.newaxis]) * null_expanded

            parts.append(emb)

        cond = tf.concat(parts, axis=-1)  # (batch, total_emb_dim)
        ss = self.proj(cond)  # (batch, 2*out_dim)
        scale, shift = tf.split(ss, 2, axis=-1)
        return scale, shift
