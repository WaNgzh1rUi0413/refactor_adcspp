import tensorflow as tf
from typing import Dict, List, Optional, Set, Tuple

from networks.layers.condition_layers import ConditionalEncoder


class VAE(tf.keras.Model):
    """MLP VAE：各字段独立 Embedding → 拼接 → 全连接网络 → 高斯隐空间，FiLM 条件注入

    条件字段（condition_cols）参与 encoder 输入但不出现在 decoder 输出。
    生成字段（gen_cols）在 encoder 和 decoder 中都出现。
    """

    def __init__(self, zdim: int, cond_encoder: ConditionalEncoder,
                 cat_sizes: Dict[str, int], cat_emb_dims: Dict[str, int],
                 cat_col_order: List[str], condition_col_order: List[str] = None,
                 hidden: int = 256, **kwargs):
        """
        Args:
            zdim: 隐空间维度
            cond_encoder: ConditionalEncoder 实例（共享给 DDPM）
            cat_sizes: 所有 VAE 字段（生成+条件）的 vocab size
            cat_emb_dims: 所有 VAE 字段的 embedding 维度
            cat_col_order: 生成字段列表（decoder 输出这些字段）
            condition_col_order: 条件字段列表（encoder 输入但不 decoder 输出）
            hidden: 隐藏层维度
        """
        super().__init__(**kwargs)
        self.zd = zdim
        self.gen_cols = cat_col_order
        self.cond_col_order = condition_col_order or []
        self.all_cols = self.gen_cols + self.cond_col_order  # encoder 输入：生成+条件
        self.cond_encoder = cond_encoder
        self.hidden = hidden

        # 所有 VAE 字段都有 embedding（encoder 用）
        self.embs = {
            c: tf.keras.layers.Embedding(cat_sizes[c], cat_emb_dims[c], name=f"emb_cat_{c}")
            for c in self.all_cols
        }

        enc_in = sum(cat_emb_dims[c] for c in self.all_cols)
        self.enc_fc1 = tf.keras.layers.Dense(hidden, activation="relu")
        self.enc_fc2 = tf.keras.layers.Dense(2 * zdim)

        self.dec_fc1 = tf.keras.layers.Dense(hidden, activation="relu")
        self.dec_fc2 = tf.keras.layers.Dense(hidden, activation="relu")
        # 只有生成字段有 decoder head
        self.heads = {c: tf.keras.layers.Dense(cat_sizes[c], name=f"head_cat_{c}") for c in self.gen_cols}

    def encode(self, y_idx: Dict[str, tf.Tensor],
               condition_inputs: Dict[str, tf.Tensor],
               condition_mask: Dict[str, tf.Tensor] = None,
               training: bool = False) -> Tuple[tf.Tensor, tf.Tensor]:
        """编码：所有 VAE 字段 embedding → concat → FC + FiLM → mu, logvar

        Args:
            y_idx: 所有 VAE 字段（生成+条件）的整数 index
            condition_inputs: 条件字段值 dict（传给 ConditionalEncoder）
            condition_mask: 条件字段 mask dict
            training: 是否训练模式
        """
        parts = [self.embs[c](y_idx[c]) for c in self.all_cols]
        x = tf.concat(parts, axis=-1)
        h = self.enc_fc1(x, training=training)

        scale, shift = self.cond_encoder(condition_inputs, condition_mask)
        h = h * (1.0 + scale) + shift

        h = self.enc_fc2(h, training=training)
        mu = h[:, :self.zd]
        lv = h[:, self.zd:]
        return mu, lv

    def reparam(self, mu: tf.Tensor, lv: tf.Tensor) -> tf.Tensor:
        std = tf.exp(0.5 * lv)
        eps = tf.random.normal(tf.shape(std), dtype=std.dtype)
        return mu + eps * std

    def decode(self, z: tf.Tensor,
               condition_inputs: Dict[str, tf.Tensor],
               condition_mask: Dict[str, tf.Tensor] = None,
               training: bool = False,
               skip_cols: Set[str] = None) -> Dict[str, tf.Tensor]:
        """解码：z + FiLM 条件 → 生成字段的 logits

        Args:
            z: 隐向量
            condition_inputs: 条件字段值 dict
            condition_mask: 条件字段 mask dict
            training: 是否训练模式
            skip_cols: 额外跳过的生成字段（如 freq_sampled 的字段）
        """
        scale, shift = self.cond_encoder(condition_inputs, condition_mask)
        h = self.dec_fc1(z, training=training)
        h = h * (1.0 + scale) + shift
        h = tf.nn.relu(h)
        h = self.dec_fc2(h, training=training)
        h = tf.nn.relu(h)
        skip_cols = skip_cols or set()
        return {c: self.heads[c](h, training=training) for c in self.gen_cols if c not in skip_cols}

    def call(self, y_idx: Dict[str, tf.Tensor],
             condition_inputs: Dict[str, tf.Tensor],
             condition_mask: Dict[str, tf.Tensor] = None,
             training: bool = False):
        mu, lv = self.encode(y_idx, condition_inputs, condition_mask, training=training)
        z = self.reparam(mu, lv)
        logits = self.decode(z, condition_inputs, condition_mask, training=training)
        return logits, mu, lv
