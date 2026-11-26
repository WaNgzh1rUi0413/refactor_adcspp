import re
import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, Dropout, LayerNormalization


def _parse_l2_regularizer(l2_reg):
    if l2_reg is None:
        return None

    if isinstance(l2_reg, (int, float)):
        if l2_reg <= 0:
            return None
        return tf.keras.regularizers.l2(l2_reg)

    if isinstance(l2_reg, str):
        l2_reg = l2_reg.strip()
        if l2_reg in ["", "0", "0.0", "None", "none"]:
            return None

        match = re.match(r"l2\((.*)\)", l2_reg)
        if match:
            value = float(match.group(1))
            if value <= 0:
                return None
            return tf.keras.regularizers.l2(value)

        value = float(l2_reg)
        if value <= 0:
            return None
        return tf.keras.regularizers.l2(value)

    return None


class TokenPooling(Layer):
    def __init__(
        self,
        pooling_type="attention",
        token_axis=1,
        hidden_units=(64,),
        activation="relu",
        output_dim=None,
        use_layer_norm=True,
        dropout_rate=0.0,
        l2_reg=0.0,
        use_bias=True,
        mask_zero=False,
        return_attention_scores=False,
        **kwargs
    ):
        """
        TokenPooling

        输入:
            tokens: [B, T, D]

        输出:
            pooled_vector: [B, output_dim] 或 [B, D]

        支持 pooling_type:
            - "attention": 可学习 attention pooling，推荐
            - "mean": mean pooling
            - "sum": sum pooling
            - "max": max pooling
            - "first": 取第一个 token
            - "last": 取最后一个 token

        参数:
            token_axis:
                token 所在轴。默认 1，对应 [B, T, D]。
            hidden_units:
                attention score 网络隐藏层。
            output_dim:
                最终输出维度。
                如果 None，则输出维度等于输入 token_dim。
            mask_zero:
                是否把全 0 token 当作 padding。
                对非序列 token 一般建议 false。
            return_attention_scores:
                是否额外返回 attention 权重。
                默认 false，避免影响后续 yml。
        """
        super(TokenPooling, self).__init__(**kwargs)

        self.pooling_type = pooling_type
        self.token_axis = token_axis
        self.hidden_units = list(hidden_units) if hidden_units is not None else []
        self.activation = activation
        self.output_dim = output_dim
        self.use_layer_norm = use_layer_norm
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.use_bias = use_bias
        self.mask_zero = mask_zero
        self.return_attention_scores = return_attention_scores

        self.input_ln = None
        self.score_layers = []
        self.output_projection = None
        self.dropout = None

    def build(self, input_shape):
        token_dim = input_shape[-1]

        if token_dim is None:
            raise ValueError("TokenPooling requires known last dimension.")

        self.token_dim = int(token_dim)

        kernel_regularizer = _parse_l2_regularizer(self.l2_reg)

        if self.use_layer_norm:
            self.input_ln = LayerNormalization(axis=-1, epsilon=1e-6, name="token_pooling_ln")

        self.score_layers = []

        if self.pooling_type == "attention":
            for i, units in enumerate(self.hidden_units):
                self.score_layers.append(
                    Dense(
                        units,
                        activation=self.activation,
                        use_bias=self.use_bias,
                        kernel_regularizer=kernel_regularizer,
                        name=f"attn_score_dense_{i}"
                    )
                )

                if self.dropout_rate and self.dropout_rate > 0:
                    self.score_layers.append(Dropout(self.dropout_rate, name=f"attn_score_dropout_{i}"))

            self.score_layers.append(
                Dense(
                    1,
                    activation=None,
                    use_bias=self.use_bias,
                    kernel_regularizer=kernel_regularizer,
                    name="attn_score_output"
                )
            )

        if self.output_dim is not None and int(self.output_dim) != self.token_dim:
            self.output_projection = Dense(
                self.output_dim,
                activation=None,
                use_bias=self.use_bias,
                kernel_regularizer=kernel_regularizer,
                name="token_pooling_output_projection"
            )

        if self.dropout_rate and self.dropout_rate > 0:
            self.dropout = Dropout(self.dropout_rate, name="token_pooling_dropout")

        super(TokenPooling, self).build(input_shape)

    def _ensure_token_axis(self, x):
        """
        默认希望输入是 [B, T, D]。
        如果 token_axis 不是 1，则转成 [B, T, D]。
        """
        if self.token_axis == 1:
            return x

        rank = len(x.shape)
        perm = list(range(rank))
        perm[1], perm[self.token_axis] = perm[self.token_axis], perm[1]
        return tf.transpose(x, perm=perm)

    def _get_mask(self, x):
        """
        x: [B, T, D]
        返回:
            mask: [B, T, 1]
            1 表示有效 token
            0 表示 padding token
        """
        if not self.mask_zero:
            batch_size = tf.shape(x)[0]
            token_num = tf.shape(x)[1]
            return tf.ones([batch_size, token_num, 1], dtype=x.dtype)

        mask = tf.reduce_any(tf.not_equal(x, 0.0), axis=-1, keepdims=True)
        return tf.cast(mask, x.dtype)

    def _attention_pooling(self, x, mask, training=None):
        """
        x:    [B, T, D]
        mask: [B, T, 1]
        """
        h = x

        for layer in self.score_layers:
            if isinstance(layer, Dropout):
                h = layer(h, training=training)
            else:
                h = layer(h)

        scores = h

        # padding mask
        scores = scores + (1.0 - mask) * tf.cast(-1e9, scores.dtype)

        attn_weights = tf.nn.softmax(scores, axis=1)

        # 防止全 padding 时出现异常，非序列 token 场景一般不会发生
        attn_weights = attn_weights * mask
        denom = tf.reduce_sum(attn_weights, axis=1, keepdims=True) + 1e-8
        attn_weights = attn_weights / denom

        # [B, T, D] * [B, T, 1] -> [B, D]
        pooled = tf.reduce_sum(x * attn_weights, axis=1)

        return pooled, attn_weights

    def _mean_pooling(self, x, mask):
        x = x * mask
        denom = tf.reduce_sum(mask, axis=1) + 1e-8
        return tf.reduce_sum(x, axis=1) / denom

    def _sum_pooling(self, x, mask):
        return tf.reduce_sum(x * mask, axis=1)

    def _max_pooling(self, x, mask):
        # padding 位置置为极小值
        masked_x = x + (1.0 - mask) * tf.cast(-1e9, x.dtype)
        pooled = tf.reduce_max(masked_x, axis=1)

        # 如果全 padding，避免输出 -1e9
        valid = tf.reduce_any(tf.cast(mask, tf.bool), axis=1)
        pooled = tf.where(valid, pooled, tf.zeros_like(pooled))
        return pooled

    def call(self, inputs, training=None):
        x = self._ensure_token_axis(inputs)

        # mask 要在 LayerNorm 前算，避免 0 token 被 LN 变成非 0
        mask = self._get_mask(x)

        h = self.input_ln(x) if self.use_layer_norm else x

        if self.pooling_type == "attention":
            pooled, attn_weights = self._attention_pooling(h, mask, training=training)
        elif self.pooling_type == "mean":
            pooled = self._mean_pooling(h, mask)
            attn_weights = None
        elif self.pooling_type == "sum":
            pooled = self._sum_pooling(h, mask)
            attn_weights = None
        elif self.pooling_type == "max":
            pooled = self._max_pooling(h, mask)
            attn_weights = None
        elif self.pooling_type == "first":
            pooled = h[:, 0, :]
            attn_weights = None
        elif self.pooling_type == "last":
            pooled = h[:, -1, :]
            attn_weights = None
        else:
            raise ValueError(
                f"Unsupported pooling_type={self.pooling_type}. "
                f"Supported: attention, mean, sum, max, first, last."
            )

        if self.dropout is not None:
            pooled = self.dropout(pooled, training=training)

        if self.output_projection is not None:
            pooled = self.output_projection(pooled)

        if self.return_attention_scores:
            return pooled, attn_weights

        return pooled

    def get_config(self):
        config = {
            "pooling_type": self.pooling_type,
            "token_axis": self.token_axis,
            "hidden_units": self.hidden_units,
            "activation": self.activation,
            "output_dim": self.output_dim,
            "use_layer_norm": self.use_layer_norm,
            "dropout_rate": self.dropout_rate,
            "l2_reg": self.l2_reg,
            "use_bias": self.use_bias,
            "mask_zero": self.mask_zero,
            "return_attention_scores": self.return_attention_scores,
        }
        base_config = super(TokenPooling, self).get_config()
        base_config.update(config)
        return base_config