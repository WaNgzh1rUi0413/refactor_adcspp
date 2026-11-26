import re
import math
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


class CrossAttentionBlock(Layer):
    def __init__(
        self,
        token_dim=64,
        num_heads=4,
        head_dim=None,
        attention_dropout=0.0,
        ffn_hidden_units=(128,),
        ffn_activation="relu",
        ffn_dropout=0.0,
        l2_reg=0.0,
        use_residual=True,
        use_layer_norm=True,
        use_bias=True,
        mask_zero=True,
        output_format="query_tokens",
        **kwargs
    ):
        """
        CrossAttentionBlock

        输入:
            query: [B, Tq, D]
            key:   [B, Tk, D]
            value: [B, Tk, D]

        输出:
            output: [B, Tq, D]

        推荐用法:
            Q = 非序列 token
            K/V = 序列 token

        作用:
            让每个非序列 token 读取用户历史序列 token。

        参数:
            token_dim:
                token 维度，例如 64。
            num_heads:
                attention head 数，例如 4。
            head_dim:
                每个 head 的维度。默认 token_dim // num_heads。
            attention_dropout:
                attention 权重 dropout。
            ffn_hidden_units:
                attention 后 FFN 隐层。
            ffn_activation:
                FFN 激活函数。
            ffn_dropout:
                FFN dropout。
            mask_zero:
                是否把全 0 key token 视为 padding。
                依赖前面的 SequenceTokenizer 将 padding token 输出为 0。
        """
        super(CrossAttentionBlock, self).__init__(**kwargs)

        self.token_dim = token_dim
        self.num_heads = num_heads
        self.head_dim = head_dim if head_dim is not None else token_dim // num_heads
        self.attention_dropout = attention_dropout
        self.ffn_hidden_units = list(ffn_hidden_units) if ffn_hidden_units is not None else []
        self.ffn_activation = ffn_activation
        self.ffn_dropout = ffn_dropout
        self.l2_reg = l2_reg
        self.use_residual = use_residual
        self.use_layer_norm = use_layer_norm
        self.use_bias = use_bias
        self.mask_zero = mask_zero
        self.output_format = output_format

        if self.num_heads * self.head_dim != self.token_dim:
            raise ValueError(
                f"num_heads * head_dim must equal token_dim, "
                f"got num_heads={self.num_heads}, head_dim={self.head_dim}, token_dim={self.token_dim}"
            )

        self.query_ln = None
        self.key_ln = None
        self.value_ln = None
        self.ffn_ln = None

        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        self.o_proj = None

        self.attn_dropout_layer = None
        self.out_dropout_layer = None
        self.ffn_layers = []

    def build(self, input_shape):
        kernel_regularizer = _parse_l2_regularizer(self.l2_reg)

        if self.use_layer_norm:
            self.query_ln = LayerNormalization(axis=-1, epsilon=1e-6, name="query_ln")
            self.key_ln = LayerNormalization(axis=-1, epsilon=1e-6, name="key_ln")
            self.value_ln = LayerNormalization(axis=-1, epsilon=1e-6, name="value_ln")
            self.ffn_ln = LayerNormalization(axis=-1, epsilon=1e-6, name="ffn_ln")

        self.q_proj = Dense(
            self.token_dim,
            use_bias=self.use_bias,
            kernel_regularizer=kernel_regularizer,
            name="q_projection"
        )

        self.k_proj = Dense(
            self.token_dim,
            use_bias=self.use_bias,
            kernel_regularizer=kernel_regularizer,
            name="k_projection"
        )

        self.v_proj = Dense(
            self.token_dim,
            use_bias=self.use_bias,
            kernel_regularizer=kernel_regularizer,
            name="v_projection"
        )

        self.o_proj = Dense(
            self.token_dim,
            use_bias=self.use_bias,
            kernel_regularizer=kernel_regularizer,
            name="output_projection"
        )

        if self.attention_dropout and self.attention_dropout > 0:
            self.attn_dropout_layer = Dropout(self.attention_dropout, name="attention_dropout")

        if self.ffn_dropout and self.ffn_dropout > 0:
            self.out_dropout_layer = Dropout(self.ffn_dropout, name="output_dropout")

        self.ffn_layers = []

        for i, units in enumerate(self.ffn_hidden_units):
            self.ffn_layers.append(
                Dense(
                    units,
                    activation=self.ffn_activation,
                    use_bias=self.use_bias,
                    kernel_regularizer=kernel_regularizer,
                    name=f"ffn_dense_{i}"
                )
            )

            if self.ffn_dropout and self.ffn_dropout > 0:
                self.ffn_layers.append(Dropout(self.ffn_dropout, name=f"ffn_dropout_{i}"))

        self.ffn_layers.append(
            Dense(
                self.token_dim,
                activation=None,
                use_bias=self.use_bias,
                kernel_regularizer=kernel_regularizer,
                name="ffn_output_projection"
            )
        )

        super(CrossAttentionBlock, self).build(input_shape)

    def _parse_inputs(self, inputs):
        """
        支持三种输入形式:

        1. dict:
           {
             "query": q,
             "key": k,
             "value": v
           }

        2. list/tuple:
           [q, k, v]

        3. list/tuple:
           [q, kv]
           此时 key=value=kv
        """
        if isinstance(inputs, dict):
            query = inputs.get("query", None)
            key = inputs.get("key", None)
            value = inputs.get("value", None)

            if query is None or key is None:
                raise ValueError("CrossAttentionBlock dict inputs must contain query and key.")

            if value is None:
                value = key

            return query, key, value

        if isinstance(inputs, (list, tuple)):
            if len(inputs) == 3:
                return inputs[0], inputs[1], inputs[2]

            if len(inputs) == 2:
                return inputs[0], inputs[1], inputs[1]

            raise ValueError(
                f"CrossAttentionBlock list inputs length must be 2 or 3, got {len(inputs)}"
            )

        raise ValueError(
            "CrossAttentionBlock inputs must be dict or list/tuple."
        )

    def _ensure_3d(self, x):
        """
        支持:
            [B, T, D]
            [B, D] -> [B, 1, D]
        """
        rank = len(x.shape)

        if rank == 3:
            return x

        if rank == 2:
            return tf.expand_dims(x, axis=1)

        return tf.reshape(x, [tf.shape(x)[0], -1, tf.shape(x)[-1]])

    def _get_key_mask(self, key):
        """
        根据 key token 是否全 0 推断 padding。

        输入:
            key: [B, Tk, D]

        输出:
            key_mask: [B, 1, 1, Tk]
            1 表示有效 token
            0 表示 padding token
        """
        if not self.mask_zero:
            batch_size = tf.shape(key)[0]
            key_len = tf.shape(key)[1]
            return tf.ones([batch_size, 1, 1, key_len], dtype=key.dtype)

        mask = tf.reduce_any(tf.not_equal(key, 0.0), axis=-1)  # [B, Tk]
        mask = tf.cast(mask, key.dtype)
        mask = tf.reshape(mask, [tf.shape(key)[0], 1, 1, tf.shape(key)[1]])
        return mask

    def _split_heads(self, x):
        """
        [B, T, D] -> [B, H, T, Hd]
        """
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]

        x = tf.reshape(
            x,
            [batch_size, seq_len, self.num_heads, self.head_dim]
        )

        x = tf.transpose(x, perm=[0, 2, 1, 3])
        return x

    def _merge_heads(self, x):
        """
        [B, H, T, Hd] -> [B, T, D]
        """
        x = tf.transpose(x, perm=[0, 2, 1, 3])

        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]

        x = tf.reshape(
            x,
            [batch_size, seq_len, self.token_dim]
        )

        return x

    def _attention(self, query, key, value, key_mask, training=None):
        """
        query: [B, Tq, D]
        key:   [B, Tk, D]
        value: [B, Tk, D]
        mask:  [B, 1, 1, Tk]
        """
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = self._split_heads(q)  # [B, H, Tq, Hd]
        k = self._split_heads(k)  # [B, H, Tk, Hd]
        v = self._split_heads(v)  # [B, H, Tk, Hd]

        scores = tf.matmul(q, k, transpose_b=True)
        scores = scores / tf.sqrt(tf.cast(self.head_dim, scores.dtype))

        # padding mask
        # key_mask = 1 有效，0 padding
        if key_mask is not None:
            scores = scores + (1.0 - key_mask) * tf.cast(-1e9, scores.dtype)

        attn_weights = tf.nn.softmax(scores, axis=-1)

        if self.attn_dropout_layer is not None:
            attn_weights = self.attn_dropout_layer(attn_weights, training=training)

        context = tf.matmul(attn_weights, v)

        context = self._merge_heads(context)

        output = self.o_proj(context)
        return output

    def call(self, inputs, training=None):
        query, key, value = self._parse_inputs(inputs)

        query = self._ensure_3d(query)
        key = self._ensure_3d(key)
        value = self._ensure_3d(value)

        # 注意：key_mask 必须在 LayerNorm 前计算
        # 因为 LayerNorm 可能把全 0 padding 变成非 0
        key_mask = self._get_key_mask(key)

        q = self.query_ln(query) if self.use_layer_norm else query
        k = self.key_ln(key) if self.use_layer_norm else key
        v = self.value_ln(value) if self.use_layer_norm else value

        attn_out = self._attention(q, k, v, key_mask, training=training)

        if self.out_dropout_layer is not None:
            attn_out = self.out_dropout_layer(attn_out, training=training)

        if self.use_residual:
            x = query + attn_out
        else:
            x = attn_out

        # FFN
        h = self.ffn_ln(x) if self.use_layer_norm else x

        for layer in self.ffn_layers:
            if isinstance(layer, Dropout):
                h = layer(h, training=training)
            else:
                h = layer(h)

        if self.out_dropout_layer is not None:
            h = self.out_dropout_layer(h, training=training)

        if self.use_residual:
            output = x + h
        else:
            output = h

        return output

    def get_config(self):
        config = {
            "token_dim": self.token_dim,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "attention_dropout": self.attention_dropout,
            "ffn_hidden_units": self.ffn_hidden_units,
            "ffn_activation": self.ffn_activation,
            "ffn_dropout": self.ffn_dropout,
            "l2_reg": self.l2_reg,
            "use_residual": self.use_residual,
            "use_layer_norm": self.use_layer_norm,
            "use_bias": self.use_bias,
            "mask_zero": self.mask_zero,
            "output_format": self.output_format,
        }
        base_config = super(CrossAttentionBlock, self).get_config()
        base_config.update(config)
        return base_config