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


class SwiGLUFFN(Layer):
    def __init__(
            self,
            hidden_units,
            output_dim,
            dropout_rate=0.0,
            l2_reg=0.0,
            use_bias=True,
            **kwargs
    ):
        super(SwiGLUFFN, self).__init__(**kwargs)

        if isinstance(hidden_units, int):
            hidden_units = [hidden_units]

        self.hidden_units = list(hidden_units)
        self.output_dim = output_dim
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.use_bias = use_bias

        self.ffn_layers = []
        self.dropout_layers = []
        self.output_layer = None

    def build(self, input_shape):
        kernel_regularizer = _parse_l2_regularizer(self.l2_reg)

        self.ffn_layers = []
        self.dropout_layers = []

        for i, units in enumerate(self.hidden_units):
            # SwiGLU 需要 2 * units，然后 split 成 gate/value
            self.ffn_layers.append(
                Dense(
                    units * 2,
                    activation=None,
                    use_bias=self.use_bias,
                    kernel_regularizer=kernel_regularizer,
                    name=f"swiglu_dense_{i}"
                )
            )

            if self.dropout_rate and self.dropout_rate > 0:
                self.dropout_layers.append(Dropout(self.dropout_rate, name=f"swiglu_dropout_{i}"))
            else:
                self.dropout_layers.append(None)

        self.output_layer = Dense(
            self.output_dim,
            activation=None,
            use_bias=self.use_bias,
            kernel_regularizer=kernel_regularizer,
            name="swiglu_output_projection"
        )

        super(SwiGLUFFN, self).build(input_shape)

    def call(self, inputs, training=None):
        x = inputs

        for dense_layer, dropout_layer in zip(self.ffn_layers, self.dropout_layers):
            h = dense_layer(x)
            gate, value = tf.split(h, num_or_size_splits=2, axis=-1)

            x = tf.nn.silu(gate) * value

            if dropout_layer is not None:
                x = dropout_layer(x, training=training)

        x = self.output_layer(x)
        return x

    def get_config(self):
        config = {
            "hidden_units": self.hidden_units,
            "output_dim": self.output_dim,
            "dropout_rate": self.dropout_rate,
            "l2_reg": self.l2_reg,
            "use_bias": self.use_bias,
        }
        base_config = super(SwiGLUFFN, self).get_config()
        base_config.update(config)
        return base_config


class QueryMixer(Layer):
    def __init__(
            self,
            token_dim=64,
            num_mixing_heads=8,
            ffn_hidden_units=(128,),
            activation="swiglu",
            dropout_rate=0.0,
            l2_reg=0.0,
            use_residual=True,
            use_layer_norm=True,
            use_bias=True,
            output_format="tokens",
            **kwargs
    ):
        """
        QueryMixer

        输入:
            X: [B, T, D]
            T = 非序列 token 数，例如 29
            D = token_dim，例如 64

        输出:
            Y: [B, T, D]

        作用:
            1. HeadMixing:
               无参数跨 token 信息交换。
               将 D 拆成 num_mixing_heads 个 head chunk，
               每个 chunk 在 token 维度做不同 shift，强制不同 field token 交换信息。

            2. Per-head FFN:
               每个 head chunk 独立 FFN / SwiGLU，
               学习跨域混合后的非线性变换。

        注意:
            token_dim 必须能被 num_mixing_heads 整除。
            例如 token_dim=64, num_mixing_heads=8, head_dim=8。
        """
        super(QueryMixer, self).__init__(**kwargs)

        self.token_dim = token_dim
        self.num_mixing_heads = num_mixing_heads
        self.ffn_hidden_units = list(ffn_hidden_units) if ffn_hidden_units is not None else []
        self.activation = activation
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.use_residual = use_residual
        self.use_layer_norm = use_layer_norm
        self.use_bias = use_bias
        self.output_format = output_format

        if self.token_dim % self.num_mixing_heads != 0:
            raise ValueError(
                f"token_dim={self.token_dim} must be divisible by "
                f"num_mixing_heads={self.num_mixing_heads}"
            )

        self.head_dim = self.token_dim // self.num_mixing_heads

        self.pre_mix_ln = None
        self.pre_ffn_ln = None
        self.head_ffns = []
        self.dropout = None

    def build(self, input_shape):
        input_dim = input_shape[-1]

        if input_dim is not None and int(input_dim) != self.token_dim:
            raise ValueError(
                f"QueryMixer token_dim={self.token_dim}, "
                f"but input last dim={input_dim}. Please check tokenizer output."
            )

        if self.use_layer_norm:
            self.pre_mix_ln = LayerNormalization(axis=-1, epsilon=1e-6, name="pre_mix_ln")
            self.pre_ffn_ln = LayerNormalization(axis=-1, epsilon=1e-6, name="pre_ffn_ln")

        self.head_ffns = []

        for h in range(self.num_mixing_heads):
            if self.activation == "swiglu":
                self.head_ffns.append(
                    SwiGLUFFN(
                        hidden_units=self.ffn_hidden_units,
                        output_dim=self.head_dim,
                        dropout_rate=self.dropout_rate,
                        l2_reg=self.l2_reg,
                        use_bias=self.use_bias,
                        name=f"head_{h}_swiglu_ffn"
                    )
                )
            else:
                self.head_ffns.append(
                    self._build_normal_ffn(
                        head_idx=h,
                        output_dim=self.head_dim
                    )
                )

        if self.dropout_rate and self.dropout_rate > 0:
            self.dropout = Dropout(self.dropout_rate, name="query_mixer_dropout")

        super(QueryMixer, self).build(input_shape)

    def _build_normal_ffn(self, head_idx, output_dim):
        kernel_regularizer = _parse_l2_regularizer(self.l2_reg)

        layers = []

        for i, units in enumerate(self.ffn_hidden_units):
            layers.append(
                Dense(
                    units,
                    activation=self.activation,
                    use_bias=self.use_bias,
                    kernel_regularizer=kernel_regularizer,
                    name=f"head_{head_idx}_dense_{i}"
                )
            )

            if self.dropout_rate and self.dropout_rate > 0:
                layers.append(Dropout(self.dropout_rate, name=f"head_{head_idx}_dropout_{i}"))

        layers.append(
            Dense(
                output_dim,
                activation=None,
                use_bias=self.use_bias,
                kernel_regularizer=kernel_regularizer,
                name=f"head_{head_idx}_output_projection"
            )
        )

        return layers

    def _head_mixing(self, x):
        """
        泛化版 HeadMixing。

        输入:
            x: [B, T, D]

        过程:
            [B, T, D]
                -> [B, T, H, d]
            每个 head chunk 在 token 维度做不同 shift:
                head0 shift 0
                head1 shift 1
                head2 shift 2
                ...
            再 concat 回:
                [B, T, D]

        含义:
            每个 token 的不同 head chunk 会混入其他 token 的信息。
            无参数、计算轻、shape 稳定。
        """
        batch_size = tf.shape(x)[0]
        num_tokens = tf.shape(x)[1]

        # [B, T, D] -> [B, T, H, d]
        x = tf.reshape(
            x,
            [batch_size, num_tokens, self.num_mixing_heads, self.head_dim]
        )

        head_chunks = tf.unstack(x, axis=2)  # list of [B, T, d]
        mixed_chunks = []

        for h, chunk in enumerate(head_chunks):
            # 不同 head 使用不同 shift，强制 token 域交换
            # shift=0 的 head 保留自身信息，其他 head 引入邻近 field 信息
            mixed_chunk = tf.roll(chunk, shift=h, axis=1)
            mixed_chunks.append(mixed_chunk)

        # list [B, T, d] -> [B, T, H, d]
        mixed = tf.stack(mixed_chunks, axis=2)

        # [B, T, H, d] -> [B, T, D]
        mixed = tf.reshape(
            mixed,
            [batch_size, num_tokens, self.token_dim]
        )

        return mixed

    def _per_head_ffn(self, x, training=None):
        """
        输入:
            x: [B, T, D]

        输出:
            y: [B, T, D]
        """
        batch_size = tf.shape(x)[0]
        num_tokens = tf.shape(x)[1]

        # [B, T, D] -> [B, T, H, d]
        x = tf.reshape(
            x,
            [batch_size, num_tokens, self.num_mixing_heads, self.head_dim]
        )

        head_chunks = tf.unstack(x, axis=2)  # list of [B, T, d]
        out_chunks = []

        for h, chunk in enumerate(head_chunks):
            ffn = self.head_ffns[h]

            if isinstance(ffn, list):
                y = chunk
                for layer in ffn:
                    if isinstance(layer, Dropout):
                        y = layer(y, training=training)
                    else:
                        y = layer(y)
            else:
                y = ffn(chunk, training=training)

            out_chunks.append(y)

        # list [B, T, d] -> [B, T, H, d]
        out = tf.stack(out_chunks, axis=2)

        # [B, T, H, d] -> [B, T, D]
        out = tf.reshape(
            out,
            [batch_size, num_tokens, self.token_dim]
        )

        return out

    def call(self, inputs, training=None):
        x = inputs

        # 1. HeadMixing
        h = self.pre_mix_ln(x) if self.use_layer_norm else x
        mixed = self._head_mixing(h)

        if self.dropout is not None:
            mixed = self.dropout(mixed, training=training)

        if self.use_residual:
            p = x + mixed
        else:
            p = mixed

        # 2. Per-head FFN
        h = self.pre_ffn_ln(p) if self.use_layer_norm else p
        ffn_out = self._per_head_ffn(h, training=training)

        if self.dropout is not None:
            ffn_out = self.dropout(ffn_out, training=training)

        if self.use_residual:
            q = p + ffn_out
        else:
            q = ffn_out

        return q

    def get_config(self):
        config = {
            "token_dim": self.token_dim,
            "num_mixing_heads": self.num_mixing_heads,
            "ffn_hidden_units": self.ffn_hidden_units,
            "activation": self.activation,
            "dropout_rate": self.dropout_rate,
            "l2_reg": self.l2_reg,
            "use_residual": self.use_residual,
            "use_layer_norm": self.use_layer_norm,
            "use_bias": self.use_bias,
            "output_format": self.output_format,
        }
        base_config = super(QueryMixer, self).get_config()
        base_config.update(config)
        return base_config
