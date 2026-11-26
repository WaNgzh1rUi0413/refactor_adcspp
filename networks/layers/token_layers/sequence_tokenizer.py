import re
import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, Dropout, BatchNormalization, LayerNormalization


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


class SequenceTokenizer(Layer):
    def __init__(
            self,
            num_sequences=None,
            token_dim=64,
            hidden_units=(64,),
            activation="relu",
            output_activation=None,
            use_bn=False,
            use_layer_norm=True,
            dropout_rate=0.0,
            l2_reg=0.0,
            stop_gradient=False,
            use_bias=True,

            # 语义增强
            add_sequence_type_embedding=True,
            sequence_type_ids=None,
            num_sequence_types=None,

            add_time_window_embedding=True,
            time_window_ids=None,
            num_time_windows=None,

            add_position_embedding=False,
            max_position=200,

            # padding 处理
            mask_zero=True,
            output_zero_for_padding=True,

            **kwargs
    ):
        """
        SequenceTokenizer

        输入:
            多路 sparse_seq embedding，例如:
            [
              seq1: [B, L1, D1],
              seq2: [B, L2, D2],
              ...
            ]

        输出:
            seq_tokens: [B, L_total, token_dim]

        核心设计:
            1. 每一路序列独立 MLP 投影到 token_dim
            2. 每个历史 item 保留为一个 token
            3. 可加 sequence_type embedding 区分 appid/appc2/crtvid/industry
            4. 可加 time_window embedding 区分 24h/30min/10min
            5. 可加 position embedding
            6. padding token 输出为 0，方便后续 attention 识别
        """
        super(SequenceTokenizer, self).__init__(**kwargs)

        self.num_sequences = num_sequences
        self.token_dim = token_dim
        self.hidden_units = list(hidden_units) if hidden_units is not None else []
        self.activation = activation
        self.output_activation = output_activation
        self.use_bn = use_bn
        self.use_layer_norm = use_layer_norm
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.stop_gradient = stop_gradient
        self.use_bias = use_bias

        self.add_sequence_type_embedding = add_sequence_type_embedding
        self.sequence_type_ids = sequence_type_ids
        self.num_sequence_types = num_sequence_types

        self.add_time_window_embedding = add_time_window_embedding
        self.time_window_ids = time_window_ids
        self.num_time_windows = num_time_windows

        self.add_position_embedding = add_position_embedding
        self.max_position = max_position

        self.mask_zero = mask_zero
        self.output_zero_for_padding = output_zero_for_padding

        self.sequence_mlps = []
        self.output_lns = []

        self.sequence_type_embedding = None
        self.time_window_embedding = None
        self.position_embedding = None

    def build(self, input_shape):
        if not isinstance(input_shape, (list, tuple)):
            input_shape = [input_shape]

        input_num = len(input_shape)

        if self.num_sequences is None:
            self.num_sequences = input_num

        if self.num_sequences != input_num:
            raise ValueError(
                f"SequenceTokenizer num_sequences={self.num_sequences}, "
                f"but got {input_num} inputs. Please check yml inputs."
            )

        if self.sequence_type_ids is None:
            self.sequence_type_ids = list(range(self.num_sequences))

        if self.time_window_ids is None:
            self.time_window_ids = list(range(self.num_sequences))

        if len(self.sequence_type_ids) != self.num_sequences:
            raise ValueError(
                f"sequence_type_ids length={len(self.sequence_type_ids)}, "
                f"but num_sequences={self.num_sequences}"
            )

        if len(self.time_window_ids) != self.num_sequences:
            raise ValueError(
                f"time_window_ids length={len(self.time_window_ids)}, "
                f"but num_sequences={self.num_sequences}"
            )

        if self.num_sequence_types is None:
            self.num_sequence_types = max(self.sequence_type_ids) + 1

        if self.num_time_windows is None:
            self.num_time_windows = max(self.time_window_ids) + 1

        kernel_regularizer = _parse_l2_regularizer(self.l2_reg)

        self.sequence_mlps = []
        self.output_lns = []

        for i in range(self.num_sequences):
            layers = []

            for j, units in enumerate(self.hidden_units):
                layers.append(
                    Dense(
                        units,
                        activation=None,
                        use_bias=self.use_bias,
                        kernel_regularizer=kernel_regularizer,
                        name=f"seq_{i}_dense_{j}"
                    )
                )

                if self.use_bn:
                    layers.append(BatchNormalization(name=f"seq_{i}_bn_{j}"))

                layers.append(tf.keras.layers.Activation(self.activation, name=f"seq_{i}_act_{j}"))

                if self.dropout_rate and self.dropout_rate > 0:
                    layers.append(Dropout(self.dropout_rate, name=f"seq_{i}_dropout_{j}"))

            layers.append(
                Dense(
                    self.token_dim,
                    activation=self.output_activation,
                    use_bias=self.use_bias,
                    kernel_regularizer=kernel_regularizer,
                    name=f"seq_{i}_token_projection"
                )
            )

            self.sequence_mlps.append(layers)

            if self.use_layer_norm:
                self.output_lns.append(
                    LayerNormalization(axis=-1, epsilon=1e-6, name=f"seq_{i}_token_ln")
                )

        if self.add_sequence_type_embedding:
            self.sequence_type_embedding = self.add_weight(
                name="sequence_type_embedding",
                shape=(self.num_sequence_types, self.token_dim),
                initializer="glorot_uniform",
                trainable=True
            )

        if self.add_time_window_embedding:
            self.time_window_embedding = self.add_weight(
                name="time_window_embedding",
                shape=(self.num_time_windows, self.token_dim),
                initializer="glorot_uniform",
                trainable=True
            )

        if self.add_position_embedding:
            self.position_embedding = self.add_weight(
                name="position_embedding",
                shape=(self.max_position, self.token_dim),
                initializer="glorot_uniform",
                trainable=True
            )

        super(SequenceTokenizer, self).build(input_shape)

    def _ensure_3d(self, x):
        """
        支持:
        - [B, L, D]：正常序列 embedding
        - [B, D]：退化成长度为 1 的序列
        """
        rank = len(x.shape)

        if rank == 3:
            return x

        if rank == 2:
            return tf.expand_dims(x, axis=1)

        # 动态兜底
        x = tf.reshape(x, [tf.shape(x)[0], -1, tf.shape(x)[-1]])
        return x

    def _get_valid_mask(self, x):
        """
        根据输入 embedding 是否为 0 判断 padding。
        返回: [B, L, 1]

        注意:
        如果底层 embedding 对 padding id 不是 0 向量，
        这里就无法准确识别 padding。
        那种情况下后续最好让输入侧显式传 mask。
        """
        if not self.mask_zero:
            batch_size = tf.shape(x)[0]
            seq_len = tf.shape(x)[1]
            return tf.ones([batch_size, seq_len, 1], dtype=x.dtype)

        mask = tf.reduce_any(tf.not_equal(x, 0.0), axis=-1, keepdims=True)
        return tf.cast(mask, x.dtype)

    def call(self, inputs, training=None):
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]

        all_tokens = []

        for i, x in enumerate(inputs):
            x = self._ensure_3d(x)

            if self.stop_gradient:
                x = tf.stop_gradient(x)

            # 在投影前计算 padding mask
            valid_mask = self._get_valid_mask(x)

            # 每一路序列独立 MLP，Dense 会作用在最后一维
            h = x
            for layer in self.sequence_mlps[i]:
                if isinstance(layer, (Dropout, BatchNormalization)):
                    h = layer(h, training=training)
                else:
                    h = layer(h)

            # 加 sequence type embedding
            if self.add_sequence_type_embedding:
                type_id = self.sequence_type_ids[i]
                type_emb = tf.gather(self.sequence_type_embedding, type_id)
                type_emb = tf.reshape(type_emb, [1, 1, self.token_dim])
                h = h + type_emb * valid_mask

            # 加 time window embedding
            if self.add_time_window_embedding:
                time_id = self.time_window_ids[i]
                time_emb = tf.gather(self.time_window_embedding, time_id)
                time_emb = tf.reshape(time_emb, [1, 1, self.token_dim])
                h = h + time_emb * valid_mask

            # 加 position embedding
            if self.add_position_embedding:
                seq_len = tf.shape(h)[1]
                pos_ids = tf.range(seq_len)
                pos_ids = tf.minimum(pos_ids, self.max_position - 1)
                pos_emb = tf.gather(self.position_embedding, pos_ids)
                pos_emb = tf.expand_dims(pos_emb, axis=0)
                h = h + pos_emb * valid_mask

            if self.use_layer_norm:
                h = self.output_lns[i](h)

            if self.output_zero_for_padding:
                h = h * valid_mask

            all_tokens.append(h)

        output = tf.concat(all_tokens, axis=1)
        return output

    def get_config(self):
        config = {
            "num_sequences": self.num_sequences,
            "token_dim": self.token_dim,
            "hidden_units": self.hidden_units,
            "activation": self.activation,
            "output_activation": self.output_activation,
            "use_bn": self.use_bn,
            "use_layer_norm": self.use_layer_norm,
            "dropout_rate": self.dropout_rate,
            "l2_reg": self.l2_reg,
            "stop_gradient": self.stop_gradient,
            "use_bias": self.use_bias,
            "add_sequence_type_embedding": self.add_sequence_type_embedding,
            "sequence_type_ids": self.sequence_type_ids,
            "num_sequence_types": self.num_sequence_types,
            "add_time_window_embedding": self.add_time_window_embedding,
            "time_window_ids": self.time_window_ids,
            "num_time_windows": self.num_time_windows,
            "add_position_embedding": self.add_position_embedding,
            "max_position": self.max_position,
            "mask_zero": self.mask_zero,
            "output_zero_for_padding": self.output_zero_for_padding,
        }
        base_config = super(SequenceTokenizer, self).get_config()
        base_config.update(config)
        return base_config
