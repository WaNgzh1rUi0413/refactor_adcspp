import re
import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, Flatten, Dropout, BatchNormalization, LayerNormalization


def _parse_l2_regularizer(l2_reg):
    """
    支持:
    1. 0 / 0.0 / None
    2. 1e-7
    3. "l2(0.0000001)"
    """
    if l2_reg is None:
        return None

    if isinstance(l2_reg, (int, float)):
        if l2_reg <= 0:
            return None
        return tf.keras.regularizers.l2(l2_reg)

    if isinstance(l2_reg, str):
        l2_reg = l2_reg.strip()
        if l2_reg in ["0", "0.0", "None", "none", ""]:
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


class FeatureTokenizer(Layer):
    def __init__(
            self,
            num_tokens=None,
            token_dim=64,
            hidden_units=(64,),
            activation="relu",
            output_activation=None,
            use_bn=False,
            use_layer_norm=True,
            dropout_rate=0.0,
            l2_reg=0.0,
            flatten_inputs=True,
            stop_gradient=False,
            use_bias=True,
            name='feature_tokenizer',
            **kwargs
    ):
        """
        Per-Feature Tokenizer

        设计目标：
        - 每个输入 field 独立映射成一个 token
        - 保持 token 与原始 field 的一一对应关系
        - 输出 shape: [B, num_tokens, token_dim]

        参数：
        num_tokens:
            输入特征数量。建议显式配置，用来做校验。
        token_dim:
            每个 token 的输出维度。
        hidden_units:
            每个 field 独立 MLP 的隐藏层。
            例如 [64] 表示 input -> Dense(64) -> Dense(token_dim)
        activation:
            hidden layer 激活函数。
        output_activation:
            输出层激活函数。一般建议 None / linear。
        use_bn:
            是否对每个 field 的 hidden 层使用 BatchNorm。
        use_layer_norm:
            是否对每个输出 token 做 LayerNorm。
            建议打开，后续接 Attention 更稳。
        dropout_rate:
            MLP dropout。
        l2_reg:
            Dense kernel l2 正则。
        flatten_inputs:
            是否 flatten 每个输入 field。
            对 embedding / pooled embedding 建议 True。
        stop_gradient:
            是否阻断 tokenizer 对底层 embedding 的梯度。
            默认 False。
        use_bias:
            Dense 是否使用 bias。
        """
        super(FeatureTokenizer, self).__init__(name=name, **kwargs)

        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.hidden_units = list(hidden_units) if hidden_units is not None else []
        self.activation = activation
        self.output_activation = output_activation
        self.use_bn = use_bn
        self.use_layer_norm = use_layer_norm
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.flatten_inputs = flatten_inputs
        self.stop_gradient = stop_gradient
        self.use_bias = use_bias

        self.flatten_layer = Flatten()
        self.feature_mlps = []
        self.output_lns = []

    @staticmethod
    def _get_input_num(input_shape):
        return len(input_shape) if isinstance(input_shape, (list, tuple)) else 1

    def _check_num_tokens(self, input_num):
        if self.num_tokens is None:
            self.num_tokens = input_num

        if self.num_tokens != input_num:
            raise ValueError(
                f"FeatureTokenizer num_tokens={self.num_tokens}, "
                f"but got {input_num} inputs. Please check yml inputs."
            )

    def _need_dropout(self):
        return self.dropout_rate and self.dropout_rate > 0

    def _make_hidden_layers(self, feature_idx, layer_idx, units, kernel_regularizer):
        layers = [
            Dense(
                units,
                activation=None,
                use_bias=self.use_bias,
                kernel_regularizer=kernel_regularizer,
                name=f"feature_{feature_idx}_dense_{layer_idx}",
            )
        ]

        if self.use_bn:
            layers.append(
                BatchNormalization(name=f"feature_{feature_idx}_bn_{layer_idx}")
            )

        layers.append(
            tf.keras.layers.Activation(
                self.activation,
                name=f"feature_{feature_idx}_act_{layer_idx}",
            )
        )

        if self._need_dropout():
            layers.append(
                Dropout(
                    self.dropout_rate,
                    name=f"feature_{feature_idx}_dropout_{layer_idx}",
                )
            )

        return layers

    def _make_feature_mlp(self, feature_idx, kernel_regularizer):
        layers = []

        for layer_idx, units in enumerate(self.hidden_units):
            layers.extend(
                self._make_hidden_layers(
                    feature_idx=feature_idx,
                    layer_idx=layer_idx,
                    units=units,
                    kernel_regularizer=kernel_regularizer,
                )
            )

        layers.append(
            Dense(
                self.token_dim,
                activation=self.output_activation,
                use_bias=self.use_bias,
                kernel_regularizer=kernel_regularizer,
                name=f"feature_{feature_idx}_token_projection",
            )
        )

        return layers

    def _make_feature_ln(self, feature_idx):
        return LayerNormalization(
            axis=-1,
            epsilon=1e-6,
            name=f"feature_{feature_idx}_token_ln",
        )

    def build(self, input_shape):
        input_num = self._get_input_num(input_shape)
        self._check_num_tokens(input_num)

        kernel_regularizer = _parse_l2_regularizer(self.l2_reg)

        self.feature_mlps = [
            self._make_feature_mlp(i, kernel_regularizer)
            for i in range(self.num_tokens)
        ]

        self.output_lns = [
            self._make_feature_ln(i)
            for i in range(self.num_tokens)
        ] if self.use_layer_norm else []

        super(FeatureTokenizer, self).build(input_shape)

    def call(self, inputs, training=None):
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]

        tokens = []

        for i, x in enumerate(inputs):
            if self.flatten_inputs:
                x = self.flatten_layer(x)
            else:
                x = tf.reshape(x, [tf.shape(x)[0], -1])

            if self.stop_gradient:
                x = tf.stop_gradient(x)

            for layer in self.feature_mlps[i]:
                if isinstance(layer, (Dropout, BatchNormalization)):
                    x = layer(x, training=training)
                else:
                    x = layer(x)

            if self.use_layer_norm:
                x = self.output_lns[i](x)

            # [B, token_dim] -> [B, 1, token_dim]
            x = tf.expand_dims(x, axis=1)
            tokens.append(x)

        output = tf.concat(tokens, axis=1)
        return output

    def get_config(self):
        config = {
            "num_tokens": self.num_tokens,
            "token_dim": self.token_dim,
            "hidden_units": self.hidden_units,
            "activation": self.activation,
            "output_activation": self.output_activation,
            "use_bn": self.use_bn,
            "use_layer_norm": self.use_layer_norm,
            "dropout_rate": self.dropout_rate,
            "l2_reg": self.l2_reg,
            "flatten_inputs": self.flatten_inputs,
            "stop_gradient": self.stop_gradient,
            "use_bias": self.use_bias,
        }
        base_config = super(FeatureTokenizer, self).get_config()
        base_config.update(config)
        return base_config
