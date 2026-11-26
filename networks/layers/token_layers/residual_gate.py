import tensorflow as tf
from tensorflow.keras.layers import Layer


class ResidualGate(Layer):
    def __init__(
        self,
        init_alpha=0.1,
        learnable_alpha=True,
        alpha_mode="scalar",
        use_sigmoid=False,
        clip_alpha=False,
        min_alpha=0.0,
        max_alpha=1.0,
        **kwargs
    ):
        """
        ResidualGate

        作用:
            output = base + alpha * residual

        输入:
            支持 dict:
                {
                  "base": base_tensor,
                  "residual": residual_tensor
                }

            支持 list/tuple:
                [base_tensor, residual_tensor]

        参数:
            init_alpha:
                alpha 初始值，建议 0.1。
            learnable_alpha:
                alpha 是否可学习。
            alpha_mode:
                "scalar": 一个全局标量 alpha。
                "channel": 每个 hidden dim 一个 alpha，shape=[D]。
            use_sigmoid:
                是否对 alpha 做 sigmoid 约束到 0~1。
                如果打开，内部变量是 logit_alpha。
            clip_alpha:
                是否 clip alpha 到 [min_alpha, max_alpha]。
                一般 use_sigmoid 和 clip_alpha 二选一即可。
            min_alpha / max_alpha:
                clip 范围。
        """
        super(ResidualGate, self).__init__(**kwargs)

        self.init_alpha = init_alpha
        self.learnable_alpha = learnable_alpha
        self.alpha_mode = alpha_mode
        self.use_sigmoid = use_sigmoid
        self.clip_alpha = clip_alpha
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha

        self.alpha = None

        if self.alpha_mode not in ["scalar", "channel"]:
            raise ValueError(
                f"ResidualGate alpha_mode only supports 'scalar' or 'channel', "
                f"got {self.alpha_mode}"
            )

    def build(self, input_shape):
        """
        input_shape:
            dict 或 list 的 shape。
        """
        if isinstance(input_shape, dict):
            base_shape = input_shape.get("base", None)
        elif isinstance(input_shape, (list, tuple)):
            base_shape = input_shape[0]
        else:
            raise ValueError("ResidualGate input_shape must be dict or list/tuple.")

        if self.alpha_mode == "scalar":
            alpha_shape = ()
        else:
            # channel alpha: [D]
            hidden_dim = base_shape[-1]
            if hidden_dim is None:
                raise ValueError(
                    "ResidualGate alpha_mode='channel' requires known last dimension."
                )
            alpha_shape = (int(hidden_dim),)

        if self.use_sigmoid:
            # 让 sigmoid(logit_alpha) 约等于 init_alpha
            # 避免 init_alpha=0/1 导致 logit 无穷
            eps = 1e-6
            init = min(max(self.init_alpha, eps), 1.0 - eps)
            init_value = tf.math.log(init / (1.0 - init))
        else:
            init_value = self.init_alpha

        self.alpha = self.add_weight(
            name="alpha",
            shape=alpha_shape,
            initializer=tf.keras.initializers.Constant(init_value),
            trainable=self.learnable_alpha
        )

        super(ResidualGate, self).build(input_shape)

    def _parse_inputs(self, inputs):
        if isinstance(inputs, dict):
            base = inputs.get("base", None)
            residual = inputs.get("residual", None)

            if base is None or residual is None:
                raise ValueError(
                    "ResidualGate dict inputs must contain 'base' and 'residual'."
                )

            return base, residual

        if isinstance(inputs, (list, tuple)):
            if len(inputs) != 2:
                raise ValueError(
                    f"ResidualGate list inputs length must be 2, got {len(inputs)}"
                )
            return inputs[0], inputs[1]

        raise ValueError("ResidualGate inputs must be dict or list/tuple.")

    def call(self, inputs, training=None):
        base, residual = self._parse_inputs(inputs)

        alpha = self.alpha

        if self.use_sigmoid:
            alpha = tf.sigmoid(alpha)

        if self.clip_alpha:
            alpha = tf.clip_by_value(alpha, self.min_alpha, self.max_alpha)

        output = base + alpha * residual

        return output

    def get_config(self):
        config = {
            "init_alpha": self.init_alpha,
            "learnable_alpha": self.learnable_alpha,
            "alpha_mode": self.alpha_mode,
            "use_sigmoid": self.use_sigmoid,
            "clip_alpha": self.clip_alpha,
            "min_alpha": self.min_alpha,
            "max_alpha": self.max_alpha,
        }
        base_config = super(ResidualGate, self).get_config()
        base_config.update(config)
        return base_config