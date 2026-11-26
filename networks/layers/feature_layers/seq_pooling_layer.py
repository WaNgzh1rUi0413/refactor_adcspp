import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras import initializers


class SeqPoolingLayer(Layer):
    """
    序列池化层，将 (batch_size, sequence_length, d) 的序列转换为 (batch_size, 1, d)。
    
    支持多种池化方式：
    - mean: 平均池化（默认）
    - max: 最大池化
    - sum: 加和池化
    - first: 使用序列的第一个元素
    - last: 使用序列的最后一个元素
    - weighted: 加权池化（使用手动配置的权重）
    - exponential: 指数衰减加权求和
    - learnable: 可学习权重求和
    """

    def __init__(self, pooling_type="mean", pooling_weights=None, decay_rate=0.9, **kwargs):
        super(SeqPoolingLayer, self).__init__(**kwargs)
        self.pooling_type = pooling_type.lower()
        self.pooling_weights = pooling_weights
        self.decay_rate = decay_rate

        if self.pooling_type == "weighted" and self.pooling_weights is None:
            raise ValueError("Pooling weights must be provided when using 'weighted' pooling type")

        if self.pooling_type == "exponential" and (self.decay_rate <= 0 or self.decay_rate >= 1):
            raise ValueError("Decay rate must be in (0, 1) for 'exponential' pooling type")

        if self.pooling_type not in ["mean", "max", "sum", "first", "last", "weighted", "exponential", "learnable"]:
            raise ValueError(f"Unsupported pooling type: {pooling_type}")

    def build(self, input_shape):
        batch_size, sequence_length, d = input_shape

        if self.pooling_type == "weighted":
            if self.pooling_weights is not None and len(self.pooling_weights) != sequence_length:
                raise ValueError(
                    f"Weight length ({len(self.pooling_weights)}) must match sequence length ({sequence_length})")

        if self.pooling_type == "learnable":
            self.learnable_weights = self.add_weight(
                shape=(sequence_length, 1),
                initializer=initializers.Constant(1.0 / sequence_length),
                trainable=True,
                name="learnable_weights"
            )

        super(SeqPoolingLayer, self).build(input_shape)

    def call(self, inputs, training=None, **kwargs):
        if self.pooling_type == "mean":
            return tf.reduce_mean(inputs, axis=1, keepdims=True)

        elif self.pooling_type == "max":
            return tf.reduce_max(inputs, axis=1, keepdims=True)

        elif self.pooling_type == "sum":
            return tf.reduce_sum(inputs, axis=1, keepdims=True)

        elif self.pooling_type == "first":
            return inputs[:, 0:1, :]

        elif self.pooling_type == "last":
            return inputs[:, -1:, :]

        elif self.pooling_type == "weighted":
            weights = tf.constant(self.pooling_weights, dtype=tf.float32)
            weights = tf.reshape(weights, [1, -1, 1])
            weighted_sum = tf.reduce_sum(inputs * weights, axis=1, keepdims=True)
            return weighted_sum

        elif self.pooling_type == "exponential":
            seq_len = tf.shape(inputs)[1]
            positions = tf.range(seq_len, dtype=tf.float32)
            weights = tf.pow(self.decay_rate, positions)
            weights = tf.reshape(weights, [1, -1, 1])
            weighted_sum = tf.reduce_sum(inputs * weights, axis=1, keepdims=True)
            return weighted_sum

        elif self.pooling_type == "learnable":
            # 使用softmax确保权重非负且和为1
            weights = tf.nn.softmax(self.learnable_weights, axis=0)
            weighted_sum = tf.reduce_sum(inputs * weights, axis=1, keepdims=True)
            return weighted_sum

        return None

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 1, input_shape[2])

    def get_config(self):
        config = super(SeqPoolingLayer, self).get_config()
        config.update({
            "pooling_type": self.pooling_type,
            "pooling_weights": self.pooling_weights,
            "decay_rate": self.decay_rate
        })
        return config
