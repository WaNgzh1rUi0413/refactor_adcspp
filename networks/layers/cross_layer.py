import tensorflow as tf
from tensorflow.keras.initializers import glorot_normal
from tensorflow.keras.layers import Layer


class MultiCrossLayer(Layer):
    def __init__(self, dcn_version='v2', seed=1024, num_layers=2, name=None, **kwargs):
        super(MultiCrossLayer, self).__init__(name=name, **kwargs)
        self.dcn_version = dcn_version.lower()  # 统一转小写防止手抖
        self.seed = seed
        self.num_layers = num_layers
        self.embedding_dim = None
        self.cross_weights = []
        self.cross_biases = []

    def build(self, input_shape):
        # 兼容处理输入是 (Batch, F*E) 或者 (Batch, F, E) 的情况
        self.embedding_dim = int(input_shape[-1])

        for i in range(self.num_layers):
            seed = self.seed + i

            # v1 是列向量 (d, 1)；v2 是全矩阵 (d, d)
            if self.dcn_version == 'v1':
                w_shape = (self.embedding_dim, 1)
            else:
                w_shape = (self.embedding_dim, self.embedding_dim)

            cross_w = self.add_weight(
                shape=w_shape,
                initializer=glorot_normal(seed=seed),
                name=f"cross_w_{self.name}_layer_{i}"
            )
            cross_b = self.add_weight(
                shape=(self.embedding_dim, 1),
                initializer=glorot_normal(seed=seed),
                name=f"cross_b_{self.name}_layer_{i}"
            )
            self.cross_weights.append(cross_w)
            self.cross_biases.append(cross_b)

        super(MultiCrossLayer, self).build(input_shape)

    def call(self, inputs, training=None, **kwargs):
        # inputs 形状: (Batch, d) -> 扩展后: (Batch, d, 1)
        x0 = tf.expand_dims(inputs, axis=-1)
        xl = tf.expand_dims(inputs, axis=-1)

        for i in range(self.num_layers):
            if self.dcn_version == 'v1':
                # 显式指定沿倒数第二个轴（即 d 轴）做内积
                xlw = tf.tensordot(xl, self.cross_weights[i], axes=(len(xl.shape) - 2, 0))
                xl = tf.matmul(x0, xlw) + self.cross_biases[i] + xl
            else:
                # 💡 【核心修改】使用 ... 替代固定的 b，完美支持动态 batch 和各类复杂维度的分布式训练
                xlw = tf.einsum('ij, ...jk->...ik', self.cross_weights[i], xl)
                xlw_b = xlw + self.cross_biases[i]
                xl = x0 * xlw_b + xl  # 矩阵 Hadamard 积

        # 剥离最后扩展的 1 维，返回 (Batch, d)
        xl = tf.squeeze(xl, axis=-1)
        return xl

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = {
            'dcn_version': self.dcn_version,
            'seed': self.seed,
            'num_layers': self.num_layers
        }
        base_config = super(MultiCrossLayer, self).get_config()
        base_config.update(config)
        return base_config