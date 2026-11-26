import tensorflow as tf
from tensorflow.keras.layers import Layer, Concatenate

from networks.layers.mlp import MLP


class PoolingFeatureAggregator(Layer):
    """
    特征聚合器, 将多个特征向量通过简单Pooling或FM机制聚合成一个新的特征向量
    输入包含多个特征向量的列表，[(batch_size, 1, embedding_size)] * feature_num
    如果embedding_size不同, 则必须配置input_mlp将特征映射至同一维度

    :param use_2nd_cross: 是否使用二阶交叉信息, 类似于FM
    :param input_mlp_conf: 输入MLP层的配置项, 如为None, 则不配置对应层
    :param output_mlp_conf: 输出MLP层的配置项, 如为None, 则不配置对应层
    """

    def __init__(self,
                 use_2nd_cross=False,
                 input_mlp_conf=None,
                 output_mlp_conf=None,
                 name='feature_aggregator',
                 **kwargs):
        super(PoolingFeatureAggregator, self).__init__(name=name, **kwargs)
        self.use_2nd_cross = use_2nd_cross
        self.input_mlp_conf = input_mlp_conf
        self.output_mlp_conf = output_mlp_conf
        self.input_mlps = []
        self.output_mlp = None

    def build(self, input_shape):
        # 如果没有使用input layer统一映射为同一维度，检查所有输入的最后一维是否相同
        feature_dims = [shape[-1] for shape in input_shape]
        if len(set(feature_dims)) > 1 and self.input_mlp_conf is None:
            raise ValueError("All input features must have the same embedding dimension")

        if self.input_mlp_conf:
            self.input_mlps = [
                MLP(**self.input_mlp_conf, name=f'input_mlp_{i}')
                for i in range(len(input_shape))
            ]

        if self.output_mlp_conf:
            self.output_mlp = MLP(**self.output_mlp_conf, name='output_mlp')

        super(PoolingFeatureAggregator, self).build(input_shape)

    def call(self, inputs):
        # inputs: 包含多个特征向量的列表，[(batch_size, 1, embedding_size)] * feature_num

        if self.input_mlps:
            # [(batch_size, 1, embedding_size_i)] -> [(batch_size, 1, embedding_size)]
            inputs = [self.input_mlps[i](inputs[i]) for i in range(len(inputs))]

        # 计算一阶项
        linear_sum = tf.add_n(inputs)  # (batch_size, 1, embedding_size)

        # 计算二阶交互项
        if self.use_2nd_cross:
            sum_square = tf.square(linear_sum)
            square_sum = tf.add_n([tf.square(x) for x in inputs])
            interaction = 0.5 * tf.subtract(sum_square, square_sum)  # (batch_size, 1, embedding_size)

            # 拼接一阶、二阶项
            concat_features = Concatenate()([linear_sum, interaction])  # (batch_size, 1, 2*embed_dim)
        else:
            concat_features = linear_sum

        # 输出层变换
        if self.output_mlp:
            output = self.output_mlp(concat_features)  # (batch_size, 1, output_dim)
        else:
            output = concat_features

        return output

    def get_config(self):
        config = {'input_mlp_conf': self.input_mlp_conf,
                  'output_mlp_conf': self.output_mlp_conf}
        base_config = super(PoolingFeatureAggregator, self).get_config()
        base_config.update(config)
        return base_config
