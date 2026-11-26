import tensorflow as tf
from tensorflow.keras.layers import Layer


class FMLayer(Layer):
    """FM部分，负责捕捉二阶特征交互"""

    def __init__(self, name, **kwargs):
        super(FMLayer, self).__init__(name=name)

    def call(self, inputs, training=None, **kwargs):
        # inputs: 包含多个特征向量的列表，[(batch_size, 1, embedding_size)] * feature_num
        embeddings = tf.concat(inputs, axis=1)  # 拼接后形状：(batch_size, n, d)，n是特征数，d是嵌入维度

        # 计算二阶交互
        square_of_sum = tf.square(tf.reduce_sum(embeddings, axis=1))  # (batch_size, d)
        sum_of_square = tf.reduce_sum(tf.square(embeddings), axis=1)  # (batch_size, d)
        fm_second_order = 0.5 * tf.reduce_sum(
            square_of_sum - sum_of_square,
            axis=1,
            keepdims=True
        )  # (batch_size, 1)

        return fm_second_order

    def get_config(self):
        config = super(FMLayer, self).get_config()
        config.update({
            'name': self.name
        })
        return config