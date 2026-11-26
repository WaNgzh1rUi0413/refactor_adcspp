import tensorflow as tf
from tensorflow.keras.layers import Layer


class PQCLayer(Layer):
    """
    PQC层：接收外部配置生成的p/q/c输出，计算最终竞胜率
    """

    def __init__(self, name, **kwargs):
        super(PQCLayer, self).__init__(name=name, **kwargs)

    def call(self, inputs, training=None, **kwargs):
        # 1. 处理冗余维度 (None, 1, 1) → (None, 1)（移除轴1的冗余维度）
        p, q, c, fm_logit, linear_logit, bid_price = inputs
        p = tf.squeeze(p, axis=1)
        q = tf.squeeze(q, axis=1)
        c = tf.squeeze(c, axis=1)
        linear_logit = tf.squeeze(linear_logit, axis=1)

        # 2. 融合特征（保持原逻辑：p结合FM，q结合线性特征）
        p_with_fm = p + fm_logit  # p融合FM交互信息
        q_with_linear = q + linear_logit  # q融合线性特征

        # 3. 数值安全处理
        bid_price = tf.clip_by_value(bid_price, clip_value_min=1e-6, clip_value_max=tf.float32.max)
        denominator = bid_price + c
        denominator = tf.clip_by_value(denominator, clip_value_min=1e-6, clip_value_max=tf.float32.max)

        # 4. 计算最终竞胜率
        final_logit = (p_with_fm * bid_price + q_with_linear) / denominator
        final_logit = tf.clip_by_value(final_logit, clip_value_min=1e-6, clip_value_max=1 - 1e-6)
        return tf.squeeze(final_logit)

    def get_config(self):
        config = super(PQCLayer, self).get_config()
        return config
