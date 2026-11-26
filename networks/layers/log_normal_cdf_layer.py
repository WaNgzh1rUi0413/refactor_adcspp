import tensorflow as tf
import math
from tensorflow.keras.layers import Layer


class LogNormalCDFLayer(Layer):
    """
    对数正态分布CDF层：计算final_logit = Φ((ln(bid_price) - miu)/sigma)
    其中 bid_price ~ 对数正态分布（因ln(bid_price) ~ 正态分布）
    """

    def __init__(self, name, **kwargs):
        super(LogNormalCDFLayer, self).__init__(name=name, **kwargs)

    def call(self, inputs, training=None, **kwargs):
        # 1. 处理冗余维度 (None, 1, 1) → (None, 1)（移除轴1的冗余维度）
        miu, sigma, fm_logit, linear_logit, bid_price = inputs
        miu = tf.squeeze(miu, axis=1)
        sigma = tf.squeeze(sigma, axis=1)
        linear_logit = tf.squeeze(linear_logit, axis=1)

        # 2. bid_price安全处理（对数正态分布要求bid_price > 0）
        bid_price = tf.clip_by_value(bid_price, 1e-6, tf.float32.max)
        log_bid = tf.math.log(bid_price)

        # 3. 特征融合（新增一阶线性特征）
        miu = miu + fm_logit + linear_logit  # 融合FM交互+一阶线性特征
        sigma = sigma + fm_logit  # sigma仅融合FM交互

        # 4. sigma安全处理（确保>0，避免除零）
        sigma = tf.nn.softplus(sigma)  # softplus确保sigma > 0
        sigma = tf.clip_by_value(sigma, 1e-4, 10.0)  # 限制极端值

        # 5. 计算对数正态分布CDF（等价于正态分布CDF(ln(x))）
        z_score = (log_bid - miu) / sigma
        final_logit = 0.5 * (1 + tf.math.erf(z_score / math.sqrt(2)))  # 标准正态CDF
        final_logit = tf.clip_by_value(final_logit, 1e-6, 1 - 1e-6)  # 概率范围约束

        return final_logit

    def get_config(self):
        return super(LogNormalCDFLayer, self).get_config()
