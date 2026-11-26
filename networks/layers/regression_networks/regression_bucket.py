import tensorflow as tf


# 时长分桶回归层
class BucketRegressionLayer(tf.keras.layers.Layer):
    """
    自定义的分桶回归层，用于处理分桶概率分布的输入并计算预测值。
    :param buckets: 分桶的边界值列表，长度必须至少为2。
    :param strategy: 计算回归值的策略，可选'midpoint'或'expectation'。
    :param **kwargs: 其他父类参数。
    """

    def __init__(self, buckets, strategy='midpoint', **kwargs):
        super().__init__(**kwargs)
        if len(buckets) < 2:
            raise ValueError("buckets must have at least 2 elements.")
        if strategy not in ['midpoint', 'expectation']:
            raise ValueError(f"Invalid strategy '{strategy}'. Expected 'midpoint' or 'expectation'.")
        self.buckets = tf.constant(buckets, dtype=tf.float32)  # 将分桶边界值转换为常量张量
        self.strategy = strategy  # 设置计算策略

    def call(self, inputs):
        """
        前向传播计算。
        :param inputs: 分桶概率分布，形状为 [batch_size, num_buckets]。
        :return:预测值，形状为 [batch_size, 1]。
        """
        # inputs: 分桶概率分布 [batch_size, num_buckets]
        probs = inputs

        if self.strategy == 'midpoint':
            # 计算每个桶的中点值
            midpoints = (self.buckets[1:] + self.buckets[:-1]) / 2
            # 添加最后一个桶的上界估计
            last_bucket = self.buckets[-1] + (self.buckets[-1] - self.buckets[-2]) / 2
            midpoints = tf.concat([midpoints, [last_bucket]], axis=0)

            # 加权平均
            return tf.reduce_sum(probs * midpoints, axis=-1, keepdims=True)

        if self.strategy == 'expectation':
            # 使用整个桶区间计算期望
            bucket_ranges = tf.stack([self.buckets[:-1], self.buckets[1:]], axis=1)
            # 假设桶内均匀分布
            bucket_means = tf.reduce_mean(bucket_ranges, axis=1)
            # 最后一个桶特殊处理
            last_mean = self.buckets[-1] + (self.buckets[-1] - self.buckets[-2]) / 2
            bucket_means = tf.concat([bucket_means, [last_mean]], axis=0)

            return tf.reduce_sum(probs * bucket_means, axis=-1, keepdims=True)

        else:
            raise ValueError(f"Invalid strategy '{self.strategy}'. Expected 'midpoint' or 'expectation'.")

    def get_config(self):
        """
        获取层的配置信息。
        :return: 包含层配置的字典。
        """
        config = super().get_config()
        config.update({"buckets": self.buckets.numpy().tolist(),
                       "strategy": self.strategy})
        return config
