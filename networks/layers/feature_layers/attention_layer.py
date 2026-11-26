import logging
import math

import tensorflow as tf
from tensorflow.keras.layers import Dense

from utils.config.constants import HSTU_PADDING_MASK, HSTU_MASK_VALUE, HSTU_VECTOR_NUM


class RelativeAttentionBias(tf.keras.layers.Layer):
    """
    RelativeAttentionBias：HSTU网络RAB模块实现，主要完成相对位置距离编码模块(不包含相对时间编码)
    该层计算序列中每一项的相对位置，并使用embedding表示相对距离
    """

    def __init__(self, num_heads, relative_attention_num_buckets=32, relative_attention_max_distance=128,
                 binning_divisor=0.301):
        """
        初始化 RelativeAttentionBias
        :param num_heads:多头自注意力机制中的head数量
        :param relative_attention_num_buckets:编码数量，不同的相对位置距离会被映射到编码数量区间内
        :param relative_attention_max_distance:最大相对距离
        """
        super().__init__()
        self.num_heads = num_heads
        self.relative_attention_num_buckets = relative_attention_num_buckets
        self.relative_attention_max_distance = relative_attention_max_distance
        self.relative_position_attention_bias = tf.keras.layers.Embedding(self.relative_attention_num_buckets,
                                                                          self.num_heads)
        self.relative_time_attention_bias = tf.keras.layers.Embedding(self.relative_attention_max_distance,
                                                                      self.num_heads)
        self.binning_divisor = binning_divisor

    def call(self, inputs, training=True, **kwargs):
        """
        根据输入序列长度生成相对位置距离编码
        :param inputs: 字典，包括q:query输入，k:key输入，time_feature:字典输入
        :param training: 是否是训练阶段
        :return:相对位置和相对时间编码矩阵
        """
        q = inputs["q"]
        k = inputs["k"]
        time_feature = inputs["time_feature"]
        query_length, key_length = tf.shape(q)[2], tf.shape(k)[2]
        query_position = tf.range(query_length)[:, None]
        key_position = tf.range(key_length)[None, :]
        relative_position = key_position - query_position
        relative_position_bucket = self._relative_position_bucket(
            relative_position, bidirectional=False, num_buckets=self.relative_attention_num_buckets,
            max_distance=self.relative_attention_max_distance
        )
        position_values = self.relative_position_attention_bias(relative_position_bucket)
        position_values = tf.transpose(position_values, [2, 0, 1])

        if time_feature is not None:
            bucketed_timestamps = self._binning_fn(tf.expand_dims(time_feature, 2) - tf.expand_dims(time_feature, 1))
            time_values = self.relative_time_attention_bias(bucketed_timestamps)
            time_values = tf.transpose(time_values, [0, 3, 1, 2])
            values = time_values + position_values
        else:
            values = position_values
        return values

    def _binning_fn(self, x):
        abs_x = tf.abs(x)
        clamped_x = tf.maximum(abs_x, 1)
        log_x = tf.math.log(tf.cast(clamped_x, tf.float64))
        result = tf.minimum(tf.cast(log_x / self.binning_divisor, tf.int64), self.relative_attention_max_distance)
        return tf.maximum(tf.minimum(result, self.relative_attention_max_distance), 0)

    @staticmethod
    def _relative_position_bucket(relative_position, bidirectional=True, num_buckets=32, max_distance=128):
        """
        处理相对位置距离矩阵，将其映射到num_buckets范围内
        :param relative_position:相对位置距离矩阵
        :param bidirectional:是否使用双向距离编码
        :param num_buckets:编码数量，不同的相对位置距离会被映射到编码数量区间内
        :param max_distance:最大相对距离
        :return:相对位置编码矩阵
        """
        relative_buckets = 0
        if bidirectional:
            num_buckets //= 2
            relative_buckets += tf.cast(relative_position > 0, tf.int32) * num_buckets
            relative_position = tf.abs(relative_position)
        else:
            relative_position = -tf.minimum(relative_position, tf.zeros_like(relative_position))
        max_exact = num_buckets // 2
        is_small = relative_position < max_exact
        relative_position_if_large = max_exact + tf.cast(
            tf.math.log(tf.cast(relative_position, tf.float32) / max_exact) /
            tf.math.log(tf.cast(max_distance, tf.float32) / max_exact) * (num_buckets - max_exact),
            tf.int32
        )
        relative_position_if_large = tf.minimum(relative_position_if_large, num_buckets - 1)

        relative_buckets += tf.where(is_small, relative_position, relative_position_if_large)
        return relative_buckets


class PointwiseAggregatedAttention(tf.keras.layers.Layer):
    """
    PointwiseAggregatedAttention：HSTU网络中的attention机制实现
    实现包括self-attention, rab模块和casual mask
    """

    def __init__(self, dim_model, num_heads, relative_attention_num_buckets=128,
                 relative_attention_max_distance=128, binning_divisor=0.301):
        """
        初始化 PointwiseAggregatedAttention
        :param dim_model: q,k,v,u矩阵的维度
        :param num_heads: 多头自注意力机制的head数量
        :param relative_attention_num_buckets:编码数量，不同的相对位置距离会被映射到编码数量区间内
        :param relative_attention_max_distance:最大相对距离
        """
        super().__init__()
        self.num_heads = num_heads
        if dim_model % num_heads != 0 or num_heads <= 0:
            raise ValueError("dim_model needs to be divisible by num_heads.")
        self.head_dim = dim_model // num_heads
        self.rab = RelativeAttentionBias(self.num_heads,
                                         relative_attention_num_buckets=relative_attention_num_buckets,
                                         relative_attention_max_distance=relative_attention_max_distance,
                                         binning_divisor=binning_divisor
                                         )

    def split_heads(self, x, batch_size):
        """
        将输入x根据多头自注意力的head数量切分为多组
        :param x:输入tensor矩阵
        :param batch_size:batch_size
        :return:切分后的矩阵
        """
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.head_dim))
        return tf.transpose(x, [0, 2, 1, 3])

    def call(self, inputs, training=True, **kwargs):
        """
        采用注意力机制根据输入的q,k,v矩阵生成新的v矩阵
        :param inputs: tensor字典，包含以下内容： v:value矩阵；k:key矩阵；q:query矩阵，time_feature：时间特征
        :param training: 是否是训练阶段
        :return:处理后的value矩阵
        """
        q = inputs["q"]
        k = inputs["k"]
        v = inputs["v"]
        time_feature = inputs["time_feature"]
        padding_mask = inputs["padding_mask"]

        batch_size = tf.shape(q)[0]
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        attention_scores = tf.matmul(q, k, transpose_b=True)
        rab = self.rab({"q": q, "k": k, "time_feature": time_feature}, training=training)
        att_w_bias = attention_scores + rab
        if padding_mask is not None:
            padding_num = HSTU_MASK_VALUE
            padding_mask = tf.cast(padding_mask, dtype=tf.float32)
            padding_mask = tf.expand_dims(padding_mask, 1)
            padding_mask = tf.expand_dims(padding_mask, 1)
            padding_mask = tf.tile(padding_mask, [1, self.num_heads, tf.shape(q)[2], 1])
            att_w_bias += padding_mask * padding_num
            att_w_bias = tf.nn.silu(att_w_bias) / math.sqrt(self.head_dim)
        else:
            att_w_bias = tf.nn.silu(att_w_bias) / math.sqrt(self.head_dim)
        att_w_bias_masked = tf.linalg.band_part(att_w_bias, num_lower=-1, num_upper=0)
        av = tf.matmul(att_w_bias_masked, v)
        av = tf.transpose(av, [0, 2, 1, 3])
        av = tf.reshape(av, (batch_size, -1, self.num_heads * self.head_dim))
        return av


class HSTUBlock(tf.keras.layers.Layer):
    """
    实现单层HSTU模块
    参考论文Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers
    """

    def __init__(self, dim_model, num_heads, seq_length, position_bucket, binning_divisor):
        """
        初始化 HSTUBlock
        :param dim_model: q,k,v,u矩阵的维度
        :param num_heads: 多头自注意力机制的head数量
        :param seq_length:序列长度
        """
        super().__init__()
        self.f2 = None
        self.pointwise_attn = None
        self.f1 = None
        self.dim_model = dim_model
        self.num_heads = num_heads
        self.seq_length = seq_length
        self.position_bucket = position_bucket
        self.binning_divisor = binning_divisor

    def build(self, input_shape):
        """
        构建HSTUBlock模块
        :param input_shape: 输入张量的shape
        """
        self.f1 = tf.keras.layers.Dense(self.dim_model * HSTU_VECTOR_NUM, activation=tf.nn.silu)
        self.pointwise_attn = PointwiseAggregatedAttention(self.dim_model, self.num_heads,
                                                           relative_attention_num_buckets=self.position_bucket,
                                                           relative_attention_max_distance=self.seq_length,
                                                           binning_divisor=self.binning_divisor
                                                           )
        self.f2 = tf.keras.layers.Dense(self.dim_model)
        self.batch_norm = tf.keras.layers.BatchNormalization()
        super().build(input_shape)

    def call(self, inputs, training=True, **kwargs):
        """
        调用HSTU block
        :param inputs: 字典，包含input:序列特征embedding，time_feature:时间原始输入
        :param training: 是否是训练阶段
        :return: 使用HSTU block聚合信息后的矩阵，其shape和input的shape相同
        """
        inputs_proj = self.f1(inputs["input"])
        u, v, q, k = tf.split(inputs_proj, HSTU_VECTOR_NUM, axis=-1)
        attn_inputs = {"v": v, "k": k, "q": q, "time_feature": inputs["time_feature"],
                       "padding_mask": inputs["padding_mask"]}
        av = self.pointwise_attn(attn_inputs, training=training)
        output = self.f2(self.batch_norm(av * u, training=training))
        return output


class HSTULayer(tf.keras.layers.Layer):
    """
    实现HSTU网络
    参考论文Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers
    """

    def __init__(self, dim_model, num_heads, num_layers, seq_length, use_fusion_layer=False, name=None, is_reverse=True,
                 position_bucket=3, is_cast=False, binning_divisor=0.301, **kwargs):
        """
        初始化 HSTU网络
        :param dim_model: q,k,v,u矩阵的维度
        :param num_heads: 多头自注意力机制的head数量
        :param num_layers: 堆叠的HSTU block数量
        :param seq_length:序列长度
        :param use_fusion_layer: 是否在启动HSTU模块前使用dense网络做处理
        """
        super().__init__(name=name, **kwargs)
        self.dim_model = dim_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.seq_length = seq_length
        self.fusion_layer = None
        self.hstu_layers = None
        self.use_fusion_layer = use_fusion_layer
        self.is_reverse = is_reverse
        self.position_bucket = position_bucket
        self.is_cast = is_cast
        self.binning_divisor = binning_divisor

    def build(self, input_shape):
        """
        构建HSTU网络
        :param input_shape: 输入张量的shape
        """
        self.hstu_layers = []
        for _ in range(self.num_layers):
            hstu_block = HSTUBlock(self.dim_model, self.num_heads, self.seq_length, self.position_bucket,
                                   self.binning_divisor)
            self.hstu_layers.append(hstu_block)
        if self.use_fusion_layer:
            self.fusion_layer = Dense(self.dim_model, use_bias=False)
        super().build(input_shape)

    def call(self, inputs, training=True, **kwargs):
        """
        调用HSTU网络
        :param inputs: 字典，包含input:序列特征embedding，time_feature:时间原始输入
        :param training:是否是训练阶段
        :return:使用HSTU block聚合信息后的矩阵
        """
        hstu_input = inputs["input"]
        time_feature = inputs.get("time_feature")
        mask_input = inputs.get("mask_input")

        if self.is_reverse:
            hstu_input = tf.reverse(hstu_input, axis=[1])

        if self.is_cast:
            time_feature = tf.strings.to_number(time_feature, out_type=tf.int64)

        padding_mask = None
        if mask_input is not None:
            padding_mask = tf.cast(tf.math.equal(mask_input, HSTU_PADDING_MASK), tf.float32)
        if self.use_fusion_layer:
            output = self.fusion_layer(hstu_input)
        else:
            output = hstu_input
        for layer in self.hstu_layers:
            output = layer({"input": output, "time_feature": time_feature,
                            "padding_mask": padding_mask}, training) + output
        return output
