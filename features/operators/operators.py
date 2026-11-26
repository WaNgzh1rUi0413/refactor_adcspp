import logging
import re
from typing import Dict, Optional

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import regularizers, initializers
from tensorflow.keras.initializers import RandomUniform, RandomNormal, GlorotUniform, Zeros, TruncatedNormal
from tensorflow.keras.layers import Layer
from tensorflow.keras.regularizers import Regularizer

from utils.config import constants
from utils.math import weird_division


class IdentityLayer(Layer):
    """
    直接返回输入值的Identity层，不做任何修改。
    """

    def __init__(self, **kwargs):
        """
        初始化Identity层
        :param **kwargs: 继承自父类的关键字参数
        """
        super().__init__(**kwargs)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """
        执行层的前向传播
        :param inputs: 输入张量
        :return: 与输入相同的张量
        """
        return inputs

    def compute_output_shape(self, input_shape: tf.TensorShape) -> tf.TensorShape:
        """
        计算输出张量的形状
        :param input_shape: 输入张量的形状
        :return: 与输入相同的形状
        """
        return input_shape

    def get_config(self) -> dict:
        """
        获取层的配置信息
        :return: 包含层配置的字典
        """
        base_config = super().get_config()
        return {**base_config}


class AutoDis(layers.Layer):
    def __init__(self, embedding_size, dense_feature_num=1, temp=0.02, bins=50,
                 use_log_transform=False, **kwargs):
        """
        诺亚自研 连续值特征处理
        :param dense_feature_num: 连续特征个数
        :param embedding_size: embedding 大小
        :param temp: FLOAT 温度系数 控制离散分布离散程度
        :param bins: INT 分桶数
        :param use_log_transform: BOOL 是否使用分段log变化处理数据
        :param kwargs:
        """
        self.dense_feature_num = dense_feature_num
        self.embedding_size = embedding_size
        self.temp = temp
        self.bins = bins
        self.controller_w1 = None
        self.controller_w2 = None
        self.meta_embedding = None
        self.use_log_transform = use_log_transform
        if self.use_log_transform:
            logging.info("using log transform for AutoDis")
        super(AutoDis, self).__init__(**kwargs)

    def build(self, input_shape):
        """
        构建网络层
        :param input_shape: 输入的tensor的shape
        :return:
        """
        self.controller_w1 = self.add_weight(name="controller_w1",
                                             shape=(self.dense_feature_num, 1, self.bins),
                                             initializer=tf.compat.v1.random_uniform_initializer(-0.001, 0.001))
        self.controller_w2 = self.add_weight(name="controller_w2",
                                             shape=(self.dense_feature_num, self.bins, self.bins),
                                             initializer=tf.compat.v1.random_uniform_initializer(-0.001, 0.001))
        self.meta_embedding = self.add_weight(name="meta_embedding",
                                              shape=(self.dense_feature_num, self.bins, self.embedding_size),
                                              initializer=tf.compat.v1.random_uniform_initializer(-0.001, 0.001))
        super(AutoDis, self).build(input_shape)

    def _safe_log_transform(self, x):
        """
        分段log变换，[0, 1]区域线性变换，对CTR等值域在[0,1]的特征不做额外处理，大值区域log变换，负值映射为0
        :param x: 需要变换的tensor
        :return log_x: 变换后的tensor
        """
        linear_mask = tf.cast(x < 1.0, tf.float32)
        log_mask = tf.cast(x >= 1.0, tf.float32)

        safe_x = tf.maximum(x, 1.0)
        # log结果+1，保证值域连续
        log_x = linear_mask * x + (log_mask * tf.math.log(safe_x) + 1.0)

        return log_x

    def call(self, inputs: Dict[str, tf.Tensor], training: Optional[bool] = None, **kwargs):
        """
        :param inputs: dense特征原始值
        :param training: 是否是训练阶段
        :param kwargs:
        :return: 处理后的dense特征的稠密向量
        """
        if self.use_log_transform:
            inputs = self._safe_log_transform(inputs)
        cont_inputs = tf.transpose(a=tf.expand_dims(inputs, 2), perm=[1, 0, 2])
        h_logits = tf.nn.leaky_relu(tf.matmul(cont_inputs, self.controller_w1))
        h_logits = tf.matmul(h_logits, self.controller_w2) + h_logits
        temp = self.temp

        score = tf.nn.softmax(weird_division(h_logits, temp))
        dense_feat_embed = tf.matmul(score, self.meta_embedding)
        dense_feat_embed = tf.transpose(a=dense_feat_embed, perm=[1, 0, 2])
        return dense_feat_embed

    def get_config(self):
        config = {
            'dense_feature_num': self.dense_feature_num,
            'embedding_size': self.embedding_size,
            'temp': self.temp,
            'bins': self.bins,
            'use_log_transform': self.use_log_transform
        }
        base_config = super(AutoDis, self).get_config()
        base_config.update(config)
        return base_config

    def compute_output_shape(self, input_shape):
        return None, self.dense_feature_num, self.embedding_size


class DenseSeqEmbedding(layers.Layer):
    """
    dense_seq 连续值序列的逐元素 AutoDis 编码包装层。

    语义：结构对齐 sparse_seq（整条序列共享一套编码参数、输出 [batch, seq_len, emb]），
    每个元素像 dense 一样用同一个 AutoDis(dense_feature_num=1) 独立编码。

    实现：
      [batch, seq_len] -> reshape -> [batch*seq_len, 1]
      -> AutoDis(dense_feature_num=1) -> [batch*seq_len, 1, emb]
      -> reshape -> [batch, seq_len, emb]

    注意不要用 dense_feature_num=seq_len：那会让每个位置各有一套独立的 controller/meta
    权重，既不像 sparse_seq 的共享表，也不像 dense 的"单个 AutoDis 作用在每个元素上"。
    """

    def __init__(self, embedding_size, temp=0.02, bins=50, use_log_transform=False, **kwargs):
        """
        :param embedding_size: embedding 大小
        :param temp: AutoDis 温度系数，控制离散分布离散程度
        :param bins: AutoDis 分桶数
        :param use_log_transform: 是否使用分段 log 变换
        :param kwargs:
        """
        super().__init__(**kwargs)
        self.embedding_size = embedding_size
        self.temp = temp
        self.bins = bins
        self.use_log_transform = use_log_transform
        # 每个元素都用同一个共享 AutoDis（dense_feature_num=1），所有位置/序列共享参数
        self.autodis = AutoDis(
            embedding_size=embedding_size,
            dense_feature_num=1,
            temp=temp,
            bins=bins,
            use_log_transform=use_log_transform,
        )

    def call(self, inputs, training=None, **kwargs):
        """
        :param inputs: dense_seq 原始值 [batch, seq_len]
        :param training: 是否是训练阶段
        :return: [batch, seq_len, embedding_size]
        """
        batch = tf.shape(inputs)[0]
        seq_len = tf.shape(inputs)[1]
        flat = tf.reshape(inputs, [-1, 1])          # [batch*seq_len, 1]
        embedded = self.autodis(flat, training=training)  # [batch*seq_len, 1, emb]
        out = tf.reshape(embedded, [batch, seq_len, self.embedding_size])  # [batch, seq_len, emb]
        return out

    def compute_output_shape(self, input_shape):
        # input_shape: (batch, seq_len) -> (batch, seq_len, embedding_size)
        return input_shape[:-1] + (self.embedding_size,)

    def get_config(self):
        config = {
            'embedding_size': self.embedding_size,
            'temp': self.temp,
            'bins': self.bins,
            'use_log_transform': self.use_log_transform,
        }
        base_config = super().get_config()
        base_config.update(config)
        return base_config


class CustomEmbedding(layers.Layer):
    """
    自定义Embedding层，支持灵活的初始化和正则化配置
    """

    def __init__(self, input_dim, config: dict, name=None, **kwargs):
        """
        初始化CustomEmbedding层
        :param config: 配置字典，支持以下键:
            - output_dim: 嵌入维度
            - embeddings_initializer: 嵌入矩阵初始化方法
            - embeddings_regularizer: 嵌入矩阵正则化
            - activity_regularizer: 输出活动正则化
            - embeddings_constraint: 嵌入矩阵约束
            - mask_zero: 是否将0视为填充值
        """
        super().__init__(**kwargs)
        self.config = config

        # 验证必要参数
        if 'embedding_dim' not in config:
            raise ValueError("config must include 'embedding_dim'")

        # 解析初始化器和正则化器
        self.embeddings_initializer = self._parse_initializer(
            config.get('embeddings_initializer', 'uniform')
        )
        self.embeddings_regularizer = self._parse_regularizer(
            config.get('embeddings_regularizer')
        )
        self.activity_regularizer = self._parse_regularizer(
            config.get('activity_regularizer')
        )

        # 创建原生Embedding层
        self.embedding_layer = layers.Embedding(
            input_dim=input_dim,
            output_dim=config['embedding_dim'],
            embeddings_initializer=self.embeddings_initializer,
            embeddings_regularizer=self.embeddings_regularizer,
            activity_regularizer=self.activity_regularizer,
            embeddings_constraint=config.get('embeddings_constraint'),
            mask_zero=config.get('mask_zero', False),
            name=name
        )

    def call(self, inputs: Dict[str, tf.Tensor], training: Optional[bool] = None):
        """
        执行嵌入计算

        :param training: 是否是训练阶段
        :param inputs: 输入张量
        :return: 嵌入后的张量
        """
        return self.embedding_layer(inputs)

    def compute_mask(self, inputs, mask=None):
        """
        传递掩码信息

        :param inputs: 输入张量
        :param mask: 输入掩码（可选）
        :return: 处理后的掩码张量
        """
        return self.embedding_layer.compute_mask(inputs, mask)

    def get_config(self):
        """
        获取层配置信息

        :return: 包含层配置的字典
        """
        base_config = super().get_config()
        config = {
            'config': {
                'embeddings_initializer': initializers.serialize(self.embeddings_initializer),
                'embeddings_regularizer': regularizers.serialize(self.embeddings_regularizer),
                'activity_regularizer': regularizers.serialize(self.activity_regularizer),
                'embeddings_constraint': self.config.get('embeddings_constraint'),
                'mask_zero': self.config.get('mask_zero', False),
                'input_length': self.config.get('input_length'),
                'trainable': self.config.get('trainable', True),
                'dtype': self.config.get('dtype', tf.float32)
            }
        }
        return {**base_config, **config}

    def _parse_regularizer(self, regularizer):
        """
        解析正则化器配置，支持：
        - 字符串格式："l2(0.001)"
        - 字典格式：{"class_name": "L2", "config": {"l2": 0.001}}
        - 实例对象：Regularizer子类的实例

        :param regularizer: 正则化器配置
        :return: 解析后的正则化器对象
        """
        if regularizer is None:
            return None

        # 处理字符串格式（如 "l2(0.001)"）
        if isinstance(regularizer, str):
            match = re.match(r'^(\w+)\(([^)]+)\)$', regularizer)
            if match:
                name, args_str = match.groups()
                name = name.lower()
                values = [float(v.strip()) for v in args_str.split(',')]
                # 根据正则化器类型创建参数映射
                if name == 'l1':
                    if len(values) != 1:
                        raise ValueError("l1 requires 1 parameter")
                    return regularizers.L1(l1=values[0])
                elif name == 'l2':
                    if len(values) != 1:
                        raise ValueError("l2 requires 1 parameter")
                    return regularizers.L2(l2=values[0])
                elif name == 'l1_l2':
                    # 对于l1_l2，允许单个值（仅l2）或两个值（l1,l2）
                    values = [float(v.strip()) for v in args_str.split(',')]
                    if len(values) == 1:
                        return regularizers.L1L2(l2=values[0])
                    elif len(values) == 2:
                        return regularizers.L1L2(l1=values[0], l2=values[1])
                    else:
                        raise ValueError("l1_l2 requires 1 or 2 parameters")

            # 尝试直接通过名称获取（如 "l2"）
            try:
                return regularizers.get(regularizer)
            except ValueError as e:
                raise ValueError(f"Unsupported regularizer: {regularizer}") from e

        # 处理字典格式
        if isinstance(regularizer, dict):
            return regularizers.get(dict)

        # 处理已实例化的对象
        if isinstance(regularizer, Regularizer):
            return regularizer

        raise ValueError(f"Unsupported regularizer type: {type(regularizer)}")

    @staticmethod
    def _parse_initializer(initializer):
        """解析初始化器配置
        @param initializer: 初始化器的字符表示
        @return:
        """

        if isinstance(initializer, str):
            if initializer == 'uniform':
                return RandomUniform(
                    minval=constants.DEFAULT_UNIFORM_MINVAL,
                    maxval=constants.DEFAULT_UNIFORM_MAXVAL
                )
            elif initializer == 'normal':
                return RandomNormal(
                    mean=constants.DEFAULT_NORMAL_MEAN,
                    stddev=constants.DEFAULT_NORMAL_STDDEV
                )
            elif initializer == 'glorot_uniform':
                return GlorotUniform()
            elif initializer in ('truncate_norm', 'truncate_normal', 'truncate'):
                return TruncatedNormal(stddev=constants.DEFAULT_NORMAL_STDDEV)
            elif initializer == 'zeros':
                return Zeros()
            else:
                raise ValueError(f"Unsupported initializer: {initializer}")

        return initializer
