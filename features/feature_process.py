from collections import OrderedDict
from typing import Dict, List, Any, Optional

import tensorflow as tf
from tensorflow.keras.layers import Layer

from inputs.tfrecord_dataset import TFRecordDataset
from utils.config.constants import NON_TRAIN_INPUT_TYPES, ACTUAL_CROSS_SEP, CONFIG_CROSS_SEP
from utils.easydict import EasyDict
from .feature_columns.feature_column import FeatureColumn


class FeatureProcessLayer(Layer):
    def __init__(self, feature_conf: EasyDict):
        super(FeatureProcessLayer, self).__init__()
        self.feature_conf = feature_conf
        self.special_conf = feature_conf.special_conf
        self.default_conf = feature_conf.default_conf
        self.input_props = None
        self.feature_columns = None
        self.feature_aliases = None

    def build(self, input_shape):
        """
        创建子层
        :param input_shape:
        :return:
        """
        super().build(input_shape)
        self.input_props = TFRecordDataset.input_props
        self.feature_columns = self._get_feature_columns()

    def _get_feature_columns(self):
        """
        不使用特征分组情况时使用，根据训练配置对特征生成用于处理该特征的类，该类内部定义了对该类做处理的逻辑
        :return: 特征名称和特征处理类的映射字典
        """
        feature_columns = OrderedDict()
        for input_name, input_prop in self.input_props.items():
            input_type = input_prop.get("input_type")
            if input_type in NON_TRAIN_INPUT_TYPES:
                continue

            special_process_confs: List[Dict[str, Any]] = self.special_conf.get(input_name)
            if special_process_confs:
                # 验证多个特征处理配置必须包含别名
                if len(special_process_confs) > 1:
                    for conf in special_process_confs:
                        if not conf.get("alias"):
                            raise ValueError("alias is required when using multi-embedding process methods.")

                for feature_process_conf in special_process_confs:
                    alias = feature_process_conf.get("alias", input_name)
                    feature_columns[alias] = FeatureColumn(input_prop, feature_alias=alias,
                                                           feature_process_conf=feature_process_conf.get(
                                                               "embedding_method"))
            else:
                feature_process_conf = self.feature_conf.get("default_conf").get(input_type).get("embedding_method")
                alias = input_name
                feature_columns[alias] = FeatureColumn(input_prop, feature_alias=alias,
                                                       feature_process_conf=feature_process_conf)
        return feature_columns

    def call(self, inputs: Dict[str, tf.Tensor], training: Optional[bool] = None):
        """
        调用所有特征处理类获取特征embedding
        :param training: 当前是否处于训练阶段
        :param inputs: 具体输入数据
        :return: 特征别名和特征embedding的映射字典
        """
        feature_embeddings = OrderedDict()
        for _, feature_column in self.feature_columns.items():
            feature_embedding = feature_column(
                inputs.get(feature_column.feature_name.replace(CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP)))
            feature_embeddings[feature_column.feature_alias] = feature_embedding

        return feature_embeddings

    def get_config(self):
        """
        :return:
        """
        config = super().get_config()

        # 序列化特征列配置
        feature_columns_config = {}
        for feature_alias, feature_column in self.feature_columns.items():
            feature_columns_config[feature_alias] = feature_column.get_config()

        config.update({
            "feature_columns": feature_columns_config,
        })
        return config
