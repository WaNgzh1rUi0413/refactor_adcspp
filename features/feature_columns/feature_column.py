import threading
from typing import Dict, Optional

import tensorflow as tf
from tensorflow.keras.layers import Layer

from utils.config.constants import ACTUAL_CROSS_SEP, CONFIG_CROSS_SEP
from ..operators.operators import AutoDis, IdentityLayer, CustomEmbedding, DenseSeqEmbedding


class FeatureColumn(Layer):
    shared_embedding_layer_dict = {}
    _lock = threading.RLock()  # 可重入锁支持嵌套调用

    def __init__(self, feature_prop: Dict, feature_alias: str, feature_process_conf: Dict):
        """
        初始化特征编码层
        :param feature_prop: 输入特征的各类属性的字典，包含name, input_type, seq_max_length, joint_name和max_index
        :param feature_alias: 输入特征的别名，用于实现multi_embedding，不同别名的相同特征的embedding结果将不同
        :param feature_process_conf: 特征处理配置，包括使用什么特征处理层和对应参数
        """
        super(FeatureColumn, self).__init__(
            name=feature_alias.replace(CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP) + "_encoding")
        self.feature_name = feature_prop.get("name")
        self.feature_alias = feature_alias
        self.feature_prop = feature_prop
        self.max_index = feature_prop.get("max_index")
        self.feature_process_conf = feature_process_conf
        self.embedding_method_name = feature_process_conf.get("name")
        self.embedding_dim = feature_process_conf.get("embedding_dim")
        self._get_embedding_layer()

    def _get_embedding_layer(self):
        # joint_name用于联合编码，使用Embedding编码方式并且joint_name相同的特征会使用相同的Embedding层
        joint_name = self.feature_prop.get('joint_name')
        if joint_name:
            if self.embedding_method_name != "CustomEmbedding":
                raise ValueError("only CustomEmbedding method is supported for joint encoding...")
            self.layer_name = joint_name
        else:
            self.layer_name = self.feature_alias

        with FeatureColumn._lock:
            if self.embedding_method_name == "CustomEmbedding" and FeatureColumn.shared_embedding_layer_dict.get(
                    self.layer_name):
                # 若使用joint编码并且已经初始化过则直接使用已有的Embedding层
                self.embedding_layer = FeatureColumn.shared_embedding_layer_dict.get(self.layer_name)
            elif self.embedding_method_name == "CustomEmbedding":
                # 若使用Embedding编码则初始化后将层放入shared_embedding_layer_dict中用于共享
                self.embedding_layer = self._init_embedding_layer()
                FeatureColumn.shared_embedding_layer_dict[self.layer_name] = self.embedding_layer
            else:
                # 其他编码方式则正常处理
                self.embedding_layer = self._init_embedding_layer()

    def _init_embedding_layer(self):
        if self.embedding_method_name == "CustomEmbedding":
            return CustomEmbedding(input_dim=self.max_index + 1,
                                   name=self.layer_name.replace(CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP),
                                   config=self.feature_process_conf.get("params", {}))
        elif self.embedding_method_name == "AutoDis":
            return AutoDis(**self.feature_process_conf.get("params", {}))
        elif self.embedding_method_name == "DenseSeqEmbedding":
            return DenseSeqEmbedding(**self.feature_process_conf.get("params", {}))
        elif self.embedding_method_name == "IdentityLayer":
            return IdentityLayer()
        else:
            raise ValueError(f'Unknown embedding method: `{self.embedding_method_name}`')

    def call(self, inputs: tf.Tensor, training: Optional[bool] = False):
        """
        处理输入的特征值到稠密向量
        :param training: 是否是训练阶段
        :param inputs: 输入的特征原始值(transform后的)
        :return: 特征别名和特征embedding的映射字典
        """
        return self.embedding_layer(inputs)

    def get_config(self):
        config = super().get_config()

        config.update({
            "feature_prop": self.feature_prop,
            "feature_alias": self.feature_alias,
            "feature_process_method": self.feature_process_conf,
            "embedding_layer": self.embedding_layer.get_config()
        })
        return config
