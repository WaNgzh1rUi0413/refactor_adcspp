from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np
import tensorflow as tf
from utils.easydict import EasyDict


class AbstractCalibrator(ABC):
    """
    所有校准器的抽象基类，规定校准器的统一标准接口
    所有校准器子类必须实现以下抽象方法，保证执行器无缝调用
    """
    def __init__(self, cfg: EasyDict):
        self.cfg = cfg
        self.params = cfg.get("params", {})  # 当前校准器的专属参数
        self.calib_model = None  # 训练好的校准模型(如sklearn的IR模型)
        self.name = self.__class__.__name__  # 校准器名称

    @abstractmethod
    def fit(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """
        抽象方法：使用验证集的真实标签和模型预测值训练校准器
        :param y_true: 验证集真实标签 np.array
        :param y_pred: 模型原始预测值 np.array
        :return: None
        """
        raise NotImplementedError

    @abstractmethod
    def update_model_layer(self, model: tf.keras.Model) -> None:
        """
        抽象方法：训练完校准器后，更新模型中对应的校准层参数
        :param model: 待校准的tf.keras模型
        :return: None
        """
        raise NotImplementedError

    @staticmethod
    def find_layer_recursive(model: tf.keras.Model, class_name_kw: str):
        """
        通用工具方法：递归查找模型中所有嵌套层级的指定层
        所有校准器共用该方法，无需重复编写
        """
        for layer in model.layers:
            if class_name_kw in layer.__class__.__name__:
                return layer
            if hasattr(layer, 'layers') and len(layer.layers) > 0:
                found = AbstractCalibrator.find_layer_recursive(layer, class_name_kw)
                if found:
                    return found
        return None