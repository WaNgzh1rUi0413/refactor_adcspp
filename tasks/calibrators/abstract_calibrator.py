from abc import ABC, abstractmethod
from typing import Optional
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
        self.y_true_key = cfg.get("y_true_key")
        self.y_pred_key = cfg.get("y_pred_key")
        self.layer_name = cfg.get("layer_name")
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
    def find_layer_recursive(
        model: tf.keras.Model,
        class_name_kw: str,
        layer_name: Optional[str] = None,
    ):
        """
        通用工具方法：递归查找模型中所有嵌套层级的指定层（兼容 Model.layers 与 Layer.submodules）
        :param model: 待查找的模型或层
        :param class_name_kw: 类名关键字
        :param layer_name: 可选，精确匹配层名（多校准层场景如 CVR / CTCVR 必用）
        """
        visited = set()

        def _iter_child_layers(node):
            seen_local = set()

            def _emit(item):
                if isinstance(item, tf.keras.layers.Layer):
                    obj_id = id(item)
                    if obj_id not in seen_local:
                        seen_local.add(obj_id)
                        yield item
                elif isinstance(item, (list, tuple)):
                    for sub in item:
                        yield from _emit(sub)
                elif isinstance(item, dict):
                    for sub in item.values():
                        yield from _emit(sub)

            for attr_name in ('layers', '_layers', 'submodules'):
                val = getattr(node, attr_name, None)
                if val is not None:
                    yield from _emit(val)
            if hasattr(node, '__dict__'):
                for val in node.__dict__.values():
                    yield from _emit(val)

        def _search(node):
            for layer in _iter_child_layers(node):
                obj_id = id(layer)
                if obj_id in visited:
                    continue
                visited.add(obj_id)
                cls_match = class_name_kw in layer.__class__.__name__
                name_match = (layer_name is None) or (getattr(layer, 'name', None) == layer_name)
                if cls_match and name_match:
                    return layer
                found = _search(layer)
                if found is not None:
                    return found
            return None

        return _search(model)
