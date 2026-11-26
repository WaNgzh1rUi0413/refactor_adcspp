from .abstract_calibrator import AbstractCalibrator
from networks.layers.scale_and_shift import IsotonicCalibration
from sklearn.isotonic import IsotonicRegression
import logging
import tensorflow as tf


class IsotonicCalibrator(AbstractCalibrator):
    """
    保序回归校准器 - 具体实现子类
    对应网络层：networks.layers.scale_and_shift.IsotonicCalibration
    """
    # 绑定对应的网络层关键字，用于查找模型中的校准层
    LAYER_CLASS_KEY = "Isotonic"

    def fit(self, y_true, y_pred):
        """训练保序回归模型"""
        logging.info(f"[{self.name}]({self.layer_name or 'default'}) Fitting IsotonicRegression Calibrate...")
        self.calib_model = IsotonicRegression(
            out_of_bounds=self.params.get("out_of_bounds", "clip"),
            increasing=self.params.get("increasing", True),
            y_min=self.params.get("y_min", 0),
            y_max=self.params.get("y_max", 1)
        )
        self.calib_model.fit(y_pred, y_true)
        logging.info(f"[{self.name}]({self.layer_name or 'default'}) IsotonicRegression fit success.")

    def update_model_layer(self, model: tf.keras.Model):
        """更新模型中的IsotonicCalibration层参数"""
        calib_layer = self.find_layer_recursive(
            model,
            self.LAYER_CLASS_KEY,
            layer_name=self.layer_name,
        )
        if calib_layer is None:
            raise ValueError(
                f"[{self.name}] No layer found with class name containing '{self.LAYER_CLASS_KEY}'"
                f" and layer_name='{self.layer_name}'. Please ensure the layer is pre-defined in the model."
            )

        logging.info(
            f"[{self.name}] Found calibration layer: name={calib_layer.name}, class={calib_layer.__class__.__name__}")
        if self.calib_model is None or len(self.calib_model.f_.x) < 2:
            logging.warning(
                f"[{self.name}]({calib_layer.name}) Fewer than 2 unique knots in fitted IsotonicRegression; "
                "skipping layer update to preserve pass-through."
            )
            return
        calib_layer.update_from_sklearn(self.calib_model)
        logging.info(f"[{self.name}] Calibration layer updated. Knots length: {len(calib_layer.x_knots)}")
