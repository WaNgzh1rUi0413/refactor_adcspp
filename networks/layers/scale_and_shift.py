import tensorflow as tf
from tensorflow.keras.layers import Layer
import numpy as np
from sklearn.isotonic import IsotonicRegression
import logging


class ScaleAndShift(Layer):
    """
    实现 y = x * w + b 的操作, 其中w和b是初始化时指定的不可训练参数
    """

    def __init__(self, scale, shift, **kwargs):
        """
        :param scale: 缩放因子(w)
        :param shift: 偏移量(b)
        """
        super(ScaleAndShift, self).__init__(**kwargs)
        self.scale = scale
        self.shift = shift

    def call(self, inputs, training=None, **kwargs):
        return inputs * self.scale + self.shift

    def get_config(self):
        config = super(ScaleAndShift, self).get_config()
        config.update({
            'scale': self.scale,
            'shift': self.shift
        })
        return config


class SampleRateScale(Layer):
    """
    对负采样带来的bias进行修正
    pcxr_adjust = pred / (pred + (1 - pred) / sample_rate)
    """

    def __init__(self, sample_rate, **kwargs):
        """
        :param sample_rate: 负采样的比例
        """
        super(SampleRateScale, self).__init__(**kwargs)
        self.sample_rate = sample_rate

    def call(self, inputs, training=None, **kwargs):
        return inputs / (inputs + (1 - inputs) / self.sample_rate)

    def get_config(self):
        config = super(SampleRateScale, self).get_config()
        config.update({'sample_rate': self.sample_rate})
        return config


class IsotonicCalibration(tf.keras.layers.Layer):
    """
    保序回归校准层 - 核心业务层
    核心逻辑：训练阶段透传原始预测值，不影响模型训练；校准阶段热更新参数后，预测阶段自动执行保序校准
    核心特性：1.训练/预测模式自动切换 2.支持参数热更新无需重建模型 3.兼容dict/张量两种输入格式 4.完整的推理日志输出
    """

    def __init__(self, x_knots=None, y_knots=None, input_name="raw_pred", enable_log=None, **kwargs):
        super(IsotonicCalibration, self).__init__(**kwargs)
        # 初始化校准节点参数，训练预埋时传None，保持透传状态
        self.x_knots, self.y_knots = self._sort_and_deduplicate_knots(x_knots, y_knots)
        # 初始化校准值的边界极值
        self.x_min = self.x_knots[0] if self.x_knots is not None else None
        self.x_max = self.x_knots[-1] if self.x_knots is not None else None
        # 指定输入为字典时，需要校准的预测值对应的key
        self.input_name = input_name
        # 日志开关
        self.enable_log = enable_log

    def call(self, inputs, training=None, **kwargs):
        # 第一优先级：训练模式，强制透传原始预测值，忽略所有校准参数
        if training:
            if self.enable_log:
                logging.info("IsotonicCalibration: training mode activated, pass through original prediction")
            return inputs

        # 第二优先级：无校准参数，透传原始预测值，对应训练预埋未校准的状态
        if self.x_knots is None or self.y_knots is None:
            if self.enable_log:
                logging.info("IsotonicCalibration: no calibration parameters found, pass through original prediction")
            return inputs

        # 第三优先级：预测推理模式+已加载校准参数，执行核心的保序校准逻辑
        if self.enable_log:
            logging.info("IsotonicCalibration: predict mode activated, start isotonic calibration process")
        pred_before_calib = inputs

        # 兼容输入为字典格式的场景，提取指定key的预测值
        if isinstance(inputs, dict):
            if self.enable_log:
                logging.info("IsotonicCalibration: input data type is dict, keys: %s", list(inputs.keys()))
            pred_before_calib = inputs.get(self.input_name)

        # 校验预测值是否有效，防止key错误导致空值
        if pred_before_calib is None:
            raise ValueError("IsotonicCalibration layer: target key {} not found in input dict".format(self.input_name))

        # 打印校准前的预测值统计信息（仅在 eager 模式下执行 .numpy()，避免 SavedModel 图追踪报错）
        log_eager = bool(self.enable_log and tf.executing_eagerly())
        if log_eager:
            pred_mean = tf.reduce_mean(pred_before_calib).numpy() if pred_before_calib.shape[0] else 0.0
            pred_max = tf.reduce_max(pred_before_calib).numpy() if pred_before_calib.shape[0] else 0.0
            pred_min = tf.reduce_min(pred_before_calib).numpy() if pred_before_calib.shape[0] else 0.0
            pred_shape = pred_before_calib.shape
            logging.info("IsotonicCalibration: calibration before - shape: %s, mean: %.6f, max: %.6f, min: %.6f",
                         pred_shape, pred_mean, pred_max, pred_min)

        # 核心校准计算逻辑：平铺张量->边界裁剪->线性插值校准->还原张量形状
        input_shape = tf.shape(pred_before_calib)
        flat_inputs = tf.reshape(pred_before_calib, [-1])
        clamped = tf.clip_by_value(flat_inputs, self.x_min, self.x_max)
        calibrated = self._linear_interpolate(clamped)
        calibrated_reshape = tf.reshape(calibrated, input_shape)

        # 打印校准后的预测值统计信息及变化率
        if log_eager:
            calib_mean = tf.reduce_mean(calibrated_reshape).numpy() if calibrated_reshape.shape[0] else 0.0
            calib_max = tf.reduce_max(calibrated_reshape).numpy() if calibrated_reshape.shape[0] else 0.0
            calib_min = tf.reduce_min(calibrated_reshape).numpy() if calibrated_reshape.shape[0] else 0.0
            mean_diff = calib_mean - pred_mean

            if pred_mean != 0:
                change_rate = (mean_diff / pred_mean) * 100
                logging.info("IsotonicCalibration: calibration after - shape: %s, mean: %.6f, max: %.6f, min: %.6f",
                             calibrated_reshape.shape, calib_mean, calib_max, calib_min)
                logging.info("IsotonicCalibration: calibration change - mean difference: %.6f, change rate: %.2f%%",
                             mean_diff, change_rate)
            else:
                logging.info("IsotonicCalibration: calibration after - shape: %s, mean: %.6f, max: %.6f, min: %.6f",
                             calibrated_reshape.shape, calib_mean, calib_max, calib_min)
                logging.info("IsotonicCalibration: calibration change - mean difference: %.6f", mean_diff)

        return calibrated_reshape

    def _sort_and_deduplicate_knots(self, x_knots, y_knots):
        """
        输入：原始的x_knots/y_knots (np.array / list / None / 空列表)
        输出：有序、去重、合法、一一对应的x_knots/y_knots (tf.constant / None)
        异常：参数非法时抛出明确的ValueError
        """
        # x/y均为None → 训练预埋透传
        if x_knots is None and y_knots is None:
            return None, None

        # x/y必须同时不为None，不能一个有值一个无值
        if x_knots is None or y_knots is None:
            raise ValueError(
                f"IsotonicCalibration: x_knots and y_knots must be both provided or both None! "
                f"x_knots: {x_knots}, y_knots: {y_knots}"
            )

        # 统一转numpy数组，兼容list/tuple输入格式
        x = np.array(x_knots, dtype=np.float32)
        y = np.array(y_knots, dtype=np.float32)

        # x/y不能是空数组/空列表
        if x.size == 0 or y.size == 0:
            raise ValueError(
                f"IsotonicCalibration: x_knots and y_knots cannot be empty! "
                f"x_knots length: {x.size}, y_knots length: {y.size}"
            )

        # x/y的长度必须完全一致
        if len(x) != len(y):
            raise ValueError(
                f"IsotonicCalibration: x_knots and y_knots must have the same length! "
                f"x_knots length: {len(x)}, y_knots length: {len(y)}"
            )

        # 节点数量必须≥2，否则无法执行线性插值
        if len(x) < 2:
            raise ValueError(
                f"IsotonicCalibration: x_knots and y_knots must have at least 2 knots (for linear interpolation)! "
                f"Current length: {len(x)}"
            )

        # 1. 按x升序排序，同步调整y，保证一一映射关系不变
        sorted_idx = np.argsort(x)
        x_sorted = x[sorted_idx]
        y_sorted = y[sorted_idx]

        # 2. 去重：去除重复的x节点，避免插值时分母为0，同时保证y对应关系不变
        _, unique_idx = np.unique(x_sorted, return_index=True)
        x_unique = x_sorted[unique_idx]
        y_unique = y_sorted[unique_idx]

        # 去重后可能只剩1个节点，再次校验
        if len(x_unique) < 2:
            raise ValueError(
                f"IsotonicCalibration: After deduplication, knots count < 2! "
                f"Reason: x_knots has duplicate values only. Deduplicated length: {len(x_unique)}"
            )

        # 转tf常量，返回合法参数
        return tf.constant(x_unique, dtype=tf.float32), tf.constant(y_unique, dtype=tf.float32)

    def _linear_interpolate(self, x):
        """
        内部线性插值实现方法，核心校准计算逻辑，无外部调用
        输入：平铺后的一维张量
        输出：校准后的一维张量
        """
        x_knots = self.x_knots
        y_knots = self.y_knots
        n = tf.size(x_knots)
        indices = tf.searchsorted(x_knots, x, side='right') - 1
        indices = tf.clip_by_value(indices, 0, n - 2)
        x0 = tf.gather(x_knots, indices)
        x1 = tf.gather(x_knots, indices + 1)
        y0 = tf.gather(y_knots, indices)
        y1 = tf.gather(y_knots, indices + 1)
        denominator = x1 - x0
        weights = tf.where(denominator > 1e-8, (x - x0) / denominator, tf.zeros_like(x))
        return y0 + weights * (y1 - y0)

    def update_calib_params(self, x_knots, y_knots):
        """
        核心热更新方法：校准阶段训练完保序回归后，一键更新层内参数，无需重建模型
        :param x_knots: 校准用的原始预测值节点，np.array格式
        :param y_knots: 校准后的目标值节点，np.array格式
        """
        self.x_knots, self.y_knots = self._sort_and_deduplicate_knots(x_knots, y_knots)
        self.x_min = self.x_knots[0]
        self.x_max = self.x_knots[-1]
        logging.info(
            "IsotonicCalibration: calibration parameters update success, x_knots length: %d, y_knots length: %d",
            len(x_knots), len(y_knots))

    def update_from_sklearn(self, ir_model):
        """
        适配sklearn的保序回归模型，封装参数更新逻辑，外部直接传入训练好的ir_model即可完成参数更新
        :param ir_model: sklearn.isotonic.IsotonicRegression 训练好的模型实例
        """
        x_knots = ir_model.f_.x.astype(np.float32)
        y_knots = ir_model.f_.y.astype(np.float32)
        self.update_calib_params(x_knots, y_knots)

    @classmethod
    def from_sklearn(cls, ir_model, n_knots=None):
        """
        从sklearn模型快速构建校准层，支持采样精简节点数，兼容旧版本业务逻辑
        :param ir_model: sklearn训练好的保序回归模型
        :param n_knots: 可选，指定精简后的节点数量，减少参数量提升推理速度
        """
        x_knots = ir_model.f_.x.astype(np.float32)
        y_knots = ir_model.f_.y.astype(np.float32)
        if n_knots and len(x_knots) > n_knots:
            idx = np.round(np.linspace(0, len(x_knots) - 1, n_knots)).astype(int)
            x_knots = x_knots[idx]
            y_knots = y_knots[idx]
        return cls(x_knots=x_knots, y_knots=y_knots)

    def get_config(self):
        """
        重写序列化方法，保证模型保存/加载时，校准参数可以正常序列化和反序列化
        必须实现，否则加载模型时会丢失参数
        """
        config = super(IsotonicCalibration, self).get_config()
        config.update({
            'x_knots': self.x_knots.numpy().tolist() if self.x_knots is not None else None,
            'y_knots': self.y_knots.numpy().tolist() if self.y_knots is not None else None,
            'input_name': self.input_name,
            'enable_log': self.enable_log
        })
        return config

    @classmethod
    def from_config(cls, config):
        """
        重写反序列化方法，加载模型时自动解析参数构建层实例
        """
        return cls(x_knots=config['x_knots'], y_knots=config['y_knots'],
                   input_name=config.get('input_name'), enable_log=config.get('enable_log'))
