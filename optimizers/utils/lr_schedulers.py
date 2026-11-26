import inspect

import tensorflow as tf
from tensorflow.keras.optimizers import schedules


class WarmupSchedule(schedules.LearningRateSchedule):
    def __init__(self, warmup_steps=1000, peak_lr=0.001, warmup_mode='linear'):
        super(WarmupSchedule, self).__init__()
        self.warmup_steps = warmup_steps
        self.peak_lr = peak_lr

    def __call__(self, step):
        # 线性预热：lr = step * (peak_lr / warmup_steps)
        step = tf.cast(step, tf.float32)
        warmup_lr = tf.math.divide_no_nan(step, self.warmup_steps) * self.peak_lr

        return tf.cond(step < self.warmup_steps,
                       lambda: warmup_lr,
                       lambda: self.peak_lr)

    def get_config(self):
        return {
            "warmup_steps": self.warmup_steps,
            "peak_lr": self.peak_lr
        }


class FlexibleWarmupSchedule(schedules.LearningRateSchedule):
    """
    预热学习率调度器，可以与 TensorFlow 学习率调度器结合使用。
    
    参数:
        warmup_steps: 预热步数
        base_schedule_name: 基础学习率调度器的名称(如 'ExponentialDecay', 'CosineDecay' 等)
        base_schedule_params: 基础学习率调度器的参数字典
        warmup_initial_ratio: 预热初始学习率与峰值学习率的比例(默认 0.1)
        warmup_mode: 预热模式，'linear' 或 'constant'(默认 'linear')
    """

    def __init__(self, warmup_steps, base_schedule_name, base_schedule_params,
                 warmup_initial_ratio=0.1, warmup_mode='linear'):
        super(FlexibleWarmupSchedule, self).__init__()
        self.warmup_steps = warmup_steps
        self.base_schedule_name = base_schedule_name
        self.base_schedule_params = base_schedule_params
        self.warmup_initial_ratio = warmup_initial_ratio
        self.warmup_mode = warmup_mode

        # 创建基础学习率调度器
        self.base_schedule = self._create_base_schedule()

    def _create_base_schedule(self):
        """根据名称和参数创建基础学习率调度器"""
        # 获取 TensorFlow 学习率调度器类
        candidates = inspect.getmembers(schedules, inspect.isclass)
        schedule_subclasses = [
            (name, cls)
            for name, cls in candidates
            if issubclass(cls, schedules.LearningRateSchedule)
        ]

        # Then exclude the base class itself
        schedule_classes = {
            name: cls
            for name, cls in schedule_subclasses
            if cls != schedules.LearningRateSchedule
        }

        if self.base_schedule_name not in schedule_classes:
            raise ValueError(f"Unknown learning rate schedule name: {self.base_schedule_name}. "
                             f"Supported schedules: {list(schedule_classes.keys())}")

        # 实例化基础调度器
        schedule_cls = schedule_classes[self.base_schedule_name]
        return schedule_cls(**self.base_schedule_params)

    def __call__(self, step):
        # 获取基础调度器在当前步骤的学习率
        base_lr = self.base_schedule(step)

        # 计算预热阶段的学习率
        if self.warmup_mode == 'linear':
            # 线性预热: 从 warmup_initial_ratio * base_lr 增加到 base_lr
            warmup_lr = (self.warmup_initial_ratio * base_lr +
                         (1 - self.warmup_initial_ratio) * base_lr * tf.cast(step, tf.float32) / tf.cast(
                        self.warmup_steps, tf.float32))
        elif self.warmup_mode == 'constant':
            # 恒定预热: 使用 warmup_initial_ratio * base_lr 直到预热结束
            warmup_lr = self.warmup_initial_ratio * base_lr
        else:
            raise ValueError(f"Unsupported warmup mode: {self.warmup_mode}. Use 'linear' or 'constant'.")

        # 当 step < warmup_steps 时使用预热 lr，否则使用基础调度器的 lr
        return tf.cond(step < self.warmup_steps,
                       lambda: warmup_lr,
                       lambda: base_lr)

    def get_config(self):
        return {
            "warmup_steps": self.warmup_steps,
            "base_schedule_name": self.base_schedule_name,
            "base_schedule_params": self.base_schedule_params,
            "warmup_initial_ratio": self.warmup_initial_ratio,
            "warmup_mode": self.warmup_mode
        }
