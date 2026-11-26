import logging
import tensorflow as tf
from tensorflow.keras.losses import Loss, CategoricalCrossentropy


class BaseCategoricalCrossentropy(Loss):
    """
    基类，用于封装CategoricalCrossentropy的初始化和y_true的独热编码逻辑。
    """

    def __init__(self, from_logits=False, reduction='auto', name='base_categorical_crossentropy', **kwargs):
        super().__init__(reduction=reduction, name=name)
        self.from_logits = from_logits
        self.cce = CategoricalCrossentropy(from_logits=from_logits, reduction='none', **kwargs)

    def process_y_true(self, y_true, y_pred):
        """
        处理y_true，确保其为独热编码。
        """
        if y_true.shape[-1] != y_pred.shape[-1]:
            if y_true.shape[-1] == 1:
                y_true = tf.squeeze(y_true, axis=-1)
            y_true = tf.one_hot(tf.cast(y_true, tf.int32), depth=y_pred.shape[-1])
        return y_true


class MaskedCategoricalCrossentropy(BaseCategoricalCrossentropy):
    """
    掩码交叉熵损失函数，适用于需要忽略某些样本的多分类任务。
    该损失函数通过掩码（mask）来忽略不需要计算损失的样本。

    :param from_logits (bool): 是否将预测值视为logits（即未经过softmax处理）。
    :param reduction (str): 损失的归约方式，可选'sum', 'mean'或'none'。
    :param name (str): 损失函数的名称。
    :param **kwargs: 其他传递给CategoricalCrossentropy的参数。
    """

    def __init__(self, from_logits=False, reduction='auto', name='masked_categorical_crossentropy', **kwargs):
        super().__init__(from_logits=from_logits, reduction=reduction, name=name, **kwargs)

    def call(self, y_true, y_pred):
        """
        计算掩码交叉熵损失。

        :param y_true (tf.Tensor): 真实标签，形状为(B, num_classes)的独热编码或(B,)的整数标签。
        :param y_pred (tf.Tensor): 预测值，形状为(B, num_classes)的logits或概率分布。

        :return tf.Tensor: 掩码后的交叉熵损失。
        :raises ValueError: 如果y_pred的格式不正确。
        """
        if not isinstance(y_pred, (list, tuple)) or len(y_pred) != 2:
            raise ValueError("y_pred must be a list or tuple with two elements: predictions and mask.")

        y_pred, loss_mask = y_pred

        # 确保y_true是独热编码
        y_true = self.process_y_true(y_true, y_pred)

        # 计算每个样本的损失
        per_example_loss = self.cce(y_true, y_pred + 1e-10)

        # 计算有效样本的平均损失
        return tf.math.divide_no_nan(tf.reduce_sum(per_example_loss * loss_mask), tf.reduce_sum(loss_mask))


class WeightedCategoricalCrossentropy(BaseCategoricalCrossentropy):
    """
    加权交叉熵损失函数，适用于类别不平衡的多分类任务。
    该损失函数为每个类别分配不同的权重，以平衡不同类别的损失贡献。

    :param class_weights (list or None): 各类别的权重列表。如果为None，则不使用加权。
    :param from_logits (bool): 是否将预测值视为logits（即未经过softmax处理）。
    :param reduction (str): 损失的归约方式，可选'sum', 'mean'或'none'。
    :param name (str): 损失函数的名称。
    :param **kwargs: 其他传递给CategoricalCrossentropy的参数。
    """

    def __init__(self, class_weights=None, from_logits=False, reduction='auto',
                 name='weighted_categorical_crossentropy', **kwargs):
        super().__init__(from_logits=from_logits, reduction=reduction, name=name, **kwargs)
        self.class_weights = class_weights
        if class_weights is not None:
            self.class_weights = tf.constant(class_weights, dtype=tf.float32)

    def call(self, y_true, y_pred):
        """
        计算加权交叉熵损失。

        :param y_true (tf.Tensor): 真实标签，形状为(B, num_classes)的独热编码或(B,)的整数标签。
        :param y_pred (tf.Tensor): 预测值，形状为(B, num_classes)的logits或概率分布。

        :return tf.Tensor: 加权后的交叉熵损失。
        """
        if not self.class_weights:
            return self.cce(y_true, y_pred + 1e-10)

        # 确保y_true是独热编码
        y_true = self.process_y_true(y_true, y_pred)

        # 计算每个样本的损失
        per_example_loss = self.cce(y_true, y_pred + 1e-10)

        # 应用类别权重
        weighted_loss = per_example_loss * tf.reduce_sum(y_true * self.class_weights, axis=-1)

        return tf.reduce_mean(weighted_loss)


class MaskedWeightedCategoricalCrossentropy(BaseCategoricalCrossentropy):
    """
    结合掩码和类别权重的交叉熵损失函数，适用于同时需要忽略某些样本和处理类别不平衡的多分类任务。
    该损失函数通过掩码（mask）来忽略不需要计算损失的样本，并为每个类别分配不同的权重，以平衡不同类别的损失贡献。

    :param class_weights (list or None): 各类别的权重列表。如果为None，则不使用加权。
    :param from_logits (bool): 是否将预测值视为logits（即未经过softmax处理）。
    :param reduction (str): 损失的归约方式，可选'sum', 'mean'或'none'。
    :param name (str): 损失函数的名称。
    :param **kwargs: 其他传递给CategoricalCrossentropy的参数。
    """

    def __init__(self, class_weights=None, from_logits=False, reduction='auto',
                 name='masked_weighted_categorical_crossentropy', **kwargs):
        super().__init__(from_logits=from_logits, reduction=reduction, name=name, **kwargs)
        self.class_weights = class_weights
        if class_weights is not None:
            self.class_weights = tf.constant(class_weights, dtype=tf.float32)

    def call(self, y_true, y_pred):
        """
        计算结合掩码和类别权重的交叉熵损失。

        :param y_true (tf.Tensor): 真实标签，形状为(B, num_classes)的独热编码或(B,)或(B,1)的整数标签。
        :param y_pred (tuple): 包含两个元素的元组，第一个为预测值，第二个为掩码。
            - 预测值：形状为(B, num_classes)的logits或概率分布。
            - 掩码：形状为(B,)的张量，指示哪些样本需要被考虑。

        :return: tf.Tensor: 结合掩码和类别权重后的交叉熵损失。
        :raises: ValueError: 如果y_pred的格式不正确。
        """
        if not isinstance(y_pred, (list, tuple)) or len(y_pred) != 2:
            raise ValueError("y_pred must be a list or tuple with two elements: predictions and mask.")

        y_pred, loss_mask = y_pred
        logging.info('%s | y_true shape: %s', self.__class__.__name__, format(y_true.shape))
        logging.info('%s | y_pred shape: %s', self.__class__.__name__, format(y_pred.shape))
        logging.info('%s | loss_mask shape: %s', self.__class__.__name__, format(loss_mask.shape))

        # 确保y_true是独热编码
        y_true = self.process_y_true(y_true, y_pred)

        # 计算每个样本的损失
        per_example_loss = self.cce(y_true, y_pred + 1e-10)

        # 应用类别权重
        if self.class_weights is not None:
            weighted_loss = per_example_loss * tf.reduce_sum(y_true * self.class_weights, axis=-1)
        else:
            weighted_loss = per_example_loss

        # 应用掩码
        masked_loss = weighted_loss * loss_mask

        # 计算有效样本的平均损失
        total_masked_loss = tf.reduce_sum(masked_loss)
        total_valid_samples = tf.reduce_sum(loss_mask)

        return tf.math.divide_no_nan(total_masked_loss, total_valid_samples)


class MultiTaskCategoricalCrossentropy(Loss):
    """
    多任务交叉熵损失函数，适用于同时处理多个分类任务的场景。
    该损失函数可以为每个任务分配不同的权重，以平衡不同任务的损失贡献。

    :param task_weights (list or None): 各任务的权重列表。如果为None，则不使用加权。
    :param from_logits (bool): 是否将预测值视为logits（即未经过softmax处理）。
    :param reduction (str): 损失的归约方式，可选'sum', 'mean'或'none'。
    :param name (str): 损失函数的名称。
    :param **kwargs: 其他传递给CategoricalCrossentropy的参数。
    """

    def __init__(self, task_weights=None, from_logits=False, reduction='auto',
                 name='multi_task_categorical_crossentropy', **kwargs):
        super().__init__(reduction=reduction, name=name)
        self.from_logits = from_logits
        self.task_weights = task_weights
        if task_weights is not None:
            self.task_weights = tf.constant(task_weights, dtype=tf.float32)
        self.cce = CategoricalCrossentropy(from_logits=from_logits, reduction='none', **kwargs)

    def call(self, y_true, y_pred):
        """
        计算多任务交叉熵损失。
        :param y_true (list or tuple): 真实标签列表，每个元素为(B, num_classes_i)的独热编码或(B,)的整数标签。
        :param y_pred (list or tuple): 预测值列表，每个元素为(B, num_classes_i)的logits或概率分布。
        :return tf.Tensor: 多任务加权后的交叉熵损失。
        :raises ValueError: 如果y_true和y_pred的长度不匹配。
        """
        logging.info('MultiTaskCategoricalCrossentropy loss: y_true=%s, y_pred=%s', y_true, y_pred)

        if not isinstance(y_pred, (list, tuple)) or not isinstance(y_true, (list, tuple)):
            raise ValueError("y_true and y_pred must be lists or tuples for multi-task learning")

        if len(y_pred) != len(y_true):
            raise ValueError("Number of predictions must match number of true labels")

        total_loss = 0.0
        for i, (pred, true) in enumerate(zip(y_pred, y_true)):
            # 确保y_true是独热编码
            if true.shape[-1] != pred.shape[-1]:
                true = tf.one_hot(tf.cast(true, tf.int32), depth=pred.shape[-1])

            # 计算每个任务的损失
            task_loss = self.cce(true, pred)

            # 应用任务权重
            if self.task_weights is not None:
                task_loss *= self.task_weights[i]

            total_loss += task_loss
        return tf.reduce_mean(total_loss)
