import logging

import tensorflow as tf
from tensorflow.keras.losses import Loss, MeanSquaredError, MeanAbsoluteError, Huber


def _masked_loss(y_true, y_pred, loss_fn):
    """公共 Masked Loss 逻辑"""
    if isinstance(y_true, (list, tuple)):
        y_true, mask = y_true
    elif isinstance(y_pred, (list, tuple)):
        y_pred, mask = y_pred
    else:
        raise ValueError("请提供 mask，例如 y_true=[label, mask]")

    mask = tf.squeeze(mask, axis=-1)
    per_example_loss = loss_fn(y_true, y_pred)
    masked_loss = per_example_loss * mask
    return tf.math.divide_no_nan(tf.reduce_sum(masked_loss), tf.reduce_sum(mask))


class MaskedMSE(Loss):
    """Masked Mean Square Error损失"""

    def __init__(self, reduction='auto', name='masked_mse', **kwargs):
        super().__init__(reduction=reduction, name=name)
        self.mse = MeanSquaredError(reduction='none', **kwargs)

    def call(self, y_true, y_pred):
        return _masked_loss(y_true, y_pred, self.mse)


class MaskedMAE(Loss):

    def __init__(self, reduction='auto', name='masked_mae', **kwargs):
        super().__init__(reduction=reduction, name=name)
        self.mae = MeanAbsoluteError(reduction='none', **kwargs)

    def call(self, y_true, y_pred):
        return _masked_loss(y_true, y_pred, self.mae)


class MaskedHuber(Loss):

    def __init__(self, delta=1.0, reduction='auto', name='masked_huber', **kwargs):
        super().__init__(reduction=reduction, name=name)
        self.huber = Huber(delta=delta, reduction='none', **kwargs)

    def call(self, y_true, y_pred):
        return _masked_loss(y_true, y_pred, self.huber)


class MaskedMultiLabelMSE(Loss):
    """多标签 Masked Mean Square Error损失"""

    def __init__(self, reduction='auto', name='masked_mse', **kwargs):
        super().__init__(reduction=reduction, name=name)
        self.mse = MeanSquaredError(reduction='none', **kwargs)

    def call(self, y_true, y_pred):
        """
        计算MaskedMSE损失
        :param y_true: 真实标签，[(B, 1), (B, 1), ...]的tensor列表(多标签场景)
        :param y_pred: 包含两个元素的列表:
                        1. 预测值：[(B, 1), (B, 1), ...]的tensor列表或(B, task_num)的tensor
                        2. 掩码：可以是(B, 1)的tensor(整体的样本级掩码)，或[(B, 1), (B, 1), ...]的tensor列表(对每个标签样本级掩码)
        :return: 计算的MSE损失
        """
        y_pred, loss_mask = y_pred

        # 转换为(B, task_num)
        y_true = tf.concat(y_true, axis=1)
        if isinstance(y_pred, (list, tuple)):
            y_pred = tf.concat(y_pred, axis=1)

        # 多标签场景转换为(B, task_num, 1)
        y_true = tf.expand_dims(y_true, axis=-1)
        y_pred = tf.expand_dims(y_pred, axis=-1)

        # loss计算结果为(B, task_num)
        per_example_loss = self.mse(y_true, y_pred)

        # 处理分标签的掩码
        if isinstance(loss_mask, (list, tuple)):
            # 对每个标签样本级掩码：[(B, 1), (B, 1), ...]
            if len(loss_mask) != y_pred.shape[1]:
                raise ValueError(f"num of masks:({len(loss_mask)}) must equal to num of preds:({y_pred.shape[1]})")
            # 掩码列表转换为(B, task_num)
            loss_mask = tf.concat(loss_mask, axis=1)
        # 计算各个任务的样本数(task_num,)
        per_task_valid = tf.reduce_sum(loss_mask, axis=0)

        # 检查per_task_valid是否为零，并进行处理
        valid_mask = tf.cast(per_task_valid > 0, dtype=loss_mask.dtype)
        # 如果per_task_valid为零，将loss_mask中对应任务的值设为零
        loss_mask = loss_mask * valid_mask

        # 分任务计算有效样本的平均损失
        loss_mask = tf.math.divide_no_nan(loss_mask, per_task_valid)

        masked_loss = per_example_loss * loss_mask

        # 计算有效样本的平均损失
        total_loss = tf.reduce_sum(masked_loss)

        return tf.math.divide_no_nan(total_loss, tf.reduce_sum(loss_mask))


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)

    # 测试MaskedMSE
    logging.info("===== Testing MaskedMSE =====")
    loss_fn = MaskedMSE()

    # 单标签测试
    logging.info("===== single label test =====")
    y_true_single = tf.constant([[1.0], [0.0], [1.0], [0.0]], dtype=tf.float32)  # (4, 1)
    y_pred_single = tf.constant([[0.9], [0.1], [0.2], [0.8]], dtype=tf.float32)  # (4, 1)
    mask_single = tf.constant([[1.0], [1.0], [0.0], [1.0]], dtype=tf.float32)  # (4, 1)

    single_loss = loss_fn(y_true_single, [y_pred_single, mask_single])

    # 手动计算
    mse = MeanSquaredError(reduction='none')
    manual_single_loss = mse(y_true_single, y_pred_single)
    manual_single_loss = tf.reduce_sum(manual_single_loss * tf.squeeze(mask_single)) / tf.reduce_sum(mask_single)

    # 验证
    if tf.abs(single_loss - manual_single_loss) > 1e-6:
        raise AssertionError("single label test case failed")

    logging.info("maual_single_loss: %s, single_loss: %s", manual_single_loss, single_loss)

    # 多标签测试
    logging.info("===== multi label test =====")
    loss_fn = MaskedMultiLabelMSE()

    # 多标签场景数据 - 列表形式
    y_true_multi_list = [
        tf.constant([[1.0], [0.0], [1.0], [0.0]], dtype=tf.float32),  # 任务1 (4, 1)
        tf.constant([[0.0], [1.0], [0.0], [1.0]], dtype=tf.float32)  # 任务2 (4, 1)
    ]  # [(B=4,), (B=4,)]

    y_pred_multi_list = [
        tf.constant([[0.9], [0.1], [0.2], [0.8]], dtype=tf.float32),  # 任务1预测 (4, 1)
        tf.constant([[0.2], [0.8], [0.3], [0.7]], dtype=tf.float32)  # 任务2预测 (4, 1)
    ]  # [(B=4,), (B=4,)]

    # 多标签场景数据 - 张量形式
    y_pred_multi_tensor = tf.concat(y_pred_multi_list, axis=1)  # (4, 2)

    mask_single = tf.constant([[1.0], [1.0], [0.0], [1.0]], dtype=tf.float32)  # (4, 1)

    # 计算损失 (列表输入)
    multi_loss_list = loss_fn(y_true_multi_list, [y_pred_multi_list, mask_single])

    # 计算损失 (张量输入)
    multi_loss_tensor = loss_fn(y_true_multi_list, [y_pred_multi_tensor, mask_single])

    # 手动验证
    task_losses = []
    for i in range(2):  # 两个任务
        task_mse = mse(y_true_multi_list[i], y_pred_multi_list[i])
        task_masked_mse = task_mse * tf.squeeze(mask_single)
        task_losses.append(task_masked_mse)

    total_masked_loss = tf.reduce_sum(tf.stack(task_losses, axis=1))
    manual_multi_loss = tf.math.divide_no_nan(
        total_masked_loss,
        tf.reduce_sum(mask_single)
    )

    # 验证
    if tf.abs(multi_loss_list - manual_multi_loss) > 1e-6:
        raise AssertionError("multi label(list) test case failed")

    if tf.abs(multi_loss_tensor - manual_multi_loss) > 1e-6:
        raise AssertionError("multi label(tensor) test case failed")

    logging.info("maual_multi_loss: %s, multi_loss_list: %s, multi_loss_tensor: %s", manual_multi_loss,
                 multi_loss_list, multi_loss_tensor)

    # 全掩码测试
    logging.info("===== all masked test =====")
    all_mask = tf.constant([[0.0], [0.0], [0.0], [0.0]], dtype=tf.float32)  # 全部掩码
    all_mask_loss = loss_fn(y_true_single, [y_pred_single, all_mask])

    if tf.abs(all_mask_loss) > 1e-6:
        raise AssertionError("all masked test case failed")

    logging.info("all_mask_loss: %s", all_mask_loss)

    logging.info("===== All tests passed =====")
