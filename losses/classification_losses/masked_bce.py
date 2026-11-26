import logging

import tensorflow as tf
from tensorflow.keras.losses import Loss, BinaryCrossentropy


def _get_loss_mask(y_pred, y_true):
    if isinstance(y_true, (list, tuple)):
        y_true, loss_mask = y_true
    elif isinstance(y_pred, (list, tuple)):
        y_pred, loss_mask = y_pred
    else:
        raise ValueError("请提供 mask，例如 y_true=[label, mask]")
    loss_mask = tf.squeeze(loss_mask, axis=-1)
    return loss_mask, y_pred, y_true


class MaskedBCE(Loss):
    def __init__(self, from_logits=False, reduction='auto', name='masked_bce', **kwargs):
        super().__init__(reduction=reduction, name=name)
        self.bce = BinaryCrossentropy(from_logits=from_logits, reduction='none', **kwargs)

    def call(self, y_true, y_pred):
        """
        计算MaskedBCE损失
        :param y_true: 真实标签，
                        (B, 1)的tensor(单标签场景)
        :param y_pred: list,第一个位置为预测值,第二个位置为mask,
                        预测值为(B, 1)的tensor(单标签场景)
                        mask为(B, 1)的tensor, 表示样本粒度的mask
        :return: 计算的BCE损失
        """
        loss_mask, y_pred, y_true = _get_loss_mask(y_pred, y_true)

        per_example_loss = self.bce(y_true, y_pred)
        masked_loss = per_example_loss * loss_mask

        # 计算有效样本的平均损失
        return tf.math.divide_no_nan(tf.reduce_sum(masked_loss), tf.reduce_sum(loss_mask))


class MaskedMultiLabelBCE(Loss):
    def __init__(self, from_logits=False, reduction='auto', name='masked_bce', **kwargs):
        super().__init__(reduction=reduction, name=name)
        self.bce = BinaryCrossentropy(from_logits=from_logits, reduction='none', **kwargs)

    def call(self, y_true, y_pred):
        """
        计算MaskedBCE损失
        :param y_true: 真实标签，[(B, 1), (B, 1), ...]的tensor列表(多标签场景)
        :param y_pred: 包含两个元素的列表:
                        1. 预测值：[(B, 1), (B, 1), ...]的tensor列表或(B, task_num)的tensor
                        2. 掩码：可以是(B, 1)的tensor(整体的样本级掩码)，或[(B, 1), (B, 1), ...]的tensor列表(对每个标签样本级掩码)
        :return: 计算的BCE损失
        """
        loss_mask, y_pred, y_true = _get_loss_mask(y_pred, y_true)

        # 转换为(B, task_num)
        y_true = tf.concat(y_true, axis=1)
        if isinstance(y_pred, (list, tuple)):
            y_pred = tf.concat(y_pred, axis=1)

        # 多标签场景转换为(B, task_num, 1)
        y_true = tf.expand_dims(y_true, axis=-1)
        y_pred = tf.expand_dims(y_pred, axis=-1)

        # loss计算结果为(B, task_num)
        per_example_loss = self.bce(y_true, y_pred)

        # 处理分标签的掩码
        if isinstance(loss_mask, (list, tuple)):
            # 对每个标签样本级掩码：[(B, 1), (B, 1), ...]
            if len(loss_mask) != y_pred.shape[1]:
                raise ValueError(f"num of masks:({len(loss_mask)}) must equal to num of preds:({y_pred.shape[1]})")
            # 掩码列表转换为(B, task_num)
            loss_mask = tf.concat(loss_mask, axis=1)
        # 计算各个任务的样本数(task_num,)
        per_task_valid = tf.reduce_sum(loss_mask, axis=0)
        # 分任务计算有效样本的平均损失
        loss_mask = tf.math.divide_no_nan(loss_mask, per_task_valid)

        masked_loss = per_example_loss * loss_mask

        # 计算有效样本的平均损失
        return tf.math.divide_no_nan(tf.reduce_sum(masked_loss), tf.reduce_sum(loss_mask))


class MaskedDelayBCE(Loss):
    def __init__(self, from_logits=False, reduction='auto', name='masked_bce', **kwargs):
        super().__init__(reduction=reduction, name=name)
        self.bce = BinaryCrossentropy(from_logits=from_logits, reduction='none', **kwargs)

    def call(self, y_true, y_pred):
        """
        计算MaskedBCE损失
        :param y_true: 真实标签，
                        (B, 1)的tensor(单标签场景)
        :param y_pred: list,第一个位置为预测值,第二个位置为mask,
                        预测值为(B, 1)的tensor(单标签场景)
                        mask为(B, 1)的tensor, 表示样本粒度的mask
        :return: 计算的BCE损失
        """
        loss_mask, y_pred, y_true = _get_loss_mask(y_pred, y_true)
        valid_indices = tf.where(y_true > tf.constant(-1.0))

        def compute_loss():
            per_example_loss = self.bce(tf.gather(y_true, valid_indices), tf.gather(y_pred, valid_indices))
            return per_example_loss * tf.gather(loss_mask, valid_indices)

        def zero_loss():
            return tf.constant(0.0)

        masked_loss = tf.cond(tf.size(valid_indices) > 0, compute_loss, zero_loss)

        # 计算有效样本的平均损失
        return tf.math.divide_no_nan(tf.reduce_sum(masked_loss), tf.reduce_sum(tf.gather(loss_mask, valid_indices)))


if __name__ == "__main__":
    loss_fn = MaskedBCE(from_logits=False)

    logging.info("===== single label test =====")
    # 单标签场景数据
    y_true_single = tf.constant([[1.0], [0.0], [1.0], [0.0]], dtype=tf.float32)  # (4, 1)
    y_pred_single = tf.constant([[0.9], [0.1], [0.2], [0.8]], dtype=tf.float32)  # (4, 1)
    mask_single = tf.constant([[1.0], [1.0], [0.0], [1.0]], dtype=tf.float32)  # (4, 1)

    single_loss = loss_fn(y_true_single, [y_pred_single, mask_single])

    bce = BinaryCrossentropy(from_logits=False, reduction='none')
    manual_single_loss = bce(y_true_single, y_pred_single)
    manual_single_loss = tf.reduce_sum(manual_single_loss * tf.squeeze(mask_single)) / tf.reduce_sum(mask_single)

    if tf.abs(single_loss - manual_single_loss) > 1e-6:
        raise AssertionError("single label test case failed")

    logging.info("maual_siungle_loss: %s, single_loss: %s", manual_single_loss, single_loss)

    logging.info("===== multi label test =====")
    loss_fn = MaskedMultiLabelBCE(from_logits=False)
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
    # 计算每个任务的损失
    task_losses = []
    for i in range(2):  # 两个任务
        task_bce = bce(y_true_multi_list[i], y_pred_multi_list[i])
        task_masked_bce = task_bce * tf.squeeze(mask_single)
        task_losses.append(task_masked_bce)

    # 对所有任务和样本求和
    total_masked_loss = tf.reduce_sum(tf.stack(task_losses, axis=1))
    manual_multi_loss = tf.math.divide_no_nan(
        total_masked_loss,
        tf.reduce_sum(mask_single)
    )

    if tf.abs(multi_loss_list - manual_multi_loss) > 1e-6:
        raise AssertionError("multi label(list) test case failed")

    if tf.abs(multi_loss_tensor - manual_multi_loss) > 1e-6:
        raise AssertionError("multi label(tensor) test case failed")

    logging.info("maual_multi_loss: %s, multi_loss_list: %s, multi_loss_tensor: %s", manual_multi_loss,
                 multi_loss_list, multi_loss_tensor)

    logging.info("===== all masked test =====")
    loss_fn = MaskedBCE(from_logits=False)
    all_mask = tf.constant([[0.0], [0.0], [0.0], [0.0]], dtype=tf.float32)  # 全部掩码
    all_mask_loss = loss_fn(y_true_single, [y_pred_single, all_mask])

    if all_mask_loss != 0.0:
        raise AssertionError("all masked test case failed")

    logging.info("all_mask_loss: %s", all_mask_loss)
