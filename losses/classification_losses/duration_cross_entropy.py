import tensorflow as tf
from tensorflow.keras.losses import Loss


class DurationCrossEntropyLoss(Loss):
    """
    自定义播放时长交叉熵损失函数：
        L = - [ (t / (1 + t)) * log(p) + (1 - t / (1 + t)) * log(1 - p) ]
    其中 p = sigmoid(z)，z为模型输出。

    Args:
        from_logits (bool): 如果为True，则自动对y_pred应用sigmoid。
        reduction (str): 损失的聚合方式。
        name (str): 损失名称。
    """

    def __init__(self, from_logits=True, reduction='auto', name='duration_cross_entropy_loss'):
        super().__init__(reduction=reduction, name=name)
        self.from_logits = from_logits

    def call(self, y_true, y_pred):
        """
        Args:
            y_true: 真实播放时长，形状为 (B, 1)
            y_pred: 模型预测logit（或概率），形状为 (B, 1), 已做exp()处理, 因此sigmoid无需再处理

        Returns:
            平均损失（scalar tensor）
        """
        y_true, loss_mask = y_true

        # y_pred 现在应该是 Tensor
        if y_pred is None:
            raise ValueError("y_pred is None. Check model output!")

        # 转换为 float32 并展平
        loss_mask = tf.cast(tf.reshape(loss_mask, [-1, 1]), tf.float32)
        y_true = tf.cast(tf.reshape(y_true, [-1, 1]), tf.float32)
        y_pred = tf.cast(tf.reshape(y_pred, [-1, 1]), tf.float32)

        label = y_true / (1 + y_true)

        loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=label, logits=y_pred) * (1 + y_true)

        # 计算平均 loss
        loss = loss * loss_mask
        return tf.reduce_sum(loss) / (tf.reduce_sum(loss_mask) + 1e-8)
