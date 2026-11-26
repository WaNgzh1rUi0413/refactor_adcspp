import tensorflow as tf
from tensorflow.keras.losses import Loss

# =========================
# 常量（替代 EPS / EPS6）
# =========================
_EPS = 1e-7
_EPS6 = 1e-6


# =========================
# reduce_masked_loss 内联实现
# =========================
def reduce_masked_loss(loss, mask, reduction='auto', loss_name=None):
    """
    Args:
        loss: (B,) tensor
        mask: (B,) tensor, 0/1
        reduction: 'auto' | 'sum' | 'mean' | 'none'
    """
    mask = tf.cast(mask, tf.float32)
    loss = tf.cast(loss, tf.float32)

    valid_cnt = tf.reduce_sum(mask)

    if reduction in ('auto', 'mean'):
        return tf.math.divide_no_nan(tf.reduce_sum(loss), valid_cnt)
    elif reduction == 'sum':
        return tf.reduce_sum(loss)
    elif reduction == 'none':
        return loss
    else:
        raise ValueError(f"[{loss_name}] Unknown reduction type: {reduction}")


class MaskedConditionalFocalLoss(Loss):
    """
    条件 Focal Loss：
    - event == 1 才计算 sign 的 Focal Loss
    - 兼容：
        1) y_true = label_event, y_pred = event_logit
        2) y_true = [label_event, label_sign], y_pred = sign_logit
        3) y_true = label, y_pred = [logit, mask]
    """

    def __init__(self, gamma=2.0, alpha=0.25,
                 reduction='auto',
                 name="masked_conditional_focal_loss"):
        super().__init__(reduction=reduction, name=name)
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def call(self, y_true, y_pred):

        # -----------------------------
        # 1. 解析 label / mask / logit
        # -----------------------------

        # 情况 A：y_true = [event, sign]
        if isinstance(y_true, (list, tuple)) and len(y_true) == 2:
            label_event, label_sign = y_true
            logit = y_pred
            loss_mask = label_event

        # 情况 B：y_pred = [logit, mask]
        elif isinstance(y_pred, (list, tuple)) and len(y_pred) == 2:
            logit, loss_mask = y_pred
            label_sign = y_true

        # 情况 C：普通二分类（event）
        else:
            logit = y_pred
            label_sign = y_true
            loss_mask = tf.ones_like(label_sign)

        label_sign = tf.cast(label_sign, tf.float32)
        loss_mask = tf.cast(loss_mask, tf.float32)

        # -----------------------------
        # 2. sigmoid → probability
        # -----------------------------
        prediction = tf.sigmoid(logit)
        prediction = tf.clip_by_value(prediction, _EPS, 1.0 - _EPS6)

        # -----------------------------
        # 3. focal loss
        # -----------------------------
        pos_loss = -self.alpha * tf.pow(1.0 - prediction, self.gamma) \
                   * label_sign * tf.math.log(prediction)

        neg_loss = -(1.0 - self.alpha) * tf.pow(prediction, self.gamma) \
                   * (1.0 - label_sign) * tf.math.log(1.0 - prediction)

        loss = pos_loss + neg_loss

        loss = tf.squeeze(loss, axis=-1)
        loss_mask = tf.squeeze(loss_mask, axis=-1)

        masked_loss = loss * loss_mask

        # -----------------------------
        # 4. reduce
        # -----------------------------
        return reduce_masked_loss(
            masked_loss,
            loss_mask,
            reduction=self.reduction,
            loss_name=self.name
        )

    def get_config(self):
        config = super().get_config()
        config.update({
            "gamma": self.gamma,
            "alpha": self.alpha,
            "reduction": self.reduction
        })
        return config