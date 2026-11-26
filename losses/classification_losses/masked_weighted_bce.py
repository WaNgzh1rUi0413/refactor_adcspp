import tensorflow as tf
from keras.losses import Loss


class MaskedWeightedBCE(Loss):
    """
    label: 1 = 负反馈, 0 = 无反馈
    """

    def __init__(self, pos_weight=30.0, name="masked_weighted_bce"):
        super().__init__(name=name)
        self.pos_weight = pos_weight

    def call(self, y_true, y_pred):
        label, mask = y_true

        # ---- cast ----
        label = tf.cast(label, tf.float32)
        mask = tf.cast(mask, tf.float32)

        # ---- flatten 全部 ----
        label = tf.reshape(label, (-1,))
        mask = tf.reshape(mask, (-1,))
        logits = tf.reshape(y_pred, (-1,))

        # ---- weighted BCE with logits ----
        loss = tf.nn.weighted_cross_entropy_with_logits(
            labels=label,
            logits=logits,
            pos_weight=self.pos_weight
        )

        loss = loss * mask
        return tf.reduce_sum(loss) / (tf.reduce_sum(mask) + 1e-8)
