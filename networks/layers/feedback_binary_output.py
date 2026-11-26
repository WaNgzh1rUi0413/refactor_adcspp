import tensorflow as tf
from tensorflow.keras.layers import Layer


class FeedbackBinaryOutput(Layer):
    def __init__(self, threshold=0.5, name=None):
        super(FeedbackBinaryOutput, self).__init__(name=name)
        self.threshold = threshold

    def call(self, inputs, **kwargs):
        """
        inputs: event_logit (logits, NOT sigmoid)
        """
        event_logit = inputs

        # 概率：P(负反馈)
        p_negative = tf.sigmoid(event_logit)

        # 二分类判决
        # p >= threshold → 负反馈(-1)
        # p <  threshold → 无反馈(0)
        pred_feedback = tf.where(
            p_negative >= self.threshold,
            tf.constant(1, dtype=tf.int32),
            tf.constant(0, dtype=tf.int32)
        )

        return pred_feedback
