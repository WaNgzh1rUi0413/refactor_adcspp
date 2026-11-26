import tensorflow as tf
from tensorflow.keras.layers import Layer


class DislikeFinalProbLayer(Layer):
    def __init__(self, axis=-1, name=None):
        super(DislikeFinalProbLayer, self).__init__(name=name)
        self.axis = axis

    def call(self, inputs, **kwargs):
        event_logit, sign_logit = inputs
        p_event = tf.sigmoid(event_logit)
        p_sign = tf.sigmoid(sign_logit)
        p_no_feedback = 1 - p_event
        p_positive = p_event * p_sign
        p_negative = p_event * (1 - p_sign)
        probs = tf.concat(
            [p_negative, p_no_feedback, p_positive],
            axis=-1
        )  # (B, 3)

        pred_class = tf.argmax(probs, axis=-1)

        # 映射到 {-1, 0, 1}
        pred_feedback = tf.where(
            pred_class == 0, -1,
            tf.where(pred_class == 1, 0, 1)
        )

        return pred_feedback
