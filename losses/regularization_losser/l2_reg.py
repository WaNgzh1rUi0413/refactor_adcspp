import tensorflow as tf
from tensorflow.keras.losses import Loss


class L2RegLoss(Loss):
    """
    L2正则化损失函数
    """

    def __init__(self, name: str = 'l2_reg_loss', **kargs):
        super().__init__(name=name, **kargs)

    def call(self, y_true=None, y_pred=None):
        l2_loss = tf.reduce_sum(tf.square(y_pred))
        return l2_loss
