import logging

import tensorflow as tf
from tensorflow.keras.losses import Loss


class DeCorrelationLoss(Loss):
    def __init__(self, name='de_correlation_loss', expert_num=2):
        super().__init__(name=name)
        self.expert_num = expert_num

    def call(self, y_true, y_pred):
        """
        计算De-Correlation损失
        :param y_true
        :param y_pred: 专家网络的输出，[(batch_size,dim)] * expert_num
        :return: 计算的去相关性损失
        """
        expert_outputs = tf.stack(y_pred, axis=-1)  # batch_size * dim * expert_num
        expert_mean = tf.reduce_mean(expert_outputs, axis=0, keepdims=True)  # batch_size * 1 * expert_num
        expert_center_t = tf.transpose(expert_outputs - expert_mean, [2, 0, 1])
        all_loss_list = []
        for expert_i in range(1, self.expert_num):
            for expert_j in range(0, expert_i):
                all_loss_list.append(tf.reduce_mean(tf.abs(tf.matmul(expert_center_t[expert_i, :, :],
                                                                     expert_center_t[expert_j, :, :],
                                                                     transpose_a=True))))
        de_correlation_loss = tf.reduce_sum(all_loss_list)
        return de_correlation_loss
