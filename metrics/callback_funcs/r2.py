import logging
import tensorflow as tf


class R2Validator(tf.keras.callbacks.Callback):
    """
    每个 epoch 末在验证集计算 R2 并写回 logs
    val_data : tuple(X_val, y_val)
    val_output_name: val 输出list
    val_label_name： val 标签list
    """

    def __init__(self, val_data, val_output_name, val_label_name):
        super().__init__()
        self.val_data = val_data
        self.val_output_name = val_output_name
        self.val_label_name = val_label_name

    def on_epoch_end(self, epoch, logs=None):
        """
        流式计算：
        R2 =  1.0 - rss / tss
        rss = residual
        tss = sum_y2 - sum_y/n
        """

        if logs is None:
            logs = {}
        count = 0
        sum_y = {}
        sum_y2 = {}
        residual = {}
        for _ in self.val_label_name:
            sum_y[_] = tf.constant(0.)
            sum_y2[_] = tf.constant(0.)
            residual[_] = tf.constant(0.)
        for one_batch in self.val_data:
            one_batch_input = one_batch[0]
            one_batch_label = one_batch[1]
            one_batch_pred = self.model.predict(one_batch_input, verbose=0)
            for output, label in zip(self.val_output_name, self.val_label_name):
                sum_y[label] = tf.reduce_sum(one_batch_label[label]) + sum_y[label]
                sum_y2[label] = tf.reduce_sum(tf.square(one_batch_label[label])) + sum_y2[label]
                residual[label] = (tf.reduce_sum(tf.square(one_batch_label[label] - one_batch_pred[output]))
                                   + residual[label])
            count += tf.shape(one_batch_pred[self.val_output_name[0]])[0]
        total_r2 = 0.0
        for _, label in zip(self.val_output_name, self.val_label_name):
            rss = residual[label].numpy()
            tss = sum_y2[label].numpy() - tf.square(sum_y[label]).numpy() / count
            r2 = (1. - rss / tss) if tss != 0 else 0.
            total_r2 += r2
            logs[f'val {label}_r2'] = float(r2)
            logging.info(f"val {label}_r2:{float(r2)}")
        logs["total_val_r2"] = total_r2