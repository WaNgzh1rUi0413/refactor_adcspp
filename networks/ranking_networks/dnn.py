import tensorflow as tf
from tensorflow import keras


class DNN(keras.layers.Layer):
    def __init__(self, cfg):
        """
        :param cfg: dict-like
        :param kwargs: optional keyword arguments
        """
        super().__init__()
        self.cfg = cfg
        hidden_units = cfg.get('hidden_units', [64])
        if len(hidden_units) == 1:
            self.layer = keras.layers.Dense(hidden_units[0], activation='relu')
        else:
            self.layer = keras.Sequential(
                [keras.layers.Dense(x, activation='relu') for x in hidden_units]
            )
        self.pred = keras.layers.Dense(1, activation='sigmoid', name='pred')

    def call(self, inputs, **kwargs):
        if isinstance(inputs, dict):  # batchsize, 1, dim
            input_tensor = tf.concat([tf.reduce_sum(v, axis=1) for v in inputs.values()], axis=-1)
        bottom_out = self.layer(input_tensor, **kwargs)
        pred = self.pred(bottom_out)
        return {'pred': pred}

    def get_config(self):
        return dict(cfg=dict(self.cfg))
