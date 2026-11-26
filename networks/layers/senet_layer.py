import logging

import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, Flatten


class SENETLayer(Layer):
    """
    FiBiNET的SENET部分，参考论文：
    FiBiNET: Combining Feature Importance and Bilinear feature Interaction for Click-Through Rate Prediction
    Args:
        senet_type：fields或elements粒度，需要根据实际情况选择，其中fields粒度会对特征加权，elements粒度对每个单值加权
        reduction_ratio: excitation时units比例，需要调整
        senet_activation: excitation时激活函数，基本不需要调整
        senet_output_activation: 决定weight的范围的激活函数

    Inputs:
        input shape '3D tensor list' [(batch_size, 1, embedding_size)] * feature_num

    Outpus:
        output shape '2D tensor' (batch_size, feature_num * embedding_size)
    """

    def __init__(self,
                 senet_type='fields',
                 reduction_ratio=3,
                 senet_activation='relu',
                 senet_output_activation=None,
                 name='senet_layer',
                 **kwargs):
        self.senet_type = senet_type
        self.reduction_ratio = reduction_ratio
        self.senet_activation = senet_activation
        if senet_output_activation is None:
            senet_output_activation = senet_activation
        self.senet_output_activation = senet_output_activation

        self.field_size = 0
        self.reduction_size = None
        self.squeeze_z_list = list()
        self.re_weight_v_list = list()
        self.flatten_for_elements = None
        self.flatten_for_elements_reweight = None
        self.dense_for_squeeze = None
        self.dense_for_excitation = None
        self.output_size = 0

        super(SENETLayer, self).__init__(name=name, **kwargs)

    def build(self, input_shape):
        if not isinstance(input_shape, list):
            raise ValueError('Input shape should be 3D tensor list.')

        if self.senet_type == 'fields':
            self.field_size = int(len(input_shape))
        elif self.senet_type == 'elements':
            for each_shape in input_shape:
                self.field_size += int(each_shape[1]) * int(each_shape[2])
        else:
            raise ValueError('senet_type must be fields or elements')

        self.reduction_size = max(1, self.field_size // self.reduction_ratio)

        self.flatten_for_elements = Flatten(name='elements_flatten')
        self.flatten_for_elements_reweight = Flatten(name='elements_flatten_reweight')
        self.dense_for_squeeze = Dense(units=self.reduction_size, activation=self.senet_activation,
                                       name='dense_for_squeeze')
        self.dense_for_excitation = Dense(units=self.field_size, activation=self.senet_output_activation,
                                          name='dense_for_excitation')

        super(SENETLayer, self).build(input_shape)

    def call(self, inputs, training=None, **kwargs):
        # step1 is squeeze
        if self.senet_type == 'fields':
            for each_feature in inputs:
                self.squeeze_z_list.append(tf.reduce_mean(input_tensor=each_feature, axis=-1))
            squeeze_z = tf.concat(self.squeeze_z_list, axis=-1)
        elif self.senet_type == 'elements':
            squeeze_z_concat = tf.concat(inputs, axis=-1)
            squeeze_z = self.flatten_for_elements(squeeze_z_concat)
        else:
            raise ValueError('senet_type must be fields or elements')

        # step2 is excitation
        excitation_z = self.dense_for_squeeze(squeeze_z)
        excitation_a = self.dense_for_excitation(excitation_z)

        # step3 is re_weight
        if self.senet_type == 'fields':
            excitation_a_list = tf.split(tf.expand_dims(excitation_a, axis=-1), self.field_size, axis=1)
            for index, _ in enumerate(inputs):
                self.re_weight_v_list.append(tf.multiply(inputs[index], excitation_a_list[index]))
            re_weight_v = self.flatten_for_elements_reweight(tf.concat(self.re_weight_v_list, axis=-1))
        elif self.senet_type == 'elements':
            inputs_flatten = self.flatten_for_elements(tf.concat(inputs, axis=-1))
            re_weight_v = tf.multiply(inputs_flatten, excitation_a)
        else:
            raise ValueError('senet_type must be fields or elements')

        return re_weight_v

    def get_config(self):
        config = {
            'senet_type': self.senet_type,
            'reduction_ratio': self.reduction_ratio,
            'senet_activation': self.senet_activation,
            'senet_output_activation': self.senet_output_activation
        }
        base_config = super(SENETLayer, self).get_config()
        base_config.update(config)
        return base_config
