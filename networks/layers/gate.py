import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense


class GateNU(Layer):
    def __init__(self, hidden_units=64, **kwargs):
        super(GateNU, self).__init__(**kwargs)
        self.hidden_units = hidden_units
        self.gate_dense1 = None
        self.gate_dense2 = None

    def build(self, input_shape):
        if not isinstance(input_shape, list) or len(input_shape) != 2:
            raise ValueError('input must be a list of 2 tensors')

        main_input_shape, gate_input_shape = input_shape
        self.output_dim = main_input_shape[-1]

        self.gate_dense1 = Dense(self.hidden_units, activation='relu')
        self.gate_dense2 = Dense(self.output_dim, activation='sigmoid')

        super(GateNU, self).build(input_shape)

    def call(self, inputs):
        x, gate_input = inputs

        gate = self.gate_dense1(gate_input)
        gate = self.gate_dense2(gate)
        gate = gate * 2.0

        return x * gate

    def get_config(self):
        config = super(GateNU, self).get_config()
        config.update({
            'hidden_units': self.hidden_units
        })
        return config