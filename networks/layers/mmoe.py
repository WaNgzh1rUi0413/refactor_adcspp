import logging

import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense

from networks.layers.mlp import MLP


class MMoE(Layer):
    def __init__(self, expert_hidden_units, expert_dropout, expert_deep_l2_reg_list,
                 gate_hidden_units, gate_dropout, gate_deep_l2_reg_list,
                 expert_use_bn=True, gate_use_bn=True,
                 expert_activation='relu', gate_activation='relu',
                 expert_gate_units=None, gate_gate_units=None,
                 expert_nums=4, task_nums=2, **kwargs):
        '''
        单层MMoE组件 task_nums 为输出的 Tensor个数
        :param expert_hidden_units:  LIST of INT ,eg [128, 64] 专家MLP层的结构参数
        :param expert_dropout: FLOAT 专家层的dropout
        :param expert_deep_l2_reg_list: LIST of FLOAT ,eg [0.00001, 0.00001]  专家层的l2参数
        :param gate_hidden_units:  LIST of INT ,eg [128, 64] 门控网络MLP层的结构参数
        :param gate_dropout: FLOAT, 门控层的dropout
        :param gate_deep_l2_reg_list: LIST of FLOAT ,eg [0.00001, 0.00001]  门控网络的l2参数
        :param expert_use_bn: BOOL 专家MLP层是否使用BN
        :param gate_use_bn: BOOL 门控MLP层是否使用BN
        :param expert_activation: 专家MLP层的激活函数
        :param gate_activation: 专家MLP层的激活函数
        :param expert_nums: INT , 专家网络的数量
        :param task_nums: INT， 输出tensor的 数量
        :param kwargs:
        :returns List of TensorFlow
        '''
        self.mmoe_expert_units = expert_hidden_units
        self.mmoe_expert_dropout = expert_dropout
        self.mmoe_expert_deep_l2_reg_list = expert_deep_l2_reg_list
        self.mmoe_expert_use_bn = expert_use_bn
        self.mmoe_expert_activation = expert_activation

        self.mmoe_gate_hidden = gate_hidden_units
        self.mmoe_gate_dropout = gate_dropout
        self.mmoe_gate_l2_list = gate_deep_l2_reg_list
        self.mmoe_gate_use_bn = gate_use_bn
        self.mmoe_gate_activation = gate_activation

        self.expert_nums = expert_nums
        self.task_nums = task_nums

        self.expert_layers = []
        self.gate_nets = []
        self.gate_control = []

        for i in range(self.expert_nums):
            # (, None) -> (, mmoe_expert_units[-1])
            expert_network = MLP(hidden_units=self.mmoe_expert_units,
                                 activation=self.mmoe_expert_activation,
                                 l2_reg=self.mmoe_expert_deep_l2_reg_list,
                                 dropout_rate=self.mmoe_expert_dropout,
                                 use_bn=self.mmoe_expert_use_bn,
                                 gate_units=expert_gate_units,
                                 name=f'expert_{i}')
            self.expert_layers.append(expert_network)

        for i in range(self.task_nums):
            # (, None) -> (, mmoe_gate_hidden[-1])
            gate_network = MLP(hidden_units=self.mmoe_gate_hidden,
                               activation=self.mmoe_gate_activation,
                               l2_reg=self.mmoe_gate_l2_list,
                               dropout_rate=self.mmoe_gate_dropout,
                               use_bn=self.mmoe_gate_use_bn,
                               gate_units=gate_gate_units,
                               name=f'gate_{i}')
            # (, None) -> (, expert_nums)
            gate_ctrl = Dense(units=self.expert_nums, activation='softmax')

            self.gate_nets.append(gate_network)
            self.gate_control.append(gate_ctrl)
        super(MMoE, self).__init__(**kwargs)

    def call(self, inputs, training=None, **kwargs):
        '''
        :param inputs: Tensor, 形状为(B, N)
        
        '''
        expert_outputs, gate_outputs = [], []
        for expert_layer in self.expert_layers:
            # (B, N) -> (B, mmoe_expert_units[-1])
            expert_output = expert_layer(inputs, training=training)
            # (B, mmoe_expert_units[-1]) -> (B, mmoe_expert_units[-1], 1)
            expert_output = tf.expand_dims(expert_output, axis=2)
            # -> expert_nums * [(B, mmoe_expert_units[-1], 1)]
            expert_outputs.append(expert_output)
        # -> (B, mmoe_expert_units[-1], expert_nums)
        expert_tensor = tf.concat(expert_outputs, axis=2)

        for gate_net, gate_ctrl in zip(self.gate_nets, self.gate_control):
            # (B, N) -> (B, mmoe_gate_hidden[-1])
            mmoe_gate_inp = gate_net(inputs, training=training)
            # (B, mmoe_gate_hidden[-1]) -> (B, expert_nums)
            gate_output = gate_ctrl(mmoe_gate_inp)
            # (B, expert_nums) -> (B, 1, expert_nums)
            gate_output = tf.expand_dims(gate_output, axis=1)
            gate_outputs.append(gate_output)

        final_outputs = []
        for gate_output in gate_outputs:
            weighted_expert_output = expert_tensor * gate_output
            # (B, mmoe_expert_units[-1], expert_nums) -> (B, mmoe_expert_units[-1])
            task_output = tf.reduce_sum(input_tensor=weighted_expert_output, axis=2)
            final_outputs.append(task_output)

        # 返回 task_nums * [(B, mmoe_expert_units[-1])]
        return final_outputs

    def get_config(self):
        this_config = {
            'expert_hidden_units': self.mmoe_expert_units,
            'expert_dropout': self.mmoe_expert_dropout,
            'expert_deep_l2_reg_list': self.mmoe_expert_deep_l2_reg_list,
            'expert_activation': self.mmoe_expert_activation,

            'gate_hidden_units': self.mmoe_gate_hidden,
            'gate_dropout': self.mmoe_gate_dropout,
            'gate_deep_l2_reg_list': self.mmoe_gate_l2_list,
            'gate_activation': self.mmoe_gate_activation,

            'expert_nums': self.expert_nums,
            'task_nums': self.task_nums,

            'expert_use_bn': self.mmoe_expert_use_bn,
            'gate_use_bn': self.mmoe_gate_use_bn,
        }
        config = super(MMoE, self).get_config()
        config.update(this_config)
        return config
