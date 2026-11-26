import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense

from networks.layers.mlp import MLP


class PLE(Layer):
    def __init__(self, expert_hidden_units, expert_dropout, expert_deep_l2_reg_list,
                 gate_hidden_units, gate_dropout, gate_deep_l2_reg_list,
                 expert_use_bn=True, gate_use_bn=True,
                 expert_activation='relu', gate_activation='relu',
                 # PLE 相关配置
                 num_levels=2, experts_per_task=2, shared_experts=2, task_nums=2, name='ple', **kwargs):
        """
        PLE 模块，区分任务专属专家（task_specific expert）和共享专家（shared expert），支持设置不同深度的num_levels抽取层，
        num_levels = 1 时退化为cgc。
        :param expert_hidden_units:  LIST of INT ,eg [128, 64] 专家MLP层的结构参数
        :param expert_dropout: FLOAT 专家层的dropout
        :param expert_deep_l2_reg_list: LIST of FLOAT ,eg [0.00001, 0.00001]  专家层的l2参数
        :param gate_hidden_units:  LIST of INT ,eg [128, 64] 门控网络MLP层的结构参数
        :param gate_dropout: FLOAT, 门控层的dropout
        :param gate_deep_l2_reg_list: LIST of FLOAT ,eg [0.00001, 0.00001]  门控网络的l2参数
        :param expert_use_bn: BOOL 专家MLP层是否使用BN
        :param gate_use_bn: BOOL 门控MLP层是否使用BN
        :param expert_activation: 专家MLP层的激活函数
        :param gate_activation: gate MLP层的激活函数
        :param num_levels: INT, ple独有参数，级联数
        :param experts_per_task: INT/LIST of INT, ple独有参数，每个任务专家数
        :param shared_experts: INT/LIST of INT, ple独有参数，每层的共享专家数
        :param task_nums: 任务数
        :param kwargs:
        :returns List of TensorFlow
        """

        super(PLE, self).__init__(name=name, **kwargs)

        self.ple_expert_units = expert_hidden_units
        self.ple_expert_dropout = expert_dropout
        self.ple_expert_l2 = expert_deep_l2_reg_list
        self.ple_expert_use_bn = expert_use_bn
        self.ple_expert_activation = expert_activation

        self.ple_gate_hidden = gate_hidden_units
        self.ple_gate_dropout = gate_dropout
        self.ple_gate_l2 = gate_deep_l2_reg_list
        self.ple_gate_use_bn = gate_use_bn
        self.ple_gate_activation = gate_activation

        self.task_nums = int(task_nums)
        self.num_levels = int(num_levels)

        self.experts_per_task = self._normalize_experts_per_task(experts_per_task)
        self.shared_experts = self._normalize_shared_experts(shared_experts)

        self.task_experts_layers = []
        self.shared_experts_layers = []
        self.task_gate_nets_layers = []
        self.task_gate_ctrls_layers = []
        self.shared_gate_nets_layers = []
        self.shared_gate_ctrls_layers = []

        for level in range(self.num_levels):
            self.task_experts_layers.append(self._create_task_experts_for_level(level))
            self.shared_experts_layers.append(self._create_shared_experts_for_level(level))
            task_gate_nets, task_gate_ctrls = self._create_task_gates_for_level(level)
            self.task_gate_nets_layers.append(task_gate_nets)
            self.task_gate_ctrls_layers.append(task_gate_ctrls)
            if level > 0:
                shared_gate_net, shared_gate_ctrl = self._create_shared_gate_for_level(level)
                self.shared_gate_nets_layers.append(shared_gate_net)
                self.shared_gate_ctrls_layers.append(shared_gate_ctrl)

    def _normalize_experts_per_task(self, experts_per_task):
        if isinstance(experts_per_task, int):
            if experts_per_task <= 0:
                raise ValueError(f"experts_per_task must be a positive integer, got {experts_per_task}.")

            self.per_lvl_specific_experts_num = experts_per_task * self.task_nums
            return [experts_per_task] * self.task_nums

        elif isinstance(experts_per_task, (list, tuple)):
            # 校验长度
            if len(experts_per_task) != self.task_nums:
                raise ValueError(f"experts_per_task({experts_per_task}) length must be equal to "
                                 f"task_nums({self.task_nums}).")

            # 2. 校验列表内的每个元素是否为正数
            if any(e <= 0 for e in experts_per_task):
                raise ValueError(f"All values in experts_per_task must be positive integers, got {experts_per_task}.")

            self.per_lvl_specific_experts_num = sum(experts_per_task)
            return list(experts_per_task)

        else:
            raise TypeError(f"experts_per_task must be int or list/tuple, got {type(experts_per_task)}.")

    def _normalize_shared_experts(self, shared_experts):
        if isinstance(shared_experts, int):
            return [shared_experts] * self.num_levels
        else:
            if len(shared_experts) == self.num_levels:
                return list(shared_experts)
            else:
                raise ValueError(f"shared_experts({shared_experts}) length must be equal to "
                                 f"num_levels({self.num_levels}).")

    def _create_task_experts_for_level(self, level):
        per_task_experts = []
        for task_index in range(self.task_nums):
            task_experts = [
                MLP(hidden_units=self.ple_expert_units,
                    activation=self.ple_expert_activation,
                    l2_reg=self.ple_expert_l2,
                    dropout_rate=self.ple_expert_dropout,
                    use_bn=self.ple_expert_use_bn,
                    gate_units=None,
                    name=f'{self.name}_lvl{level}_task{task_index}_expert{expert_index}')
                for expert_index in range(self.experts_per_task[task_index])
            ]
            per_task_experts.append(task_experts)
        return per_task_experts

    def _create_shared_experts_for_level(self, level):
        return [
            MLP(hidden_units=self.ple_expert_units,
                activation=self.ple_expert_activation,
                l2_reg=self.ple_expert_l2,
                dropout_rate=self.ple_expert_dropout,
                use_bn=self.ple_expert_use_bn,
                gate_units=None,
                name=f'{self.name}_lvl{level}_shared_expert{expert_index}')
            for expert_index in range(self.shared_experts[level])
        ]

    def _create_task_gates_for_level(self, level):
        task_gate_nets, task_gate_ctrls = [], []
        for task_index in range(self.task_nums):
            gate_net = MLP(hidden_units=self.ple_gate_hidden,
                           activation=self.ple_gate_activation,
                           l2_reg=self.ple_gate_l2,
                           dropout_rate=self.ple_gate_dropout,
                           use_bn=self.ple_gate_use_bn,
                           gate_units=None,
                           name=f'{self.name}_lvl{level}_task{task_index}_gate')
            out_dim = self.experts_per_task[task_index] + self.shared_experts[level]
            gate_ctrl = Dense(units=out_dim, activation='softmax',
                              name=f'{self.name}_lvl{level}_task{task_index}_gate_ctrl')
            task_gate_nets.append(gate_net)
            task_gate_ctrls.append(gate_ctrl)
        return task_gate_nets, task_gate_ctrls

    def _create_shared_gate_for_level(self, level):
        shared_gate_net = MLP(hidden_units=self.ple_gate_hidden,
                              activation=self.ple_gate_activation,
                              l2_reg=self.ple_gate_l2,
                              dropout_rate=self.ple_gate_dropout,
                              use_bn=self.ple_gate_use_bn,
                              gate_units=None,
                              name=f'{self.name}_lvl{level}_shared_gate')
        shared_out_dim = self.per_lvl_specific_experts_num + self.shared_experts[level]
        shared_gate_ctrl = Dense(units=shared_out_dim, activation='softmax',
                                 name=f'{self.name}_lvl{level}_shared_gate_ctrl')
        return shared_gate_net, shared_gate_ctrl

    def call(self, inputs, training=None, **kwargs):
        """
        :param inputs: dict{list}, {[tensor * task_expert_num], [tensor * task_gate_num], [tensor * shared_expert_num],
        [tensor * shared_gate_num]}}
        :param training: training flag
        :return: List[Tensor]，长度=task_nums，每个 (B, H)
        """
        task_expert_inputs, shared_expert_inputs, task_gate_inputs, shared_gate_inputs = \
            (inputs.get("task_expert_inputs", []), inputs.get("shared_expert_inputs", []),
             inputs.get("task_gate_inputs", []), inputs.get("shared_gate_inputs", []))

        self._validate_inputs(task_expert_inputs, task_gate_inputs)

        for level in range(self.num_levels):
            if len(shared_expert_inputs) != self.shared_experts[level]:
                raise ValueError("shared_experts_inputs must has same length as shared_experts")

            task_expert_outs = self._compute_task_expert_outputs(level, task_expert_inputs, training)
            shared_outs = self._compute_shared_expert_outputs(level, shared_expert_inputs, training)
            shared_stack = tf.concat(shared_outs, axis=2) if shared_outs else None

            next_task_experts_inputs = []
            for task_index in range(self.task_nums):
                task_stack = tf.concat(task_expert_outs[task_index], axis=2) if task_expert_outs[task_index] else None
                all_experts = self._concat_experts_for_task(task_stack, shared_stack)
                h_next = self._compute_task_gate_output(level, task_index, task_gate_inputs, all_experts, training)
                next_task_experts_inputs.append(h_next)

            next_shared_experts_inputs = None
            if level > 0:
                next_shared_experts_inputs = self._compute_shared_gate_output(
                    level, task_expert_outs, shared_outs, shared_gate_inputs, training)

            task_expert_inputs, shared_expert_inputs, task_gate_inputs, shared_gate_inputs = \
                self._update_inputs_for_next_level(level, next_task_experts_inputs, next_shared_experts_inputs,
                                                  shared_expert_inputs, task_gate_inputs, shared_gate_inputs)

        return task_expert_inputs

    def _validate_inputs(self, task_expert_inputs, task_gate_inputs):
        if len(task_expert_inputs) != self.task_nums or len(task_gate_inputs) != self.task_nums:
            raise ValueError("task_expert_inputs and task_gate_inputs must have same length as task_nums")

    def _compute_task_expert_outputs(self, level, task_expert_inputs, training):
        task_expert_outs = []
        for task_index in range(self.task_nums):
            task_outs = []
            for expert in self.task_experts_layers[level][task_index]:
                h = expert(task_expert_inputs[task_index], training=training)
                task_outs.append(tf.expand_dims(h, axis=2))
            task_expert_outs.append(task_outs)
        return task_expert_outs

    def _compute_shared_expert_outputs(self, level, shared_expert_inputs, training):
        shared_outs = []
        for i, expert in enumerate(self.shared_experts_layers[level]):
            h = expert(shared_expert_inputs[i], training=training)
            shared_outs.append(tf.expand_dims(h, axis=2))
        return shared_outs

    def _concat_experts_for_task(self, task_stack, shared_stack):
        if shared_stack is not None and task_stack is not None:
            return tf.concat([task_stack, shared_stack], axis=2)
        elif task_stack is not None:
            return task_stack
        elif shared_stack is not None:
            return shared_stack
        else:
            raise RuntimeError("No experts in this level.")

    def _compute_task_gate_output(self, level, task_index, task_gate_inputs, all_experts, training):
        gate_hidden = self.task_gate_nets_layers[level][task_index](task_gate_inputs[task_index], training=training)
        gate_logits = self.task_gate_ctrls_layers[level][task_index](gate_hidden)
        gate = tf.expand_dims(gate_logits, axis=1)
        weighted = all_experts * gate
        return tf.reduce_sum(weighted, axis=2)

    def _compute_shared_gate_output(self, level, task_expert_outs, shared_outs, shared_gate_inputs, training):
        concat_for_shared = []
        for task_index in range(self.task_nums):
            concat_for_shared.extend(task_expert_outs[task_index])
        concat_for_shared.extend(shared_outs)
        all_for_shared = tf.concat(concat_for_shared, axis=2)

        shared_hidden = self.shared_gate_nets_layers[level](shared_gate_inputs, training=training)
        shared_logits = self.shared_gate_ctrls_layers[level](shared_hidden)
        shared_gate = tf.expand_dims(shared_logits, axis=1)
        shared_weighted = all_for_shared * shared_gate
        return tf.reduce_sum(shared_weighted, axis=2)

    def _update_inputs_for_next_level(self, level, next_task_experts_inputs, next_shared_experts_inputs,
                                      shared_expert_inputs, task_gate_inputs, shared_gate_inputs):
        if level < self.num_levels - 1:
            task_expert_inputs = next_task_experts_inputs
            task_gate_inputs = next_task_experts_inputs
            shared_expert_inputs = [next_shared_experts_inputs for _ in range(self.shared_experts[level + 1])]
            shared_gate_inputs = next_shared_experts_inputs
        else:
            task_expert_inputs = next_task_experts_inputs
            shared_expert_inputs = shared_expert_inputs
            shared_gate_inputs = shared_gate_inputs
        return task_expert_inputs, shared_expert_inputs, task_gate_inputs, shared_gate_inputs

    def get_config(self):
        base = super(PLE, self).get_config()
        this_config = {
            'expert_hidden_units': self.ple_expert_units,
            'expert_dropout': self.ple_expert_dropout,
            'expert_deep_l2_reg_list': self.ple_expert_l2,
            'expert_activation': self.ple_expert_activation,

            'gate_hidden_units': self.ple_gate_hidden,
            'gate_dropout': self.ple_gate_dropout,
            'gate_deep_l2_reg_list': self.ple_gate_l2,
            'gate_activation': self.ple_gate_activation,

            'expert_use_bn': self.ple_expert_use_bn,
            'gate_use_bn': self.ple_gate_use_bn,

            'num_levels': self.num_levels,
            'experts_per_task': self.experts_per_task,
            'shared_experts': self.shared_experts,
            'task_nums': self.task_nums,
            'name': self.name,
        }
        base.update(this_config)
        return base
