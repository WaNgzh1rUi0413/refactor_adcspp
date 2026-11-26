import tensorflow as tf
from tensorflow.keras.layers import Layer


class CustomDifferenceLayer(Layer):
    def __init__(self, epsilon=1e-8, decay_rate=0.1, smooth_type='log', **kwargs):
        """
        初始化自定义差值处理层，设置层的核心参数。
        :param epsilon: 微小值，用于防止对数运算中出现零或负值，默认值为1e-8
        :param decay_rate: 指数衰减模式下的衰减率参数，默认值为0.1
        :param smooth_type: 平滑处理类型，可选值为'log'（对数处理）或'exp'（指数衰减），默认值为'log'
        :param **kwargs: 父类Layer的其他关键字参数
        :raises ValueError: 当smooth_type不是'log'或'exp'时抛出异常
        """
        super(CustomDifferenceLayer, self).__init__(**kwargs)
        self.epsilon = epsilon
        self.decay_rate = decay_rate
        self.smooth_type = smooth_type

    def call(self, inputs):
        """
        接收两个tensor，计算tensor2与tensor1的差值，对结果取非负部分后进行对数或指数衰减处理。
        :param inputs: 包含两个tensor的列表，第一个tensor形状为(None, 30)，第二个tensor形状为(None, 1)
        :return: 处理后的tensor，形状与输入的第一个tensor保持一致（None, 30）
        """
        # 确保输入是两个tensor
        tensor1, tensor2 = inputs

        difference = tensor2 - tensor1
        max_result = tf.maximum(difference, 0.0)
        if self.smooth_type == 'log':
            safe_values = max_result + self.epsilon
            output = tf.math.log(safe_values)
        elif self.smooth_type == 'exp':
            output = tf.math.exp(-self.decay_rate * max_result)
        else:
            raise ValueError(
                "Invalid smooth type %s" % self.smooth_type
            )

        return output

    def compute_output_shape(self, input_shape):
        """
        计算输出tensor的形状。
        :param input_shape: 输入tensor的形状列表，包含两个元素，分别对应两个输入tensor的形状
        :return: 输出tensor的形状，与第一个输入tensor的形状保持一致
        """
        return input_shape[0]

    def get_config(self):
        """
        获取层的配置信息，用于模型的保存和加载。
        :return: 包含层配置参数的字典
        """
        config = super(CustomDifferenceLayer, self).get_config()
        config.update({
            'epsilon': self.epsilon,
            'decay_rate': self.decay_rate,
            'smooth_type': self.smooth_type
        })
        return config