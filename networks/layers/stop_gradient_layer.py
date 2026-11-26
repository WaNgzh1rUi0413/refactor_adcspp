import tensorflow as tf
from tensorflow.keras.layers import Layer


class StopGradientLayer(Layer):
    """
    停止梯度传播的层, 可以处理列表、字典和单个Tensor输入
    """

    def call(self, inputs):
        # 处理单个Tensor输入
        if isinstance(inputs, tf.Tensor):
            return tf.stop_gradient(inputs)

        # 处理列表输入
        elif isinstance(inputs, (list, tuple)):
            return [tf.stop_gradient(x) for x in inputs]

        # 处理字典输入
        elif isinstance(inputs, dict):
            return {key: tf.stop_gradient(value) for key, value in inputs.items()}

        # 不支持的输入类型
        else:
            raise ValueError(f"Unsupported input type: {type(inputs)}. "
                             "Please provide a Tensor, list, or dictionary.")
