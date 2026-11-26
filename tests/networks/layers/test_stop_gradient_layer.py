import pytest
import tensorflow as tf

from networks.layers.stop_gradient_layer import StopGradientLayer


@pytest.mark.parametrize("input_type", [tf.Tensor, list, tuple, dict])
def test_stop_gradient_valid_inputs(input_type):
    """
    测试StopGradientLayer对合法输入类型（Tensor、列表、元组、字典）的处理
    验证输出值与输入一致且梯度停止传播
    :param input_type: 输入数据类型，支持tf.Tensor、list、tuple、dict
    """
    layer = StopGradientLayer()

    if input_type is tf.Tensor:
        var_input = tf.Variable(tf.random.normal((2, 3)))
        inputs = tf.convert_to_tensor(var_input)
    elif input_type in (list, tuple):
        var1 = tf.Variable(tf.random.normal((2, 3)))
        var2 = tf.Variable(tf.random.normal((2, 4)))
        inputs = input_type([tf.convert_to_tensor(var1), tf.convert_to_tensor(var2)])
    elif input_type is dict:
        var_a = tf.Variable(tf.random.normal((2, 3)))
        var_b = tf.Variable(tf.random.normal((2, 5)))
        inputs = {"a": tf.convert_to_tensor(var_a), "b": tf.convert_to_tensor(var_b)}

    outputs = layer(inputs)

    # 验证输出值与输入一致
    if isinstance(inputs, (list, tuple)):
        assert isinstance(outputs, list)
        assert len(outputs) == len(inputs)
        for out, inp in zip(outputs, inputs):
            assert tf.reduce_all(tf.equal(out, inp)).numpy()
    elif isinstance(inputs, dict):
        assert isinstance(outputs, dict)
        assert set(outputs.keys()) == set(inputs.keys())
        for key in inputs:
            assert tf.reduce_all(tf.equal(outputs[key], inputs[key])).numpy()
    else:  # Tensor
        assert tf.reduce_all(tf.equal(outputs, inputs)).numpy()

    # 验证梯度是否停止传播
    with tf.GradientTape() as tape:
        tape.watch(inputs) if isinstance(inputs, tf.Tensor) else tape.watch(
            list(inputs.values()) if isinstance(inputs, dict) else inputs)
        results = layer(inputs)
    if isinstance(inputs, tf.Tensor):
        grad = tape.gradient(results, inputs)
        assert grad is None
    elif isinstance(inputs, (list, tuple)):
        grads = tape.gradient(results, inputs)
        assert all(g is None for g in grads)
    elif isinstance(inputs, dict):
        grads = tape.gradient(results, list(inputs.values()))
        assert all(g is None for g in grads)
