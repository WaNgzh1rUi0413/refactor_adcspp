import numpy as np
import pytest
import tensorflow as tf

from networks.layers.feature_layers.seq_pooling_layer import SeqPoolingLayer


@pytest.mark.parametrize("pooling_type", ["mean", "max", "sum", "first", "last"])
def test_pooling_types(pooling_type):
    """
    测试基本池化类型的功能和输出形状
    :param pooling_type: 池化类型，可选值为"mean", "max", "sum", "first", "last"
    """
    layer = SeqPoolingLayer(pooling_type=pooling_type)
    inputs = tf.keras.Input(shape=(10, 64))
    outputs = layer(inputs)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    test_input = tf.random.normal((2, 10, 64))
    test_output = model.predict(test_input)

    if pooling_type == "mean":
        expected_output = tf.reduce_mean(test_input, axis=1, keepdims=True).numpy()
    elif pooling_type == "max":
        expected_output = tf.reduce_max(test_input, axis=1, keepdims=True).numpy()
    elif pooling_type == "sum":
        expected_output = tf.reduce_sum(test_input, axis=1, keepdims=True).numpy()
    elif pooling_type == "first":
        expected_output = test_input[:, 0:1, :].numpy()
    elif pooling_type == "last":
        expected_output = test_input[:, -1:, :].numpy()

    assert test_output.shape == (2, 1, 64)
    assert np.allclose(test_output, expected_output, atol=1e-6)


def test_weighted_pooling():
    """
    测试加权池化功能和输出形状
    """
    weights = [0.1, 0.2, 0.3, 0.4]
    layer = SeqPoolingLayer(pooling_type="weighted", pooling_weights=weights)
    inputs = tf.keras.Input(shape=(4, 32))
    outputs = layer(inputs)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    test_input = tf.random.normal((2, 4, 32))
    test_output = model.predict(test_input)

    weights_tensor = tf.constant(weights, dtype=tf.float32)
    weights_tensor = tf.reshape(weights_tensor, [1, -1, 1])
    weighted = test_input * weights_tensor
    expected_output = tf.reduce_sum(weighted, axis=1, keepdims=True).numpy()

    assert test_output.shape == (2, 1, 32)
    assert np.allclose(test_output, expected_output, atol=1e-6)
