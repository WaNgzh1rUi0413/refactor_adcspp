# test_dynamic_lambda.py
import pytest
import tensorflow as tf
import json
from networks.layers.lambda_layer import DynamicLambda


@pytest.mark.parametrize("expr_str, expected_output", [
    # 基本表达式测试
    ("x + 1", [[2.0, 3.0], [4.0, 5.0]]),
    ("tf.square(x)", [[1.0, 4.0], [9.0, 16.0]]),
    ("x[:, 0] * x[:, 1]", [2.0, 12.0]),
])
def test_basic_functionality(expr_str, expected_output):
    """测试基本表达式功能"""
    layer = DynamicLambda(expr_str)
    inputs = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    output = layer(inputs)
    tf.debugging.assert_near(output, tf.constant(expected_output))


def test_basic_functionality():
    """测试基本表达式功能"""
    layer = DynamicLambda('tf.reverse(x, axis=[1,])')
    inputs = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    expected_output = tf.constant([[2.0, 1.0], [4.0, 3.0]])
    output = layer(inputs)
    tf.debugging.assert_near(output, tf.constant(expected_output))


def test_dependency_parsing():
    """测试依赖项解析和使用"""
    expr_str = "custom_relu(x)|{\"custom_relu\": \"lambda x: tf.maximum(0.2*x, x)\"}"
    layer = DynamicLambda(expr_str)
    inputs = tf.constant([[-1.0, 2.0], [-3.0, 4.0]])
    output = layer(inputs)
    expected = tf.constant([[-0.2, 2.0], [-0.6, 4.0]])
    tf.debugging.assert_near(output, expected)


def test_multi_dependencies():
    """测试多个依赖项"""
    expr_str = "scale(relu(x))|{\"relu\": \"lambda x: tf.maximum(0, x)\", \"scale\": \"lambda x: x * 2\"}"
    layer = DynamicLambda(expr_str)
    inputs = tf.constant([[-1.0, 2.0], [-3.0, 4.0]])
    output = layer(inputs)
    expected = tf.constant([[0.0, 4.0], [0.0, 8.0]])
    tf.debugging.assert_near(output, expected)


def test_config_serialization():
    """测试配置序列化和反序列化"""
    expr_str = "x * 2|{\"custom_op\": \"lambda x: x ** 2\"}"
    layer = DynamicLambda(expr_str)
    
    # 序列化配置
    config = layer.get_config()
    # 反序列化
    new_layer = DynamicLambda.from_config(config)
    
    # 验证配置一致性
    assert config["expr"] == expr_str
    # 验证功能一致性
    inputs = tf.constant([1.0, 2.0, 3.0])
    tf.debugging.assert_near(layer(inputs), new_layer(inputs))


def test_backward_compatibility():
    """测试向后兼容性（无依赖项的原始格式）"""
    layer = DynamicLambda("tf.nn.relu(x)")
    inputs = tf.constant([-1.0, 2.0, -3.0])
    output = layer(inputs)
    expected = tf.nn.relu(inputs)
    tf.debugging.assert_near(output, expected)


def test_custom_dependency_with_tf():
    """测试依赖项中使用TensorFlow函数"""
    expr_str = "custom_square(x)|{\"custom_square\": \"lambda x: tf.multiply(x, x)\"}"
    layer = DynamicLambda(expr_str)
    inputs = tf.constant([1.0, -2.0, 3.0])
    output = layer(inputs)
    expected = tf.square(inputs)
    tf.debugging.assert_near(output, expected)
