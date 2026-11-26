import tensorflow as tf

from networks.layers.mlp import MLP
from networks.layers.mlp import MultiMLPTower


def test_mlp_input_types():
    """
    测试MLP对不同输入类型的处理能力
    """
    mlp = MLP(hidden_units=[16])
    mlp.build([(None, 32)])

    test_cases = [
        ("tensor", tf.random.normal((2, 32))),
        ("list", [tf.random.normal((2, 16)), tf.random.normal((2, 16))]),
        ("dict", {"a": tf.random.normal((2, 10)), "b": tf.random.normal((2, 22))}),
    ]

    for name, inputs in test_cases:
        output = mlp(inputs)
        assert output.shape == (2, 16), f"Failed for {name} input"


def test_mlp_forward_pass():
    """
    测试MLP的前向传播计算
    """
    mlp = MLP(
        hidden_units=[10, 5],
        activation=["relu", "linear"],
        dropout_rate=0.5,
        use_bn=True
    )
    mlp.build((None, 20))

    inputs = tf.random.normal((2, 20))
    output = mlp(inputs, training=False)

    assert output.shape == (2, 5)

    # 验证输出是否一致
    first_layer_output = mlp.dropout_layers[0](
        mlp.activation_fns[0](mlp.bn_layers[0](mlp.dense_layers[0](inputs, training=False), training=False)),
        training=False)
    secound_layer_output = mlp.dropout_layers[1](mlp.activation_fns[1](
        mlp.bn_layers[1](mlp.dense_layers[1](first_layer_output, training=False), training=False)), training=False)
    assert tf.reduce_all(tf.equal(output, secound_layer_output)).numpy(), "Output consistency check failed"
    assert tf.reduce_all(first_layer_output >= 0).numpy(), "ReLU activation check failed"


def test_multi_mlp_tower_forward_pass():
    """
    测试MultiMLPTower的前向传播计算
    """
    tower = MultiMLPTower(
        num_towers=2,
        hidden_units=[16, 8],
        activation="relu",
        output_activation="linear",
    )

    inputs = [
        tf.random.normal((2, 32)),
        tf.random.normal((2, 32)),
    ]

    outputs = tower(inputs, training=False)

    assert isinstance(outputs, list)
    assert len(outputs) == 2
    assert all(output.shape == (2, 8) for output in outputs)
