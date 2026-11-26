import tensorflow as tf

from networks.layers.feature_layers.pooling_feature_aggregator import PoolingFeatureAggregator


def test_basic_aggregation_without_crossing():
    """
    测试不使用二阶交叉项时的特征聚合功能
    """
    aggregator = PoolingFeatureAggregator(
        use_2nd_cross=False,
        input_mlp_conf={"hidden_units": [32, 64]},
        output_mlp_conf=None
    )

    aggregator.build([(None, 1, 32), (None, 1, 32)])

    inputs = [
        tf.random.normal((2, 1, 32)),
        tf.random.normal((2, 1, 32))
    ]
    output = aggregator(inputs)

    assert output.shape == (2, 1, 64)


def test_aggregation_with_crossing():
    """
    测试使用二阶交叉项时的特征聚合功能
    """
    aggregator = PoolingFeatureAggregator(
        use_2nd_cross=True,
        input_mlp_conf={"hidden_units": [32, 64]},
        output_mlp_conf={"hidden_units": [32, 32]}
    )

    aggregator.build([(None, 1, 32), (None, 1, 32)])

    inputs = [
        tf.random.normal((2, 1, 32)),
        tf.random.normal((2, 1, 32))
    ]
    output = aggregator(inputs)

    assert output.shape == (2, 1, 32)


def test_input_mlp_mapping():
    """
    测试input_mlp对不同维度输入特征的映射功能
    """
    aggregator = PoolingFeatureAggregator(
        use_2nd_cross=False,
        input_mlp_conf={"hidden_units": [32, 64]},
        output_mlp_conf=None
    )
    aggregator.build([(None, 1, 16), (None, 1, 24)])

    inputs = [
        tf.ones((2, 1, 16)),  # 全1输入
        tf.ones((2, 1, 24))  # 全1输入
    ]
    output = aggregator(inputs)

    assert output.shape == (2, 1, 64)


def test_without_input_mlp():
    """
    测试不使用input_mlp时的特征聚合（输入维度需一致）
    """
    aggregator = PoolingFeatureAggregator(
        use_2nd_cross=False,
        input_mlp_conf=None,  # 不使用input_mlp
        output_mlp_conf=None
    )

    aggregator.build([(None, 1, 48), (None, 1, 48), (None, 1, 48)])

    inputs = [
        tf.random.normal((3, 1, 48)),
        tf.random.normal((3, 1, 48)),
        tf.random.normal((3, 1, 48))
    ]
    output = aggregator(inputs)

    assert output.shape == (3, 1, 48)
