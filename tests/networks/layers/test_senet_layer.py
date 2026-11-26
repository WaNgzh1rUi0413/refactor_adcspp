import tensorflow as tf

from networks.layers.senet_layer import SENETLayer


def test_senet_layer_output_shapes():
    """
    测试SENETLayer在不同类型（fields和elements）下的输出形状是否符合预期
    """
    senet_fields = SENETLayer(senet_type='fields', reduction_ratio=3)
    senet_elements = SENETLayer(senet_type='elements', reduction_ratio=3)

    # 准备输入数据：3个特征，每个形状为(2, 1, 8)
    feature_num = 3
    batch_size = 2
    emb_size = 8
    input_shapes = [(batch_size, 1, emb_size)] * feature_num
    inputs = [tf.random.normal(shape) for shape in input_shapes]

    output_fields = senet_fields(inputs)
    assert output_fields.shape == (batch_size, feature_num * emb_size), \
        f"senet_fields输出形状错误，实际: {output_fields.shape}, 预期: {(batch_size, feature_num * emb_size)}"

    output_elements = senet_elements(inputs)
    assert output_elements.shape == (batch_size, feature_num * emb_size), \
        f"senet_elements输出形状错误，实际: {output_elements.shape}, 预期: {(batch_size, feature_num * emb_size)}"
