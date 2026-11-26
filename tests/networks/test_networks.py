import tensorflow as tf

from features.toy_feature_op import ToyFeatureOp
from networks.network_builder import NetworkBuilder
from utils.easydict import EasyDict


def test_custom_network_init(custom_model_cfg: EasyDict):
    """
    测试network构建是否正常
    :param custom_model_cfg: conftest中定义的模型配置
    """
    feature_cfg = EasyDict(custom_model_cfg.feature.copy())
    network_cfg = EasyDict(custom_model_cfg.network.copy())

    feature = ToyFeatureOp(feature_cfg)
    network = NetworkBuilder.build(network_cfg)

    inputs = {feature_name: tf.keras.Input(shape=[None, 1, ], name=feature_name) \
              for feature_name, _ in feature.features_op.items()}

    outputs = network(inputs)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    assert isinstance(model, tf.keras.Model), "模型构建失败"
    assert isinstance(outputs, dict), "网络输出应为字典类型"
    assert len(outputs) > 0, "网络输出不能为空"

    model.summary()
    network.summary()
