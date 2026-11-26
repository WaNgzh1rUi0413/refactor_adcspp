import tensorflow as tf

from inputs.generator.generator_builder import GeneratorBuilder
from inputs.dataset_builder import DatasetBuilder
from features.feature_builder import FeatureBuilder
from utils.easydict import EasyDict
from utils.global_variables import IS_MTP


def test_dataset_builder(custom_pipeline_cfg: EasyDict):
    """
    根据配置构建一个伪数据集，构造并检查dataset是否正常构建，特征表示是否正常获取
    :param custom_model_cfg: EasyDict
    """
    if IS_MTP:
        raise ValueError("Only local version is supported.")

    # 根据配置生成数据
    generator = GeneratorBuilder.build(custom_pipeline_cfg.input, 1000)
    generator.generate()

    # 获取dataset
    reader = DatasetBuilder.build(custom_pipeline_cfg.input)
    dataset = reader.build(["train"])[0]

    # 检查点1：检查数据集是否正常
    assert isinstance(dataset, tf.data.Dataset)

    # 实例化特征处理层
    feature_process_layer = FeatureBuilder.build(custom_pipeline_cfg.model.feature)
    for features, _, _ in dataset.take(1):
        feature_embeddings = feature_process_layer(features)
        # 检查点2：检查读取到的数据是否可以被正常处理
        for _, embedding in feature_embeddings.items():
            # 检查点1：检查数据集是否正常
            assert tf.is_tensor(embedding)
