import copy
import numpy as np
import tensorflow as tf

from models.ranking_model import RankingModel
from utils.ut_utils import gen_random_features, gen_random_feature_labels
from utils.easydict import EasyDict


def test_toy_model_init(toy_model_cfg: EasyDict):
    """
    测试模型实例化是否正常
    """
    model = RankingModel(toy_model_cfg)
    assert model.feature_op
    assert model.network_op
    assert model.is_predictable


def test_toy_model_predict(toy_model_cfg: EasyDict):
    """
    测试模型predict是否正常
    """
    test_params = toy_model_cfg
    model = RankingModel(test_params)
    assert model.feature_op
    assert model.network_op
    assert model.is_predictable

    # 不影响测试效果的超参，不必纠结具体取值
    data_size = 10
    x = gen_random_features(
        num_sparse=test_params.feature.num_sparse, num_samples=data_size)

    output = model(x, training=False)
    pred = output.get('pred')
    assert pred is not None
    assert pred.shape[0] == data_size


def check_model_train(model, num_sparse, label_as_dict=False, 
                      data_size=100, batch_size=32, epochs=10):
    """
    检查模型训练是否正常
    检查点1：fit方法返回的history有loss
    检查点2：loss有下降
    :param model: keras.Model, 已编译的keras模型
    :param num_sparse: int, 特征个数
    :param label_as_dict: bool, label是否转成字典
    :param data_size: int, 数据大小
    :param batch_size: int, 批大小
    :param epochs: int, epoch数
    """
    # 生成toy data
    features, labels = gen_random_feature_labels(num_sparse, label_as_dict, data_size)
    weights = {}
    dataset = tf.data.Dataset.from_tensor_slices((features, labels, weights))
    dataset = dataset.batch(batch_size)

    res = model.fit(x=dataset, epochs=epochs, verbose=2)
    history = res.history

    # 检查训练结果
    assert 'loss' in history
    # 检查loss是否下降
    assert history['loss'][-1] < history['loss'][0]


def test_toy_model_train(toy_model_cfg: EasyDict):
    """
    检查toy模型训练是否正常
    """
    toy_model_cfg = copy.deepcopy(toy_model_cfg)
    model = RankingModel(toy_model_cfg)
    model.build_trainable_model()

    # 检查点1：模型训练准备
    assert model.is_trainable

    # 检查点2：模型训练进程
    check_model_train(model, toy_model_cfg.feature.num_sparse, label_as_dict=True)


def test_custom_model_train(custom_model_cfg: EasyDict):
    """
    检查基于配置项定义的模型训练是否正常
    """
    model = RankingModel(custom_model_cfg)
    model.build_trainable_model()

    # 检查点1：模型训练准备
    assert model.is_trainable

    # 检查点2：模型训练进程
    check_model_train(model, custom_model_cfg.feature.num_sparse, label_as_dict=True)
