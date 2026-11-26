import os

import numpy as np
import tensorflow as tf

from models.ranking_model import RankingModel
from tasks.mcp import ModelCopy
from utils.easydict import EasyDict
from utils.global_variables import PATH_CONFIG
from utils.ut_utils import gen_random_features
from utils.io import save_json


def create_toy_model_for_mcp_test(cfg: EasyDict, save_path: str):
    """
    构造一个toy模型用于MCP测试
    :param cfg: EasyDict
    :param save_path: 模型文件保存路径
    """
    model = RankingModel(cfg)
    model.build_trainable_model()
    data_size = 100
    inputs = gen_random_features(cfg.feature.num_sparse, num_samples=data_size)
    labels = np.random.random([data_size]) > 0.5
    labels = labels.astype('int')
    dataset = tf.data.Dataset.from_tensor_slices((inputs, labels, {})).batch(10)
    model.fit(x=dataset, epochs=1)
    model.save(save_path, include_optimizer=False)


def create_test_feature_set(cfg, save_path):
    """
    构造一个toy特征集用于验证特征集检查能力
    :param cfg: dict
    :param save_path: str
    """
    feature_set = []
    for i in range(cfg.feature.num_sparse):
        feature_set.append({'name': 'sparse_%d' % i})
    feature_set = {'features': feature_set}
    save_json(save_path, feature_set)


def test_mcp_with_onnx(custom_model_cfg: EasyDict):
    """
    测试ModelCopy任务是否正常
    :param custom_model_cfg: conftest中定义的模型配置
    """
    import onnx

    create_toy_model_for_mcp_test(custom_model_cfg, PATH_CONFIG.model_export_path)
    assert os.path.exists(PATH_CONFIG.model_export_path)

    onnx_path = PATH_CONFIG.model_export_path + '.onnx'
    if os.path.exists(onnx_path):
        os.remove(onnx_path)

    create_test_feature_set(custom_model_cfg, PATH_CONFIG.feature_set_path)
    assert os.path.exists(PATH_CONFIG.feature_set_path)

    assert not os.path.exists(onnx_path)

    mcp_task = ModelCopy(EasyDict({
        "type": "ModelCopy",
        "save_onnx": True,
        "remove_dummpy_opset": True,
        "check_feature_set": False
    }))
    mcp_task.run()

    # 检查点1：onnx文件存在
    assert os.path.exists(onnx_path)

    # 检查点2：proto只有一个opset
    onnx_model = onnx.load(onnx_path)
    assert len(onnx_model.opset_import) == 1
