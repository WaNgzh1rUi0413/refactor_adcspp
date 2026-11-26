import os
import shutil
from typing import Dict

import numpy as np

from .config import constants
from . import global_variables as gv


def gen_random_features(num_sparse: int, num_samples=None, max_index=None, squeeze=False) -> Dict[str, np.ndarray]:
    """
    产生随机特征值作为测试数据
    :param: num_sparse, int, 稀疏特征个数
    :param: num_samples, int, 数据的行数。默认值为UT_RAND_DATA_BATCH_SIZE
    :param: squeeze: 是否squeeze
    :return: Dict[str, np.ndarray].
    """
    if not num_samples:
        num_samples = gv.UT_RAND_DATA_BATCH_SIZE
    if not max_index:
        max_index = gv.UT_FEATURE_MAX_INDEX

    if squeeze:
        shape = (num_samples,)
    else:
        shape = (num_samples, 1)

    test_data = {
        f'sparse_{i}': np.random.randint(
            0, max_index, shape)
        for i in range(num_sparse)
    }
    return test_data


def clear_synth_data():
    """
    删除默认随机生成数据保存路径下的数据文件
    """
    synth_data_dir = os.path.join(constants.LOCAL_OUTPUT_DIR, 'data')
    if os.path.exists(synth_data_dir):
        shutil.rmtree(synth_data_dir)


def clear_checkpoint():
    """
    删除默认checkpoint路径下的权重文件
    """
    path = gv.PATH_CONFIG.checkpoint_path
    if os.path.exists(path):
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def gen_random_feature_labels(num_sparse: int = 2, label_as_dict: bool = False, data_size=1000, label_pos_ratio=0.5):
    """
    构建一个随机的tf.data.Dataset实例，包含特征、标签和extra input
    :param num_sparse: int, 随机数据集中稀疏特征的数量
    :param label_as_dict: bool, 是否将dict构造为一个字典
    :param data_size: int, 数据行数
    :param label_pos_ratio: float, 正样本比例
    """
    inputs = gen_random_features(num_sparse, num_samples=data_size)
    labels = np.random.random([data_size]) > label_pos_ratio
    labels = labels.astype('float32')
    return inputs, labels