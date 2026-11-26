from unittest.mock import patch

import numpy as np
import pytest
import tensorflow as tf

from networks.layers.output_mask import MaskCalculator


def mock_get_specified_feature_map_dict(feature_name):
    """模拟utils.io中的函数特征映射函数"""
    if feature_name == 'user_age':
        return {'young': 1, 'middle': 2, 'old': 3}
    elif feature_name == 'user_gender':
        return {'male': 1, 'female': 2}
    return {}


@patch('networks.layers.output_mask.get_specified_feature_map_dict', side_effect=mock_get_specified_feature_map_dict)
def test_mask_calculator_initialization(mock_feature_map):
    """
    测试MaskCalculator的初始化逻辑
    :param mock_feature_map: 模拟的特征映射函数
    """
    mask_dict = {'user_age': [['young', 'middle'], ['old']], 'user_gender': [['male'], ['female']]}

    # 测试featuremap映射方式
    mask_calc = MaskCalculator(mask_dict, map_method='featuremap')
    assert mask_calc.task_num == 2
    assert len(mask_calc.group_constants) == 2
    assert np.allclose(mask_calc.group_constants['user_age'][0], np.array([1, 2]), atol=1e-6)
    assert np.allclose(mask_calc.group_constants['user_age'][1], np.array([3]), atol=1e-6)

    # 测试none映射方式
    mask_calc_none = MaskCalculator({'f1': [[1, 2], [3]]}, map_method='none')
    assert np.allclose(mask_calc_none.group_constants['f1'][0], np.array([1, 2]), atol=1e-6)


@patch('networks.layers.output_mask.get_specified_feature_map_dict', side_effect=mock_get_specified_feature_map_dict)
def test_mask_calculator_call(mock_feature_map):
    """
    测试MaskCalculator的前向计算逻辑
    :param mock_feature_map: 模拟的特征映射函数
    """
    mask_dict = {
        'user_age': [['young', 'middle'], ['old']],
        'user_gender': [['male'], ['female']]
    }
    mask_calc = MaskCalculator(mask_dict, map_method='featuremap')

    inputs = {
        'user_age': tf.constant([[1], [2], [3]], dtype=tf.int64),  # young, middle, old
        'user_gender': tf.constant([[1], [2], [2]], dtype=tf.int64)  # male, female, female
    }

    masks = mask_calc(inputs)
    # 验证输出形状
    assert len(masks) == 2
    assert masks[0].shape == (3, 1)
    assert masks[1].shape == (3, 1)
    # age在[1,2]或gender=1, age=3或gender=2
    assert np.allclose(masks[0], np.array([[1.], [1.], [0.]]), atol=1e-6)
    assert np.allclose(masks[1], np.array([[0.], [1.], [1.]]), atol=1e-6)


def test_mask_calculator_call_none():
    """
    测试 map_method='none' 的前向计算逻辑
    测试多特征组合计算掩码的逻辑
    """
    mask_dict = {
        'f1': [[1], [2]],
        'f2': [[3], [4]]
    }
    mask_calc = MaskCalculator(mask_dict, map_method='none')

    inputs = {
        'f1': tf.constant([[1], [2], [3]], dtype=tf.int64),
        'f2': tf.constant([[3], [4], [5]], dtype=tf.int64)
    }

    masks = mask_calc(inputs)

    # f1=1或f2=3, f1=2或f2=4
    assert np.allclose(masks[0], np.array([[1.], [0.], [0.]]), atol=1e-6)
    assert np.allclose(masks[1], np.array([[0.], [1.], [0.]]), atol=1e-6)


def test_mask_calculator_invalid_params():
    """
    测试MaskCalculator的参数校验
    """
    # 测试任务数量不一致的情况
    with pytest.raises(ValueError):
        MaskCalculator({'f1': [[1], [2]], 'f2': [[3]]}, map_method='none')
