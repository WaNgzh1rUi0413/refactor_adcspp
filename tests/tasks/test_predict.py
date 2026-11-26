import numpy as np
import tensorflow as tf
import pytest

from tasks.predict import convert_and_compress_tensors, merge_outputs, Predict


def test_init_evaluators_list():
    """测试初始化评估器列表的情况"""
    cfg = {'evaluator': [{'type': 'auc'}, {'type': 'accuracy'}]}
    predict = Predict(cfg=cfg)
    assert len(predict.evaluators) == 2
    assert predict.metrics is None
    assert not predict.use_keras_eval


def test_init_evaluators_dict():
    """测试初始化评估器字典的情况"""
    cfg = {'evaluator': {'type': 'auc', 'use_keras_eval': True, 'metric': ['accuracy']}}
    predict = Predict(cfg=cfg)
    assert len(predict.evaluators) == 1
    assert predict.metrics == ['accuracy']
    assert predict.use_keras_eval


def test_init_evaluators_dict_no_keras():
    """测试初始化评估器字典，但不使用keras的情况"""
    cfg = {'evaluator': {'type': 'auc', 'use_keras_eval': False, 'metric': ['accuracy']}}
    predict = Predict(cfg=cfg)
    assert len(predict.evaluators) == 1
    assert predict.metrics is None
    assert not predict.use_keras_eval


def test_init_evaluators_list_with_keras():
    """测试初始化评估器列表，但使用keras的情况，应抛出异常"""
    cfg = {'evaluator': [{'type': 'auc', 'use_keras_eval': True}, {'type': 'accuracy'}]}
    with pytest.raises(NotImplementedError):
        predict = Predict(cfg=cfg)


def test_convert_and_compress_tensors():
    """
    测试convert_and_compress_tensors函数
    """
    # 测试用例1：测试正常情况，即输入的字典中所有张量的形状都符合预期
    tensor_list = [tf.constant([[1.], [2.]]), tf.constant([[3.], [4.]])]
    dictionary = {'tensor': tensor_list}
    convert_and_compress_tensors(dictionary)
    assert np.array_equal(dictionary['tensor'], np.array([1., 2., 3., 4.]))  # 断言处理后的张量是否符合预期

    # 测试用例2：测试当force_shape为True且输入的字典中存在形状不符合预期的张量时，是否会抛出ValueError错误
    tensor_list = [tf.constant([[1., 2.]]), tf.constant([[3., 4.]])]
    dictionary = {'tensor': tensor_list}
    with pytest.raises(ValueError):  # 预期会抛出ValueError错误
        convert_and_compress_tensors(dictionary, force_shape=True)

    # 测试用例3：测试当force_shape为False且输入的字典中存在形状不符合预期的张量时，是否不会抛出ValueError错误
    tensor_list = [tf.constant([[1., 2.]]), tf.constant([[3., 4.]])]
    dictionary = {'tensor': tensor_list}
    convert_and_compress_tensors(dictionary, force_shape=False)
    assert np.array_equal(dictionary['tensor'], np.array([[1., 2.], [3., 4.]]))  # 断言处理后的张量是否符合预期

    # 测试用例4：测试当输入的字典中存在一维张量时，是否能正确处理
    tensor_list = [tf.constant([1.]), tf.constant([2.])]
    dictionary = {'tensor': tensor_list}
    convert_and_compress_tensors(dictionary)
    assert np.array_equal(dictionary['tensor'], np.array([1., 2.]))  # 断言处理后的张量是否符合预期


def test_merge_outputs_with_dict():
    """
    测试merge_outputs函数，输入为字典的情况
    """
    result_dict = {}
    batch_data = {'label': 1, 'feature': [1, 2, 3]}
    merge_outputs(batch_data, result_dict)
    assert result_dict == {'label': [1], 'feature': [[1, 2, 3]]}


def test_merge_outputs_with_non_dict():
    """
    测试merge_outputs函数，输入为非字典的情况
    """
    result_dict = {}
    batch_data = 1
    merge_outputs(batch_data, result_dict)
    assert result_dict == {'label': [1]}


def test_merge_outputs_with_existing_key():
    """
    测试merge_outputs函数，输入的字典中存在已有的键的情况
    """
    result_dict = {'label': [1]}
    batch_data = {'label': 2}
    merge_outputs(batch_data, result_dict)
    assert result_dict == {'label': [1, 2]}


def test_merge_outputs_with_existing_non_dict_key():
    """
    测试merge_outputs函数，输入为非字典且存在已有的键的情况
    """
    result_dict = {'label': [1]}
    batch_data = 2
    merge_outputs(batch_data, result_dict)
    assert result_dict == {'label': [1, 2]}


def test_merge_outputs_with_non_default_key():
    """
    测试merge_outputs函数，输入为非字典且指定非默认键的情况
    """
    result_dict = {}
    batch_data = 1
    merge_outputs(batch_data, result_dict, 'feature')
    assert result_dict == {'feature': [1]}
