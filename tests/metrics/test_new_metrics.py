import numpy as np

from metrics.metric_funcs.pandas_metric_funcs import sauc, recall_at_k


def test_sauc():
    """
    测试 sauc 函数
    """
    # 测试完整AUC
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])

    auc_result = sauc(y_true, y_pred, max_fpr=None)
    assert auc_result > 0

    # 测试部分AUC
    partial_auc = sauc(y_true, y_pred, max_fpr=0.1)
    assert partial_auc >= 0
    assert partial_auc <= 1


def test_recall_at_k():
    """
    测试 recall_at_k 函数
    """
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.45])

    # 测试绝对k值
    recall_k5 = recall_at_k(y_true, y_pred, k=5)
    assert recall_k5 >= 0
    assert recall_k5 <= 1

    # 测试k_ratio
    recall_k_ratio_0_3 = recall_at_k(y_true, y_pred, k_ratio=0.3)
    assert recall_k_ratio_0_3 >= 0
    assert recall_k_ratio_0_3 <= 1

    # 验证k_ratio计算是否正确 (0.3 * 10 = 3)
    recall_k3 = recall_at_k(y_true, y_pred, k=3)
    assert np.isclose(recall_k_ratio_0_3, recall_k3)


def test_recall_at_k_edge_cases():
    """
    测试 recall_at_k 边界情况
    """
    # 测试无正样本的情况
    y_true_zero = np.array([0, 0, 0, 0])
    y_pred_zero = np.array([0.1, 0.2, 0.3, 0.4])
    result = recall_at_k(y_true_zero, y_pred_zero, k=2)
    assert np.isnan(result)

    # 测试k超过总样本数
    y_true = np.array([1, 0, 1])
    y_pred = np.array([0.9, 0.1, 0.8])
    result = recall_at_k(y_true, y_pred, k=10)
    assert result >= 0
    assert result <= 1


def test_recall_at_k_default_k():
    """
    测试 recall_at_k 默认 k 值
    """
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.45])

    # 不传 k 或 k_ratio，使用默认 k=10000
    result = recall_at_k(y_true, y_pred)
    assert result >= 0
    assert result <= 1
    # 由于样本只有10个，应该返回所有正样本的recall
    assert np.isclose(result, 1.0)


def test_sauc_with_tensor():
    """
    测试 sauc 函数对 TensorFlow Tensor 的支持
    """
    import tensorflow as tf

    y_true = tf.constant([0, 0, 1, 1, 0, 1])
    y_pred = tf.constant([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])

    auc_result = sauc(y_true, y_pred, max_fpr=None)
    assert auc_result > 0
    assert isinstance(auc_result, tf.Tensor)


def test_recall_at_k_with_tensor():
    """
    测试 recall_at_k 函数对 TensorFlow Tensor 的支持
    """
    import tensorflow as tf

    y_true = tf.constant([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = tf.constant([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.45])

    result = recall_at_k(y_true, y_pred, k=5)
    assert result >= 0
    assert result <= 1
    assert isinstance(result, tf.Tensor)