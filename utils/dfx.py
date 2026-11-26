import logging
import os

from utils import global_variables as gv
from utils.config import constants
from utils.config.constants import FEATURE_TYPE_SET
from utils.global_variables import PATH_CONFIG
from utils.io import read_json, save_json


def normalize_cross_feature_name(name, old_separators=None, new_separator='__'):
    """
    特征名归一化，把交叉特征分隔符改为统一的分隔符
    :param name: str, 输入特征名
    :param old_separators: list, 需要替换的分隔符集合，可以配置包含多个分隔符
    :param new_separator: str, 目标分隔符
    :return: str, 归一化之后的特征名
    """
    if old_separators is None:
        old_separators = constants.CROSS_FEATURE_SEPARATORS

    for sep in old_separators:
        name = name.replace(sep, new_separator)
    return name


def get_input_features_from_config():
    """
    从训练配置中获取输入的特征列表
    :return: 配置的模型输入特征列表
    """
    input_features = []
    input_column_conf = gv.TOTAL_CONFIG.get("input", {}).get("input_column", {})
    for feature_type in FEATURE_TYPE_SET:
        feature_list = input_column_conf.get(feature_type, [])
        if not feature_list:
            continue

        for feature in feature_list:
            if isinstance(feature, dict):
                feature_name = feature.get("name", "")
            elif isinstance(feature, str):
                feature_name = feature
            else:
                raise TypeError(f"Unsupported feature config type: {type(feature)} in {feature_type}.")

            feature_name = normalize_cross_feature_name(feature_name, new_separator=constants.ACTUAL_CROSS_SEP)
            if not feature_name:
                continue

            input_features.append(feature_name)

    logging.info('Model input features count: %s and feature names: %s.', len(input_features), sorted(input_features))

    return input_features


def get_model_input_features(model):
    """
    获取模型输入特征名列表
    :param model: tf.keras.Model实例
    :return: 模型输入特征名列表
    """
    infer = model.signatures['serving_default']
    # 下标索引1是Tensorflow SavedModel获取输入的固定方式
    model_input_nodes = [v.name for v in infer.structured_input_signature[1].values()]
    logging.info('Model input nodes count: %s and node names: %s.', len(model_input_nodes), sorted(model_input_nodes))

    input_features = get_input_features_from_config()

    diff_features = sorted(set(input_features).difference(set(model_input_nodes)))
    if diff_features:
        logging.warning("The %s features are in 'input_column' but they are not in model input nodes.", diff_features)

    diff_features = sorted(set(model_input_nodes).difference(set(input_features)))
    if diff_features:
        logging.warning("The %s features are in model input nodes but they are not in 'input_column'.", diff_features)

    return input_features


def check_model_feature_set(input_features):
    """
    检查模型特征集与模型输入节点是否匹配。如果有未被模型使用的特征，将对应特征的is_train_feature属性设置为False。
    :param input_features: 模型输入特征
    :return: None
    """
    logging.info('Start to check model feature set.')

    feature_set_path = PATH_CONFIG.feature_set_path
    if not feature_set_path or not os.path.exists(feature_set_path):
        logging.warning('The model feature set(%s) is not found. Skip checking!', feature_set_path)
        return

    feature_set = read_json(feature_set_path)
    dummy_features, is_train_features, not_train_features = [], [], []
    for feat_conf in feature_set.get("features"):
        feat_name = feat_conf.get('name', '')
        if not feat_name:
            continue

        feat_name = normalize_cross_feature_name(feat_name, new_separator=constants.ACTUAL_CROSS_SEP)

        if feat_name not in input_features:
            dummy_features.append(feat_conf.get('name'))  # 在特征集中但模型未使用，记录原始特征名
            feat_conf['is_train_feature'] = False  # 特征的is_train_feature属性设置为False
            continue

        if feat_conf.get('is_train_feature', True):
            is_train_features.append(feat_name)  # 模型使用，特征配置中标记为参与训练
        else:
            not_train_features.append(feat_conf.get('name'))  # 模型使用，但是特征配置中标记为不参与训练

    if not_train_features:
        raise ValueError(f"The {not_train_features} features are used by model but the 'is_train_feature' is False.")

    diff_features = sorted(set(input_features).difference(set(is_train_features)))
    if diff_features:
        raise ValueError(f"The {diff_features} features are used by model but they are not found in model feature set.")

    if dummy_features:
        save_json(feature_set_path, feature_set)
        logging.warning("The %s features in model feature set are not used by model.", dummy_features)

    logging.info('Check model feature set passed.')


def check_assemble_feature_set(input_features):
    """
    校验宽表特征集，模型输入特征及其主键应该是宽表特征集的子集
    :param input_features: 模型输入特征
    :return: None
    """
    logging.info('Start to check assemble feature set.')

    feature_set_path = PATH_CONFIG.assemble_feature_set_path
    if not feature_set_path or not os.path.exists(feature_set_path):
        logging.warning('The assemble feature set(%s) is not found. Skip checking!', feature_set_path)
        return

    feature_set = read_json(feature_set_path)
    assemble_features = []
    for feat_conf in feature_set.get("features"):
        feat_name = feat_conf.get('name', '')
        if not feat_name:
            continue

        assemble_features.append(feat_name)

    # 处理模型输入的交叉特征
    all_input_features = []
    for feat_name in input_features:
        if not feat_name:
            continue

        if constants.ACTUAL_CROSS_SEP in feat_name:
            all_input_features.extend(feat_name.split(constants.ACTUAL_CROSS_SEP))
        else:
            all_input_features.append(feat_name)

    # 校验模型输入特征是否是宽表特征集的子集
    diff_features = sorted(set(all_input_features).difference(set(assemble_features)))
    if diff_features:
        raise ValueError(f"The {diff_features} features are used by model but they are not found in wide feature set.")

    logging.info('Check assemble feature set passed.')


def check_feature_set(model):
    """
    校验特征集配置，如果模型输入特征不在特征集中，则抛出异常
    :param model: tf.keras.Model实例
    """
    input_features = get_model_input_features(model)

    check_model_feature_set(input_features)

    check_assemble_feature_set(input_features)
