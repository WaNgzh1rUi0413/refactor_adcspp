import copy
import logging
from typing import Dict, Union

from utils.easydict import EasyDict
from .defaults import DEFAULTS
from ..io import read_yml


def get_cfg_from_file(path: str, merge_default=True):
    """
    从指定路径读取配置文件，可以对缺失项填充默认值
    :param path: str, 配置文件路径
    :param merge_default: bool，是否填充默认值
    :return: EasyDict, 处理后的配置字典
    """
    user_cfg = EasyDict(read_yml(path))
    if not merge_default:
        return user_cfg
    default_cfg = get_default_cfg()
    _merge_a_into_b(user_cfg, default_cfg)
    return default_cfg


def _merge_a_into_b(src: Union[EasyDict, Dict], dst: Union[EasyDict, Dict]):
    """
    将配置字典 src 合并到配置字典 dst 中
    src中的选项必须在dst中存在， src的配置值会覆盖 dst 中的相应值。
    :param src: 需要合并到目标的字典
    :param dst: 目标配置字典

    """
    if not isinstance(src, EasyDict):
        return

    for k, v in src.items():
        # src must specify keys that are in dst
        if k not in dst:
            raise KeyError('{} is not a valid config key'.format(k))

        # the types must match, too
        old_type = type(dst[k])
        if old_type is not type(v):
            raise ValueError(('Type mismatch ({} vs. {}) '
                              'for config key: {}').format(type(dst[k]),
                                                           type(v), k))

        # recursively merge dicts
        if not isinstance(v, EasyDict):
            try:
                _merge_a_into_b(src[k], dst[k])
            except:
                logging.error('Error under config key: {}'.format(k))
                raise
        else:
            dst[k] = v


def get_default_cfg():
    """
    返回对默认配置的拷贝。必须通过此接口，禁止直接修改默认值
    :return EasyDict，默认配置的拷贝
    """
    return copy.deepcopy(DEFAULTS)
