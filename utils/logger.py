import functools
import logging

import pandas as pd

from utils import global_variables as gv


def set_logger(level: str = 'INFO'):
    """
    设置日志基本配置
    :param level: str 输出日志最小级别，默认为INFO
    """
    # 获取root logger
    logger = logging.getLogger()
    logger.setLevel(level)

    # 如果在此函数执行前已经有logging输出，需要清除已有的handler，否则会有重复日志
    if logger.handlers:
        logger.handlers.clear()

    # create console handler and set level to debug
    ch = logging.StreamHandler()
    ch.setLevel(level)

    # create formatter
    formatter = logging.Formatter('%(asctime)s  | %(filename)s-%(lineno)d | %(levelname)s | %(message)s')

    # add formatter to ch
    ch.setFormatter(formatter)

    # add ch to logger
    logger.addHandler(ch)


def log_decorator(func):
    """
    给函数添加此装饰器后，会在函数开始和结束时打日志
    :param func: callable，函数名
    :return: 被修饰函数的返回值
    """

    @functools.wraps(func)  # 保留原函数的名称和文档字符串
    def wrapper(*args, **kwargs):
        if gv.IS_VERBOSE:
            desc_str = func.__name__
            # 类内方法获取类名
            if args and hasattr(args[0], '__class__'):
                class_name = args[0].__class__.__name__
                desc_str = class_name + '.' + desc_str

            logging.info("Start running: %s", desc_str)
        result = func(*args, **kwargs)  # 调用原函数
        if gv.IS_VERBOSE:
            logging.info("Finish running: %s", desc_str)
        return result

    return wrapper


def log_dataframe(description: str, dataframe: pd.DataFrame) -> None:
    """
    打印DataFrame的全部数据
    :param description: 关于打印信息的说明
    :param dataframe: DataFrame数据
    """
    # 设置pandas选项，控制输出，打印全部数据
    with pd.option_context('display.width', None,
                           'display.max_columns', None,
                           'display.max_rows', None,
                           'display.max_colwidth', 100,
                           'display.float_format', '{:,.6f}'.format):
        logging.info("%s:\n %s\n", description, dataframe)
