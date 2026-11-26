from typing import Union


def weird_division(x: Union[int, float], y: Union[int, float]) -> Union[int, float]:
    """
    安全地执行除法。请注意，只支持除数为python内置数据类型的情形，除数不能为tensor或numpy array
    :param x: Union[int, float]
    :param y: Union[int, float]
    :return: Union[int, float]
    """
    try:
        return x / y
    except ZeroDivisionError:
        return 0
