import datetime
import time
from typing import Any


def get_current_time() -> datetime.datetime:
    """
    获取当前时间
    """
    local_timezone = datetime.datetime.utcnow().astimezone().tzinfo
    return datetime.datetime.now(tz=local_timezone)


def get_date_now() -> str:
    """
    获取当前日期
    """
    return get_current_time().strftime("%Y%m%d%H%M%S")


class Timer(object):
    """
    用于计时的上下文管理器。可以通过如下方式测定代码块的执行时间
    with Timer() as t:
       # your code
       ...
    print(t.interval)
    """

    def __init__(self):
        self.start = None
        self.end = None
        self.interval = None

    def __enter__(self):
        """
        记录开始时间
        :return: Timer实例
        """
        self.start = time.time()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any):
        """
        统计结束时间
        :param exc_type: 异常的类型。如果在 with 代码块中没有发生异常，这个参数的值为 None。如果有异常发生，它会是异常的类型，如 ValueError、OSError 等。
        :param exc_val: 异常的实例对象。当发生异常时，这个参数包含了异常的详细信息。如果没有异常，它也是 None。
        :param exc_tb: traceback 对象，它包含了异常的调用堆栈信息。如果在 with 块中没有异常发生，这个参数同样是 None。
        :return: None
        """
        self.end = time.time()  # 记录结束时间
        self.interval = self.end - self.start  # 计算执行时间


def convert_time(seconds: float) -> str:
    """
    将秒数转化为x天 y小时 z分钟 w秒的字符串形式
    :param seconds: float, 待转换的秒数
    :return: str，转化后的字符串
    """
    days = seconds // (24 * 3600)
    seconds %= 24 * 3600
    hours = seconds // 3600
    seconds %= 3600
    minutes = seconds // 60
    seconds %= 60

    result = []
    if days > 0:
        result.append(f"{days}d")
    if hours > 0:
        result.append(f"{hours}h")
    if minutes > 0:
        result.append(f"{minutes}m")
    if seconds > 0 or not result:  # 如果还有剩余秒数或者前面没有单位，也要加上秒数
        result.append(f"{seconds:.2f}s")

    return " ".join(result)
