from abc import ABC, abstractmethod


class AbstractTask(ABC):
    """
    任务的抽象基类。每个类应该有一个step属性，step是构成算法链路的一个环节。
    一种step可能有多种任务类的实现
    例如train/test/mcp，yaml配置文件中中该任务的配置项都应该放与step同名的字段下
    """
    step = None

    @abstractmethod
    def run(self) -> None:
        """
        定义任务的执行过程
        """
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        """魔法方法，让Task实例可以当作函数使用，执行run方法"""
        self.run(*args, **kwargs)
