import logging

from .abstract_task import AbstractTask


class Clean(AbstractTask):
    step = 'clean'

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg

    def run(self) -> None:
        """
        实现任务执行全流程。当前为保持兼容性，clean的实际执行仍然放在shell脚本中
        """
        logging.info('Clean success')
