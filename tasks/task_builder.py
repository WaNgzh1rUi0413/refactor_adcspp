from utils.easydict import EasyDict
from .abstract_task import AbstractTask
from .adcsp_flow import (
    AdCSPPFlowEvaluateTask,
    AdCSPPFlowGenerateTask,
    AdCSPPFlowPredictTask,
    AdCSPPFlowTrainTask,
    AdCSPPSyntheticTrainTask,
)
from .calibrate import CalibrateExecutor
from .clean import Clean
from .esmm_counterfactual import ESMMCounterfactualTask
from .mcp import ModelCopy
from .mcr import Mcr
from .predict import Predict
from .train import Train
from .generation_train import GenerationTrain
from .generation_predict import GenerationPredict

mapping = {
    'train': Train,
    'Train': Train,
    'TrainTask': Train,
    'calibrate': CalibrateExecutor,
    'CalibrateExecutor': CalibrateExecutor,
    'predict': Predict,
    'Predict': Predict,
    'PredictTask': Predict,
    'ModelCopy': ModelCopy,
    'Clean': Clean,
    'GenerationTrain': GenerationTrain,
    'GenerationPredict': GenerationPredict,
    'adcsp_flow_predict': AdCSPPFlowPredictTask,
    'AdCSPPFlowPredictTask': AdCSPPFlowPredictTask,
    'adcsp_flow_train': AdCSPPFlowTrainTask,
    'AdCSPPFlowTrainTask': AdCSPPFlowTrainTask,
    'adcsp_flow_generate': AdCSPPFlowGenerateTask,
    'AdCSPPFlowGenerateTask': AdCSPPFlowGenerateTask,
    'adcsp_flow_evaluate': AdCSPPFlowEvaluateTask,
    'AdCSPPFlowEvaluateTask': AdCSPPFlowEvaluateTask,
    'adcsp_synthetic_train': AdCSPPSyntheticTrainTask,
    'AdCSPPSyntheticTrainTask': AdCSPPSyntheticTrainTask,
    'esmm_counterfactual': ESMMCounterfactualTask,
    'ESMMCounterfactualTask': ESMMCounterfactualTask,
}


class TaskBuilder(object):
    """
    任务工厂类
    """

    @classmethod
    def build(cls, cfg: EasyDict) -> AbstractTask:
        """
        :param cfg: type: EasyDict, 任务配置
        :return AbstractTask, 任务实例
        """
        if not cfg:
            raise ValueError('Please specify a valid task cfg')
        class_name = cfg.get('type')
        if class_name not in mapping:
            raise ValueError(f'Unknown task `{class_name}`')
        return mapping.get(class_name)(cfg)
