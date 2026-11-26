from pathlib import Path
from typing import Union, List, Tuple
from utils import global_variables as gv
from utils.logger import log_decorator
from .abstract_task import AbstractTask
from utils.easydict import EasyDict
import tensorflow as tf
import numpy as np
import logging
from core.model_export import export_onnx

# 导入校准器模块 + 所有校准器子类
from tasks.calibrators.isotonic_calibrator import IsotonicCalibrator
from .calibrators.abstract_calibrator import AbstractCalibrator

CALIBRATOR_REGISTRY = {
    "IsotonicCalibrator": IsotonicCalibrator,
}


class CalibrateExecutor(AbstractTask):
    """
    校准任务执行器
    核心职责：
    1. 作为调度中心，读取配置文件，自动实例化多个校准器
    2. 统一执行：数据准备 -> 遍历执行所有校准器 -> 导出模型
    3. 所有具体校准逻辑由「校准器子类」实现，执行器无业务逻辑
    核心规则：无校准器配置时，直接退出，不加载模型、不导出模型、不做任何文件操作
    """
    step = 'calibrate'

    def __init__(self,
                 cfg: EasyDict = None,
                 model: tf.keras.Model = None,
                 valid_dataset: tf.data.Dataset = None):
        """
        :param cfg: 配置项，支持配置多个校准器
        :param model: 原始训练好的模型
        :param valid_dataset: 用于校准的验证集 (features, labels)
        扩展多校准器格式示例：
          "calibrate":{
            "type": "CalibrateExecutor",
            "calibrators": [  # 可配置多个校准器，按顺序执行
              {
                "name": "IsotonicCalibrator",  # 对应注册中心的key
                "params":{
                  "out_of_bounds": "clip",
                  "increasing": true,
                  "y_min": 0,
                  "y_max": 1
                }
              }
            ]
          }
        """
        self.is_model_loaded = False
        self.cfg = cfg
        self.model = model
        self.valid_dataset = valid_dataset
        self.calibrator_cfgs = cfg.get("calibrators", [])  # 多校准器配置
        self.calibrators: List[AbstractCalibrator] = []  # 实例化后的校准器列表
        self._init_calibrators()  # 初始化校准器

    def _init_calibrators(self):
        """
        核心：根据配置文件自动实例化所有校准器
        新增校准器无需修改此处代码，仅需在注册中心注册+配置文件添加即可
        """
        if not self.calibrator_cfgs:
            logging.info(
                "CalibrateExecutor: No calibrators config found in cfg, calibration task will skip all operations.")
            return

        for calib_cfg in self.calibrator_cfgs:
            calib_name = calib_cfg.get("name")
            if calib_name not in CALIBRATOR_REGISTRY:
                raise ValueError(f"Calibrator {calib_name} not found in registry! "
                                 f"Supported calibrators: {list(CALIBRATOR_REGISTRY.keys())}")
            # 实例化校准器
            calibrator = CALIBRATOR_REGISTRY[calib_name](calib_cfg)
            self.calibrators.append(calibrator)
            logging.info(f"CalibrateExecutor: Success init calibrator: {calib_name}")

    def merge_outputs(self, batch_data, result_dict, default_key='label'):
        """将 batch 数据合并到结果字典中"""
        if isinstance(batch_data, dict):
            for k, v in batch_data.items():
                result_dict[k].append(v)
        else:
            result_dict[default_key].append(batch_data)

    def convert_and_stack(self, dict_of_lists):
        """将列表转换为 numpy 数组并处理维度"""
        for k, lst in dict_of_lists.items():
            arr = np.array(tf.concat(lst, axis=0))
            if arr.ndim == 2 and arr.shape[-1] == 1:
                arr = arr.squeeze(-1)
            dict_of_lists[k] = arr
        return dict_of_lists

    def load_model(self, model_path: Union[str, Path] = None) -> None:
        """加载本地已有的权重文件"""
        path = model_path or gv.PATH_CONFIG.checkpoint_path
        logging.info('CalibrateExecutor: Try loading model from local checkpoint %s', path)
        self.model.load_weights(path)
        self.is_model_loaded = True
        logging.info('CalibrateExecutor: Load local checkpoint success')

    def _build_model_path(self) -> None:
        """设置校准后模型的保存路径"""
        self.checkpoint_path = gv.PATH_CONFIG.checkpoint_path
        self.model_export_path = gv.PATH_CONFIG.model_export_path
        logging.info('CalibrateExecutor: Calibrate Model Checkpoints will go to %s. Exported model will be saved at %s',
                     self.checkpoint_path, self.model_export_path)

    def _predict_with_valid(self) -> Tuple[np.ndarray, np.ndarray]:
        """在验证集上进行前向推理，获取预测值和真实标签"""
        y_true_list = []
        y_pred_list = []

        for batch in self.valid_dataset:
            x, y, _ = batch
            y_pred = self.model(x, training=False)

            # 收集 y_true
            if isinstance(y, dict):
                y_true = y.get('label', y.get('click', None))
            else:
                y_true = y
            y_true_list.append(y_true)

            # 收集 y_pred
            if isinstance(y_pred, dict):
                y_pred = y_pred.get('pred', y_pred.get('output', None))
            y_pred_list.append(y_pred)

        # 转为 numpy
        y_true = self.convert_and_stack({'label': y_true_list})['label']
        y_pred = self.convert_and_stack({'pred': y_pred_list})['pred']

        if y_true.shape != y_pred.shape:
            error_msg = f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"
            logging.error(error_msg)
            raise ValueError(error_msg)
        logging.info("Shape validation passed: y_true.shape=%s, y_pred.shape=%s", y_true.shape, y_pred.shape)
        logging.info(f"CalibrateExecutor: Collected {len(y_true)} samples for calibration.")
        return y_true, y_pred

    @log_decorator
    def export_model(self, path: str = None):
        """导出校准后的模型"""
        save_path = path or self.model_export_path

        logging.info('CalibrateExecutor: Try exporting calibrate model to %s', save_path)
        if self.cfg.get('save_best', False):
            self.model.load_weights(self.checkpoint_path)
        self.model.save(save_path, include_optimizer=False)

        if self.cfg.get('save_onnx', False):
            try:
                remove_dummy_opset = self.cfg.get('remove_dummpy_opset', True)
                export_onnx(self.model, save_path, remove_dummy_opset)
            except Exception as e:
                logging.error(str(e))
        logging.info('CalibrateExecutor: Export model done')
        logging.info(f"CalibrateExecutor: Calibrated model saved to {save_path}")

    @log_decorator
    def run(self):
        """
        校准任务主流程 - 标准化解耦执行流程
        核心规则：无校准器 → 直接退出，不加载模型、不做任何操作
        流程(有校准器)：加载模型 → 准备数据 → 遍历执行所有校准器 → 导出模型
        """
        # 无校准器 直接退出
        if not self.calibrators:
            logging.info("CalibrateExecutor: No calibrators to execute, calibration task exit directly.")
            return

        logging.info(
            f"CalibrateExecutor: Starting calibration task on valid dataset, "
            f"total calibrators: {len(self.calibrators)}")

        # 1. 加载模型
        if not self.is_model_loaded:
            self.load_model()

        # 2. 统一准备校准数据（所有校准器共用一份验证集数据，避免重复推理）
        y_true, y_pred = self._predict_with_valid()

        # 3. 遍历执行所有校准器
        for calibrator in self.calibrators:
            logging.info(f"\n===== Start run calibrator: {calibrator.name} =====")
            calibrator.fit(y_true, y_pred)  # 训练校准器
            calibrator.update_model_layer(self.model)  # 更新模型层参数
            logging.info(f"===== Finish run calibrator: {calibrator.name} =====\n")

        # 4. 保存模型
        logging.info(
            f"CalibrateExecutor: Calibration task completed. All calibrators run success. Samples used: {len(y_true)}")
        self._build_model_path()
        self.export_model()
