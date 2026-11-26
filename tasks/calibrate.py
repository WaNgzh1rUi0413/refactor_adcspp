from collections import defaultdict
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

from core.model_export import export_onnx
from utils import global_variables as gv
from utils.easydict import EasyDict
from utils.logger import log_decorator
from .abstract_task import AbstractTask
from .calibrators.abstract_calibrator import AbstractCalibrator
from .calibrators.isotonic_calibrator import IsotonicCalibrator

CALIBRATOR_REGISTRY = {
    "IsotonicCalibrator": IsotonicCalibrator,
}


class CalibrateExecutor(AbstractTask):
    """
    校准任务执行器
    核心职责：
    1. 作为调度中心，读取配置文件，自动实例化多个校准器
    2. 统一执行：数据准备 -> 遍历执行所有校准器 -> 导出模型
    3. 兼容单输出模型（RankingModel: label/pred）与多头模型（ESMMModel: label/label_register/ctcvr -> cvr_prob/ctcvr_prob）
    核心规则：无校准器配置时，直接退出，不加载模型、不导出模型、不做任何文件操作
    """
    step = 'calibrate'

    def __init__(self,
                 cfg: EasyDict = None,
                 model: tf.keras.Model = None,
                 valid_dataset: tf.data.Dataset = None):
        self.is_model_loaded = False
        self.cfg = cfg or EasyDict()
        self.model = model
        self.valid_dataset = valid_dataset
        self.calibrator_cfgs = self.cfg.get("calibrators", [])
        self.calibrators: List[AbstractCalibrator] = []
        self.checkpoint_path = None
        self.model_export_path = None
        self._init_calibrators()

    def _init_calibrators(self):
        if not self.calibrator_cfgs:
            logging.info(
                "CalibrateExecutor: No calibrators config found in cfg, calibration task will skip all operations.")
            return

        for calib_cfg in self.calibrator_cfgs:
            calib_name = calib_cfg.get("name")
            if calib_name not in CALIBRATOR_REGISTRY:
                raise ValueError(f"Calibrator {calib_name} not found in registry! "
                                 f"Supported calibrators: {list(CALIBRATOR_REGISTRY.keys())}")
            calibrator = CALIBRATOR_REGISTRY[calib_name](calib_cfg)
            self.calibrators.append(calibrator)
            logging.info(f"CalibrateExecutor: Success init calibrator: {calib_name} (layer={calibrator.layer_name})")

    @staticmethod
    def merge_outputs(batch_data, result_dict, default_key='label'):
        """将 batch 数据合并到结果字典中"""
        if isinstance(batch_data, dict):
            for k, v in batch_data.items():
                result_dict[k].append(v)
        else:
            result_dict[default_key].append(batch_data)

    @staticmethod
    def convert_and_stack(dict_of_lists) -> Dict[str, np.ndarray]:
        """将列表转换为 numpy 数组并处理维度"""
        stacked: Dict[str, np.ndarray] = {}
        for k, lst in dict_of_lists.items():
            arr = np.asarray(tf.concat(lst, axis=0))
            if arr.ndim == 2 and arr.shape[-1] == 1:
                arr = arr.squeeze(-1)
            stacked[k] = arr
        return stacked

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
        logging.info(
            'CalibrateExecutor: Calibrate Model Checkpoints will go to %s. Exported model will be saved at %s',
            self.checkpoint_path,
            self.model_export_path,
        )

    def _resolve_max_batches(self) -> Optional[int]:
        """Resolve step limit so repeated valid_dataset never loops infinitely."""
        max_steps = self.cfg.get("calibration_steps") or self.cfg.get("max_batches")
        if max_steps is not None:
            return int(max_steps)
        total_cfg = getattr(gv, "TOTAL_CONFIG", None) or {}
        repeat_valid = (total_cfg.get("input", {}) or {}).get("repeat_valid", False)
        if repeat_valid:
            val_steps = (total_cfg.get("train", {}) or {}).get("validation_steps")
            if val_steps is not None:
                return int(val_steps)
        return None

    def _predict_with_valid(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """在验证集上进行前向推理，收集所有真实标签与模型预测输出字典"""
        y_true_lists: Dict[str, list] = defaultdict(list)
        y_pred_lists: Dict[str, list] = defaultdict(list)

        max_batches = self._resolve_max_batches()
        if max_batches is not None:
            logging.info("CalibrateExecutor: Capping valid_dataset iteration to %d batches.", max_batches)

        for batch_idx, batch in enumerate(self.valid_dataset):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x, y, _ = batch
            y_pred = self.model(x, training=False)
            self.merge_outputs(y, y_true_lists, default_key='label')
            self.merge_outputs(y_pred, y_pred_lists, default_key='pred')

        y_true_dict = self.convert_and_stack(y_true_lists)
        y_pred_dict = self.convert_and_stack(y_pred_lists)

        # ESMM multi-head support: derive ctcvr label if not present in dataset
        ctr_key = self.cfg.get("ctr_label", "label")
        conv_key = self.cfg.get("conversion_label", "label_register")
        if "ctcvr" not in y_true_dict and ctr_key in y_true_dict and conv_key in y_true_dict:
            y_true_dict["ctcvr"] = y_true_dict[ctr_key] * y_true_dict[conv_key]

        logging.info(
            "CalibrateExecutor: Collected validation outputs - y_true keys=%s, y_pred keys=%s",
            {k: v.shape for k, v in y_true_dict.items()},
            {k: v.shape for k, v in y_pred_dict.items()},
        )
        return y_true_dict, y_pred_dict

    def _select_calibrator_arrays(
        self,
        calibrator: AbstractCalibrator,
        y_true_dict: Dict[str, np.ndarray],
        y_pred_dict: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        y_true_key = calibrator.y_true_key
        if not y_true_key:
            for candidate in ('label', 'click'):
                if candidate in y_true_dict:
                    y_true_key = candidate
                    break
            if not y_true_key and len(y_true_dict) == 1:
                y_true_key = next(iter(y_true_dict.keys()))

        y_pred_key = calibrator.y_pred_key
        if not y_pred_key:
            for candidate in ('pred', 'output'):
                if candidate in y_pred_dict:
                    y_pred_key = candidate
                    break
            if not y_pred_key and len(y_pred_dict) == 1:
                y_pred_key = next(iter(y_pred_dict.keys()))

        if y_true_key not in y_true_dict:
            raise KeyError(
                f"CalibrateExecutor: y_true_key '{y_true_key}' not found in valid labels {list(y_true_dict.keys())}"
            )
        if y_pred_key not in y_pred_dict:
            raise KeyError(
                f"CalibrateExecutor: y_pred_key '{y_pred_key}' not found in model outputs {list(y_pred_dict.keys())}"
            )

        y_true = y_true_dict[y_true_key]
        y_pred = y_pred_dict[y_pred_key]

        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Shape mismatch for calibrator {calibrator.name} ({y_true_key} vs {y_pred_key}): "
                f"{y_true.shape} vs {y_pred.shape}"
            )

        # Match online_before: fit calibrator on full valid set by default
        # (set click_only=True in calibrator config to restrict to clicked samples)
        click_only = bool(calibrator.cfg.get("click_only", False))
        ctr_key = self.cfg.get("ctr_label", "label")
        if click_only and ctr_key in y_true_dict:
            click_mask = y_true_dict[ctr_key] > 0.5
            if np.any(click_mask):
                y_true = y_true[click_mask]
                y_pred = y_pred[click_mask]
                logging.info(
                    "CalibrateExecutor: Filtered clicked samples for %s (%s): %d / %d",
                    calibrator.layer_name or calibrator.name,
                    y_pred_key,
                    int(np.sum(click_mask)),
                    len(click_mask),
                )

        return y_true, y_pred

    @log_decorator
    def export_model(self, path: str = None):
        """导出校准后的模型"""
        save_path = path or self.model_export_path

        logging.info('CalibrateExecutor: Try exporting calibrate model to %s', save_path)
        if self.cfg.get('save_best', False) and not self.is_model_loaded and self.checkpoint_path:
            if os.path.exists(self.checkpoint_path) or os.path.exists(f"{self.checkpoint_path}.index"):
                self.model.load_weights(self.checkpoint_path)

        try:
            self.model.save(save_path, include_optimizer=False)
        except ValueError as err:
            # Keras 3 requires model.export() for directory SavedModel format
            if hasattr(self.model, "export"):
                logging.info("CalibrateExecutor: Falling back to model.export(%s) (%s)", save_path, err)
                self.model.export(save_path)
            else:
                raise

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
        if not self.calibrators:
            logging.info("CalibrateExecutor: No calibrators to execute, calibration task exit directly.")
            return

        logging.info(
            f"CalibrateExecutor: Starting calibration task on valid dataset, "
            f"total calibrators: {len(self.calibrators)}")

        # 1. 加载模型（若同流水线前序 train 已在内存中，仅当存在本地 checkpoint 时加载最优权重）
        if not self.is_model_loaded:
            ckpt = gv.PATH_CONFIG.checkpoint_path
            if ckpt and (os.path.exists(ckpt) or os.path.exists(f"{ckpt}.index")):
                self.load_model(ckpt)
            elif getattr(self.model, "built", False):
                logging.info(
                    "CalibrateExecutor: Local checkpoint %s not found; using in-memory built model.",
                    ckpt,
                )
                self.is_model_loaded = True
            else:
                self.load_model(ckpt)

        # 2. 统一准备验证集标签与预测字典
        y_true_dict, y_pred_dict = self._predict_with_valid()

        # 3. 遍历执行所有校准器并热更新对应层
        for calibrator in self.calibrators:
            logging.info(
                f"\n===== Start run calibrator: {calibrator.name} "
                f"(y_true={calibrator.y_true_key}, y_pred={calibrator.y_pred_key}, layer={calibrator.layer_name}) ====="
            )
            y_true, y_pred = self._select_calibrator_arrays(calibrator, y_true_dict, y_pred_dict)
            calibrator.fit(y_true, y_pred)
            calibrator.update_model_layer(self.model)
            logging.info(f"===== Finish run calibrator: {calibrator.name} =====")

        # 4. 保存模型
        self._build_model_path()
        self.export_model()
