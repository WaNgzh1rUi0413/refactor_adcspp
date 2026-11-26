import json
import logging
import os

from utils.easydict import EasyDict
from utils.global_variables import PATH_CONFIG
from .abstract_task import AbstractTask
from core.model_export import export_onnx
from utils.dfx import check_feature_set


class ModelCopy(AbstractTask):
    step = "mcp"

    def __init__(self, cfg: EasyDict = None):
        """ 移动模型权重文件
        :param cfg: EasyDict, MCP配置。可配置字段包括
        - save_onnx: bool, 是否保存onnx格式模型。默认值False
        - remove_dummpy_opset: bool, onnx模型是否要移除多余opset。建议开启，NPU转换任务不支持多个opset同时存在的情形。默认值True
        示例配置
            {
                "type": "ModelCopy",
                "save_onnx": true,
                "remove_dummpy_opset": true
            }
        """
        super().__init__()
        self.cfg = cfg

    def run(self):
        """
        实现任务执行全流程。
        当前为保持兼容性，mcp的文件复制仍然放在shell脚本中，本函数可执行onnx格式转换
        :return: None
        """
        target_path = self.cfg.get('model_path') or PATH_CONFIG.model_export_path
        logging.info('Export model is at %s, found=%s', target_path, os.path.exists(target_path))

        # 保存onnx格式模型，注意使用带有onnx的镜像
        is_save_onnx = self.cfg.get('save_onnx', False)
        is_check_feature_set = self.cfg.get('check_feature_set', True)
        if is_save_onnx or is_check_feature_set:
            from tensorflow import keras
            # 设置compile为False，避免因为loss、metric、optimizer导致加载失败
            model = keras.models.load_model(target_path, compile=False)
        
        if is_save_onnx:
            remove_dummy_opset = self.cfg.get('remove_dummpy_opset', True)
            dummy_prefix = self.cfg.get('dummy_prefix', 'args_0/')
            export_onnx(model, target_path, remove_dummy_opset, dummy_prefix)

        if is_check_feature_set:
            check_feature_set(model, PATH_CONFIG.feature_set_path)

        # 导出 label 列的 id2val 映射，供推理侧反查 pkg_name（纯增量：不配 label_key 则不执行）
        label_key = self.cfg.get('label_key', '') if self.cfg else ''
        if label_key:
            self._export_id2val_mapping(target_path, label_key)

    def _export_id2val_mapping(self, model_path, label_key):
        """
        从 featureMap.json 构建 label 列的 {index: value} 映射，
        保存到模型导出目录下的 id2val_{label_key}.json，
        随模型一起部署，供 Java 推理侧读取。
        """
        if not label_key:
            return

        feature_map_path = PATH_CONFIG.feature_map_path
        if not feature_map_path or not os.path.exists(feature_map_path):
            logging.warning('featureMap not found at %s, skip id2val export', feature_map_path)
            return

        try:
            with open(feature_map_path, 'r') as f:
                feature_map = json.load(f)
        except Exception as e:
            logging.warning('Failed to read featureMap: %s, skip id2val export', e)
            return

        # featureMap 格式: {"promoted_app_pkg_name,com.taobao.taobao": 2, ...}
        id2val = {}
        for key, idx in feature_map.items():
            comma_idx = key.find(',')
            if comma_idx < 0:
                continue
            field_name = key[:comma_idx]
            if field_name != label_key:
                continue
            field_value = key[comma_idx + 1:]
            id2val[str(idx)] = field_value

        if not id2val:
            logging.warning('No id2val entries found for label_key=%s, skip export', label_key)
            return

        output_file = os.path.join(model_path, 'id2val_{}.json'.format(label_key))
        with open(output_file, 'w') as f:
            json.dump(id2val, f, ensure_ascii=False, indent=2)
        logging.info('Exported id2val mapping for %s: %d entries -> %s', label_key, len(id2val), output_file)
