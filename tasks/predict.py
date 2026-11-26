import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Union

import keras.models
import pandas as pd
import numpy as np
import tensorflow as tf

from metrics.metric_bulider import MetricBuilder
from utils import global_variables as gv
from utils.easydict import EasyDict
from utils.get_model_version import get_latest_train_model_path, get_hour_period
from utils.visualization.feature_embedding_visualizer import FeatureEmbeddingVisualizer
from utils.bias_analysis import analyze_bid_data_numeric, get_unique_filename
from .abstract_task import AbstractTask
from .evaluate import Evaluate


class Predict(AbstractTask):
    step = 'predict'

    def __init__(self,
                 cfg: EasyDict = None,
                 model: keras.models.Model = None,
                 test_dataset: tf.data.Dataset = None):
        """
        初始化预测任务
        :param cfg: EasyDict, predict config，测试配置项，形如
         {
           'use_keras_eval': False,
           'verbose': 'auto',
           'evaluator': {
             'metric': [
               {'type': 'auc'}
              ]
            }
         }
        :param model: keras.models.Model, 需要执行测试的模型
        :param test_dataset: tf.data.Dataset，测试数据集
        """
        self.cfg = cfg
        self.model = model
        self.test_dataset = test_dataset
        self.results = None
        self.visualization_cfg = self.cfg.get('visualization', {})
        self.print_detail_log = self.cfg.get('print_detail_log', True)
        self.is_model_loaded = False

        self._init_evaluators()

    def _init_evaluators(self):
        """ 初始化评估器（evaluators）的方法。 """
        self.evaluators = []
        self.evaluator_cfg = self.cfg.get('evaluator', {"metric": [{'type': 'auc'}]})
        self.metrics = None
        self.use_keras_eval = False

        # 检查evaluator配置是否为列表
        if isinstance(self.evaluator_cfg, list):
            for cfg in self.evaluator_cfg:
                # 不支持evaluator列表 + use_keras_eval组合
                if cfg.get('use_keras_eval', False):
                    raise NotImplementedError("use_keras_eval not supported for 'evaluator' list")
                if self.cfg.get('model_id', None):
                    cfg.model_id = self.cfg.model_id
                if self.cfg.get('date', None):
                    cfg.date = self.cfg.date
                self.evaluators.append(Evaluate(evaluator_config=cfg, print_detail_log=self.print_detail_log))
        else:
            self.use_keras_eval = self.evaluator_cfg.get('use_keras_eval', False)
            if self.use_keras_eval:
                self.metrics = self.evaluator_cfg.get('metric', [])
            self.evaluators.append(
                Evaluate(evaluator_config=self.evaluator_cfg, print_detail_log=self.print_detail_log)
            )

    def run_keras_eval(self) -> Dict[str, float]:
        """
        调用keras的evaluate函数执行评估，返回包含各指标计算结果的字典。
        该函数经过优化，执行效率一般比自定义的更高，建议使用此函数执行评估
        :return results: Dict[str, float]
        """
        verbose = self.cfg.get('verbose', 'auto')
        self.model.compile(metrics=MetricBuilder.build(self.metrics))
        # evaluate默认传入的是tf.data.Dataset，需要是已经做过batch切分的
        results = self.model.evaluate(x=self.test_dataset, verbose=verbose)
        results = {name: res for name, res in zip(self.model.metrics_names, results)}
        return results

    def run_custom_eval(self, shuffle_feature=None):
        """
        自定义的评估实现，返回包含各指标计算结果的字典列表。先推理，再调用evaluator评估
        :param shuffle_feature: 需要对预测集中打散的特征
        :return: results_list: list(Dict[str, float])
        """
        y_true, y_pred, group_columns = self.run_custom_inference(shuffle_feature)
        # 将预测结果输出到CSV文件
        output_file = self.cfg.get('output_file')
        if output_file:
            self.save_predictions_to_csv(y_true, y_pred, group_columns, output_file)
            # 对输出的CSV文件做数据分析
            analysis_file = self.cfg.get('analysis_file')
            if analysis_file:
                analyze_bid_data_numeric(output_file, get_unique_filename(analysis_file))
        results_list = []
        for evaluator in self.evaluators:
            results = evaluator.run(y_true, y_pred, group_columns)
            logging.info("\nEvaluation Results (%s): %s", evaluator.name, str(results))
            results_list.append(results)
        return results_list

    @staticmethod
    def _metric_group_column_names(group):
        """从一条 metric_group_cols 配置里提取参与分组的真实列名。

        兼容聚合/遍历新 schema(条目含 aggregate/iterate 包装键时, 取各自子对象里的列名,
        跳过包装键本身)；老写法(无包装键)直接返回所有键。
        """
        reserved = ("aggregate", "iterate", "聚合", "遍历")
        if any(k in group for k in reserved):
            # 聚合/遍历新 schema: 真实列名藏在 aggregate/iterate 子对象里, 取出即可
            cols = []
            for val in group.values():
                if isinstance(val, dict):
                    cols.extend(val.keys())
            return cols
        return list(group.keys())

    def get_group_column_names(self):
        """获取所有分组的列名"""
        group_columns = []

        for evaluator in self.evaluators:
            for metric in evaluator.metrics:
                group_col = metric.get("config", {}).get("group_col", None)
                if group_col:
                    group_columns.append(group_col)
            # 用于分组下钻计算指标
            for groups in evaluator.metric_group_cols:
                group_columns += self._metric_group_column_names(groups)
        return list(set(group_columns))

    def run_custom_inference(self, shuffle_feature=None):
        """
        执行自定义的推理流程，返回y_true_dict, y_pred_dict, group_columns
        :param shuffle_feature: 需要对预测集中打散的特征
        :return y_true_dict: Dict[str, np.ndarray[N,]]
        :return y_pred_dict: Dict[str, np.ndarray[N,]]
        :return group_columns: Dict[str, np.ndarray[N,]]
        """
        y_true_dict = defaultdict(list)
        y_pred_dict = defaultdict(list)
        group_column_names = self.get_group_column_names()
        group_columns = {name: [] for name in group_column_names}

        # 只累积 evaluator 真正用到的 y_true/y_pred, 避免多输出模型的宽列(如 quantile)进入 DataFrame
        needed_true_keys = set()
        needed_pred_keys = set()
        for evaluator in self.evaluators:
            needed_true_keys.add(evaluator.y_true_key)
            needed_true_keys.update(evaluator.extra_label_keys.values())
            needed_pred_keys.add(evaluator.y_pred_key)
            needed_pred_keys.update(evaluator.extra_pred_keys.values())
            # 保证 label 类 metric 分组列也被收集进 y_true_dict，
            # 使 _get_group_conditions 走 label 分支，不依赖其它 evaluator 引用该 label 作为 y_true
            for group in evaluator.metric_group_cols:
                needed_true_keys.update(self._metric_group_column_names(group))

        for data in self.test_dataset:
            batch_features, batch_labels = data[:2]

            if shuffle_feature is not None and shuffle_feature in batch_features:
                batch_features[shuffle_feature] = tf.random.shuffle(batch_features[shuffle_feature])

            # 优先使用 eval_call 获取完整网络输出 (含 pred/logit)，
            # 避免 SoftmaxModel.call(training=False) 走推理分支只返回精简输出
            batch_pred = (self.model.eval_call(batch_features, training=False)
                         if hasattr(self.model, 'eval_call')
                         else self.model(batch_features, training=False))

            # 将 batch_labels 和 batch_pred 存到 dict 中（仅收集 evaluator 用到的键）
            y_true_key = self.evaluator_cfg.get('y_true', 'label') if isinstance(self.evaluator_cfg, dict) else 'label'
            y_pred_key = self.evaluator_cfg.get('y_pred', 'pred') if isinstance(self.evaluator_cfg, dict) else 'pred'
            if isinstance(batch_labels, dict):
                for key in batch_labels:
                    if key in needed_true_keys:
                        y_true_dict[key].append(batch_labels[key])
            else:
                if y_true_key in needed_true_keys:
                    merge_outputs(batch_labels, y_true_dict, default_key=y_true_key)
            if isinstance(batch_pred, dict):
                for key in batch_pred:
                    if key in needed_pred_keys:
                        y_pred_dict[key].append(batch_pred[key])
            else:
                if y_pred_key in needed_pred_keys:
                    merge_outputs(batch_pred, y_pred_dict, default_key=y_pred_key)

            batch_extra_input = data[2] if len(data) > 2 else {}

            for group_column_name in group_column_names:
                if group_column_name in batch_extra_input:
                    group_columns[group_column_name].append(batch_extra_input[group_column_name])
                elif group_column_name in batch_features:
                    group_columns[group_column_name].append(batch_features[group_column_name])
                elif group_column_name in batch_labels:
                    group_columns[group_column_name].append(batch_labels[group_column_name])
                else:
                    raise ValueError(f"Unknown group_column_name: {group_column_name}")

        # 转换为 NumPy 数组
        convert_and_compress_tensors(y_true_dict)
        convert_and_compress_tensors(y_pred_dict)
        convert_and_compress_tensors(group_columns, force_shape=True)

        # ESMM模型专属后处理路由
        from models.esmm_model import ESMMModel
        if isinstance(self.model, ESMMModel):
            from utils.esmm_postprocess import esmm_postprocess_inference
            esmm_postprocess_inference(y_true_dict, y_pred_dict, self.cfg)

        return y_true_dict, y_pred_dict, group_columns

    def save_predictions_to_csv(self, y_true, y_pred, group_columns, output_file) -> None:
        """将预测结果保存到CSV文件"""
        output_columns = self.cfg.get('output_columns', [])
        try:
            # 处理数据：将二维numpy数组转换为数组列表
            all_data = convert_data_to_serializable_format([y_true, y_pred, group_columns])
            # 创建DataFrame
            eval_df = pd.DataFrame(all_data)
            # 如果指定了要输出的列，则进行筛选
            if output_columns and output_columns != "all":
                available_columns = [col for col in output_columns if col in eval_df.columns]
                missing_columns = [col for col in output_columns if col not in eval_df.columns]
                if available_columns:
                    eval_df = eval_df[available_columns]
                if missing_columns:
                    logging.warning("The following columns do not exist and will be ignored: %s", missing_columns)
            # 保存到CSV文件
            date = gv.MTP_TASK_CONFIG.date
            # 小时推理时，保存路径改成小时
            if gv.TOTAL_CONFIG.get("predict", {}).get("is_use_model_version", False):
                date = get_hour_period(gv.TOTAL_CONFIG, date)

            output_file = output_file.replace("#period_date_placeholder", date)
            check_path = "/".join(output_file.split("/")[:-1])
            if not os.path.exists(check_path):
                os.makedirs(check_path)
            eval_df.to_csv(output_file, index=False, header=False, encoding='utf-8')
            logging.info("The prediction results have been saved to file: %s", output_file)
            logging.info("The output columns are: %s", list(eval_df.columns))
        except (PermissionError, FileNotFoundError) as e:
            logging.error("Permission denied when saving to %s or Directory not found for %s",
                          output_file, output_file)

    def run_visualization(self):
        for visualizer_conf in self.visualization_cfg.get("visualizer"):
            if visualizer_conf.get("type", "FeatureEmbeddingVisualizer") == "FeatureEmbeddingVisualizer":
                visualizer = FeatureEmbeddingVisualizer(model=self.model, **visualizer_conf.get("params", {}))
                visualizer.run(self.test_dataset)

    def load_model(self, model_path: Union[str, Path] = None) -> None:
        """
        加载本地已有的权重文件
        :param model_path: Union[str, Path], 保存模型的路径。如果未指定，则使用默认路径
        :return: None
        """
        path = model_path or gv.PATH_CONFIG.checkpoint_path
        if self.cfg.get("is_use_model_version", False):
            path = get_latest_train_model_path(path)
        logging.info('Try loading model from local checkpoint %s', path)
        self.model.load_weights(path)
        logging.info('Load local checkpoint success')
        self.is_model_loaded = True

    def _resolve_per_group_batch(self, data, batch_pred, batch_labels, batch_features,
                                 y_true_key, y_pred_key, group_col):
        """从一个 batch 中解析出 (y_true_np, y_pred_np, group_np) 用于增量分组评估。

        - 兼容 dict / 非dict 形式的 label 与 pred 输出；
        - group 列优先取自 batch_features，其次 extra_input(data[2])；
        - 统一压缩最后一维为 1 的二维数组。

        :return: 始终返回三元组 (y_true_np, y_pred_np, group_np)；
            group 列缺失时返回 (None, None, None)，调用方据此跳过。
        """
        # Get y_true from labels dict
        if isinstance(batch_labels, dict):
            y_true = batch_labels.get(y_true_key, next(iter(batch_labels.values())))
        else:
            y_true = batch_labels
        if isinstance(y_true, tf.Tensor) and len(y_true.shape) > 1 and y_true.shape[-1] == 1:
            y_true = tf.squeeze(y_true, axis=-1)

        # Get y_pred from model output dict
        if isinstance(batch_pred, dict):
            y_pred = batch_pred.get(y_pred_key, next(iter(batch_pred.values())))
        else:
            y_pred = batch_pred

        # Get group column value from features / extra_input
        group_val = batch_features.get(group_col)
        if group_val is None:
            batch_extra = data[2] if len(data) > 2 else {}
            group_val = batch_extra.get(group_col)
        if group_val is None:
            logging.warning("Group column '%s' not found, skip per-group eval", group_col)
            return None, None, None

        # Convert to numpy for per-sample incremental update
        y_true_np = y_true.numpy() if hasattr(y_true, 'numpy') else np.asarray(y_true)
        y_pred_np = y_pred.numpy() if hasattr(y_pred, 'numpy') else np.asarray(y_pred)
        group_np = group_val.numpy() if hasattr(group_val, 'numpy') else np.asarray(group_val)

        if y_true_np.ndim > 1 and y_true_np.shape[-1] == 1:
            y_true_np = y_true_np.squeeze(-1)
        if group_np.ndim > 1 and group_np.shape[-1] == 1:
            group_np = group_np.squeeze(-1)

        return y_true_np, y_pred_np, group_np

    def _run_per_group_eval(self, per_group_cfg: dict):
        """
        按指定列分组计算评估指标 (top-1, top-5, top-10 accuracy)。
        使用增量计算方式避免将全部预测结果存入内存，支持配置独立 batch_size。
        :param per_group_cfg: dict, 配置项, 包含:
            - group_col: str, 分组列名, 该列需在 sparse/dense/extra_input 特征中
            - batch_size: int, 推理 batch_size, 默认 512 (避免大输出维度导致 GPU OOM)
            - y_true: str, label 键名, 默认取 evaluator 配置的 y_true
            - y_pred: str, 预测输出键名, 默认取 evaluator 配置的 y_pred
            - top_k: list[int], 需要计算的 top-k 列表, 默认 [5, 10]
        :return: Dict[str, Dict[str, float]] 分组指标结果
        """
        group_col = per_group_cfg['group_col']
        eval_batch_size = per_group_cfg.get('batch_size', 512)
        y_true_key = per_group_cfg.get('y_true', self.evaluator_cfg.get('y_true', 'label'))
        y_pred_key = per_group_cfg.get('y_pred', self.evaluator_cfg.get('y_pred', 'pred'))
        top_k_list = per_group_cfg.get('top_k', [5, 10])

        eval_dataset = self.test_dataset.unbatch().batch(eval_batch_size)

        # 增量统计: 每个分组维护 top1 / 各 top-k 命中次数和总样本数
        group_stats = defaultdict(lambda: {'top1': 0, **{f'top{k}': 0 for k in top_k_list}, 'count': 0})
        total_samples = 0
        log_interval = 1000  # 每1000个batch输出一次进度

        # 提前加载 feature-map，用于将编码索引反查为原始值（如 dsp_id 编码索引 → 真实 DSP ID）
        group_label_map = {}
        try:
            from utils.io import get_specified_feature_map_dict
            raw_map = get_specified_feature_map_dict(group_col, log_detail=self.print_detail_log)
            group_label_map = {v: k for k, v in raw_map.items()}
            logging.info("Loaded feature-map for '%s': %d mappings", group_col, len(group_label_map))
        except Exception:
            logging.info("Cannot load feature-map for '%s', using encoded index as group label", group_col)

        logging.info("Per-group eval started: group_col=%s, batch_size=%d, y_true=%s, y_pred=%s, top_k=%s",
                     group_col, eval_batch_size, y_true_key, y_pred_key, top_k_list)

        for batch_idx, data in enumerate(eval_dataset):
            batch_features, batch_labels = data[:2]
            batch_pred = self.model(batch_features, training=False)

            # SoftmaxModel 在推理模式下把输出压缩为 {pkg_name_index, score}（供 Java 部署），
            # 而非完整的 {pred, logit}；离线分组评估需要完整 logits，若请求的 y_pred_key 缺失，
            # 回退到网络原始输出（同 test_step 的 super().call 路径）。
            if isinstance(batch_pred, dict) and y_pred_key not in batch_pred and hasattr(self.model, 'feature_op'):
                features = self.model.feature_op(batch_features, training=False)
                batch_pred = self.model.network_op(features, training=False)

            batch_data = self._resolve_per_group_batch(
                data, batch_pred, batch_labels, batch_features,
                y_true_key, y_pred_key, group_col
            )
            y_true_np, y_pred_np, group_np = batch_data
            if y_true_np is None:
                return None

            # Top-1 accuracy
            pred_labels = np.argmax(y_pred_np, axis=-1)
            top1_match = (y_true_np == pred_labels)

            # Top-k accuracy for each k
            top_k_matches = {}
            for k in top_k_list:
                topk_indices = np.argpartition(y_pred_np, -k, axis=-1)[:, -k:]
                top_k_matches[k] = np.any(topk_indices == y_true_np[:, np.newaxis], axis=-1)

            # Vectorized per-group update (avoid per-sample Python loop)
            # dsp_id maxIndex=38, so at most 39 unique groups — loop over groups, not samples
            g_int = group_np.astype(np.int64)
            unique_groups = np.unique(g_int)
            for g in unique_groups:
                mask = g_int == g
                count = int(mask.sum())
                g_key = int(g)
                group_stats[g_key]['top1'] += int(top1_match[mask].sum())
                for k in top_k_list:
                    group_stats[g_key][f'top{k}'] += int(top_k_matches[k][mask].sum())
                group_stats[g_key]['count'] += count

            total_samples += len(y_true_np)
            if (batch_idx + 1) % log_interval == 0:
                # 总体进度
                overall_top1 = sum(s['top1'] for s in group_stats.values())
                overall_count = sum(s['count'] for s in group_stats.values())
                logging.info("Per-group eval progress: batch %d, total_samples %d, groups %d, "
                             "overall top-1 acc %.4f",
                             batch_idx + 1, total_samples, len(group_stats),
                             overall_top1 / overall_count if overall_count > 0 else 0.0)
                # 各 DSP 运行中指标 (compact one-line per group)
                logging.info("  Per-DSP running metrics:")
                for g in sorted(group_stats.keys()):
                    s = group_stats[g]
                    if s['count'] == 0:
                        continue
                    top1_val = s['top1'] / s['count']
                    topk_vals = ' '.join(f"top{k}={s[f'top{k}'] / s['count']:.4f}" for k in top_k_list)
                    group_label = group_label_map.get(g, str(g))
                    logging.info("    %s=%-20s  top1=%.4f  %s  count=%d",
                                 group_col, group_label, top1_val, topk_vals, s['count'])

        # Compute final metrics per group
        results = {}
        for g, stats in group_stats.items():
            count = stats['count']
            if count == 0:
                continue
            group_label = group_label_map.get(g, str(g))
            result = {
                'sparse_categorical_accuracy': round(stats['top1'] / count, 4),
                'sample_count': count
            }
            for k in top_k_list:
                result[f'sparse_top_{k}_categorical_accuracy'] = round(stats[f'top{k}'] / count, 4)
            results[group_label] = result

        # Log results as table
        k_headers = '  '.join(f"{'top-'+str(k):>8}" for k in top_k_list)
        logging.info("\nPer-group evaluation results (group_col=%s, y_true=%s, y_pred=%s):",
                     group_col, y_true_key, y_pred_key)
        header = f"{'group':>12}  {'top-1':>8}  {k_headers}  {'count':>8}"
        logging.info(header)
        logging.info("-" * len(header))
        for g in sorted(results.keys()):
            r = results.get(g)
            if r is None:
                continue
            k_values = '  '.join(f"{r.get(f'sparse_top_{k}_categorical_accuracy', 0):>8.4f}" for k in top_k_list)
            logging.info(
                f"{g:>12}  {r.get('sparse_categorical_accuracy', 0):>8.4f}  {k_values}  {r.get('sample_count', 0):>8}"
            )

        return results

    def run(self) -> None:
        """
        实现任务执行全流程
        :return: None
        """
        if not self.is_model_loaded:
            self.load_model()

        if self.visualization_cfg:
            self.run_visualization()
            if self.visualization_cfg.get("run_visualization_only", False):
                return

        if self.use_keras_eval:
            self.results = self.run_keras_eval()
        else:
            self.results = self.run_custom_eval()

        # Per-group evaluation (e.g. per dsp_id)
        per_group_cfg = self.cfg.get('per_group_eval')
        if per_group_cfg:
            try:
                per_group_results = self._run_per_group_eval(per_group_cfg)
                if per_group_results:
                    self.results['per_group_eval'] = per_group_results
            except Exception as e:
                logging.warning("Per-group evaluation failed: %s", e)


def merge_outputs(batch_data, result_dict, default_key='label'):
    """ 根据`batch_data`的类型，将数据合并到`result_dict`中。
    如果`batch_data`是字典，将每个键的值附加到`result_dict`对应键的列表中；
    否则，将`batch_data`附加到`result_dict`中指定的`default_key`对应的列表中。

    :param batch_data:  (dict or any) 待合并的批次数据。如果是字典，将遍历其中的每个键值对；如果不是字典，将直接附加到指定的`key`下。
    :param result_dict:  (dict) 用于存储合并结果的字典。每个键对应的值应为一个列表。
    :param default_key:  (str, optional) 当`batch_data`不是字典时，指定合并到`result_dict`中的键。默认为'label'。

    :return None: 该方法通过修改`result_dict`来实现功能，没有显式的返回值。
    """
    if isinstance(batch_data, dict):
        for key, value in batch_data.items():
            if key not in result_dict:
                result_dict[key] = []
            result_dict[key].append(value)
    else:
        if default_key not in result_dict:
            result_dict[default_key] = []
        result_dict[default_key].append(batch_data)


def convert_and_compress_tensors(dictionary, force_shape=False):
    """处理张量字典，将每个值转换为NumPy数组并进行维度压缩。
    :param dictionary: (dict) 包含张量列表的字典。Dict[str, list[Tensor[N,1]]]
    :param force_shape: (bool, optional) 是否强制检查张量的形状。默认为False。
        - 当设置为True时，强制检查张量的形状是否符合预期。如果不符合，抛出ValueError错误。
        - 当设置为False时，不进行这种强制检查。
    """
    for key, tensor_list in dictionary.items():
        array = np.array(tf.concat(tensor_list, axis=0))
        dictionary[key] = array
        if array.ndim == 2:
            if array.shape[-1] == 1:
                dictionary[key] = array.squeeze(-1)
            elif force_shape:
                raise ValueError(f"Column '{key}' has invalid shape {array.shape} "
                                 f"(expected last dimension to be 1)")
        elif array.ndim == 1:
            dictionary[key] = array
        elif force_shape:
            raise ValueError(f"Column '{key}' has {array.ndim} dimensions, "
                             f"but only 1D or 2D arrays are supported")


def convert_data_to_serializable_format(data_dicts) -> dict:
    """将输入的numpy数组转换为数组列表。
    :param data_dicts: 包含y_true, y_pred等数据的字典列表
    :return:一个打平后的字典，所有值都已转换为一维列表形式。
    """
    all_data = {}
    for data_dict in data_dicts:
        for key, value in data_dict.items():
            if hasattr(value, 'shape') and len(value.shape) == 2:
                # 二维数组：转换为数组列表
                all_data[key] = value.tolist()
            else:
                # 一维数据：直接添加
                all_data[key] = value
    return all_data
