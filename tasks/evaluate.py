import itertools
import logging
import math
import numbers
import os.path
import time
from typing import Dict, Any

import pandas as pd
import numpy as np

from core.registry import FunctionRegistry
from utils.global_variables import PATH_CONFIG
from utils.io import get_specified_feature_map_dict
from utils.verify import validate_dataframe_function


class EvaluateFuncRegistry(FunctionRegistry):
    """指标函数注册器"""

    def __init__(self):
        super().__init__(registry_name="EvaluateFuncRegistry", validator=validate_dataframe_function)

        # 自动注册所有指标
        self.auto_register_from_module(module_path='metrics.metric_funcs')


class Evaluate:
    def __init__(self, evaluator_config: Dict[str, Any], print_detail_log: bool = True):

        self.metrics = evaluator_config.get('metric', [])
        self.metric_group_cols = evaluator_config.get('metric_group_cols', [])
        self.evaluate_func_registry = EvaluateFuncRegistry()
        self.y_true_key = evaluator_config.get('y_true', 'label')
        self.y_pred_key = evaluator_config.get('y_pred', 'pred')
        self.extra_label_keys = evaluator_config.get('extra_labels', {})
        self.extra_pred_keys = evaluator_config.get('extra_preds', {})
        if isinstance(self.extra_label_keys, list):
            self.extra_label_keys = {key: key for key in self.extra_label_keys}
        if isinstance(self.extra_pred_keys, list):
            self.extra_pred_keys = {key: key for key in self.extra_pred_keys}
        self.name = evaluator_config.get('name', f'{self.y_true_key}|{self.y_pred_key}')
        self.cfg = evaluator_config
        self.print_detail_log = print_detail_log
        self.save_evaluator = evaluator_config.get('save_evaluator', False)
        # 外部开关: true 时把保存结果里的 None/NaN 统一替换成 0, false 保持原样(默认)
        self.fill_missing_zero = evaluator_config.get('fill_missing_zero', False)
        self._id2val_cache = {}
        self._val2id_cache = {}
        if self.save_evaluator:
            self.model_id = evaluator_config.get('model_id', '')
            logging.info(f"model_id:{self.model_id}")
            self.date = evaluator_config.get('date', '')

    def run(self, y_true_dict, y_pred_dict, group_columns=None):
        """ 计算指标
        :param y_true_dict: label Dict[str, np.ndarray[N,]]
        :param y_pred_dict: 预测值 Dict[str, np.ndarray[N,]]
        :param group_columns: Dict[str, np.ndarray[N,]]
        :return: 指标结果
        """
        eval_df = pd.DataFrame({
            **y_true_dict,
            **y_pred_dict,
            **group_columns
        })

        # 计算全局指标
        results = {'global': self._calculate_metrics(eval_df, dataset_name="global")}

        # 保存数据
        if self.save_evaluator:
            self.save_evaluator_file(eval_df, "all")

        # 计算分组指标
        for group in self.metric_group_cols:
            for _, group_name_parts, subgroup_df in self._expand_group_to_subgroups(
                group, eval_df, y_true_dict, y_pred_dict
            ):
                # 生成分组名称
                group_name = "_AND_".join(group_name_parts)
                # 子集计算指标
                if not subgroup_df.empty:
                    results[group_name] = self._calculate_metrics(subgroup_df, group_name)
                    # 保存数据
                    if self.save_evaluator:
                        self.save_evaluator_file(subgroup_df, group_name)
                else:
                    results[group_name] = {k: None for k in results.get('global', {}).keys()}

        # 可选: 把结果里的 None/NaN 统一替换成 0 (外部开关 fill_missing_zero=true 时)
        if self.fill_missing_zero:
            results = self._fill_missing_zero(results)

        self._save_monitor_file(self.y_true_key, results)

        self._save_result_file(results)

        # 格式化结果为表格
        results = self._format_result_to_table(results)

        return results

    @staticmethod
    def _is_missing(value):
        """判断指标值是否为缺失(None 或 NaN)。"""
        if value is None:
            return True
        if isinstance(value, float):
            try:
                return math.isnan(value)
            except TypeError:
                return False
        return False

    @staticmethod
    def _fill_missing_zero(results):
        """将 results 中所有缺失值(None/NaN)统一替换成 0，返回新字典(不修改原对象)。"""
        filled = {}
        for scene, sub in results.items():
            filled[scene] = {
                k: (0 if Evaluate._is_missing(v) else v)
                for k, v in sub.items()
            }
        return filled

    @staticmethod
    def _is_wildcard_values(values):
        """判断该列是否为通配(遍历该列全部取值)配置。
        支持三种写法: None、空列表 []、单元素 "*"。
        """
        if values is None:
            return True
        if isinstance(values, list) and len(values) == 0:
            return True
        if isinstance(values, list) and len(values) == 1 and values[0] == "*":
            return True
        return False

    @staticmethod
    def _query_literal(value):
        """将单个取值转成 pandas query 字符串字面量。"""
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="ignore")
        return repr(value)

    @staticmethod
    def _fmt_display_value(value):
        """将单个取值转成用于分组名的可读标量。"""
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="ignore")
        return value

    def _feature_id2val(self, col):
        """按列懒加载 feature(非 label/pred) 的 {编码id: 真实值} 反向映射，供分组名显示使用。"""
        if col not in self._id2val_cache:
            try:
                val2id = get_specified_feature_map_dict(col, log_detail=False)
                self._id2val_cache[col] = {int(_id): val for val, _id in val2id.items()}
            except Exception:
                self._id2val_cache[col] = {}
        return self._id2val_cache[col]

    def _feature_val2id(self, col):
        """按列懒加载 feature 的 {真实值: 编码id} 映射，供过滤条件使用。"""
        if col not in self._val2id_cache:
            try:
                self._val2id_cache[col] = get_specified_feature_map_dict(col, log_detail=False)
            except Exception:
                self._val2id_cache[col] = {}
        return self._val2id_cache[col]

    def _split_group_entry(self, group):
        """将一条 metric_group_cols 配置拆成 (aggregate_cols, iterate_cols)。

        - 若含保留字段 aggregate/iterate(或 聚合/遍历)：按两个子对象拆分；
        - 否则整条默认作为聚合字段(向后兼容)。
        """
        agg_keys = ("aggregate", "聚合")
        itr_keys = ("iterate", "遍历")
        is_wrapper = any(k in group for k in agg_keys + itr_keys)
        if not is_wrapper:
            return group, {}
        agg_cols = {}
        itr_cols = {}
        for k in agg_keys:
            if k in group and isinstance(group[k], dict):
                agg_cols = group[k]
                break
        for k in itr_keys:
            if k in group and isinstance(group[k], dict):
                itr_cols = group[k]
                break
        return agg_cols, itr_cols

    def _build_aggregate_condition(self, col, values, eval_df, y_true_dict, y_pred_dict):
        """构造单个聚合列的条件。

        始终返回二元组 (condition, part)；通配或无效时返回 (None, None)，
        表示该列不参与过滤。调用方据此跳过该列。
        """
        if self._is_wildcard_values(values):
            # 聚合字段里的通配表示"不过滤该列"(全部合在一起)
            return None, None
        if not (isinstance(values, list) and col in eval_df.columns):
            return None, None

        part = f"{col}={'_'.join(map(str, values))}"
        if col in y_true_dict or col in y_pred_dict:
            condition = f"{col} in {values}" if len(values) > 1 else f"{col} == {values[0]}"
        else:
            val2id = self._feature_val2id(col)
            mapped = [val2id.get(v) for v in values]
            condition = f"{col} in {mapped}" if len(mapped) > 1 else f"{col} == {mapped[0]}"
        return condition, part

    def _resolve_iterate_values(self, col, values, eval_df, y_true_dict, y_pred_dict):
        """解析一个遍历列的待遍历取值列表，返回 [(filter_value, display_value), ...]。

        通配(None/[]/"*")展开为该列在 eval_df 中全部去重取值；显式值列表逐个遍历。
        """
        if col not in eval_df.columns:
            return []

        if self._is_wildcard_values(values):
            uniq = eval_df[col].dropna().unique()
            pairs = []
            for v in sorted(uniq):
                filter_v = v
                display = self._fmt_display_value(v)
                if col not in y_true_dict and col not in y_pred_dict:
                    id2val = self._feature_id2val(col)
                    try:
                        display = id2val.get(int(display), display)
                    except (TypeError, ValueError):
                        pass
                pairs.append((filter_v, display))
            return pairs

        if not isinstance(values, list):
            return []

        pairs = []
        for v in values:
            if col in y_true_dict or col in y_pred_dict:
                filter_v = v
            else:
                val2id = self._feature_val2id(col)
                filter_v = val2id.get(v, v)
            pairs.append((filter_v, self._fmt_display_value(v)))
        return pairs

    def _expand_group_to_subgroups(self, group, eval_df, y_true_dict, y_pred_dict):
        """将一个 metric_group_cols 条目展开成若干 (query_conditions, group_name_parts, subgroup_df)。

        每个条目分为聚合字段与遍历字段：
        - 聚合字段：多个值合并在一个集合里过滤(与语义)，如 dsp_id=[3,49] 视为一组；
        - 遍历字段：每个值单独展开成独立子组，如 dsp_id=['*']/['2','3'] 遍历；多个遍历列取笛卡尔积；
        - 不写 aggregate/iterate 时整条默认为聚合字段(向后兼容)。
        """
        agg_cols, itr_cols = self._split_group_entry(group)

        agg_conditions = []
        agg_parts = []
        for col, values in agg_cols.items():
            cond, part = self._build_aggregate_condition(col, values, eval_df, y_true_dict, y_pred_dict)
            if cond is None:
                continue
            agg_conditions.append(cond)
            agg_parts.append(part)

        # 解析所有遍历列
        itr_col_names = []
        itr_value_sets = []  # list of list[(filter_value, display_value)]
        for col, values in itr_cols.items():
            pairs = self._resolve_iterate_values(col, values, eval_df, y_true_dict, y_pred_dict)
            if not pairs:
                continue
            itr_col_names.append(col)
            itr_value_sets.append(pairs)

        if not agg_conditions and not itr_col_names:
            return []

        if not itr_col_names:
            # 纯聚合：单一子组
            if not agg_conditions:
                return []
            combined_query = " & ".join(agg_conditions)
            return [(agg_conditions, agg_parts, eval_df.query(combined_query, engine='python'))]

        # 聚合条件 + 遍历列笛卡尔积
        subgroups = []
        for combo in itertools.product(*itr_value_sets):
            conditions = list(agg_conditions)
            parts = list(agg_parts)
            for col, (filter_v, display) in zip(itr_col_names, combo):
                parts.append(f"{col}={display}")
                conditions.append(f"{col} == {self._query_literal(filter_v)}")
            subgroup_df = eval_df.query(" & ".join(conditions), engine='python')
            subgroups.append((conditions, parts, subgroup_df))

        return subgroups

    @staticmethod
    def _save_monitor_file(label_name, results):
        """
        保存离线指标到monitor文件
        :param results: 离线指标字典
        """
        monitor_csv_path = PATH_CONFIG.monitor_csv_path

        # 转换为 DataFrame, 外层键变为行索引
        monitor_df = pd.DataFrame.from_dict(results, orient='index')

        # 将行索引转为普通列，并指定列名为 'scenario'
        monitor_df = monitor_df.reset_index().rename(columns={'index': 'scenario'})

        monitor_df['y_true'] = label_name
        if os.path.exists(monitor_csv_path):
            existing_df = pd.read_csv(monitor_csv_path)
            existing_df = existing_df[existing_df['y_true'] != label_name]
            final_df = pd.concat([existing_df, monitor_df], ignore_index=True)
        else:
            final_df = monitor_df

        # 保存为 CSV，保留6位小数
        final_df.to_csv(monitor_csv_path, index=False, float_format='%.6f')

    def _save_result_file(self, results):
        target_path = self.cfg.get('result_file_path') or PATH_CONFIG.result_file_path
        pairs = []
        for scene, sub in results.items():
            for k, v in sub.items():
                if not isinstance(v, numbers.Number):
                    logging.warning("save_result_file skip %s of %s because it is not a number", k, scene)
                    continue
                if scene == "global":
                    pairs.append(f"{k}:{v}")
                else:
                    pairs.append(f"{k}-{scene}:{v}")

        line = ";".join(pairs)

        with open(target_path, "w", encoding="utf-8") as f:
            f.write(line)

    def _calculate_metrics(self, eval_df, dataset_name=""):
        """内部计算方法"""
        results = {}
        for metric in self.metrics:
            tag = metric['type']
            start_time = time.time()
            func = self.evaluate_func_registry.get(tag)
            if not func:
                logging.warning("[%s-%s] skip metric not supported", dataset_name, tag)
                continue

            config = metric.get('config', {})
            try:
                value = func(
                    eval_df=eval_df,
                    y_true_key=self.y_true_key,
                    y_pred_key=self.y_pred_key,
                    extra_label_keys=self.extra_label_keys,
                    extra_pred_keys=self.extra_pred_keys,
                    **config
                )
                results[metric.get('name', tag)] = round(value, 5) if isinstance(value, float) else value
            except Exception as e:
                logging.warning("[%s-%s] metric calc failed: %s", dataset_name, tag, str(e), exc_info=True)
                results[metric.get('name', tag)] = None
            end_time = time.time()
            if self.print_detail_log:
                logging.info('finished calculation of metrics %s of %s, cost: %.2f s, value: %s', tag, dataset_name,
                             end_time - start_time, results.get(metric.get('name', tag)))
        return results

    @staticmethod
    def _format_result_to_table(data):
        all_groups = data.copy()
        result = "\n"
        metrics_names = list(all_groups['global'].keys())

        def format_value(value):
            if value is None:
                return "nan"
            elif isinstance(value, float):
                return f"{value:.6f}"
            else:
                return str(value)

        # 计算最大宽度
        max_widths = {name: len(name) for name in metrics_names}
        max_widths['group'] = max([len(key) for key in all_groups] + [len('group')])
        for _, metrics in all_groups.items():
            for name in metrics_names:
                value = metrics.get(name)
                formatted = format_value(value)
                max_widths[name] = max(max_widths[name], len(formatted))

        header_parts = []
        for name in ['group'] + metrics_names:
            width = max_widths['group'] if name == 'group' else max_widths[name]
            header_parts.append(f"{name:<{width}}" if name == 'group' else f"{name:>{width}}")
        header_line = "  ".join(header_parts)

        line_parts = [f"{'-' * max_widths['group']}"] + [f"{'-' * max_widths[name]}" for name in metrics_names]
        separator_line = "-" * (len("  ".join(line_parts)))

        result += header_line + "\n"
        result += separator_line + "\n"

        if 'global' in all_groups:
            global_metrics = all_groups.pop('global')
            row_parts = [f"{'global':<{max_widths['group']}}"]
            for name in metrics_names:
                value = global_metrics.get(name)
                formatted = format_value(value)
                row_parts.append(f"{formatted:>{max_widths[name]}}")
            result += "  ".join(row_parts) + "\n"
            result += separator_line + "\n"

        for group, metrics in all_groups.items():
            row_parts = [f"{group:<{max_widths['group']}}"]
            for name in metrics_names:
                value = metrics.get(name)
                formatted = format_value(value)
                row_parts.append(f"{formatted:>{max_widths[name]}}")
            result += "  ".join(row_parts) + "\n"

        return result

    def save_evaluator_file(self, dictionary, group_name):
        """
        保存模型输出或者label到制定文件
        :param dictionary: 地址
        group_name: 保存的内容
        """
        def save_file(base_path, dictionary, group_name, key):
            # 确保目录存在
            if not os.path.exists(base_path):
                os.makedirs(base_path)

            file_path = os.path.join(base_path, f'{key}_{group_name}.npy')

            with open(file_path, 'wb') as file:
                value = dictionary[key].values
                # 保留数据
                np.save(file, value)

                logging.info(f'{key}_{group_name}_histogram')

        model_id = str(self.model_id)
        date = str(self.date)

        base_path = os.path.join(*["/opt/huawei/dataset/dataDir/outputfiles", model_id, "analysis", date])

        save_file(base_path, dictionary, group_name, self.y_true_key)
        save_file(base_path, dictionary, group_name, self.y_pred_key)

        # save_evaluator开启时，同时保存该Evaluator显式依赖的额外label/pred。
        saved_keys = {self.y_true_key, self.y_pred_key}
        for key in list(self.extra_label_keys.values()) + list(self.extra_pred_keys.values()):
            if key in dictionary.columns and key not in saved_keys:
                save_file(base_path, dictionary, group_name, key)
                saved_keys.add(key)
