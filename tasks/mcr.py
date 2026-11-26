import json
import logging
import os.path
from collections import defaultdict

import pandas as pd

from tasks.abstract_task import AbstractTask
from utils.config.constants import CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP
from utils.dfx import get_input_features_from_config
from utils.easydict import EasyDict
from utils.global_variables import PATH_CONFIG
from utils.logger import log_dataframe
from utils.math import weird_division


class Mcr(AbstractTask):
    step = 'mcr'

    def __init__(self, cfg: EasyDict = None):
        """
        初始化Mcr任务
        :param cfg: EasyDict, 配置项
        """
        super().__init__()
        self.cfg = cfg
        self.dependent_task = None

    def run(self) -> None:
        """
        实现任务执行全流程
        :return: None
        """
        logging.info("Start to calculate feature importance by mcr.")

        # 获取配置项
        iteration_num = self.cfg.get('iteration_num', 3)
        metric_names = self.cfg.get("metric_names", ['auc', 'logloss'])
        excluded_features = self.cfg.get("excluded_features", [])
        scenario_weighted_conf = self.cfg.get("scenario_weighted_conf", {})

        # 读取当前的离线指标作为对比基线
        monitor_csv_path = PATH_CONFIG.monitor_csv_path
        base_metrics_full = pd.read_csv(monitor_csv_path)
        base_metrics_by_y_true = {
            y_true: df.set_index('scenario').sort_index()
            for y_true, df in base_metrics_full.groupby('y_true')
        }

        weighted_diff_metric_dict = defaultdict(dict)
        scenario_diff_metric_dict = defaultdict(lambda: defaultdict(dict))
        input_features = get_input_features_from_config()
        for shuffle_feature in input_features:
            feature = shuffle_feature.replace(ACTUAL_CROSS_SEP, CONFIG_CROSS_SEP)  # 将特征名还原为配置的特征名
            if feature in excluded_features:
                continue

            logging.info("Start to shuffle: %s for calculating feature importance by mcr.", feature)

            # 计算打散后的离线指标
            metrics_df_list = []
            for _ in range(iteration_num):
                _ = self.dependent_task.run_custom_eval(shuffle_feature=shuffle_feature)

                monitor_csv_path = PATH_CONFIG.monitor_csv_path
                metrics_df = pd.read_csv(monitor_csv_path)
                metrics_df_list.append(metrics_df)

            metrics_df = pd.concat(metrics_df_list, ignore_index=True)

            for y_true_name, base_metrics_df in base_metrics_by_y_true.items():
                # 筛选当前 y_true 的 baseline 和 shuffle 结果
                base_metrics_df = base_metrics_df[metric_names]  # 只保留指标列

                curr_metrics = metrics_df[metrics_df['y_true'] == y_true_name].copy()
                if curr_metrics.empty:
                    continue

                # 按 scenario 平均
                curr_metrics = curr_metrics.groupby('scenario', as_index=False)[metric_names].mean()
                curr_metrics = curr_metrics.set_index('scenario').sort_index()

                # 对齐索引
                common_idx = base_metrics_df.index.intersection(curr_metrics.index)
                if common_idx.empty:
                    continue
                base_sub = base_metrics_df.loc[common_idx]
                curr_sub = curr_metrics.loc[common_idx]

                # 计算打散后的离线指标与基线指标差值
                diff_metrics_df = base_sub - curr_sub
                diff_metrics_df = diff_metrics_df.reset_index().rename(columns={'index': 'scenario'})
                scenarios = list(diff_metrics_df['scenario'])

                # 权重归一化（支持 per y_true 配置）
                raw_weights = scenario_weighted_conf.get(y_true_name, {})
                normalized_scenario_weighted_conf = self.normalize_scenario_weighted_conf(raw_weights, scenarios)
                diff_metrics_df['weight'] = (diff_metrics_df['scenario'].map(normalized_scenario_weighted_conf)
                                             .fillna(0.0))

                # 记录场景加权后的指标变化（带 y_true 前缀或分组）
                for metric_name in metric_names:
                    weighted_diff_metric = (diff_metrics_df[metric_name] * diff_metrics_df['weight']).sum()
                    key = f"{y_true_name}__{feature}"
                    weighted_diff_metric_dict[key][metric_name] = weighted_diff_metric
                    log_dataframe(f"The weighted difference metric after shuffling - {feature}", diff_metrics_df)

                # 记录每个场景的指标变化（按 y_true 分组）
                for _, row in diff_metrics_df.iterrows():
                    scenario = row['scenario']
                    scenario_diff_metric_dict[y_true_name][scenario][feature] = {mn: row[mn] for mn in metric_names}

        # 保存加权结果：按 y_true 拆成多个文件
        base_dir = os.path.dirname(PATH_CONFIG.mcr_feature_importance_csv_path)
        base_name = os.path.splitext(os.path.basename(PATH_CONFIG.mcr_feature_importance_csv_path))[0]

        # 从 weighted_diff_metric_dict 中按 y_true 分组
        grouped_by_y_true = defaultdict(dict)
        for key, metrics in weighted_diff_metric_dict.items():
            y_true, feature = key.split('__', 1)
            grouped_by_y_true[y_true][feature] = metrics

        # 保存场景加权后的特征重要性
        for y_true_name, feat_dict in grouped_by_y_true.items():
            path = os.path.join(base_dir, f"{base_name}_{y_true_name}.csv")
            self.save_feature_importance(path, feat_dict, f'scenario-weighted-{y_true_name}')

        # 保存每个场景的特征重要性（已有 scenario_diff_metric_dict[y_true][scenario]）
        feature_importance_base = os.path.join(base_dir, 'feature_importance')
        for y_true_name, scenario_dict in scenario_diff_metric_dict.items():
            y_true_dir = os.path.join(feature_importance_base, y_true_name)
            os.makedirs(y_true_dir, exist_ok=True)
            for scenario, feat_dict in scenario_dict.items():
                path = os.path.join(y_true_dir, f"{scenario}.csv")
                self.save_feature_importance(path, feat_dict, scenario)

    @staticmethod
    def normalize_scenario_weighted_conf(scenario_weighted_conf, scenarios):
        """
        归一化场景加权配置
        :param scenario_weighted_conf: 场景加权配置
        :param scenarios: 所有场景列表
        :return: 归一化后的场景加权配置
        """
        if not scenarios:
            raise ValueError("No offline metrics for any scenarios have been calculated. Please check!")

        diff_scenarios = sorted(set(scenario_weighted_conf.keys()).difference(set(scenarios)))
        if diff_scenarios:
            raise ValueError(f"The {diff_scenarios} scenarios do not exist. Please check!")

        # 如果没有配置场景加权，则默认各个场景平均加权
        if not scenario_weighted_conf:
            scenario_weighted_conf = {scenario: 1 / len(scenarios) for scenario in scenarios}

        # 计算所有值的总和
        weight_sum = sum(scenario_weighted_conf.values()) or len(scenario_weighted_conf)

        # 归一化
        normalized_scenario_weighted_conf = {
            scenario: weird_division(weight, weight_sum)
            for scenario, weight in scenario_weighted_conf.items()
        }

        # 打印日志，设置缩进为4个空格
        logging.info("normalized scenario weighted conf: %s.", json.dumps(normalized_scenario_weighted_conf, indent=4))

        return normalized_scenario_weighted_conf

    @staticmethod
    def save_feature_importance(saving_csv_path, diff_metric_dict, scenario):
        """
        保存特征重要性数据
        :param saving_csv_path: 保存CSV文件路径
        :param diff_metric_dict: 特征shuffle前后指标变化字典
        :param scenario: 场景名称
        """
        if not diff_metric_dict:
            logging.warning("The diff metric dict is null when saving feature importance!")
            return

        diff_metric_df = pd.DataFrame.from_dict(diff_metric_dict, orient='index')
        diff_metric_df = diff_metric_df.reset_index().rename(columns={'index': 'feature_name'})
        sorted_column = diff_metric_df.columns[1]  # 按照下标为1的列排序
        diff_metric_df = diff_metric_df.sort_values(by=sorted_column, ascending=False)
        diff_metric_df = diff_metric_df.reset_index(drop=True)
        diff_metric_df.to_csv(saving_csv_path, index=False, float_format='%.6f')

        log_dataframe(f"MCR feature importance - {scenario}", diff_metric_df)
