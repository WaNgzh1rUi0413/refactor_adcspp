import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from inputs.dataset_builder import DatasetBuilder
from .abstract_task import AbstractTask
from utils.easydict import EasyDict
from .generation_train import FLOW_RUNTIME_CACHE

from utils.path_utils import expand_path_vars, resolve_output_path, ensure_parent_dir, add_sim_timestamp_column
from utils.data_conversion import ds_to_df, df_to_tfrecord, df_to_jsonl
from utils.evaluation import evaluate_distributions, evaluate_ranking_metrics, _DEFAULT_GENERATIVE_METRICS
from utils.id_conversion import convert_id_index_to_real, build_reverse_map


class GenerationPredict(AbstractTask):
    step = "generation_predict"
    self_managed = True

    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def _merge_cfg(base_cfg, override_cfg):
        base = dict(base_cfg) if base_cfg is not None else {}
        if override_cfg is not None:
            base.update(dict(override_cfg))
        return EasyDict(base)

    @staticmethod
    def _pick_eval_df(test_df, valid_df, real_df):
        if test_df is not None:
            return "test", test_df
        if valid_df is not None:
            return "valid", valid_df
        raise ValueError("No test or valid dataset available for evaluation")

    def _load_splits(self, input_cfg, schema):
        input_cfg.schema = schema
        dataset = DatasetBuilder.build(input_cfg)
        try:
            datasets = dataset.build(["train", "valid", "test"])
        except ValueError as exc:
            msg = str(exc).lower()
            if "split=test" not in msg:
                raise
            logging.info("Test split not found, fallback to [train, valid]: %s", exc)
            datasets = dataset.build(["train", "valid"])

        real_df = datasets[0]
        valid_df: Optional[object] = None
        test_df: Optional[object] = None
        if len(datasets) > 1 and len(datasets[1]) > 0:
            valid_df = datasets[1]
        if len(datasets) > 2 and len(datasets[2]) > 0:
            test_df = datasets[2]
        return real_df, valid_df, test_df

    def run(self) -> None:
        train_cfg = FLOW_RUNTIME_CACHE.get("cfg")
        model = FLOW_RUNTIME_CACHE.get("model")
        real_df = FLOW_RUNTIME_CACHE.get("train_df")
        valid_df = FLOW_RUNTIME_CACHE.get("valid_ds")
        test_df = FLOW_RUNTIME_CACHE.get("test_ds")

        if valid_df is not None and hasattr(valid_df, "element_spec"):
            valid_df = ds_to_df(valid_df.take(100_000))
        if test_df is not None and hasattr(test_df, "element_spec"):
            test_df = ds_to_df(test_df.take(100_000))

        if model is None:
            raise ValueError("GenerationPredict requires GenerationTrain to run first in the same pipeline run")
        train_input = train_cfg.input if train_cfg is not None and train_cfg.get("input") else None
        train_output = train_cfg.output if train_cfg is not None and train_cfg.get("output") else None
        input_cfg = self._merge_cfg(train_input, self.cfg.get("input"))
        output_cfg = self._merge_cfg(train_output, self.cfg.get("output"))
        schema = self.cfg.get("schema") or (train_cfg.schema if train_cfg is not None else None)

        if not input_cfg or not output_cfg or schema is None:
            raise ValueError("GenerationPredict requires input/output/schema or a preceding GenerationTrain config")

        if real_df is None and valid_df is None and test_df is None:
            if not input_cfg.get("type"):
                input_cfg.type = "TFRecordDataset"
            real_df, valid_df, test_df = self._load_splits(input_cfg, schema)
        elif real_df is None:
            logging.info("train_df not cached, using valid/test for evaluation")

        n_gen = int(self.cfg.n_gen)

        # 支持条件生成
        gen_conditions = self.cfg.get("conditions", None)
        gen_guidance_scale = self.cfg.get("guidance_scale", None)
        gen_df = model.generate(n=n_gen, conditions=gen_conditions, guidance_scale=gen_guidance_scale)

        output_dir = Path(expand_path_vars(input_cfg.get("output_dir", "output")))
        output_dir.mkdir(parents=True, exist_ok=True)

        generated_csv = resolve_output_path(output_dir, output_cfg.generated_csv)
        logging.info("Output config: %s", dict(output_cfg))
        logging.info("Output dir: %s", output_dir)
        logging.info("Generated csv path: %s", generated_csv)
        ensure_parent_dir(generated_csv)

        eval_name, eval_df = self._pick_eval_df(test_df, valid_df, real_df)
        logging.info("Evaluation dataset split: %s (rows=%d)", eval_name, len(eval_df))

        if "slot_id" in eval_df.columns:
            slot_vc = eval_df["slot_id"].value_counts()
            total = len(eval_df)
            logging.info(f"[EVAL_DEBUG] Evaluation set slot_id distribution (split={eval_name}, total={total}):")
            logging.info(f"[EVAL_DEBUG] slot_id top-10: {dict(slot_vc.head(10))}")
            for sid, cnt in slot_vc.head(5).items():
                logging.info(f"[EVAL_DEBUG]   slot_id='{sid}': count={cnt}, ratio={cnt/total:.4f}")

        eval_cols = [col for col in gen_df.columns if col in eval_df.columns]
        eval_metrics = self.cfg.get("metrics") or _DEFAULT_GENERATIVE_METRICS
        results_df = evaluate_distributions(eval_df, gen_df, eval_cols, metrics=eval_metrics)
        logging.info("Distribution evaluation results:\n%s", results_df.to_string(index=False))

        topk = self.cfg.get("topk", 20)
        logging.info("Using topk=%s for ranking evaluation", topk)

        # 构建 reverse_map 用于将 index 转为真实 string
        feature_map_path = expand_path_vars(input_cfg.get("feature_map_path", ""))
        reverse_map = {}
        if feature_map_path and os.path.exists(feature_map_path):
            try:
                reverse_map = build_reverse_map(feature_map_path)
                logging.info("Built reverse_map for %d fields", len(reverse_map))
            except Exception as e:
                logging.warning("Failed to build reverse_map: %s", e)

        high_cardinality_exclude = {"request_id", "adid", "auid"}
        # 初始化空列表
        ranking_cols = []
        # 使用 for 循环替代推导式
        for col in eval_cols:
            if col in high_cardinality_exclude:
                continue
            if col not in eval_df.columns or col not in gen_df.columns:
                continue
            if eval_df[col].nunique() <= 1:
                continue
            ranking_cols.append(col)

        for rank_col in ranking_cols:
            topk_csv_path = os.path.join(os.path.dirname(generated_csv), f"{rank_col}_topk_exposure.csv")
            ranking_results = evaluate_ranking_metrics(
                eval_df, gen_df, id_col=rank_col, k=topk,
                reverse_map=reverse_map, output_path=topk_csv_path
            )
            if ranking_results:
                logging.info("%s ranking evaluation results: %s", rank_col, ranking_results)
                for key, value in ranking_results.items():
                    results_df[key] = value

        eval_results_name = output_cfg.get("eval_results_csv", "eval_distribution_results.csv")
        eval_results_path = resolve_output_path(output_dir, eval_results_name)
        ensure_parent_dir(eval_results_path)
        results_df.to_csv(eval_results_path, index=False, encoding="utf-8-sig")
        logging.info("Saved distribution evaluation results to %s", os.path.abspath(eval_results_path))

        feature_map_path = expand_path_vars(input_cfg.get("feature_map_path", ""))
        gen_df = convert_id_index_to_real(gen_df, feature_map_path)

        # 使用 add_sim_timestamp_column 完成 pt_h → simTimestamp 转换（含小时均匀分布）
        gen_df = add_sim_timestamp_column(gen_df)

        gen_df.to_csv(generated_csv, index=False, encoding="utf-8-sig")
        file_exists = os.path.exists(generated_csv)
        file_size = os.path.getsize(generated_csv) if file_exists else 0
        logging.info("File exists after save: %s, size: %d bytes", file_exists, file_size)
        logging.info("Saved generated data to %s", os.path.abspath(generated_csv))

        save_tfrecord = output_cfg.get("save_tfrecord", True)
        if save_tfrecord:
            tfrecord_path = str(generated_csv).replace(".csv", ".tfrecord.gz")
            gen_df_to_save = gen_df.copy()
            for col in gen_df_to_save.columns:
                gen_df_to_save[col] = gen_df_to_save[col].astype(str)
            df_to_tfrecord(gen_df_to_save, tfrecord_path, list(gen_df_to_save.columns))
            logging.info("Saved TFRecord to %s", tfrecord_path)

        save_json = output_cfg.get("save_json", True)
        if save_json:
            json_path = str(generated_csv).replace(".csv", ".json")
            df_to_jsonl(gen_df, json_path)
            logging.info("Saved JSON to %s", json_path)
