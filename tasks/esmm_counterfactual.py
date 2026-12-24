"""Pipeline task for ESMM counterfactual slot attribution & Shapley comparison."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import tensorflow as tf

from utils import global_variables as gv
from utils.config import constants
from utils.easydict import EasyDict
from utils.esmm_attribution_eval import (
    ESMMCounterfactualEvaluator,
    compare_with_attribution_shapley,
)
from utils.global_variables import IS_MTP, PATH_CONFIG
from .abstract_task import AbstractTask


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and (obj != obj):
        return None
    return obj


class ESMMCounterfactualTask(AbstractTask):
    """Run counterfactual slot attribution on ESMM, decode real slot_ids via featureMap,
    output ``slot_id -> score`` results, and optionally compare against attribution Shapley."""

    step = "esmm_counterfactual"

    def __init__(
        self,
        cfg: Optional[EasyDict] = None,
        model: Optional[tf.keras.Model] = None,
        test_dataset: Optional[tf.data.Dataset] = None,
    ):
        super().__init__()
        self.cfg = cfg or EasyDict()
        self.model = model
        self.test_dataset = test_dataset
        self.results: Optional[Dict[str, Any]] = None

    def _resolve_output_dir(self) -> Path:
        configured = self.cfg.get("output_dir")
        if configured:
            out_dir = Path(configured)
        elif IS_MTP:
            out_dir = Path(PATH_CONFIG.monitor_csv_path).parent
        else:
            out_dir = Path(constants.LOCAL_OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _resolve_featuremap_path(self) -> Optional[str]:
        root_cfg = getattr(gv, "TOTAL_CONFIG", None) or {}
        model_cfg = root_cfg.get("model", {}) or {}
        raw_path = (
            self.cfg.get("featuremap_path")
            or model_cfg.get("featuremap_path")
        )
        if not raw_path:
            return None
        path_str = str(raw_path)
        if "$dataDir" in path_str:
            out_dir = Path(self.cfg.get("output_dir") or constants.LOCAL_OUTPUT_DIR)
            path_str = path_str.replace("$dataDir", str(out_dir.parent))
        return path_str

    def _maybe_load_model_weights(self) -> None:
        if self.model is None:
            model_path = self.cfg.get("model_path")
            if model_path and os.path.exists(model_path):
                logging.info("Loading ESMM SavedModel from %s", model_path)
                self.model = tf.keras.models.load_model(model_path, compile=False)
                return
            raise ValueError("ESMMCounterfactualTask requires a model instance or valid model_path.")

        weights_path = self.cfg.get("weights_path")
        if weights_path and os.path.exists(weights_path):
            logging.info("Loading ESMM weights from %s", weights_path)
            self.model.load_weights(weights_path)

    def run(self) -> None:
        self._maybe_load_model_weights()
        if self.test_dataset is None:
            raise ValueError("ESMMCounterfactualTask requires `test_dataset` to be set.")

        featuremap_path = self._resolve_featuremap_path()
        bypass_calibration = bool(self.cfg.get("bypass_calibration", True))
        evaluator = ESMMCounterfactualEvaluator(
            model=self.model,
            click_slot_seq_name=self.cfg.get("click_slot_seq_name"),
            click_ts_seq_name=self.cfg.get("click_ts_seq_name"),
            current_slot_name=self.cfg.get("current_slot_name"),
            featuremap_path=featuremap_path,
            bypass_calibration=bypass_calibration,
            inference_batch_size=int(self.cfg.get("inference_batch_size", 1024)),
            seed=int(self.cfg.get("seed", 42)),
        )

        modes = self.cfg.get("modes", ["loo", "replace", "shapley"])
        max_batches = self.cfg.get("max_batches")
        num_permutations = int(self.cfg.get("num_permutations", 8))
        num_replace_samples = int(self.cfg.get("num_replace_samples", 5))
        target_slot_ids = self.cfg.get("target_slot_ids")

        eval_res = evaluator.evaluate_dataset(
            dataset=self.test_dataset,
            max_batches=int(max_batches) if max_batches is not None else None,
            modes=modes,
            num_permutations=num_permutations,
            num_replace_samples=num_replace_samples,
            target_slot_ids=target_slot_ids,
            ctr_label_name=self.cfg.get("ctr_label"),
            conversion_label_name=self.cfg.get("conversion_label"),
        )
        slot_summary = eval_res["slot_summary"]
        global_stats = eval_res["global_stats"]

        output_score_col = self.cfg.get("output_score_col", "esmm_total_shapley")
        slot_outputs = evaluator.extract_slot_output_map(slot_summary, score_col=output_score_col)

        comparison = None
        attr_path = self.cfg.get("attribution_shapley_path")
        if attr_path and os.path.exists(attr_path):
            comparison = compare_with_attribution_shapley(
                esmm_slot_df=slot_summary,
                attribution_shapley=attr_path,
                esmm_score_cols=self.cfg.get("compare_score_cols"),
                slot_col=self.cfg.get("attribution_slot_col", "slot_id"),
                attr_value_col=self.cfg.get("attribution_value_col", "shapley_value"),
                top_k_list=self.cfg.get("top_k_list", [5, 10, 20]),
                num_buckets=int(self.cfg.get("num_buckets", 5)),
            )
            if not comparison["merged_df"].empty:
                slot_summary = comparison["merged_df"]
        elif attr_path:
            logging.warning(
                "Configured attribution_shapley_path not found: %s. Skipping comparison.",
                attr_path,
            )

        out_dir = self._resolve_output_dir()
        slot_output_csv_name = self.cfg.get("slot_output_csv", "esmm_slot_output.csv")
        slot_output_json_name = self.cfg.get("slot_output_json", "esmm_slot_output.json")
        csv_name = self.cfg.get("slot_summary_csv", "esmm_slot_counterfactual.csv")
        report_name = self.cfg.get("report_json", "esmm_counterfactual_report.json")

        slot_output_csv_path = out_dir / slot_output_csv_name
        slot_output_json_path = out_dir / slot_output_json_name
        csv_path = out_dir / csv_name
        report_path = out_dir / report_name

        # 1. Clean 2-column "slot_id -> output_score" table & JSON map for direct comparison
        pair_df = pd.DataFrame(
            [{"slot_id": k, "output_value": v} for k, v in slot_outputs.items()],
            columns=["slot_id", "output_value"],
        )
        pair_df.to_csv(slot_output_csv_path, index=False)
        slot_output_json_path.write_text(
            json.dumps(_json_safe(slot_outputs), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # 2. Full counterfactual breakdown CSV (with decoded real slot_ids)
        slot_summary.to_csv(csv_path, index=False)

        # 3. Full JSON report
        report_payload = {
            "featuremap_path": featuremap_path,
            "output_score_col": output_score_col,
            "global_stats": global_stats,
            "slot_outputs": slot_outputs,
            "comparison": (
                {
                    "aligned_slot_count": comparison["aligned_slot_count"],
                    "coverage_vs_attribution": comparison["coverage_vs_attribution"],
                    "metrics_by_column": comparison["metrics_by_column"],
                }
                if comparison is not None
                else None
            ),
            "output_files": {
                "slot_output_csv": str(slot_output_csv_path),
                "slot_output_json": str(slot_output_json_path),
                "slot_summary_csv": str(csv_path),
                "report_json": str(report_path),
            },
        }
        report_path.write_text(
            json.dumps(_json_safe(report_payload), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        preview_items = list(slot_outputs.items())[:10]
        logging.info(
            "ESMM slot outputs (%s, top %d): %s",
            output_score_col,
            len(preview_items),
            ", ".join(f"{s}: {v:.6f}" for s, v in preview_items),
        )
        logging.info(
            "ESMM counterfactual files saved: slot_output_csv=%s, slot_output_json=%s, summary_csv=%s, report=%s",
            slot_output_csv_path,
            slot_output_json_path,
            csv_path,
            report_path,
        )

        self.results = {
            "slot_outputs": slot_outputs,
            "slot_summary": slot_summary,
            "global_stats": global_stats,
            "comparison": comparison,
            "output_files": report_payload["output_files"],
        }
