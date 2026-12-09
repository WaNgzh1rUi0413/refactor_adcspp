import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import math

from inputs.adcsp.tfrecord_adapter import AdCSPPTFRecordAdapter
from tasks.adcsp_flow import (
    AdCSPPFlowEvaluateTask,
    AdCSPPFlowGenerateTask,
    AdCSPPFlowPredictTask,
    AdCSPPFlowTrainTask,
)
from utils.easydict import EasyDict


def batch():
    features = {
        "auid": np.array(["u1", "u2"]),
        "slot_id": np.array(["slot_a", "slot_b"]),
        "logid": np.array([100, 101]),
        "auid_ctr_90d": np.array([0.1, 0.2], dtype=np.float32),
        "auid_hwdsp_clk_slotid_seq_time_365d": np.array([["slot_a"], ["slot_b"]]),
    }
    labels = {"label": np.array([1.0, 0.0]), "label_keyaction": np.array([1.0, 0.0])}
    return features, labels


class AdCSPPFlowTaskTest(unittest.TestCase):
    def test_tfrecord_adapter_builds_model_example(self):
        features, labels = batch()
        schema = {
            "user_id_field": "auid",
            "static_numeric_fields": ["auid_ctr_90d"],
            "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
            "context_categorical_fields": ["slot_id", "slot_form", "creativetype"],
            "context_numeric_fields": ["slot_quality_score"],
            "labels": {"click": "label", "conversion": "label_keyaction"},
            "event_timestamp_field": "logid",
        }
        example = AdCSPPTFRecordAdapter(feature_schema=schema).example(features, labels, 0, feature_config=schema)
        self.assertEqual(example.state.user_id, "u1")
        self.assertEqual(example.context.slot_id, "slot_a")
        self.assertEqual(example.state.sequence_features["auid_hwdsp_clk_slotid_seq_time_365d"], ["slot_a"])
        self.assertEqual(example.is_click, 1.0)

    def test_tfrecord_adapter_matches_production_schema_and_labels(self):
        features = {
            "auid": np.array(["u1"]),
            "slot_id": np.array(["s6711"]),
            "auid_ctr_90d": np.array([0.12], dtype=np.float32),
            "rt_auid_click_advertiser_list_7d": np.array([["adv1", ""]]),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([["old_slot", ""]]),
            "slot_form": np.array(["feed"]),
            "creativetype": np.array(["video"]),
            "logid": np.array(["20261001101156017206704654853"]),
        }
        labels = {"label": np.array([1.0]), "label_keyaction": np.array([0.0])}
        example = AdCSPPTFRecordAdapter().example(features, labels, 0)
        self.assertEqual(example.state.user_id, "u1")
        self.assertEqual(example.context.slot_id, "s6711")
        self.assertLess(example.context.event_timestamp, 2**63)
        self.assertGreater(example.context.event_timestamp, 0)
        self.assertEqual(example.context.features["slot_form"], "feed")
        self.assertAlmostEqual(example.state.dynamic_features["auid_ctr_90d"], 0.12, places=6)
        self.assertEqual(example.state.sequence_features["auid_hwdsp_clk_slotid_seq_time_365d"], ["old_slot"])
        self.assertEqual(example.is_click, 1.0)
        self.assertEqual(example.is_conversion, 0.0)

    def test_flow_train_and_predict_use_platform_dataset(self):
        features, labels = batch()
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(2)
        with tempfile.TemporaryDirectory(prefix="adcsp_flow_train_") as directory:
            checkpoint_path = Path(directory) / "model.weights.h5"
            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(checkpoint_path),
                "epochs": 1,
                "model": {"latent_dim": 16, "static_dim": 16, "context_dim": 16, "hidden_dim": 8},
            }))
            train.train_dataset = dataset
            train.run()
            self.assertTrue(checkpoint_path.exists())
            prior_path = checkpoint_path.with_name("adcsp_flow_prior.json")
            self.assertTrue(prior_path.exists())

            predict = AdCSPPFlowPredictTask(EasyDict({
                "type": "AdCSPPFlowPredictTask",
                "checkpoint_path": str(checkpoint_path),
                "model": {"latent_dim": 16, "static_dim": 16, "context_dim": 16, "hidden_dim": 8},
            }))
            predict.test_dataset = dataset
            predict.run()
            self.assertEqual(len(predict.results["pred_click_probability"]), 2)
            self.assertEqual(len(predict.results["pred_conversion_probability"]), 2)
            for key in ("pred_click_probability", "pred_conversion_probability"):
                self.assertTrue(all(math.isfinite(value) for value in predict.results[key]))
                self.assertTrue(all(0.0 <= value <= 1.0 for value in predict.results[key]))

            generate = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(checkpoint_path),
                "flow_prior_path": str(prior_path),
                "generate_new_contexts": True,
                "num_steps": 3,
                "sample": False,
                "model": {"latent_dim": 16, "static_dim": 16, "context_dim": 16, "hidden_dim": 8},
            }))
            generate.generate_dataset = dataset
            generate.run()
            self.assertEqual(generate.result["user_count"], 2)
            self.assertEqual(generate.result["step_count"], 6)

            prior_only = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(checkpoint_path),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_users": 2,
                "num_steps": 3,
                "start_timestamp": 100,
                "sample": False,
                "model": {"latent_dim": 16, "static_dim": 16, "context_dim": 16, "hidden_dim": 8},
            }))
            prior_only.run()
            self.assertEqual(prior_only.result["user_count"], 2)
            self.assertEqual(prior_only.result["step_count"], 6)

    def test_flow_generate_rolls_real_request_contexts(self):
        features, labels = batch()
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(2)
        with tempfile.TemporaryDirectory() as directory:
            generate = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "model": {"latent_dim": 16, "static_dim": 16, "context_dim": 16, "hidden_dim": 8},
                "sample": False,
                "output": {"save_traffic": True, "output_dir": directory, "file_name": "traffic.jsonl"},
            }))
            generate.test_dataset = dataset
            generate.generate_dataset = dataset
            generate.run()
            self.assertEqual(generate.result["step_count"], 2)
            self.assertTrue(Path(generate.result["traffic_path"]).exists())
            traffic_lines = Path(generate.result["traffic_path"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(traffic_lines), 2)
            traffic_row = json.loads(traffic_lines[0])
            self.assertEqual(traffic_row["auid"], "u1")
            self.assertIn(traffic_row["is_click"], (0, 1))
            self.assertIn("auid_ctr_90d", traffic_row)
            self.assertIn("auid_hwdsp_clk_slotid_seq_time_365d", traffic_row)
            self.assertNotIn("click_probability", traffic_row)
            self.assertNotIn("conversion_probability", traffic_row)
            self.assertNotIn("events", traffic_row)
            self.assertEqual(len(generate.results["trajectories"]), 2)
            for item in generate.results["trajectories"]:
                self.assertIn("state_before", item)
                self.assertIn("state_after", item)
                self.assertTrue(0.0 <= item["click_probability"] <= 1.0)
                self.assertTrue(0.0 <= item["conversion_probability"] <= 1.0)
                self.assertFalse(item["is_conversion"] and not item["is_click"])

    def test_opportunity_head_can_train_from_observed_gaps(self):
        features = {
            "auid": np.array(["u1", "u1", "u1"]),
            "slot_id": np.array(["slot_a", "slot_b", "slot_a"]),
            "logid": np.array([100, 110, 120]),
            "auid_ctr_90d": np.array([0.1, 0.1, 0.1], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([["slot_a"], ["slot_b"], ["slot_a"]]),
        }
        labels = {"label": np.array([1.0, 0.0, 1.0]), "label_keyaction": np.array([1.0, 0.0, 0.0])}
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(3)
        with tempfile.TemporaryDirectory(prefix="adcsp_joint_train_") as directory:
            checkpoint_path = Path(directory) / "model.weights.h5"
            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(checkpoint_path),
                "epochs": 1,
                "opportunity_training": {"enabled": True},
                "model": {"latent_dim": 16, "static_dim": 16, "context_dim": 16, "hidden_dim": 8},
            }))
            train.train_dataset = dataset
            train.run()
            self.assertGreaterEqual(train.result["opportunity_pairs"], 2)
            self.assertTrue(math.isfinite(train.result["opportunity_loss"]))

    def test_flow_generate_decodes_all_non_numeric_features_and_preserves_numeric(self):
        features = {
            "auid": np.array([1001]),
            "slot_id": np.array([2001]),
            "logid": np.array([3001]),
            "slot_form": np.array([4001]),
            "is_video": np.array([5001]),
            "ecpm_floor_price": np.array([6001]),
            "rt_adid_hwdsp_pred_loan_clk_credit_score_bin_30minute": np.array([7001]),
            "indu_name": np.array([8001]),
            "auid_ctr_90d": np.array([0.0], dtype=np.float32),
            "slot_quality_score": np.array([1.0], dtype=np.float32),
            "gender_slotid_ctr_today": np.array([0.25], dtype=np.float32),
            "site_register_hour_top_30d": np.array([[9001, 9002, 0]]),
            "site_paid_hour_top3_30d": np.array([[9101, 0, 0]]),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[9201]]),
            "auid_hwdsp_clk_ts_seq_time_365d": np.array([[9301]]),
            "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h": np.array([[9401]]),
        }
        labels = {"label": np.array([0.0]), "label_keyaction": np.array([0.0])}
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(1)

        featuremap = {
            "auid,real_user_1": 1001,
            "slot_id,real_slot_a": 2001,
            "logid,20261003000001": 3001,
            "slot_form_feed_video": 4001,
            "is_video,1": 5001,
            "ecpm_floor_price,tier_high": 6001,
            "rt_adid_hwdsp_pred_loan_clk_credit_score_bin_30minute,bin_3": 7001,
            "indu_name,game_rpg": 8001,
            "site_register_hour_top_30d,hour_20": 9001,
            "site_register_hour_top_30d,hour_21": 9002,
            "site_paid_hour_top3_30d,hour_22": 9101,
            "auid_hwdsp_clk_slotid_seq_time_365d,hist_slot_x": 9201,
            "auid_hwdsp_clk_ts_seq_time_365d,1700000000": 9301,
            "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h,hist_ind": 9401,
            # Numeric features that happen to share index 0 or 1 must NOT be decoded.
            "auid_ctr_90d,WRONG_DECODE": 0,
            "slot_quality_score,WRONG_DECODE": 1,
        }
        schema = {
            "user_id_field": "auid",
            "event_timestamp_field": "logid",
            "static_categorical_fields": [],
            "static_numeric_fields": ["auid_ctr_90d", "gender_slotid_ctr_today"],
            "sequence_fields": [
                "auid_hwdsp_clk_slotid_seq_time_365d",
                "auid_hwdsp_clk_ts_seq_time_365d",
                "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h",
            ],
            "context_categorical_fields": ["slot_id", "slot_form", "indu_name"],
            "context_numeric_fields": [
                "is_video",
                "ecpm_floor_price",
                "rt_adid_hwdsp_pred_loan_clk_credit_score_bin_30minute",
                "site_register_hour_top_30d",
                "site_paid_hour_top3_30d",
                "slot_quality_score",
            ],
            "labels": {"click": "label", "conversion": "label_keyaction"},
        }
        input_cfg = {
            "input_column": {
                "sparse": [
                    {"name": "auid", "data_type": "int64"},
                    {"name": "slot_id", "data_type": "int64"},
                    {"name": "logid", "data_type": "int64"},
                    {"name": "slot_form", "data_type": "int64"},
                    {"name": "is_video", "data_type": "int64"},
                    {"name": "ecpm_floor_price", "data_type": "int64"},
                    {"name": "rt_adid_hwdsp_pred_loan_clk_credit_score_bin_30minute", "data_type": "int64"},
                    {"name": "indu_name", "data_type": "int64"},
                    {"name": "auid_ctr_90d", "data_type": "float32"},
                    {"name": "slot_quality_score", "data_type": "float32"},
                ],
                "sparse_seq": [
                    {"name": "site_register_hour_top_30d", "data_type": "int64"},
                    {"name": "site_paid_hour_top3_30d", "data_type": "int64"},
                    {"name": "auid_hwdsp_clk_slotid_seq_time_365d", "data_type": "int64"},
                    {"name": "auid_hwdsp_clk_ts_seq_time_365d", "data_type": "int64"},
                    {"name": "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h", "data_type": "int64"},
                ],
                "dense": [
                    {"name": "gender_slotid_ctr_today", "data_type": "float32"},
                ],
                "labels": [
                    {"name": "label", "data_type": "float32"},
                    {"name": "label_keyaction", "data_type": "float32"},
                ],
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            fmap_path = Path(directory) / "featureMap.json"
            fmap_path.write_text(json.dumps(featuremap), encoding="utf-8")
            generate = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "input": input_cfg,
                "model": {
                    "latent_dim": 8,
                    "static_dim": 8,
                    "context_dim": 8,
                    "hidden_dim": 8,
                    "feature_schema": schema,
                },
                "sample": False,
                "output": {
                    "save_traffic": True,
                    "output_dir": directory,
                    "file_name": "traffic.jsonl",
                    "featuremap_path": str(fmap_path),
                    "sequence_feature_names": [
                        "auid_hwdsp_clk_slotid_seq_time_365d",
                        "auid_hwdsp_clk_ts_seq_time_365d",
                        "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h",
                    ],
                },
            }))
            generate.test_dataset = dataset
            generate.generate_dataset = dataset
            generate.run()
            row = json.loads(Path(generate.result["traffic_path"]).read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["auid"], "real_user_1")
            self.assertEqual(row["slot_id"], "real_slot_a")
            self.assertEqual(row["logid"], "20261003000001")
            self.assertEqual(row["slot_form"], "feed_video")
            self.assertEqual(row["is_video"], "1")
            self.assertEqual(row["ecpm_floor_price"], "tier_high")
            self.assertEqual(row["rt_adid_hwdsp_pred_loan_clk_credit_score_bin_30minute"], "bin_3")
            self.assertEqual(row["indu_name"], "game_rpg")
            self.assertEqual(row["site_register_hour_top_30d"], ["hour_20", "hour_21", 0])
            self.assertEqual(row["site_paid_hour_top3_30d"], ["hour_22", 0, 0])
            self.assertEqual(row["auid_hwdsp_clk_slotid_seq_time_365d"], ["hist_slot_x"])
            self.assertEqual(row["auid_hwdsp_clk_ts_seq_time_365d"], ["1700000000"])
            # Pre-exposure state_before must NOT leak the current step's outcome.
            self.assertEqual(row["rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h"], ["hist_ind"])
            # Numeric features remain numeric.
            self.assertEqual(row["auid_ctr_90d"], 0.0)
            self.assertEqual(row["slot_quality_score"], 1.0)
            self.assertAlmostEqual(row["gender_slotid_ctr_today"], 0.25, places=6)
            # Only training features + is_click / is_conversion are emitted by default (no internal tracking fields).
            self.assertIn("is_click", row)
            self.assertIn("is_conversion", row)
            for internal_key in (
                "exposure_count",
                "last_exposure_slot",
                "last_exposure_timestamp",
                "click_count",
                "last_click_slot",
                "last_click_timestamp",
                "conversion_count",
                "last_conversion_timestamp",
            ):
                self.assertNotIn(internal_key, row)
            expected_training_cols = {
                entry["name"]
                for section in ("sparse", "sparse_seq", "dense")
                for entry in input_cfg["input_column"][section]
            } | {"is_click", "is_conversion"}
            self.assertTrue(set(row.keys()).issubset(expected_training_cols))

    def test_joint_generate_decodes_non_numeric_ids_with_featuremap(self):
        features, labels = batch()
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(2)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "adcsp_flow_prior.json"
            fmap_path = Path(directory) / "featureMap.json"
            fmap_path.write_text(json.dumps({
                "slot_id,decoded_slot_1": 2001,
                "ad_id,decoded_ad_9": 3009,
            }), encoding="utf-8")

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(checkpoint_path),
                "flow_prior_path": str(prior_path),
                "epochs": 1,
                "model": {"latent_dim": 8, "static_dim": 8, "context_dim": 8, "hidden_dim": 8},
            }))
            train.train_dataset = dataset
            train.run()

            joint = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "generation_mode": "joint",
                "checkpoint_path": str(checkpoint_path),
                "flow_prior_path": str(prior_path),
                "candidate_pool": [{"slot_id": "2001", "ad_id": "3009"}],
                "num_users": 1,
                "start_timestamp": 100,
                "horizon_seconds": 60,
                "sample": False,
                "model": {"latent_dim": 8, "static_dim": 8, "context_dim": 8, "hidden_dim": 8},
                "output": {
                    "save_traffic": True,
                    "output_dir": directory,
                    "file_name": "joint.jsonl",
                    "featuremap_path": str(fmap_path),
                },
            }))
            joint.run()
            lines = Path(joint.result["traffic_path"]).read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines)
            first_event = json.loads(lines[0])
            self.assertEqual(first_event["slot_id"], "decoded_slot_1")
            self.assertEqual(first_event["ad_id"], "decoded_ad_9")
            self.assertEqual(first_event["user_id"], "generated_user_0")
            self.assertIsInstance(first_event["timestamp"], int)

    def test_online_config_featuremap_path_and_data_dir_resolution(self):
        resolved = AdCSPPFlowGenerateTask._resolve_featuremap_path(
            "$dataDir/config/featureMap.json",
            Path("/opt/huawei/dataset/dataDir/output"),
        )
        self.assertTrue(resolved.replace("\\", "/").endswith("/opt/huawei/dataset/dataDir/config/featureMap.json"))
        online_cfg = json.loads(Path("configs/adcsp_online.yaml").read_text(encoding="utf-8"))
        output_cfg = online_cfg["adcsp_flow_generate"]["output"]
        self.assertEqual(
            output_cfg["featuremap_path"],
            "/opt/huawei/dataset/dataDir/user_behavior_sim/user_behavior_sim_model/config/20261101/featureMap.json",
        )
        self.assertIn("site_register_hour_top_30d", output_cfg["sequence_feature_names"])
        self.assertIn("site_paid_hour_top3_30d", output_cfg["sequence_feature_names"])
        sparse_names = {col["name"] for col in online_cfg["input"]["input_column"]["sparse"]}
        dense_names = {col["name"] for col in online_cfg["input"]["input_column"]["dense"]}
        self.assertIn("req_time", sparse_names)
        for col in ("slot_size", "ad_type", "scenario", "device_type", "advertiser_id", "ocpx_target"):
            self.assertIn(col, sparse_names)
            self.assertIn(col, online_cfg["model"]["feature_schema"]["context_categorical_fields"])
        self.assertIn("ocpx_target_cpa", dense_names)
        self.assertIn("ocpx_target_cpa", online_cfg["model"]["feature_schema"]["context_numeric_fields"])
        self.assertEqual(online_cfg["model"]["feature_schema"]["event_timestamp_field"], "req_time")
        self.assertEqual(online_cfg["model"]["featuremap_path"], output_cfg["featuremap_path"])
        self.assertTrue(online_cfg["adcsp_flow_generate"]["generate_from_prior"])
        self.assertEqual(online_cfg["adcsp_flow_generate"]["num_records"], 10000)
        self.assertIsNone(online_cfg["adcsp_flow_generate"]["start_timestamp"])
        self.assertIn("adcsp_flow_evaluate", online_cfg["run"]["steps"])
        self.assertEqual(online_cfg["adcsp_flow_evaluate"]["type"], "AdCSPPFlowEvaluateTask")

    def test_req_time_decoded_before_model_and_formatted_on_generation(self):
        from models.adcsp.flow_prior import AdCSPPFlowPrior
        from models.adcsp.runtime_utils import format_event_timestamp, parse_event_timestamp

        # Verify hashed 64-bit logids are rejected instead of becoming 10^18 timestamps.
        self.assertEqual(parse_event_timestamp(-869812587671988839), 0)
        self.assertEqual(parse_event_timestamp(7179062510016871566), 0)
        ts1 = parse_event_timestamp("2026-10-01 10:03:27")
        ts2 = parse_event_timestamp("2026-10-01 10:08:27")
        self.assertEqual(ts2 - ts1, 300)
        self.assertEqual(format_event_timestamp(ts1), "2026-10-01 10:03:27")

        # Unsorted encoded req_time indices (5002 is 10:08:27, 5001 is 10:03:27).
        features = {
            "auid": np.array([1001, 1001]),
            "slot_id": np.array([2001, 2002]),
            "req_time": np.array([5002, 5001]),
            "auid_ctr_90d": np.array([0.1, 0.1], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[2001], [2001]]),
        }
        labels = {"label": np.array([1.0, 0.0]), "label_keyaction": np.array([0.0, 0.0])}
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(2)

        featuremap = {
            "auid,real_u1": 1001,
            "slot_id,real_slot_a": 2001,
            "slot_id,real_slot_b": 2002,
            "req_time,2026-10-01 10:03:27": 5001,
            "req_time,2026-10-01 10:08:27": 5002,
        }
        schema = {
            "user_id_field": "auid",
            "event_timestamp_field": "req_time",
            "static_categorical_fields": [],
            "static_numeric_fields": ["auid_ctr_90d"],
            "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
            "context_categorical_fields": ["slot_id"],
            "context_numeric_fields": [],
            "labels": {"click": "label", "conversion": "label_keyaction"},
        }
        with tempfile.TemporaryDirectory() as directory:
            fmap_path = Path(directory) / "featureMap.json"
            fmap_path.write_text(json.dumps(featuremap), encoding="utf-8")
            ckpt_path = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "adcsp_flow_prior.json"

            model_cfg = {
                "latent_dim": 8,
                "static_dim": 8,
                "context_dim": 8,
                "hidden_dim": 8,
                "featuremap_path": str(fmap_path),
                "feature_schema": schema,
            }
            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt_path),
                "flow_prior_path": str(prior_path),
                "epochs": 1,
                "model": model_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            prior = AdCSPPFlowPrior.load(prior_path)
            self.assertEqual(prior.gaps, [300])
            self.assertEqual(prior.timestamp_field, "req_time")

            # 1) Dataset-seeded continuation with new contexts keeps 'YYYY-MM-DD HH:MM:SS' format.
            gen_cont = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt_path),
                "flow_prior_path": str(prior_path),
                "generate_new_contexts": True,
                "num_steps": 2,
                "start_timestamp": "2026-10-01 00:00:00",
                "sample": False,
                "model": model_cfg,
                "output": {
                    "save_traffic": True,
                    "output_dir": directory,
                    "file_name": "cont.jsonl",
                    "featuremap_path": str(fmap_path),
                },
            }))
            gen_cont.generate_dataset = dataset
            gen_cont.run()
            cont_rows = [json.loads(line) for line in Path(gen_cont.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["req_time"] for r in cont_rows], ["2026-10-01 10:13:27", "2026-10-01 10:18:27"])
            self.assertNotIn("last_exposure_timestamp", cont_rows[0])
            from models.adcsp.runtime_utils import parse_event_timestamp
            self.assertLess(parse_event_timestamp(cont_rows[0]["req_time"]), 2_000_000_000)

            # 2) Prior-only generation with string start_timestamp keeps 'YYYY-MM-DD HH:MM:SS' format.
            gen_prior = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt_path),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_users": 1,
                "num_steps": 2,
                "start_timestamp": "2026-10-01 10:00:00",
                "sample": False,
                "model": model_cfg,
                "output": {
                    "save_traffic": True,
                    "output_dir": directory,
                    "file_name": "prior_only.jsonl",
                    "featuremap_path": str(fmap_path),
                },
            }))
            gen_prior.run()
            prior_rows = [json.loads(line) for line in Path(gen_prior.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["req_time"] for r in prior_rows], ["2026-10-01 10:05:00", "2026-10-01 10:10:00"])

            # 3) V2 joint generation also emits formatted req_time.
            gen_joint = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "generation_mode": "joint",
                "checkpoint_path": str(ckpt_path),
                "flow_prior_path": str(prior_path),
                "candidate_pool": [{"slot_id": "2001", "ad_id": "ad1"}],
                "num_users": 1,
                "start_timestamp": "2026-10-01 10:00:00",
                "horizon_seconds": 60,
                "sample": False,
                "model": model_cfg,
                "output": {
                    "save_traffic": True,
                    "output_dir": directory,
                    "file_name": "joint_req_time.jsonl",
                    "featuremap_path": str(fmap_path),
                },
            }))
            gen_joint.run()
            joint_rows = [json.loads(line) for line in Path(gen_joint.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertTrue(joint_rows)
            self.assertEqual(joint_rows[0]["req_time"], "2026-10-01 10:00:00")

    def test_prior_only_ignores_test_dataset_and_hits_exact_num_records(self):
        train_features = {
            "auid": np.array([1001, 1002]),
            "slot_id": np.array([2001, 2002]),
            "req_time": np.array([5001, 5002]),
            "auid_ctr_90d": np.array([0.1, 0.2], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[9201], [9201]]),
        }
        train_labels = {"label": np.array([1.0, 0.0]), "label_keyaction": np.array([0.0, 0.0])}
        train_dataset = tf.data.Dataset.from_tensor_slices((train_features, train_labels)).batch(2)

        test_features = {
            "auid": np.array([9991, 9992]),
            "slot_id": np.array([2001, 2002]),
            "req_time": np.array([5001, 5002]),
            "auid_ctr_90d": np.array([0.3, 0.4], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[9201], [9201]]),
        }
        test_labels = {"label": np.array([0.0, 0.0]), "label_keyaction": np.array([0.0, 0.0])}
        test_dataset = tf.data.Dataset.from_tensor_slices((test_features, test_labels)).batch(2)

        featuremap = {
            "auid,train_u1": 1001,
            "auid,train_u2": 1002,
            "auid,test_u1": 9991,
            "auid,test_u2": 9992,
            "slot_id,real_slot_a": 2001,
            "slot_id,real_slot_b": 2002,
            "req_time,2026-10-01 10:00:00": 5001,
            "req_time,2026-10-01 10:10:00": 5002,
            "auid_hwdsp_clk_slotid_seq_time_365d,hist_slot": 9201,
        }
        schema = {
            "user_id_field": "auid",
            "event_timestamp_field": "req_time",
            "static_categorical_fields": [],
            "static_numeric_fields": ["auid_ctr_90d"],
            "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
            "context_categorical_fields": ["slot_id"],
            "context_numeric_fields": [],
            "labels": {"click": "label", "conversion": "label_keyaction"},
        }
        with tempfile.TemporaryDirectory() as directory:
            fmap_path = Path(directory) / "featureMap.json"
            fmap_path.write_text(json.dumps(featuremap), encoding="utf-8")
            ckpt_path = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "adcsp_flow_prior.json"
            model_cfg = {
                "latent_dim": 8,
                "static_dim": 8,
                "context_dim": 8,
                "hidden_dim": 8,
                "featuremap_path": str(fmap_path),
                "feature_schema": schema,
            }
            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt_path),
                "flow_prior_path": str(prior_path),
                "epochs": 1,
                "model": model_cfg,
            }))
            train.train_dataset = train_dataset
            train.run()

            # Attach test_dataset AND set generate_from_prior=True + singular num_record=30 + start_timestamp=None.
            generate = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt_path),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_record": 30,
                "start_timestamp": None,
                "num_workers": 2,
                "keep_in_memory": False,
                "sample": True,
                "model": model_cfg,
                "output": {
                    "save_traffic": True,
                    "output_dir": directory,
                    "file_name": "prior_exact.jsonl",
                    "featuremap_path": str(fmap_path),
                },
            }))
            generate.test_dataset = test_dataset
            generate.run()

            self.assertEqual(generate.result["step_count"], 30)
            rows = [json.loads(line) for line in Path(generate.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 30)
            # Zero test_dataset users leak into synthetic traffic.
            auids = {r["auid"] for r in rows}
            self.assertNotIn("test_u1", auids)
            self.assertNotIn("test_u2", auids)
            self.assertTrue(all(str(a).startswith("generated_user_") for a in auids))
            # Empirical training timestamp is used when start_timestamp is None.
            self.assertTrue(all(str(r["req_time"]).startswith("2026-10-01 10:") for r in rows))
            # Uniform schema across every row, with no internal decode hints leaked.
            key_sets = {tuple(sorted(r.keys())) for r in rows}
            self.assertEqual(len(key_sets), 1)
            self.assertNotIn("__seq_sources__", rows[0])

    def test_multi_step_no_leakage_newest_first_and_no_cross_vocab_collision(self):
        from inputs.adcsp.feature_map_decoder import FeatureMapDecoder
        from inputs.adcsp.schema import ExposureContext, UserProfile
        from models.adcsp.generator import AdCSPPPathGenerator
        from models.adcsp.parallel import format_traffic_row
        from models.adcsp.state import UserStateBuilder

        class ScriptedOutcomeModel:
            """Click+convert on imp-0, no-click on imp-1/imp-2/imp-3."""
            def differentiable_probabilities(
                self, state, request, click_window_seconds, conversion_window_seconds, **kwargs
            ):
                if request.impression_id == "imp-0":
                    return tf.constant(1.0), tf.constant(1.0)
                return tf.constant(0.0), tf.constant(0.0)

        profile = UserProfile("1001", {"auid_ctr_90d": 0.2})
        state = UserStateBuilder.build(
            profile,
            aggregate_features={
                "auid_hwdsp_clk_slotid_seq_time_365d": [9201],
                "auid_hwdsp_clk_ts_seq_time_365d": [9301],
                "auid_hwdsp_conv_slotid_seq_time_365d": [9401],
                "auid_hwdsp_conv_ts_seq_time_365d": [9501],
                "auid_hwdsp_conv_evttyp_seq_time_365d": [9601],
                "auid_hwdsp_conv_ocpx_trgt_seq_time_365d": [9701],
                "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h": [9801],
            },
            latent_dim=4,
        )
        # Step 0 at t=1793529000 clicks+converts (conv window 30s -> finishes before step 1 at +100s).
        # Step 1 at t=1793529100 does not click; step 2 arrives only 1 second later (t=1793529101),
        # inside step 1's 30s NO_CLICK_EXPIRED window!
        contexts = [
            ExposureContext(
                "imp-0", 1793529000, "2001",
                {"indu_name": 8001, "promotion_target": 7001, "crtvid_conversion_target": 6001, "req_time": "2026-11-01 10:30:00"},
            ),
            ExposureContext(
                "imp-1", 1793529100, "2002",
                {"indu_name": 8002, "promotion_target": 7002, "crtvid_conversion_target": 6002, "req_time": "2026-11-01 10:31:40"},
            ),
            ExposureContext(
                "imp-2", 1793529101, "2003",
                {"indu_name": 8001, "promotion_target": 7001, "crtvid_conversion_target": 6001, "req_time": "2026-11-01 10:31:41"},
            ),
            ExposureContext(
                "imp-3", 1793529200, "2001",
                {"indu_name": 8001, "promotion_target": 7001, "crtvid_conversion_target": 6001, "req_time": "2026-11-01 10:33:20"},
            ),
        ]
        gen = AdCSPPPathGenerator(ScriptedOutcomeModel(), click_window_seconds=20, conversion_window_seconds=30, seed=7)
        steps = gen.rollout(state, contexts, sample=True)

        # Deliberate cross-vocabulary index collisions on 2001, 8002, 7001, 6001!
        decoder = FeatureMapDecoder({
            "auid,real_user_1": 1001,
            "slot_id,real_slot_a": 2001,
            "slot_id,real_slot_b": 2002,
            "slot_id,real_slot_c": 2003,
            "indu_name,real_ind_game": 8001,
            "indu_name,real_ind_ecom": 8002,
            "promotion_target,real_promo_kuaishou": 7001,
            "crtvid_conversion_target,real_evt_29": 6001,
            "auid_hwdsp_clk_slotid_seq_time_365d,hist_clk_slot": 9201,
            "auid_hwdsp_clk_slotid_seq_time_365d,WRONG_COLLIDED_CLK_SLOT": 2001,
            "auid_hwdsp_clk_ts_seq_time_365d,1793000000": 9301,
            "auid_hwdsp_conv_slotid_seq_time_365d,hist_conv_slot": 9401,
            "auid_hwdsp_conv_slotid_seq_time_365d,WRONG_COLLIDED_CONV_SLOT": 2001,
            "auid_hwdsp_conv_ts_seq_time_365d,1792900000": 9501,
            "auid_hwdsp_conv_evttyp_seq_time_365d,hist_evt": 9601,
            "auid_hwdsp_conv_evttyp_seq_time_365d,WRONG_COLLIDED_EVT": 6001,
            "auid_hwdsp_conv_ocpx_trgt_seq_time_365d,hist_ocpx": 9701,
            "auid_hwdsp_conv_ocpx_trgt_seq_time_365d,WRONG_COLLIDED_OCPX": 7001,
            "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h,101000010003": 9801,
            "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h,999999999999": 8002,
        })
        aliases = AdCSPPFlowGenerateTask._V1_FEATURE_ALIASES
        exclude = set(AdCSPPFlowGenerateTask._INTERNAL_NUMERIC_OR_LABEL_FIELDS) | {"auid_ctr_90d"}
        rows = []
        for step in steps:
            row = format_traffic_row(step.to_dict(), include_decode_hints=True, include_internal_fields=True)
            decoder.decode_row(row, feature_aliases=aliases, exclude_feature_names=exclude, preserve_unmapped=True)
            rows.append(row)

        # Uniform schema & no internal hints.
        self.assertEqual(len({tuple(sorted(r.keys())) for r in rows}), 1)
        self.assertTrue(all("__seq_sources__" not in r for r in rows))

        # Step 0: NO future leakage of its own click/conversion.
        self.assertEqual(rows[0]["is_click"], 1)
        self.assertEqual(rows[0]["is_conversion"], 1)
        self.assertEqual(rows[0]["exposure_count"], 1)
        self.assertEqual(rows[0]["click_count"], 0)
        self.assertEqual(rows[0]["conversion_count"], 0)
        self.assertEqual(rows[0]["auid_hwdsp_clk_slotid_seq_time_365d"], ["hist_clk_slot"])
        self.assertEqual(rows[0]["auid_hwdsp_clk_ts_seq_time_365d"], ["1793000000"])
        self.assertEqual(rows[0]["auid_hwdsp_conv_slotid_seq_time_365d"], ["hist_conv_slot"])

        # Step 1: sees step 0's click & conversion at index 0 (newest first), with TRUE source vocab decoding!
        self.assertEqual(rows[1]["exposure_count"], 2)
        self.assertEqual(rows[1]["last_exposure_slot"], "real_slot_b")
        self.assertEqual(rows[1]["last_exposure_timestamp"], 1793529100)
        self.assertEqual(rows[1]["click_count"], 1)
        self.assertEqual(rows[1]["last_click_slot"], "real_slot_a")
        self.assertEqual(rows[1]["conversion_count"], 1)
        self.assertEqual(rows[1]["auid_hwdsp_clk_slotid_seq_time_365d"], ["real_slot_a", "hist_clk_slot"])
        self.assertEqual(rows[1]["auid_hwdsp_conv_slotid_seq_time_365d"], ["real_slot_a", "hist_conv_slot"])
        self.assertEqual(rows[1]["auid_hwdsp_conv_evttyp_seq_time_365d"], ["real_evt_29", "hist_evt"])
        self.assertEqual(rows[1]["auid_hwdsp_conv_ocpx_trgt_seq_time_365d"], ["real_promo_kuaishou", "hist_ocpx"])
        # Timestamps are uniform strings and strictly causal (<= step 1 timestamp, newest first).
        clk_ts = rows[1]["auid_hwdsp_clk_ts_seq_time_365d"]
        self.assertTrue(all(isinstance(t, str) for t in clk_ts))
        self.assertGreaterEqual(int(clk_ts[0]), int(clk_ts[1]))
        self.assertLessEqual(int(clk_ts[0]), 1793529100)

        # Step 2 (1 second after step 1): step 1 was NOT contaminated by step 2!
        self.assertEqual(rows[2]["exposure_count"], 3)
        self.assertEqual(rows[2]["last_exposure_slot"], "real_slot_c")
        self.assertEqual(rows[2]["last_exposure_timestamp"], 1793529101)
        # Step 1's NO_CLICK_EXPIRED hasn't fired yet at t+1s, so step 2 sees only historical unclk sequence.
        self.assertEqual(rows[2]["rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h"], ["101000010003"])
        # Step 3 (after step 1 & 2 NO_CLICK_EXPIRED fired) sees step 2 then step 1 decoded via indu_name (NOT 999999999999).
        self.assertEqual(
            rows[3]["rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h"],
            ["real_ind_game", "real_ind_ecom", "101000010003"],
        )

    def test_flow_evaluate_task_compares_generated_jsonl_against_tfrecord_test_dataset(self):
        train_features = {
            "auid": np.array([1001, 1002, 1001, 1002]),
            "slot_id": np.array([2001, 2002, 2002, 2001]),
            "slot_form": np.array([4001, 4002, 4002, 4001]),
            "req_time": np.array([5001, 5002, 5003, 5004]),
            "auid_ctr_90d": np.array([0.1, 0.25, 0.1, 0.25], dtype=np.float32),
            "slot_quality_score": np.array([50.0, 80.0, 75.0, 55.0], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[9201, 9202], [9202, 0], [9201, 9202], [9202, 0]]),
            "auid_hwdsp_clk_ts_seq_time_365d": np.array([[9301, 9302], [9302, 0], [9301, 9302], [9302, 0]]),
        }
        train_labels = {"label": np.array([1.0, 0.0, 0.0, 1.0]), "label_keyaction": np.array([1.0, 0.0, 0.0, 0.0])}
        dataset = tf.data.Dataset.from_tensor_slices((train_features, train_labels)).batch(4)

        featuremap = {
            "auid,u_real_1": 1001,
            "auid,u_real_2": 1002,
            "slot_id,slot_a": 2001,
            "slot_id,slot_b": 2002,
            "slot_form,原生": 4001,
            "slot_form,激励视频": 4002,
            "req_time,2026-11-01 10:00:00": 5001,
            "req_time,2026-11-01 10:05:00": 5002,
            "req_time,2026-11-01 10:10:00": 5003,
            "req_time,2026-11-01 10:15:00": 5004,
            "auid_hwdsp_clk_slotid_seq_time_365d,slot_a": 9201,
            "auid_hwdsp_clk_slotid_seq_time_365d,slot_b": 9202,
            "auid_hwdsp_clk_ts_seq_time_365d,1793520000": 9301,
            "auid_hwdsp_clk_ts_seq_time_365d,1793510000": 9302,
        }
        schema = {
            "user_id_field": "auid",
            "event_timestamp_field": "req_time",
            "static_categorical_fields": [],
            "static_numeric_fields": ["auid_ctr_90d"],
            "sequence_fields": [
                "auid_hwdsp_clk_slotid_seq_time_365d",
                "auid_hwdsp_clk_ts_seq_time_365d",
            ],
            "context_categorical_fields": ["slot_id", "slot_form"],
            "context_numeric_fields": ["slot_quality_score"],
            "labels": {"click": "label", "conversion": "label_keyaction"},
        }
        input_cfg = {
            "input_column": {
                "sparse": [
                    {"name": "auid", "data_type": "int64"},
                    {"name": "slot_id", "data_type": "int64"},
                    {"name": "slot_form", "data_type": "int64"},
                    {"name": "req_time", "data_type": "int64"},
                    {"name": "auid_ctr_90d", "data_type": "float32"},
                    {"name": "slot_quality_score", "data_type": "float32"},
                ],
                "sparse_seq": [
                    {"name": "auid_hwdsp_clk_slotid_seq_time_365d", "data_type": "int64"},
                    {"name": "auid_hwdsp_clk_ts_seq_time_365d", "data_type": "int64"},
                ],
                "dense": [],
                "labels": [
                    {"name": "label", "data_type": "float32"},
                    {"name": "label_keyaction", "data_type": "float32"},
                ],
            }
        }

        with tempfile.TemporaryDirectory() as directory:
            fmap_path = Path(directory) / "featureMap.json"
            fmap_path.write_text(json.dumps(featuremap), encoding="utf-8")
            ckpt_path = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "adcsp_flow_prior.json"
            model_cfg = {
                "latent_dim": 8,
                "static_dim": 8,
                "context_dim": 8,
                "hidden_dim": 8,
                "featuremap_path": str(fmap_path),
                "feature_schema": schema,
            }

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt_path),
                "flow_prior_path": str(prior_path),
                "epochs": 1,
                "model": model_cfg,
                "input": input_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            generate = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt_path),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_records": 20,
                "start_timestamp": None,
                "num_workers": 2,
                "keep_in_memory": False,
                "sample": True,
                "model": model_cfg,
                "input": input_cfg,
                "output": {
                    "save_traffic": True,
                    "output_dir": directory,
                    "file_name": "gen_for_eval.jsonl",
                    "featuremap_path": str(fmap_path),
                },
            }))
            generate.run()

            evaluate = AdCSPPFlowEvaluateTask(EasyDict({
                "type": "AdCSPPFlowEvaluateTask",
                "output_dir": directory,
                "report_prefix": "eval_test",
                "save_report": True,
                "model": model_cfg,
                "input": input_cfg,
                "output": {"featuremap_path": str(fmap_path)},
            }))
            evaluate.dependent_task = generate
            evaluate.test_dataset = dataset
            evaluate.run()

            res = evaluate.result
            self.assertEqual(res["real_count"], 4)
            self.assertEqual(res["generated_count"], 20)
            self.assertIn("slot_form", res["categorical_features"])
            self.assertIn("slot_quality_score", res["numerical_features"])
            self.assertIn("auid_hwdsp_clk_slotid_seq_time_365d", res["sequence_features"])
            self.assertTrue(res["logic_checks"]["generated"]["all_hard_logic_passed"])
            self.assertTrue(Path(res["report_paths"]["json_path"]).exists())
            self.assertTrue(Path(res["report_paths"]["csv_path"]).exists())
            self.assertTrue(Path(res["report_paths"]["markdown_path"]).exists())


