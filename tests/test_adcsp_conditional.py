"""Tests for Stage 1 Conditional Traffic Generation (ConditionSpec,
ConditionalPriorSampler, IMS volume targets, hazard calibration, and Section 7 evaluation).
"""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

from inputs.adcsp.feature_map_decoder import FeatureMapDecoder
from models.adcsp.conditional import (
    ConditionAdherenceCollector,
    ConditionalPriorSampler,
    calibrate_behavior_scales,
    compile_condition_spec,
    load_ims_volume_targets,
)
from models.adcsp.fast_inference import FastAdCSPPModel
from models.adcsp.flow_prior import AdCSPPFlowPrior
from models.adcsp.runtime_utils import parse_event_timestamp
from tasks.adcsp_flow import (
    AdCSPPFlowEvaluateTask,
    AdCSPPFlowGenerateTask,
    AdCSPPFlowTrainTask,
)
from utils import global_variables as gv
from utils.easydict import EasyDict


def _make_rich_dataset_and_fmap():
    """Build a synthetic training dataset with distinct hours, slots, slot_forms, industries, and video flags."""
    # 24 rows across 12 users (2 rows/user? No: 1 row/user for crisp quota/mix testing, plus 2 multi-step users)
    n = 48
    auids = [1001 + i for i in range(n)]
    # Two distinct hours: hour 10 (morning, slot_a/slot_b) and hour 20 (evening, slot_c/slot_d)
    req_times = [1 if i < 24 else 2 for i in range(n)]
    slots = [201 + (i % 2) if i < 24 else 203 + (i % 2) for i in range(n)]
    slot_forms = [301 if i % 2 == 0 else 302 for i in range(n)]  # 301=激励视频, 302=原生
    indus = [401 if i % 3 == 0 else (402 if i % 3 == 1 else 403) for i in range(n)]  # 游戏, 电商, 金融
    is_videos = [501 if i % 2 == 0 else 502 for i in range(n)]  # 501="1", 502="0"

    features = {
        "auid": np.array(auids, dtype=np.int64),
        "slot_id": np.array(slots, dtype=np.int64),
        "req_time": np.array(req_times, dtype=np.int64),
        "slot_form": np.array(slot_forms, dtype=np.int64),
        "indu_name": np.array(indus, dtype=np.int64),
        "is_video": np.array(is_videos, dtype=np.int64),
        "auid_ctr_90d": np.array([0.1 + 0.01 * (i % 10) for i in range(n)], dtype=np.float32),
        "slot_quality_score": np.array([50.0 + float(i % 5) for i in range(n)], dtype=np.float32),
        "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[slots[i]] for i in range(n)], dtype=np.int64),
    }
    labels = {
        "label": np.array([1.0 if i % 3 == 0 else 0.0 for i in range(n)], dtype=np.float32),
        "label_keyaction": np.array([1.0 if i % 9 == 0 else 0.0 for i in range(n)], dtype=np.float32),
    }
    fmap = {
        "req_time,2026-11-04 10:15:00": 1,
        "req_time,2026-11-04 20:30:00": 2,
        "slot_id,slot_a": 201,
        "slot_id,slot_b": 202,
        "slot_id,slot_c": 203,
        "slot_id,slot_d": 204,
        "slot_form,激励视频": 301,
        "slot_form,原生": 302,
        "indu_name,游戏": 401,
        "indu_name,电商": 402,
        "indu_name,金融": 403,
        "is_video,1": 501,
        "is_video,0": 502,
    }
    for uid in auids:
        fmap[f"auid,real_u_{uid}"] = uid

    model_cfg = {
        "latent_dim": 8,
        "static_dim": 8,
        "context_dim": 8,
        "hidden_dim": 16,
        "feature_schema": {
            "user_id_field": "auid",
            "event_timestamp_field": "req_time",
            "static_categorical_fields": [],
            "static_numeric_fields": ["auid_ctr_90d"],
            "context_categorical_fields": ["slot_id", "slot_form", "indu_name", "is_video"],
            "context_numeric_fields": ["slot_quality_score"],
            "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
            "labels": {"click": "label", "conversion": "label_keyaction"},
        },
    }
    input_cfg = {
        "input_column": {
            "sparse": [
                {"name": "auid", "data_type": "int64"},
                {"name": "slot_id", "data_type": "int64"},
                {"name": "req_time", "data_type": "int64"},
                {"name": "slot_form", "data_type": "int64"},
                {"name": "indu_name", "data_type": "int64"},
                {"name": "is_video", "data_type": "int64"},
                {"name": "auid_ctr_90d", "data_type": "float32"},
                {"name": "slot_quality_score", "data_type": "float32"},
            ],
            "sparse_seq": [
                {"name": "auid_hwdsp_clk_slotid_seq_time_365d", "data_type": "int64"},
            ],
            "dense": [],
            "labels": [
                {"name": "label", "data_type": "float32"},
                {"name": "label_keyaction", "data_type": "float32"},
            ],
        }
    }
    return features, labels, fmap, model_cfg, input_cfg


class AdCSPPConditionalGenerationTest(unittest.TestCase):
    def setUp(self):
        FeatureMapDecoder.clear_cache()

    def test_forward_encode_filters_exclude_and_hour_aware_context(self):
        features, labels, fmap, model_cfg, input_cfg = _make_rich_dataset_and_fmap()
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(24)

        with tempfile.TemporaryDirectory() as directory:
            fmap_path = Path(directory) / "fmap.json"
            fmap_path.write_text(json.dumps(fmap), encoding="utf-8")
            ckpt = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "prior.json"
            out_dir = Path(directory) / "out"

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "featuremap_path": str(fmap_path),
                "epochs": 1,
                "train_chunk_examples": 48,
                "user_batch_size": 16,
                "model": model_cfg,
                "input": input_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            # Verify forward encoder translates human-readable labels cleanly.
            dec = FeatureMapDecoder.from_file(fmap_path, build_global_reverse_map=False)
            self.assertEqual(dec.encode_feature_values("slot_form", "激励视频"), ["301"])
            self.assertEqual(dec.encode_feature_values("indu_name", "金融"), ["403"])

            # Verify hour-aware context stratification:
            # In training, hour 10 only has slot_a/slot_b (201/202), hour 20 only has slot_c/slot_d (203/204).
            prior = AdCSPPFlowPrior.load(prior_path)
            cond_hour = compile_condition_spec(
                {
                    "enabled": True,
                    "time_window": {"date": "2026-11-05", "hour_weights": {"20": 1.0}},
                    "hour_aware_context": True,
                },
                feature_map_decoder=dec,
            )
            sampler = ConditionalPriorSampler(prior, cond_hour)
            profile, _, ts = sampler.sample_profile_with_history_and_timestamp()
            self.assertEqual((ts // 3600) % 24, 20)
            for _ in range(20):
                ctx = sampler.sample_context(profile, ts)
                self.assertIn(ctx.slot_id, {"203", "204"})

            # End-to-end conditional generation: filter slot_form=="激励视频", exclude indu_name=="金融",
            # remap to target date 2026-11-05, and check 100% adherence.
            gen = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "use_real_user_ids": True,
                "num_records": 40,
                "num_workers": 1,
                "keep_in_memory": False,
                "condition": {
                    "enabled": True,
                    "filters": {"slot_form": ["激励视频"]},
                    "exclude": {"indu_name": ["金融"]},
                    "time_window": {"date": "2026-11-05", "clamp_to_window": True},
                    "hour_aware_context": True,
                },
                "output": {
                    "save_traffic": True,
                    "sharded": False,
                    "output_dir": str(out_dir),
                    "file_name": "cond_filter.jsonl",
                    "featuremap_path": str(fmap_path),
                },
                "model": model_cfg,
                "input": input_cfg,
            }))
            gen.run()

            rows = [json.loads(line) for line in Path(gen.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 40)
            for r in rows:
                self.assertEqual(r["slot_form"], "激励视频")
                self.assertNotEqual(r["indu_name"], "金融")
                self.assertTrue(r["req_time"].startswith("2026-11-05 "))

    def test_target_mix_ims_volume_targets_and_behavior_calibration(self):
        features, labels, fmap, model_cfg, input_cfg = _make_rich_dataset_and_fmap()
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(24)

        with tempfile.TemporaryDirectory() as directory:
            fmap_path = Path(directory) / "fmap.json"
            fmap_path.write_text(json.dumps(fmap), encoding="utf-8")
            ckpt = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "prior.json"
            out_dir = Path(directory) / "out"

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "featuremap_path": str(fmap_path),
                "epochs": 1,
                "train_chunk_examples": 48,
                "user_batch_size": 16,
                "model": model_cfg,
                "input": input_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            # 1) IMS forecast CSV -> exact sharded per-slot volume targets across 2 workers!
            ims_csv = Path(directory) / "ims_forecast.csv"
            ims_csv.write_text(
                "date,slot_id,pred\n"
                "20261105,slot_a,300\n"
                "20261105,slot_c,700\n"
                "20261106,slot_b,999\n",
                encoding="utf-8",
            )
            loaded_vol = load_ims_volume_targets(ims_csv, target_date="2026-11-05", scale_to_total=100)
            self.assertEqual(loaded_vol, {"slot_a": 30, "slot_c": 70})

            gen_ims = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_records": 100,
                "num_steps": 1,
                "num_workers": 2,
                "keep_in_memory": False,
                "condition": {
                    "enabled": True,
                    "ims_forecast": {
                        "csv_path": str(ims_csv),
                        "target_date": "2026-11-05",
                    },
                    "time_window": {"date": "2026-11-05"},
                },
                "output": {
                    "save_traffic": True,
                    "sharded": True,
                    "output_dir": str(out_dir),
                    "file_name": "ims_gen.jsonl",
                    "featuremap_path": str(fmap_path),
                },
                "model": model_cfg,
                "input": input_cfg,
            }))
            gen_ims.run()

            ims_rows = []
            for p in gen_ims.result["traffic_paths"]:
                ims_rows.extend(json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip())
            self.assertEqual(len(ims_rows), 100)
            slot_counts = Counter(r["slot_id"] for r in ims_rows)
            self.assertEqual(slot_counts["slot_a"], 30)
            self.assertEqual(slot_counts["slot_c"], 70)

            # 2) Target mix (80% video / 20% non-video) + target CTR=0.75 & CVR=0.20 + Section 7 report
            cond_cfg = {
                "enabled": True,
                "target_mix": {"is_video": {"1": 0.80, "0": 0.20}},
                "time_window": {
                    "date": "2026-11-05",
                    "hour_multipliers": {"20": 4.0},
                },
                "behavior_targets": {
                    "target_ctr": 0.75,
                    "target_cvr": 0.20,
                    "calibration_samples": 512,
                },
            }
            gen_mix = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_records": 600,
                "num_steps": 1,
                "num_workers": 1,
                "keep_in_memory": False,
                "condition": cond_cfg,
                "output": {
                    "save_traffic": True,
                    "sharded": False,
                    "output_dir": str(out_dir),
                    "file_name": "mix_cal.jsonl",
                    "featuremap_path": str(fmap_path),
                },
                "model": model_cfg,
                "input": input_cfg,
            }))
            gen_mix.run()

            cal = gen_mix.result["calibration_summary"]
            self.assertTrue(cal["calibrated"])
            self.assertAlmostEqual(cal["calibrated_ctr"], 0.75, delta=0.01)
            self.assertAlmostEqual(cal["calibrated_cvr"], 0.20, delta=0.01)

            mix_rows = [json.loads(line) for line in Path(gen_mix.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(mix_rows), 600)
            vid_ratio = sum(1 for r in mix_rows if r["is_video"] == "1") / len(mix_rows)
            self.assertAlmostEqual(vid_ratio, 0.80, delta=0.06)
            actual_ctr = sum(r["is_click"] for r in mix_rows) / len(mix_rows)
            actual_cvr = sum(r["is_conversion"] for r in mix_rows) / len(mix_rows)
            self.assertAlmostEqual(actual_ctr, 0.75, delta=0.07)
            self.assertAlmostEqual(actual_cvr, 0.20, delta=0.06)
            # Hour 20 had 4x multiplier vs hour 10 (equal empirical count), so hour 20 should dominate.
            hour_counts = Counter((parse_event_timestamp(r["req_time"]) // 3600) % 24 for r in mix_rows)
            self.assertGreater(hour_counts[20], hour_counts[10] * 2)

            # 3) Run AdCSPPFlowEvaluateTask and verify Section 7 conditional adherence report
            prev_cfg = getattr(gv, "TOTAL_CONFIG", None)
            gv.TOTAL_CONFIG = EasyDict({
                "input": input_cfg,
                "model": model_cfg,
                "adcsp_flow_generate": {
                    "num_records": 600,
                    "condition": cond_cfg,
                    "output": {
                        "output_dir": str(out_dir),
                        "file_name": "mix_cal.jsonl",
                        "featuremap_path": str(fmap_path),
                    },
                },
            })
            try:
                ev = AdCSPPFlowEvaluateTask(EasyDict({
                    "type": "AdCSPPFlowEvaluateTask",
                    "output_dir": str(out_dir),
                    "report_prefix": "cond_eval",
                    "save_report": True,
                    "generated_traffic_path": str(gen_mix.result["traffic_path"]),
                    "condition": cond_cfg,
                    "model": model_cfg,
                    "input": input_cfg,
                }))
                ev.test_dataset = dataset
                ev.run()
            finally:
                gv.TOTAL_CONFIG = prev_cfg

            self.assertIn("condition_adherence", ev.result)
            adherence = ev.result["condition_adherence"]
            self.assertTrue(adherence["all_hard_conditions_met"])
            self.assertEqual(adherence["time_window"]["in_window_rate"], 1.0)
            self.assertLess(adherence["target_mix"]["is_video"]["max_abs_error"], 0.06)
            md_text = Path(ev.result["report_paths"]["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("条件生成命中率与达标评估", md_text)
            self.assertIn("目标配比达标情况", md_text)
            self.assertIn("目标行为率校准", md_text)

    def test_range_filters_on_context_and_profile_numeric_features(self):
        features, labels, fmap, model_cfg, input_cfg = _make_rich_dataset_and_fmap()
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(24)

        with tempfile.TemporaryDirectory() as directory:
            fmap_path = Path(directory) / "fmap.json"
            fmap_path.write_text(json.dumps(fmap), encoding="utf-8")
            ckpt = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "prior.json"
            out_dir = Path(directory) / "out"

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "featuremap_path": str(fmap_path),
                "epochs": 1,
                "train_chunk_examples": 48,
                "user_batch_size": 16,
                "model": model_cfg,
                "input": input_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            # slot_quality_score in dataset is 50..54; auid_ctr_90d is 0.10..0.19.
            # Filter context: slot_quality_score >= 52 (using [52, None])
            # Filter profile: 0.14 < auid_ctr_90d <= 0.18 (using {"gt": 0.14, "lte": 0.18})
            cond_cfg = {
                "enabled": True,
                "range_filters": {
                    "slot_quality_score": [52, None],
                    "auid_ctr_90d": {"gt": 0.14, "lte": 0.18},
                },
            }
            gen = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_records": 50,
                "num_steps": 1,
                "num_workers": 1,
                "keep_in_memory": False,
                "condition": cond_cfg,
                "output": {
                    "save_traffic": True,
                    "sharded": False,
                    "output_dir": str(out_dir),
                    "file_name": "range_gen.jsonl",
                    "featuremap_path": str(fmap_path),
                },
                "model": model_cfg,
                "input": input_cfg,
            }))
            gen.run()

            rows = [json.loads(line) for line in Path(gen.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 50)
            for r in rows:
                self.assertGreaterEqual(float(r["slot_quality_score"]), 52.0)
                self.assertGreater(float(r["auid_ctr_90d"]), 0.14)
                self.assertLessEqual(float(r["auid_ctr_90d"]), 0.18 + 1e-6)

            # Evaluate Section 7 range adherence report
            ev = AdCSPPFlowEvaluateTask(EasyDict({
                "type": "AdCSPPFlowEvaluateTask",
                "output_dir": str(out_dir),
                "report_prefix": "range_eval",
                "save_report": True,
                "generated_traffic_path": str(gen.result["traffic_path"]),
                "condition": cond_cfg,
                "model": model_cfg,
                "input": input_cfg,
            }))
            ev.test_dataset = dataset
            ev.run()
            adherence = ev.result["condition_adherence"]
            self.assertTrue(adherence["all_hard_conditions_met"])
            self.assertEqual(adherence["range_filters"]["slot_quality_score"]["hit_rate"], 1.0)
            self.assertEqual(adherence["range_filters"]["auid_ctr_90d"]["hit_rate"], 1.0)
            md_text = Path(ev.result["report_paths"]["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("数值区间命中率", md_text)
            self.assertIn("[52, +inf)", md_text)
            self.assertIn("(0.14, 0.18]", md_text)

            # Out-of-range filter raises an informative ValueError with prior_ranges diagnostic
            prior = AdCSPPFlowPrior.load(prior_path)
            impossible = compile_condition_spec({"enabled": True, "range_filters": {"slot_quality_score": [999, None]}})
            with self.assertRaises(ValueError) as ctx_err:
                ConditionalPriorSampler(prior, impossible)
            self.assertIn("prior_ranges", str(ctx_err.exception))

    def test_seven_day_weekday_vs_weekend_differentiated_learning_and_generation(self):
        """Train on a 7-day dataset with distinct weekday vs weekend diurnal curves, contexts,
        user profiles, and CTR; verify differentiated generation for Tuesday vs Saturday and day_type='weekend'."""
        from models.adcsp.fast_inference import FastAdCSPPModel, export_compiled_weights
        from models.adcsp.runtime_utils import epoch_day_of_week, epoch_hour, parse_event_timestamp

        # 2026-11-02 (Mon) .. 2026-11-08 (Sun): full 7-day week
        # Weekdays (Mon-Fri): peak at hour 09, slot_form="feed", auid_ctr_90d=0.10, low CTR
        # Weekends (Sat-Sun): peak at hour 21, slot_form="rewarded_video", auid_ctr_90d=0.90, high CTR
        rows = []
        uid_counter = 1
        for day_offset in range(7):
            date_str = f"2026-11-{2 + day_offset:02d}"
            is_wknd = day_offset >= 5
            for i in range(60):
                # 85% of weekday traffic at hour 09 (15% at hour 14);
                # 85% of weekend traffic at hour 21 (15% at hour 14)
                if is_wknd:
                    hour = 21 if i < 51 else 14
                    slot_id_code = 1002 if i < 51 else 1001
                    slot_form_code = 10 if i < 51 else 20  # 10=rewarded_video, 20=feed
                    ctr_90d = 0.90
                    is_click = 1.0 if (i % 5 != 0) else 0.0  # 80% CTR on weekend
                else:
                    hour = 9 if i < 51 else 14
                    slot_id_code = 1001
                    slot_form_code = 20  # feed
                    ctr_90d = 0.10
                    is_click = 1.0 if (i % 10 == 0) else 0.0  # 10% CTR on weekday
                ts_code = 5000 + day_offset * 100 + hour
                rows.append((
                    uid_counter,
                    slot_id_code,
                    slot_form_code,
                    1 if is_wknd else 0,
                    50.0,
                    ctr_90d,
                    ts_code,
                    is_click,
                    0.0,
                    f"{date_str} {hour:02d}:{(i % 60):02d}:00",
                ))
                uid_counter += 1

        fmap = {
            "slot_id,slot_weekday": 1001,
            "slot_id,slot_weekend": 1002,
            "slot_form,rewarded_video": 10,
            "slot_form,feed": 20,
            "is_video,0": 0,
            "is_video,1": 1,
        }
        seen_ts_codes = set()
        for r in rows:
            if r[6] not in seen_ts_codes:
                fmap[f"req_time,{r[9]}"] = r[6]
                seen_ts_codes.add(r[6])
            fmap[f"auid,u_{r[0]}"] = r[0]

        n = len(rows)
        features = {
            "auid": tf.constant([[r[0]] for r in rows], dtype=tf.int64),
            "slot_id": tf.constant([[r[1]] for r in rows], dtype=tf.int64),
            "slot_form": tf.constant([[r[2]] for r in rows], dtype=tf.int64),
            "is_video": tf.constant([[r[3]] for r in rows], dtype=tf.int64),
            "slot_quality_score": tf.constant([[r[4]] for r in rows], dtype=tf.float32),
            "auid_ctr_90d": tf.constant([[r[5]] for r in rows], dtype=tf.float32),
            "req_time": tf.constant([[r[6]] for r in rows], dtype=tf.int64),
        }
        labels = {
            "label": tf.constant([[r[7]] for r in rows], dtype=tf.float32),
            "label_keyaction": tf.constant([[r[8]] for r in rows], dtype=tf.float32),
        }
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(128)
        model_cfg = {
            "latent_dim": 8,
            "static_dim": 8,
            "context_dim": 8,
            "hidden_dim": 16,
            "seed": 11,
            "feature_schema": {
                "user_id_field": "auid",
                "event_timestamp_field": "req_time",
                "static_categorical_fields": [],
                "static_numeric_fields": ["auid_ctr_90d"],
                "sequence_fields": [],
                "context_categorical_fields": ["slot_id", "slot_form", "is_video"],
                "context_numeric_fields": ["slot_quality_score"],
                "labels": {"click": "label", "conversion": "label_keyaction"},
            },
        }
        input_cfg = {
            "input_column": {
                "sparse": [
                    {"name": "auid", "data_type": "int64", "seq_max_length": 1},
                    {"name": "slot_id", "data_type": "int64", "seq_max_length": 1},
                    {"name": "slot_form", "data_type": "int64", "seq_max_length": 1},
                    {"name": "is_video", "data_type": "int64", "seq_max_length": 1},
                    {"name": "req_time", "data_type": "int64", "seq_max_length": 1},
                ],
                "dense": [
                    {"name": "slot_quality_score", "data_type": "float32", "seq_max_length": 1},
                    {"name": "auid_ctr_90d", "data_type": "float32", "seq_max_length": 1},
                ],
                "labels": [
                    {"name": "label", "data_type": "float32", "seq_max_length": 1},
                    {"name": "label_keyaction", "data_type": "float32", "seq_max_length": 1},
                ],
            }
        }

        with tempfile.TemporaryDirectory() as directory:
            fmap_path = Path(directory) / "featureMap.json"
            fmap_path.write_text(json.dumps(fmap), encoding="utf-8")
            ckpt = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "prior.json"
            out_dir = Path(directory) / "out"
            model_cfg["featuremap_path"] = str(fmap_path)

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "epochs": 12,
                "user_batch_size": 64,
                "learning_rate": 0.01,
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "model": model_cfg,
                "input": input_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            # 1) Prior recorded exact 7x24 temporal_counts_by_dow & per-date counts
            prior = AdCSPPFlowPrior.load(prior_path)
            self.assertEqual(len(prior.temporal_counts_by_dow), 7)
            self.assertEqual(len(prior.temporal_counts_by_date), 7)
            # Tuesday (dow=1) peaks at hour 9; Saturday (dow=5) peaks at hour 21
            self.assertGreater(prior.temporal_counts_by_dow[1][9], prior.temporal_counts_by_dow[1][21])
            self.assertGreater(prior.temporal_counts_by_dow[5][21], prior.temporal_counts_by_dow[5][9])

            # 2) Behavior model TF vs FastAdCSPPModel parity + calendar-temporal sensitivity
            from inputs.adcsp.schema import ExposureContext, UserState

            state = UserState(
                user_id="test_u",
                static_embedding=np.zeros((8,), dtype=np.float32),
                latent_state=np.zeros((8,), dtype=np.float32),
                last_update_timestamp=0,
                static_features={"auid_ctr_90d": 0.5},
                dynamic_features={},
                sequence_features={},
            )
            ctx_tue = ExposureContext(
                impression_id="imp_tue",
                event_timestamp=parse_event_timestamp("2026-11-03 14:00:00"),
                slot_id="1001",
                features={"slot_id": 1001, "slot_form": 20, "is_video": 0, "slot_quality_score": 50.0},
            )
            ctx_sat = ExposureContext(
                impression_id="imp_sat",
                event_timestamp=parse_event_timestamp("2026-11-07 14:00:00"),
                slot_id="1001",
                features={"slot_id": 1001, "slot_form": 20, "is_video": 0, "slot_quality_score": 50.0},
            )
            trained_model = train._model()
            train._build_all_weights(trained_model, state, ctx_tue, 30, 3600)
            trained_model.load_weights(str(ckpt))
            fast_model = FastAdCSPPModel(export_compiled_weights(trained_model))
            p_tue_tf = trained_model.click_probability(state, ctx_tue, 30)
            p_tue_fast = fast_model.click_probability(state, ctx_tue, 30)
            p_sat_tf = trained_model.click_probability(state, ctx_sat, 30)
            p_sat_fast = fast_model.click_probability(state, ctx_sat, 30)
            self.assertAlmostEqual(p_tue_tf, p_tue_fast, places=4)
            self.assertAlmostEqual(p_sat_tf, p_sat_fast, places=4)
            # Weekend click probability learned higher than weekday for identical user/context at 14:00
            self.assertGreater(p_sat_fast, p_tue_fast)

            # 3) Generate Saturday (2026-11-07) vs Tuesday (2026-11-03) and verify differentiation
            def _gen_for_condition(cond_dict, fname):
                task = AdCSPPFlowGenerateTask(EasyDict({
                    "type": "AdCSPPFlowGenerateTask",
                    "checkpoint_path": str(ckpt),
                    "flow_prior_path": str(prior_path),
                    "generate_from_prior": True,
                    "num_records": 200,
                    "num_steps": 1,
                    "num_workers": 1,
                    "keep_in_memory": False,
                    "condition": cond_dict,
                    "output": {
                        "save_traffic": True,
                        "sharded": False,
                        "output_dir": str(out_dir),
                        "file_name": fname,
                        "featuremap_path": str(fmap_path),
                    },
                    "model": model_cfg,
                    "input": input_cfg,
                }))
                task.run()
                return [
                    json.loads(line)
                    for line in Path(task.result["traffic_path"]).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]

            tue_rows = _gen_for_condition({"enabled": True, "time_window": {"date": "2026-11-03"}}, "tue.jsonl")
            sat_rows = _gen_for_condition({"enabled": True, "time_window": {"date": "2026-11-07"}}, "sat.jsonl")

            tue_hours = Counter(epoch_hour(parse_event_timestamp(r["req_time"])) for r in tue_rows)
            sat_hours = Counter(epoch_hour(parse_event_timestamp(r["req_time"])) for r in sat_rows)
            # Tuesday preserves Tuesday's morning peak (hour 9); Saturday preserves Saturday's evening peak (hour 21)
            self.assertGreater(tue_hours[9] / len(tue_rows), 0.70)
            self.assertEqual(tue_hours[21], 0)
            self.assertGreater(sat_hours[21] / len(sat_rows), 0.70)
            self.assertEqual(sat_hours[9], 0)

            # Tuesday generates feed contexts + weekday profiles; Saturday generates rewarded_video + weekend profiles
            tue_feed_rate = sum(1 for r in tue_rows if r["slot_form"] == "feed") / len(tue_rows)
            sat_rv_rate = sum(1 for r in sat_rows if r["slot_form"] == "rewarded_video") / len(sat_rows)
            self.assertGreater(tue_feed_rate, 0.90)
            self.assertGreater(sat_rv_rate, 0.70)
            self.assertLess(float(np.mean([r["auid_ctr_90d"] for r in tue_rows])), 0.25)
            self.assertGreater(float(np.mean([r["auid_ctr_90d"] for r in sat_rows])), 0.75)

            # 4) day_type="weekend" without explicit date restricts strictly to Sat/Sun and reports in Section 7
            wknd_cond = {"enabled": True, "time_window": {"day_type": "weekend"}}
            wknd_rows = _gen_for_condition(wknd_cond, "wknd.jsonl")
            wknd_dows = {epoch_day_of_week(parse_event_timestamp(r["req_time"])) for r in wknd_rows}
            self.assertTrue(wknd_dows.issubset({5, 6}))

            ev = AdCSPPFlowEvaluateTask(EasyDict({
                "type": "AdCSPPFlowEvaluateTask",
                "output_dir": str(out_dir),
                "report_prefix": "wknd_eval",
                "save_report": True,
                "generated_traffic_path": str(out_dir / "wknd.jsonl"),
                "condition": wknd_cond,
                "model": model_cfg,
                "input": input_cfg,
            }))
            ev.test_dataset = dataset
            ev.run()
            adherence = ev.result["condition_adherence"]
            self.assertTrue(adherence["all_hard_conditions_met"])
            self.assertEqual(adherence["time_window"]["in_day_filter_rate"], 1.0)
            self.assertEqual(adherence["time_window"]["weekend_ratio"], 1.0)
            md_text = Path(ev.result["report_paths"]["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("星期/周内周末筛选", md_text)


if __name__ == "__main__":
    unittest.main()
