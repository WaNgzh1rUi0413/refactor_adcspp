"""Tests for FastAdCSPPModel equivalence, streaming evaluators, and multi-process generation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from inputs.adcsp.schema import ExposureContext, UserProfile
from models.adcsp.fast_inference import FastAdCSPPModel
from models.adcsp.flow_prior import AdCSPPFlowPrior
from models.adcsp.model import AdCSPPModel
from models.adcsp.state import UserStateBuilder
from tasks.adcsp_flow import AdCSPPFlowGenerateTask, AdCSPPFlowTrainTask
from utils.easydict import EasyDict


class FastInferenceAndParallelTest(unittest.TestCase):
    def test_fast_numpy_model_matches_keras_model_numerically(self):
        profile = UserProfile(
            "u_equiv",
            {
                "normalized_tag2_id": "retail",
                "unifiled_tag_level3": ["commerce", "finance"],
                "auid_ctr_90d": 0.15,
                "auid_show_cnt_180d": 42.0,
            },
        )
        state = UserStateBuilder.build(
            profile,
            aggregate_features={
                "auid_hwdsp_clk_slotid_seq_time_365d": ["slot_a", "slot_b"],
                "auid_hwdsp_clk_ts_seq_time_365d": [1700000000, 1700000050],
            },
            latent_dim=16,
        )
        state.last_update_timestamp = 1700000050
        state.latent_state = np.linspace(-0.2, 0.3, 16, dtype=np.float32)

        ctx_a = ExposureContext(
            impression_id="imp-a",
            event_timestamp=1700000200,
            slot_id="slot_a",
            features={
                "slot_form": "feed",
                "indu_name": "commerce",
                "promotion_target": "purchase",
                "slot_quality_score": 0.85,
                "ad_id": "ad_1",
            },
        )
        ctx_b = ExposureContext(
            impression_id="imp-b",
            event_timestamp=1700000200,
            slot_id="slot_b",
            features={
                "slot_form": "search",
                "indu_name": "finance",
                "promotion_target": "register",
                "slot_quality_score": 0.65,
                "ad_id": "ad_2",
            },
        )

        keras_model = AdCSPPModel(latent_dim=16, static_dim=16, context_dim=16, hidden_dim=32, seed=11)
        # Build all sublayers including optional V2 heads.
        keras_model.differentiable_probabilities(state, ctx_a, 30, 3600, click_outcome=1)
        keras_model.transition_event(state, ctx_a, "EXPOSURE", ctx_a.event_timestamp)
        keras_model.exposure_opportunity_rate(state, ctx_a)
        keras_model.select_candidate(state, [ctx_a, ctx_b], valid_mask=[True, True])

        fast_model = FastAdCSPPModel.from_keras_model(keras_model)

        self.assertAlmostEqual(
            fast_model.click_probability(state, ctx_a, 30),
            keras_model.click_probability(state, ctx_a, 30),
            places=5,
        )
        for click_outcome in (0, 1):
            self.assertAlmostEqual(
                fast_model.conversion_probability(state, ctx_a, 3600, click_outcome=click_outcome),
                keras_model.conversion_probability(state, ctx_a, 3600, click_outcome=click_outcome),
                places=5,
            )

        tf_p_click, tf_p_conv_0 = keras_model.differentiable_probabilities(state, ctx_a, 30, 3600, click_outcome=0)
        _, tf_p_conv_1 = keras_model.differentiable_probabilities(state, ctx_a, 30, 3600, click_outcome=1)
        fast_p_click, fast_p_conv_0, fast_p_conv_1 = fast_model.predict_click_and_conversion(state, ctx_a, 30, 3600)
        self.assertAlmostEqual(fast_p_click, float(tf_p_click.numpy()), places=5)
        self.assertAlmostEqual(fast_p_conv_0, float(tf_p_conv_0.numpy()), places=5)
        self.assertAlmostEqual(fast_p_conv_1, float(tf_p_conv_1.numpy()), places=5)

        for event_type in ("EXPOSURE", "CLICK", "CONVERSION", "NO_CLICK_EXPIRED", "CONVERSION_EXPIRED"):
            tf_next = keras_model.transition_event(state, ctx_a, event_type, 1700000250)
            fast_next = fast_model.transition_event(state, ctx_a, event_type, 1700000250)
            np.testing.assert_allclose(fast_next.latent_state, tf_next.latent_state, atol=1e-5)
            self.assertEqual(fast_next.dynamic_features, tf_next.dynamic_features)
            self.assertEqual(fast_next.sequence_features, tf_next.sequence_features)

        self.assertAlmostEqual(
            fast_model.exposure_opportunity_rate(state, ctx_a),
            keras_model.exposure_opportunity_rate(state, ctx_a),
            places=5,
        )

        tf_idx, tf_logits, tf_probs = keras_model.select_candidate(state, [ctx_a, ctx_b], valid_mask=[True, False])
        fast_idx, fast_logits, fast_probs = fast_model.select_candidate(state, [ctx_a, ctx_b], valid_mask=[True, False])
        self.assertEqual(fast_idx, tf_idx)
        np.testing.assert_allclose(fast_probs, tf_probs.numpy(), atol=1e-5)
        self.assertAlmostEqual(float(fast_logits[0]), float(tf_logits.numpy()[0]), places=5)

    def test_prior_fit_respects_reservoir_caps(self):
        examples = []
        for i in range(20):
            profile = UserProfile(f"u_{i}", {"auid_ctr_90d": 0.1})
            state = UserStateBuilder.build(profile, latent_dim=4)
            ctx = ExposureContext(f"imp_{i}", 1000 + i * 10, f"slot_{i % 2}", {"slot_form": "feed"})
            examples.append(SimpleNamespace(state=state, context=ctx))
        prior = AdCSPPFlowPrior.fit(
            examples,
            seed=4,
            max_profiles=5,
            max_contexts=7,
            max_gaps=6,
            max_path_lengths=5,
        )
        self.assertEqual(len(prior.profiles), 5)
        self.assertEqual(len(prior.contexts), 7)
        self.assertEqual(len(prior.gaps), 6)
        self.assertEqual(len(prior.path_lengths), 5)

    def test_parallel_v1_prior_streaming_merged_and_sharded(self):
        features = {
            "auid": np.array([101, 102, 101, 102]),
            "slot_id": np.array([201, 202, 202, 201]),
            "logid": np.array([1000, 1010, 1060, 1070]),
            "auid_ctr_90d": np.array([0.1, 0.2, 0.1, 0.2], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[201], [202], [201], [202]]),
        }
        labels = {"label": np.array([1.0, 0.0, 1.0, 1.0]), "label_keyaction": np.array([1.0, 0.0, 0.0, 1.0])}
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(4)

        with tempfile.TemporaryDirectory() as directory:
            ckpt = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "adcsp_flow_prior.json"
            fmap_path = Path(directory) / "featureMap.json"
            fmap_path.write_text(json.dumps({"slot_id,decoded_s1": 201, "slot_id,decoded_s2": 202}), encoding="utf-8")

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "epochs": 1,
                "model": {"latent_dim": 8, "static_dim": 8, "context_dim": 8, "hidden_dim": 8},
            }))
            train.train_dataset = dataset
            train.run()

            # Merged single-file streaming with 2 workers & keep_in_memory=False.
            merged_gen = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_records": 24,
                "num_steps": 4,
                "start_timestamp": 1700000000,
                "num_workers": 2,
                "keep_in_memory": False,
                "sample": True,
                "model": {"latent_dim": 8, "static_dim": 8, "context_dim": 8, "hidden_dim": 8},
                "output": {
                    "save_traffic": True,
                    "sharded": False,
                    "output_dir": directory,
                    "file_name": "merged.jsonl",
                    "featuremap_path": str(fmap_path),
                },
            }))
            merged_gen.run()
            self.assertEqual(merged_gen.result["step_count"], 24)
            self.assertEqual(merged_gen.result["num_workers"], 2)
            self.assertEqual(merged_gen.results["trajectories"], [])
            self.assertTrue(merged_gen.result["constraint_report"]["all_passed"])
            self.assertEqual(merged_gen.result["distribution_report"]["generated"]["rows"], 24)
            lines = Path(merged_gen.result["traffic_path"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 24)
            first_row = json.loads(lines[0])
            self.assertIn(first_row["slot_id"], {"decoded_s1", "decoded_s2"})

            # Sharded output with 2 workers.
            sharded_gen = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_records": 20,
                "num_steps": 4,
                "start_timestamp": 1700000000,
                "num_workers": 2,
                "keep_in_memory": False,
                "sample": True,
                "model": {"latent_dim": 8, "static_dim": 8, "context_dim": 8, "hidden_dim": 8},
                "output": {
                    "save_traffic": True,
                    "sharded": True,
                    "output_dir": directory,
                    "file_name": "sharded.jsonl",
                },
            }))
            sharded_gen.run()
            self.assertEqual(len(sharded_gen.result["traffic_paths"]), 2)
            total_shard_lines = sum(
                len(Path(p).read_text(encoding="utf-8").splitlines())
                for p in sharded_gen.result["traffic_paths"]
            )
            self.assertEqual(total_shard_lines, 20)

    def test_parallel_v2_joint_streaming(self):
        features = {
            "auid": np.array(["u1", "u2"]),
            "slot_id": np.array(["201", "202"]),
            "logid": np.array([100, 160]),
            "auid_ctr_90d": np.array([0.1, 0.2], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([["201"], ["202"]]),
        }
        labels = {"label": np.array([1.0, 0.0]), "label_keyaction": np.array([1.0, 0.0])}
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(2)

        with tempfile.TemporaryDirectory() as directory:
            ckpt = Path(directory) / "model.weights.h5"
            prior_path = Path(directory) / "adcsp_flow_prior.json"
            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "epochs": 1,
                "model": {"latent_dim": 8, "static_dim": 8, "context_dim": 8, "hidden_dim": 8},
            }))
            train.train_dataset = dataset
            train.run()

            joint = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "generation_mode": "joint",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "candidate_pool": [{"slot_id": "201", "ad_id": "ad1"}, {"slot_id": "202", "ad_id": "ad2"}],
                "num_users": 4,
                "num_workers": 2,
                "keep_in_memory": False,
                "start_timestamp": 100,
                "horizon_seconds": 60,
                "sample": False,
                "model": {"latent_dim": 8, "static_dim": 8, "context_dim": 8, "hidden_dim": 8},
                "output": {
                    "save_traffic": True,
                    "output_dir": directory,
                    "file_name": "joint_parallel.jsonl",
                },
            }))
            joint.run()
            self.assertEqual(joint.result["user_count"], 4)
            self.assertEqual(joint.result["num_workers"], 2)
            self.assertEqual(joint.results["events"], [])
            self.assertTrue(joint.result["constraint_report"]["all_passed"])
            lines = Path(joint.result["traffic_path"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), joint.result["event_count"])
            self.assertGreater(len(lines), 0)

    def test_batched_gpu_forward_matches_single_example_unroll(self):
        from inputs.adcsp.tfrecord_adapter import AdCSPPExample
        from models.adcsp.batch_trainer import build_behavior_batches

        schema = {
            "static_categorical_fields": [],
            "static_numeric_fields": ["auid_ctr_90d"],
            "context_categorical_fields": ["slot_id", "slot_form"],
            "context_numeric_fields": ["slot_quality_score"],
            "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
        }
        model = AdCSPPModel(latent_dim=8, static_dim=8, context_dim=8, hidden_dim=16, seed=19, feature_config=schema)

        u1_state0 = UserStateBuilder.build(
            UserProfile("u1", {"auid_ctr_90d": 0.25}),
            aggregate_features={"auid_hwdsp_clk_slotid_seq_time_365d": ["s0"]},
            latent_dim=8,
            feature_config=schema,
        )
        u1_state1 = UserStateBuilder.build(
            UserProfile("u1", {"auid_ctr_90d": 0.25}),
            aggregate_features={"auid_hwdsp_clk_slotid_seq_time_365d": ["s0", "s1"]},
            latent_dim=8,
            feature_config=schema,
        )
        u2_state0 = UserStateBuilder.build(
            UserProfile("u2", {"auid_ctr_90d": -0.1}),
            aggregate_features={},
            latent_dim=8,
            feature_config=schema,
        )

        grouped = {
            "u1": [
                AdCSPPExample(u1_state0, ExposureContext("i1", 1700000100, "s1", {"slot_form": "feed", "slot_quality_score": 0.8}), 1.0, 0.0),
                AdCSPPExample(u1_state1, ExposureContext("i2", 1700000400, "s2", {"slot_form": "video", "slot_quality_score": 0.6}), 1.0, 1.0),
            ],
            "u2": [
                AdCSPPExample(u2_state0, ExposureContext("i3", 1700000200, "s1", {"slot_form": "feed", "slot_quality_score": 0.5}), 0.0, 0.0),
            ],
        }

        # Build weights via reference eager unroll and record reference probabilities.
        ref_probs = {}
        for uid, ex_list in grouped.items():
            latent = tf.zeros((8,), dtype=tf.float32)
            prev_ts = None
            ref_probs[uid] = []
            for ex in ex_list:
                state_copy = ex.state.clone()
                if prev_ts is not None:
                    state_copy.last_update_timestamp = prev_ts
                p_clk, p_conv = model.differentiable_probabilities(
                    state_copy, ex.context, 30, 3600, latent_state=latent, click_outcome=ex.is_click
                )
                ref_probs[uid].append((float(p_clk.numpy()), float(p_conv.numpy())))
                latent = model.differentiable_transition(latent, state_copy, ex.context, ex.is_click, ex.is_conversion)
                prev_ts = int(ex.context.event_timestamp)

        batches = build_behavior_batches(model, grouped, user_batch_size=8, max_steps_per_chunk=16)
        self.assertEqual(len(batches), 1)
        b = batches[0]
        b_clk, b_conv = model.forward_behavior_sequence_batch(
            tf.convert_to_tensor(b["static_cat"]),
            tf.convert_to_tensor(b["static_int"]),
            tf.convert_to_tensor(b["static_int_mask"]),
            tf.convert_to_tensor(b["static_num"]),
            tf.convert_to_tensor(b["ctx_cat"]),
            tf.convert_to_tensor(b["ctx_num"]),
            tf.convert_to_tensor(b["seq_ids"]),
            tf.convert_to_tensor(b["seq_masks"]),
            tf.convert_to_tensor(b["deltas"]),
            tf.convert_to_tensor(b["click_labels"]),
            tf.convert_to_tensor(b["conv_labels"]),
            tf.convert_to_tensor(b["valid_mask"]),
            30.0,
            3600.0,
            training=False,
        )
        # Batches are sorted by trajectory length: row 0 = u2 (len 1), row 1 = u1 (len 2).
        self.assertAlmostEqual(float(b_clk[0, 0].numpy()), ref_probs["u2"][0][0], places=5)
        self.assertAlmostEqual(float(b_conv[0, 0].numpy()), ref_probs["u2"][0][1], places=5)
        self.assertAlmostEqual(float(b_clk[1, 0].numpy()), ref_probs["u1"][0][0], places=5)
        self.assertAlmostEqual(float(b_conv[1, 0].numpy()), ref_probs["u1"][0][1], places=5)
        self.assertAlmostEqual(float(b_clk[1, 1].numpy()), ref_probs["u1"][1][0], places=5)
        self.assertAlmostEqual(float(b_conv[1, 1].numpy()), ref_probs["u1"][1][1], places=5)

    def test_prior_saves_compact_slot_indices_without_duplicating_contexts(self):
        examples = []
        for i in range(6):
            profile = UserProfile("u1", {"auid_ctr_90d": 0.1})
            state = UserStateBuilder.build(profile, latent_dim=4)
            ctx = ExposureContext(f"imp_{i}", 1000 + i * 30, f"slot_{i % 2}", {"slot_form": "feed"})
            examples.append(SimpleNamespace(state=state, context=ctx))
        prior = AdCSPPFlowPrior.fit(examples, seed=4)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "prior.json"
            prior.save(path)
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("contexts_by_prev_slot_indices", raw)
            self.assertNotIn("contexts_by_prev_slot", raw)
            loaded = AdCSPPFlowPrior.load(path)
            sampled = loaded.sample_context(UserProfile("u1", {}), 2000, previous_context=examples[0].context)
            self.assertIn(sampled.slot_id, {"slot_0", "slot_1"})

    def test_streaming_flow_prior_builder_caps_memory_across_chunks_and_remaps_slots(self):
        from models.adcsp.flow_prior import StreamingFlowPriorBuilder

        builder = StreamingFlowPriorBuilder(
            seed=9,
            max_profiles=6,
            max_contexts=8,
            max_gaps=7,
            max_path_lengths=6,
            max_contexts_per_slot=4,
        )
        for chunk_id in range(5):
            grouped = {}
            for u in range(4):
                uid = f"u_{chunk_id}_{u}"
                profile = UserProfile(uid, {"auid_ctr_90d": 0.1 * (u + 1)})
                state = UserStateBuilder.build(profile, latent_dim=4)
                grouped[uid] = [
                    SimpleNamespace(
                        state=state,
                        context=ExposureContext(f"imp_{uid}_0", 1700000000 + chunk_id * 100 + u, "slot_a", {"slot_form": "feed"}),
                    ),
                    SimpleNamespace(
                        state=state,
                        context=ExposureContext(f"imp_{uid}_1", 1700000030 + chunk_id * 100 + u, "slot_b", {"slot_form": "video"}),
                    ),
                ]
            builder.update_grouped(grouped)

        prior = builder.finalize()
        self.assertEqual(len(prior.profiles), 6)
        self.assertEqual(len(prior.contexts), 8)
        self.assertEqual(len(prior.gaps), 7)
        self.assertEqual(len(prior.path_lengths), 6)
        # Every remapped slot index must point to a valid surviving context.
        for idx_list in prior.contexts_by_prev_slot_indices.values():
            self.assertLessEqual(len(idx_list), 4)
            for idx in idx_list:
                self.assertGreaterEqual(idx, 0)
                self.assertLess(idx, len(prior.contexts))

    def test_streaming_chunked_training_runs_multi_chunk_and_multi_epoch(self):
        n = 12
        features = {
            "auid": np.array([f"u{i // 2}" for i in range(n)]),
            "slot_id": np.array([f"s{i % 3}" for i in range(n)]),
            "logid": np.array([1700000000 + i * 25 for i in range(n)]),
            "auid_ctr_90d": np.array([0.1 + 0.01 * i for i in range(n)], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[f"s{i % 3}"] for i in range(n)]),
        }
        labels = {
            "label": np.array([float(i % 2) for i in range(n)], dtype=np.float32),
            "label_keyaction": np.array([float(i % 4 == 1) for i in range(n)], dtype=np.float32),
        }
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(4)

        with tempfile.TemporaryDirectory() as directory:
            ckpt = Path(directory) / "stream_model.weights.h5"
            prior_path = Path(directory) / "stream_prior.json"
            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "epochs": 2,
                "train_chunk_examples": 5,
                "user_batch_size": 3,
                "log_every_batches": 2,
                "log_every_examples": 5,
                "model": {"latent_dim": 8, "static_dim": 8, "context_dim": 8, "hidden_dim": 8},
            }))
            train.train_dataset = dataset
            train.run()
            self.assertTrue(ckpt.exists())
            self.assertTrue(prior_path.exists())
            self.assertTrue(np.isfinite(train.result["loss"]))
            loaded_prior = AdCSPPFlowPrior.load(prior_path)
            self.assertGreater(len(loaded_prior.profiles), 0)
            self.assertGreater(len(loaded_prior.contexts), 0)

    def test_vectorized_hash_and_chunk_packer_match_scalar_path_exactly(self):
        from inputs.adcsp.tfrecord_adapter import AdCSPPTFRecordAdapter, prepare_batch
        from models.adcsp.batch_trainer import (
            build_behavior_batches,
            build_behavior_batches_from_chunk_arrays,
            decode_timestamps_vectorized,
        )
        from models.adcsp.runtime_utils import hash_feature_array, hash_feature_value

        # 1. Bit-exact scalar vs vectorized hash across positive, zero, negative int64, and digit strings.
        sample_ints = np.array([0, 1, 2001, 12755438, -869812587671988839, (1 << 62) - 1], dtype=np.int64)
        vec_h = hash_feature_array("slot_id", sample_ints, 4096)
        for i, v in enumerate(sample_ints):
            self.assertEqual(int(vec_h[i]), hash_feature_value("slot_id", int(v), 4096))
            self.assertEqual(int(vec_h[i]), hash_feature_value("slot_id", str(int(v)), 4096))
        sample_strs = np.array(["slot_a", "slot_b", "slot_a", "2001"])
        vec_s = hash_feature_array("slot_id", sample_strs, 4096)
        for i, s in enumerate(sample_strs):
            self.assertEqual(int(vec_s[i]), hash_feature_value("slot_id", str(s), 4096))

        # 2. Vectorized chunk packer matches legacy adapter.example() + build_behavior_batches() numerically.
        schema = {
            "user_id_field": "auid",
            "event_timestamp_field": "logid",
            "static_categorical_fields": [],
            "static_numeric_fields": ["auid_ctr_90d"],
            "context_categorical_fields": ["slot_id", "slot_form"],
            "context_numeric_fields": ["slot_quality_score", "site_paid_hour_top3_30d"],
            "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
            "labels": {"click": "label", "conversion": "label_keyaction"},
        }
        features_raw = {
            "auid": np.array([1001, 1002, 1001], dtype=np.int64),
            "slot_id": np.array([2001, 2002, 2003], dtype=np.int64),
            "slot_form": np.array([10, 11, 12], dtype=np.int64),
            "logid": np.array([1700000100, 1700000200, 1700000400], dtype=np.int64),
            "auid_ctr_90d": np.array([0.25, -0.1, 0.25], dtype=np.float32),
            "slot_quality_score": np.array([0.8, 0.5, 0.6], dtype=np.float32),
            "site_paid_hour_top3_30d": np.array([[10, 11, 0], [12, 0, 0], [18, 19, 20]], dtype=np.int64),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[901, 0], [0, 0], [901, 902]], dtype=np.int64),
        }
        labels_raw = {
            "label": np.array([1.0, 0.0, 1.0], dtype=np.float32),
            "label_keyaction": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
        adapter = AdCSPPTFRecordAdapter(feature_schema=schema)
        model = AdCSPPModel(latent_dim=8, static_dim=8, context_dim=8, hidden_dim=16, seed=23, feature_config=schema)

        features_np, labels_np = prepare_batch(features_raw, labels_raw)
        grouped = {}
        for idx in range(3):
            ex = adapter.example(features_np, labels_np, idx, latent_dim=8, feature_config=schema)
            grouped.setdefault(ex.state.user_id, []).append(ex)
        for exs in grouped.values():
            exs.sort(key=lambda item: item.context.event_timestamp)
        ref_batches = build_behavior_batches(model, grouped, user_batch_size=8, max_steps_per_chunk=16, max_seq_len=20)

        ts_i64 = decode_timestamps_vectorized(features_np["logid"], 3)
        vec_batches, _, _, _ = build_behavior_batches_from_chunk_arrays(
            model, adapter, features_np, labels_np, ts_i64, user_batch_size=8, max_steps_per_chunk=16, max_seq_len=20
        )

        # Build weights on ref batch, then compare forward probabilities for u1 (2 steps) and u2 (1 step).
        def _run(batch):
            clk, conv = model.forward_behavior_sequence_batch(
                tf.convert_to_tensor(batch["static_cat"]),
                tf.convert_to_tensor(batch["static_int"]),
                tf.convert_to_tensor(batch["static_int_mask"]),
                tf.convert_to_tensor(batch["static_num"]),
                tf.convert_to_tensor(batch["ctx_cat"]),
                tf.convert_to_tensor(batch["ctx_num"]),
                tf.convert_to_tensor(batch["seq_ids"]),
                tf.convert_to_tensor(batch["seq_masks"]),
                tf.convert_to_tensor(batch["deltas"]),
                tf.convert_to_tensor(batch["click_labels"]),
                tf.convert_to_tensor(batch["conv_labels"]),
                tf.convert_to_tensor(batch["valid_mask"]),
                30.0,
                3600.0,
                training=False,
            )
            return clk.numpy(), conv.numpy()

        ref_clk, ref_conv = _run(ref_batches[0])
        # ref_batches[0] has row 0 = u2 (len 1), row 1 = u1 (len 2).
        # vec_batches has batch 0 = single-step (u2), batch 1 = multi-step (u1).
        self.assertEqual(len(vec_batches), 2)
        v0_clk, v0_conv = _run(vec_batches[0])
        v1_clk, v1_conv = _run(vec_batches[1])
        self.assertAlmostEqual(float(v0_clk[0, 0]), float(ref_clk[0, 0]), places=5)
        self.assertAlmostEqual(float(v0_conv[0, 0]), float(ref_conv[0, 0]), places=5)
        np.testing.assert_allclose(v1_clk[0], ref_clk[1], atol=1e-5)
        np.testing.assert_allclose(v1_conv[0], ref_conv[1], atol=1e-5)

    def test_same_process_train_then_generate_restores_weights_strictly_without_mismatch(self):
        import logging

        n = 16
        features = {
            "auid": np.array([f"u{i // 2}" for i in range(n)]),
            "slot_id": np.array([f"s{i % 3}" for i in range(n)]),
            "logid": np.array([1700000000 + i * 60 for i in range(n)]),
            "auid_ctr_90d": np.array([0.1 + 0.01 * i for i in range(n)], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[f"s{i % 3}"] for i in range(n)]),
        }
        labels = {
            "label": np.array([1.0 if i % 2 == 0 else 0.0 for i in range(n)], dtype=np.float32),
            "label_keyaction": np.array([1.0 if i % 4 == 0 else 0.0 for i in range(n)], dtype=np.float32),
        }
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(8)
        model_cfg = {
            "latent_dim": 8,
            "static_dim": 8,
            "context_dim": 8,
            "hidden_dim": 8,
            "feature_schema": {
                "user_id_field": "auid",
                "event_timestamp_field": "logid",
                "static_categorical_fields": [],
                "static_numeric_fields": ["auid_ctr_90d"],
                "context_categorical_fields": ["slot_id"],
                "context_numeric_fields": [],
                "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
                "labels": {"click": "label", "conversion": "label_keyaction"},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            ckpt = Path(directory) / "strict_model.weights.h5"
            prior_path = Path(directory) / "strict_prior.json"
            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "epochs": 1,
                "train_chunk_examples": 16,
                "user_batch_size": 8,
                "model": model_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            gen = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_records": 10,
                "num_workers": 1,
                "keep_in_memory": False,
                "output": {"save_traffic": False},
                "model": model_cfg,
            }))
            with self.assertNoLogs(level=logging.WARNING):
                gen.run()
            self.assertEqual(gen.result["step_count"], 10)

    def test_sanitize_row_history_timestamps_drops_future_entries_symmetrically(self):
        from models.adcsp.parallel import sanitize_row_history_timestamps

        row = {
            "req_time": "2026-11-04 10:00:00",
            "last_exposure_timestamp": 1793786400,
            "auid_hwdsp_clk_ts_seq_time_365d": ["1793786350", "1793799999", "1793780000"],
            "auid_hwdsp_clk_slotid_seq_time_365d": ["s_new", "s_future_dirty", "s_old"],
            "auid_hwdsp_conv_ts_seq_time_365d": ["1793795000", "1793780000"],
            "auid_hwdsp_conv_slotid_seq_time_365d": ["c_dirty", "c_valid"],
            "auid_hwdsp_conv_evttyp_seq_time_365d": ["e_dirty", "e_valid"],
            "auid_hwdsp_conv_ocpx_trgt_seq_time_365d": ["t_dirty", "t_valid"],
        }
        sanitize_row_history_timestamps(row)
        self.assertEqual(row["auid_hwdsp_clk_ts_seq_time_365d"], ["1793786350", "1793780000"])

        # Out-of-order timestamps must be reordered descending symmetrically with paired slot IDs
        row_ooo = {
            "req_time": "2026-11-04 10:00:00",
            "last_exposure_timestamp": 1793786400,
            "auid_hwdsp_clk_ts_seq_time_365d": ["1793780000", "1793786350", "1793799999", "1793785000"],
            "auid_hwdsp_clk_slotid_seq_time_365d": ["s_oldest", "s_newest", "s_future", "s_mid"],
        }
        sanitize_row_history_timestamps(row_ooo)
        self.assertEqual(
            row_ooo["auid_hwdsp_clk_ts_seq_time_365d"],
            ["1793786350", "1793785000", "1793780000"],
        )
        self.assertEqual(
            row_ooo["auid_hwdsp_clk_slotid_seq_time_365d"],
            ["s_newest", "s_mid", "s_oldest"],
        )
        self.assertEqual(row["auid_hwdsp_clk_slotid_seq_time_365d"], ["s_new", "s_old"])
        self.assertEqual(row["auid_hwdsp_conv_ts_seq_time_365d"], ["1793780000"])
        self.assertEqual(row["auid_hwdsp_conv_slotid_seq_time_365d"], ["c_valid"])
        self.assertEqual(row["auid_hwdsp_conv_evttyp_seq_time_365d"], ["e_valid"])
        self.assertEqual(row["auid_hwdsp_conv_ocpx_trgt_seq_time_365d"], ["t_valid"])

    def test_prior_only_real_user_ids_disjoint_across_workers_and_decoded(self):
        import json as _json

        n_users = 12
        # 24 rows across 12 distinct real auid indices (101..112)
        auid_ids = [101 + (i // 2) for i in range(n_users * 2)]
        features = {
            "auid": np.array(auid_ids, dtype=np.int64),
            "slot_id": np.array([201 + (i % 3) for i in range(n_users * 2)], dtype=np.int64),
            "logid": np.array([1700000000 + i * 120 for i in range(n_users * 2)], dtype=np.int64),
            "auid_ctr_90d": np.array([0.2 for _ in range(n_users * 2)], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[201] for _ in range(n_users * 2)], dtype=np.int64),
        }
        labels = {
            "label": np.array([1.0 if i % 2 == 0 else 0.0 for i in range(n_users * 2)], dtype=np.float32),
            "label_keyaction": np.array([0.0 for _ in range(n_users * 2)], dtype=np.float32),
        }
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(12)
        fmap_dict = {f"auid,real_user_{uid}": uid for uid in range(101, 101 + n_users)}
        fmap_dict.update({f"slot_id,real_slot_{sid}": sid for sid in (201, 202, 203)})
        model_cfg = {
            "latent_dim": 8,
            "static_dim": 8,
            "context_dim": 8,
            "hidden_dim": 8,
            "feature_schema": {
                "user_id_field": "auid",
                "event_timestamp_field": "logid",
                "static_categorical_fields": [],
                "static_numeric_fields": ["auid_ctr_90d"],
                "context_categorical_fields": ["slot_id"],
                "context_numeric_fields": [],
                "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
                "labels": {"click": "label", "conversion": "label_keyaction"},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "out"
            ckpt = Path(directory) / "real_uid_model.weights.h5"
            prior_path = Path(directory) / "real_uid_prior.json"
            fmap_path = Path(directory) / "fmap.json"
            fmap_path.write_text(_json.dumps(fmap_dict), encoding="utf-8")

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "epochs": 1,
                "train_chunk_examples": 24,
                "user_batch_size": 8,
                "prior_max_user_ids": 100,
                "model": model_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            loaded_prior = AdCSPPFlowPrior.load(prior_path)
            self.assertEqual(len(loaded_prior.user_id_pool), n_users)
            self.assertEqual(set(loaded_prior.user_id_pool), set(range(101, 101 + n_users)))
            # Disjoint strided slices across 2 workers
            s0 = set(loaded_prior.worker_user_ids(0, 2))
            s1 = set(loaded_prior.worker_user_ids(1, 2))
            self.assertEqual(len(s0 & s1), 0)
            self.assertEqual(len(s0 | s1), n_users)

            # Generate 10 users (<= 12 real IDs) across 2 workers with sharded output & featuremap decode
            gen = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "use_real_user_ids": True,
                "num_users": 10,
                "num_steps": 2,
                "num_workers": 2,
                "keep_in_memory": False,
                "output": {
                    "save_traffic": True,
                    "sharded": True,
                    "output_dir": str(out_dir),
                    "file_name": "real_uid_gen.jsonl",
                    "featuremap_path": str(fmap_path),
                },
                "model": model_cfg,
            }))
            gen.run()

            rows = []
            for p in gen.result["traffic_paths"]:
                with Path(p).open("r", encoding="utf-8") as handle:
                    rows.extend(_json.loads(line) for line in handle if line.strip())
            self.assertEqual(len(rows), 20)
            distinct_auids = {r["auid"] for r in rows}
            self.assertEqual(len(distinct_auids), 10)
            expected_real_auids = {f"real_user_{uid}" for uid in range(101, 101 + n_users)}
            self.assertTrue(distinct_auids.issubset(expected_real_auids))
            self.assertFalse(any(a.startswith("generated_user_") for a in distinct_auids))

    def test_empirical_prior_step0_uses_exact_training_timestamp_without_gap_shift(self):
        import json as _json

        # Training users have step-0 at 10:00:00 (epoch 1793527200) and a huge 2-hour gap (7200s) to step-1.
        # Under prior-only mode with start_timestamp=None, generated step-0 must stay at 10:00:00
        # (NOT shifted right to 12:00:00), while step-1 advances by +7200s to 12:00:00.
        t0 = 1793527200  # 2026-11-01 10:00:00 UTC
        gap = 7200       # +2h -> 12:00:00 UTC
        features = {
            "auid": np.array([101, 101, 102, 102], dtype=np.int64),
            "slot_id": np.array([201, 202, 201, 202], dtype=np.int64),
            "req_time": np.array([1, 2, 1, 2], dtype=np.int64),
            "auid_ctr_90d": np.array([0.2, 0.2, 0.3, 0.3], dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[201]] * 4, dtype=np.int64),
        }
        labels = {
            "label": np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "label_keyaction": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        }
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(4)
        fmap_dict = {
            "req_time,2026-11-01 10:00:00": 1,
            "req_time,2026-11-01 12:00:00": 2,
            "slot_id,slot_a": 201,
            "slot_id,slot_b": 202,
        }
        model_cfg = {
            "latent_dim": 8,
            "static_dim": 8,
            "context_dim": 8,
            "hidden_dim": 8,
            "feature_schema": {
                "user_id_field": "auid",
                "event_timestamp_field": "req_time",
                "static_categorical_fields": [],
                "static_numeric_fields": ["auid_ctr_90d"],
                "context_categorical_fields": ["slot_id"],
                "context_numeric_fields": [],
                "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
                "labels": {"click": "label", "conversion": "label_keyaction"},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "out"
            ckpt = Path(directory) / "ts_model.weights.h5"
            prior_path = Path(directory) / "ts_prior.json"
            fmap_path = Path(directory) / "fmap.json"
            fmap_path.write_text(_json.dumps(fmap_dict), encoding="utf-8")

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "featuremap_path": str(fmap_path),
                "epochs": 1,
                "train_chunk_examples": 16,
                "user_batch_size": 4,
                "model": model_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            gen = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_users": 2,
                "num_steps": 2,
                "start_timestamp": None,
                "num_workers": 1,
                "keep_in_memory": False,
                "output": {
                    "save_traffic": True,
                    "sharded": False,
                    "output_dir": str(out_dir),
                    "file_name": "ts_gen.jsonl",
                    "featuremap_path": str(fmap_path),
                },
                "model": model_cfg,
            }))
            gen.run()

            rows = [_json.loads(line) for line in Path(gen.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 4)
            # Every user's step-0 starts right at 10:00:00 (not shifted by +2h) and step-1 is at 12:00:00.
            self.assertEqual([r["req_time"] for r in rows], [
                "2026-11-01 10:00:00",
                "2026-11-01 12:00:00",
                "2026-11-01 10:00:00",
                "2026-11-01 12:00:00",
            ])

    def test_cross_chunk_bottom_k_recovers_true_path_lengths_and_profile_binding(self):
        """Users split across multiple streaming chunks must still recover exact global
        path lengths, cross-day gaps, daily path lengths, and profile-to-length binding."""
        import json as _json
        from models.adcsp.flow_prior import AdCSPPFlowPrior

        # 10 high-activity users (auid_show_cnt_180d=1000) appear once in each of 5 days (5 separate chunks)
        # 10 low-activity users (auid_show_cnt_180d=10) appear once on day 0 only
        # Total = 60 rows; train_chunk_examples = 10 forces 6 chunks so NO user appears twice in one chunk!
        auids = []
        slots = []
        req_codes = []
        show_cnts = []
        labels_clk = []
        labels_conv = []
        fmap_dict = {"slot_id,s1": 101}
        for day in range(5):
            code = 9001 + day
            fmap_dict[f"req_time,2026-11-{day + 1:02d} 12:00:00"] = code
            for u in range(10):
                uid = 1000 + u
                fmap_dict[f"auid,hi_{uid}"] = uid
                auids.append(uid)
                slots.append(101)
                req_codes.append(code)
                show_cnts.append(1000.0)
                labels_clk.append(1.0 if day % 2 == 0 else 0.0)
                labels_conv.append(0.0)
        for u in range(10):
            uid = 2000 + u
            fmap_dict[f"auid,lo_{uid}"] = uid
            auids.append(uid)
            slots.append(101)
            req_codes.append(9001)
            show_cnts.append(10.0)
            labels_clk.append(0.0)
            labels_conv.append(0.0)

        n = len(auids)
        features = {
            "auid": np.array(auids, dtype=np.int64),
            "slot_id": np.array(slots, dtype=np.int64),
            "req_time": np.array(req_codes, dtype=np.int64),
            "auid_show_cnt_180d": np.array(show_cnts, dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[101] for _ in range(n)], dtype=np.int64),
        }
        labels = {
            "label": np.array(labels_clk, dtype=np.float32),
            "label_keyaction": np.array(labels_conv, dtype=np.float32),
        }
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(10)
        model_cfg = {
            "latent_dim": 8,
            "static_dim": 8,
            "context_dim": 8,
            "hidden_dim": 8,
            "feature_schema": {
                "user_id_field": "auid",
                "event_timestamp_field": "req_time",
                "static_categorical_fields": [],
                "static_numeric_fields": ["auid_show_cnt_180d"],
                "context_categorical_fields": ["slot_id"],
                "context_numeric_fields": [],
                "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
                "labels": {"click": "label", "conversion": "label_keyaction"},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "out"
            ckpt = Path(directory) / "cross_chunk.weights.h5"
            prior_path = Path(directory) / "cross_chunk_prior.json"
            fmap_path = Path(directory) / "fmap.json"
            fmap_path.write_text(_json.dumps(fmap_dict), encoding="utf-8")

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "featuremap_path": str(fmap_path),
                "epochs": 1,
                "train_chunk_examples": 10,
                "prior_max_contexts": 500,
                "prior_max_tracked_users": 1000,
                "user_batch_size": 10,
                "model": model_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            prior = AdCSPPFlowPrior.load(prior_path)
            stats = prior.trajectory_stats
            # Exact cross-chunk recovery despite 10-row chunking!
            self.assertEqual(stats["unique_auids_est"], 20)
            self.assertAlmostEqual(stats["avg_exposures_per_user"], 3.0, places=5)
            self.assertAlmostEqual(stats["single_exposure_ratio"], 0.5, places=5)
            self.assertAlmostEqual(stats["daily_avg_exposures_per_user"], 1.0, places=5)
            self.assertEqual(len(prior.profiles), 20)
            # Profile <-> path_length binding verified
            hi_pls = [p["path_length"] for p in prior.profiles if p["static_features"]["auid_show_cnt_180d"] > 500]
            lo_pls = [p["path_length"] for p in prior.profiles if p["static_features"]["auid_show_cnt_180d"] < 500]
            self.assertEqual(hi_pls, [5] * 10)
            self.assertEqual(lo_pls, [1] * 10)
            # Cross-day gaps (86400s) recovered accurately
            self.assertTrue(all(g == 86400 for g in prior.gaps))

            # Unconditional generation preserves multi-step high-activity exposure weighting (~835 vs 505 unweighted)
            gen = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "use_real_user_ids": True,
                "num_records": 300,
                "start_timestamp": None,
                "num_workers": 1,
                "keep_in_memory": False,
                "output": {
                    "save_traffic": True,
                    "sharded": False,
                    "output_dir": str(out_dir),
                    "file_name": "cross_chunk_gen.jsonl",
                    "featuremap_path": str(fmap_path),
                },
                "model": model_cfg,
            }))
            gen.run()
            gen_rows = [_json.loads(line) for line in Path(gen.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(gen_rows), 300)
            mean_show_cnt = float(np.mean([r["auid_show_cnt_180d"] for r in gen_rows]))
            # True exposure-weighted mean = (50*1000 + 10*10) / 60 = 835.0; unweighted would be 505.0
            self.assertGreater(mean_show_cnt, 700.0)

    def test_unconditional_generation_stays_inside_core_window_and_preserves_diurnal_shape(self):
        """Dirty historical dates (e.g. 2026-05-31, 2026-10-15) and heavy multi-step users
        must NOT leak into other years or flatten the 0-23h diurnal curve."""
        import json as _json
        from models.adcsp.flow_prior import AdCSPPFlowPrior
        from models.adcsp.runtime_utils import epoch_hour, parse_event_timestamp

        auids, slots, req_codes, show_cnts, labels_clk, labels_conv = [], [], [], [], [], []
        fmap_dict = {"slot_id,s1": 101}
        ts_code_map: dict[str, int] = {}

        def _code_for(ts_str: str) -> int:
            if ts_str not in ts_code_map:
                code = 10000 + len(ts_code_map)
                ts_code_map[ts_str] = code
                fmap_dict[f"req_time,{ts_str}"] = code
            return ts_code_map[ts_str]

        # 5 heavy users: 14 exposures each across 2026-11-01..2026-11-07 strictly at 10:00 & 20:00
        for u in range(5):
            uid = 3000 + u
            fmap_dict[f"auid,heavy_{uid}"] = uid
            for day in range(7):
                for hr in (10, 20):
                    auids.append(uid)
                    slots.append(101)
                    req_codes.append(_code_for(f"2026-11-{day + 1:02d} {hr:02d}:15:00"))
                    show_cnts.append(500.0)
                    labels_clk.append(1.0 if hr == 20 else 0.0)
                    labels_conv.append(0.0)
        # 20 light users: 2 exposures each separated by 5 days (2026-11-01 10:00 and 2026-11-06 20:00)
        for u in range(20):
            uid = 4000 + u
            fmap_dict[f"auid,light_{uid}"] = uid
            for day, hr in ((1, 10), (6, 20)):
                auids.append(uid)
                slots.append(101)
                req_codes.append(_code_for(f"2026-11-{day:02d} {hr:02d}:30:00"))
                show_cnts.append(50.0)
                labels_clk.append(0.0)
                labels_conv.append(0.0)
        # Inject 2 dirty historical outlier rows (2026-05-31 and 2026-10-15) — one on a heavy user!
        for uid, dirty_ts in ((3000, "2026-05-31 03:00:00"), (9999, "2026-10-15 03:00:00")):
            fmap_dict[f"auid,dirty_{uid}"] = uid
            auids.append(uid)
            slots.append(101)
            req_codes.append(_code_for(dirty_ts))
            show_cnts.append(10.0)
            labels_clk.append(0.0)
            labels_conv.append(0.0)

        n = len(auids)
        features = {
            "auid": np.array(auids, dtype=np.int64),
            "slot_id": np.array(slots, dtype=np.int64),
            "req_time": np.array(req_codes, dtype=np.int64),
            "auid_show_cnt_180d": np.array(show_cnts, dtype=np.float32),
            "auid_hwdsp_clk_slotid_seq_time_365d": np.array([[101] for _ in range(n)], dtype=np.int64),
        }
        labels = {
            "label": np.array(labels_clk, dtype=np.float32),
            "label_keyaction": np.array(labels_conv, dtype=np.float32),
        }
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(32)
        model_cfg = {
            "latent_dim": 8,
            "static_dim": 8,
            "context_dim": 8,
            "hidden_dim": 8,
            "feature_schema": {
                "user_id_field": "auid",
                "event_timestamp_field": "req_time",
                "static_categorical_fields": [],
                "static_numeric_fields": ["auid_show_cnt_180d"],
                "context_categorical_fields": ["slot_id"],
                "context_numeric_fields": [],
                "sequence_fields": ["auid_hwdsp_clk_slotid_seq_time_365d"],
                "labels": {"click": "label", "conversion": "label_keyaction"},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "out"
            ckpt = Path(directory) / "core_win.weights.h5"
            prior_path = Path(directory) / "core_win_prior.json"
            fmap_path = Path(directory) / "fmap.json"
            fmap_path.write_text(_json.dumps(fmap_dict), encoding="utf-8")

            train = AdCSPPFlowTrainTask(EasyDict({
                "type": "AdCSPPFlowTrainTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "featuremap_path": str(fmap_path),
                "epochs": 1,
                "train_chunk_examples": 32,
                "user_batch_size": 16,
                "model": model_cfg,
            }))
            train.train_dataset = dataset
            train.run()

            prior = AdCSPPFlowPrior.load(prior_path)
            self.assertEqual(prior.trajectory_stats["outlier_dates_dropped"], 2)
            self.assertEqual(prior.trajectory_stats["outlier_rows_dropped"], 2)
            self.assertEqual(prior.core_window_start, parse_event_timestamp("2026-11-01 00:00:00"))
            self.assertEqual(prior.core_window_end, parse_event_timestamp("2026-11-07 23:59:59"))
            # Monster 154-day gap from 2026-05-31 must NOT pollute prior.gaps
            self.assertTrue(all(g <= 7 * 86400 for g in prior.gaps))

            gen = AdCSPPFlowGenerateTask(EasyDict({
                "type": "AdCSPPFlowGenerateTask",
                "checkpoint_path": str(ckpt),
                "flow_prior_path": str(prior_path),
                "generate_from_prior": True,
                "num_records": 400,
                "start_timestamp": None,
                "num_workers": 1,
                "keep_in_memory": False,
                "output": {
                    "save_traffic": True,
                    "sharded": False,
                    "output_dir": str(out_dir),
                    "file_name": "core_win_gen.jsonl",
                    "featuremap_path": str(fmap_path),
                },
                "model": model_cfg,
            }))
            gen.run()

            rows = [_json.loads(line) for line in Path(gen.result["traffic_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 400)
            for r in rows:
                ts = parse_event_timestamp(r["req_time"])
                self.assertGreaterEqual(ts, prior.core_window_start)
                self.assertLessEqual(ts, prior.core_window_end)
                # Diurnal shape 100% preserved: zero smearing into 03:00 AM or non-active hours!
                self.assertIn(epoch_hour(ts), {10, 20})

    def test_same_second_multiple_exposures_have_unique_impression_ids_and_valid_fsm(self):
        """A user with multiple exposures in the exact same second must not collide on impression_id in FSM."""
        from models.adcsp.flow_prior import AdCSPPFlowPrior
        from models.adcsp.generator import AdCSPPPathGenerator
        from models.adcsp.runtime_utils import parse_event_timestamp

        ts = parse_event_timestamp("2026-11-03 10:15:00")
        prior = AdCSPPFlowPrior(seed=7)
        prior.timestamp_field = "req_time"
        prior.profiles = [{
            "user_id": "u_same_sec",
            "static_features": {"auid_ctr_90d": 0.5},
            "dynamic_features": {},
            "sequence_features": {},
            "initial_timestamp": ts,
            "path_length": 6,
            "event_timestamps": [ts, ts, ts, ts, ts, ts],
        }]
        prior.contexts = [{
            "slot_id": "s1",
            "req_time": "2026-11-03 10:15:00",
            "__event_hour__": 10,
            "__event_dow__": 1,
        }]
        prior.gaps = [60]
        prior.path_lengths = [6]

        schema = {
            "static_categorical_fields": [],
            "static_numeric_fields": ["auid_ctr_90d"],
            "context_categorical_fields": ["slot_id"],
            "context_numeric_fields": [],
            "sequence_fields": [],
        }
        model = AdCSPPModel(latent_dim=8, static_dim=8, context_dim=8, hidden_dim=8, seed=7, feature_config=schema)
        gen = AdCSPPPathGenerator(model, click_window_seconds=30, conversion_window_seconds=3600, seed=7)
        profile, history, start_ts, bound_pl, planned_ts = prior.sample_user_session(user_id="u_same_sec")
        state = UserStateBuilder.build(profile, aggregate_features=history, latent_dim=8)
        steps = gen.generate(
            state=state,
            prior=prior,
            num_steps=bound_pl,
            start_timestamp=start_ts,
            sample=True,
            first_step_at_start=True,
            planned_timestamps=planned_ts,
        )
        self.assertEqual(len(steps), 6)
        imp_ids = [s.context.impression_id for s in steps]
        self.assertEqual(len(set(imp_ids)), 6)


if __name__ == "__main__":
    unittest.main()
