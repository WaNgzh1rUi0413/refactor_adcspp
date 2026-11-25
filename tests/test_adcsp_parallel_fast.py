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


if __name__ == "__main__":
    unittest.main()
