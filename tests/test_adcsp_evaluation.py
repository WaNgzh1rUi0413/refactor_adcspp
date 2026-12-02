"""Tests for AdCSPP generation-quality evaluation (design section 11)."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from models.adcsp.evaluation import (
    TrafficFidelityEvaluator,
    evaluate_constraints,
    evaluate_distributions,
    evaluate_traffic_fidelity,
    jensen_shannon_divergence,
    ks_statistic_1d,
    population_stability_index,
    quantile_binned_divergence,
    save_evaluation_report,
    total_variation_distance,
    transition_matrix_metrics,
    wasserstein_1d,
)


class ConstraintMetricsTest(unittest.TestCase):
    def test_legal_stream_passes(self):
        events = [
            {"event_type": "EXPOSURE", "timestamp": 100, "impression_id": "i1"},
            {"event_type": "CLICK", "timestamp": 110, "impression_id": "i1", "click_id": "c1"},
            {"event_type": "CONVERSION", "timestamp": 400, "impression_id": "i1", "click_id": "c1"},
            {"event_type": "EXPOSURE", "timestamp": 200, "impression_id": "i2"},
            {"event_type": "NO_CLICK_EXPIRED", "timestamp": 230, "impression_id": "i2"},
        ]
        result = evaluate_constraints(events)
        self.assertTrue(result["all_passed"])
        self.assertEqual(result["total_events"], 5)

    def test_click_without_exposure_detected(self):
        events = [{"event_type": "CLICK", "timestamp": 110, "impression_id": "ghost", "click_id": "c1"}]
        result = evaluate_constraints(events)
        self.assertEqual(result["clicks_without_exposure"], 1)
        self.assertFalse(result["all_passed"])

    def test_click_before_exposure_and_conversion_before_click(self):
        events = [
            {"event_type": "EXPOSURE", "timestamp": 100, "impression_id": "i1"},
            {"event_type": "CLICK", "timestamp": 90, "impression_id": "i1", "click_id": "c1"},
            {"event_type": "CONVERSION", "timestamp": 80, "impression_id": "i1", "click_id": "c1"},
        ]
        result = evaluate_constraints(events)
        self.assertEqual(result["clicks_before_exposure"], 1)
        self.assertEqual(result["conversions_before_click"], 1)
        self.assertFalse(result["all_passed"])

    def test_conversion_without_click_detected(self):
        events = [
            {"event_type": "EXPOSURE", "timestamp": 100, "impression_id": "i1"},
            {"event_type": "CONVERSION", "timestamp": 400, "impression_id": "i1"},
        ]
        result = evaluate_constraints(events)
        self.assertEqual(result["conversions_without_click"], 1)

    def test_duplicate_exposure_detected(self):
        events = [
            {"event_type": "EXPOSURE", "timestamp": 100, "impression_id": "i1"},
            {"event_type": "EXPOSURE", "timestamp": 150, "impression_id": "i1"},
        ]
        result = evaluate_constraints(events)
        self.assertEqual(result["duplicate_exposures"], 1)


class DistributionMetricsTest(unittest.TestCase):
    def _rows(self, clicks):
        rows = []
        for user in range(4):
            for step in range(5):
                rows.append({
                    "auid": f"u{user}",
                    "slot_id": ["slot_a", "slot_b"][step % 2],
                    "is_click": int((user + step) % clicks == 0),
                    "is_conversion": 0,
                })
        return rows

    def test_generated_only_summary(self):
        result = evaluate_distributions(self._rows(2))
        gen = result["generated"]
        self.assertEqual(gen["rows"], 20)
        self.assertEqual(gen["users"], 4)
        self.assertEqual(gen["exposures_per_user"]["mean"], 5.0)
        self.assertAlmostEqual(sum(gen["slot_share"].values()), 1.0, places=6)
        self.assertNotIn("comparison", result)

    def test_comparison_block(self):
        result = evaluate_distributions(self._rows(2), real_rows=self._rows(2))
        self.assertIn("comparison", result)
        self.assertAlmostEqual(result["comparison"]["ctr_abs_delta"], 0.0, places=6)
        self.assertAlmostEqual(result["comparison"]["slot_share_psi"], 0.0, places=6)


class SixAxisFidelityEvaluationTest(unittest.TestCase):
    def test_statistical_primitives_exact_identities_and_disjoint_bounds(self):
        c1 = {"a": 60, "b": 40}
        c2 = {"c": 50, "d": 50}
        self.assertAlmostEqual(jensen_shannon_divergence(c1, c1), 0.0, places=9)
        self.assertAlmostEqual(jensen_shannon_divergence(c1, c2), 1.0, places=9)
        self.assertAlmostEqual(total_variation_distance(c1, c1), 0.0, places=9)
        self.assertAlmostEqual(total_variation_distance(c1, c2), 1.0, places=9)
        self.assertAlmostEqual(population_stability_index(c1, c1), 0.0, places=9)

        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [11.0, 12.0, 13.0, 14.0, 15.0]
        self.assertAlmostEqual(ks_statistic_1d(x, x), 0.0, places=9)
        self.assertAlmostEqual(ks_statistic_1d(x, y), 1.0, places=9)
        self.assertAlmostEqual(wasserstein_1d(x, x), 0.0, places=9)
        self.assertAlmostEqual(wasserstein_1d(x, y), 10.0, places=6)

        binned_same = quantile_binned_divergence(x, x, num_bins=5)
        self.assertAlmostEqual(binned_same["js_divergence"], 0.0, places=9)
        binned_diff = quantile_binned_divergence(x, y, num_bins=5)
        self.assertGreater(binned_diff["js_divergence"], 0.9)

        t_same = transition_matrix_metrics({("A", "B"): 10, ("B", "A"): 5}, {("A", "B"): 10, ("B", "A"): 5})
        self.assertAlmostEqual(t_same["pair_js_divergence"], 0.0, places=9)
        self.assertAlmostEqual(t_same["conditional_mae"], 0.0, places=9)

    def _sample_rows(self):
        return [
            {
                "auid": "u1",
                "logid": "l1",
                "req_time": "2026-11-01 10:00:00",
                "slot_id": "s1",
                "slot_form": "原生",
                "media_type_new": "内部媒体",
                "indu_name": "休闲游戏",
                "app_class1": "游戏",
                "game_type": "单机",
                "is_video": "0",
                "auid_ctr_90d": 0.1,
                "slot_quality_score": 50.0,
                "auid_hwdsp_clk_slotid_seq_time_365d": ["s0", "s2"],
                "auid_hwdsp_clk_ts_seq_time_365d": ["1793520000", "1793510000"],
                "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h": ["101000010003"],
                "is_click": 1,
                "is_conversion": 1,
                "exposure_count": 1,
                "click_count": 0,
                "conversion_count": 0,
                "last_exposure_slot": "s1",
                "last_exposure_timestamp": 1793527200,
            },
            {
                "auid": "u1",
                "logid": "l2",
                "req_time": "2026-11-01 10:05:00",
                "slot_id": "s2",
                "slot_form": "激励视频",
                "media_type_new": "三方游戏-app",
                "indu_name": "综合电商",
                "app_class1": "应用",
                "game_type": "非游戏",
                "is_video": "1",
                "auid_ctr_90d": 0.1,
                "slot_quality_score": 80.0,
                "auid_hwdsp_clk_slotid_seq_time_365d": ["s1", "s0", "s2"],
                "auid_hwdsp_clk_ts_seq_time_365d": ["1793527210", "1793520000", "1793510000"],
                "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h": ["101000010003"],
                "is_click": 0,
                "is_conversion": 0,
                "exposure_count": 2,
                "click_count": 1,
                "conversion_count": 1,
                "last_exposure_slot": "s2",
                "last_exposure_timestamp": 1793527500,
            },
            {
                "auid": "u2",
                "logid": "l3",
                "req_time": "2026-11-01 11:00:00",
                "slot_id": "s1",
                "slot_form": "原生",
                "media_type_new": "内部媒体",
                "indu_name": "休闲游戏",
                "app_class1": "游戏",
                "game_type": "单机",
                "is_video": "0",
                "auid_ctr_90d": 0.3,
                "slot_quality_score": 60.0,
                "auid_hwdsp_clk_slotid_seq_time_365d": ["s2"],
                "auid_hwdsp_clk_ts_seq_time_365d": ["1793525000"],
                "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h": [],
                "is_click": 0,
                "is_conversion": 0,
                "exposure_count": 1,
                "click_count": 0,
                "conversion_count": 0,
                "last_exposure_slot": "s1",
                "last_exposure_timestamp": 1793530800,
            },
        ]

    def test_identical_traffic_scores_perfect_and_exports_reports(self):
        rows = self._sample_rows()
        report = evaluate_traffic_fidelity(
            rows,
            rows,
            static_numeric_fields=["auid_ctr_90d"],
        )
        s = report["summary"]
        self.assertAlmostEqual(s["overall_fidelity_score"], 1.0, places=6)
        self.assertAlmostEqual(s["categorical_mean_js"], 0.0, places=6)
        self.assertAlmostEqual(s["numerical_mean_ks"], 0.0, places=6)
        self.assertAlmostEqual(s["numerical_mean_js"], 0.0, places=6)
        self.assertAlmostEqual(s["sequence_mean_length_js"], 0.0, places=6)
        self.assertAlmostEqual(s["sequence_mean_token_js"], 0.0, places=6)
        self.assertAlmostEqual(s["sequence_mean_bigram_js"], 0.0, places=6)
        self.assertAlmostEqual(s["hour_of_day_js"], 0.0, places=6)
        self.assertTrue(s["all_hard_logic_passed"])
        self.assertTrue(report["logic_checks"]["generated"]["all_strict_logic_passed"])

        # Per-feature metrics exist for every feature type
        self.assertIn("slot_form", report["categorical_features"])
        self.assertIn("slot_quality_score", report["numerical_features"])
        self.assertIn("auid_hwdsp_clk_slotid_seq_time_365d", report["sequence_features"])
        self.assertIn("age_ks_statistic", report["sequence_features"]["auid_hwdsp_clk_ts_seq_time_365d"])

        # Export JSON, CSV, and Markdown reports
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = save_evaluation_report(report, tmpdir, prefix="test_eval")
            self.assertTrue(Path(paths["json_path"]).exists())
            self.assertTrue(Path(paths["csv_path"]).exists())
            self.assertTrue(Path(paths["markdown_path"]).exists())
            loaded_json = json.loads(Path(paths["json_path"]).read_text(encoding="utf-8"))
            self.assertEqual(loaded_json["summary"]["generated_rows"], 3)
            with Path(paths["csv_path"]).open("r", encoding="utf-8") as handle:
                csv_rows = list(csv.DictReader(handle))
            csv_features = {r["feature_name"] for r in csv_rows}
            self.assertIn("slot_form", csv_features)
            self.assertIn("slot_quality_score", csv_features)
            self.assertIn("auid_hwdsp_clk_slotid_seq_time_365d", csv_features)
            md_text = Path(paths["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("非序列离散特征指标", md_text)
            self.assertIn("序列特征指标", md_text)

    def test_logic_checks_detect_every_violation_type(self):
        real = self._sample_rows()
        bad_gen = [
            {
                "auid": "u1",
                "logid": "dup_id",
                "req_time": "2026-11-01 10:10:00",
                "slot_id": "s1",
                "slot_form": "原生",
                "auid_ctr_90d": 0.1,
                "slot_quality_score": float("nan"),
                # Mismatched paired sequence lengths + future timestamp leakage + ascending order
                "auid_hwdsp_clk_slotid_seq_time_365d": ["s0"],
                "auid_hwdsp_clk_ts_seq_time_365d": ["1793510000", "1793999999"],
                # Conversion without click!
                "is_click": 0,
                "is_conversion": 1,
                "exposure_count": 2,  # wrong (should be 1)
                "click_count": 0,
                "last_exposure_slot": "wrong_slot",
                "last_exposure_timestamp": 1793527801,  # wrong
            },
            {
                "auid": "u1",
                "logid": "dup_id",  # duplicate logid
                "req_time": "2026-11-01 10:00:00",  # backwards timestamp!
                "slot_id": "s2",
                "slot_form": "原生",
                "auid_ctr_90d": 0.9,  # static feature drifted!
                "slot_quality_score": 50.0,
                "auid_hwdsp_clk_slotid_seq_time_365d": ["s0"],
                "auid_hwdsp_clk_ts_seq_time_365d": ["1793510000"],
                "is_click": 0,
                "is_conversion": 0,
                "exposure_count": 2,
                "click_count": 0,
                "last_exposure_slot": "s2",
                "last_exposure_timestamp": 1793527200,
                "extra_schema_col": 1,  # inconsistent schema!
            },
        ]
        evaluator = TrafficFidelityEvaluator(static_numeric_fields=["auid_ctr_90d"])
        evaluator.update_real_rows(real)
        evaluator.update_generated_rows(bad_gen)
        report = evaluator.finalize()
        logic = report["logic_checks"]["generated"]
        counts = logic["counts"]
        self.assertFalse(logic["all_hard_logic_passed"])
        self.assertEqual(counts["conversion_without_click"], 1)
        self.assertEqual(counts["non_monotonic_user_time"], 1)
        self.assertEqual(counts["future_clk_ts_leakage"], 1)
        self.assertEqual(counts["clk_ts_order_violations"], 1)
        self.assertEqual(counts["clk_seq_length_mismatch"], 1)
        self.assertEqual(counts["exposure_count_mismatch"], 1)
        self.assertEqual(counts["slot_last_exposure_mismatch"], 1)
        self.assertEqual(counts["timestamp_last_exposure_mismatch"], 1)
        self.assertEqual(counts["static_feature_drift"], 1)
        self.assertEqual(counts["duplicate_logids"], 1)
        self.assertEqual(counts["schema_inconsistency"], 1)
        self.assertEqual(counts["nan_or_inf_values"], 1)

    def test_concurrent_overlapping_clicks_pass_click_propagation_check(self):
        real = self._sample_rows()
        # Exposure 0 (t=0, s0) clicks at t+25; Exposure 1 (t=5, s1) clicks at t+15.
        # At Exposure 2 (t=100, gap=95>30), BOTH clicks have resolved:
        # click_count increased by +2 and s0 (latest click at t+25) is at index 0,
        # while s1 (prev exposure's click at t+15) is at index 1.
        concurrent_gen = [
            {
                "auid": "u_conc",
                "logid": "l0",
                "req_time": "2026-11-01 10:00:00",
                "slot_id": "s0",
                "is_click": 1,
                "is_conversion": 0,
                "exposure_count": 1,
                "click_count": 0,
                "last_exposure_slot": "s0",
                "last_exposure_timestamp": 1793527200,
                "auid_hwdsp_clk_slotid_seq_time_365d": [],
                "auid_hwdsp_clk_ts_seq_time_365d": [],
            },
            {
                "auid": "u_conc",
                "logid": "l1",
                "req_time": "2026-11-01 10:00:05",
                "slot_id": "s1",
                "is_click": 1,
                "is_conversion": 0,
                "exposure_count": 2,
                "click_count": 0,
                "last_exposure_slot": "s1",
                "last_exposure_timestamp": 1793527205,
                "auid_hwdsp_clk_slotid_seq_time_365d": [],
                "auid_hwdsp_clk_ts_seq_time_365d": [],
            },
            {
                "auid": "u_conc",
                "logid": "l2",
                "req_time": "2026-11-01 10:01:40",
                "slot_id": "s2",
                "is_click": 0,
                "is_conversion": 0,
                "exposure_count": 3,
                "click_count": 2,
                "last_exposure_slot": "s2",
                "last_exposure_timestamp": 1793527300,
                "auid_hwdsp_clk_slotid_seq_time_365d": ["s0", "s1"],
                "auid_hwdsp_clk_ts_seq_time_365d": ["1793527225", "1793527215"],
            },
        ]
        evaluator = TrafficFidelityEvaluator(click_window_seconds=30)
        evaluator.update_real_rows(real)
        evaluator.update_generated_rows(concurrent_gen)
        report = evaluator.finalize()
        logic = report["logic_checks"]["generated"]
        self.assertEqual(logic["counts"]["click_propagation_checked"], 1)
        self.assertEqual(logic["counts"]["click_propagation_mismatch"], 0)
        self.assertTrue(logic["all_hard_logic_passed"])


if __name__ == "__main__":
    unittest.main()
