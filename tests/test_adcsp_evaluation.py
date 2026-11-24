"""Tests for AdCSPP generation-quality evaluation (design section 11)."""

import unittest

from models.adcsp.evaluation import evaluate_constraints, evaluate_distributions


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


if __name__ == "__main__":
    unittest.main()
