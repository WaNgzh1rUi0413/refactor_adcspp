"""Tests for FeatureMapDecoder."""

import json
import tempfile
import unittest
from pathlib import Path

from inputs.adcsp.feature_map_decoder import FeatureMapDecoder


class FeatureMapDecoderTest(unittest.TestCase):
    def test_basic_decode_index(self):
        featuremap = {
            "slot_id,w53s4q15vd": 9695,
            "auid_hwdsp_clk_ts_seq_time_365d,1788411870": 12105027,
            "auid_hwdsp_clk_ts_seq_time_365d,1786640766": 1235474,
        }
        decoder = FeatureMapDecoder(featuremap)
        self.assertEqual(decoder.decode_index(9695), ("slot_id", "w53s4q15vd"))
        self.assertEqual(decoder.decode_index(12105027), ("auid_hwdsp_clk_ts_seq_time_365d", "1788411870"))
        self.assertIsNone(decoder.decode_index(99999))

    def test_decode_list(self):
        featuremap = {
            "auid_hwdsp_clk_ts_seq_time_365d,1788411870": 100,
            "auid_hwdsp_clk_ts_seq_time_365d,1786640766": 101,
            "auid_hwdsp_clk_ts_seq_time_365d,1741223378": 102,
        }
        decoder = FeatureMapDecoder(featuremap)
        result = decoder.decode_list([100, 101, 102, 999])
        self.assertEqual(result, ["1788411870", "1786640766", "1741223378", None])

    def test_decode_row_with_sequences(self):
        featuremap = {
            "site_app_allias_id,115039397": 2773,
            "promotion_target,车祸沙盒模拟器": 289,
        }
        decoder = FeatureMapDecoder(featuremap)
        row = {
            "auid": "user123",
            "slot_id": "slot_a",
            "app_ids": [2773, 2773, 999],
            "targets": [289, 999],
        }
        decoder.decode_row(row, sequence_feature_names={"app_ids", "targets"})
        self.assertEqual(row["app_ids"], ["115039397", "115039397", None])
        self.assertEqual(row["targets"], ["车祸沙盒模拟器", None])
        self.assertEqual(row["auid"], "user123")

    def test_from_file(self):
        featuremap = {
            "slot_id,test_slot": 100,
            "auid_hwdsp_clk_ts_seq_time_365d,1234567": 200,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "featuremap.json"
            with open(path, "w") as f:
                json.dump(featuremap, f)
            decoder = FeatureMapDecoder.from_file(path)
            self.assertEqual(decoder.decode_index(100), ("slot_id", "test_slot"))
            self.assertEqual(decoder.decode_index(200), ("auid_hwdsp_clk_ts_seq_time_365d", "1234567"))

    def test_empty_featuremap_noop(self):
        decoder = FeatureMapDecoder({})
        self.assertIsNone(decoder.decode_index(123))
        self.assertEqual(decoder.decode_list([1, 2, 3]), [None, None, None])

    def test_none_featuremap_noop(self):
        decoder = FeatureMapDecoder(None)
        self.assertIsNone(decoder.decode_index(123))

    def test_decode_online_underscore_map_and_scalar(self):
        decoder = FeatureMapDecoder({
            "slot_id_7330": 42,
            "slot_form_5": 7,
        })
        row = {"slot_id": 42, "slot_form": 7, "unknown": 42}
        decoder.decode_row(row, scalar_feature_names={"slot_id", "slot_form"})
        self.assertEqual(row["slot_id"], "7330")
        self.assertEqual(row["slot_form"], "5")
        self.assertEqual(row["unknown"], 42)

    def test_known_feature_names_splits_underscore_values(self):
        decoder = FeatureMapDecoder(
            {
                "slot_form_feed_video": 10,
                "promotion_target_app_install_v2": 20,
            },
            known_feature_names={"slot_form", "promotion_target"},
        )
        self.assertEqual(decoder.decode_feature_value("slot_form", 10), "feed_video")
        self.assertEqual(decoder.decode_feature_value("promotion_target", 20), "app_install_v2")

    def test_feature_scoped_sequence_avoids_cross_feature_collision(self):
        decoder = FeatureMapDecoder({
            "feat_a,val_a": 1,
            "feat_b,val_b": 1,
        })
        self.assertEqual(decoder.decode_list([1], feature_name="feat_a"), ["val_a"])
        self.assertEqual(decoder.decode_list([1], feature_name="feat_b"), ["val_b"])

    def test_sequence_preserve_unmapped_and_non_numeric_values(self):
        decoder = FeatureMapDecoder({
            "auid_hwdsp_clk_ts_seq_time_365d,1700000000": 100,
            "slot_id,w53s4q15vd": 9695,
        })
        ts_decoded = decoder.decode_list(
            [100, 1700000300, "unknown"],
            feature_name="auid_hwdsp_clk_ts_seq_time_365d",
            preserve_unmapped=True,
        )
        self.assertEqual(ts_decoded, ["1700000000", 1700000300, "unknown"])

        slot_decoded = decoder.decode_list(
            ["9695", "unknown"],
            feature_name="auid_hwdsp_clk_slotid_seq_time_365d",
            fallback_feature_names=("slot_id",),
            preserve_unmapped=True,
        )
        self.assertEqual(slot_decoded, ["w53s4q15vd", "unknown"])

    def test_non_integer_float_and_bool_are_not_decoded(self):
        decoder = FeatureMapDecoder({
            "score,zero": 0,
            "flag,one": 1,
        })
        self.assertEqual(decoder.decode_feature_value("score", 0.75), 0.75)
        self.assertIs(decoder.decode_feature_value("flag", True), True)

    def test_exclude_feature_names_decodes_all_other_fields_with_aliases(self):
        decoder = FeatureMapDecoder({
            "auid,user_real_1": 101,
            "slot_id,slot_real_a": 202,
            "is_video,yes": 1,
            "auid_ctr_90d,should_not_decode": 0,
            "site_register_hour_top_30d,hour_12": 303,
        })
        row = {
            "auid": "101",
            "slot_id": "202",
            "last_exposure_slot": "202",
            "is_video": 1,
            "auid_ctr_90d": 0.0,
            "site_register_hour_top_30d": [303, 999],
            "is_click": 1,
        }
        decoder.decode_row(
            row,
            sequence_feature_names=None,
            scalar_feature_names=None,
            feature_aliases={"last_exposure_slot": ("slot_id",)},
            exclude_feature_names={"auid_ctr_90d", "is_click"},
            preserve_unmapped=True,
        )
        self.assertEqual(row["auid"], "user_real_1")
        self.assertEqual(row["slot_id"], "slot_real_a")
        self.assertEqual(row["last_exposure_slot"], "slot_real_a")
        self.assertEqual(row["is_video"], "yes")
        self.assertEqual(row["auid_ctr_90d"], 0.0)
        self.assertEqual(row["site_register_hour_top_30d"], ["hour_12", 999])
        self.assertEqual(row["is_click"], 1)


if __name__ == "__main__":
    unittest.main()
