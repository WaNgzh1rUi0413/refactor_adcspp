"""ID 索引转真实值：通过 featureMap 反向映射"""

import logging

import numpy as np
import pandas as pd

from utils.io import read_json


def build_reverse_map(feature_map_path: str) -> dict:
    """从 featureMap 文件构建 {field_name: {int_id: str_value}} 反向映射"""
    feature_map_dict = read_json(feature_map_path)
    reverse_maps = {}
    for feat_val, _id in feature_map_dict.items():
        arr = feat_val.split(",")
        if len(arr) >= 2:
            field_name = arr[0]
            field_value = arr[1]
            if field_name not in reverse_maps:
                reverse_maps[field_name] = {}
            try:
                reverse_maps[field_name][int(_id)] = field_value
            except (ValueError, TypeError) as e:
                logging.warning('[ID_CONVERT] Failed to convert id: %s, value: %s, error: %s',
                                _id, feat_val, str(e))
    return reverse_maps


def convert_id_index_to_real(gen_df: pd.DataFrame, feature_map_path: str = None) -> pd.DataFrame:
    """将生成数据中的索引 ID 通过 featureMap 反向映射为真实值"""
    try:
        logging.info("[ID_CONVERT] feature_map_path: %s", feature_map_path)
        logging.info("[ID_CONVERT] gen_df columns: %s", list(gen_df.columns))
        for c in gen_df.columns:
            empty_count = gen_df[c].isna().sum() if gen_df[c].dtype != object else (gen_df[c] == '').sum()
            logging.info("[ID_CONVERT] Before convert: %s sample=%s, empty=%d/%d",
                         c, gen_df[c].head(3).tolist(), empty_count, len(gen_df))

        if not feature_map_path:
            logging.warning("[ID_CONVERT] feature_map_path not provided, skipping conversion")
            return gen_df

        reverse_maps = build_reverse_map(feature_map_path)

        for field_name, id_map in reverse_maps.items():
            if field_name in gen_df.columns:
                map_keys = sorted(id_map.keys())
                logging.info(
                    "[ID_CONVERT] Loaded %s reverse mapping with %d entries, key_range=[%d, %d], "
                    "first_keys: %s, last_keys: %s",
                    field_name, len(id_map), map_keys[0], map_keys[-1],
                    map_keys[:5], map_keys[-5:])
                if field_name in gen_df.columns:
                    gen_vals = pd.to_numeric(gen_df[field_name].astype(str), errors='coerce').dropna().astype(int)
                    if len(gen_vals) > 0:
                        gen_min, gen_max = int(gen_vals.min()), int(gen_vals.max())
                        overlap = gen_vals.isin(map_keys).sum()
                        logging.info("[ID_CONVERT] %s gen range=[%d, %d], overlap_with_featureMap=%d/%d (%.1f%%)",
                                     field_name, gen_min, gen_max, overlap, len(gen_vals),
                                     100.0 * overlap / max(len(gen_vals), 1))

        for field_name, id_map in reverse_maps.items():
            if field_name not in gen_df.columns:
                continue
            logging.info("[ID_CONVERT] Converting %s...", field_name)
            map_keys_sample = list(id_map.keys())[:10]
            map_vals_sample = [id_map[k] for k in map_keys_sample]
            logging.info("[ID_CONVERT] %s reverse_map keys sample (type=%s): %s, vals: %s",
                         field_name, type(map_keys_sample[0]) if map_keys_sample else "empty",
                         map_keys_sample, map_vals_sample)
            parsed_keys = pd.to_numeric(gen_df[field_name].astype(str), errors='coerce').astype('Int64')
            logging.info("[ID_CONVERT] %s parsed_keys sample: %s (dtype=%s)",
                         field_name, parsed_keys.head(5).tolist(), parsed_keys.dtype)
            id_map_series = pd.Series(id_map, dtype=object)
            mapped = parsed_keys.map(id_map_series)
            mask_matched = mapped.notna()
            n_matched = mask_matched.sum()
            n_total = len(mask_matched)
            gen_df[field_name] = np.where(mask_matched, mapped.astype(str), "")
            gen_df[field_name] = gen_df[field_name].replace("missing", "")
            logging.info("[ID_CONVERT] %s: %d/%d matched (%.1f%%)",
                         field_name, n_matched, n_total, 100.0 * n_matched / max(n_total, 1))
            if n_matched == 0:
                logging.warning("[ID_CONVERT] %s: ZERO matches! parsed_keys=%s, map_first_keys=%s",
                                field_name, parsed_keys.head(5).tolist(),
                                list(id_map.keys())[:10])
            logging.info("[ID_CONVERT] %s sample after convert: %s", field_name, gen_df[field_name].head(3).tolist())

    except Exception as e:
        logging.warning("[ID_CONVERT] Failed to convert IDs: %s", e)
        logging.warning("[ID_CONVERT] Using original values")
    return gen_df
