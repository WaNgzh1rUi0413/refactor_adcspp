"""数据格式转换：tf.data.Dataset ↔ DataFrame, DataFrame → TFRecord/JSONL"""

import json
import logging
from typing import List

import numpy as np
import pandas as pd
import tensorflow as tf


def ds_to_df(ds: tf.data.Dataset) -> pd.DataFrame:
    """将 tf.data.Dataset 批量转换为 pandas DataFrame"""
    batched = ds.batch(4096).prefetch(tf.data.AUTOTUNE)
    all_data = {}
    total_rows = 0

    for batch in batched:
        features = batch[0] if isinstance(batch, tuple) else batch
        if not isinstance(features, dict):
            continue
        for k, v in features.items():
            v_np = v.numpy() if hasattr(v, 'numpy') else v
            if k not in all_data:
                all_data[k] = []
            if isinstance(v_np, np.ndarray):
                if v_np.ndim == 0:
                    all_data[k].append(v_np.item())
                else:
                    if v_np.dtype.kind in ('O', 'S', 'U'):
                        s = pd.Series(v_np)
                        if len(s) > 0 and isinstance(s.iloc[0], bytes):
                            all_data[k].append(s.str.decode('utf-8', errors='replace').values)
                        else:
                            all_data[k].append(s.astype(str).values)
                    else:
                        all_data[k].append(v_np)
            else:
                all_data[k].append(str(v_np) if isinstance(v_np, bytes) else v_np)

        total_rows += len(next(iter(features.values())))

    for k in all_data:
        arr = all_data[k]
        if len(arr) == 0:
            continue
        if isinstance(arr[0], (str, bytes)):
            all_data[k] = np.array(arr, dtype=object)
        else:
            all_data[k] = np.concatenate(arr) if isinstance(arr[0], np.ndarray) and arr[0].ndim > 0 else np.array(arr)

    return pd.DataFrame(all_data)


def df_to_tfrecord(df: pd.DataFrame, output_path: str, schema: List[str]) -> None:
    """将 DataFrame 转换为 TFRecord 格式"""

    def _bytes_feature(value):
        if isinstance(value, bytes):
            return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))
        if isinstance(value, str):
            return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value.encode('utf-8')]))
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=[str(value).encode('utf-8')]))

    def _int64_feature(value):
        if isinstance(value, (int, np.integer)):
            return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(value)]))
        try:
            return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(float(value))]))
        except (ValueError, TypeError):
            return tf.train.Feature(int64_list=tf.train.Int64List(value=[0]))

    def _float_feature(value):
        if isinstance(value, (float, np.floating)):
            return tf.train.Feature(float_list=tf.train.FloatList(value=[float(value)]))
        try:
            return tf.train.Feature(float_list=tf.train.FloatList(value=[float(value)]))
        except (ValueError, TypeError):
            return tf.train.Feature(float_list=tf.train.FloatList(value=[0.0]))

    valid_cols = [col for col in schema if col in df.columns]
    col_data = {}
    for col in valid_cols:
        series = df[col]
        if series.dtype in (np.int64, np.int32, int):
            col_data[col] = ("int", series.values.astype(np.int64))
        elif series.dtype in (np.float64, np.float32, float):
            col_data[col] = ("float", series.values.astype(np.float64))
        else:
            col_data[col] = ("bytes", series.astype(str).values)

    with tf.io.TFRecordWriter(output_path) as writer:
        for i in range(len(df)):
            feature = {}
            for col in valid_cols:
                dtype, arr = col_data[col]
                val = arr[i]
                if dtype == "int":
                    feature[col] = _int64_feature(val)
                elif dtype == "float":
                    feature[col] = _float_feature(val)
                else:
                    feature[col] = _bytes_feature(val)
            example = tf.train.Example(features=tf.train.Features(feature=feature))
            writer.write(example.SerializeToString())
    logging.info("Saved TFRecord to %s", output_path)


def df_to_jsonl(df: pd.DataFrame, output_path: str) -> None:
    """将 DataFrame 转换为 JSON Lines 格式（嵌套结构，与 TOP_1000.json 一致）— 向量化加速"""

    def safe_int_vec(series):
        return pd.to_numeric(series, errors='coerce').fillna(0).astype(int)

    def get_str_series(col, default=""):
        return df[col].astype(str) if col in df.columns else pd.Series([default] * len(df))

    def get_int_series(col):
        return safe_int_vec(df[col]) if col in df.columns else pd.Series([0] * len(df), dtype=int)

    app_pkg_s = get_str_series("app_pkg")
    slot_id_s = get_str_series("slot_id")
    slot_size_s = get_str_series("slot_size")
    ad_type_s = get_int_series("ad_type")
    expected_ad_count_s = get_int_series("expected_ad_count")
    scenario_s = get_int_series("scenario")
    device_type_s = get_int_series("device_type")
    adid_s = get_str_series("adid")
    model_s = get_str_series("model")
    os_language_s = get_str_series("os_language")
    is_across_maker_s = get_int_series("is_across_maker")
    auid_s = get_str_series("auid")
    current_country_s = df["current_country"].where(df["current_country"].notna(),
                                                    None) if "current_country" in df.columns else pd.Series(
        [None] * len(df))
    spend_country_s = df["spend_country"].where(df["spend_country"].notna(),
                                                None) if "spend_country" in df.columns else pd.Series([None] * len(df))
    search_key_s = get_str_series("search_key")
    pt_h_s = get_str_series("simTimestamp") if "simTimestamp" in df.columns else get_str_series("pt_h")

    with open(output_path, "w", encoding="utf-8") as f:
        for i in range(len(df)):
            json_obj = {
                "trafficInfo": {
                    "appInfo": {"appPkg": app_pkg_s.iat[i]},
                    "slotInfo": {
                        "slotId": slot_id_s.iat[i],
                        "slotSize": slot_size_s.iat[i],
                        "adType": int(ad_type_s.iat[i]),
                        "maxCount": int(expected_ad_count_s.iat[i]),
                        "scenario": int(scenario_s.iat[i])
                    },
                    "personalInfo": {
                        "deviceInfo": {
                            "deviceType": int(device_type_s.iat[i]),
                            "adid": adid_s.iat[i],
                            "auid": auid_s.iat[i],
                            "phoneBrand": model_s.iat[i],
                            "language": os_language_s.iat[i],
                            "isAcrossMaker": int(is_across_maker_s.iat[i])
                        },
                        "userInfo": {},
                        "locationInfo": {
                            "currentCountry": current_country_s.iat[i],
                            "spendCountry": spend_country_s.iat[i]
                        }
                    },
                    "searchInfo": {"originalQuery": search_key_s.iat[i]},
                    "timeInfo": {"simTimestamp": pt_h_s.iat[i]}
                }
            }
            f.write(json.dumps(json_obj, ensure_ascii=False) + "\n")
    logging.info("Saved JSON Lines to %s", output_path)
