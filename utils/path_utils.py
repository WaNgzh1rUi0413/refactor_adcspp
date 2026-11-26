"""共享工具：路径变量展开、输出路径解析、目录创建、时间戳转换"""

import datetime
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from utils.config.constants import MTP_DATA_DIR, MTP_OUTPUT_DIR
from utils.global_variables import MTP_TASK_CONFIG


def expand_path_vars(path: str) -> str:
    """展开路径中的变量占位符"""
    if not path:
        return ""
    mappings = {
        "$dataDir": MTP_DATA_DIR,
        "${dataDir}": MTP_DATA_DIR,
        "$outputDir": MTP_OUTPUT_DIR,
        "${outputDir}": MTP_OUTPUT_DIR,
        "$scene_name": MTP_TASK_CONFIG.scene_name,
        "${scene_name}": MTP_TASK_CONFIG.scene_name,
        "$model_id": MTP_TASK_CONFIG.model_id,
        "${model_id}": MTP_TASK_CONFIG.model_id,
        "$date": MTP_TASK_CONFIG.date,
        "${date}": MTP_TASK_CONFIG.date,
    }
    expanded = os.path.expandvars(path)
    for key, value in mappings.items():
        expanded = expanded.replace(key, value or "")
    return str(os.path.normpath(expanded))


def resolve_output_path(output_dir, file_name: str):
    """解析输出路径：绝对路径直接使用，否则拼接 output_dir"""
    expanded_file = expand_path_vars(file_name)
    if isinstance(output_dir, Path):
        target = Path(expanded_file)
        if target.is_absolute():
            return target
        return output_dir / target
    else:
        if os.path.isabs(expanded_file):
            return expanded_file
        return os.path.join(output_dir, expanded_file)


def ensure_parent_dir(path) -> None:
    """确保父目录存在"""
    if isinstance(path, Path):
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)


# ---------------------------------------------------------------------------
# Timestamp conversion utilities
# ---------------------------------------------------------------------------

def parse_yyyymmddhh_to_ts(val) -> int:
    """Convert a YYYYMMDDHH string to an on-the-hour Unix timestamp.

    Returns -1 if the input cannot be parsed, so callers can distinguish
    invalid timestamps from a genuine epoch-zero value.
    """
    s = str(val).strip()
    if len(s) >= 10:
        try:
            dt = datetime.datetime(int(s[:4]), int(s[4:6]), int(s[6:8]), int(s[8:10]))
            return int(dt.timestamp())
        except (ValueError, IndexError):
            pass
    return -1


def add_sim_timestamp_column(gen_df: pd.DataFrame) -> pd.DataFrame:
    """Rename ``pt_h`` → ``simTimestamp`` and convert YYYYMMDDHH → Unix timestamp.

    Records within the same hour are uniformly spread across 3600 seconds.
    """
    if "pt_h" in gen_df.columns:
        gen_df = gen_df.rename(columns={"pt_h": "simTimestamp"})

    if "simTimestamp" not in gen_df.columns:
        return gen_df

    ts_series = gen_df["simTimestamp"].astype(str)
    unix_ts = ts_series.apply(parse_yyyymmddhh_to_ts)

    # Filter out invalid timestamps (-1) before grouping
    valid_mask = unix_ts >= 0
    if valid_mask.sum() == 0:
        logging.warning("[TIMESTAMP] No valid timestamps found, returning original DataFrame")
        gen_df.drop(columns=["simTimestamp"], inplace=True, errors="ignore")
        return gen_df

    gen_df["_raw_ts"] = unix_ts
    gen_df = gen_df.sort_values("_raw_ts").reset_index(drop=True)

    hour_groups = gen_df.groupby("_raw_ts")
    offsets = np.zeros(len(gen_df), dtype=np.int64)
    for _hour_ts, group_idx in hour_groups.groups.items():
        n_in_hour = len(group_idx)
        if n_in_hour > 1:
            offsets[group_idx] = np.linspace(0, 3599, n_in_hour, dtype=np.int64)

    gen_df["simTimestamp"] = (gen_df["_raw_ts"] + pd.Series(offsets, index=gen_df.index)).astype(str)
    gen_df.drop(columns=["_raw_ts"], inplace=True)

    hour_counts = unix_ts.value_counts().sort_index()
    logging.info("[TIMESTAMP] Converted YYYYMMDDHH → Unix timestamp, %d unique hours", len(hour_counts))
    logging.info("[TIMESTAMP] Sample timestamps: %s", gen_df["simTimestamp"].head(5).tolist())
    logging.info("[TIMESTAMP] Range: %s ~ %s", gen_df["simTimestamp"].iloc[0], gen_df["simTimestamp"].iloc[-1])

    return gen_df
