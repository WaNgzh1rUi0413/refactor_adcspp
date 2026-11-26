"""时间戳解析工具：从 YYYYMMDDHH 格式提取 dow/hour"""

import datetime
from typing import Tuple

import numpy as np
import pandas as pd


def parse_dow_hour(ts_str: str) -> Tuple[int, int]:
    """从时间戳字符串解析 (dow, hour)"""
    ts_str = str(ts_str)
    year = 2026
    if len(ts_str) >= 10:
        year = int(ts_str[0:4])
        month = int(ts_str[4:6])
        day = int(ts_str[6:8])
        hour = int(ts_str[8:10])
    elif len(ts_str) >= 8:
        month = int(ts_str[0:2])
        day = int(ts_str[2:4])
        hour = int(ts_str[4:6])
    else:
        month, day, hour = 1, 1, 0
    try:
        dt = datetime.datetime(year, month, day, hour, 0, 0)
    except (ValueError, TypeError):
        dt = datetime.datetime(2026, 1, 1, 0, 0, 0)
    return dt.weekday(), dt.hour


def parse_dow_hour_vec(ts_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """向量化版本：批量解析时间戳字符串为 (dow_arr, hour_arr)"""
    n = len(ts_arr)
    dow_arr = np.zeros(n, dtype=np.int32)
    hour_arr = np.zeros(n, dtype=np.int32)
    try:
        ts_series = pd.Series(ts_arr).astype(str)

        # Vectorized extraction: split based on string length
        long_mask = ts_series.str.len() >= 10
        med_mask = (~long_mask) & (ts_series.str.len() >= 8)

        years = np.where(long_mask, ts_series.str[:4].astype(int), 2026)
        months = np.where(long_mask, ts_series.str[4:6].astype(int),
                          np.where(med_mask, ts_series.str[:2].astype(int), 1))
        days = np.where(long_mask, ts_series.str[6:8].astype(int),
                        np.where(med_mask, ts_series.str[2:4].astype(int), 1))
        hours = np.where(long_mask, ts_series.str[8:10].astype(int),
                         np.where(med_mask, ts_series.str[4:6].astype(int), 0))

        dates = (years * 10000 + months * 100 + days).astype(str)
        dt64 = pd.to_datetime(dates, format='%Y%m%d', errors='coerce')
        dow_arr = dt64.dt.dayofweek.values.astype(np.int32)
        hour_arr = hours.astype(np.int32)
    except (ValueError, TypeError):
        for i, ts in enumerate(ts_arr):
            dow_arr[i], hour_arr[i] = parse_dow_hour(ts)
    return dow_arr, hour_arr
