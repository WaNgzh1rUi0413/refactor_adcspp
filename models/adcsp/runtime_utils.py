"""Pure-NumPy / stdlib runtime helpers shared by TF layers and CPU workers.

Keeping these helpers free of TensorFlow imports ensures spawned CPU worker
processes running ``FastAdCSPPModel`` start instantaneously without loading
TensorFlow or touching GPU memory.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone
from functools import lru_cache
from typing import Iterable, Mapping, Sequence

import numpy as np

_MASK64 = 0xFFFFFFFFFFFFFFFF
_SM64_C1 = 0xBF58476D1CE4E5B9
_SM64_C2 = 0x94D049BB133111EB
_NP_C1 = np.uint64(_SM64_C1)
_NP_C2 = np.uint64(_SM64_C2)
_NP_30 = np.uint64(30)
_NP_27 = np.uint64(27)
_NP_31 = np.uint64(31)


@lru_cache(maxsize=4096)
def _field_seed_u64(field: str) -> int:
    digest = hashlib.sha1(f"field::{field}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _splitmix64_scalar(val_i64: int, seed_u64: int, num_buckets: int) -> int:
    x = (val_i64 & _MASK64) ^ seed_u64
    x = ((x ^ (x >> 30)) * _SM64_C1) & _MASK64
    x = ((x ^ (x >> 27)) * _SM64_C2) & _MASK64
    x = (x ^ (x >> 31)) & _MASK64
    return x % num_buckets


@lru_cache(maxsize=262144)
def _hash_non_int_str(field: str, value_str: str, num_buckets: int) -> int:
    digest = hashlib.sha1(f"{field}::{value_str}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % num_buckets


def _try_parse_int64(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if -(1 << 63) <= iv < (1 << 63):
            return iv
        return None
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8", errors="ignore")
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        if s[0] == "-":
            if len(s) > 1 and s[1:].isdigit():
                iv = int(s)
                if -(1 << 63) <= iv < (1 << 63):
                    return iv
        elif s.isdigit():
            iv = int(s)
            if iv < (1 << 63):
                return iv
    return None


def hash_feature_value(field: str, value: object, num_buckets: int) -> int:
    """Deterministic scalar feature hash, bit-identical to ``hash_feature_array`` for int64 values."""
    buckets = int(num_buckets)
    iv = _try_parse_int64(value)
    if iv is not None:
        return _splitmix64_scalar(iv, _field_seed_u64(field), buckets)
    if isinstance(value, (bytes, np.bytes_)):
        value_str = value.decode("utf-8", errors="ignore")
    else:
        value_str = str(value)
    return _hash_non_int_str(field, value_str, buckets)


def hash_int64_array(field: str, values: np.ndarray, num_buckets: int) -> np.ndarray:
    """Vectorized C-speed deterministic hash for int64 NumPy arrays -> int32 in [0, num_buckets)."""
    seed = np.uint64(_field_seed_u64(field))
    arr_i64 = np.asarray(values, dtype=np.int64)
    with np.errstate(over="ignore"):
        x = arr_i64.view(np.uint64) ^ seed
        x = (x ^ (x >> _NP_30)) * _NP_C1
        x = (x ^ (x >> _NP_27)) * _NP_C2
        x = x ^ (x >> _NP_31)
        return (x % np.uint64(int(num_buckets))).astype(np.int32)


def hash_feature_array(field: str, values: np.ndarray, num_buckets: int) -> np.ndarray:
    """Vectorized hash for any 1D/2D NumPy feature array (int64 fast path, string/object fallback)."""
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.integer) and arr.dtype != np.bool_:
        return hash_int64_array(field, arr, num_buckets)
    flat = arr.reshape(-1)
    # Use np.unique so repeated strings (common in categorical/sequence cols) are hashed only once.
    uniq, inv = np.unique(flat, return_inverse=True)
    hashed_uniq = np.fromiter(
        (hash_feature_value(field, item.decode("utf-8", errors="ignore") if isinstance(item, (bytes, np.bytes_)) else item, num_buckets) for item in uniq),
        dtype=np.int32,
        count=len(uniq),
    )
    return hashed_uniq[inv].reshape(arr.shape)


DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_DATETIME_PARSE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d_%H:%M:%S",
)
_MAX_VALID_EPOCH_SECONDS = 4_102_444_800  # 2100-01-01 00:00:00 UTC
_MIN_EPOCH_MILLIS = 100_000_000_000
_MAX_EPOCH_MILLIS = _MAX_VALID_EPOCH_SECONDS * 1000


def parse_event_timestamp(value: object, default: int = 0) -> int:
    """Parse a datetime string (e.g. '2026-10-01 10:03:27'), logid, or epoch into UTC seconds."""
    if value is None or isinstance(value, bool):
        return int(default)
    text = str(value).strip()
    if not text:
        return int(default)
    if any(ch in text for ch in ("-", "/", ":")):
        for fmt in _DATETIME_PARSE_FORMATS:
            try:
                parsed = datetime.strptime(text, fmt)
                return int(parsed.replace(tzinfo=timezone.utc).timestamp())
            except ValueError:
                continue
    digits = text[1:] if text.startswith("-") else text
    if not text.startswith("-") and len(digits) >= 14 and digits[:14].isdigit():
        year = int(digits[:4])
        if 1970 <= year <= 2100:
            try:
                parsed = datetime.strptime(digits[:14], "%Y%m%d%H%M%S")
                return int(parsed.replace(tzinfo=timezone.utc).timestamp())
            except ValueError:
                pass
    try:
        numeric = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return int(default)
    if _MIN_EPOCH_MILLIS <= numeric <= _MAX_EPOCH_MILLIS:
        return numeric // 1000
    if 0 <= numeric <= _MAX_VALID_EPOCH_SECONDS:
        return numeric
    # Reject negative values and 64-bit hashed IDs that are not real timestamps.
    return int(default)


def format_event_timestamp(timestamp: int) -> str:
    """Format UTC epoch seconds into 'YYYY-MM-DD HH:MM:SS'."""
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).strftime(DATETIME_FORMAT)


def safe_event_timestamp(value: object) -> int:
    """Bound a timestamp/req_time/logid value before it enters a numeric op."""
    return parse_event_timestamp(value, default=0)


CONTEXT_TEMPORAL_DIM = 6
_TWO_PI = 2.0 * math.pi


def epoch_hour(timestamp: int) -> int:
    """Return UTC hour-of-day in [0, 23] matching ``format_event_timestamp``."""
    return int((int(timestamp) // 3600) % 24)


def epoch_day_of_week(timestamp: int) -> int:
    """Return ISO-aligned day-of-week in [0, 6] (0=Mon .. 6=Sun), matching ``datetime.weekday()``."""
    # 1970-01-01 (epoch day 0) was Thursday (weekday == 3).
    return int(((int(timestamp) // 86400) + 3) % 7)


def extract_temporal_features_scalar(timestamp: int) -> tuple[float, float, float, float, float, float]:
    """Extract 6 calendar-temporal features from epoch seconds.

    Returns ``(tod, sin_tod, cos_tod, sin_dow, cos_dow, is_weekend)`` so the
    behavior model can distinguish time-of-day, day-of-week (Mon..Sun), and
    weekday vs weekend regimes without any precision loss from float32 modulo.
    """
    ts = int(timestamp)
    if ts <= 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    tod = float(ts % 86400) / 86400.0
    tod_angle = _TWO_PI * tod
    dow = ((ts // 86400) + 3) % 7
    dow_angle = _TWO_PI * (float(dow) / 7.0)
    is_weekend = 1.0 if dow >= 5 else 0.0
    return (
        tod,
        math.sin(tod_angle),
        math.cos(tod_angle),
        math.sin(dow_angle),
        math.cos(dow_angle),
        is_weekend,
    )


def extract_temporal_features_array(timestamps_i64: np.ndarray) -> np.ndarray:
    """Vectorized C-speed calendar-temporal features: [N] int64 -> [N, 6] float32.

    Bit-identical (within float32 rounding) to ``extract_temporal_features_scalar``.
    """
    ts = np.asarray(timestamps_i64, dtype=np.int64)
    n = int(ts.shape[0])
    out = np.zeros((n, CONTEXT_TEMPORAL_DIM), dtype=np.float32)
    if n == 0:
        return out
    valid = ts > 0
    if not np.any(valid):
        return out
    v_ts = ts[valid]
    tod = np.mod(v_ts, np.int64(86400)).astype(np.float64) / 86400.0
    tod_angle = _TWO_PI * tod
    dow = np.mod((v_ts // np.int64(86400)) + np.int64(3), np.int64(7))
    dow_angle = _TWO_PI * (dow.astype(np.float64) / 7.0)
    out[valid, 0] = tod.astype(np.float32)
    out[valid, 1] = np.sin(tod_angle).astype(np.float32)
    out[valid, 2] = np.cos(tod_angle).astype(np.float32)
    out[valid, 3] = np.sin(dow_angle).astype(np.float32)
    out[valid, 4] = np.cos(dow_angle).astype(np.float32)
    out[valid, 5] = (dow >= 5).astype(np.float32)
    return out


def _candidate_values(candidate) -> dict:
    if hasattr(candidate, "to_dict"):
        payload = candidate.to_dict()
    elif isinstance(candidate, Mapping):
        payload = dict(candidate)
    else:
        payload = dict(vars(candidate))
    return {**(payload.get("features", {}) or {}), **payload}


class CandidateMasker:
    """Apply deterministic slot, block-list, and frequency constraints."""

    def mask(
        self,
        candidates: Sequence,
        *,
        required_slot_id: str | None = None,
        blocked_ad_ids: Iterable[str] | None = None,
        frequency_counts: Mapping[str, int] | None = None,
        max_frequency: int | None = None,
    ) -> np.ndarray:
        blocked = {str(value) for value in (blocked_ad_ids or ())}
        counts = {str(key): int(value) for key, value in (frequency_counts or {}).items()}
        valid = []
        for candidate in candidates:
            values = _candidate_values(candidate)
            slot_id = str(values.get("slot_id", "unknown"))
            ad_id = str(values.get("ad_id", values.get("adid", values.get("creative_id", "unknown"))))
            allowed = True
            if required_slot_id is not None and slot_id != str(required_slot_id):
                allowed = False
            if ad_id in blocked:
                allowed = False
            if max_frequency is not None and counts.get(ad_id, 0) >= int(max_frequency):
                allowed = False
            valid.append(allowed)
        if not valid or not any(valid):
            raise ValueError("candidate mask removed every candidate")
        return np.asarray(valid, dtype=bool)


def sample_exposure_wait(rate: float, rng: np.random.Generator, max_wait_seconds: int | None = None) -> int:
    """Sample an inter-opportunity wait from a homogeneous Poisson intensity."""
    rate = float(rate)
    if not np.isfinite(rate) or rate <= 0.0:
        raise ValueError("exposure opportunity rate must be finite and positive")
    wait = max(1, int(round(float(rng.exponential(1.0 / rate)))))
    if max_wait_seconds is not None:
        wait = min(wait, max(1, int(max_wait_seconds)))
    return wait


class ExposureOpportunityGenerator:
    """Generate the next exposure opportunity from empirical training flow."""

    def __init__(self, prior):
        if prior is None:
            raise ValueError("ExposureOpportunityGenerator requires a learned prior")
        self.prior = prior

    def next(self, profile, timestamp: int, previous_context=None):
        next_timestamp = int(timestamp) + self.prior.sample_gap()
        context = self.prior.sample_context(profile, next_timestamp, previous_context=previous_context)
        return next_timestamp, context
