"""Pure-NumPy / stdlib runtime helpers shared by TF layers and CPU workers.

Keeping these helpers free of TensorFlow imports ensures spawned CPU worker
processes running ``FastAdCSPPModel`` start instantaneously without loading
TensorFlow or touching GPU memory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Mapping, Sequence

import numpy as np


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
