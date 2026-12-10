"""Conditional traffic generation: ConditionSpec, ConditionalPriorSampler,
hazard calibration, IMS forecast volume loader, and adherence evaluation.

Kept strictly pure-NumPy / stdlib (zero TensorFlow imports) so spawned CPU
generation workers initialize instantaneously without touching CUDA/GPU state.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from inputs.adcsp.schema import ExposureContext, UserProfile
from models.adcsp.runtime_utils import (
    epoch_day_of_week,
    epoch_hour,
    format_event_timestamp,
    parse_event_timestamp,
)
from models.adcsp.state import UserStateBuilder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    return [value]


def _normalize_hour_key(raw_key: Any) -> int | None:
    try:
        h = int(str(raw_key).strip())
    except (TypeError, ValueError):
        return None
    return h if 0 <= h <= 23 else None


def _value_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="ignore")
    if isinstance(val, (np.integer,)):
        return str(int(val))
    if isinstance(val, (np.floating,)):
        f = float(val)
        return str(int(f)) if math.isfinite(f) and f.is_integer() else str(f)
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return str(int(val))
    return str(val)


def _to_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    try:
        f = float(value)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _parse_range_rule(field_name: str, raw: Any) -> dict[str, Any]:
    """Parse a range filter rule from ``[min, max]`` or ``{min/gte/gt, max/lte/lt}``."""
    min_val: float | None = None
    max_val: float | None = None
    min_inc = True
    max_inc = True

    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        min_val = _to_float_or_none(raw[0])
        max_val = _to_float_or_none(raw[1])
    elif isinstance(raw, Mapping):
        if "gt" in raw and raw["gt"] is not None:
            min_val = _to_float_or_none(raw["gt"])
            min_inc = False
        elif "gte" in raw and raw["gte"] is not None:
            min_val = _to_float_or_none(raw["gte"])
            min_inc = True
        elif "min" in raw and raw["min"] is not None:
            min_val = _to_float_or_none(raw["min"])
            min_inc = bool(raw.get("min_inclusive", True))

        if "lt" in raw and raw["lt"] is not None:
            max_val = _to_float_or_none(raw["lt"])
            max_inc = False
        elif "lte" in raw and raw["lte"] is not None:
            max_val = _to_float_or_none(raw["lte"])
            max_inc = True
        elif "max" in raw and raw["max"] is not None:
            max_val = _to_float_or_none(raw["max"])
            max_inc = bool(raw.get("max_inclusive", True))
    else:
        raise ValueError(
            f"Invalid range_filters entry for {field_name!r}: expected [min, max] or dict, got {raw!r}"
        )

    if min_val is None and max_val is None:
        raise ValueError(f"range_filters[{field_name!r}] must specify at least one bound (min/gt/gte or max/lt/lte)")
    if min_val is not None and max_val is not None:
        if min_val > max_val or (min_val == max_val and not (min_inc and max_inc)):
            raise ValueError(f"range_filters[{field_name!r}] has empty interval: {raw!r}")
    return {
        "min": min_val,
        "max": max_val,
        "min_inclusive": min_inc,
        "max_inclusive": max_inc,
    }


def _matches_range_rule(value: Any, rule: Mapping[str, Any]) -> bool:
    fval = _to_float_or_none(value)
    if fval is None:
        return False
    lo = rule.get("min")
    hi = rule.get("max")
    if lo is not None:
        if rule.get("min_inclusive", True):
            if fval < lo:
                return False
        elif fval <= lo:
            return False
    if hi is not None:
        if rule.get("max_inclusive", True):
            if fval > hi:
                return False
        elif fval >= hi:
            return False
    return True


def _format_range_rule(rule: Mapping[str, Any]) -> str:
    lo = rule.get("min")
    hi = rule.get("max")
    left = ("(-inf" if lo is None else (("[" if rule.get("min_inclusive", True) else "(") + f"{lo:g}"))
    right = ("+inf)" if hi is None else (f"{hi:g}" + ("]" if rule.get("max_inclusive", True) else ")")))
    return f"{left}, {right}"


def _epoch_hour_utc(ts: int) -> int:
    return int((int(ts) // 3600) % 24)


def load_ims_volume_targets(
    csv_path: str | Path,
    *,
    target_date: str | None = None,
    slot_col: str | None = None,
    value_col: str | None = None,
    date_col: str | None = None,
    scale_to_total: int | None = None,
    top_k: int | None = None,
) -> dict[str, int]:
    """Load per-slot daily volume targets from an IMS forecast CSV.

    Auto-detects common IMS column names when ``slot_col`` / ``value_col`` /
    ``date_col`` are omitted, filters to ``target_date`` when provided, and
    optionally scales quotas proportionally to ``scale_to_total``.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"IMS forecast CSV not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = list(reader.fieldnames or [])
        if not headers:
            return {}
        lower_map = {h.strip().lower(): h for h in headers}

        def _pick(explicit: str | None, candidates: tuple[str, ...]) -> str | None:
            if explicit:
                return explicit if explicit in headers else lower_map.get(explicit.strip().lower())
            for cand in candidates:
                if cand in lower_map:
                    return lower_map[cand]
            return None

        s_col = _pick(slot_col, ("slot_id", "slotid", "ad_slot_id", "unit_id", "key"))
        v_col = _pick(
            value_col,
            ("pred", "forecast", "request_cnt", "requests", "volume", "y_hat", "yhat", "count", "value"),
        )
        d_col = _pick(date_col, ("date", "dt", "pt_d", "ds", "day", "target_date"))
        if not s_col or not v_col:
            raise ValueError(
                f"Cannot infer slot/value columns from IMS CSV {path}; headers={headers}. "
                "Specify ims_forecast.slot_col and ims_forecast.value_col explicitly."
            )

        norm_target_date = target_date.replace("-", "").strip() if target_date else None
        raw_totals: dict[str, float] = defaultdict(float)
        for row in reader:
            if norm_target_date and d_col:
                row_date = str(row.get(d_col, "")).replace("-", "").strip()
                if row_date and not row_date.startswith(norm_target_date):
                    continue
            slot_val = str(row.get(s_col, "")).strip()
            if not slot_val:
                continue
            try:
                qty = float(row.get(v_col, 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if math.isfinite(qty) and qty > 0.0:
                raw_totals[slot_val] += qty

    if not raw_totals:
        return {}

    items = sorted(raw_totals.items(), key=lambda kv: -kv[1])
    if top_k is not None and int(top_k) > 0:
        items = items[: int(top_k)]

    if scale_to_total is not None and int(scale_to_total) > 0:
        total_w = sum(v for _, v in items)
        target_sum = int(scale_to_total)
        scaled: dict[str, int] = {}
        remainders: list[tuple[float, str]] = []
        assigned = 0
        for key, weight in items:
            exact = (weight / total_w) * target_sum
            floor_val = int(math.floor(exact))
            scaled[key] = floor_val
            assigned += floor_val
            remainders.append((exact - floor_val, key))
        remainders.sort(key=lambda kv: -kv[0])
        for idx in range(target_sum - assigned):
            scaled[remainders[idx % len(remainders)][1]] += 1
        return {k: v for k, v in scaled.items() if v > 0}

    return {k: max(1, int(round(v))) for k, v in items}


# ---------------------------------------------------------------------------
# ConditionSpec + Forward FeatureMap Compilation
# ---------------------------------------------------------------------------


@dataclass
class ConditionSpec:
    """Declarative specification for conditional traffic generation.

    Stores both human-readable values (for evaluation reports) and
    FeatureMap-encoded index strings (for O(1) matching against raw
    ``AdCSPPFlowPrior`` reservoirs).
    """

    enabled: bool = False
    # Human-readable raw conditions (used in reports & post-decode adherence)
    filters: dict[str, list[str]] = field(default_factory=dict)
    exclude: dict[str, list[str]] = field(default_factory=dict)
    range_filters: dict[str, dict[str, Any]] = field(default_factory=dict)
    target_mix: dict[str, dict[str, float]] = field(default_factory=dict)
    volume_targets: dict[str, dict[str, int]] = field(default_factory=dict)
    # Forward-encoded conditions (match raw FeatureMap indices inside prior)
    encoded_filters: dict[str, list[str]] = field(default_factory=dict)
    encoded_exclude: dict[str, list[str]] = field(default_factory=dict)
    encoded_target_mix: dict[str, dict[str, tuple[float, list[str]]]] = field(default_factory=dict)
    encoded_volume_targets: dict[str, dict[str, tuple[int, list[str]]]] = field(default_factory=dict)
    # Temporal control
    window_start: int | None = None
    window_end: int | None = None
    days_of_week: list[int] = field(default_factory=list)
    day_type: str | None = None
    temporal_granularity: str = "auto"
    clamp_to_window: bool = True
    preserve_empirical_diurnal: bool = True
    hour_weights: dict[int, float] = field(default_factory=dict)
    hour_multipliers: dict[int, float] = field(default_factory=dict)
    hour_aware_context: bool = True
    dow_aware_context: bool = True
    dow_aware_profile: bool = True
    # Behavior calibration targets
    target_ctr: float | None = None
    ctr_multiplier: float | None = None
    target_cvr: float | None = None
    target_cvr_given_click: float | None = None
    cvr_multiplier: float | None = None
    calibration_samples: int = 4096

    @property
    def has_any_constraint(self) -> bool:
        return bool(
            self.enabled
            and (
                self.filters
                or self.exclude
                or self.range_filters
                or self.target_mix
                or self.volume_targets
                or self.window_start is not None
                or self.window_end is not None
                or self.days_of_week
                or self.day_type is not None
                or self.hour_weights
                or self.hour_multipliers
                or self.has_behavior_targets
                or self.hour_aware_context
                or self.dow_aware_context
                or self.dow_aware_profile
            )
        )

    @property
    def has_behavior_targets(self) -> bool:
        return any(
            v is not None
            for v in (
                self.target_ctr,
                self.ctr_multiplier,
                self.target_cvr,
                self.target_cvr_given_click,
                self.cvr_multiplier,
            )
        )

    @property
    def referenced_fields(self) -> set[str]:
        fields: set[str] = set()
        fields.update(self.filters.keys())
        fields.update(self.exclude.keys())
        fields.update(self.target_mix.keys())
        fields.update(self.volume_targets.keys())
        return fields

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "filters": {k: list(v) for k, v in self.filters.items()},
            "exclude": {k: list(v) for k, v in self.exclude.items()},
            "range_filters": {k: dict(v) for k, v in self.range_filters.items()},
            "target_mix": {k: dict(v) for k, v in self.target_mix.items()},
            "volume_targets": {k: dict(v) for k, v in self.volume_targets.items()},
            "encoded_filters": {k: list(v) for k, v in self.encoded_filters.items()},
            "encoded_exclude": {k: list(v) for k, v in self.encoded_exclude.items()},
            "encoded_target_mix": {
                f: {raw_k: [float(w), list(enc_vals)] for raw_k, (w, enc_vals) in buckets.items()}
                for f, buckets in self.encoded_target_mix.items()
            },
            "encoded_volume_targets": {
                f: {raw_k: [int(cnt), list(enc_vals)] for raw_k, (cnt, enc_vals) in buckets.items()}
                for f, buckets in self.encoded_volume_targets.items()
            },
            "window_start": self.window_start,
            "window_end": self.window_end,
            "days_of_week": list(self.days_of_week),
            "day_type": self.day_type,
            "temporal_granularity": self.temporal_granularity,
            "clamp_to_window": self.clamp_to_window,
            "preserve_empirical_diurnal": self.preserve_empirical_diurnal,
            "hour_weights": {int(k): float(v) for k, v in self.hour_weights.items()},
            "hour_multipliers": {int(k): float(v) for k, v in self.hour_multipliers.items()},
            "hour_aware_context": self.hour_aware_context,
            "dow_aware_context": self.dow_aware_context,
            "dow_aware_profile": self.dow_aware_profile,
            "target_ctr": self.target_ctr,
            "ctr_multiplier": self.ctr_multiplier,
            "target_cvr": self.target_cvr,
            "target_cvr_given_click": self.target_cvr_given_click,
            "cvr_multiplier": self.cvr_multiplier,
            "calibration_samples": self.calibration_samples,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> "ConditionSpec":
        if not payload:
            return cls(enabled=False)
        enc_mix: dict[str, dict[str, tuple[float, list[str]]]] = {}
        for f, buckets in (payload.get("encoded_target_mix") or {}).items():
            enc_mix[str(f)] = {
                str(rk): (float(pair[0]), [str(x) for x in pair[1]])
                for rk, pair in buckets.items()
            }
        enc_vol: dict[str, dict[str, tuple[int, list[str]]]] = {}
        for f, buckets in (payload.get("encoded_volume_targets") or {}).items():
            enc_vol[str(f)] = {
                str(rk): (int(pair[0]), [str(x) for x in pair[1]])
                for rk, pair in buckets.items()
            }
        return cls(
            enabled=bool(payload.get("enabled", False)),
            filters={str(k): [str(x) for x in v] for k, v in (payload.get("filters") or {}).items()},
            exclude={str(k): [str(x) for x in v] for k, v in (payload.get("exclude") or {}).items()},
            range_filters={str(k): dict(v) for k, v in (payload.get("range_filters") or {}).items()},
            target_mix={
                str(f): {str(rk): float(w) for rk, w in buckets.items()}
                for f, buckets in (payload.get("target_mix") or {}).items()
            },
            volume_targets={
                str(f): {str(rk): int(c) for rk, c in buckets.items()}
                for f, buckets in (payload.get("volume_targets") or {}).items()
            },
            encoded_filters={str(k): [str(x) for x in v] for k, v in (payload.get("encoded_filters") or {}).items()},
            encoded_exclude={str(k): [str(x) for x in v] for k, v in (payload.get("encoded_exclude") or {}).items()},
            encoded_target_mix=enc_mix,
            encoded_volume_targets=enc_vol,
            window_start=int(payload["window_start"]) if payload.get("window_start") is not None else None,
            window_end=int(payload["window_end"]) if payload.get("window_end") is not None else None,
            days_of_week=[int(d) for d in (payload.get("days_of_week") or []) if 0 <= int(d) <= 6],
            day_type=str(payload["day_type"]) if payload.get("day_type") is not None else None,
            temporal_granularity=str(payload.get("temporal_granularity", "auto")),
            clamp_to_window=bool(payload.get("clamp_to_window", True)),
            preserve_empirical_diurnal=bool(payload.get("preserve_empirical_diurnal", True)),
            hour_weights={int(k): float(v) for k, v in (payload.get("hour_weights") or {}).items()},
            hour_multipliers={int(k): float(v) for k, v in (payload.get("hour_multipliers") or {}).items()},
            hour_aware_context=bool(payload.get("hour_aware_context", True)),
            dow_aware_context=bool(payload.get("dow_aware_context", True)),
            dow_aware_profile=bool(payload.get("dow_aware_profile", True)),
            target_ctr=float(payload["target_ctr"]) if payload.get("target_ctr") is not None else None,
            ctr_multiplier=float(payload["ctr_multiplier"]) if payload.get("ctr_multiplier") is not None else None,
            target_cvr=float(payload["target_cvr"]) if payload.get("target_cvr") is not None else None,
            target_cvr_given_click=(
                float(payload["target_cvr_given_click"]) if payload.get("target_cvr_given_click") is not None else None
            ),
            cvr_multiplier=float(payload["cvr_multiplier"]) if payload.get("cvr_multiplier") is not None else None,
            calibration_samples=max(64, int(payload.get("calibration_samples", 4096))),
        )


def _parse_date_window(tw_cfg: Mapping[str, Any]) -> tuple[int | None, int | None]:
    date_str = tw_cfg.get("date")
    raw_start = tw_cfg.get("start")
    raw_end = tw_cfg.get("end")
    if date_str and raw_start is None and raw_end is None:
        cleaned = str(date_str).strip()
        if len(cleaned) == 8 and cleaned.isdigit():
            cleaned = f"{cleaned[:4]}-{cleaned[4:6]}-{cleaned[6:8]}"
        raw_start = f"{cleaned} 00:00:00"
        raw_end = f"{cleaned} 23:59:59"
    start_ts = parse_event_timestamp(raw_start, default=0) if raw_start is not None else None
    end_ts = parse_event_timestamp(raw_end, default=0) if raw_end is not None else None
    if start_ts is not None and start_ts <= 0:
        raise ValueError(f"Invalid condition.time_window.start: {raw_start!r}")
    if end_ts is not None and end_ts <= 0:
        raise ValueError(f"Invalid condition.time_window.end: {raw_end!r}")
    if start_ts is not None and end_ts is not None and end_ts < start_ts:
        raise ValueError(f"condition.time_window.end ({raw_end}) precedes start ({raw_start})")
    return start_ts, end_ts


_DOW_NAME_MAP: dict[str, int] = {
    "0": 0, "mon": 0, "monday": 0, "周一": 0, "星期一": 0,
    "1": 1, "tue": 1, "tues": 1, "tuesday": 1, "周二": 1, "星期二": 1,
    "2": 2, "wed": 2, "wednesday": 2, "周三": 2, "星期三": 2,
    "3": 3, "thu": 3, "thur": 3, "thurs": 3, "thursday": 3, "周四": 3, "星期四": 3,
    "4": 4, "fri": 4, "friday": 4, "周五": 4, "星期五": 4,
    "5": 5, "sat": 5, "saturday": 5, "周六": 5, "星期六": 5,
    "6": 6, "sun": 6, "sunday": 6, "周日": 6, "周天": 6, "星期日": 6, "星期天": 6,
}
_DOW_SHORT_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_VALID_TEMPORAL_GRANULARITIES = frozenset({"auto", "date", "dow", "day_type", "global"})


def _parse_days_of_week(tw_cfg: Mapping[str, Any]) -> tuple[list[int], str | None]:
    raw_day_type = tw_cfg.get("day_type")
    day_type: str | None = None
    day_type_set: set[int] | None = None
    if raw_day_type is not None and str(raw_day_type).strip():
        dt_norm = str(raw_day_type).strip().lower()
        if dt_norm in {"weekday", "weekdays", "workday", "workdays", "周内", "工作日"}:
            day_type = "weekday"
            day_type_set = {0, 1, 2, 3, 4}
        elif dt_norm in {"weekend", "weekends", "周末"}:
            day_type = "weekend"
            day_type_set = {5, 6}
        else:
            raise ValueError(
                f"Invalid condition.time_window.day_type={raw_day_type!r}: expected 'weekday' or 'weekend'"
            )

    raw_dows = tw_cfg.get("days_of_week")
    explicit_set: set[int] | None = None
    if raw_dows is not None:
        items = _as_list(raw_dows)
        if items:
            explicit_set = set()
            for item in items:
                key = str(item).strip().lower()
                if key in _DOW_NAME_MAP:
                    explicit_set.add(_DOW_NAME_MAP[key])
                else:
                    raise ValueError(
                        f"Invalid condition.time_window.days_of_week item={item!r}: "
                        "expected 0..6 (0=Mon..6=Sun) or weekday name (e.g. 'mon', 'sat', '周六')"
                    )

    if day_type_set is not None and explicit_set is not None:
        merged = sorted(day_type_set & explicit_set)
        if not merged:
            raise ValueError(
                f"Contradictory condition.time_window.day_type={day_type!r} and days_of_week={raw_dows!r}"
            )
        return merged, day_type
    if explicit_set is not None:
        return sorted(explicit_set), day_type
    if day_type_set is not None:
        return sorted(day_type_set), day_type
    return [], None


def _parse_temporal_granularity(tw_cfg: Mapping[str, Any]) -> str:
    raw = tw_cfg.get("temporal_granularity", "auto")
    if raw is None or not str(raw).strip():
        return "auto"
    val = str(raw).strip().lower()
    if val not in _VALID_TEMPORAL_GRANULARITIES:
        raise ValueError(
            f"Invalid condition.time_window.temporal_granularity={raw!r}: "
            f"expected one of {sorted(_VALID_TEMPORAL_GRANULARITIES)}"
        )
    return val


def _parse_hour_map(raw: Any) -> dict[int, float]:
    out: dict[int, float] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            hk = _normalize_hour_key(k)
            if hk is not None and v is not None:
                fv = float(v)
                if math.isfinite(fv) and fv >= 0.0:
                    out[hk] = fv
    elif isinstance(raw, (list, tuple)) and len(raw) == 24:
        for h, v in enumerate(raw):
            fv = float(v)
            if math.isfinite(fv) and fv >= 0.0:
                out[h] = fv
    return out


def collect_condition_feature_names(raw_cfg: Mapping[str, Any] | None) -> set[str]:
    """Return the set of feature names referenced by a raw condition config."""
    if not raw_cfg or not bool(raw_cfg.get("enabled", False)):
        return set()
    names: set[str] = set()
    for section in ("filters", "exclude", "target_mix", "volume_targets"):
        block = raw_cfg.get(section)
        if isinstance(block, Mapping):
            names.update(str(k) for k in block.keys() if k)
    if raw_cfg.get("ims_forecast"):
        names.add(str((raw_cfg.get("ims_forecast") or {}).get("target_field", "slot_id")))
    return names


def compile_condition_spec(
    raw_cfg: Mapping[str, Any] | None,
    feature_map_decoder=None,
    *,
    default_total_records: int | None = None,
) -> ConditionSpec:
    """Compile a user-facing condition dict into a ``ConditionSpec``.

    Human-readable values (e.g. ``{"slot_form": ["激励视频"]}``) are
    forward-encoded via ``feature_map_decoder`` when available while keeping
    raw values for post-decode evaluation.
    """
    if not raw_cfg or not bool(raw_cfg.get("enabled", False)):
        return ConditionSpec(enabled=False)

    def _encode_one(field_name: str, val: Any) -> list[str]:
        val_s = _value_str(val)
        if feature_map_decoder is not None and hasattr(feature_map_decoder, "encode_feature_values"):
            return feature_map_decoder.encode_feature_values(field_name, val_s)
        return [val_s]

    filters: dict[str, list[str]] = {}
    encoded_filters: dict[str, list[str]] = {}
    for field_name, vals in (raw_cfg.get("filters") or {}).items():
        fname = str(field_name)
        raw_vals = [_value_str(v) for v in _as_list(vals) if v is not None]
        if not raw_vals:
            continue
        filters[fname] = raw_vals
        enc: list[str] = []
        for rv in raw_vals:
            for ev in _encode_one(fname, rv):
                if ev not in enc:
                    enc.append(ev)
        encoded_filters[fname] = enc

    exclude: dict[str, list[str]] = {}
    encoded_exclude: dict[str, list[str]] = {}
    for field_name, vals in (raw_cfg.get("exclude") or {}).items():
        fname = str(field_name)
        raw_vals = [_value_str(v) for v in _as_list(vals) if v is not None]
        if not raw_vals:
            continue
        exclude[fname] = raw_vals
        enc = []
        for rv in raw_vals:
            for ev in _encode_one(fname, rv):
                if ev not in enc:
                    enc.append(ev)
        encoded_exclude[fname] = enc

    range_filters: dict[str, dict[str, Any]] = {}
    for field_name, rule_raw in (raw_cfg.get("range_filters") or {}).items():
        if rule_raw is None:
            continue
        fname = str(field_name)
        range_filters[fname] = _parse_range_rule(fname, rule_raw)

    target_mix: dict[str, dict[str, float]] = {}
    encoded_target_mix: dict[str, dict[str, tuple[float, list[str]]]] = {}
    for field_name, weights_map in (raw_cfg.get("target_mix") or {}).items():
        fname = str(field_name)
        if not isinstance(weights_map, Mapping):
            continue
        clean: dict[str, float] = {}
        for rk, w in weights_map.items():
            fw = float(w)
            if math.isfinite(fw) and fw > 0.0:
                clean[_value_str(rk)] = fw
        total_w = sum(clean.values())
        if total_w <= 0.0:
            continue
        norm_clean = {k: v / total_w for k, v in clean.items()}
        target_mix[fname] = norm_clean
        encoded_target_mix[fname] = {rk: (w, _encode_one(fname, rk)) for rk, w in norm_clean.items()}

    volume_targets: dict[str, dict[str, int]] = {}
    encoded_volume_targets: dict[str, dict[str, tuple[int, list[str]]]] = {}

    ims_cfg = raw_cfg.get("ims_forecast")
    if isinstance(ims_cfg, Mapping) and ims_cfg.get("csv_path"):
        target_field = str(ims_cfg.get("target_field", "slot_id"))
        scale_total = ims_cfg.get("scale_to_total", default_total_records)
        ims_counts = load_ims_volume_targets(
            ims_cfg["csv_path"],
            target_date=ims_cfg.get("target_date"),
            slot_col=ims_cfg.get("slot_col"),
            value_col=ims_cfg.get("value_col"),
            date_col=ims_cfg.get("date_col"),
            scale_to_total=int(scale_total) if scale_total is not None else None,
            top_k=ims_cfg.get("top_k"),
        )
        if ims_counts:
            volume_targets[target_field] = dict(ims_counts)

    for field_name, counts_map in (raw_cfg.get("volume_targets") or {}).items():
        fname = str(field_name)
        if not isinstance(counts_map, Mapping):
            continue
        clean_vol = {
            _value_str(rk): int(cnt)
            for rk, cnt in counts_map.items()
            if cnt is not None and int(cnt) > 0
        }
        if clean_vol:
            volume_targets[fname] = clean_vol

    for fname, counts_map in volume_targets.items():
        encoded_volume_targets[fname] = {
            rk: (cnt, _encode_one(fname, rk)) for rk, cnt in counts_map.items()
        }

    tw_cfg = raw_cfg.get("time_window") or {}
    window_start, window_end = _parse_date_window(tw_cfg) if isinstance(tw_cfg, Mapping) else (None, None)
    days_of_week, day_type = _parse_days_of_week(tw_cfg) if isinstance(tw_cfg, Mapping) else ([], None)
    temporal_granularity = _parse_temporal_granularity(tw_cfg) if isinstance(tw_cfg, Mapping) else "auto"
    hour_weights = _parse_hour_map(tw_cfg.get("hour_weights") if isinstance(tw_cfg, Mapping) else None)
    hour_multipliers = _parse_hour_map(tw_cfg.get("hour_multipliers") if isinstance(tw_cfg, Mapping) else None)

    beh_cfg = raw_cfg.get("behavior_targets") or {}
    if not isinstance(beh_cfg, Mapping):
        beh_cfg = {}

    def _opt_float(key: str) -> float | None:
        v = beh_cfg.get(key)
        return float(v) if v is not None else None

    hour_aware_ctx = bool(raw_cfg.get("hour_aware_context", True))
    dow_aware_ctx = bool(raw_cfg.get("dow_aware_context", True))
    dow_aware_prof = bool(raw_cfg.get("dow_aware_profile", True))

    return ConditionSpec(
        enabled=True,
        filters=filters,
        exclude=exclude,
        range_filters=range_filters,
        target_mix=target_mix,
        volume_targets=volume_targets,
        encoded_filters=encoded_filters,
        encoded_exclude=encoded_exclude,
        encoded_target_mix=encoded_target_mix,
        encoded_volume_targets=encoded_volume_targets,
        window_start=window_start,
        window_end=window_end,
        days_of_week=days_of_week,
        day_type=day_type,
        temporal_granularity=temporal_granularity,
        clamp_to_window=bool(tw_cfg.get("clamp_to_window", True)) if isinstance(tw_cfg, Mapping) else True,
        preserve_empirical_diurnal=(
            bool(tw_cfg.get("preserve_empirical_diurnal", True)) if isinstance(tw_cfg, Mapping) else True
        ),
        hour_weights=hour_weights,
        hour_multipliers=hour_multipliers,
        hour_aware_context=hour_aware_ctx,
        dow_aware_context=dow_aware_ctx,
        dow_aware_profile=dow_aware_prof,
        target_ctr=_opt_float("target_ctr"),
        ctr_multiplier=_opt_float("ctr_multiplier"),
        target_cvr=_opt_float("target_cvr"),
        target_cvr_given_click=_opt_float("target_cvr_given_click"),
        cvr_multiplier=_opt_float("cvr_multiplier"),
        calibration_samples=max(64, int(beh_cfg.get("calibration_samples", 4096))),
    )


# ---------------------------------------------------------------------------
# ConditionalPriorSampler (O(1) inverted-index wrapper around AdCSPPFlowPrior)
# ---------------------------------------------------------------------------


def shard_volume_targets(
    encoded_volume_targets: Mapping[str, Mapping[str, tuple[int, list[str]]]],
    worker_idx: int,
    num_workers: int,
) -> dict[str, dict[str, tuple[int, list[str]]]]:
    """Deterministically shard per-bucket exact volume quotas across workers."""
    n_w = max(1, int(num_workers))
    w_idx = int(worker_idx) % n_w
    sharded: dict[str, dict[str, tuple[int, list[str]]]] = {}
    for fname, buckets in encoded_volume_targets.items():
        w_buckets: dict[str, tuple[int, list[str]]] = {}
        for idx, (rk, (total_cnt, enc_vals)) in enumerate(buckets.items()):
            base, rem = divmod(int(total_cnt), n_w)
            # Rotate remainder offset by bucket index so workers stay balanced.
            extra = 1 if ((w_idx - idx) % n_w) < rem else 0
            cnt = base + extra
            if cnt > 0:
                w_buckets[rk] = (cnt, list(enc_vals))
        if w_buckets:
            sharded[fname] = w_buckets
    return sharded


class ConditionalPriorSampler:
    """Drop-in conditional wrapper over ``AdCSPPFlowPrior``.

    Provides O(1) filtered / mixed / hour-stratified / quota-driven sampling
    while preserving the exact ``AdCSPPFlowPrior`` method signatures expected
    by ``AdCSPPPathGenerator`` and ``ExposureOpportunityGenerator``.
    """

    def __init__(
        self,
        base_prior,
        condition: ConditionSpec,
        *,
        worker_idx: int = 0,
        num_workers: int = 1,
    ):
        self.base_prior = base_prior
        self.condition = condition
        self.timestamp_field = base_prior.timestamp_field
        self.worker_idx = int(worker_idx)
        self.num_workers = max(1, int(num_workers))

        self._profile_keys: set[str] = set()
        if base_prior.profiles:
            sample_p = base_prior.profiles[0]
            self._profile_keys.update((sample_p.get("static_features") or {}).keys())
            self._profile_keys.update((sample_p.get("dynamic_features") or {}).keys())
        self._context_keys: set[str] = set()
        if base_prior.contexts:
            self._context_keys.update(base_prior.contexts[0].keys())

        # Partition filters/excludes into context-level vs profile-level
        self._ctx_filters: dict[str, set[str]] = {}
        self._prof_filters: dict[str, set[str]] = {}
        for fname, enc_vals in condition.encoded_filters.items():
            target_set = set(enc_vals)
            if fname in self._context_keys or fname not in self._profile_keys:
                self._ctx_filters[fname] = target_set
            else:
                self._prof_filters[fname] = target_set

        self._ctx_excludes: dict[str, set[str]] = {}
        self._prof_excludes: dict[str, set[str]] = {}
        for fname, enc_vals in condition.encoded_exclude.items():
            target_set = set(enc_vals)
            if fname in self._context_keys or fname not in self._profile_keys:
                self._ctx_excludes[fname] = target_set
            else:
                self._prof_excludes[fname] = target_set

        self._ctx_ranges: dict[str, dict[str, Any]] = {}
        self._prof_ranges: dict[str, dict[str, Any]] = {}
        for fname, rule in condition.range_filters.items():
            if fname in self._context_keys or fname not in self._profile_keys:
                self._ctx_ranges[fname] = rule
            else:
                self._prof_ranges[fname] = rule

        # 1. Eligible profiles + day-of-week / day-type inverted indices
        self.eligible_profile_indices: list[int] = []
        self.profiles_by_dow: dict[int, list[int]] = defaultdict(list)
        self.profiles_by_day_type: dict[int, list[int]] = defaultdict(list)  # 0=weekday, 1=weekend
        for idx, prof in enumerate(base_prior.profiles):
            if self._profile_matches(prof):
                self.eligible_profile_indices.append(idx)
                raw_ts = prof.get("initial_timestamp")
                if isinstance(raw_ts, (int, float)) and int(raw_ts) > 0:
                    p_dow = epoch_day_of_week(int(raw_ts))
                    self.profiles_by_dow[p_dow].append(idx)
                    self.profiles_by_day_type[1 if p_dow >= 5 else 0].append(idx)
        if not self.eligible_profile_indices:
            prof_diag = {}
            for fname in self._prof_ranges:
                vals = [
                    fv
                    for p in base_prior.profiles
                    for fv in [_to_float_or_none((p.get("static_features") or {}).get(fname, (p.get("dynamic_features") or {}).get(fname)))]
                    if fv is not None
                ]
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    prof_diag[fname] = {
                        "min": float(np.min(arr)),
                        "p50": float(np.percentile(arr, 50)),
                        "max": float(np.max(arr)),
                    }
            raise ValueError(
                f"Condition profile filters matched 0 profiles out of {len(base_prior.profiles)}: "
                f"filters={condition.filters}, exclude={condition.exclude}, "
                f"range_filters={condition.range_filters}, prior_ranges={prof_diag}"
            )

        # 2. Eligible contexts + inverted indices by (dow, hour), (day_type, hour), hour, dow, and (field, val)
        self.eligible_context_indices: list[int] = []
        eligible_ctx_set: set[int] = set()
        self.hour_context_indices: dict[int, list[int]] = defaultdict(list)
        self.dow_context_indices: dict[int, list[int]] = defaultdict(list)
        self.day_type_context_indices: dict[int, list[int]] = defaultdict(list)
        self.dow_hour_context_indices: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.day_type_hour_context_indices: dict[tuple[int, int], list[int]] = defaultdict(list)

        indexed_fields = set(condition.encoded_target_mix.keys()) | set(condition.encoded_volume_targets.keys())
        self._field_val_indices: dict[str, dict[str, list[int]]] = {f: defaultdict(list) for f in indexed_fields}

        for idx, ctx in enumerate(base_prior.contexts):
            if not self._context_matches(ctx):
                continue
            self.eligible_context_indices.append(idx)
            eligible_ctx_set.add(idx)
            ev_hour = ctx.get("__event_hour__")
            ev_dow = ctx.get("__event_dow__")
            valid_hour = isinstance(ev_hour, int) and 0 <= ev_hour <= 23
            valid_dow = isinstance(ev_dow, int) and 0 <= ev_dow <= 6
            if valid_hour:
                self.hour_context_indices[ev_hour].append(idx)
            if valid_dow:
                dt_flag = 1 if ev_dow >= 5 else 0
                self.dow_context_indices[ev_dow].append(idx)
                self.day_type_context_indices[dt_flag].append(idx)
                if valid_hour:
                    self.dow_hour_context_indices[(ev_dow, ev_hour)].append(idx)
                    self.day_type_hour_context_indices[(dt_flag, ev_hour)].append(idx)
            for fname in indexed_fields:
                if fname in ctx and ctx[fname] is not None:
                    self._field_val_indices[fname][_value_str(ctx[fname])].append(idx)

        if not self.eligible_context_indices:
            diagnostics = {}
            for fname in self._ctx_filters:
                top_vals = Counter(
                    _value_str(c.get(fname)) for c in base_prior.contexts if c.get(fname) is not None
                ).most_common(5)
                diagnostics[fname] = [v for v, _ in top_vals]
            range_diag = {}
            for fname in self._ctx_ranges:
                vals = [
                    fv
                    for c in base_prior.contexts
                    for fv in [_to_float_or_none(c.get(fname))]
                    if fv is not None
                ]
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    range_diag[fname] = {
                        "min": float(np.min(arr)),
                        "p50": float(np.percentile(arr, 50)),
                        "max": float(np.max(arr)),
                    }
            raise ValueError(
                f"Condition context filters matched 0 contexts out of {len(base_prior.contexts)}. "
                f"filters={condition.filters}, encoded_filters={condition.encoded_filters}, "
                f"range_filters={condition.range_filters}, sample_prior_values={diagnostics}, "
                f"prior_ranges={range_diag}"
            )

        # Intersect Markov prev-slot transitions with eligible contexts (and dow/day_type sub-indices)
        self._eligible_prev_slot: dict[str, list[int]] = {}
        self._eligible_prev_slot_by_dow: dict[tuple[str, int], list[int]] = defaultdict(list)
        self._eligible_prev_slot_by_day_type: dict[tuple[str, int], list[int]] = defaultdict(list)
        for slot_key, idx_list in base_prior.contexts_by_prev_slot_indices.items():
            kept = [int(i) for i in idx_list if int(i) in eligible_ctx_set]
            if kept:
                self._eligible_prev_slot[slot_key] = kept
                for c_idx in kept:
                    ed = base_prior.contexts[c_idx].get("__event_dow__")
                    if isinstance(ed, int) and 0 <= ed <= 6:
                        self._eligible_prev_slot_by_dow[(slot_key, ed)].append(c_idx)
                        self._eligible_prev_slot_by_day_type[(slot_key, 1 if ed >= 5 else 0)].append(c_idx)

        # 3. Compile target_mix sampling plan (O(1) hierarchical temporal bucket lookup)
        self._mix_plan: list[tuple[list[float], list[list[int]], list[dict[str, Any]]]] = []
        for fname, buckets in condition.encoded_target_mix.items():
            fmap = self._field_val_indices.get(fname, {})
            probs: list[float] = []
            bucket_indices: list[list[int]] = []
            bucket_temporal: list[dict[str, Any]] = []
            for raw_label, (weight, enc_vals) in buckets.items():
                matched: list[int] = []
                for ev in enc_vals:
                    matched.extend(fmap.get(ev, ()))
                if not matched:
                    continue
                probs.append(float(weight))
                bucket_indices.append(matched)
                bucket_temporal.append(self._build_temporal_subindex(matched))
            if probs:
                p_sum = sum(probs)
                self._mix_plan.append(([p / p_sum for p in probs], bucket_indices, bucket_temporal))

        # 4. Compile sharded exact volume_targets queue (round-robin/shuffled per worker)
        self._quota_queue: list[tuple[list[int], dict[str, Any]]] = []
        self._quota_cursor = 0
        sharded_vol = shard_volume_targets(condition.encoded_volume_targets, self.worker_idx, self.num_workers)
        if sharded_vol:
            # Take primary volume target field (typically "slot_id")
            primary_field = next(iter(sharded_vol.keys()))
            fmap = self._field_val_indices.get(primary_field, {})
            expanded: list[tuple[list[int], dict[str, Any]]] = []
            for raw_label, (cnt, enc_vals) in sharded_vol[primary_field].items():
                matched = []
                for ev in enc_vals:
                    matched.extend(fmap.get(ev, ()))
                if not matched:
                    continue
                pair = (matched, self._build_temporal_subindex(matched))
                expanded.extend([pair] * int(cnt))
            if expanded:
                order = self.rng.permutation(len(expanded))
                self._quota_queue = [expanded[int(i)] for i in order]

        # 5. Compile temporal distribution over [window_start, window_end] or empirical span
        self._hour_probs: np.ndarray | None = None
        self._valid_hours_in_window: list[tuple[int, int, int]] = []  # (hour, seg_start, seg_end)
        self._build_temporal_sampler()

    def _build_temporal_subindex(self, indices: list[int]) -> dict[str, Any]:
        by_dow_hour: dict[tuple[int, int], list[int]] = defaultdict(list)
        by_dt_hour: dict[tuple[int, int], list[int]] = defaultdict(list)
        by_hour: dict[int, list[int]] = defaultdict(list)
        by_dow: dict[int, list[int]] = defaultdict(list)
        by_dt: dict[int, list[int]] = defaultdict(list)
        for c_idx in indices:
            ctx = self.base_prior.contexts[c_idx]
            eh = ctx.get("__event_hour__")
            ed = ctx.get("__event_dow__")
            valid_h = isinstance(eh, int) and 0 <= eh <= 23
            valid_d = isinstance(ed, int) and 0 <= ed <= 6
            if valid_h:
                by_hour[eh].append(c_idx)
            if valid_d:
                dt = 1 if ed >= 5 else 0
                by_dow[ed].append(c_idx)
                by_dt[dt].append(c_idx)
                if valid_h:
                    by_dow_hour[(ed, eh)].append(c_idx)
                    by_dt_hour[(dt, eh)].append(c_idx)
        return {
            "dow_hour": by_dow_hour,
            "dt_hour": by_dt_hour,
            "hour": by_hour,
            "dow": by_dow,
            "dt": by_dt,
        }

    def _pick_from_temporal_subindex(
        self,
        all_cands: list[int],
        subindex: Mapping[str, Any],
        dow: int,
        hour: int,
    ) -> list[int]:
        use_hour = self.condition.hour_aware_context
        use_dow = self.condition.dow_aware_context
        dt = 1 if dow >= 5 else 0
        min_bucket = min(16, max(1, len(all_cands) // 20))

        if use_dow and use_hour:
            pool = subindex["dow_hour"].get((dow, hour))
            if pool and len(pool) >= min_bucket:
                return pool
            pool = subindex["dt_hour"].get((dt, hour))
            if pool and len(pool) >= min_bucket:
                return pool
            # Allow smaller exact (dow, hour) match if no larger day-type match exists
            pool = subindex["dow_hour"].get((dow, hour))
            if pool:
                return pool
            pool = subindex["dt_hour"].get((dt, hour))
            if pool:
                return pool
        if use_hour:
            pool = subindex["hour"].get(hour)
            if pool:
                return pool
        if use_dow:
            pool = subindex["dow"].get(dow)
            if pool and len(pool) >= min_bucket:
                return pool
            pool = subindex["dt"].get(dt)
            if pool:
                return pool
            pool = subindex["dow"].get(dow)
            if pool:
                return pool
        return all_cands

    @property
    def rng(self) -> np.random.Generator:
        return self.base_prior.rng

    @rng.setter
    def rng(self, value: np.random.Generator) -> None:
        self.base_prior.rng = value

    def _profile_matches(self, prof: Mapping[str, Any]) -> bool:
        if not self._prof_filters and not self._prof_excludes and not self._prof_ranges:
            return True
        static = prof.get("static_features") or {}
        dyn = prof.get("dynamic_features") or {}
        for fname, allowed in self._prof_filters.items():
            val = static.get(fname, dyn.get(fname))
            if val is None or _value_str(val) not in allowed:
                return False
        for fname, blocked in self._prof_excludes.items():
            val = static.get(fname, dyn.get(fname))
            if val is not None and _value_str(val) in blocked:
                return False
        for fname, rule in self._prof_ranges.items():
            val = static.get(fname, dyn.get(fname))
            if not _matches_range_rule(val, rule):
                return False
        return True

    def _context_matches(self, ctx: Mapping[str, Any]) -> bool:
        for fname, allowed in self._ctx_filters.items():
            val = ctx.get(fname)
            if val is None or _value_str(val) not in allowed:
                return False
        for fname, blocked in self._ctx_excludes.items():
            val = ctx.get(fname)
            if val is not None and _value_str(val) in blocked:
                return False
        for fname, rule in self._ctx_ranges.items():
            val = ctx.get(fname)
            if not _matches_range_rule(val, rule):
                return False
        return True

    def _build_temporal_sampler(self) -> None:
        c = self.condition

        # Build 7 x 24 empirical matrix: prefer exact full-dataset counts from prior,
        # fallback to eligible profile timestamps for legacy priors.
        dow_hour_counts = np.zeros((7, 24), dtype=np.float64)
        raw_dow = getattr(self.base_prior, "temporal_counts_by_dow", None)
        if isinstance(raw_dow, list) and len(raw_dow) == 7:
            arr_dow = np.asarray(raw_dow, dtype=np.float64)
            if arr_dow.shape == (7, 24) and float(arr_dow.sum()) > 0.0:
                dow_hour_counts = arr_dow.copy()
        if float(dow_hour_counts.sum()) <= 0.0:
            for idx in self.eligible_profile_indices:
                ts = self.base_prior.profiles[idx].get("initial_timestamp")
                if isinstance(ts, (int, float)) and int(ts) > 0:
                    ts_i = int(ts)
                    dow_hour_counts[epoch_day_of_week(ts_i), epoch_hour(ts_i)] += 1.0

        date_hour_counts: dict[str, np.ndarray] = {}
        raw_dates = getattr(self.base_prior, "temporal_counts_by_date", None)
        if isinstance(raw_dates, Mapping):
            for dk, vals in raw_dates.items():
                if isinstance(vals, (list, tuple)) and len(vals) == 24:
                    arr_d = np.asarray(vals, dtype=np.float64)
                    if float(arr_d.sum()) > 0.0:
                        date_hour_counts[str(dk)] = arr_d

        # Per-day-type (weekday vs weekend) and global 24h empirical curves
        # Average across observed days so weekday (5 days) and weekend (2 days) stay on per-day scale.
        obs_weekday = [d for d in range(5) if float(dow_hour_counts[d].sum()) > 0.0]
        obs_weekend = [d for d in (5, 6) if float(dow_hour_counts[d].sum()) > 0.0]
        obs_all = obs_weekday + obs_weekend

        weekday_curve = (
            dow_hour_counts[obs_weekday].mean(axis=0) if obs_weekday else np.zeros((24,), dtype=np.float64)
        )
        weekend_curve = (
            dow_hour_counts[obs_weekend].mean(axis=0) if obs_weekend else np.zeros((24,), dtype=np.float64)
        )
        global_curve = (
            dow_hour_counts[obs_all].mean(axis=0) if obs_all else np.ones((24,), dtype=np.float64)
        )
        if float(global_curve.sum()) <= 0.0:
            global_curve[:] = 1.0

        # Scale each observed day-of-week row by how many calendar dates of that dow were seen
        # when date counts are available, so multi-week priors remain on per-day scale.
        dow_day_occ = np.zeros((7,), dtype=np.float64)
        for dk in date_hour_counts:
            ts_d = parse_event_timestamp(f"{dk} 00:00:00", default=0)
            if ts_d > 0:
                dow_day_occ[epoch_day_of_week(ts_d)] += 1.0
        per_day_dow_counts = dow_hour_counts.copy()
        for d in range(7):
            if dow_day_occ[d] > 1.0:
                per_day_dow_counts[d] /= dow_day_occ[d]

        has_time_override = (
            c.window_start is not None
            or c.window_end is not None
            or bool(c.days_of_week)
            or c.day_type is not None
            or bool(c.hour_weights)
            or bool(c.hour_multipliers)
        )
        if not has_time_override:
            return

        explicit_hour_w: np.ndarray | None = None
        if c.hour_weights:
            explicit_hour_w = np.zeros((24,), dtype=np.float64)
            for h, w in c.hour_weights.items():
                explicit_hour_w[h] = w

        # Resolve window bounds (default to empirical span if only days_of_week/day_type/hour_weights given)
        w_start = c.window_start
        w_end = c.window_end
        if w_start is None or w_end is None:
            valid_ts = [
                int(self.base_prior.profiles[idx]["initial_timestamp"])
                for idx in self.eligible_profile_indices
                if isinstance(self.base_prior.profiles[idx].get("initial_timestamp"), (int, float))
                and int(self.base_prior.profiles[idx]["initial_timestamp"]) > 0
            ]
            if valid_ts:
                if w_start is None:
                    w_start = min(valid_ts)
                if w_end is None:
                    w_end = max(valid_ts)
            else:
                w_start = w_start or 1_700_000_000
                w_end = w_end or (w_start + 86399)
        if w_end < w_start:
            w_end = w_start

        allowed_dows = set(c.days_of_week) if c.days_of_week else None
        granularity = c.temporal_granularity or "auto"

        def _curve_for_day(date_key: str, dow: int) -> np.ndarray:
            if explicit_hour_w is not None:
                return explicit_hour_w
            if not c.preserve_empirical_diurnal:
                return np.ones((24,), dtype=np.float64)
            if granularity == "global":
                return global_curve
            if granularity == "date":
                exact = date_hour_counts.get(date_key)
                if exact is not None and float(exact.sum()) > 0.0:
                    return exact
                if float(per_day_dow_counts[dow].sum()) > 0.0:
                    return per_day_dow_counts[dow]
                dt_curve = weekend_curve if dow >= 5 else weekday_curve
                return dt_curve if float(dt_curve.sum()) > 0.0 else global_curve
            if granularity == "day_type":
                dt_curve = weekend_curve if dow >= 5 else weekday_curve
                return dt_curve if float(dt_curve.sum()) > 0.0 else global_curve
            # Default "auto" / "dow": exact day-of-week curve -> same day_type (weekday/weekend) -> global
            if float(per_day_dow_counts[dow].sum()) > 0.0:
                return per_day_dow_counts[dow]
            dt_curve = weekend_curve if dow >= 5 else weekday_curve
            if float(dt_curve.sum()) > 0.0:
                return dt_curve
            return global_curve

        # Enumerate hour segments covering [w_start, w_end]
        segments: list[tuple[int, int, int]] = []
        seg_weights: list[float] = []
        cur = int(w_start)
        end_ts = int(w_end)
        # Guard against multi-year windows creating excessive segments: cap at 366 days * 24h
        max_segments = 366 * 24
        day_curve_cache: dict[int, np.ndarray] = {}
        day_filtered_count = 0
        while cur <= end_ts and len(segments) < max_segments:
            hour_floor = (cur // 3600) * 3600
            seg_end = min(end_ts, hour_floor + 3599)
            day_num = cur // 86400
            dow = epoch_day_of_week(cur)
            if allowed_dows is not None and dow not in allowed_dows:
                day_filtered_count += 1
                cur = seg_end + 1
                continue
            h = epoch_hour(cur)
            day_curve = day_curve_cache.get(day_num)
            if day_curve is None:
                date_key = datetime.fromtimestamp(day_num * 86400, tz=timezone.utc).strftime("%Y-%m-%d")
                day_curve = _curve_for_day(date_key, dow)
                day_curve_cache[day_num] = day_curve
            w = float(day_curve[h])
            if c.hour_multipliers and h in c.hour_multipliers:
                w *= float(c.hour_multipliers[h])
            duration_frac = float(seg_end - cur + 1) / 3600.0
            w *= duration_frac
            if w > 0.0:
                segments.append((h, cur, seg_end))
                seg_weights.append(w)
            cur = seg_end + 1

        if not segments:
            if allowed_dows is not None and day_filtered_count > 0:
                allowed_names = [_DOW_SHORT_NAMES[d] for d in sorted(allowed_dows)]
                raise ValueError(
                    f"No calendar segments in [{format_event_timestamp(w_start)}, "
                    f"{format_event_timestamp(w_end)}] match days_of_week={allowed_names} "
                    f"(day_type={c.day_type!r})."
                )
            # Fallback if user set hour_weights=0 for all hours inside the window
            segments = [(epoch_hour(w_start), int(w_start), int(w_end))]
            seg_weights = [1.0]

        arr_w = np.asarray(seg_weights, dtype=np.float64)
        self._hour_probs = arr_w / arr_w.sum()
        self._valid_hours_in_window = segments

    def sample_timestamp(self, empirical_ts: int | None = None) -> int:
        if self._hour_probs is not None and self._valid_hours_in_window:
            seg_idx = int(self.rng.choice(len(self._valid_hours_in_window), p=self._hour_probs))
            _, seg_start, seg_end = self._valid_hours_in_window[seg_idx]
            if seg_end <= seg_start:
                return int(seg_start)
            return int(self.rng.integers(seg_start, seg_end + 1))
        if empirical_ts is not None and int(empirical_ts) > 0:
            return int(empirical_ts)
        return self.default_start_timestamp()

    def _pick_profile_index_for_timestamp(self, timestamp: int | None) -> int:
        if timestamp is not None and int(timestamp) > 0 and self.condition.dow_aware_profile:
            dow = epoch_day_of_week(int(timestamp))
            dt = 1 if dow >= 5 else 0
            min_bucket = min(16, max(1, len(self.eligible_profile_indices) // 20))
            pool = self.profiles_by_dow.get(dow)
            if pool and len(pool) >= min_bucket:
                return pool[int(self.rng.integers(0, len(pool)))]
            pool = self.profiles_by_day_type.get(dt)
            if pool and len(pool) >= min_bucket:
                return pool[int(self.rng.integers(0, len(pool)))]
            pool = self.profiles_by_dow.get(dow)
            if pool:
                return pool[int(self.rng.integers(0, len(pool)))]
            pool = self.profiles_by_day_type.get(dt)
            if pool:
                return pool[int(self.rng.integers(0, len(pool)))]
        return self.eligible_profile_indices[int(self.rng.integers(0, len(self.eligible_profile_indices)))]

    @property
    def _use_daily_trajectory(self) -> bool:
        c = self.condition
        return bool(
            c.window_start is not None
            and c.window_end is not None
            and (int(c.window_end) - int(c.window_start)) <= 2 * 86400
        )

    def sample_user_session(self, user_id: str | None = None):
        has_time_override = bool(self._hour_probs is not None and self._valid_hours_in_window)
        if has_time_override:
            # Sample target timestamp first so the user profile matches the target day-of-week / weekend regime.
            sampled_ts = self.sample_timestamp(None)
            p_idx = self._pick_profile_index_for_timestamp(sampled_ts)
        else:
            p_idx = self.eligible_profile_indices[int(self.rng.integers(0, len(self.eligible_profile_indices)))]
            raw_ts = self.base_prior.profiles[p_idx].get("initial_timestamp")
            emp_ts = int(raw_ts) if isinstance(raw_ts, (int, float)) and int(raw_ts) > 0 else None
            sampled_ts = self.sample_timestamp(emp_ts)
        values = self.base_prior.profiles[p_idx]
        sampled_user_id = str(user_id or f"generated_user_{int(self.rng.integers(0, 2**31))}")
        static_features = values.get("static_features")
        if static_features is None:
            static_features = values.get("features", values)
        history = {}
        history.update(values.get("dynamic_features", {}) or {})
        history.update(values.get("sequence_features", {}) or {})
        pl_key = "daily_path_length" if self._use_daily_trajectory else "path_length"
        raw_pl = values.get(pl_key)
        if isinstance(raw_pl, (int, float)) and int(raw_pl) >= 1:
            bound_pl = int(raw_pl)
        else:
            bound_pl = self.sample_path_length()

        planned_ts: list[int] | None = None
        c = self.condition
        allowed_dows = set(c.days_of_week) if c.days_of_week else None
        if not has_time_override:
            raw_ev_ts = values.get("event_timestamps")
            if isinstance(raw_ev_ts, list) and raw_ev_ts:
                planned_ts = [int(t) for t in raw_ev_ts if isinstance(t, (int, float)) and int(t) > 0] or None
        elif self._use_daily_trajectory:
            raw_offsets = values.get("daily_offsets")
            if isinstance(raw_offsets, list) and raw_offsets:
                seq: list[int] = [int(sampled_ts)]
                for off in raw_offsets[1:]:
                    cand = int(sampled_ts) + max(0, int(off))
                    if c.window_end is not None and cand > int(c.window_end):
                        break
                    if allowed_dows is not None and epoch_day_of_week(cand) not in allowed_dows:
                        break
                    seq.append(cand)
                planned_ts = seq
        else:
            raw_ev_ts = values.get("event_timestamps")
            if isinstance(raw_ev_ts, list) and raw_ev_ts:
                orig_first = int(raw_ev_ts[0])
                day_delta = (int(sampled_ts) // 86400 - orig_first // 86400) * 86400
                seq = [int(sampled_ts)]
                for t in raw_ev_ts[1:]:
                    cand = int(t) + day_delta
                    if cand < seq[-1]:
                        continue
                    if c.window_start is not None and cand < int(c.window_start):
                        continue
                    if c.window_end is not None and cand > int(c.window_end):
                        break
                    if allowed_dows is not None and epoch_day_of_week(cand) not in allowed_dows:
                        continue
                    seq.append(cand)
                planned_ts = seq
        if has_time_override and planned_ts:
            bound_pl = max(1, len(planned_ts))

        return (
            UserProfile(user_id=sampled_user_id, features=dict(static_features or {})),
            history,
            sampled_ts,
            bound_pl,
            planned_ts,
        )

    def sample_profile_with_history_and_timestamp(self, user_id: str | None = None):
        profile, history, sampled_ts, _, _ = self.sample_user_session(user_id=user_id)
        return profile, history, sampled_ts

    def sample_profile_with_history(self, user_id: str | None = None):
        profile, history, _, _, _ = self.sample_user_session(user_id=user_id)
        return profile, history

    def default_start_timestamp(self, fallback: int = 1_700_000_000) -> int:
        if self.condition.window_start is not None:
            return int(self.condition.window_start)
        return self.base_prior.default_start_timestamp(fallback)

    def sample_gap(self) -> int:
        if self._use_daily_trajectory and hasattr(self.base_prior, "sample_daily_gap"):
            return self.base_prior.sample_daily_gap()
        return self.base_prior.sample_gap()

    def sample_path_length(self) -> int:
        if self._use_daily_trajectory and hasattr(self.base_prior, "sample_daily_path_length"):
            return self.base_prior.sample_daily_path_length()
        return self.base_prior.sample_path_length()

    def worker_user_ids(self, worker_idx: int, num_workers: int) -> list[str]:
        return self.base_prior.worker_user_ids(worker_idx, num_workers)

    def _pick_context_index(self, timestamp: int, previous_context=None) -> int:
        ts_i = int(timestamp)
        hour = epoch_hour(ts_i)
        dow = epoch_day_of_week(ts_i)
        dt = 1 if dow >= 5 else 0
        use_hour = self.condition.hour_aware_context
        use_dow = self.condition.dow_aware_context

        # 1. Exact volume_targets quota takes top priority
        if self._quota_queue:
            if self._quota_cursor < len(self._quota_queue):
                all_cands, subindex = self._quota_queue[self._quota_cursor]
                self._quota_cursor += 1
            else:
                all_cands, subindex = self._quota_queue[int(self.rng.integers(0, len(self._quota_queue)))]
            pool = self._pick_from_temporal_subindex(all_cands, subindex, dow, hour)
            return pool[int(self.rng.integers(0, len(pool)))]

        # 2. Target mix categorical proportions
        if self._mix_plan:
            # If multiple mix fields exist, choose one proportionally; for a single field (standard case), exact mix.
            probs, bucket_indices, bucket_temporal = self._mix_plan[0]
            b_idx = int(self.rng.choice(len(probs), p=probs))
            pool = self._pick_from_temporal_subindex(bucket_indices[b_idx], bucket_temporal[b_idx], dow, hour)
            return pool[int(self.rng.integers(0, len(pool)))]

        # 3. Markov prev_slot transition within eligible contexts (preferring matching dow / day_type)
        if previous_context is not None:
            prev_slot = previous_context.slot_id if hasattr(previous_context, "slot_id") else previous_context.get("slot_id")
            if prev_slot is not None:
                slot_key = str(prev_slot)
                if use_dow:
                    cands = self._eligible_prev_slot_by_dow.get((slot_key, dow))
                    if cands:
                        return cands[int(self.rng.integers(0, len(cands)))]
                    cands = self._eligible_prev_slot_by_day_type.get((slot_key, dt))
                    if cands:
                        return cands[int(self.rng.integers(0, len(cands)))]
                cands = self._eligible_prev_slot.get(slot_key)
                if cands:
                    return cands[int(self.rng.integers(0, len(cands)))]

        # 4. Hierarchical (dow, hour) -> (day_type, hour) -> hour -> dow -> day_type context sampling
        min_bucket = min(16, max(1, len(self.eligible_context_indices) // 20))
        if use_dow and use_hour:
            pool = self.dow_hour_context_indices.get((dow, hour))
            if pool and len(pool) >= min_bucket:
                return pool[int(self.rng.integers(0, len(pool)))]
            pool = self.day_type_hour_context_indices.get((dt, hour))
            if pool and len(pool) >= min_bucket:
                return pool[int(self.rng.integers(0, len(pool)))]
            pool = self.dow_hour_context_indices.get((dow, hour))
            if pool:
                return pool[int(self.rng.integers(0, len(pool)))]
            pool = self.day_type_hour_context_indices.get((dt, hour))
            if pool:
                return pool[int(self.rng.integers(0, len(pool)))]
        if use_hour:
            h_pool = self.hour_context_indices.get(hour)
            if h_pool:
                return h_pool[int(self.rng.integers(0, len(h_pool)))]
        if use_dow:
            d_pool = self.dow_context_indices.get(dow)
            if d_pool and len(d_pool) >= min_bucket:
                return d_pool[int(self.rng.integers(0, len(d_pool)))]
            dt_pool = self.day_type_context_indices.get(dt)
            if dt_pool:
                return dt_pool[int(self.rng.integers(0, len(dt_pool)))]
            if d_pool:
                return d_pool[int(self.rng.integers(0, len(d_pool)))]

        # 5. Uniform over eligible contexts
        return self.eligible_context_indices[int(self.rng.integers(0, len(self.eligible_context_indices)))]

    def sample_context(self, profile, timestamp: int, previous_context=None) -> ExposureContext:
        eff_ts = int(timestamp)
        if self.condition.clamp_to_window:
            if self.condition.window_start is not None and eff_ts < self.condition.window_start:
                eff_ts = int(self.condition.window_start)
            if self.condition.window_end is not None and eff_ts > self.condition.window_end:
                eff_ts = int(self.condition.window_end)

        c_idx = self._pick_context_index(eff_ts, previous_context=previous_context)
        values = dict(self.base_prior.contexts[c_idx])
        values.pop("__event_hour__", None)
        values.pop("__event_dow__", None)
        if self.timestamp_field == "req_time" or "req_time" in values:
            values["req_time"] = format_event_timestamp(eff_ts)
        seq = int(getattr(self.base_prior, "_imp_seq", 0)) + 1
        self.base_prior._imp_seq = seq
        return ExposureContext(
            impression_id=f"generated_{profile.user_id}_{eff_ts}_{seq}",
            event_timestamp=eff_ts,
            slot_id=str(values.get("slot_id", "unknown")),
            features=values,
        )


# ---------------------------------------------------------------------------
# Behavior Hazard Calibration (Binary Search on Monotonic Survival Curve)
# ---------------------------------------------------------------------------


def _solve_hazard_scale_for_probs(base_probs: np.ndarray, target_mean: float) -> float:
    """Find ``s > 0`` such that ``mean(1 - (1 - p)^s) == target_mean``."""
    target = float(np.clip(target_mean, 1e-6, 1.0 - 1e-6))
    one_minus = np.clip(1.0 - base_probs.astype(np.float64), 1e-12, 1.0)
    log_one_minus = np.log(one_minus)
    lo, hi = -12.0, 12.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        scale = math.exp(mid)
        cur_mean = float(np.mean(1.0 - np.exp(log_one_minus * scale)))
        if cur_mean < target:
            lo = mid
        else:
            hi = mid
    return float(math.exp(0.5 * (lo + hi)))


def _solve_cvr_hazard_scale(
    click_probs: np.ndarray,
    base_conv_given_click: np.ndarray,
    target_cvr: float,
) -> float:
    """Find ``s > 0`` such that ``mean(p_clk * (1 - (1 - q)^s)) == target_cvr``."""
    mean_clk = float(np.mean(click_probs))
    if mean_clk <= 1e-9:
        return 1.0
    target = float(np.clip(target_cvr, 1e-7, mean_clk * (1.0 - 1e-6)))
    one_minus_q = np.clip(1.0 - base_conv_given_click.astype(np.float64), 1e-12, 1.0)
    log_one_minus_q = np.log(one_minus_q)
    lo, hi = -12.0, 12.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        scale = math.exp(mid)
        cur_cvr = float(np.mean(click_probs * (1.0 - np.exp(log_one_minus_q * scale))))
        if cur_cvr < target:
            lo = mid
        else:
            hi = mid
    return float(math.exp(0.5 * (lo + hi)))


def calibrate_behavior_scales(
    fast_model,
    sampler: ConditionalPriorSampler,
    condition: ConditionSpec,
    *,
    click_window_seconds: int = 30,
    conversion_window_seconds: int = 3600,
    latent_dim: int = 16,
    seed: int = 42,
) -> tuple[float, float, dict[str, Any]]:
    """Compute exact multiplicative hazard scales to hit target CTR / CVR.

    Preserves relative user/context ranking (AUC/GAUC invariant) while shifting
    the marginal click and conversion rates to match ``condition`` targets.
    """
    if not condition.has_behavior_targets:
        return 1.0, 1.0, {"calibrated": False, "click_hazard_scale": 1.0, "conversion_hazard_scale": 1.0}

    n_probe = max(64, int(condition.calibration_samples))
    orig_rng = sampler.rng
    sampler.rng = np.random.default_rng(int(seed) + 7919)
    base_clk = np.empty((n_probe,), dtype=np.float64)
    base_conv1 = np.empty((n_probe,), dtype=np.float64)
    try:
        for i in range(n_probe):
            profile, history, ts = sampler.sample_profile_with_history_and_timestamp(user_id=f"_cal_{i}")
            state = UserStateBuilder.build(profile, aggregate_features=history, latent_dim=latent_dim)
            ctx = sampler.sample_context(profile, ts)
            p_c, _, p_v1 = fast_model.predict_click_and_conversion(
                state, ctx, click_window_seconds, conversion_window_seconds
            )
            base_clk[i] = p_c
            base_conv1[i] = p_v1
    finally:
        sampler.rng = orig_rng

    base_ctr = float(np.mean(base_clk))
    base_cvr_given_click = float(np.mean(base_conv1))
    base_cvr = float(np.mean(base_clk * base_conv1))

    # 1. Solve click hazard scale
    click_scale = 1.0
    desired_ctr: float | None = None
    if condition.target_ctr is not None:
        desired_ctr = float(condition.target_ctr)
    elif condition.ctr_multiplier is not None:
        desired_ctr = base_ctr * float(condition.ctr_multiplier)
    if desired_ctr is not None:
        click_scale = _solve_hazard_scale_for_probs(base_clk, desired_ctr)

    cal_clk = 1.0 - np.power(np.clip(1.0 - base_clk, 1e-12, 1.0), click_scale)

    # 2. Solve conversion hazard scale
    conv_scale = 1.0
    desired_cvr: float | None = None
    if condition.target_cvr is not None:
        desired_cvr = float(condition.target_cvr)
    elif condition.cvr_multiplier is not None:
        desired_cvr = base_cvr * float(condition.cvr_multiplier)

    if condition.target_cvr_given_click is not None:
        conv_scale = _solve_hazard_scale_for_probs(base_conv1, float(condition.target_cvr_given_click))
    elif desired_cvr is not None:
        conv_scale = _solve_cvr_hazard_scale(cal_clk, base_conv1, desired_cvr)

    cal_conv1 = 1.0 - np.power(np.clip(1.0 - base_conv1, 1e-12, 1.0), conv_scale)
    achieved_ctr = float(np.mean(cal_clk))
    achieved_cvr = float(np.mean(cal_clk * cal_conv1))

    summary = {
        "calibrated": True,
        "probe_samples": n_probe,
        "base_ctr": base_ctr,
        "target_ctr": desired_ctr,
        "calibrated_ctr": achieved_ctr,
        "click_hazard_scale": click_scale,
        "base_cvr": base_cvr,
        "base_cvr_given_click": base_cvr_given_click,
        "target_cvr": desired_cvr,
        "target_cvr_given_click": condition.target_cvr_given_click,
        "calibrated_cvr": achieved_cvr,
        "conversion_hazard_scale": conv_scale,
    }
    return click_scale, conv_scale, summary


# ---------------------------------------------------------------------------
# Streaming Condition Adherence Collector (for Evaluation Section 7)
# ---------------------------------------------------------------------------


class ConditionAdherenceCollector:
    """Verify how closely generated decoded traffic adheres to a ``ConditionSpec``."""

    def __init__(self, condition: ConditionSpec):
        self.condition = condition
        self.total_rows = 0
        self.clicks = 0
        self.conversions = 0
        self.filter_hits: dict[str, int] = {f: 0 for f in condition.filters}
        self.exclude_violations: dict[str, int] = {f: 0 for f in condition.exclude}
        self.range_hits: dict[str, int] = {f: 0 for f in condition.range_filters}
        self.mix_counts: dict[str, Counter[str]] = {f: Counter() for f in condition.target_mix}
        self.volume_counts: dict[str, Counter[str]] = {f: Counter() for f in condition.volume_targets}
        self.in_window_rows = 0
        self.in_day_filter_rows = 0
        self.valid_ts_rows = 0
        self.hour_counts: Counter[int] = Counter()
        self.dow_counts: Counter[int] = Counter()
        self._allowed_dows: set[int] = set(condition.days_of_week) if condition.days_of_week else set()

        # Accept either raw human-readable or encoded string forms during check
        self._filter_accept: dict[str, set[str]] = {
            f: set(condition.filters.get(f, ())) | set(condition.encoded_filters.get(f, ()))
            for f in condition.filters
        }
        self._exclude_block: dict[str, set[str]] = {
            f: set(condition.exclude.get(f, ())) | set(condition.encoded_exclude.get(f, ()))
            for f in condition.exclude
        }
        self._mix_alias_to_raw: dict[str, dict[str, str]] = {}
        for f, buckets in condition.encoded_target_mix.items():
            amap: dict[str, str] = {}
            for raw_k, (_, enc_vals) in buckets.items():
                amap[raw_k] = raw_k
                for ev in enc_vals:
                    amap[ev] = raw_k
            self._mix_alias_to_raw[f] = amap
        self._vol_alias_to_raw: dict[str, dict[str, str]] = {}
        for f, buckets in condition.encoded_volume_targets.items():
            amap = {}
            for raw_k, (_, enc_vals) in buckets.items():
                amap[raw_k] = raw_k
                for ev in enc_vals:
                    amap[ev] = raw_k
            self._vol_alias_to_raw[f] = amap

    def update_row(self, row: Mapping[str, Any]) -> None:
        self.total_rows += 1
        is_click = int(float(row.get("is_click", row.get("label", 0)) or 0) >= 0.5)
        is_conv = int(float(row.get("is_conversion", row.get("label_keyaction", 0)) or 0) >= 0.5)
        self.clicks += is_click
        self.conversions += is_conv

        for f, allowed in self._filter_accept.items():
            val = row.get(f)
            if val is not None and _value_str(val) in allowed:
                self.filter_hits[f] += 1

        for f, blocked in self._exclude_block.items():
            val = row.get(f)
            if val is not None and _value_str(val) in blocked:
                self.exclude_violations[f] += 1

        for f, rule in self.condition.range_filters.items():
            if _matches_range_rule(row.get(f), rule):
                self.range_hits[f] += 1

        for f, amap in self._mix_alias_to_raw.items():
            val = row.get(f)
            if val is not None:
                vs = _value_str(val)
                self.mix_counts[f][amap.get(vs, vs)] += 1

        for f, amap in self._vol_alias_to_raw.items():
            val = row.get(f)
            if val is not None:
                vs = _value_str(val)
                self.volume_counts[f][amap.get(vs, vs)] += 1

        raw_ts = row.get("req_time", row.get("last_exposure_timestamp", row.get("logid")))
        ts = parse_event_timestamp(raw_ts, default=0) if raw_ts is not None else 0
        if ts > 0:
            self.valid_ts_rows += 1
            self.hour_counts[epoch_hour(ts)] += 1
            dow = epoch_day_of_week(ts)
            self.dow_counts[dow] += 1
            c = self.condition
            ok_start = c.window_start is None or ts >= c.window_start
            ok_end = c.window_end is None or ts <= c.window_end
            if ok_start and ok_end:
                self.in_window_rows += 1
            if not self._allowed_dows or dow in self._allowed_dows:
                self.in_day_filter_rows += 1

    def finalize(self) -> dict[str, Any]:
        n = max(1, self.total_rows)
        c = self.condition

        filter_report = {
            f: {
                "hits": self.filter_hits[f],
                "total": self.total_rows,
                "hit_rate": self.filter_hits[f] / float(n),
                "target_values": list(c.filters[f]),
            }
            for f in c.filters
        }
        exclude_report = {
            f: {
                "violations": self.exclude_violations[f],
                "total": self.total_rows,
                "violation_rate": self.exclude_violations[f] / float(n),
                "excluded_values": list(c.exclude[f]),
            }
            for f in c.exclude
        }
        range_report = {
            f: {
                "hits": self.range_hits[f],
                "total": self.total_rows,
                "hit_rate": self.range_hits[f] / float(n),
                "interval": _format_range_rule(c.range_filters[f]),
                "rule": dict(c.range_filters[f]),
            }
            for f in c.range_filters
        }

        mix_report: dict[str, Any] = {}
        for f, target_dist in c.target_mix.items():
            actual_counts = self.mix_counts[f]
            buckets: dict[str, Any] = {}
            diffs: list[float] = []
            for label, t_prob in target_dist.items():
                a_prob = actual_counts.get(label, 0) / float(n)
                diff = abs(a_prob - t_prob)
                diffs.append(diff)
                buckets[label] = {
                    "target": t_prob,
                    "actual": a_prob,
                    "abs_error": diff,
                    "count": actual_counts.get(label, 0),
                }
            mix_report[f] = {
                "mae": float(np.mean(diffs)) if diffs else 0.0,
                "max_abs_error": float(max(diffs)) if diffs else 0.0,
                "buckets": buckets,
            }

        vol_report: dict[str, Any] = {}
        for f, target_counts in c.volume_targets.items():
            actual_counts = self.volume_counts[f]
            buckets = {}
            for label, t_cnt in target_counts.items():
                a_cnt = actual_counts.get(label, 0)
                buckets[label] = {
                    "target_count": int(t_cnt),
                    "actual_count": int(a_cnt),
                    "delta": int(a_cnt - t_cnt),
                }
            vol_report[f] = buckets

        time_report: dict[str, Any] = {}
        if c.window_start is not None or c.window_end is not None or c.days_of_week or c.day_type is not None:
            if c.window_start is not None or c.window_end is not None:
                time_report["window_start"] = (
                    format_event_timestamp(c.window_start) if c.window_start is not None else None
                )
                time_report["window_end"] = (
                    format_event_timestamp(c.window_end) if c.window_end is not None else None
                )
                time_report["in_window_rows"] = self.in_window_rows
                time_report["valid_ts_rows"] = self.valid_ts_rows
                time_report["in_window_rate"] = (
                    self.in_window_rows / float(max(1, self.valid_ts_rows))
                )
            if c.days_of_week or c.day_type is not None:
                time_report["day_type"] = c.day_type
                time_report["days_of_week"] = [_DOW_SHORT_NAMES[d] for d in c.days_of_week]
                time_report["in_day_filter_rows"] = self.in_day_filter_rows
                time_report["in_day_filter_rate"] = (
                    self.in_day_filter_rows / float(max(1, self.valid_ts_rows))
                )
            time_report["temporal_granularity"] = c.temporal_granularity
            if self.valid_ts_rows > 0:
                wknd = self.dow_counts.get(5, 0) + self.dow_counts.get(6, 0)
                time_report["weekend_ratio"] = wknd / float(self.valid_ts_rows)
                time_report["weekday_ratio"] = 1.0 - time_report["weekend_ratio"]
                time_report["dow_counts"] = {
                    _DOW_SHORT_NAMES[d]: int(self.dow_counts.get(d, 0))
                    for d in range(7)
                    if self.dow_counts.get(d, 0) > 0
                }

        actual_ctr = self.clicks / float(n)
        actual_cvr = self.conversions / float(n)
        actual_cvr_given_click = self.conversions / float(max(1, self.clicks))
        behavior_report: dict[str, Any] = {
            "actual_ctr": actual_ctr,
            "actual_cvr": actual_cvr,
            "actual_cvr_given_click": actual_cvr_given_click,
        }
        if c.target_ctr is not None:
            behavior_report["target_ctr"] = c.target_ctr
            behavior_report["ctr_abs_error"] = abs(actual_ctr - c.target_ctr)
        if c.target_cvr is not None:
            behavior_report["target_cvr"] = c.target_cvr
            behavior_report["cvr_abs_error"] = abs(actual_cvr - c.target_cvr)
        if c.target_cvr_given_click is not None:
            behavior_report["target_cvr_given_click"] = c.target_cvr_given_click
            behavior_report["cvr_given_click_abs_error"] = abs(
                actual_cvr_given_click - c.target_cvr_given_click
            )

        all_hard_conditions_met = (
            all(r["hit_rate"] >= 1.0 - 1e-9 for r in filter_report.values())
            and all(r["violations"] == 0 for r in exclude_report.values())
            and all(r["hit_rate"] >= 1.0 - 1e-9 for r in range_report.values())
            and (time_report.get("in_window_rate", 1.0) >= 1.0 - 1e-9)
            and (time_report.get("in_day_filter_rate", 1.0) >= 1.0 - 1e-9)
        )

        return {
            "enabled": True,
            "evaluated_rows": self.total_rows,
            "all_hard_conditions_met": all_hard_conditions_met,
            "filters": filter_report,
            "exclude": exclude_report,
            "range_filters": range_report,
            "target_mix": mix_report,
            "volume_targets": vol_report,
            "time_window": time_report,
            "behavior_targets": behavior_report,
        }
