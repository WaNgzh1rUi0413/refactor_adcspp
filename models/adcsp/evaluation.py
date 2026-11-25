"""Generation-quality evaluation for AdCSPP (design document section 11).

Two levels are implemented here because they are directly verifiable on the
artifacts the generators already emit:

* Constraint level (section 11.4): hard business rules that must all hold on a
  generated event stream.  Every counter is expected to be 0.
* Distribution level (section 11.2): per-user activity, CTR/CVR and slot share
  summaries, optionally compared against a real reference.

Event-level (11.1) and trajectory-level (11.3) metrics need paired
ground-truth event times and are intentionally left for a later pass rather
than faked here.  Inputs are plain dicts/lists so no TensorFlow dependency is
required.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

EXPOSURE_TYPES = {"EXPOSURE"}
CLICK_TYPES = {"CLICK"}
CONVERSION_TYPES = {"CONVERSION"}


def _event_field(event: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in event and event[name] is not None:
            return event[name]
    return default


def evaluate_constraints(events: Iterable[Mapping[str, Any]]) -> dict:
    """Check the section 11.4 hard constraints on a generated event stream.

    ``events`` is an iterable of event dicts carrying at least ``event_type``,
    ``timestamp`` and ``impression_id`` (clicks/conversions additionally carry
    ``click_id``).  Returns per-rule violation counts; ``all_passed`` is True
    only when every counter is 0.
    """
    exposures: dict[str, int] = {}
    exposure_count: dict[str, int] = defaultdict(int)
    clicks: dict[str, int] = {}

    counters = {
        "clicks_without_exposure": 0,
        "clicks_before_exposure": 0,
        "conversions_without_click": 0,
        "conversions_before_click": 0,
        "duplicate_exposures": 0,
        "total_events": 0,
    }

    for event in events:
        counters["total_events"] += 1
        event_type = str(_event_field(event, "event_type", default="")).upper()
        impression_id = str(_event_field(event, "impression_id", default=""))
        timestamp = _event_field(event, "timestamp", "event_timestamp", default=None)
        timestamp = int(timestamp) if timestamp is not None else None

        if event_type in EXPOSURE_TYPES:
            if impression_id in exposures:
                counters["duplicate_exposures"] += 1
            exposures[impression_id] = timestamp if timestamp is not None else 0
            exposure_count[impression_id] += 1
        elif event_type in CLICK_TYPES:
            if impression_id not in exposures:
                counters["clicks_without_exposure"] += 1
            elif timestamp is not None and timestamp < exposures[impression_id]:
                counters["clicks_before_exposure"] += 1
            clicks[impression_id] = timestamp if timestamp is not None else 0
        elif event_type in CONVERSION_TYPES:
            if impression_id not in clicks:
                counters["conversions_without_click"] += 1
            elif timestamp is not None and timestamp < clicks[impression_id]:
                counters["conversions_before_click"] += 1

    violation_keys = [key for key in counters if key not in ("total_events",)]
    counters["all_passed"] = all(counters[key] == 0 for key in violation_keys)
    return counters


def _summary(values: Sequence[float]) -> dict:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "mean": 0.0, "std": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "max": float(array.max()),
    }


def _row_field(row: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return default


def _traffic_stats(rows: Sequence[Mapping[str, Any]]) -> dict:
    per_user_exposure: dict[str, int] = defaultdict(int)
    per_user_click: dict[str, int] = defaultdict(int)
    per_user_conversion: dict[str, int] = defaultdict(int)
    slot_counts: dict[str, int] = defaultdict(int)
    total_clicks = 0
    total_conversions = 0
    for row in rows:
        user = str(_row_field(row, "auid", "user_id", default="unknown"))
        slot = str(_row_field(row, "slot_id", default="unknown"))
        is_click = int(float(_row_field(row, "is_click", default=0) or 0))
        is_conversion = int(float(_row_field(row, "is_conversion", default=0) or 0))
        per_user_exposure[user] += 1
        per_user_click[user] += is_click
        per_user_conversion[user] += is_conversion
        slot_counts[slot] += 1
        total_clicks += is_click
        total_conversions += is_conversion
    total_rows = len(rows)
    slot_share = {slot: count / total_rows for slot, count in slot_counts.items()} if total_rows else {}
    return {
        "rows": total_rows,
        "users": len(per_user_exposure),
        "ctr": (total_clicks / total_rows) if total_rows else 0.0,
        "cvr": (total_conversions / total_clicks) if total_clicks else 0.0,
        "exposures_per_user": _summary(list(per_user_exposure.values())),
        "clicks_per_user": _summary(list(per_user_click.values())),
        "conversions_per_user": _summary(list(per_user_conversion.values())),
        "slot_share": slot_share,
    }


def _population_stability_index(expected: Mapping[str, float], actual: Mapping[str, float]) -> float:
    """PSI over a shared categorical support (slot share here)."""
    keys = set(expected) | set(actual)
    psi = 0.0
    for key in keys:
        e = max(float(expected.get(key, 0.0)), 1e-6)
        a = max(float(actual.get(key, 0.0)), 1e-6)
        psi += (a - e) * np.log(a / e)
    return float(psi)


def evaluate_distributions(
    generated_rows: Sequence[Mapping[str, Any]],
    real_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict:
    """Section 11.2 distribution summaries for generated traffic.

    Each row is a flat exposure record carrying ``auid``/``user_id``,
    ``slot_id``, ``is_click`` and ``is_conversion``.  When ``real_rows`` is
    supplied, a ``comparison`` block reports CTR/CVR deltas and the slot-share
    population stability index so fidelity can be tracked over time.
    """
    generated = _traffic_stats(list(generated_rows))
    result = {"generated": generated}
    if real_rows is not None:
        real = _traffic_stats(list(real_rows))
        result["real"] = real
        result["comparison"] = {
            "ctr_abs_delta": abs(generated["ctr"] - real["ctr"]),
            "cvr_abs_delta": abs(generated["cvr"] - real["cvr"]),
            "exposures_per_user_mean_abs_delta": abs(
                generated["exposures_per_user"]["mean"] - real["exposures_per_user"]["mean"]
            ),
            "slot_share_psi": _population_stability_index(real["slot_share"], generated["slot_share"]),
        }
    return result


class StreamingConstraintEvaluator:
    """Incrementally verify hard constraints across user streams or worker shards."""

    _VIOLATION_KEYS = (
        "clicks_without_exposure",
        "clicks_before_exposure",
        "conversions_without_click",
        "conversions_before_click",
        "duplicate_exposures",
    )

    def __init__(self):
        self.counters: dict[str, int] = {key: 0 for key in self._VIOLATION_KEYS}
        self.counters["total_events"] = 0

    def update_user_events(self, events: Iterable[Mapping[str, Any]]) -> None:
        report = evaluate_constraints(events)
        self.merge_report(report)

    def merge_report(self, report: Mapping[str, Any]) -> None:
        for key in (*self._VIOLATION_KEYS, "total_events"):
            self.counters[key] += int(report.get(key, 0))

    def finalize(self) -> dict:
        result = dict(self.counters)
        result["all_passed"] = all(result[key] == 0 for key in self._VIOLATION_KEYS)
        return result


class StreamingDistributionEvaluator:
    """Incrementally accumulate traffic distribution stats without retaining raw rows."""

    def __init__(self):
        self.per_user_exposure: dict[str, int] = defaultdict(int)
        self.per_user_click: dict[str, int] = defaultdict(int)
        self.per_user_conversion: dict[str, int] = defaultdict(int)
        self.slot_counts: dict[str, int] = defaultdict(int)
        self.total_rows = 0
        self.total_clicks = 0
        self.total_conversions = 0

    def update_row(self, row: Mapping[str, Any]) -> None:
        user = str(_row_field(row, "auid", "user_id", default="unknown"))
        slot = str(_row_field(row, "slot_id", default="unknown"))
        is_click = int(float(_row_field(row, "is_click", default=0) or 0))
        is_conversion = int(float(_row_field(row, "is_conversion", default=0) or 0))
        self.per_user_exposure[user] += 1
        self.per_user_click[user] += is_click
        self.per_user_conversion[user] += is_conversion
        self.slot_counts[slot] += 1
        self.total_rows += 1
        self.total_clicks += is_click
        self.total_conversions += is_conversion

    def to_state_dict(self) -> dict:
        return {
            "exposures": list(self.per_user_exposure.values()),
            "clicks": list(self.per_user_click.values()),
            "conversions": list(self.per_user_conversion.values()),
            "slot_counts": dict(self.slot_counts),
            "total_rows": self.total_rows,
            "total_clicks": self.total_clicks,
            "total_conversions": self.total_conversions,
        }

    @classmethod
    def finalize_merged(cls, state_dicts: Sequence[Mapping[str, Any]]) -> dict:
        exposures: list[int] = []
        clicks: list[int] = []
        conversions: list[int] = []
        slot_counts: dict[str, int] = defaultdict(int)
        total_rows = 0
        total_clicks = 0
        total_conversions = 0
        for state in state_dicts:
            exposures.extend(state.get("exposures", ()))
            clicks.extend(state.get("clicks", ()))
            conversions.extend(state.get("conversions", ()))
            for slot, count in (state.get("slot_counts", {}) or {}).items():
                slot_counts[str(slot)] += int(count)
            total_rows += int(state.get("total_rows", 0))
            total_clicks += int(state.get("total_clicks", 0))
            total_conversions += int(state.get("total_conversions", 0))
        slot_share = {slot: count / total_rows for slot, count in slot_counts.items()} if total_rows else {}
        return {
            "generated": {
                "rows": total_rows,
                "users": len(exposures),
                "ctr": (total_clicks / total_rows) if total_rows else 0.0,
                "cvr": (total_conversions / total_clicks) if total_clicks else 0.0,
                "exposures_per_user": _summary(exposures),
                "clicks_per_user": _summary(clicks),
                "conversions_per_user": _summary(conversions),
                "slot_share": slot_share,
            }
        }

    def finalize(self) -> dict:
        return self.finalize_merged([self.to_state_dict()])


from .fidelity import (  # noqa: E402, F401
    TrafficFidelityEvaluator,
    TrafficStatsCollector,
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
