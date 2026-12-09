"""Comprehensive 6-axis fidelity and logic evaluation for AdCSPP synthetic traffic.

Implements industry-standard tabular + sequential user-behavior evaluation
metrics (inspired by SDMetrics/SDV, SynthCity, DoppelGANger, and RecSys/Ads
simulation benchmarks) with pure NumPy/stdlib and bounded streaming memory so
million-row JSONL files can be evaluated without OOM:

1. Per-feature categorical marginal fidelity (JS divergence, TVD / TVComplement,
   PSI, category coverage, top-K overlap, missing-rate delta).
2. Per-feature numerical marginal fidelity (KS statistic / KSComplement, exact
   1D Wasserstein distance & normalized Wasserstein, quantile-binned JS & PSI,
   moments/quantiles, range coverage).
3. Per-feature sequence fidelity (sequence length JS/KS/Wasserstein/moments,
   unigram token JS/TVD/PSI/coverage, adjacent bigram Markov transition JS/TVD,
   per-sequence unique-ratio diversity, and timestamp-sequence recency age).
4. Cross-feature joint & conditional behavioral alignment (numeric correlation
   matrix similarity, key categorical-pair joint JS/TVD, overall & per-slice
   conditional CTR/CVR weighted MAE and correlation).
5. User trajectory & temporal dynamics fidelity (exposures/clicks/conversions
   per user, hour-of-day diurnal JS/TVD/PSI, inter-exposure gap KS/JS/W1, and
   Markov transition matrices over behavior states and slot forms).
6. User traffic logic, causality, and integrity audits (conversion-without-click,
   timestamp validity/monotonicity, future history leakage, reverse-chronological
   history ordering, cross-step state propagation, static feature stability,
   paired sequence length alignment, schema uniformity, and NaN/Inf checks).
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .runtime_utils import parse_event_timestamp

# Control, identifier, and label columns excluded from marginal feature tables.
DEFAULT_CONTROL_FIELDS = frozenset({
    "auid",
    "user_id",
    "logid",
    "impression_id",
    "req_time",
    "event_timestamp",
    "timestamp",
    "is_click",
    "is_conversion",
    "label",
    "label_keyaction",
    "exposure_count",
    "click_count",
    "conversion_count",
    "last_exposure_slot",
    "last_exposure_timestamp",
    "last_click_slot",
    "last_click_timestamp",
    "last_conversion_timestamp",
    "__seq_sources__",
})

DEFAULT_CATEGORICAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("slot_form", "media_type_new"),
    ("slot_form", "is_video"),
    ("app_class1", "game_type"),
    ("indu_name", "slot_form"),
    ("app_class1", "media_type_new"),
)

DEFAULT_BEHAVIOR_SLICES: tuple[str, ...] = (
    "slot_form",
    "media_type_new",
    "indu_name",
    "app_class1",
    "is_video",
)

_MISSING_TOKENS = frozenset({"", "missing", "none", "null", "nan", "unknown"})


# ---------------------------------------------------------------------------
# Pure-NumPy statistical distance primitives
# ---------------------------------------------------------------------------


def _normalize_counts(counts: Mapping[Any, int | float]) -> dict[Any, float]:
    total = float(sum(v for v in counts.values() if v > 0))
    if total <= 0.0:
        return {}
    return {k: float(v) / total for k, v in counts.items() if v > 0}


def jensen_shannon_divergence(
    real_counts: Mapping[Any, int | float],
    gen_counts: Mapping[Any, int | float],
) -> float:
    """Base-2 Jensen-Shannon divergence bounded in [0, 1] (0 = identical)."""
    p = _normalize_counts(real_counts)
    q = _normalize_counts(gen_counts)
    if not p and not q:
        return 0.0
    if not p or not q:
        return 1.0
    keys = set(p) | set(q)
    js = 0.0
    for k in keys:
        pk = p.get(k, 0.0)
        qk = q.get(k, 0.0)
        mk = 0.5 * (pk + qk)
        if pk > 0.0:
            js += 0.5 * pk * math.log2(pk / mk)
        if qk > 0.0:
            js += 0.5 * qk * math.log2(qk / mk)
    return float(min(1.0, max(0.0, js)))


def total_variation_distance(
    real_counts: Mapping[Any, int | float],
    gen_counts: Mapping[Any, int | float],
) -> float:
    """Total variation distance 0.5 * sum(|p - q|) in [0, 1]."""
    p = _normalize_counts(real_counts)
    q = _normalize_counts(gen_counts)
    if not p and not q:
        return 0.0
    if not p or not q:
        return 1.0
    keys = set(p) | set(q)
    tvd = 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)
    return float(min(1.0, max(0.0, tvd)))


def population_stability_index(
    real_counts: Mapping[Any, int | float],
    gen_counts: Mapping[Any, int | float],
    eps: float = 1e-6,
) -> float:
    """Population Stability Index sum((q - p) * ln(q / p)) >= 0."""
    p = _normalize_counts(real_counts)
    q = _normalize_counts(gen_counts)
    if not p and not q:
        return 0.0
    keys = set(p) | set(q)
    psi = 0.0
    for k in keys:
        pk = max(p.get(k, 0.0), eps)
        qk = max(q.get(k, 0.0), eps)
        psi += (qk - pk) * math.log(qk / pk)
    return float(max(0.0, psi))


def ks_statistic_1d(real_values: Sequence[float], gen_values: Sequence[float]) -> float:
    """Exact two-sample Kolmogorov-Smirnov statistic in [0, 1]."""
    x = np.asarray(real_values, dtype=np.float64)
    y = np.asarray(gen_values, dtype=np.float64)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size == 0 and y.size == 0:
        return 0.0
    if x.size == 0 or y.size == 0:
        return 1.0
    x.sort()
    y.sort()
    combined = np.concatenate([x, y])
    cdf_x = np.searchsorted(x, combined, side="right") / float(x.size)
    cdf_y = np.searchsorted(y, combined, side="right") / float(y.size)
    return float(np.max(np.abs(cdf_x - cdf_y)))


def wasserstein_1d(real_values: Sequence[float], gen_values: Sequence[float]) -> float:
    """Exact 1D Wasserstein-1 (Earth Mover's) distance between two empirical samples."""
    x = np.asarray(real_values, dtype=np.float64)
    y = np.asarray(gen_values, dtype=np.float64)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return 0.0
    x.sort()
    y.sort()
    all_values = np.concatenate([x, y])
    all_values.sort(kind="mergesort")
    deltas = np.diff(all_values)
    if deltas.size == 0:
        return 0.0
    cdf_x = np.searchsorted(x, all_values[:-1], side="right") / float(x.size)
    cdf_y = np.searchsorted(y, all_values[:-1], side="right") / float(y.size)
    return float(np.sum(np.abs(cdf_x - cdf_y) * deltas))


def quantile_binned_divergence(
    real_values: Sequence[float],
    gen_values: Sequence[float],
    num_bins: int = 20,
) -> dict[str, float]:
    """Compute quantile-binned JS divergence, TVD, and PSI for continuous samples."""
    x = np.asarray(real_values, dtype=np.float64)
    y = np.asarray(gen_values, dtype=np.float64)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size == 0 and y.size == 0:
        return {"js_divergence": 0.0, "tvd": 0.0, "psi": 0.0}
    if x.size == 0 or y.size == 0:
        return {"js_divergence": 1.0, "tvd": 1.0, "psi": 0.0}

    quantiles = np.linspace(0.0, 1.0, max(2, int(num_bins)) + 1)
    edges = np.unique(np.quantile(x, quantiles))
    if edges.size < 2:
        # Constant real feature: compare exact equality vs off-value.
        const_val = float(x[0])
        r_counts = {"eq": int(x.size)}
        g_eq = int(np.sum(np.isclose(y, const_val, atol=1e-9)))
        g_counts = {"eq": g_eq, "neq": int(y.size - g_eq)}
        return {
            "js_divergence": jensen_shannon_divergence(r_counts, g_counts),
            "tvd": total_variation_distance(r_counts, g_counts),
            "psi": population_stability_index(r_counts, g_counts),
        }

    # Extend outer edges slightly past edges[-1] so all in-range real values
    # [edges[0], edges[-1]] stay strictly inside the interior quantile bins,
    # while strictly out-of-range generated values land in dedicated overflow bins.
    inner_edges = edges[1:-1]
    span = float(edges[-1] - edges[0])
    upper_edge = float(edges[-1]) + max(1e-12, abs(span) * 1e-12)
    bins = np.concatenate(([-np.inf], [edges[0]], inner_edges, [upper_edge], [np.inf]))
    r_hist, _ = np.histogram(x, bins=bins)
    g_hist, _ = np.histogram(y, bins=bins)
    r_counts = {i: int(c) for i, c in enumerate(r_hist) if c > 0}
    g_counts = {i: int(c) for i, c in enumerate(g_hist) if c > 0}
    return {
        "js_divergence": jensen_shannon_divergence(r_counts, g_counts),
        "tvd": total_variation_distance(r_counts, g_counts),
        "psi": population_stability_index(r_counts, g_counts),
    }


def transition_matrix_metrics(
    real_transitions: Mapping[tuple[str, str], int],
    gen_transitions: Mapping[tuple[str, str], int],
) -> dict[str, float]:
    """Compare empirical Markov transition matrices P(next | prev) and joint pairs."""
    if not real_transitions and not gen_transitions:
        return {
            "pair_js_divergence": 0.0,
            "pair_tvd": 0.0,
            "conditional_mae": 0.0,
            "conditional_frobenius": 0.0,
            "real_transitions": 0,
            "gen_transitions": 0,
        }
    pair_js = jensen_shannon_divergence(real_transitions, gen_transitions)
    pair_tvd = total_variation_distance(real_transitions, gen_transitions)

    real_by_src: dict[str, Counter] = defaultdict(Counter)
    gen_by_src: dict[str, Counter] = defaultdict(Counter)
    states: set[str] = set()
    for (src, dst), cnt in real_transitions.items():
        real_by_src[src][dst] += int(cnt)
        states.add(src)
        states.add(dst)
    for (src, dst), cnt in gen_transitions.items():
        gen_by_src[src][dst] += int(cnt)
        states.add(src)
        states.add(dst)

    # Row-normalized conditional transition probabilities P(dst | src).
    all_srcs = sorted(set(real_by_src) | set(gen_by_src))
    abs_diffs: list[float] = []
    sq_sum = 0.0
    for src in all_srcs:
        r_row = _normalize_counts(real_by_src.get(src, {}))
        g_row = _normalize_counts(gen_by_src.get(src, {}))
        dsts = set(r_row) | set(g_row)
        for dst in dsts:
            diff = abs(r_row.get(dst, 0.0) - g_row.get(dst, 0.0))
            abs_diffs.append(diff)
            sq_sum += diff * diff

    return {
        "pair_js_divergence": pair_js,
        "pair_tvd": pair_tvd,
        "conditional_mae": float(np.mean(abs_diffs)) if abs_diffs else 0.0,
        "conditional_frobenius": float(math.sqrt(sq_sum)),
        "real_transitions": int(sum(real_transitions.values())),
        "gen_transitions": int(sum(gen_transitions.values())),
    }


def _numeric_summary(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0, "zero_rate": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "zero_rate": float(np.mean(arr == 0.0)),
    }


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return True
    if isinstance(value, str) and value.strip().lower() in _MISSING_TOKENS:
        return True
    return False


def _to_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    return None


def _extract_row_timestamp(row: Mapping[str, Any]) -> tuple[int, bool]:
    """Extract event epoch seconds from req_time / last_exposure_timestamp / logid."""
    if "req_time" in row and row["req_time"] is not None:
        raw = row["req_time"]
        ts = parse_event_timestamp(raw, default=0)
        return ts, ts > 0
    for key in ("last_exposure_timestamp", "event_timestamp", "timestamp", "logid"):
        if key in row and row[key] is not None:
            ts = parse_event_timestamp(row[key], default=0)
            if ts > 0:
                return ts, True
    return 0, False


def _extract_epoch_hour(ts: int) -> int | None:
    if ts <= 0:
        return None
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).hour
    except (OverflowError, OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Streaming Collector (bounded memory for 1M+ rows)
# ---------------------------------------------------------------------------


class _NumericReservoir:
    """Algorithm-R reservoir sampler for bounded-memory exact-ish KS/Wasserstein."""

    def __init__(self, capacity: int, rng: np.random.Generator):
        self.capacity = max(1, int(capacity))
        self.rng = rng
        self.values: list[float] = []
        self.seen = 0
        self.missing = 0
        self.non_finite = 0

    def add(self, value: Any) -> None:
        if value is None or isinstance(value, bool):
            self.missing += 1
            return
        if isinstance(value, (int, float, np.integer, np.floating)):
            f = float(value)
            if not math.isfinite(f):
                self.non_finite += 1
                self.missing += 1
                return
        else:
            try:
                f = float(value)
                if not math.isfinite(f):
                    self.non_finite += 1
                    self.missing += 1
                    return
            except (TypeError, ValueError):
                self.missing += 1
                return

        self.seen += 1
        if len(self.values) < self.capacity:
            self.values.append(f)
        else:
            slot = int(self.rng.integers(0, self.seen))
            if slot < self.capacity:
                self.values[slot] = f


class _RowMatrixReservoir:
    """Reservoir of aligned numeric row dicts for correlation matrix estimation."""

    def __init__(self, capacity: int, rng: np.random.Generator):
        self.capacity = max(1, int(capacity))
        self.rng = rng
        self.rows: list[dict[str, float]] = []
        self.seen = 0

    def add(self, numeric_row: dict[str, float]) -> None:
        if not numeric_row:
            return
        self.seen += 1
        if len(self.rows) < self.capacity:
            self.rows.append(numeric_row)
        else:
            slot = int(self.rng.integers(0, self.seen))
            if slot < self.capacity:
                self.rows[slot] = numeric_row


class _SequenceCollector:
    """Streaming stats for one sequence feature (length, tokens, bigrams, diversity, age)."""

    def __init__(self, name: str, reservoir_size: int, rng: np.random.Generator):
        self.name = name
        self.is_ts_seq = "_ts_seq" in name or name.endswith("_ts")
        self.length_counts: Counter[int] = Counter()
        self.token_counts: Counter[str] = Counter()
        self.bigram_counts: Counter[tuple[str, str]] = Counter()
        self.unique_ratios = _NumericReservoir(reservoir_size, rng)
        self.age_seconds = _NumericReservoir(reservoir_size, rng) if self.is_ts_seq else None
        self.total_rows = 0
        self.empty_rows = 0

    def add(self, seq: Any, row_timestamp: int = 0) -> None:
        self.total_rows += 1
        if not isinstance(seq, (list, tuple)):
            self.length_counts[0] += 1
            self.empty_rows += 1
            return
        length = len(seq)
        self.length_counts[length] += 1
        if length == 0:
            self.empty_rows += 1
            return

        str_tokens = [str(item) for item in seq]
        self.token_counts.update(str_tokens)
        self.unique_ratios.add(len(set(str_tokens)) / float(length))
        for prev_tok, next_tok in zip(str_tokens, str_tokens[1:]):
            self.bigram_counts[(prev_tok, next_tok)] += 1

        if self.age_seconds is not None and row_timestamp > 0:
            for item in seq:
                if isinstance(item, int) and item < 1_000_000_000:
                    continue
                try:
                    iv = int(item)
                except (TypeError, ValueError):
                    continue
                if iv >= 1_000_000_000:
                    self.age_seconds.add(float(row_timestamp - iv))


class TrafficStatsCollector:
    """Streaming single-pass collector for real OR generated traffic rows."""

    def __init__(
        self,
        *,
        categorical_fields: Sequence[str] | None = None,
        numerical_fields: Sequence[str] | None = None,
        sequence_fields: Sequence[str] | None = None,
        static_numeric_fields: Sequence[str] | None = None,
        categorical_pairs: Sequence[tuple[str, str]] = DEFAULT_CATEGORICAL_PAIRS,
        behavior_slices: Sequence[str] = DEFAULT_BEHAVIOR_SLICES,
        click_window_seconds: int = 30,
        reservoir_size: int = 50_000,
        corr_reservoir_size: int = 20_000,
        sort_user_trajectories: bool = False,
        seed: int = 42,
    ):
        self.explicit_categorical = set(categorical_fields) if categorical_fields is not None else None
        self.explicit_numerical = set(numerical_fields) if numerical_fields is not None else None
        self.explicit_sequence = set(sequence_fields) if sequence_fields is not None else None
        self.static_numeric_fields = list(static_numeric_fields or ())
        self.categorical_pairs = list(categorical_pairs)
        self.behavior_slices = list(behavior_slices)
        self.click_window_seconds = int(click_window_seconds)
        self.reservoir_size = int(reservoir_size)
        self.sort_user_trajectories = bool(sort_user_trajectories)
        self.rng = np.random.default_rng(int(seed))
        self._user_events: dict[str, list[tuple[int, bool, str, str | None, str | None]]] = defaultdict(list)
        self._trajectories_finalized = False

        # Auto-discovered or configured feature types
        self.feature_types: dict[str, str] = {}
        if self.explicit_sequence:
            for f in self.explicit_sequence:
                self.feature_types[f] = "sequence"
        if self.explicit_numerical:
            for f in self.explicit_numerical:
                self.feature_types.setdefault(f, "numerical")
        if self.explicit_categorical:
            for f in self.explicit_categorical:
                self.feature_types.setdefault(f, "categorical")

        # Per-feature collectors
        self.cat_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.cat_missing: dict[str, int] = defaultdict(int)
        self.num_reservoirs: dict[str, _NumericReservoir] = {}
        self.seq_collectors: dict[str, _SequenceCollector] = {}
        self.corr_reservoir = _RowMatrixReservoir(corr_reservoir_size, self.rng)

        # Cross-feature pairs & conditional behavior slices
        self.pair_counts: dict[tuple[str, str], Counter[tuple[str, str]]] = defaultdict(Counter)
        self.slice_stats: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
        self.hour_counts: Counter[int] = Counter()
        self.hour_behavior: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])

        # Global & per-user trajectory accumulators
        self.total_rows = 0
        self.total_clicks = 0
        self.total_conversions = 0
        self.per_user_exposure: dict[str, int] = defaultdict(int)
        self.per_user_click: dict[str, int] = defaultdict(int)
        self.per_user_conversion: dict[str, int] = defaultdict(int)
        self.per_user_last: dict[str, dict[str, Any]] = {}
        self.inter_exposure_gaps = _NumericReservoir(reservoir_size, self.rng)
        self.behavior_transitions: Counter[tuple[str, str]] = Counter()
        self.slot_form_transitions: Counter[tuple[str, str]] = Counter()
        self.slot_id_transitions: Counter[tuple[str, str]] = Counter()

        # Logic, causality & integrity counters
        self.key_schemas: set[tuple[str, ...]] = set()
        self._last_key_set: frozenset[str] | None = None
        self.seen_logids: set[str] = set()
        self.track_unique_logids = True
        self.logic = {
            "total_rows": 0,
            "conversion_without_click": 0,
            "invalid_label_values": 0,
            "invalid_req_time": 0,
            "non_monotonic_user_time": 0,
            "future_clk_ts_leakage": 0,
            "future_conv_ts_leakage": 0,
            "clk_ts_order_violations": 0,
            "conv_ts_order_violations": 0,
            "exposure_count_mismatch": 0,
            "slot_last_exposure_mismatch": 0,
            "timestamp_last_exposure_mismatch": 0,
            "click_propagation_checked": 0,
            "click_propagation_mismatch": 0,
            "static_feature_drift": 0,
            "clk_seq_length_mismatch": 0,
            "conv_seq_length_mismatch": 0,
            "duplicate_logids": 0,
            "nan_or_inf_values": 0,
            "internal_hint_leaked": 0,
        }

    def _infer_type(self, name: str, value: Any) -> str | None:
        if name in DEFAULT_CONTROL_FIELDS:
            return None
        existing = self.feature_types.get(name)
        if existing is not None:
            return existing
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            ftype = "sequence"
        elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            ftype = "numerical"
        else:
            ftype = "categorical"
        self.feature_types[name] = ftype
        return ftype

    @staticmethod
    def _behavior_state(is_click: int, is_conversion: int) -> str:
        if is_click and is_conversion:
            return "CLICK_AND_CONV"
        if is_click:
            return "CLICK_ONLY"
        return "NO_CLICK"

    def update_row(self, row: Mapping[str, Any]) -> None:
        self.total_rows += 1
        self.logic["total_rows"] += 1

        if "__seq_sources__" in row:
            self.logic["internal_hint_leaked"] += 1

        # Schema tracking (cap distinct schema set at 16 to stay O(1) memory;
        # skip sorting when row keys match the previous row's exact key set).
        if len(self.key_schemas) < 16:
            row_keys = row.keys()
            if self._last_key_set is None or row_keys != self._last_key_set:
                self._last_key_set = frozenset(row_keys)
                self.key_schemas.add(tuple(sorted(self._last_key_set)))

        # Unique logid tracking (guard memory above 1.5M rows)
        if "logid" in row and row["logid"] is not None:
            if self.track_unique_logids:
                lid = str(row["logid"])
                if lid in self.seen_logids:
                    self.logic["duplicate_logids"] += 1
                elif len(self.seen_logids) < 1_500_000:
                    self.seen_logids.add(lid)
                else:
                    self.track_unique_logids = False

        # Labels & hard funnel constraint
        raw_clk = row.get("is_click", row.get("label", 0))
        raw_conv = row.get("is_conversion", row.get("label_keyaction", 0))
        try:
            clk_f = float(raw_clk if raw_clk is not None else 0)
            conv_f = float(raw_conv if raw_conv is not None else 0)
        except (TypeError, ValueError):
            clk_f, conv_f = 0.0, 0.0
            self.logic["invalid_label_values"] += 1
        if clk_f not in (0.0, 1.0) or conv_f not in (0.0, 1.0):
            self.logic["invalid_label_values"] += 1
        is_click = int(clk_f >= 0.5)
        is_conversion = int(conv_f >= 0.5)
        if is_conversion and not is_click:
            self.logic["conversion_without_click"] += 1
        self.total_clicks += is_click
        self.total_conversions += is_conversion

        # Timestamp & hour-of-day
        row_ts, ts_valid = _extract_row_timestamp(row)
        if "req_time" in row and not ts_valid:
            self.logic["invalid_req_time"] += 1
        hour = _extract_epoch_hour(row_ts) if ts_valid else None
        if hour is not None:
            self.hour_counts[hour] += 1
            hb = self.hour_behavior[hour]
            hb[0] += 1
            hb[1] += is_click
            hb[2] += is_conversion

        # Exposure-level consistency checks
        if "last_exposure_slot" in row and "slot_id" in row:
            if row["last_exposure_slot"] is not None and str(row["last_exposure_slot"]) != str(row["slot_id"]):
                self.logic["slot_last_exposure_mismatch"] += 1
        if "last_exposure_timestamp" in row and ts_valid:
            try:
                if int(row["last_exposure_timestamp"]) != int(row_ts):
                    self.logic["timestamp_last_exposure_mismatch"] += 1
            except (TypeError, ValueError):
                self.logic["timestamp_last_exposure_mismatch"] += 1

        # Per-feature stats
        numeric_row_for_corr: dict[str, float] = {}
        for key, value in row.items():
            if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                self.logic["nan_or_inf_values"] += 1
            ftype = self._infer_type(key, value)
            if ftype is None:
                continue
            if ftype == "categorical":
                if _is_missing_value(value):
                    self.cat_missing[key] += 1
                    token = "missing"
                else:
                    token = str(value)
                self.cat_counts[key][token] += 1
            elif ftype == "numerical":
                res = self.num_reservoirs.get(key)
                if res is None:
                    res = _NumericReservoir(self.reservoir_size, self.rng)
                    self.num_reservoirs[key] = res
                res.add(value)
                fval = _to_float_or_none(value)
                if fval is not None:
                    numeric_row_for_corr[key] = fval
            elif ftype == "sequence":
                sc = self.seq_collectors.get(key)
                if sc is None:
                    sc = _SequenceCollector(key, self.reservoir_size, self.rng)
                    self.seq_collectors[key] = sc
                sc.add(value, row_timestamp=row_ts if ts_valid else 0)

        if numeric_row_for_corr:
            self.corr_reservoir.add(numeric_row_for_corr)

        # Categorical pair joints
        for col_a, col_b in self.categorical_pairs:
            if col_a in row and col_b in row:
                va = "missing" if _is_missing_value(row[col_a]) else str(row[col_a])
                vb = "missing" if _is_missing_value(row[col_b]) else str(row[col_b])
                self.pair_counts[(col_a, col_b)][(va, vb)] += 1

        # Conditional CTR/CVR slices
        for col in self.behavior_slices:
            if col in row:
                val = "missing" if _is_missing_value(row[col]) else str(row[col])
                bucket = self.slice_stats[col][val]
                bucket[0] += 1
                bucket[1] += is_click
                bucket[2] += is_conversion

        # Sequence causal & pairing logic checks
        clk_slot_seq = row.get("auid_hwdsp_clk_slotid_seq_time_365d")
        clk_ts_seq = row.get("auid_hwdsp_clk_ts_seq_time_365d")
        if isinstance(clk_slot_seq, list) and isinstance(clk_ts_seq, list):
            if len(clk_slot_seq) != len(clk_ts_seq):
                self.logic["clk_seq_length_mismatch"] += 1
        if isinstance(clk_ts_seq, list):
            parsed_ts = self._parse_epoch_seq(clk_ts_seq)
            if ts_valid and any(t > row_ts for t in parsed_ts):
                self.logic["future_clk_ts_leakage"] += 1
            if len(parsed_ts) >= 2 and any(parsed_ts[i] < parsed_ts[i + 1] for i in range(len(parsed_ts) - 1)):
                self.logic["clk_ts_order_violations"] += 1

        conv_seqs = [
            row.get(k)
            for k in (
                "auid_hwdsp_conv_slotid_seq_time_365d",
                "auid_hwdsp_conv_ts_seq_time_365d",
                "auid_hwdsp_conv_evttyp_seq_time_365d",
                "auid_hwdsp_conv_ocpx_trgt_seq_time_365d",
            )
            if isinstance(row.get(k), list)
        ]
        if len(conv_seqs) >= 2 and len({len(s) for s in conv_seqs}) > 1:
            self.logic["conv_seq_length_mismatch"] += 1
        conv_ts_seq = row.get("auid_hwdsp_conv_ts_seq_time_365d")
        if isinstance(conv_ts_seq, list):
            parsed_conv_ts = self._parse_epoch_seq(conv_ts_seq)
            if ts_valid and any(t > row_ts for t in parsed_conv_ts):
                self.logic["future_conv_ts_leakage"] += 1
            if len(parsed_conv_ts) >= 2 and any(
                parsed_conv_ts[i] < parsed_conv_ts[i + 1] for i in range(len(parsed_conv_ts) - 1)
            ):
                self.logic["conv_ts_order_violations"] += 1

        # Per-user trajectory & cross-step state checks
        user = str(row.get("auid", row.get("user_id", "unknown")))
        self.per_user_exposure[user] += 1
        self.per_user_click[user] += is_click
        self.per_user_conversion[user] += is_conversion
        step_num = self.per_user_exposure[user]

        if "exposure_count" in row and row["exposure_count"] is not None:
            try:
                if int(row["exposure_count"]) != step_num:
                    self.logic["exposure_count_mismatch"] += 1
            except (TypeError, ValueError):
                self.logic["exposure_count_mismatch"] += 1

        slot_id = str(row.get("slot_id", "unknown"))
        slot_form = "missing" if _is_missing_value(row.get("slot_form")) else str(row.get("slot_form"))
        bstate = self._behavior_state(is_click, is_conversion)
        static_snapshot = {
            f: _to_float_or_none(row.get(f))
            for f in self.static_numeric_fields
            if f in row
        }

        if self.sort_user_trajectories:
            self._user_events[user].append((
                row_ts,
                ts_valid,
                bstate,
                slot_form if "slot_form" in row else None,
                slot_id if "slot_id" in row else None,
            ))
        else:
            prev = self.per_user_last.get(user)
            if prev is not None:
                self.behavior_transitions[(prev["bstate"], bstate)] += 1
                if "slot_form" in row and prev.get("slot_form") is not None:
                    self.slot_form_transitions[(prev["slot_form"], slot_form)] += 1
                if "slot_id" in row and prev.get("slot_id") is not None:
                    self.slot_id_transitions[(prev["slot_id"], slot_id)] += 1
                if ts_valid and prev["ts_valid"]:
                    gap = row_ts - prev["ts"]
                    if gap < 0:
                        self.logic["non_monotonic_user_time"] += 1
                    else:
                        self.inter_exposure_gaps.add(float(gap))
                    # Verify click propagation when gap exceeds click window.
                    # Under concurrent overlapping exposures, an earlier click can
                    # also resolve between prev and curr, so click_count may increase
                    # by delta >= 1 and prev["slot_id"] must appear within the newest
                    # delta click slots.
                    if prev["is_click"] == 1 and gap > self.click_window_seconds and "click_count" in row:
                        self.logic["click_propagation_checked"] += 1
                        cur_cnt = int(row.get("click_count", 0) or 0)
                        prev_cnt = int(prev.get("click_count", 0) or 0)
                        delta_clicks = cur_cnt - prev_cnt
                        ok_cnt = delta_clicks >= 1
                        ok_seq = (
                            not isinstance(clk_slot_seq, list)
                            or (
                                len(clk_slot_seq) > 0
                                and prev["slot_id"] in (str(x) for x in clk_slot_seq[:max(1, delta_clicks)])
                            )
                        )
                        if not (ok_cnt and ok_seq):
                            self.logic["click_propagation_mismatch"] += 1
                # Static feature consistency across steps of the same user
                if static_snapshot and prev["static_snapshot"]:
                    for fname, cur_val in static_snapshot.items():
                        prev_val = prev["static_snapshot"].get(fname)
                        if cur_val is not None and prev_val is not None and abs(cur_val - prev_val) > 1e-5:
                            self.logic["static_feature_drift"] += 1
                            break

            self.per_user_last[user] = {
                "ts": row_ts,
                "ts_valid": ts_valid,
                "is_click": is_click,
                "click_count": row.get("click_count", 0),
                "slot_id": slot_id,
                "slot_form": slot_form,
                "bstate": bstate,
                "static_snapshot": static_snapshot,
            }

    def finalize_trajectories(self) -> None:
        """Sort buffered per-user events chronologically (for shuffled real TFRecord streams)."""
        if not self.sort_user_trajectories or self._trajectories_finalized:
            return
        self._trajectories_finalized = True
        for events in self._user_events.values():
            if len(events) < 2:
                continue
            events.sort(key=lambda item: item[0])
            for prev, curr in zip(events, events[1:]):
                self.behavior_transitions[(prev[2], curr[2])] += 1
                if prev[3] is not None and curr[3] is not None:
                    self.slot_form_transitions[(prev[3], curr[3])] += 1
                if prev[4] is not None and curr[4] is not None:
                    self.slot_id_transitions[(prev[4], curr[4])] += 1
                if prev[1] and curr[1]:
                    self.inter_exposure_gaps.add(float(max(0, curr[0] - prev[0])))
        self._user_events.clear()

    @staticmethod
    def _parse_epoch_seq(seq: Sequence[Any]) -> list[int]:
        parsed: list[int] = []
        for item in seq:
            if isinstance(item, int) and item < 1_000_000_000:
                continue
            try:
                iv = int(item)
            except (TypeError, ValueError):
                continue
            if iv >= 1_000_000_000:
                parsed.append(iv)
        return parsed

    def update_rows(self, rows: Iterable[Mapping[str, Any]]) -> None:
        for row in rows:
            self.update_row(row)


# ---------------------------------------------------------------------------
# Comprehensive 6-Axis Comparison Engine
# ---------------------------------------------------------------------------


class TrafficFidelityEvaluator:
    """Compare generated traffic against real (test) traffic across all 6 axes."""

    def __init__(
        self,
        *,
        categorical_fields: Sequence[str] | None = None,
        numerical_fields: Sequence[str] | None = None,
        sequence_fields: Sequence[str] | None = None,
        static_numeric_fields: Sequence[str] | None = None,
        categorical_pairs: Sequence[tuple[str, str]] = DEFAULT_CATEGORICAL_PAIRS,
        behavior_slices: Sequence[str] = DEFAULT_BEHAVIOR_SLICES,
        click_window_seconds: int = 30,
        num_bins: int = 20,
        reservoir_size: int = 50_000,
        corr_reservoir_size: int = 20_000,
        seed: int = 42,
        condition_spec=None,
    ):
        self.num_bins = int(num_bins)
        kwargs = dict(
            categorical_fields=categorical_fields,
            numerical_fields=numerical_fields,
            sequence_fields=sequence_fields,
            static_numeric_fields=static_numeric_fields,
            categorical_pairs=categorical_pairs,
            behavior_slices=behavior_slices,
            click_window_seconds=click_window_seconds,
            reservoir_size=reservoir_size,
            corr_reservoir_size=corr_reservoir_size,
            seed=seed,
        )
        self.real = TrafficStatsCollector(**kwargs, sort_user_trajectories=True)
        self.gen = TrafficStatsCollector(**kwargs, sort_user_trajectories=False)
        self._condition_collector = None
        if condition_spec is not None and getattr(condition_spec, "enabled", False):
            from models.adcsp.conditional import ConditionAdherenceCollector
            self._condition_collector = ConditionAdherenceCollector(condition_spec)

    def update_real_row(self, row: Mapping[str, Any]) -> None:
        self.real.update_row(row)

    def update_generated_row(self, row: Mapping[str, Any]) -> None:
        self.gen.update_row(row)
        if self._condition_collector is not None:
            self._condition_collector.update_row(row)

    def update_real_rows(self, rows: Iterable[Mapping[str, Any]]) -> None:
        self.real.update_rows(rows)

    def update_generated_rows(self, rows: Iterable[Mapping[str, Any]]) -> None:
        self.gen.update_rows(rows)

    def _compare_categorical_feature(self, name: str) -> dict[str, Any]:
        r_counts = self.real.cat_counts.get(name, Counter())
        g_counts = self.gen.cat_counts.get(name, Counter())
        js = jensen_shannon_divergence(r_counts, g_counts)
        tvd = total_variation_distance(r_counts, g_counts)
        psi = population_stability_index(r_counts, g_counts)

        r_keys = set(r_counts)
        g_keys = set(g_counts)
        coverage = (len(r_keys & g_keys) / len(r_keys)) if r_keys else 1.0
        g_total = max(1, sum(g_counts.values()))
        oov_mass = sum(cnt for k, cnt in g_counts.items() if k not in r_keys) / float(g_total) if r_keys else 0.0

        top_k = 20
        r_top = {k for k, _ in r_counts.most_common(top_k)}
        g_top = {k for k, _ in g_counts.most_common(top_k)}
        top_k_overlap = (len(r_top & g_top) / len(r_top)) if r_top else 1.0

        r_miss = self.real.cat_missing.get(name, 0) / float(max(1, self.real.total_rows))
        g_miss = self.gen.cat_missing.get(name, 0) / float(max(1, self.gen.total_rows))

        return {
            "feature_type": "categorical",
            "js_divergence": js,
            "js_similarity": 1.0 - js,
            "tvd": tvd,
            "tv_complement": 1.0 - tvd,
            "psi": psi,
            "category_coverage": float(coverage),
            "top20_overlap": float(top_k_overlap),
            "oov_mass_rate": float(oov_mass),
            "cardinality_real": len(r_keys),
            "cardinality_gen": len(g_keys),
            "missing_rate_real": float(r_miss),
            "missing_rate_gen": float(g_miss),
            "missing_rate_abs_delta": float(abs(g_miss - r_miss)),
        }

    def _compare_numerical_feature(self, name: str) -> dict[str, Any]:
        r_res = self.real.num_reservoirs.get(name)
        g_res = self.gen.num_reservoirs.get(name)
        r_vals = r_res.values if r_res is not None else []
        g_vals = g_res.values if g_res is not None else []

        ks = ks_statistic_1d(r_vals, g_vals)
        w1 = wasserstein_1d(r_vals, g_vals)
        binned = quantile_binned_divergence(r_vals, g_vals, num_bins=self.num_bins)
        r_sum = _numeric_summary(r_vals)
        g_sum = _numeric_summary(g_vals)

        scale = max(r_sum["std"], abs(r_sum["p90"] - r_sum["p50"]), 1e-8)
        norm_w1 = w1 / scale

        # SDMetrics RangeCoverage: fraction of real [min, max] covered by generated [min, max].
        if r_sum["count"] > 0 and g_sum["count"] > 0:
            r_span = r_sum["max"] - r_sum["min"]
            if r_span <= 0.0:
                range_cov = 1.0 if abs(g_sum["min"] - r_sum["min"]) <= 1e-9 else 0.0
            else:
                low_excess = max(0.0, g_sum["min"] - r_sum["min"]) / r_span
                high_excess = max(0.0, r_sum["max"] - g_sum["max"]) / r_span
                range_cov = float(max(0.0, 1.0 - low_excess - high_excess))
        else:
            range_cov = 0.0

        r_miss = (r_res.missing if r_res else self.real.total_rows) / float(max(1, self.real.total_rows))
        g_miss = (g_res.missing if g_res else self.gen.total_rows) / float(max(1, self.gen.total_rows))

        return {
            "feature_type": "numerical",
            "js_divergence": binned["js_divergence"],
            "js_similarity": 1.0 - binned["js_divergence"],
            "tvd": binned["tvd"],
            "psi": binned["psi"],
            "ks_statistic": ks,
            "ks_complement": 1.0 - ks,
            "wasserstein": w1,
            "normalized_wasserstein": float(norm_w1),
            "range_coverage": range_cov,
            "mean_real": r_sum["mean"],
            "mean_gen": g_sum["mean"],
            "mean_abs_delta": float(abs(g_sum["mean"] - r_sum["mean"])),
            "std_real": r_sum["std"],
            "std_gen": g_sum["std"],
            "p50_real": r_sum["p50"],
            "p50_gen": g_sum["p50"],
            "p90_real": r_sum["p90"],
            "p90_gen": g_sum["p90"],
            "zero_rate_real": r_sum["zero_rate"],
            "zero_rate_gen": g_sum["zero_rate"],
            "missing_rate_real": float(r_miss),
            "missing_rate_gen": float(g_miss),
        }

    def _compare_sequence_feature(self, name: str) -> dict[str, Any]:
        r_seq = self.real.seq_collectors.get(name)
        g_seq = self.gen.seq_collectors.get(name)
        r_lens_cnt = r_seq.length_counts if r_seq else Counter()
        g_lens_cnt = g_seq.length_counts if g_seq else Counter()

        # Expand length counts to arrays for exact KS / Wasserstein / moments
        r_len_arr = np.repeat(list(r_lens_cnt.keys()), list(r_lens_cnt.values())) if r_lens_cnt else np.array([], dtype=np.float64)
        g_len_arr = np.repeat(list(g_lens_cnt.keys()), list(g_lens_cnt.values())) if g_lens_cnt else np.array([], dtype=np.float64)
        len_js = jensen_shannon_divergence(r_lens_cnt, g_lens_cnt)
        len_tvd = total_variation_distance(r_lens_cnt, g_lens_cnt)
        len_ks = ks_statistic_1d(r_len_arr, g_len_arr)
        len_w1 = wasserstein_1d(r_len_arr, g_len_arr)
        r_len_sum = _numeric_summary(r_len_arr)
        g_len_sum = _numeric_summary(g_len_arr)

        # Unigram token distribution
        r_tok = r_seq.token_counts if r_seq else Counter()
        g_tok = g_seq.token_counts if g_seq else Counter()
        tok_js = jensen_shannon_divergence(r_tok, g_tok)
        tok_tvd = total_variation_distance(r_tok, g_tok)
        tok_psi = population_stability_index(r_tok, g_tok)
        r_vocab = set(r_tok)
        g_vocab = set(g_tok)
        tok_cov = (len(r_vocab & g_vocab) / len(r_vocab)) if r_vocab else 1.0
        r_top = {k for k, _ in r_tok.most_common(20)}
        g_top = {k for k, _ in g_tok.most_common(20)}
        top20_overlap = (len(r_top & g_top) / len(r_top)) if r_top else 1.0

        # Adjacent bigram Markov structure
        r_bi = r_seq.bigram_counts if r_seq else Counter()
        g_bi = g_seq.bigram_counts if g_seq else Counter()
        bi_js = jensen_shannon_divergence(r_bi, g_bi)
        bi_tvd = total_variation_distance(r_bi, g_bi)

        # Intra-sequence diversity (unique token ratio)
        r_ur = _numeric_summary(r_seq.unique_ratios.values if r_seq else [])
        g_ur = _numeric_summary(g_seq.unique_ratios.values if g_seq else [])

        result: dict[str, Any] = {
            "feature_type": "sequence",
            # Length metrics
            "length_js_divergence": len_js,
            "length_tvd": len_tvd,
            "length_ks_statistic": len_ks,
            "length_wasserstein": len_w1,
            "length_mean_real": r_len_sum["mean"],
            "length_mean_gen": g_len_sum["mean"],
            "length_p50_real": r_len_sum["p50"],
            "length_p50_gen": g_len_sum["p50"],
            "length_p90_real": r_len_sum["p90"],
            "length_p90_gen": g_len_sum["p90"],
            "empty_rate_real": (r_seq.empty_rows / float(max(1, r_seq.total_rows))) if r_seq else 0.0,
            "empty_rate_gen": (g_seq.empty_rows / float(max(1, g_seq.total_rows))) if g_seq else 0.0,
            # Element distribution metrics
            "token_js_divergence": tok_js,
            "token_tvd": tok_tvd,
            "token_psi": tok_psi,
            "token_coverage": float(tok_cov),
            "top20_token_overlap": float(top20_overlap),
            "vocab_size_real": len(r_vocab),
            "vocab_size_gen": len(g_vocab),
            # Local transition & diversity
            "bigram_js_divergence": bi_js,
            "bigram_tvd": bi_tvd,
            "unique_ratio_mean_real": r_ur["mean"],
            "unique_ratio_mean_gen": g_ur["mean"],
            "unique_ratio_abs_delta": float(abs(g_ur["mean"] - r_ur["mean"])),
        }

        # For timestamp sequences, also report recency / age distribution (req_time - hist_ts).
        if (r_seq and r_seq.age_seconds is not None) or (g_seq and g_seq.age_seconds is not None):
            r_ages = r_seq.age_seconds.values if (r_seq and r_seq.age_seconds) else []
            g_ages = g_seq.age_seconds.values if (g_seq and g_seq.age_seconds) else []
            if r_ages and g_ages:
                age_binned = quantile_binned_divergence(r_ages, g_ages, num_bins=self.num_bins)
                result["age_ks_statistic"] = ks_statistic_1d(r_ages, g_ages)
                result["age_js_divergence"] = age_binned["js_divergence"]
                result["age_wasserstein_seconds"] = wasserstein_1d(r_ages, g_ages)
                result["age_p50_real_seconds"] = _numeric_summary(r_ages)["p50"]
                result["age_p50_gen_seconds"] = _numeric_summary(g_ages)["p50"]

        return result

    def _evaluate_numeric_correlation(self, numeric_names: Sequence[str]) -> dict[str, Any]:
        cols = sorted(numeric_names)
        if len(cols) < 2 or len(self.real.corr_reservoir.rows) < 5 or len(self.gen.corr_reservoir.rows) < 5:
            return {"num_features": len(cols), "correlation_similarity": None, "correlation_mae": None, "correlation_frobenius": None}

        def _corr_matrix(row_dicts: list[dict[str, float]]) -> np.ndarray:
            mat = np.full((len(row_dicts), len(cols)), np.nan, dtype=np.float64)
            for i, rd in enumerate(row_dicts):
                for j, c in enumerate(cols):
                    v = rd.get(c)
                    if v is not None:
                        mat[i, j] = v
            # Column-mean impute missing cells to compute stable Pearson correlation
            col_means = np.nanmean(mat, axis=0)
            col_means = np.where(np.isfinite(col_means), col_means, 0.0)
            inds = np.where(~np.isfinite(mat))
            mat[inds] = np.take(col_means, inds[1])
            std = np.std(mat, axis=0)
            valid = std > 1e-12
            corr = np.eye(len(cols), dtype=np.float64)
            if np.sum(valid) >= 2:
                sub = mat[:, valid]
                sub = (sub - np.mean(sub, axis=0)) / np.std(sub, axis=0)
                sub_corr = np.clip((sub.T @ sub) / float(sub.shape[0]), -1.0, 1.0)
                idx = np.where(valid)[0]
                corr[np.ix_(idx, idx)] = sub_corr
            return corr

        r_corr = _corr_matrix(self.real.corr_reservoir.rows)
        g_corr = _corr_matrix(self.gen.corr_reservoir.rows)
        triu = np.triu_indices(len(cols), k=1)
        diffs = np.abs(r_corr[triu] - g_corr[triu])
        mae = float(np.mean(diffs)) if diffs.size else 0.0
        # SDMetrics CorrelationSimilarity = 1 - 0.5 * mean(|R_real - R_gen|) in [0, 1]
        similarity = float(max(0.0, 1.0 - 0.5 * mae))
        frob = float(np.linalg.norm(r_corr - g_corr, ord="fro") / max(1, len(cols)))
        return {
            "num_features": len(cols),
            "correlation_similarity": similarity,
            "correlation_mae": mae,
            "correlation_frobenius": frob,
        }

    def _evaluate_conditional_behavior(self) -> dict[str, Any]:
        r_rows = max(1, self.real.total_rows)
        g_rows = max(1, self.gen.total_rows)
        r_ctr = self.real.total_clicks / float(r_rows)
        g_ctr = self.gen.total_clicks / float(g_rows)
        r_cvr = self.real.total_conversions / float(r_rows)
        g_cvr = self.gen.total_conversions / float(g_rows)
        r_ctcvr = self.real.total_conversions / float(max(1, self.real.total_clicks))
        g_ctcvr = self.gen.total_conversions / float(max(1, self.gen.total_clicks))

        slices_report: dict[str, Any] = {}
        for col in sorted(set(self.real.slice_stats) | set(self.gen.slice_stats)):
            r_map = self.real.slice_stats.get(col, {})
            g_map = self.gen.slice_stats.get(col, {})
            shared = [k for k in (set(r_map) & set(g_map)) if r_map[k][0] >= 5 and g_map[k][0] >= 5]
            if not shared:
                shared = sorted(set(r_map) & set(g_map))
            if not shared:
                continue
            weights = np.array([r_map[k][0] for k in shared], dtype=np.float64)
            r_ctrs = np.array([r_map[k][1] / max(1, r_map[k][0]) for k in shared], dtype=np.float64)
            g_ctrs = np.array([g_map[k][1] / max(1, g_map[k][0]) for k in shared], dtype=np.float64)
            r_cvrs = np.array([r_map[k][2] / max(1, r_map[k][0]) for k in shared], dtype=np.float64)
            g_cvrs = np.array([g_map[k][2] / max(1, g_map[k][0]) for k in shared], dtype=np.float64)

            w_sum = float(np.sum(weights))
            ctr_wmae = float(np.sum(weights * np.abs(g_ctrs - r_ctrs)) / w_sum) if w_sum > 0 else 0.0
            cvr_wmae = float(np.sum(weights * np.abs(g_cvrs - r_cvrs)) / w_sum) if w_sum > 0 else 0.0
            ctr_corr = None
            if len(shared) >= 3 and np.std(r_ctrs) > 1e-12 and np.std(g_ctrs) > 1e-12:
                ctr_corr = float(np.corrcoef(r_ctrs, g_ctrs)[0, 1])
            slices_report[col] = {
                "evaluated_slices": len(shared),
                "ctr_weighted_mae": ctr_wmae,
                "cvr_weighted_mae": cvr_wmae,
                "ctr_pearson_corr": ctr_corr,
            }

        return {
            "overall": {
                "rows_real": self.real.total_rows,
                "rows_gen": self.gen.total_rows,
                "ctr_real": r_ctr,
                "ctr_gen": g_ctr,
                "ctr_abs_delta": abs(g_ctr - r_ctr),
                "ctr_rel_error": abs(g_ctr - r_ctr) / max(r_ctr, 1e-8),
                "cvr_real": r_cvr,
                "cvr_gen": g_cvr,
                "cvr_abs_delta": abs(g_cvr - r_cvr),
                "ctcvr_real": r_ctcvr,
                "ctcvr_gen": g_ctcvr,
                "ctcvr_abs_delta": abs(g_ctcvr - r_ctcvr),
            },
            "conditional_slices": slices_report,
        }

    def _evaluate_trajectory_and_temporal(self) -> dict[str, Any]:
        r_exp = list(self.real.per_user_exposure.values())
        g_exp = list(self.gen.per_user_exposure.values())
        r_exp_cnt = Counter(r_exp)
        g_exp_cnt = Counter(g_exp)
        r_exp_sum = _numeric_summary(r_exp)
        g_exp_sum = _numeric_summary(g_exp)

        r_clk_u = list(self.real.per_user_click.values())
        g_clk_u = list(self.gen.per_user_click.values())
        r_conv_u = list(self.real.per_user_conversion.values())
        g_conv_u = list(self.gen.per_user_conversion.values())

        # Inter-exposure gaps
        r_gaps = self.real.inter_exposure_gaps.values
        g_gaps = self.gen.inter_exposure_gaps.values
        gap_report: dict[str, Any] = {
            "real_gap_count": self.real.inter_exposure_gaps.seen,
            "gen_gap_count": self.gen.inter_exposure_gaps.seen,
            "real_p50_seconds": _numeric_summary(r_gaps)["p50"],
            "gen_p50_seconds": _numeric_summary(g_gaps)["p50"],
            "real_p90_seconds": _numeric_summary(r_gaps)["p90"],
            "gen_p90_seconds": _numeric_summary(g_gaps)["p90"],
        }
        if r_gaps and g_gaps:
            gap_binned = quantile_binned_divergence(r_gaps, g_gaps, num_bins=self.num_bins)
            gap_report.update({
                "ks_statistic": ks_statistic_1d(r_gaps, g_gaps),
                "wasserstein_seconds": wasserstein_1d(r_gaps, g_gaps),
                "js_divergence": gap_binned["js_divergence"],
                "psi": gap_binned["psi"],
            })

        return {
            "user_activity": {
                "users_real": len(r_exp),
                "users_gen": len(g_exp),
                "exposures_per_user_js": jensen_shannon_divergence(r_exp_cnt, g_exp_cnt),
                "exposures_per_user_ks": ks_statistic_1d(r_exp, g_exp),
                "exposures_per_user_wasserstein": wasserstein_1d(r_exp, g_exp),
                "exposures_per_user_mean_real": r_exp_sum["mean"],
                "exposures_per_user_mean_gen": g_exp_sum["mean"],
                "exposures_per_user_p90_real": r_exp_sum["p90"],
                "exposures_per_user_p90_gen": g_exp_sum["p90"],
                "clicks_per_user_js": jensen_shannon_divergence(Counter(r_clk_u), Counter(g_clk_u)),
                "conversions_per_user_js": jensen_shannon_divergence(Counter(r_conv_u), Counter(g_conv_u)),
            },
            "hour_of_day": {
                "js_divergence": jensen_shannon_divergence(self.real.hour_counts, self.gen.hour_counts),
                "tvd": total_variation_distance(self.real.hour_counts, self.gen.hour_counts),
                "psi": population_stability_index(self.real.hour_counts, self.gen.hour_counts),
            },
            "inter_exposure_gap": gap_report,
            "transitions": {
                "behavior_state": transition_matrix_metrics(
                    self.real.behavior_transitions, self.gen.behavior_transitions
                ),
                "slot_form": transition_matrix_metrics(
                    self.real.slot_form_transitions, self.gen.slot_form_transitions
                ),
                "slot_id": transition_matrix_metrics(
                    self.real.slot_id_transitions, self.gen.slot_id_transitions
                ),
            },
        }

    @staticmethod
    def _finalize_logic(collector: TrafficStatsCollector) -> dict[str, Any]:
        counts = dict(collector.logic)
        total = max(1, counts["total_rows"])
        distinct_schemas = len(collector.key_schemas)
        counts["distinct_key_schemas"] = distinct_schemas
        counts["schema_inconsistency"] = max(0, distinct_schemas - 1)

        hard_violation_keys = (
            "conversion_without_click",
            "invalid_label_values",
            "invalid_req_time",
            "non_monotonic_user_time",
            "exposure_count_mismatch",
            "slot_last_exposure_mismatch",
            "timestamp_last_exposure_mismatch",
            "click_propagation_mismatch",
            "static_feature_drift",
            "clk_seq_length_mismatch",
            "conv_seq_length_mismatch",
            "nan_or_inf_values",
            "internal_hint_leaked",
            "schema_inconsistency",
        )
        all_hard_passed = all(counts.get(k, 0) == 0 for k in hard_violation_keys)
        soft_leakage_keys = (
            "future_clk_ts_leakage",
            "future_conv_ts_leakage",
            "clk_ts_order_violations",
            "conv_ts_order_violations",
            "duplicate_logids",
        )
        total_hard_violations = sum(counts.get(k, 0) for k in hard_violation_keys)
        return {
            "counts": counts,
            "rates": {
                "future_clk_ts_leakage_rate": counts["future_clk_ts_leakage"] / float(total),
                "future_conv_ts_leakage_rate": counts["future_conv_ts_leakage"] / float(total),
                "clk_ts_order_violation_rate": counts["clk_ts_order_violations"] / float(total),
                "conversion_without_click_rate": counts["conversion_without_click"] / float(total),
                "hard_violation_row_rate": min(1.0, total_hard_violations / float(total)),
            },
            "all_hard_logic_passed": all_hard_passed,
            "all_strict_logic_passed": all_hard_passed and all(counts.get(k, 0) == 0 for k in soft_leakage_keys),
        }

    def finalize(self) -> dict[str, Any]:
        self.real.finalize_trajectories()
        self.gen.finalize_trajectories()
        all_features = sorted(set(self.real.feature_types) | set(self.gen.feature_types))
        cat_names: list[str] = []
        num_names: list[str] = []
        seq_names: list[str] = []
        for name in all_features:
            ftype = self.real.feature_types.get(name) or self.gen.feature_types.get(name)
            if ftype == "categorical":
                cat_names.append(name)
            elif ftype == "numerical":
                num_names.append(name)
            elif ftype == "sequence":
                seq_names.append(name)

        categorical_report = {name: self._compare_categorical_feature(name) for name in cat_names}
        numerical_report = {name: self._compare_numerical_feature(name) for name in num_names}
        sequence_report = {name: self._compare_sequence_feature(name) for name in seq_names}

        pair_report = {}
        for pair in sorted(set(self.real.pair_counts) | set(self.gen.pair_counts)):
            r_p = self.real.pair_counts.get(pair, Counter())
            g_p = self.gen.pair_counts.get(pair, Counter())
            pair_report[f"{pair[0]}__x__{pair[1]}"] = {
                "js_divergence": jensen_shannon_divergence(r_p, g_p),
                "tvd": total_variation_distance(r_p, g_p),
                "psi": population_stability_index(r_p, g_p),
            }

        corr_report = self._evaluate_numeric_correlation(num_names)
        behavior_report = self._evaluate_conditional_behavior()
        trajectory_report = self._evaluate_trajectory_and_temporal()
        logic_gen = self._finalize_logic(self.gen)
        logic_real = self._finalize_logic(self.real)

        # Executive summary & worst-feature ranking
        cat_js = [m["js_divergence"] for m in categorical_report.values()]
        cat_tvd = [m["tvd"] for m in categorical_report.values()]
        num_ks = [m["ks_statistic"] for m in numerical_report.values()]
        num_js = [m["js_divergence"] for m in numerical_report.values()]
        num_nw1 = [m["normalized_wasserstein"] for m in numerical_report.values()]
        seq_len_js = [m["length_js_divergence"] for m in sequence_report.values()]
        # For continuous timestamp sequences, use temporal recency (age_js_divergence)
        # as the primary element-distribution divergence rather than exact Unix-second equality.
        seq_elem_js = [
            m["age_js_divergence"] if "age_js_divergence" in m else m["token_js_divergence"]
            for m in sequence_report.values()
        ]
        seq_bi_js = [
            m["bigram_js_divergence"]
            for m in sequence_report.values()
            if "age_js_divergence" not in m
        ]

        drift_ranking: list[dict[str, Any]] = []
        for name, m in categorical_report.items():
            drift_ranking.append({"feature": name, "type": "categorical", "primary_metric": "js_divergence", "value": m["js_divergence"]})
        for name, m in numerical_report.items():
            drift_ranking.append({"feature": name, "type": "numerical", "primary_metric": "ks_statistic", "value": m["ks_statistic"]})
        for name, m in sequence_report.items():
            if "age_js_divergence" in m:
                drift_ranking.append({"feature": name, "type": "sequence", "primary_metric": "age_js_divergence", "value": m["age_js_divergence"]})
            else:
                drift_ranking.append({"feature": name, "type": "sequence", "primary_metric": "token_js_divergence", "value": m["token_js_divergence"]})
        drift_ranking.sort(key=lambda item: float(item["value"]), reverse=True)

        # Composite 0..1 fidelity score (higher = closer to real test traffic)
        components: list[float] = []
        if cat_js:
            components.append(1.0 - float(np.mean(cat_js)))
        if num_ks:
            components.append(1.0 - float(np.mean(num_ks)))
        if seq_len_js:
            components.append(1.0 - float(np.mean(seq_len_js)))
        if seq_elem_js:
            components.append(1.0 - float(np.mean(seq_elem_js)))
        if corr_report["correlation_similarity"] is not None:
            components.append(float(corr_report["correlation_similarity"]))
        components.append(1.0 - float(trajectory_report["hour_of_day"]["js_divergence"]))
        overall_score = float(np.mean(components)) if components else 0.0

        summary = {
            "real_rows": self.real.total_rows,
            "generated_rows": self.gen.total_rows,
            "overall_fidelity_score": overall_score,
            "num_categorical_features": len(categorical_report),
            "num_numerical_features": len(numerical_report),
            "num_sequence_features": len(sequence_report),
            "categorical_mean_js": float(np.mean(cat_js)) if cat_js else 0.0,
            "categorical_median_js": float(np.median(cat_js)) if cat_js else 0.0,
            "categorical_mean_tvd": float(np.mean(cat_tvd)) if cat_tvd else 0.0,
            "numerical_mean_ks": float(np.mean(num_ks)) if num_ks else 0.0,
            "numerical_median_ks": float(np.median(num_ks)) if num_ks else 0.0,
            "numerical_mean_js": float(np.mean(num_js)) if num_js else 0.0,
            "numerical_mean_norm_wasserstein": float(np.mean(num_nw1)) if num_nw1 else 0.0,
            "sequence_mean_length_js": float(np.mean(seq_len_js)) if seq_len_js else 0.0,
            "sequence_mean_token_js": float(np.mean(seq_elem_js)) if seq_elem_js else 0.0,
            "sequence_mean_bigram_js": float(np.mean(seq_bi_js)) if seq_bi_js else 0.0,
            "numeric_correlation_similarity": corr_report["correlation_similarity"],
            "hour_of_day_js": trajectory_report["hour_of_day"]["js_divergence"],
            "ctr_real": behavior_report["overall"]["ctr_real"],
            "ctr_gen": behavior_report["overall"]["ctr_gen"],
            "ctr_abs_delta": behavior_report["overall"]["ctr_abs_delta"],
            "cvr_real": behavior_report["overall"]["cvr_real"],
            "cvr_gen": behavior_report["overall"]["cvr_gen"],
            "cvr_abs_delta": behavior_report["overall"]["cvr_abs_delta"],
            "all_hard_logic_passed": logic_gen["all_hard_logic_passed"],
            "top_drift_features": drift_ranking[:10],
        }

        report = {
            "summary": summary,
            "categorical_features": categorical_report,
            "numerical_features": numerical_report,
            "sequence_features": sequence_report,
            "cross_feature_and_behavior": {
                "numeric_correlation": corr_report,
                "categorical_pairs": pair_report,
                "behavior_alignment": behavior_report,
            },
            "trajectory_and_temporal": trajectory_report,
            "logic_checks": {
                "generated": logic_gen,
                "real_reference": logic_real,
            },
        }
        if self._condition_collector is not None:
            cond_report = self._condition_collector.finalize()
            report["condition_adherence"] = cond_report
            summary["all_hard_conditions_met"] = cond_report["all_hard_conditions_met"]
        return report


def evaluate_traffic_fidelity(
    generated_rows: Iterable[Mapping[str, Any]],
    real_rows: Iterable[Mapping[str, Any]],
    **kwargs,
) -> dict[str, Any]:
    """Convenience function to evaluate full 6-axis fidelity between two row iterables."""
    evaluator = TrafficFidelityEvaluator(**kwargs)
    evaluator.update_real_rows(real_rows)
    evaluator.update_generated_rows(generated_rows)
    return evaluator.finalize()


# ---------------------------------------------------------------------------
# Report Exporters (JSON + Flat Per-Feature CSV + Human-Readable Markdown)
# ---------------------------------------------------------------------------


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "-"
    if isinstance(val, bool):
        return "PASS" if val else "FAIL"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def save_evaluation_report(
    report: Mapping[str, Any],
    output_dir: str | Path,
    prefix: str = "evaluation",
) -> dict[str, str]:
    """Write structured JSON, per-feature CSV, and Markdown summary report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{prefix}_report.json"
    csv_path = out / f"{prefix}_features.csv"
    md_path = out / f"{prefix}_report.md"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Flat per-feature CSV table covering categorical, numerical, and sequence features
    csv_columns = [
        "feature_name",
        "feature_type",
        "js_divergence",
        "tvd",
        "psi",
        "ks_statistic",
        "wasserstein",
        "normalized_wasserstein",
        "coverage",
        "top20_overlap",
        "missing_rate_real",
        "missing_rate_gen",
        "mean_real",
        "mean_gen",
        "p50_real",
        "p50_gen",
        "length_js_divergence",
        "length_ks_statistic",
        "length_mean_real",
        "length_mean_gen",
        "bigram_js_divergence",
        "unique_ratio_mean_real",
        "unique_ratio_mean_gen",
        "age_js_divergence",
        "age_ks_statistic",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns)
        writer.writeheader()
        for name, m in sorted((report.get("categorical_features") or {}).items()):
            writer.writerow({
                "feature_name": name,
                "feature_type": "categorical",
                "js_divergence": m.get("js_divergence"),
                "tvd": m.get("tvd"),
                "psi": m.get("psi"),
                "coverage": m.get("category_coverage"),
                "top20_overlap": m.get("top20_overlap"),
                "missing_rate_real": m.get("missing_rate_real"),
                "missing_rate_gen": m.get("missing_rate_gen"),
            })
        for name, m in sorted((report.get("numerical_features") or {}).items()):
            writer.writerow({
                "feature_name": name,
                "feature_type": "numerical",
                "js_divergence": m.get("js_divergence"),
                "tvd": m.get("tvd"),
                "psi": m.get("psi"),
                "ks_statistic": m.get("ks_statistic"),
                "wasserstein": m.get("wasserstein"),
                "normalized_wasserstein": m.get("normalized_wasserstein"),
                "coverage": m.get("range_coverage"),
                "missing_rate_real": m.get("missing_rate_real"),
                "missing_rate_gen": m.get("missing_rate_gen"),
                "mean_real": m.get("mean_real"),
                "mean_gen": m.get("mean_gen"),
                "p50_real": m.get("p50_real"),
                "p50_gen": m.get("p50_gen"),
            })
        for name, m in sorted((report.get("sequence_features") or {}).items()):
            writer.writerow({
                "feature_name": name,
                "feature_type": "sequence",
                "js_divergence": m.get("age_js_divergence", m.get("token_js_divergence")),
                "tvd": m.get("token_tvd"),
                "psi": m.get("token_psi"),
                "coverage": m.get("token_coverage"),
                "top20_overlap": m.get("top20_token_overlap"),
                "length_js_divergence": m.get("length_js_divergence"),
                "length_ks_statistic": m.get("length_ks_statistic"),
                "length_mean_real": m.get("length_mean_real"),
                "length_mean_gen": m.get("length_mean_gen"),
                "bigram_js_divergence": m.get("bigram_js_divergence"),
                "unique_ratio_mean_real": m.get("unique_ratio_mean_real"),
                "unique_ratio_mean_gen": m.get("unique_ratio_mean_gen"),
                "age_js_divergence": m.get("age_js_divergence"),
                "age_ks_statistic": m.get("age_ks_statistic"),
            })

    # Markdown report
    s = report.get("summary", {})
    lines: list[str] = [
        "# AdCSPP 生成流量综合评估报告",
        "",
        "## 1. 总览指标 (Executive Summary)",
        "",
        "| 指标 | 数值 |",
        "| :--- | :--- |",
        f"| 真实(测试集)样本数 / 生成样本数 | {s.get('real_rows', 0)} / {s.get('generated_rows', 0)} |",
        f"| 综合保真度评分 (0~1, 越高越好) | {_fmt(s.get('overall_fidelity_score'))} |",
        f"| 离散特征平均 JS 散度 / TVD ({s.get('num_categorical_features', 0)} 个) | {_fmt(s.get('categorical_mean_js'))} / {_fmt(s.get('categorical_mean_tvd'))} |",
        f"| 数值特征平均 KS / 分箱 JS / 归一化 W1 ({s.get('num_numerical_features', 0)} 个) | {_fmt(s.get('numerical_mean_ks'))} / {_fmt(s.get('numerical_mean_js'))} / {_fmt(s.get('numerical_mean_norm_wasserstein'))} |",
        f"| 序列特征平均 长度 JS / 元素 JS / Bigram JS ({s.get('num_sequence_features', 0)} 个) | {_fmt(s.get('sequence_mean_length_js'))} / {_fmt(s.get('sequence_mean_token_js'))} / {_fmt(s.get('sequence_mean_bigram_js'))} |",
        f"| 数值特征相关性矩阵相似度 (0~1) | {_fmt(s.get('numeric_correlation_similarity'))} |",
        f"| 小时级分时分布 JS 散度 | {_fmt(s.get('hour_of_day_js'))} |",
        f"| CTR (真实 vs 生成 / 绝对差) | {_fmt(s.get('ctr_real'))} vs {_fmt(s.get('ctr_gen'))} (Δ={_fmt(s.get('ctr_abs_delta'))}) |",
        f"| CVR (真实 vs 生成 / 绝对差) | {_fmt(s.get('cvr_real'))} vs {_fmt(s.get('cvr_gen'))} (Δ={_fmt(s.get('cvr_abs_delta'))}) |",
        f"| 硬性业务逻辑检查 | {_fmt(s.get('all_hard_logic_passed'))} |",
        "",
    ]

    cat_map = report.get("categorical_features") or {}
    if cat_map:
        lines += [
            "## 2. 非序列离散特征指标 (Categorical Features)",
            "",
            "| 特征名 | JS 散度 | TVD | PSI | 类别覆盖率 | Top20 重合率 | 缺失率(真/生) | 基数(真/生) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
        for name, m in sorted(cat_map.items(), key=lambda kv: -float(kv[1]["js_divergence"])):
            lines.append(
                f"| `{name}` | {_fmt(m['js_divergence'])} | {_fmt(m['tvd'])} | {_fmt(m['psi'])} | "
                f"{_fmt(m['category_coverage'])} | {_fmt(m['top20_overlap'])} | "
                f"{_fmt(m['missing_rate_real'])}/{_fmt(m['missing_rate_gen'])} | "
                f"{m['cardinality_real']}/{m['cardinality_gen']} |"
            )
        lines.append("")

    num_map = report.get("numerical_features") or {}
    if num_map:
        lines += [
            "## 3. 非序列数值特征指标 (Numerical Features)",
            "",
            "| 特征名 | KS 统计量 | 分箱 JS | PSI | 归一化 W1 | 范围覆盖 | 均值(真/生) | P50(真/生) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
        for name, m in sorted(num_map.items(), key=lambda kv: -float(kv[1]["ks_statistic"])):
            lines.append(
                f"| `{name}` | {_fmt(m['ks_statistic'])} | {_fmt(m['js_divergence'])} | {_fmt(m['psi'])} | "
                f"{_fmt(m['normalized_wasserstein'])} | {_fmt(m['range_coverage'])} | "
                f"{_fmt(m['mean_real'], 3)}/{_fmt(m['mean_gen'], 3)} | "
                f"{_fmt(m['p50_real'], 3)}/{_fmt(m['p50_gen'], 3)} |"
            )
        lines.append("")

    seq_map = report.get("sequence_features") or {}
    if seq_map:
        lines += [
            "## 4. 序列特征指标 (Sequence Features)",
            "",
            "| 序列特征名 | 长度 JS | 长度 KS | 平均长度(真/生) | 元素/距今 JS | 元素 TVD | Bigram JS | 词表覆盖 | 唯一率(真/生) |",
            "| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
        for name, m in sorted(
            seq_map.items(),
            key=lambda kv: -float(kv[1].get("age_js_divergence", kv[1]["token_js_divergence"])),
        ):
            elem_js = m.get("age_js_divergence", m["token_js_divergence"])
            elem_label = f"{_fmt(elem_js)} (age)" if "age_js_divergence" in m else _fmt(elem_js)
            lines.append(
                f"| `{name}` | {_fmt(m['length_js_divergence'])} | {_fmt(m['length_ks_statistic'])} | "
                f"{_fmt(m['length_mean_real'], 2)}/{_fmt(m['length_mean_gen'], 2)} | "
                f"{elem_label} | {_fmt(m['token_tvd'])} | "
                f"{_fmt(m['bigram_js_divergence'])} | {_fmt(m['token_coverage'])} | "
                f"{_fmt(m['unique_ratio_mean_real'], 3)}/{_fmt(m['unique_ratio_mean_gen'], 3)} |"
            )
        lines.append("")

    # Section 5: Cross-feature & Conditional Behavior
    cross = report.get("cross_feature_and_behavior") or {}
    pairs = cross.get("categorical_pairs") or {}
    slices = (cross.get("behavior_alignment") or {}).get("conditional_slices") or {}
    lines += ["## 5. 联合相关性与条件行为一致性", ""]
    if pairs:
        lines += [
            "### 离散特征对联合分布",
            "| 特征对 | 联合 JS 散度 | 联合 TVD | PSI |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for pname, pm in sorted(pairs.items()):
            lines.append(f"| `{pname}` | {_fmt(pm['js_divergence'])} | {_fmt(pm['tvd'])} | {_fmt(pm['psi'])} |")
        lines.append("")
    if slices:
        lines += [
            "### 分维度条件 CTR / CVR 对齐度",
            "| 分桶维度 | 评估分桶数 | CTR 加权 MAE | CVR 加权 MAE | CTR 相关系数 |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for sname, sm in sorted(slices.items()):
            lines.append(
                f"| `{sname}` | {sm['evaluated_slices']} | {_fmt(sm['ctr_weighted_mae'])} | "
                f"{_fmt(sm['cvr_weighted_mae'])} | {_fmt(sm['ctr_pearson_corr'])} |"
            )
        lines.append("")

    # Section 6: Trajectory & Logic
    traj = report.get("trajectory_and_temporal") or {}
    trans = traj.get("transitions") or {}
    lines += [
        "## 6. 用户轨迹动力学与逻辑合理性",
        "",
        "| 转移矩阵 | 联合对 JS | 条件转移 MAE | Frobenius 范数 | 转移次数(真/生) |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for tname, tm in trans.items():
        lines.append(
            f"| `{tname}` | {_fmt(tm['pair_js_divergence'])} | {_fmt(tm['conditional_mae'])} | "
            f"{_fmt(tm['conditional_frobenius'])} | {tm['real_transitions']}/{tm['gen_transitions']} |"
        )
    lines.append("")

    gen_logic = ((report.get("logic_checks") or {}).get("generated") or {}).get("counts") or {}
    real_logic = ((report.get("logic_checks") or {}).get("real_reference") or {}).get("counts") or {}
    if gen_logic:
        lines += [
            "### 逻辑与因果一致性检查",
            "| 规则项 | 生成流量违规数 | 测试集参考违规数 |",
            "| :--- | ---: | ---: |",
        ]
        for rkey in (
            "conversion_without_click",
            "invalid_label_values",
            "invalid_req_time",
            "non_monotonic_user_time",
            "future_clk_ts_leakage",
            "future_conv_ts_leakage",
            "clk_ts_order_violations",
            "conv_ts_order_violations",
            "exposure_count_mismatch",
            "slot_last_exposure_mismatch",
            "timestamp_last_exposure_mismatch",
            "click_propagation_mismatch",
            "static_feature_drift",
            "clk_seq_length_mismatch",
            "conv_seq_length_mismatch",
            "duplicate_logids",
            "schema_inconsistency",
            "nan_or_inf_values",
            "internal_hint_leaked",
        ):
            if rkey in gen_logic:
                lines.append(f"| `{rkey}` | {gen_logic.get(rkey, 0)} | {real_logic.get(rkey, 0)} |")
        lines.append("")

    # Section 7: Conditional Generation Adherence (when condition_spec is active)
    cond = report.get("condition_adherence") or {}
    if cond.get("enabled"):
        lines += [
            "## 7. 条件生成命中率与达标评估 (Conditional Adherence)",
            "",
            f"- 硬性条件全部达标: **{'PASS' if cond.get('all_hard_conditions_met') else 'FAIL'}**（评估样本数: {cond.get('evaluated_rows', 0)}）",
            "",
        ]
        if cond.get("filters"):
            lines += [
                "### 过滤条件命中率 (Filters)",
                "| 特征名 | 目标值 | 命中数 / 总数 | 命中率 |",
                "| :--- | :--- | ---: | ---: |",
            ]
            for fname, fm in cond["filters"].items():
                lines.append(
                    f"| `{fname}` | {', '.join(fm['target_values'][:5])} | "
                    f"{fm['hits']} / {fm['total']} | {_fmt(fm['hit_rate'])} |"
                )
            lines.append("")
        if cond.get("exclude"):
            lines += [
                "### 排除条件违例率 (Exclude)",
                "| 特征名 | 排除值 | 违例数 / 总数 | 违例率 |",
                "| :--- | :--- | ---: | ---: |",
            ]
            for fname, em in cond["exclude"].items():
                lines.append(
                    f"| `{fname}` | {', '.join(em['excluded_values'][:5])} | "
                    f"{em['violations']} / {em['total']} | {_fmt(em['violation_rate'])} |"
                )
            lines.append("")
        if cond.get("range_filters"):
            lines += [
                "### 数值区间命中率 (Range Filters)",
                "| 特征名 | 目标区间 | 命中数 / 总数 | 命中率 |",
                "| :--- | :--- | ---: | ---: |",
            ]
            for fname, rm in cond["range_filters"].items():
                lines.append(
                    f"| `{fname}` | `{rm['interval']}` | "
                    f"{rm['hits']} / {rm['total']} | {_fmt(rm['hit_rate'])} |"
                )
            lines.append("")
        if cond.get("target_mix"):
            lines += [
                "### 目标配比达标情况 (Target Mix)",
                "| 特征名 | 取值 | 目标占比 | 实际占比 | 绝对误差 |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ]
            for fname, mm in cond["target_mix"].items():
                for label, bm in mm["buckets"].items():
                    lines.append(
                        f"| `{fname}` | `{label}` | {_fmt(bm['target'])} | "
                        f"{_fmt(bm['actual'])} | {_fmt(bm['abs_error'])} |"
                    )
            lines.append("")
        if cond.get("volume_targets"):
            lines += [
                "### 分桶总量目标 (Volume Targets)",
                "| 特征名 | 取值 | 目标条数 | 实际条数 | 差值 |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ]
            for fname, buckets in cond["volume_targets"].items():
                for label, bm in list(buckets.items())[:30]:
                    lines.append(
                        f"| `{fname}` | `{label}` | {bm['target_count']} | "
                        f"{bm['actual_count']} | {bm['delta']:+d} |"
                    )
            lines.append("")
        if cond.get("time_window"):
            tw = cond["time_window"]
            lines += ["### 时间窗命中率 (Time Window)"]
            if tw.get("window_start") is not None or tw.get("window_end") is not None:
                lines.append(f"- 目标时间窗: `{tw.get('window_start')}` ~ `{tw.get('window_end')}`")
                lines.append(
                    f"- 窗内命中率: **{_fmt(tw.get('in_window_rate'))}** ({tw.get('in_window_rows')}/{tw.get('valid_ts_rows')})"
                )
            if tw.get("day_type") or tw.get("days_of_week"):
                day_desc = tw.get("day_type") or ", ".join(tw.get("days_of_week") or [])
                lines.append(
                    f"- 星期/周内周末筛选 (`{day_desc}`): 命中率 **{_fmt(tw.get('in_day_filter_rate'))}** "
                    f"({tw.get('in_day_filter_rows')}/{tw.get('valid_ts_rows')})"
                )
            if tw.get("temporal_granularity"):
                lines.append(f"- 时间学习粒度: `{tw.get('temporal_granularity')}`")
            if tw.get("dow_counts"):
                dow_summary = ", ".join(f"{k}={v}" for k, v in tw["dow_counts"].items())
                lines.append(
                    f"- 星期分布: {dow_summary} "
                    f"(周内 {_fmt(tw.get('weekday_ratio'))} / 周末 {_fmt(tw.get('weekend_ratio'))})"
                )
            lines.append("")
        beh = cond.get("behavior_targets") or {}
        if any(k in beh for k in ("target_ctr", "target_cvr", "target_cvr_given_click")):
            lines += [
                "### 目标行为率校准 (Behavior Targets)",
                "| 指标 | 目标值 | 实际值 | 绝对误差 |",
                "| :--- | ---: | ---: | ---: |",
            ]
            if "target_ctr" in beh:
                lines.append(
                    f"| CTR | {_fmt(beh['target_ctr'])} | {_fmt(beh['actual_ctr'])} | {_fmt(beh['ctr_abs_error'])} |"
                )
            if "target_cvr" in beh:
                lines.append(
                    f"| CVR | {_fmt(beh['target_cvr'])} | {_fmt(beh['actual_cvr'])} | {_fmt(beh['cvr_abs_error'])} |"
                )
            if "target_cvr_given_click" in beh:
                lines.append(
                    f"| CVR\\|Click | {_fmt(beh['target_cvr_given_click'])} | "
                    f"{_fmt(beh['actual_cvr_given_click'])} | {_fmt(beh['cvr_given_click_abs_error'])} |"
                )
            lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "markdown_path": str(md_path),
    }
