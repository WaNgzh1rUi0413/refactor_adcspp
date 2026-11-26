# *_*coding:utf-8 *_*
# =========================================================
# @Copyright  : Huawei Technologies Co., Ltd. 2026-2026 . All rights reserved.
# @Date       : 2026/09/23
# @Description: IMS系统预估，根据特殊日期乘上倍数
# =========================================================

import logging
import time
import warnings
import numpy as np
import pandas as pd

_LOGGER = logging.getLogger(__name__)


def _remap_categories(series, labels):
    """Normalize only category labels, including collisions, not every row."""
    labels = pd.Index(labels)
    if series.cat.categories.equals(labels):
        return series
    label_codes, categories = pd.factorize(labels, sort=False)
    old_codes = series.cat.codes.to_numpy()
    # The final -1 entry preserves missing rows through NumPy's -1 indexing.
    lookup = np.append(label_codes, -1).astype(old_codes.dtype, copy=False)
    values = pd.Categorical.from_codes(
        lookup[old_codes], categories=categories, ordered=series.cat.ordered
    )
    return pd.Series(values, index=series.index, name=series.name)


def _day(value, name):
    if isinstance(value, (int, np.integer)):
        value = str(value)
    if isinstance(value, str) and value.isdigit():
        if len(value) != 8:
            raise ValueError(f"{name} must be YYYYMMDD or an ISO date")
        result = pd.to_datetime(value, format="%Y%m%d", errors="raise")
    else:
        result = pd.Timestamp(value)
    if pd.isna(result):
        raise ValueError(f"{name} must be a valid date")
    if result.tzinfo is not None:
        result = result.tz_localize(None)
    return result.normalize()


def _boolean(value, name):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.lower().strip() in {"true", "false"}:
        return value.lower().strip() == "true"
    raise ValueError(f"{name} must be a boolean")


def _number(config, name, default, lower=None, upper=None, integer=False):
    value = config.get(name, default)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"promotion.{name} must be numeric")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"promotion.{name} must be numeric") from exc
    if not np.isfinite(number):
        raise ValueError(f"promotion.{name} must be a finite number, got {number}")
    if integer and number != int(number):
        raise ValueError(f"promotion.{name} must be an integer, got {number}")
    _check_number_bounds(name, number, lower, upper)
    return int(number) if integer else number


def _check_number_bounds(name, number, lower, upper):
    if lower is not None and number < lower:
        raise ValueError(f"promotion.{name} must be >= {lower}, got {number}")
    if upper is not None and number > upper:
        raise ValueError(f"promotion.{name} must be <= {upper}, got {number}")


def _clean_type(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    return value if value else None


def _types_for_slots(slot_ids, types, aligned=False):
    """Normalize identities without silently assigning a conflicting type."""
    slots = np.asarray(slot_ids, dtype=str)
    if types is None:
        return np.full(len(slots), None, dtype=object)
    if isinstance(types, pd.Series) and not aligned:
        series = types.copy()
        series.index = series.index.astype(str)
        series = series.map(_clean_type)
        if series.index.has_duplicates:
            # Duplicate equal types are safe; conflicting/missing identities
            # must never borrow the last row's identity by accident.
            def consistent(values):
                if values.isna().any() or values.nunique(dropna=True) != 1:
                    return None
                return values.iloc[0]

            series = series.groupby(level=0, sort=False, observed=True).agg(consistent)
        return series.reindex(slots).map(_clean_type).to_numpy(dtype=object)
    values = np.asarray(types, dtype=object)
    if values.ndim != 1 or len(values) != len(slots):
        raise ValueError("current_types must be aligned with slot_ids")
    return np.asarray([_clean_type(value) for value in values], dtype=object)


def _conflicting_slot_mask(slot_ids, types=None, explicit=None):
    """Separate unknown types from genuinely contradictory slot identities."""
    slots = pd.Index(np.asarray(slot_ids, dtype=str))
    conflicts = pd.Index([], dtype=object)
    if explicit is not None:
        values = [explicit] if isinstance(explicit, str) else list(explicit)
        if values:
            conflicts = pd.Index(values).astype(str)
    if isinstance(types, pd.Series) and types.index.has_duplicates:
        normalized = types.map(_clean_type)
        normalized.index = normalized.index.astype(str)
        distinct = normalized.groupby(level=0, sort=False, observed=True).nunique(dropna=False)
        conflicts = conflicts.union(distinct.index[distinct > 1], sort=False)
    if len(conflicts) == 0:
        return np.zeros(len(slots), dtype=bool)
    return slots.isin(conflicts)


class PromotionMultiplier:
    """Fit one prior-year calendar profile, then request [slots, dates] factors.

    ``history`` columns: date, slot_id_norm, actual_request.  ``slot_types`` is
    a Series indexed by slot ID.  A missing type permits same-slot evidence,
    but never contributes to an unknown-type group.  Explicit conflicting
    identities are excluded.  ``factors`` accepts either
    an ID-indexed Series or an aligned array of current ad types.

    ``date_mapping`` optionally maps target YYYYMMDD to source YYYYMMDD.  When
    supplied, it replaces the entire default month/day mapping: unlisted
    target dates receive factor 1.  More than
    one target day may intentionally use the same source day.  This is useful
    when first/last promotion days move, but must be supplied from a known
    future calendar; the learner cannot infer this year's campaign schedule.
    """

    def __init__(self, config=None, as_of_date=None):
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise ValueError("predict.promotion must be an object")
        if as_of_date is None:
            raise ValueError("as_of_date is required for promotion leakage checks")
        self.enabled = _boolean(config.get("enabled", True), "promotion.enabled")
        self.source_start = _day(config.get("source_start", "20250920"), "source_start")
        self.source_end = _day(config.get("source_end", "20251130"), "source_end")
        self.as_of_date = _day(as_of_date, "as_of_date")
        self.target_year = _number(config, "target_year", self.source_end.year + 1,
                                   1900, 2200, integer=True)
        self.source_start_check()
        self.source_dates = pd.date_range(self.source_start, self.source_end, freq="D")
        self._source_available = self.source_end < self.as_of_date - pd.Timedelta(days=34)
        self.min_observed_days = _number(config, "min_observed_days", 35, 1, 366, True)
        self.min_span_days = _number(config, "min_span_days", 42, 1, 366, True)
        self.min_fit_days = _number(config, "min_fit_days", 21, 8, 366, True)
        self.min_normal_mean = _number(config, "min_normal_mean", 10.0, 1e-6)
        self.min_group_slots = _number(config, "min_group_slots", 20, 1, integer=True)
        self.group_shrinkage = _number(config, "group_shrinkage", 20.0, 0)
        self.local_weight = _number(config, "local_weight", 0.25, 0, 0.25)
        self.configured_min_factor = _number(config, "min_factor", 1.0, 1e-6, 1.0)
        self.min_factor = 1.0
        self.max_factor = _number(config, "max_factor", 4.0, 1.0, 1e6)
        self.deadband = _number(config, "deadband", 0.15, 0, 1)
        self.noise_multiplier = _number(config, "noise_multiplier", 2.0, 0, 10)
        self.fit_batch_size = _number(config, "fit_batch_size", 4096, 1, integer=True)
        self.max_irls_iterations = _number(config, "max_irls_iterations", 8, 1, 20, True)
        self._log_min = np.log(self.min_factor)
        self._log_max = np.log(self.max_factor)
        self._deadband_log = np.log1p(self.deadband)
        self._baseline_days = np.ones(len(self.source_dates), dtype=bool)
        exclusions = config.get("baseline_exclude_ranges", [])
        self.exclusions_check(exclusions)
        mapping = config.get("date_mapping", {})
        self.mapping_check(mapping)
        self._alignment = "explicit_mapping" if "date_mapping" in config else "month_day"
        self._date_map = {}
        self.date_map_check(config, mapping)
        self._reset()

    def date_map_check(self, config, mapping):
        if "date_mapping" not in config:
            for index, date in enumerate(self.source_dates):
                try:
                    target = date.replace(year=self.target_year)
                except ValueError:  # February 29 has no default target in a non-leap year.
                    continue
                self._date_map[target] = index
        for target_value, source_value in mapping.items():
            target, source = _day(target_value, "mapping target"), _day(source_value, "mapping source")
            if target.year != self.target_year:
                raise ValueError("date_mapping targets must be in promotion.target_year")
            if not self.source_start <= source <= self.source_end:
                raise ValueError("date_mapping sources must be inside the reference window")
            self._date_map[target] = (source - self.source_start).days

    def mapping_check(self, mapping):
        if not isinstance(mapping, dict):
            raise ValueError("promotion.date_mapping must be an object of target:source dates")

    def source_start_check(self):
        if self.source_start > self.source_end:
            raise ValueError("promotion.source_start must not exceed source_end")
        if self.source_start.year != self.source_end.year:
            raise ValueError("promotion reference window must be within one calendar year")
        if self.target_year <= self.source_end.year:
            raise ValueError("promotion.target_year must be after the reference year")

    def exclusions_check(self, exclusions):
        if not isinstance(exclusions, (list, tuple)):
            raise ValueError("promotion.baseline_exclude_ranges must be a list of date pairs")
        for pair in exclusions:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("each baseline exclusion must contain a start and end date")
            start, end = _day(pair[0], "exclude_start"), _day(pair[1], "exclude_end")
            if start > end:
                raise ValueError("baseline exclusion start must not exceed its end")
            self._baseline_days &= ~((self.source_dates >= start) & (self.source_dates <= end))

    def _reset(self):
        self._slot_index = pd.Index([], dtype=object)
        self._slot_types = np.empty(0, dtype=object)
        self._local_log = np.empty((0, len(self.source_dates)), dtype=np.float32)
        self._groups = {}
        self._group_detail_cache = None
        self.group_profile = pd.DataFrame(columns=[
            "adv_type", "source_date", "evidence_slots", "factor", "has_group_support"
        ])
        self.summary = {
            "enabled": self.enabled,
            "status": "not_fitted" if self.enabled else "disabled",
            "source_start": self.source_start.strftime("%Y%m%d"),
            "source_end": self.source_end.strftime("%Y%m%d"),
            "target_year": self.target_year,
            "fit_backend": "CPU",
            "alignment": self._alignment,
            "source_window_available": self._source_available,
            "baseline_excluded_days": int((~self._baseline_days).sum()),
            "source_rows": 0,
            "source_slots": 0,
            "eligible_slots": 0,
            "excluded_missing_type_slots": 0,
            "missing_type_slots": 0,
            "eligible_without_type_slots": 0,
            "excluded_type_conflict_slots": 0,
            "excluded_history_slots": 0,
            "excluded_low_volume_slots": 0,
            "group_count": 0,
            "group_supported_days": 0,
            "group_effect_days": 0,
            "local_effect_slot_days": 0,
            "failed_fit_slots": 0,
            "configured_min_factor": self.configured_min_factor,
            "effective_min_factor": self.min_factor,
            "uplift_only": True,
            "settings": {
                "min_observed_days": self.min_observed_days,
                "min_span_days": self.min_span_days,
                "min_fit_days": self.min_fit_days,
                "min_normal_mean": self.min_normal_mean,
                "min_group_slots": self.min_group_slots,
                "group_shrinkage": self.group_shrinkage,
                "local_weight": self.local_weight,
                "min_factor": self.min_factor,
                "max_factor": self.max_factor,
                "deadband": self.deadband,
                "noise_multiplier": self.noise_multiplier,
                "fit_batch_size": self.fit_batch_size,
                "max_irls_iterations": self.max_irls_iterations,
            },
        }

    def _baseline(self, values, x):
        """Batch masked IRLS; at most eight tiny linear solves per slot."""
        observed = np.isfinite(values)
        fitting = observed & self._baseline_days[None, :]
        logs = np.log1p(np.where(observed, values, 0.0))
        weights = fitting.astype(np.float64)
        ridge = np.eye(x.shape[1], dtype=np.float64) * 1e-3
        ridge[0, 0] = 1e-8
        beta = np.zeros((len(values), x.shape[1]), dtype=np.float64)
        for _ in range(self.max_irls_iterations):
            lhs = np.einsum("bt,ti,tj->bij", weights, x, x, optimize=True)
            rhs = np.einsum("bt,bt,ti->bi", weights, logs, x, optimize=True)
            next_beta = np.linalg.solve(lhs + ridge[None, :, :], rhs[..., None])[..., 0]
            residual = logs - next_beta @ x.T
            centered = np.where(fitting, residual, np.nan)
            center = np.nanmedian(centered, axis=1)
            scale = 1.4826 * np.nanmedian(np.abs(centered - center[:, None]), axis=1)
            scale = np.maximum(scale, 1e-3)
            distance = np.abs(residual - center[:, None])
            robust = np.minimum(1.0, (1.345 * scale[:, None]) / np.maximum(distance, 1e-12))
            weights = fitting * robust
            converged = np.max(np.abs(next_beta - beta), axis=1) < 1e-7
            beta = next_beta
            if converged.all():
                break
        fitted_log = beta @ x.T
        final_residual = np.where(fitting, logs - fitted_log, np.nan)
        center = np.nanmedian(final_residual, axis=1)
        scale = 1.4826 * np.nanmedian(np.abs(final_residual - center[:, None]), axis=1)
        baseline = np.expm1(np.clip(fitted_log, 0.0, 700.0))
        return baseline, np.maximum(scale, 1e-3)

    def fit(self, history, slot_types=None, *, conflicting_slots=None):
        """Learn available source evidence; disabled/absent evidence is a no-op."""
        started = time.perf_counter()
        self._reset()
        _LOGGER.info(
            "Promotion learning started: source_rows=%d, source_window=%s..%s, enabled=%s",
            0 if history is None else len(history),
            self.source_start.strftime("%Y%m%d"), self.source_end.strftime("%Y%m%d"), self.enabled,
        )

        def finish_without_evidence(status):
            self.summary["status"] = status
            _LOGGER.info("Promotion learning skipped: status=%s, elapsed=%.3fs", status,
                         time.perf_counter() - started)
            return self

        if not self.enabled:
            return finish_without_evidence("disabled")
        if not self._source_available:
            return finish_without_evidence("source_window_unavailable")
        if history is None or len(history) == 0:
            return finish_without_evidence("no_source_data")
        data, status = self._prepare_history(history)
        if status is not None:
            return finish_without_evidence(status)
        frame = data.pivot(index="slot_id_norm", columns="date", values="actual_request")
        frame = frame.reindex(columns=self.source_dates)
        _LOGGER.info("Promotion history matrix ready: slots=%d, days=%d, cleaned_rows=%d, elapsed=%.3fs",
                     frame.shape[0], frame.shape[1], len(data), time.perf_counter() - started)
        self.summary["source_slots"] = int(len(frame))
        values, types, eligible, has_type = self._assess_eligibility(frame, slot_types, conflicting_slots)
        _LOGGER.info(
            "Promotion history eligibility: "
            "eligible_slots=%d/%d, missing_type=%d, eligible_without_type=%d, type_conflict=%d, "
            "insufficient_history=%d, low_volume=%d, elapsed=%.3fs",
            int(eligible.sum()), len(frame), self.summary["missing_type_slots"],
            self.summary["eligible_without_type_slots"], self.summary["excluded_type_conflict_slots"],
            self.summary["excluded_history_slots"], self.summary["excluded_low_volume_slots"],
            time.perf_counter() - started,
        )
        if not eligible.any():
            return finish_without_evidence("insufficient_source_evidence")
        # Keep established typed-slot batch composition unchanged when newly
        # admitted unknown-type histories are added to the same input.
        known_indices = np.flatnonzero(eligible & has_type)
        unknown_indices = np.flatnonzero(eligible & ~has_type)
        fit_order = np.concatenate([known_indices, unknown_indices])
        known_count = len(known_indices)
        self._slot_index = pd.Index(frame.index[fit_order].astype(str))
        self._slot_types = types[fit_order]
        values = values[fit_order]
        del data, frame
        n, days = values.shape
        self._local_log = np.full((n, days), np.nan, dtype=np.float32)
        x, fit_ranges = self._fit_plan(days, known_count, n)
        self._fit_local_logs(values, x, fit_ranges, known_count, started)
        del values
        return self._finalize_fit(known_count, n, started)

    # 设计矩阵与分块范围构建
    def _fit_plan(self, days, known_count, n):
        x = np.column_stack([
            np.ones(days), np.linspace(-1, 1, days),
            *[(self.source_dates.dayofweek == day).astype(float) for day in range(6)]
        ])
        fit_ranges = [(start, min(start + self.fit_batch_size, end))
                      for begin, end in ((0, known_count), (known_count, n))
                      for start in range(begin, end, self.fit_batch_size)]
        return x, fit_ranges

    # 分组聚合收尾 + 状态与日志
    def _finalize_fit(self, known_count, n, started):
        self.summary["eligible_slots"] = int(n)
        group_frames = self._aggregate_groups(known_count, started)
        if group_frames:
            self.group_profile = pd.concat(group_frames, ignore_index=True)
        self.summary["group_count"] = int(len(self._groups))
        self.summary["status"] = "fitted" if self.summary["local_effect_slot_days"] else "fitted_neutral"
        _LOGGER.info(
            "Promotion learning finished: "
            "groups=%d, group_effect_days=%d, local_effect_slot_days=%d, status=%s, elapsed=%.3fs",
            self.summary["group_count"], self.summary["group_effect_days"],
            self.summary["local_effect_slot_days"], self.summary["status"], time.perf_counter() - started,
        )
        return self

    # 数据清洗，列校验、日期/ID 归一化、去重
    def _prepare_history(self, history):

        required = {"date", "slot_id_norm", "actual_request"}
        if not required.issubset(history.columns):
            raise ValueError(f"promotion history requires columns {sorted(required)}")
        # Replacing columns below never modifies the caller's column buffers.
        # Avoid duplicating tens of millions of already-clean numeric rows.
        data = (history.copy(deep=False) if len(history.columns) == 3 else
                history.loc[:, ["date", "slot_id_norm", "actual_request"]].copy(deep=False))
        data, in_window = self._normalize_history_dates(data)
        if not in_window.all():
            data = data.loc[in_window]
        if data.empty:
            return None, "no_source_data"
        present_id = data["slot_id_norm"].notna()
        if not present_id.all():
            data = data.loc[present_id]
        data = self._normalize_slot_ids(data)
        nonempty_id = data["slot_id_norm"].ne("")
        if not nonempty_id.all():
            data = data.loc[nonempty_id]
        if not pd.api.types.is_numeric_dtype(data["actual_request"]):
            data["actual_request"] = pd.to_numeric(data["actual_request"], errors="coerce")
        valid = np.isfinite(data["actual_request"]) & data["actual_request"].ge(0)
        self.summary["source_rows"] = int(len(data))
        data = self._deduplicate_history(data, valid)
        if data.empty:
            return None, "no_valid_source_data"
        self._drop_unused_categories(data)
        return data, None

    # 日期列归一化，返回窗口内掩码
    def _normalize_history_dates(self, data):
        if isinstance(data["date"].dtype, pd.CategoricalDtype):
            labels = pd.to_datetime(data["date"].cat.categories.astype(str), errors="coerce").normalize()
            data["date"] = _remap_categories(data["date"], labels)
            in_window = data["date"].isin(self.source_dates)
        elif pd.api.types.is_datetime64_any_dtype(data["date"]):
            unique_dates = pd.DatetimeIndex(data["date"].unique())
            if not unique_dates.equals(unique_dates.normalize()):
                data["date"] = pd.to_datetime(data["date"]).dt.normalize()
            in_window = data["date"].between(self.source_start, self.source_end)
        else:
            # YYYYMMDD integers must not be interpreted as nanoseconds.
            data["date"] = pd.to_datetime(data["date"].astype(str), errors="coerce")
            in_window = data["date"].between(self.source_start, self.source_end)
        return data, in_window

    # slot_id_norm 列归一化
    def _normalize_slot_ids(self, data):
        if isinstance(data["slot_id_norm"].dtype, pd.CategoricalDtype):
            labels = pd.Index([str(value).strip() for value in data["slot_id_norm"].cat.categories])
            data["slot_id_norm"] = _remap_categories(data["slot_id_norm"], labels)
        else:
            data["slot_id_norm"] = data["slot_id_norm"].astype(str).str.strip()
        return data

    # 重复键聚合去重；无效组件使整天失效
    def _deduplicate_history(self, data, valid):
        keys = ["slot_id_norm", "date"]
        if data.duplicated(keys).any():
            data["_valid"] = valid
            data = data.groupby(keys, sort=False, as_index=False, observed=True).agg(
                actual_request=("actual_request", "sum"), _valid=("_valid", "all")
            )
            data = data.loc[data.pop("_valid")]
            data = data.loc[np.isfinite(data["actual_request"]) & data["actual_request"].ge(0)]
        elif not valid.all():
            data = data.loc[valid]
        return data

    def _drop_unused_categories(self, data):
        for column in ("slot_id_norm", "date"):
            if isinstance(data[column].dtype, pd.CategoricalDtype):
                data[column] = data[column].cat.remove_unused_categories()

    # 资格评估， 观测天数/跨度/均值资格计算 + summary
    def _assess_eligibility(self, frame, slot_types, conflicting_slots):
        types = _types_for_slots(frame.index.to_numpy(dtype=str), slot_types)
        values = frame.to_numpy(dtype=np.float64)
        observed = np.isfinite(values)
        counts = observed.sum(axis=1)
        first = np.argmax(observed, axis=1)
        last = values.shape[1] - 1 - np.argmax(observed[:, ::-1], axis=1)
        span = last - first + 1
        fitting = observed & self._baseline_days[None, :]
        fit_counts = fitting.sum(axis=1)
        means = np.sum(np.where(fitting, values, 0.0) / np.maximum(fit_counts, 1)[:, None], axis=1)
        has_type = pd.notna(types)
        type_conflict = _conflicting_slot_mask(frame.index.to_numpy(dtype=str), slot_types, conflicting_slots)
        adequate_history = ((counts >= self.min_observed_days) &
                            (span >= self.min_span_days) & (fit_counts >= self.min_fit_days))
        adequate_volume = means >= self.min_normal_mean
        eligible = ~type_conflict & adequate_history & adequate_volume
        self.summary["missing_type_slots"] = int((~has_type).sum())
        self.summary["eligible_without_type_slots"] = int((eligible & ~has_type).sum())
        self.summary["excluded_type_conflict_slots"] = int(type_conflict.sum())
        self.summary["excluded_history_slots"] = int((~type_conflict & ~adequate_history).sum())
        self.summary["excluded_low_volume_slots"] = int((~type_conflict & adequate_history & ~adequate_volume).sum())
        return values, types, eligible, has_type

    # 分块 IRLS 基线拟合 + 进度日志（原闭包内移）
    def _fit_local_logs(self, values, x, fit_ranges, known_count, started):
        """Fit per-slot baselines and store clipped, noise-filtered log factors."""
        n = len(values)
        batches = len(fit_ranges)
        last_progress_at = time.perf_counter()

        def log_fit_progress(stop, batch):
            nonlocal last_progress_at
            now = time.perf_counter()
            is_first_or_last = (batch == 1 or batch == batches)
            is_interval_batch = (batch % 10 == 0)
            is_time_out = (now - last_progress_at >= 10.0)
            if is_first_or_last or is_interval_batch or is_time_out:
                _LOGGER.info(
                    "Promotion baseline fit progress: slots=%d/%d, batches=%d/%d, failed_fit_slots=%d, elapsed=%.3fs",
                    stop, n, batch, batches, self.summary["failed_fit_slots"], now - started,
                )
                last_progress_at = now

        for batch, (start, stop) in enumerate(fit_ranges, 1):
            block = values[start:stop]
            try:
                baseline, noise = self._baseline(block, x)
            except (np.linalg.LinAlgError, FloatingPointError):
                # A failed model yields neutral evidence, never an unbounded
                # ratio or a surprise failure of the ordinary forecast job.
                self.summary["failed_fit_slots"] += stop - start
                log_fit_progress(stop, batch)
                continue
            reliable = (np.isfinite(block) & np.isfinite(baseline)
                        & (baseline >= self.min_normal_mean))
            safe_ratio = np.divide(np.where(reliable, block, 0.0),
                                   np.maximum(baseline, self.min_normal_mean))
            with np.errstate(divide="ignore", invalid="ignore"):
                log_ratio = np.log(safe_ratio)
            log_ratio = np.clip(log_ratio, self._log_min, self._log_max)
            threshold = np.maximum(self._deadband_log, self.noise_multiplier * noise)
            log_ratio = np.where(np.abs(log_ratio) >= threshold[:, None], log_ratio, 0.0)
            log_ratio = np.where(reliable, log_ratio, np.nan)
            self._local_log[start:stop] = log_ratio.astype(np.float32)
            if start >= known_count:
                # No pooling across unrelated slots whose types are unknown.
                combined = self.local_weight * np.nan_to_num(self._local_log[start:stop])
                self.summary["local_effect_slot_days"] += int(
                    ((np.abs(combined) >= self._deadband_log) & (combined != 0.0)).sum())
            log_fit_progress(stop, batch)

    # 按类型收缩分组 profile
    def _aggregate_groups(self, known_count, started):
        """Shrink per-type day profiles from the fitted local log factors."""
        group_frames = []
        group_types = pd.unique(self._slot_types[:known_count])
        _LOGGER.info("Promotion group aggregation started: groups=%d, eligible_slots=%d, elapsed=%.3fs",
                     len(group_types), len(self._slot_types), time.perf_counter() - started)
        for adv_type in group_types:
            members = self._slot_types == adv_type
            local = self._local_log[members]
            count = np.isfinite(local).sum(axis=0)
            supported = count >= self.min_group_slots
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
                center = np.nanmedian(local, axis=0).astype(np.float64)
            group_log = np.where(supported, np.nan_to_num(center), 0.0)
            group_log *= count / np.maximum(count + self.group_shrinkage, 1.0)
            group_log = np.clip(group_log, self._log_min, self._log_max)
            group_log[np.abs(group_log) < self._deadband_log] = 0.0
            self._groups[adv_type] = group_log
            combined = np.where(np.isfinite(local),
                                self.local_weight * np.nan_to_num(local)
                                + (1.0 - self.local_weight) * group_log[None, :],
                                group_log[None, :])
            self.summary["local_effect_slot_days"] += int(
                ((np.abs(combined) >= self._deadband_log) & (combined != 0.0)).sum())
            self.summary["group_supported_days"] += int(supported.sum())
            self.summary["group_effect_days"] += int(np.count_nonzero(group_log))
            group_frames.append(pd.DataFrame({
                "adv_type": adv_type, "source_date": self.source_dates,
                "evidence_slots": count, "factor": np.exp(group_log),
                "has_group_support": supported,
            }))
        return group_frames

    def factors(self, slot_ids, current_types, dates, *, current_conflicting_slots=None):
        slots = np.asarray(slot_ids, dtype=str)
        if slots.ndim != 1:
            raise ValueError("slot_ids must be one-dimensional")
        dates = pd.DatetimeIndex([_day(date, "factor date") for date in dates])
        result = np.ones((len(slots), len(dates)), dtype=np.float64)
        if not self.enabled:
            return result
        if not self._source_available or len(self._slot_index) == 0:
            return result
        source_positions, target_positions = self._mapped_positions(dates)
        if len(target_positions) == 0:
            return result
        type_conflict = _conflicting_slot_mask(slots, current_types, current_conflicting_slots)
        current_types = _types_for_slots(slots, current_types)
        local_positions = self._slot_index.get_indexer(slots)
        for adv_type in pd.unique(current_types):
            self._apply_type_factors(adv_type, current_types, type_conflict, source_positions,
                                     target_positions, local_positions, result)
        return result

    # 目标日期到源日期位置映射
    def _mapped_positions(self, dates):
        source_positions = np.asarray([self._date_map.get(date, -1) for date in dates], dtype=int)
        target_positions = np.flatnonzero(source_positions >= 0)
        return source_positions[target_positions], target_positions

    # 单类型因子计算并写入结果矩阵
    def _apply_type_factors(self, adv_type, current_types, type_conflict, source_positions,
                            target_positions, local_positions, result):
        rows = np.flatnonzero((current_types == adv_type) & ~type_conflict)
        if len(rows) == 0:
            return
        group_log = (self._groups[adv_type][source_positions] if adv_type in self._groups
                     else np.zeros(len(source_positions), dtype=np.float64))
        combined = np.broadcast_to(group_log, (len(rows), len(group_log))).copy()
        source_rows = local_positions[rows]
        has_local = source_rows >= 0
        self.adv_type_check(adv_type, has_local, source_rows)
        if has_local.any():
            local = self._local_log[np.ix_(source_rows[has_local], source_positions)]
            blended = (self.local_weight * np.nan_to_num(local)
                       + (1.0 - self.local_weight) * group_log[None, :])
            combined[has_local] = np.where(np.isfinite(local), blended, group_log[None, :])
        combined = np.clip(combined, self._log_min, self._log_max)
        combined[np.abs(combined) < self._deadband_log] = 0.0
        result[np.ix_(rows, target_positions)] = np.exp(combined)

    def _group_detail_evidence(self):
        """Cache counts/support for audit calls without touching learned factors."""
        if self._group_detail_cache is None:
            cache = {}
            for adv_type, profile in self.group_profile.groupby("adv_type", sort=False, observed=True):
                counts = np.zeros(len(self.source_dates), dtype=np.int64)
                supported = np.zeros(len(self.source_dates), dtype=bool)
                positions = self.source_dates.get_indexer(pd.DatetimeIndex(profile["source_date"]))
                known = positions >= 0
                counts[positions[known]] = profile.loc[known, "evidence_slots"].to_numpy(dtype=np.int64)
                supported[positions[known]] = profile.loc[known, "has_group_support"].to_numpy(dtype=bool)
                cache[adv_type] = (counts, supported)
            self._group_detail_cache = cache
        return self._group_detail_cache

    def factor_details(self, slot_ids, current_types, dates, *, current_conflicting_slots=None):
        slots = np.asarray(slot_ids, dtype=str)
        dates = pd.DatetimeIndex([_day(date, "factor date") for date in dates])
        multiplier = self.factors(slots, current_types, dates,
                                  current_conflicting_slots=current_conflicting_slots)
        shape = multiplier.shape
        source_positions = np.asarray([self._date_map.get(date, -1) for date in dates], dtype=int)
        mapped = source_positions >= 0
        reference_day = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
        reference_day[mapped] = self.source_dates.to_numpy()[source_positions[mapped]]
        sources = np.full(shape, "neutral_no_reference", dtype=object)
        details = {
            "promotion_multiplier": multiplier,
            "multiplier_source": sources,
            "reference_day": reference_day,
            "slot_candidate_factor": np.full(shape, np.nan, dtype=np.float64),
            "adv_type_factor": np.full(shape, np.nan, dtype=np.float64),
            "group_evidence_slots": np.zeros(shape, dtype=np.int64),
            "group_supported": np.zeros(shape, dtype=bool),
            "local_weight_used": np.zeros(shape, dtype=np.float64),
            "effect_applied": multiplier != 1.0,
        }
        if not self.enabled:
            sources[:] = "disabled"
            return details
        if not self._source_available:
            sources[:] = "reference_unavailable"
            return details
        sources[:, ~mapped] = "unmapped_date"
        type_conflict = _conflicting_slot_mask(slots, current_types, current_conflicting_slots)
        current_types = _types_for_slots(slots, current_types)
        unknown_type = pd.isna(current_types)
        sources[np.ix_(np.flatnonzero(unknown_type), np.flatnonzero(mapped))] = "neutral_unknown_type"
        sources[type_conflict, :] = "neutral_type_conflict"
        if len(self._slot_index) == 0:
            return details
        if not mapped.any():
            return details
        target_positions = np.flatnonzero(mapped)
        source_positions = source_positions[target_positions]
        local_positions = self._slot_index.get_indexer(slots)
        evidence = self._group_detail_evidence()
        for adv_type in pd.unique(current_types):
            rows = np.flatnonzero((current_types == adv_type) & ~type_conflict)
            if len(rows) == 0:
                continue
            self._record_type_details(adv_type, rows, target_positions, source_positions,
                                      local_positions, evidence, sources, details)
        return details

    # 单类型详情写入 sources/details（复用 adv_type_check 与 assign_fallback_paths）
    def _record_type_details(self, adv_type, rows, target_positions, source_positions,
                             local_positions, evidence, sources, details):
        coordinates = np.ix_(rows, target_positions)
        group_count, group_supported = evidence.get(adv_type, (
            np.zeros(len(self.source_dates), dtype=np.int64),
            np.zeros(len(self.source_dates), dtype=bool),
        ))
        counts = group_count[source_positions]
        supported = group_supported[source_positions]
        group_factor = (np.exp(self._groups[adv_type][source_positions]) if adv_type in self._groups
                        else np.ones(len(source_positions), dtype=np.float64))
        details["group_evidence_slots"][coordinates] = counts[None, :]
        details["group_supported"][coordinates] = supported[None, :]
        details["adv_type_factor"][coordinates] = np.where(supported, group_factor, np.nan)[None, :]
        neutral_path = "neutral_unknown_type" if adv_type is None else "neutral_no_reference"
        paths = np.where(supported[None, :], "adv_type", neutral_path)
        paths = np.broadcast_to(paths, (len(rows), len(target_positions))).astype(object).copy()
        source_rows = local_positions[rows]
        same_type = source_rows >= 0
        self.adv_type_check(adv_type, same_type, source_rows)
        if same_type.any():
            local_rows = rows[same_type]
            local = self._local_log[np.ix_(source_rows[same_type], source_positions)]
            usable = np.isfinite(local)
            local_coordinates = np.ix_(local_rows, target_positions)
            details["slot_candidate_factor"][local_coordinates] = np.clip(
                np.exp(local.astype(np.float64)), self.min_factor, self.max_factor)
            details["local_weight_used"][local_coordinates] = np.where(usable, self.local_weight, 0.0)
            self.assign_fallback_paths(adv_type, paths, same_type, source_rows, supported, usable)
        sources[coordinates] = paths

    # 分配回退/兜底路径
    def assign_fallback_paths(self, adv_type, paths, same_type, source_rows, supported, usable):
        if self.local_weight > 0:
            missing_type = pd.isna(self._slot_types[source_rows[same_type]]) | (adv_type is None)
            local_only = np.where(missing_type[:, None], "slot_only_unknown_type", "slot_shrunk_to_one")
            local_paths = np.where(supported[None, :], "slot_and_adv_type", local_only)
            paths[same_type] = np.where(usable, local_paths, paths[same_type])

    def adv_type_check(self, adv_type, same_type, source_rows):
        if adv_type is not None:
            source_types = self._slot_types[source_rows[same_type]]
            same_type[same_type] &= pd.isna(source_types) | (source_types == adv_type)
