# -*- coding: utf-8 -*-
# Copyright: Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""V6.4 forecasting: train-only fitting, fixed valid whitelist, forecast CSV only."""
import glob
import logging
import multiprocessing
import os
import queue
import re
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import inspect
import sys
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
from utils import global_variables as gv
from tasks.abstract_task import AbstractTask
from core.ims_core.promotion_multiplier import PromotionMultiplier
from core.ims_core.ims_forcast_function import (
    DEFAULT_PARAMS,
    SAFE_INT64_FLOAT_MAX,
    choose_params_batch_cpu,
    choose_params_batch_gpu,
    forecast_v64_batch_cpu,
)


class _ForecastShardSink:
    """Receive complete csv.writer records and stage bounded UTF-8 files.

    pandas.to_csv writes through csv.writer, whose writerow/writerows calls
    write once per complete CSV record. Embedded newlines are therefore kept
    inside their quoted field; splitting on physical lines would be incorrect.
    Extra buffering is one record plus the binary file buffer, not one shard.
    """

    def __init__(self, directory, max_bytes):
        self.directory = directory
        self.max_bytes = max_bytes
        self.shards = []
        self.handle = None
        self._open_shard()

    def _open_shard(self):
        path = os.path.join(self.directory, f"staged_{len(self.shards) + 1:05d}.csv")
        self.handle = open(path, "wb", buffering=1024 * 1024)
        self.shards.append({"temporary_path": path, "rows": 0, "size_bytes": 0})

    def write(self, record):
        if not record:
            return 0
        encoded = record.encode("utf-8")
        size = len(encoded)
        if size > self.max_bytes:
            raise ValueError(
                f"A forecast CSV record requires {size} bytes, exceeding the "
                f"forecast shard limit of {self.max_bytes} bytes. Increase "
                "predict.forecast_shard_size_mb; no forecast files were replaced."
            )
        shard = self.shards[-1]
        if shard["rows"] and shard["size_bytes"] + size > self.max_bytes:
            self.close()
            self._open_shard()
            shard = self.shards[-1]
        self.handle.write(encoded)
        shard["rows"] += 1
        shard["size_bytes"] += size
        return len(record)

    def flush(self):
        if self.handle is not None:
            self.handle.flush()

    def close(self):
        if self.handle is not None:
            try:
                self.handle.close()
            finally:
                self.handle = None


def _validate_forecast_csv_config(output_path, max_bytes):
    """Validate shard sizing and output location, returning publication paths."""
    if (isinstance(max_bytes, (bool, np.bool_)) or
            not isinstance(max_bytes, (int, np.integer)) or max_bytes < 1):
        raise ValueError("Forecast shard max_bytes must be a positive integer")
    output_path = os.path.abspath(os.fspath(output_path))
    directory = os.path.dirname(output_path)
    basename = os.path.basename(output_path)
    stem, extension = os.path.splitext(basename)
    if extension != ".csv":
        raise ValueError("Forecast output_path must end in .csv")
    owned_name = re.compile(re.escape(stem) + r"(?:_part[0-9]{5,})?\.csv\Z")
    return directory, stem, owned_name


def _publish_forecast_shards(directory, staging, owned_name, shards, output_shards):
    """Atomically replace owned forecast files, rolling back on any failure."""
    previous = []
    published = []
    try:
        for entry in os.scandir(directory):
            if (
                    owned_name.fullmatch(entry.name)
                    and (entry.is_file(follow_symlinks=False) or entry.is_symlink())
            ):
                backup_path = os.path.join(staging, "previous_" + entry.name)
                os.replace(entry.path, backup_path)
                previous.append((entry.path, backup_path))
        for shard, destination in zip(shards, output_shards):
            os.replace(shard["temporary_path"], destination["path"])
            published.append(destination["path"])
    except BaseException:
        for path in reversed(published):
            os.unlink(path)
        for path, backup_path in reversed(previous):
            os.replace(backup_path, path)
        raise


def _encode_window_column(result, values, name):
    codes, unique = pd.factorize(values, sort=False)
    if len(unique) >= np.iinfo(np.int32).max:
        raise ValueError(f"Too many distinct input values for {name}")
    result["categories"][name] = np.asarray(unique, dtype=object)
    return codes.astype(np.int32, copy=False)


def _window_chunk_diagnostics(chunk, dates, valid, malformed, counts, types):
    return {
        "input_rows": int(len(chunk)), "malformed_rows": int(malformed.sum()),
        "missing_adv_type_rows": int((valid & types.isna().to_numpy()).sum()),
        "column_id_samples": chunk["column_id"].iloc[:5].tolist(),
        "malformed_id_samples": chunk.loc[malformed, "column_id"].iloc[:5].tolist(),
        "date_counts": {label: int(count) for label, count in counts.items()},
        "date_min": min(counts.index) if len(counts) > 0 else None,
        "date_max": max(counts.index) if len(counts) > 0 else None,
        "train_rows": 0, "source_rows": 0, "future_metadata_rows": 0,
    }


def _build_window_route(result, chunk, route, mask, count_key, positions,
                        kept_dates, slot_codes, type_codes, task):
    selection = mask[positions]
    count = int(selection.sum())
    result["diagnostics"][count_key] = count
    if not count:
        return
    row_positions = positions[selection]
    destination = {
        "date": kept_dates[selection],
        "slot_id_norm": slot_codes[selection],
        "adv_type_norm": type_codes[selection],
    }
    result["routes"][route] = destination
    if route != "future":
        destination["actual_requset_num"] = task.to_number_vectorized(
            chunk["actual_requset_num"].iloc[row_positions],
        ).to_numpy(dtype=np.float64, copy=False)
        return
    weekdays = (
        chunk["week_day"].iloc[row_positions] if "week_day" in chunk.columns
        else pd.Series("", index=np.arange(count), dtype="string")
    )
    destination["week_day"] = _encode_window_column(result, weekdays, "week_day")
    for column in task.NUMERIC_COLUMNS:
        destination[column] = (
            task.to_number_vectorized(chunk[column].iloc[row_positions])
            .to_numpy(dtype=np.float64, copy=False)
            if column in chunk.columns else np.full(count, np.nan, dtype=np.float64)
        )


def _parse_window_chunk(chunk, windows):
    """Pure pandas/NumPy parsing shared by sequential and spawned readers.

    Only distinct strings are returned with local int32 category codes. No
    request sums, slot/date deduplication or forecast logic occurs here.
    """
    task = RequestForecastIOMixin
    parts = task.split_column_id(chunk["column_id"])
    slots = parts[0].astype("string").str.strip()
    types = parts[1].astype("string").str.strip()
    types = types.mask(types.eq(""), pd.NA)
    date_text = parts[2].astype("string").str.strip()
    date_shape = date_text.str.fullmatch(r"\d{8}", na=False)
    dates = task.parse_date(date_text.where(date_shape))
    valid = (dates.notna() & slots.notna() & slots.ne("")).to_numpy(dtype=bool, na_value=False)
    malformed = ~valid
    counts = date_text.loc[valid].value_counts(sort=False)
    diagnostics = _window_chunk_diagnostics(chunk, dates, valid, malformed, counts, types)
    train_mask = valid & dates.between(windows["train_start"], windows["train_end"]).to_numpy()
    future_mask = valid & dates.between(windows["forecast_start"], windows["forecast_end"]).to_numpy()
    if windows["source_available"]:
        source_mask = valid & dates.between(windows["source_start"], windows["source_end"]).to_numpy()
    else:
        source_mask = np.zeros(len(chunk), dtype=bool)
    kept_mask = train_mask | source_mask | future_mask
    diagnostics["outside_window_rows"] = int((valid & ~kept_mask).sum())
    result = {"diagnostics": diagnostics, "categories": {}, "routes": {}}
    if not kept_mask.any():
        return result
    positions = np.flatnonzero(kept_mask)
    slot_codes = _encode_window_column(result, slots.iloc[positions], "slot_id_norm")
    type_codes = _encode_window_column(result, types.iloc[positions], "adv_type_norm")
    kept_dates = dates.to_numpy(dtype="datetime64[ns]")[positions]
    for route, mask, count_key in (
            ("train", train_mask, "train_rows"),
            ("source", source_mask, "source_rows"),
            ("future", future_mask, "future_metadata_rows"),
    ):
        _build_window_route(result, chunk, route, mask, count_key, positions,
                            kept_dates, slot_codes, type_codes, task)
    return result


def _iter_window_file(file_path, options, windows):
    """Yield one compact processed chunk, never an entire raw file."""
    with pd.read_csv(
            file_path, sep=options["delimiter"], dtype=str,
            usecols=lambda col: str(col).strip() in RequestForecastIOMixin.INPUT_COLUMNS,
            na_filter=False, chunksize=options["chunk_size"],
    ) as chunks:
        for chunk in chunks:
            chunk.rename(columns=lambda col: str(col).strip(), inplace=True)
            missing = {"column_id", "actual_requset_num"} - set(chunk.columns)
            if missing:
                raise ValueError(f"Missing required columns in {file_path}: {sorted(missing)}")
            yield _parse_window_chunk(chunk, windows)


def _window_file_worker(jobs, results, stop, options, windows):
    """Spawned, persistent CSV worker; bounded queues provide backpressure."""
    def send(message):
        while not stop.is_set():
            try:
                results.put(message, timeout=0.5)
                return True
            except queue.Full:
                pass
        return False

    while not stop.is_set():
        try:
            file_number, file_path = jobs.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            for chunk_number, result in enumerate(_iter_window_file(file_path, options, windows)):
                result["order"] = (file_number, chunk_number)
                if not send(("chunk", file_number, result)):
                    return
            if not send(("finished", file_number, None)):
                return
        except Exception as exc:
            if not send(("error", file_number, (type(exc).__name__, str(exc)))):
                return
            # Keep the worker alive until its queued error is consumed,
            # distinguishing reported input errors from an unexpected exit.
            while not stop.wait(0.5):
                pass
            return


def _spawn_window_workers(active, context, files, jobs, results, stop, options, windows, workers):
    for worker_index in range(workers):
        process = context.Process(
            target=_window_file_worker, args=(jobs, results, stop, options, windows),
            name=f"request-csv-{worker_index + 1}", daemon=True,
        )
        # Register before start so partial startup failures also clean up.
        active.append(process)
        process.start()
        jobs.put((worker_index + 1, files[worker_index]))


def _check_window_workers(active):
    for process in active:
        if process.exitcode is not None:
            raise RuntimeError(
                f"CSV reader worker exited unexpectedly (name={process.name}, "
                f"exitcode={process.exitcode}). Spawn workers must be able to import the task module."
            )


def _stop_window_workers(stop, active, jobs, results):
    # Also runs if parsing, the consumer, or startup fails. Timed waits and
    # the shared stop flag release producers blocked on bounded queues.
    stop.set()
    for process in active:
        if process.pid is not None:
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.0)
    for channel in (jobs, results):
        channel.cancel_join_thread()
        channel.close()


def _iter_parallel_window_files(files, workers, options, windows, on_wait):
    """Consume compact chunks as ready; the caller restores file/row order.

    At most workers file jobs are active, and at most workers compact results
    are queued in total. Completed arrays go straight to the caller's retained
    data; only their block references are sorted before final concatenation.
    No raw-frame IPC, unbounded executor prefetch or temporary spill is used.
    """
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    active = []
    jobs = context.Queue(maxsize=workers)
    results = context.Queue(maxsize=workers)
    try:
        _spawn_window_workers(active, context, files, jobs, results, stop, options, windows, workers)
        active_files = set(range(1, workers + 1))
        next_index = workers
        finished = 0
        while finished < len(files):
            _check_window_workers(active)
            try:
                kind, file_number, payload = results.get(timeout=1.0)
            except queue.Empty:
                pending_file = min(active_files)
                on_wait(pending_file, files[pending_file - 1])
                continue
            if file_number not in active_files:
                raise RuntimeError(f"CSV reader returned an inactive file: {file_number}")
            file_path = files[file_number - 1]
            if kind == "chunk":
                yield file_number, file_path, payload
            elif kind == "finished":
                finished += 1
                active_files.remove(file_number)
                yield file_number, file_path, None
                if next_index < len(files):
                    jobs.put((next_index + 1, files[next_index]))
                    active_files.add(next_index + 1)
                    next_index += 1
            else:
                error_type, message = payload
                error = ValueError if error_type == "ValueError" else RuntimeError
                raise error(f"CSV reader failed in {file_path}: {error_type}: {message}")
    finally:
        _stop_window_workers(stop, active, jobs, results)


def _request_limit(value):
    """Validate a numeric ceiling that can safely pass through float64."""
    try:
        limit = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("max_forecast_request must be a positive finite number") from exc
    if not np.isfinite(limit) or limit <= 0 or limit > SAFE_INT64_FLOAT_MAX:
        raise ValueError(
            "max_forecast_request must be positive, finite and <= "
            f"{SAFE_INT64_FLOAT_MAX:.0f}"
        )
    return limit


def _float_vector(values, name):
    if isinstance(values, pd.Series):
        series = values
    else:
        array = np.asarray(values)
        if array.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional vector")
        series = pd.Series(array)
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.to_numpy(dtype=np.float64, na_value=np.nan)


def _scalar_fallback(fallback):
    try:
        fallback_value = float(fallback)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("fallback must be finite and nonnegative") from exc
    if not np.isfinite(fallback_value) or fallback_value < 0:
        raise ValueError("fallback must be finite and nonnegative")
    return fallback_value


def _vector_fallback(fallback, source, values):
    if isinstance(fallback, pd.Series):
        fallback = fallback.reindex(source.index)
    replacements = _float_vector(fallback, "fallback")
    if len(replacements) != len(values):
        raise ValueError("fallback must have the same length as predictions")
    if not np.all(np.isfinite(replacements)) or np.any(replacements < 0):
        raise ValueError("fallback must be finite and nonnegative")
    return replacements


def safe_request_counts(predictions, fallback, max_request=SAFE_INT64_FLOAT_MAX):
    """Return safe nullable Int64 counts and explicit correction statistics.

    NaN/Inf values use ``fallback``; negatives become zero; finite values above
    the configured ceiling are capped. Rounding occurs before the final bound
    check. The default ceiling is the largest float64 strictly below 2**63,
    because converting int64.max to float64 rounds UP to the invalid 2**63.

    ``fallback`` is a finite, nonnegative scalar or a vector aligned with the
    predictions. If both arguments are Series, fallback is aligned by index.
    The returned Series preserves the predictions' index and name.
    """
    limit = _request_limit(max_request)
    source = predictions if isinstance(predictions, pd.Series) else pd.Series(predictions)
    values = _float_vector(source, "predictions").copy()
    if np.isscalar(fallback):
        # A scalar fallback need not occupy another full forecast-sized array.
        replacements = _scalar_fallback(fallback)
    else:
        replacements = _vector_fallback(fallback, source, values)

    finite = np.isfinite(values)
    invalid = ~finite
    negative = finite & (values < 0)
    excessive = finite & (values > limit)
    values[invalid] = replacements if np.isscalar(replacements) else replacements[invalid]
    # Applying bounds to fallback values is intentional and reported below.
    excessive_after_fallback = values > limit
    # values owns a copy, so bounds/rounding can reuse its storage without
    # allocating three more forecast-sized floating-point arrays.
    np.clip(values, 0.0, limit, out=values)
    np.rint(values, out=values)
    # A nonintegral user ceiling must still be obeyed by the integer output.
    integer_limit = np.floor(limit)
    np.clip(values, 0.0, integer_limit, out=values)
    if not np.all(np.isfinite(values)):
        raise ValueError("Request-count sanitization produced nonfinite values")
    # No float cast reaches this point until finiteness and bounds are checked.
    counts = values.astype(np.int64)
    result = pd.Series(pd.array(counts, dtype="Int64"), index=source.index, name=source.name)
    clipped = excessive | excessive_after_fallback
    corrected = invalid | negative | clipped
    stats = {
        "total_count": int(len(values)),
        "invalid_count": int(invalid.sum()),
        "negative_count": int(negative.sum()),
        "clipped_count": int(clipped.sum()),
        "corrected_count": int(corrected.sum()),
    }
    return result, stats


def _append_retained(retained_dict, route, name, item):
    """Append to retained_dict[route][name] with explicit key checks."""
    route_dict = retained_dict.get(route)
    if route_dict is None:
        raise KeyError(f"Route '{route}' not found in retained dictionary")
    target_list = route_dict.get(name)
    if target_list is None:
        raise KeyError(f"Name '{name}' not found in route '{route}'")
    target_list.append(item)


def _merge_chunk_diagnostics(diagnostics, chunk_info):
    for name in (
        "input_rows", "malformed_rows", "missing_adv_type_rows",
        "train_rows", "source_rows", "future_metadata_rows", "outside_window_rows",
    ):
        diagnostics[name] += chunk_info[name]
    for label, count in chunk_info["date_counts"].items():
        diagnostics["date_counts"][label] = diagnostics["date_counts"].get(label, 0) + count
    if chunk_info["date_min"] is not None:
        local_min, local_max = chunk_info["date_min"], chunk_info["date_max"]
        diagnostics["date_min"] = min(diagnostics["date_min"] or local_min, local_min)
        diagnostics["date_max"] = max(diagnostics["date_max"] or local_max, local_max)


def _merge_chunk_samples(diagnostics, chunk_info, sample_blocks, order, file_path):
    for name in ("column_id_samples", "malformed_id_samples"):
        if chunk_info[name]:
            blocks = sample_blocks[name]
            blocks[order] = chunk_info[name]
            samples = []
            for block_order in sorted(blocks):
                if len(samples) >= 5:
                    del blocks[block_order]
                else:
                    samples.extend(blocks[block_order][:5 - len(samples)])
            changed = samples != diagnostics[name]
            diagnostics[name] = samples
            if name == "malformed_id_samples" and changed:
                logging.warning(
                    "Malformed column_id examples: path=%s, samples=%r; accepted schemas: "
                    "slot#adv_type#YYYYMMDD[#date_type] or slot#YYYYMMDD#date_type",
                    file_path, diagnostics[name],
                )


def _merge_chunk_categories(payload, encoders, retained, order):
    mappings = {}
    for name, unique in payload["categories"].items():
        dictionary = encoders[name]
        codes = np.empty(len(unique), dtype=np.int32)
        for index, value in enumerate(unique):
            if value not in dictionary:
                if len(dictionary) >= np.iinfo(np.int32).max:
                    raise ValueError(f"Too many distinct input values for {name}")
                dictionary[value] = len(dictionary)
            codes[index] = dictionary[value]
        mappings[name] = codes
    for route, columns in payload["routes"].items():
        for name, values in columns.items():
            if name in encoders:
                present = values >= 0
                values[present] = mappings[name][values[present]]
            _append_retained(retained, route, name, (order, values))


def _merge_window_chunk(payload, file_path, diagnostics, sample_blocks, encoders, retained):
    chunk_info = payload["diagnostics"]
    order = payload["order"]
    _merge_chunk_diagnostics(diagnostics, chunk_info)
    _merge_chunk_samples(diagnostics, chunk_info, sample_blocks, order, file_path)
    _merge_chunk_categories(payload, encoders, retained, order)


def _materialize_route(retained, encoders, category_maps, route):
    columns = retained.pop(route)
    result = {}
    for name in list(columns):
        pieces = columns.pop(name)
        dtype = "datetime64[ns]" if name == "date" else (np.int32 if name in encoders else np.float64)
        # Only references are sorted: restore exact source file/row
        # order without sorting or aggregating individual components.
        pieces.sort(key=lambda piece: piece[0])
        values = np.concatenate([piece[1] for piece in pieces]) if pieces else np.empty(0, dtype=dtype)
        del pieces
        if name in encoders:
            categories, recode = category_maps[name]
            present = values >= 0
            values[present] = recode[values[present]]
            result[name] = pd.Categorical.from_codes(values, categories=categories)
        else:
            result[name] = values
    return pd.DataFrame(result, copy=False)


def _window_read_diagnostics(files, chunk_size, workers, train_start, train_end,
                             forecast_start, future_end, learner, source_available,
                             source_disabled_reason):
    return {
        "input_rows": 0, "malformed_rows": 0,
        "missing_adv_type_rows": 0,
        "date_min": None, "date_max": None,
        "date_counts": {}, "column_id_samples": [],
        "malformed_id_samples": [],
        "train_rows": 0, "source_rows": 0,
        "future_metadata_rows": 0,
        "outside_window_rows": 0,
        "file_count": len(files),
        "read_chunk_size": chunk_size,
        "read_workers": workers,
        "read_backend": "process" if workers > 1 else "sequential",
        "source_disabled_reason": source_disabled_reason,
        "train_start": train_start.strftime("%Y%m%d"),
        "train_end": train_end.strftime("%Y%m%d"),
        "forecast_start": forecast_start.strftime("%Y%m%d"),
        "forecast_end": future_end.strftime("%Y%m%d"),
        "source_start": learner.source_start.strftime("%Y%m%d"),
        "source_end": learner.source_end.strftime("%Y%m%d"),
    }


def _empty_window_storage(history_columns, future_columns):
    retained = {
        "train": {name: [] for name in history_columns},
        "source": {name: [] for name in history_columns},
        "future": {name: [] for name in future_columns},
    }
    encoders = {name: {} for name in ("slot_id_norm", "adv_type_norm", "week_day")}
    sample_blocks = {name: {} for name in ("column_id_samples", "malformed_id_samples")}
    return retained, encoders, sample_blocks


def check_data_path(data_path):
    if not data_path:
        raise ValueError("cfg.data_path is required")
    if os.path.isfile(data_path):
        files = [data_path]
    else:
        files = sorted(glob.glob(os.path.join(data_path, "**", "*.csv"), recursive=True))
    return files


def check_train_path(explicit, train_path):
    if explicit is not None:
        train_p = Path(train_path).resolve()
        val_p = Path(explicit).resolve()

        # 逻辑表达非常直观，没有任何复杂嵌套表达式
        if val_p in train_p.parents or val_p == train_p:
            raise ValueError("Validation path must not equal or contain the training input path")


def is_path_outside_dir(target_path: str, base_dir_real: str) -> bool:
    target_real = os.path.realpath(target_path)
    # 计算公共前缀目录
    common_prefix = os.path.commonpath([target_real, base_dir_real])
    # 如果公共前缀不等于基准目录，说明 target_path 在基准目录之外
    return common_prefix != base_dir_real


def _build_category_maps(encoders):
    """Lexical category order; missing categories keep their -1 sentinel."""
    category_maps = {}
    for name, dictionary in encoders.items():
        old_categories = np.asarray(list(dictionary), dtype=object)
        order = np.argsort(old_categories)
        recode = np.empty(len(order), dtype=np.int32)
        recode[order] = np.arange(len(order), dtype=np.int32)
        category_maps[name] = (old_categories[order], recode)
    return category_maps


class RequestForecastIOMixin:
    """Input parsing and forecast publication shared by the task.

    Validation files supply slot membership only; their request counts
    are never read or used to compute forecasts.
    """

    INPUT_COLUMNS = {
        "column_id", "week_day", "actual_requset_num", "base_imp_num",
        "fill_rate_use", "show_rate_use", "base_request_num",
    }

    NUMERIC_COLUMNS = (
        "base_imp_num", "fill_rate_use", "show_rate_use", "base_request_num",
    )

    FINAL_COLUMNS = [
        "slot_id", "week_day", "adv_type", "base_imp_num", "fill_rate_use",
        "show_rate_use", "base_request_num", "predict_day", "forcast_requset_num",
    ]

    @staticmethod
    def _strip_array_string(series):
        """Vectorized scalar parsing: '[87.0]' -> '87.0'."""
        return series.astype("string").str.strip().str.strip("[]").str.strip()

    @classmethod
    def to_number_vectorized(cls, series):
        if pd.api.types.is_numeric_dtype(series.dtype):
            # The streaming reader already parsed retained numeric columns.
            # Do not stringify tens of millions of numeric values a second time.
            return pd.Series(series.to_numpy(dtype=np.float64, na_value=np.nan), index=series.index)
        numeric = pd.to_numeric(cls._strip_array_string(series), errors="coerce")
        return pd.Series(
            numeric.to_numpy(dtype=np.float64, na_value=np.nan),
            index=series.index,
        )

    @staticmethod
    def parse_date(series):
        return pd.to_datetime(series, format="%Y%m%d", errors="coerce").dt.normalize()

    @staticmethod
    def split_column_id(series):
        """Normalize supported mixed IDs into slot/advertising-type/date.

        Accept slot#type#date, slot#type#date#date_type, and
        slot#date#date_type. In the last schema the advertising type is
        genuinely missing, not the date or the date-type label. Prefer the
        typed schema when the third field itself has an eight-digit date
        shape, so an eight-digit advertising type is not silently shifted.
        Calendar validity is checked by the caller after normalization.
        """
        parts = (
            series.astype("string").str.strip()
            .str.split("#", n=3, expand=True)
            .reindex(columns=range(4))
        )
        second = parts[1].astype("string").str.strip()
        third = parts[2].astype("string").str.strip()
        without_type = (
                second.str.fullmatch(r"[0-9]{8}", na=False)
                & ~third.str.fullmatch(r"[0-9]{8}", na=False)
                & third.notna() & third.ne("") & parts[3].isna()
        ).fillna(False)
        result = parts.reindex(columns=range(3)).copy()
        if without_type.any():
            result.loc[without_type, 2] = second.loc[without_type]
            result.loc[without_type, 1] = pd.NA
        return result

    def _read_input_windows(self, forecast_start):
        """Read bounded CSV chunks, optionally in ordered worker processes.

        Dates come from the supported column_id schemas via split_column_id.
        Retained rows keep file/row order, including duplicates and invalid
        request components. Daily validity and summation happen downstream,
        preserving the original aggregation and floating-point order.
        """
        data_path = self.cfg.get("data_path")
        files = check_data_path(data_path)
        valid_path = getattr(self, "_valid_data_path", None)
        if valid_path is not None:
            valid_real = os.path.realpath(valid_path)
            files = [
                path
                for path in files
                if is_path_outside_dir(path, valid_real)
            ]
        if not files:
            raise ValueError(f"No CSV files found under data_path: {data_path}")
        self._input_csv_files = list(files)
        chunk_size = self._positive_integer(self.predict_cfg.get("read_chunk_size", 200000), 200000)
        workers = min(self._positive_integer(self.predict_cfg.get("read_workers", 1), 1), len(files))
        train_start = forecast_start - pd.Timedelta(days=self.TRAIN_DAYS)
        train_end = forecast_start - pd.Timedelta(days=1)
        future_end = forecast_start + pd.Timedelta(days=self.FORECAST_DAYS - 1)
        learner = self._promotion
        # Prior-year input is retained only when promotion learning needs it.
        source_available = bool(learner.enabled and learner.source_end < train_start)
        if not learner.enabled:
            source_disabled_reason = "promotion_disabled"
        elif not source_available:
            source_disabled_reason = "source_window_not_before_training"
        else:
            source_disabled_reason = ""
        diagnostics = _window_read_diagnostics(
            files, chunk_size, workers, train_start, train_end,
            forecast_start, future_end, learner, source_available, source_disabled_reason,
        )
        history_columns = ["date", "slot_id_norm", "adv_type_norm", "actual_requset_num"]
        future_columns = ["date", "slot_id_norm", "adv_type_norm", "week_day", *self.NUMERIC_COLUMNS]
        # Dictionaries contain one Python string per distinct value, not per
        # row. Large retained columns consist of int32 codes and float64 data.
        retained, encoders, sample_blocks = _empty_window_storage(history_columns, future_columns)

        def merge_chunk(payload, file_path):
            _merge_window_chunk(payload, file_path, diagnostics, sample_blocks, encoders, retained)

        started = time.perf_counter()
        logging.info(
            "CSV streaming read started: files=%d, workers=%d, backend=%s, "
            "chunk_rows=%d, train=%s..%s, "
            "forecast=%s..%s, promotion_source=%s..%s, source_disabled_reason=%s",
            len(files), workers, diagnostics["read_backend"], chunk_size,
            diagnostics["train_start"], diagnostics["train_end"],
            diagnostics["forecast_start"], diagnostics["forecast_end"],
            diagnostics["source_start"], diagnostics["source_end"], source_disabled_reason or "none",
        )

        options = {"delimiter": self.predict_cfg.get("delimiter", ";"), "chunk_size": chunk_size}
        windows = {
            "train_start": train_start, "train_end": train_end,
            "forecast_start": forecast_start, "forecast_end": future_end,
            "source_start": learner.source_start, "source_end": learner.source_end,
            "source_available": source_available,
        }
        self._drain_window_files(files, workers, options, windows, diagnostics, started, merge_chunk)

        # Lexical category order preserves the ordering of string-based pivots
        # and output slot IDs. Missing categories keep their -1 sentinel.
        category_maps = _build_category_maps(encoders)

        train_x = _materialize_route(retained, encoders, category_maps, "train")
        source_x = _materialize_route(retained, encoders, category_maps, "source")
        future_x = _materialize_route(retained, encoders, category_maps, "future")
        diagnostics["date_counts"] = dict(sorted(diagnostics["date_counts"].items()))
        diagnostics["read_elapsed_seconds"] = time.perf_counter() - started
        logging.info(
            "CSV streaming read finished: "
            "files=%d, workers=%d, backend=%s, input_rows=%d, train_rows=%d, source_rows=%d, "
            "future_metadata_rows=%d, malformed_rows=%d, missing_adv_type_rows=%d, "
            "actual_dates=%s..%s, elapsed=%.3fs, "
            "column_id_samples=%r, malformed_id_samples=%r",
            len(files), workers, diagnostics["read_backend"],
            diagnostics["input_rows"], diagnostics["train_rows"], diagnostics["source_rows"],
            diagnostics["future_metadata_rows"], diagnostics["malformed_rows"], diagnostics["missing_adv_type_rows"],
            diagnostics["date_min"], diagnostics["date_max"], diagnostics["read_elapsed_seconds"],
            diagnostics["column_id_samples"], diagnostics["malformed_id_samples"],
        )
        return train_x, source_x, future_x, diagnostics

    def _drain_window_files(self, files, workers, options, windows, diagnostics, started, merge_chunk):
        """Read every file sequentially or through ordered worker processes."""
        last_log = started

        def report(file_number, file_path, finished=False):
            nonlocal last_log
            now = time.perf_counter()
            if finished or now - last_log >= 5.0:
                kept = (diagnostics["train_rows"]
                        + diagnostics["source_rows"]
                        + diagnostics["future_metadata_rows"])
                logging.info(
                    "CSV streaming progress: file=%d/%d, input_rows=%d, kept_rows=%d, "
                    "train_rows=%d, source_rows=%d, future_metadata_rows=%d, malformed_rows=%d, "
                    "actual_dates=%s..%s, elapsed=%.3fs, path=%s",
                    file_number, len(files), diagnostics["input_rows"], kept,
                    diagnostics["train_rows"], diagnostics["source_rows"], diagnostics["future_metadata_rows"],
                    diagnostics["malformed_rows"], diagnostics["date_min"], diagnostics["date_max"],
                    now - started, file_path,
                )
                last_log = now

        if workers == 1:
            # This path creates no processes and needs no spawn entry guard.
            for file_number, file_path in enumerate(files, 1):
                for chunk_number, payload in enumerate(_iter_window_file(file_path, options, windows)):
                    payload["order"] = (file_number, chunk_number)
                    merge_chunk(payload, file_path)
                    report(file_number, file_path)
                report(file_number, file_path, finished=True)
            return
        logging.info(
            "CSV process readers use at most read_workers queued compact chunks in total; "
            "active raw chunks and all retained numeric rows also occupy memory"
        )
        iterator = _iter_parallel_window_files(files, workers, options, windows, report)
        try:
            for file_number, file_path, payload in iterator:
                if payload is None:
                    report(file_number, file_path, finished=True)
                else:
                    merge_chunk(payload, file_path)
                    report(file_number, file_path)
        finally:
            # Close the generator even when parent-side merging fails.
            iterator.close()

    @staticmethod
    def _format_days(date_series):
        """Format each distinct date once, then reuse its label across slots."""
        if date_series.empty:
            return date_series.dt.strftime("%Y%m%d")
        unique_dates = pd.DatetimeIndex(date_series.unique())
        labels = pd.Series(unique_dates.strftime("%Y%m%d"), index=unique_dates)
        return date_series.map(labels)

    @staticmethod
    def _week_day(date_series):
        if date_series.empty:
            return (date_series.dt.dayofweek + 1).astype("string")
        unique_dates = pd.DatetimeIndex(date_series.unique())
        # Going through a Series preserves the previous nullable-string and
        # NaT behavior, including dates with timezone-aware dtypes.
        labels = (pd.Series(unique_dates).dt.dayofweek + 1).astype("string")
        labels.index = unique_dates
        return date_series.map(labels)

    @staticmethod
    def _scan_valid_path_config(predict_cfg, cfg):
        for config in (predict_cfg, cfg):
            for key in ("valid_data_path", "valid_path"):
                value = config.get(key)
                if value is not None and str(value).strip():
                    return os.path.abspath(os.fspath(value))
        return None

    @staticmethod
    def _valid_candidate_dirs(train_directory):
        if os.path.basename(train_directory).lower() == "train":
            return [os.path.join(os.path.dirname(train_directory), "valid")]
        return [os.path.join(train_directory, "valid"),
                os.path.join(os.path.dirname(train_directory), "valid")]

    def _resolve_validation_path(self):
        """Locate holdout data and exclude it from recursive training reads."""
        explicit = self._scan_valid_path_config(self.predict_cfg, self.cfg)
        train_path = self.cfg.get("data_path")
        if not train_path:
            raise ValueError("cfg.data_path is required")
        train_path = os.path.abspath(os.fspath(train_path))
        train_directory = os.path.dirname(train_path) if os.path.isfile(train_path) else train_path
        check_train_path(explicit, train_path)
        if explicit is not None:
            return explicit
        candidates = self._valid_candidate_dirs(train_directory)
        return next((path for path in candidates if os.path.isdir(path)), None)

    def _valid_membership_files(self):
        """Locate required whitelist input without inspecting its request columns."""
        path = getattr(self, "_valid_data_path", None)
        if path is None:
            raise ValueError(
                "Validation input is required for forecast slot selection; "
                "configure valid_path or valid_data_path"
            )
        if not os.path.exists(path):
            raise ValueError(f"Validation input for forecast slot selection does not exist: {path}")
        if os.path.isfile(path):
            files = [path]
        else:
            files = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True))
        if len(files) == 0:
            raise ValueError(f"No validation CSV files found for forecast slot selection: {path}")
        return files

    def _read_valid_slot_membership(self):
        """Collect the fixed forecast whitelist from column_id across all valid dates.

        Use the previous parsed slot/date membership rule, including slots with
        unusable or absent request counts. No actual or baseline columns are
        loaded, no date-level join is performed and no metrics are calculated.
        """
        started = time.perf_counter()
        files = self._valid_membership_files()
        chunk_size = self._positive_integer(
            self.predict_cfg.get("validation_chunk_size", 250000), 250000,
        )
        delimiter = self.predict_cfg.get(
            "validation_delimiter", self.predict_cfg.get("delimiter", ";"),
        )
        membership = set()
        dataset_dates = set()
        diagnostics = {"status": "ok", "files": len(files), "input_rows": 0, "malformed_rows": 0}
        for file_path in files:
            with pd.read_csv(
                file_path, sep=delimiter, dtype=str, na_filter=False,
                usecols=lambda name: str(name).strip() == "column_id", chunksize=chunk_size,
            ) as reader:
                for frame in reader:
                    frame = frame.rename(columns=lambda name: str(name).strip())
                    if "column_id" not in frame.columns:
                        raise ValueError(f"Missing forecast slot-selection column in {file_path}: column_id")
                    diagnostics["input_rows"] += len(frame)
                    parts = self.split_column_id(frame["column_id"])
                    slots = parts[0].astype("string").str.strip()
                    labels = parts[2].astype("string").str.strip()
                    dates = self.parse_date(labels.where(labels.str.fullmatch(r"\d{8}", na=False)))
                    valid_key = slots.notna() & slots.ne("") & dates.notna()
                    diagnostics["malformed_rows"] += int((~valid_key).sum())
                    membership.update(slots.loc[valid_key].unique())
                    dataset_dates.update(dates.loc[valid_key].unique())
        self._valid_slot_membership = pd.Index(sorted(membership), dtype=object)
        ordered_dates = pd.DatetimeIndex(list(dataset_dates)).sort_values()
        diagnostics.update(
            valid_membership_slots=len(self._valid_slot_membership),
            dataset_start=ordered_dates[0].strftime("%Y%m%d") if len(ordered_dates) > 0 else None,
            dataset_end=ordered_dates[-1].strftime("%Y%m%d") if len(ordered_dates) > 0 else None,
            dataset_days=len(ordered_dates),
            elapsed=time.perf_counter() - started,
        )
        return self._valid_slot_membership, diagnostics

    def _forecast_shard_max_bytes(self):
        """Validate the size before reading the potentially large input."""
        configured = self.predict_cfg.get("forecast_shard_size_mb", 500)
        message = "predict.forecast_shard_size_mb must be finite and positive (decimal MB), at least 1 byte"
        if isinstance(configured, (bool, np.bool_)):
            raise ValueError(message)
        try:
            size_mb = float(configured)
            size_bytes = size_mb * 1_000_000
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(message) from exc
        if not np.isfinite(size_bytes) or size_bytes < 1:
            raise ValueError(message)
        return int(size_bytes)

    @staticmethod
    def _write_forecast_csv(frame, output_path, max_bytes, delimiter=","):
        directory, stem, owned_name = _validate_forecast_csv_config(output_path, max_bytes)
        os.makedirs(directory, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{stem}_", dir=directory) as staging:
            sink = _ForecastShardSink(staging, int(max_bytes))
            try:
                with np.errstate(invalid="ignore"):
                    frame.to_csv(
                        sink, index=False, header=False, encoding="utf-8", sep=delimiter,
                    )
            finally:
                sink.close()
            if sum(shard["rows"] for shard in sink.shards) != len(frame):
                raise RuntimeError("Forecast CSV writer did not emit "
                                   "one complete record per row;"
                                   " previous files preserved")
            multiple = len(sink.shards) > 1
            output_shards = [
                {
                    "path": os.path.join(directory, f"{stem}_part{index:05d}.csv")
                    if multiple else output_path,
                    "rows": shard["rows"], "size_bytes": shard["size_bytes"],
                }
                for index, shard in enumerate(sink.shards, 1)
            ]
            # Move only matching prior outputs into the staging directory.
            # They remain available for rollback until every new part is in
            # place. No source/other-date/report/unrelated file is touched.
            _publish_forecast_shards(directory, staging, owned_name, sink.shards, output_shards)
        output_paths = [shard["path"] for shard in output_shards]
        for index, shard in enumerate(output_shards, 1):
            logging.info(
                "Request forecast shard saved: part=%d/%d, rows=%d, bytes=%d, path=%s",
                index, len(output_shards), shard["rows"], shard["size_bytes"], shard["path"],
            )
        return {
            "output_path": directory if multiple else output_path,
            "output_paths": output_paths,
            "output_shards": output_shards,
            "output_shard_count": len(output_shards),
            "output_total_bytes": sum(shard["size_bytes"] for shard in output_shards),
            "output_shard_max_bytes": int(max_bytes),
        }


class RequestForecastTask(RequestForecastIOMixin, AbstractTask):
    """Predict 63 days from 35 calendar days; output only forecast CSV shards.

    Valid supplies a fixed slot whitelist only. Its request counts never
    enter fitting, tuning or evaluation. Original production field spellings
    and prior-year promotion learning are retained.
    """
    TRAIN_DAYS = 35
    FORECAST_DAYS = 63

    def __init__(self, cfg):
        self._cfg_template = deepcopy(cfg)
        self.cfg = deepcopy(self._cfg_template)
        self.predict_cfg = self.cfg.get("predict", {})
        self.step = "request_forecast"
        self.result = None


    @staticmethod
    def _positive_integer(value, default):
        try:
            return max(1, int(value))
        except (TypeError, ValueError, OverflowError):
            return default


    def _config_integer(self, name, default, *aliases):
        for key in (name, *aliases):
            if key in self.predict_cfg:
                return self._positive_integer(self.predict_cfg[key], default)
        return default


    def _compute_backend(self):
        backend = str(self.predict_cfg.get("compute_backend", "auto")).strip().lower()
        if backend not in {"auto", "cpu", "gpu"}:
            raise ValueError("cfg.predict.compute_backend must be 'auto', 'cpu', or 'gpu'")
        return backend


    @staticmethod
    def _parse_bool(value, name):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes", "on"}:
                return True
            if normalized in {"false", "0", "no", "off"}:
                return False
        raise ValueError(f"{name} must be a boolean or true/false string")


    def _resolve_task_dates(self):
        """Resolve fresh path copies and the forecast window from the task date."""
        try:
            date = gv.MTP_TASK_CONFIG.date
        except AttributeError as exc:
            raise ValueError("gv.MTP_TASK_CONFIG.date is required (YYYYMMDD)") from exc
        date = str(date).strip()
        if not re.fullmatch(r"[0-9]{8}", date):
            raise ValueError("gv.MTP_TASK_CONFIG.date must be YYYYMMDD, got {!r}".format(date))
        try:
            period_date = pd.to_datetime(date, format="%Y%m%d", errors="raise").normalize()
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid gv.MTP_TASK_CONFIG.date: {!r}".format(date)) from exc

        # Rebuild from the original template so a second run with another date
        # does not retain paths substituted during the preceding run.
        self.cfg = deepcopy(self._cfg_template)
        self.predict_cfg = self.cfg.setdefault("predict", {})
        for config in (self.cfg, self.predict_cfg):
            for key in ("data_path", "valid_path", "valid_data_path", "save_dir"):
                value = config.get(key)
                if value is not None:
                    config[key] = os.fspath(value).replace("#period_date_placeholder", date)

        forecast_start = period_date + pd.Timedelta(days=1)
        forecast_label = forecast_start.strftime("%Y%m%d")
        previous = self.predict_cfg.get("forecast_start")
        if previous is not None and str(previous).strip() != forecast_label:
            logging.warning(
                "Ignoring cfg.predict.forecast_start=%s; task date %s sets forecast_start=%s",
                previous, date, forecast_label,
            )
        self.predict_cfg["forecast_start"] = forecast_label
        self._period_date = period_date
        logging.info(
            "Request forecast dates: task_date=%s, train=%s..%s, forecast=%s..%s",
            date, (forecast_start - pd.Timedelta(days=self.TRAIN_DAYS)).strftime("%Y%m%d"),
            date, forecast_label,
            (period_date + pd.Timedelta(days=self.FORECAST_DAYS)).strftime("%Y%m%d"),
        )
        logging.info(
            "Resolved request paths: data_path=%s, save_dir=%s",
            self.cfg.get("data_path"), self.cfg.get("save_dir"),
        )
        return forecast_start


    @staticmethod
    def _plain_slot_index(index):
        """Align per-slot results by labels, not pandas categorical code widths.

        Different observed subsets can use int8/int16/int32 category codes.
        Some pandas releases cannot safely reindex between those subsets.
        Convert only the small aggregated index; large row columns keep their
        categorical storage and original missing-value semantics.
        """
        return pd.Index(index.to_numpy(dtype=object, copy=False), dtype=object, name=index.name)


    @classmethod
    def _promotion_type_info(cls, frame):
        """Separate genuinely absent types from ambiguous type histories.

        All-missing types may learn same-slot evidence. Multiple identities,
        including a mixture of missing and known values, retain the previous
        conservative exclusion instead of becoming an unknown-type fallback.
        """
        grouped = frame.groupby("slot_id_norm", sort=False, observed=True)["adv_type_norm"]
        types = grouped.first()
        counts = grouped.nunique(dropna=False)
        types.index = cls._plain_slot_index(types.index)
        counts.index = cls._plain_slot_index(counts.index)
        return types.where(counts.eq(1)), counts.index[counts.gt(1)]


    def _current_promotion_conflicts(self, slot_ids):
        """Select only this batch's ambiguous identities using a cached index."""
        conflicts = getattr(self, "_promotion_current_type_conflicts", None)
        if conflicts is None or len(conflicts) == 0:
            return ()
        slots = np.asarray(slot_ids, dtype=object)
        return slots[conflicts.get_indexer(slots) >= 0]


    def _learn_promotion(self, parsed, train_start):
        """Read last year's data separately; it never supplies current history.

        Keep the same daily aggregation contract as the 35-day input: one bad
        component invalidates the entire slot/day, real zeros remain observed,
        and records of different advertising types are summed by slot/day.
        Mixed types cannot donate or inherit a type-specific multiplier.
        """
        learner = self._promotion
        empty = pd.DataFrame(columns=["date", "slot_id_norm", "actual_request"])
        if not learner.enabled or learner.source_end >= train_start:
            # The whole reference window must precede the current 35 days.
            # Do not even parse unavailable reference counts during a backtest.
            learner.fit(empty, pd.Series(dtype="string"))
            logging.info("Promotion learning: %s", learner.summary)
            return
        started = time.perf_counter()
        source = parsed.loc[
            parsed["date"].between(learner.source_start, learner.source_end),
            ["date", "slot_id_norm", "adv_type_norm", "actual_requset_num"],
        ].copy()
        source["actual_request"] = self.to_number_vectorized(source["actual_requset_num"])
        good = np.isfinite(source["actual_request"]
                           .to_numpy(dtype=np.float64)) & source["actual_request"].ge(0).to_numpy()
        source["invalid"] = ~good
        source.loc[~good, "actual_request"] = np.nan
        with np.errstate(over="ignore", invalid="ignore"):
            daily = source.groupby(["date", "slot_id_norm"], sort=False, observed=True, as_index=False).agg(
                actual_request=("actual_request", "sum"), invalid=("invalid", "max"),
            )
        usable = ~daily["invalid"] & np.isfinite(daily["actual_request"].to_numpy(dtype=np.float64))
        learned_history = daily.loc[usable, ["date", "slot_id_norm", "actual_request"]].copy()
        types, conflicting_slots = self._promotion_type_info(source)
        source_diagnostics = {
            "source_rows": int(len(source)),
            "invalid_component_rows": int((~good).sum()),
            "excluded_slot_days": int((~usable).sum()),
        }
        # The learner builds a numeric date matrix. Release the large source
        # string frame and redundant aggregates before that allocation.
        del source, daily, good, usable
        learner.fit(learned_history, types, conflicting_slots=conflicting_slots)
        learner.summary.update(source_diagnostics)
        logging.info("Promotion learning finished: %s; elapsed=%.3fs",
                     learner.summary, time.perf_counter() - started)


    def _prepare_windows(self, train_x, source_x, future_x, input_diagnostics, forecast_start):
        """Aggregate compact windows using the original component/day rules."""
        start = time.perf_counter()
        train_start = forecast_start - pd.Timedelta(days=self.TRAIN_DAYS)
        train_end = forecast_start - pd.Timedelta(days=1)
        malformed_count = int(input_diagnostics.get("malformed_rows", 0))
        self._input_diagnostics = dict(input_diagnostics)
        if train_x.empty:
            logging.error("No training rows matched: %s", input_diagnostics)
            raise ValueError(
                "No training rows matched task_date={}; expected {}..{}. "
                "Parsed input date range={}..{}; input_rows={}; malformed_rows={}; "
                "column_id_samples={!r}; malformed_id_samples={!r}. "
                "Expected column_id=<slot_id>#<adv_type>#<YYYYMMDD>[#<date_type>] "
                "or <slot_id>#<YYYYMMDD>#<date_type>. "
                "Check the actual input dates and gv.MTP_TASK_CONFIG.date; "
                "the task date is not inferred from CSV contents.".format(
                    train_end.strftime("%Y%m%d"), train_start.strftime("%Y%m%d"), train_end.strftime("%Y%m%d"),
                    input_diagnostics.get("date_min"), input_diagnostics.get("date_max"),
                    input_diagnostics.get("input_rows"), malformed_count,
                    input_diagnostics.get("column_id_samples", []), input_diagnostics.get("malformed_id_samples", []),
                )
            )
        logging.info("Window preprocessing started: "
                     "train_rows=%d, source_rows=%d, future_rows=%d",
                     len(train_x), len(source_x), len(future_x))
        # The source-year branch never supplies current history or candidates.
        self._learn_promotion(source_x, train_start)
        del source_x
        logging.info("Current training aggregation started: rows=%d", len(train_x))
        (self._promotion_current_types,
         self._promotion_current_type_conflicts) = self._promotion_type_info(train_x)
        logging.info(
            "Promotion current type routing: known_type_slots=%d, missing_or_ambiguous_type_slots=%d, "
            "ambiguous_slots=%d; pure missing types may use same-slot history only",
            int(self._promotion_current_types.notna().sum()),
            int(self._promotion_current_types.isna().sum()),
            len(self._promotion_current_type_conflicts),
        )
        _, invalid_actual, negative_count, history_source = self._build_input_stats(train_x)
        if invalid_actual:
            logging.warning("Unusable training request components: "
                            "rows=%d; excluding their entire slot/day", invalid_actual)
        # A slot with at most one nonmissing adv_type cannot have an ambiguous
        # day. Restrict the much larger slot/day grouping to changing slots;
        # nunique keeps its original dropna=True behavior in both stages.
        ambiguous_count = self._count_ambiguous_adv_types(train_x)
        if ambiguous_count:
            logging.warning(
                "Multiple adv_type values for the same slot/day: groups=%d; "
                "preserving existing slot/day sum aggregation",
                ambiguous_count,
            )
        # An overflowing grouped sum is removed explicitly after aggregation.
        history, bad_aggregates, aggregate_finite = self._aggregate_history(history_source)
        if bad_aggregates:
            logging.warning("Dropping nonfinite slot/day aggregate requests: count=%d", bad_aggregates)
        if bad_aggregates:
            history = history.loc[aggregate_finite].copy()

        latest_adv_type = self._latest_adv_type(train_x)

        logging.info("Current training aggregation finished: "
                     "history_rows=%d, invalid_rows=%d, elapsed=%.3fs",
                     len(history), invalid_actual, time.perf_counter() - start)
        logging.info("Future metadata preparation started: rows=%d", len(future_x))
        metadata = self._prepare_future_metadata(future_x)
        self._candidate_slots = self._slot_input_stats.index.union(
            self._plain_slot_index(pd.Index(metadata["slot_id_norm"].unique(), name="slot_id_norm")),
            sort=False,
        )
        logging.info(
            "Data preprocess finished: input_rows=%d, train_rows=%d, history_rows=%d, "
            "future_metadata_rows=%d, elapsed=%.3fs",
            input_diagnostics.get("input_rows", len(train_x)),
            len(train_x), len(history), len(metadata),
            time.perf_counter() - start,
        )
        self._input_diagnostics = {
            **input_diagnostics,
            "malformed_rows": malformed_count,
            "invalid_actual_rows": invalid_actual,
            "negative_actual_rows": negative_count,
            "nonfinite_aggregate_rows": bad_aggregates,
            "ambiguous_adv_type_groups": ambiguous_count,
        }
        return history, metadata, latest_adv_type


    def _build_input_stats(self, train_x):
        """Flag unusable request components and compute per-slot input stats."""
        train_x["actual_request"] = self.to_number_vectorized(train_x["actual_requset_num"])
        finite = np.isfinite(train_x["actual_request"].to_numpy(dtype=float))
        train_x["negative_actual"] = finite & train_x["actual_request"].lt(0).to_numpy()
        usable = finite & ~train_x["negative_actual"].to_numpy()
        train_x["invalid_actual"] = ~usable
        self._slot_input_stats = train_x.groupby("slot_id_norm", sort=False, observed=True).agg(
            input_first_date=("date", "min"),
            input_last_date=("date", "max"),
            input_days=("date", "nunique"),
            invalid_actual_rows=("invalid_actual", "sum"),
            negative_actual_rows=("negative_actual", "sum"),
        )
        self._slot_input_stats.index = self._plain_slot_index(self._slot_input_stats.index)
        invalid_days = train_x.loc[~usable].groupby("slot_id_norm", sort=False, observed=True)["date"].nunique()
        invalid_days.index = self._plain_slot_index(invalid_days.index)
        self._slot_input_stats["invalid_actual_days"] = invalid_days.reindex(
            self._slot_input_stats.index, fill_value=0,
        )
        invalid_actual = int((~usable).sum())
        history_source = train_x.loc[usable, ["date", "slot_id_norm", "actual_request"]].copy()
        negative_count = int(train_x["negative_actual"].sum())
        # Dropping only the invalid component would leave a false partial daily
        # total. Preserve this date as unobserved.
        if invalid_actual:
            invalid_keys = pd.MultiIndex.from_frame(
                train_x.loc[~usable, ["slot_id_norm", "date"]].drop_duplicates(),
            )
            source_keys = pd.MultiIndex.from_frame(history_source[["slot_id_norm", "date"]])
            history_source = history_source.loc[~source_keys.isin(invalid_keys)].copy()
        return usable, invalid_actual, negative_count, history_source


    def _count_ambiguous_adv_types(self, train_x):
        # A slot with at most one nonmissing adv_type cannot have an ambiguous
        # day. Restrict the much larger slot/day grouping to changing slots;
        # nunique keeps its original dropna=True behavior in both stages.
        slot_type_counts = train_x.groupby("slot_id_norm", sort=False, observed=True)["adv_type_norm"].nunique()
        slot_type_counts.index = self._plain_slot_index(slot_type_counts.index)
        changing_slots = slot_type_counts.index[slot_type_counts.gt(1)]
        if len(changing_slots):
            changing_rows = train_x.loc[
                train_x["slot_id_norm"].isin(changing_slots),
                ["slot_id_norm", "date", "adv_type_norm"],
            ]
            ambiguous = changing_rows.groupby(
                ["slot_id_norm", "date"], sort=False, observed=True,
            )["adv_type_norm"].nunique()
            return int(ambiguous.gt(1).sum())
        return 0


    def _aggregate_history(self, history_source):
        # An overflowing grouped sum is removed explicitly after aggregation.
        with (np.errstate(over="ignore", invalid="ignore")):
            history = history_source.groupby(["date", "slot_id_norm"],
                                             as_index=False, sort=False, observed=True)["actual_request"
            ].sum()
        aggregate_finite = np.isfinite(history["actual_request"].to_numpy(dtype=float))
        bad_aggregates = int((~aggregate_finite).sum())
        self._bad_aggregate_days = history.loc[~aggregate_finite].groupby(
            "slot_id_norm", sort=False, observed=True,
        )["date"].nunique()
        self._bad_aggregate_days.index = self._plain_slot_index(self._bad_aggregate_days.index)
        return history, bad_aggregates, aggregate_finite


    def _latest_adv_type(self, train_x):
        recent_types = train_x.loc[train_x["adv_type_norm"].notna()]
        if recent_types.empty:
            latest_adv_type = pd.Series(dtype="string", name="adv_type_norm")
        else:
            latest_idx = recent_types.groupby("slot_id_norm", sort=False, observed=True)["date"].idxmax()
            latest_adv_type = (
                recent_types.loc[latest_idx, ["slot_id_norm", "adv_type_norm"]]
                .drop_duplicates("slot_id_norm", keep="last")
                .set_index("slot_id_norm")["adv_type_norm"]
            )
        latest_adv_type.index = self._plain_slot_index(latest_adv_type.index)
        return latest_adv_type


    def _prepare_future_metadata(self, future_x):
        if "week_day" in future_x.columns:
            future_x["week_day_norm"] = self._strip_array_string(future_x["week_day"])
            # Empty, malformed or out-of-range weekdays use the actual date.
            weekday_ok = future_x["week_day_norm"].isin([str(i) for i in range(1, 8)])
            future_x["week_day_norm"] = future_x["week_day_norm"].where(weekday_ok, pd.NA)
        else:
            future_x["week_day_norm"] = pd.Series(pd.NA, index=future_x.index, dtype="string")
        for col in self.NUMERIC_COLUMNS:
            if col not in future_x.columns:
                future_x[col] = np.nan
                continue
            future_x[col] = self.to_number_vectorized(future_x[col])
            bad = ~np.isfinite(future_x[col].to_numpy(dtype=float))
            if bad.any():
                logging.warning("Nonfinite/missing future metadata set to NaN: "
                                "column=%s, count=%d", col, int(bad.sum()))
                future_x.loc[bad, col] = np.nan
        metadata_cols = ["date", "slot_id_norm", "adv_type_norm", "week_day_norm", *self.NUMERIC_COLUMNS]
        return future_x.loc[:, metadata_cols].drop_duplicates(["slot_id_norm", "date"], keep="last")


    @staticmethod
    def _validate_tuning(payload, count):
        params, scores = payload
        if params is None or len(params) != count:
            raise ValueError("Auto-tuner returned an incorrect parameter count")
        if any(not isinstance(item, dict) for item in params):
            raise ValueError("Auto-tuner returned an invalid parameter dictionary")
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (count,) or not np.all(np.isfinite(scores)):
            raise ValueError("Auto-tuner returned missing or nonfinite CV scores")
        return params, scores


    def _tune(self, values, dates, auto_tune, requested_backend):
        count = len(values)
        failures = {}
        if not auto_tune or count == 0:
            return [dict(DEFAULT_PARAMS) for _ in range(count)], np.full(count, np.nan), "CPU", failures
        if requested_backend != "cpu":
            try:
                started = time.perf_counter()
                payload = choose_params_batch_gpu(
                    values_matrix=values, dates=dates,
                    batch_size=self._config_integer("gpu_batch_size", 8192),
                )
                params, scores = self._validate_tuning(payload, count)
                logging.info(
                    "GPU auto-tune finished: slots=%d, elapsed=%.3fs; final prediction uses NumPy CPU batches",
                    count, time.perf_counter() - started,
                )
                return params, scores, "GPU", failures
            except Exception as exc:
                logging.warning(
                    "TensorFlow GPU auto-tune unavailable or failed; falling back to CPU: %s: %s",
                    type(exc).__name__, exc,
                )
        batch_size = self._config_integer("cpu_batch_size", 512, "cpu_tune_batch_size")
        workers = self._config_integer("cpu_workers", min(4, os.cpu_count() or 4),
                                       "cpu_tune_workers", "forecast_workers")
        started = time.perf_counter()
        try:
            payload = choose_params_batch_cpu(
                values_matrix=values, dates=dates, batch_size=batch_size, workers=workers,
            )
            params, scores = self._validate_tuning(payload, count)
        except Exception as exc:
            logging.warning(
                "CPU batch auto-tune failed; isolating failed chunks/slots: %s: %s",
                type(exc).__name__, exc,
            )
            params, scores = [None] * count, np.full(count, np.nan)
            for start in range(0, count, batch_size):
                end = min(start + batch_size, count)
                try:
                    payload = choose_params_batch_cpu(
                        values_matrix=values[start:end], dates=dates,
                        batch_size=batch_size, workers=1,
                    )
                    chunk_params, chunk_scores = self._validate_tuning(payload, end - start)
                    params[start:end], scores[start:end] = chunk_params, chunk_scores
                except Exception as chunk_exc:
                    logging.warning(
                        "CPU tune chunk failed at [%d:%d]; retrying individual rows: %s: %s",
                        start, end, type(chunk_exc).__name__, chunk_exc,
                    )
                    for index in range(start, end):
                        try:
                            payload = choose_params_batch_cpu(
                                values_matrix=values[index:index + 1], dates=dates,
                                batch_size=1, workers=1,
                            )
                            one_params, one_scores = self._validate_tuning(payload, 1)
                            params[index], scores[index] = one_params[0], one_scores[0]
                        except Exception as row_exc:
                            failures[index] = f"{type(row_exc).__name__}: {row_exc}"
        logging.info(
            "CPU batch auto-tune finished: slots=%d, failed=%d, workers=%d, elapsed=%.3fs",
            count, len(failures), workers, time.perf_counter() - started,
        )
        return params, scores, "CPU", failures


    def _history_stats(self, history):
        valid = history.groupby("slot_id_norm", sort=False, observed=True).agg(
            first_date=("date", "min"), last_date=("date", "max"), valid_days=("date", "nunique"),
        )
        valid.index = self._plain_slot_index(valid.index)
        stats = valid.reindex(self._candidate_slots)
        stats["valid_days"] = stats["valid_days"].fillna(0).astype(int)
        stats["missing_days"] = self.TRAIN_DAYS - stats["valid_days"]
        for column in ("input_days", "invalid_actual_rows", "invalid_actual_days", "negative_actual_rows"):
            stats[column] = self._slot_input_stats[column].reindex(stats.index).fillna(0).astype(int)
        stats["nonfinite_aggregate_days"] = self._bad_aggregate_days.reindex(stats.index).fillna(0).astype(int)
        return stats


    @staticmethod
    def _observed_mean(values, mask):
        """Mean of actual observations, retaining true zeros and excluding gaps."""
        count = mask.sum(axis=1)
        present = np.where(mask, values, 0.0)
        # Scale only the rare extreme-count rows; ordinary counts keep a fast sum.
        mean = np.zeros(len(values), dtype=np.float64)
        largest = np.max(present, axis=1)
        extreme = largest > np.finfo(np.float64).max / max(values.shape[1], 1)
        normal = ~extreme
        mean[normal] = present[normal].sum(axis=1) / np.maximum(count[normal], 1)
        if np.any(extreme):
            normalized = present[extreme] / largest[extreme, None]
            mean[extreme] = np.clip(
                normalized.sum(axis=1) / count[extreme], 0.0, 1.0,
            ) * largest[extreme]
        return mean, count


    @classmethod
    def _observed_level(cls, values):
        """Return a recent level and coverage statistics for each [N,35] row.

        Missing observations remain NaN until excluded by a mask. The means
        use calendar windows, so distant historical points cannot masquerade
        as the latest week. If neither recent window has data, use the latest
        14 available observations, and report staleness separately.
        """
        values = np.asarray(values, dtype=np.float64)
        observed = np.isfinite(values)
        if values.ndim != 2 or values.shape[1] != cls.TRAIN_DAYS:
            raise ValueError("Observed-level history must have shape [N,35]")
        if np.any((values < 0) & observed) or np.any(observed.sum(axis=1) == 0):
            raise ValueError("Observed-level history requires nonnegative observations in every row")
        mean7, count7 = cls._observed_mean(values[:, -7:], observed[:, -7:])
        mean14, count14 = cls._observed_mean(values[:, -14:], observed[:, -14:])
        level = 0.5 * mean7 + 0.5 * mean14
        only14 = (count7 == 0) & (count14 > 0)
        level[only14] = mean14[only14]
        stale = count14 == 0
        if np.any(stale):
            stale_mask = observed[stale]
            from_last = np.cumsum(stale_mask[:, ::-1], axis=1)[:, ::-1]
            recent_observations = stale_mask & (from_last <= 14)
            level[stale], _ = cls._observed_mean(values[stale], recent_observations)
        last_observed = np.max(np.where(observed, np.arange(cls.TRAIN_DAYS), -1), axis=1)
        return level, {
            "observed_last7_days": count7,
            "observed_last14_days": count14,
            "days_since_last_observation": cls.TRAIN_DAYS - 1 - last_observed,
            "baseline_level": level,
            "history_max": np.max(np.where(observed, values, 0.0), axis=1),
        }


    def _trend_repair_weekday_baseline(self, values, dates):
        """Recent level plus the existing shrunken weekday effect, without trend.

        This is the core's L component, bounded by this slot's historical
        maximum. It is used only after a targeted trend refit is rejected.
        Inputs are normalised history; future promotion factors are added by
        store_predictions afterward, exactly once.
        """
        values = np.asarray(values, dtype=np.float64)
        dates = pd.DatetimeIndex(dates)
        if values.ndim != 2 or values.shape[1] != self.TRAIN_DAYS or len(dates) != self.TRAIN_DAYS:
            raise ValueError("Trend repair baseline requires [N,35] history and 35 dates")
        if np.any(~np.isfinite(values)) or np.any(values < 0) or dates.hasnans:
            raise ValueError("Trend repair baseline requires finite nonnegative complete history")
        order = np.argsort(dates.asi8, kind="stable")
        if not np.array_equal(order, np.arange(len(dates))):
            values, dates = values[:, order], dates[order]
        level, _ = self._observed_level(values)
        overall, _ = self._observed_mean(values, np.ones(values.shape, dtype=bool))
        weekday_factors = np.ones((len(values), 7), dtype=np.float64)
        for weekday in range(7):
            mask = dates.dayofweek.to_numpy() == weekday
            count = int(mask.sum())
            if not count:
                continue
            daily, _ = self._observed_mean(values[:, mask], np.ones((len(values), count), dtype=bool))
            ratio = np.ones(len(values), dtype=np.float64)
            np.divide(daily, overall, out=ratio, where=overall > 0)
            weekday_factors[:, weekday] = 1.0 + count / (count + 20.0) * (ratio - 1.0)
        future_weekdays = pd.date_range(
            dates[-1] + pd.Timedelta(days=1), periods=self.FORECAST_DAYS,
        ).dayofweek.to_numpy()
        factors = weekday_factors[:, future_weekdays]
        ceiling = np.minimum(values.max(axis=1), SAFE_INT64_FLOAT_MAX)[:, None]
        # Bound before multiplication to avoid overflow even for very large
        # finite historical counts. A final minimum also removes rounding ulps.
        safe_level = np.minimum(level[:, None], ceiling / factors)
        return np.minimum(safe_level * factors, ceiling)


    def _repair_unstable_trend(self, values, dates, predictions, diagnostics,
                               params_list, cv_scores, fit_batch_size, enabled=True):
        enabled = self._parse_bool(enabled, "cfg.predict.repair_unstable_trend")
        values = np.asarray(values, dtype=np.float64)
        prediction = np.asarray(predictions, dtype=np.float64)
        n = len(values)
        self._validate_repair_shapes(values, prediction, params_list, cv_scores, n)
        scores = np.asarray(cv_scores, dtype=np.float64).copy()
        keys = ("trend_guard_days", "trend_raw_max", "trend_guarded_max", "trend_limit_max")
        final_diagnostics = self._validate_repair_diagnostics(diagnostics, keys, n)
        effective_params = list(params_list)
        triggered = np.asarray(diagnostics["trend_guard_days"]) > 0
        audit = self._build_repair_audit(n, prediction, params_list, scores, diagnostics)
        if not enabled:
            audit["trend_repair_action"][triggered] = "disabled"
            audit["trend_repair_reason"][triggered] = "repair_unstable_trend_disabled"
            return prediction, final_diagnostics, effective_params, scores, audit
        selected = np.flatnonzero(triggered)
        if selected.size == 0:
            return prediction, final_diagnostics, effective_params, scores, audit

        prediction = prediction.copy()
        refit_params = self._repair_refit_params(params_list, selected)
        self._record_refit_params(audit, selected, refit_params)
        accepted, reasons = self._run_repair_refit(
            selected, values, dates, refit_params, keys, fit_batch_size,
            prediction, final_diagnostics, effective_params, audit)

        fallback_rows = selected[~accepted]
        if fallback_rows.size > 0:
            self._apply_repair_fallback(
                prediction, values, dates, fallback_rows,
                effective_params, final_diagnostics, audit, keys)
        # These forecasts were never scored by the original CV. Keep that
        # original score only in the explicitly labelled audit column.
        scores[selected] = np.nan
        audit["trend_repair_reason"][selected] = reasons
        audit["repaired_prediction_max"][selected] = prediction[selected].max(axis=1)
        audit["repaired_prediction_day63"][selected] = prediction[selected, -1]
        return prediction, final_diagnostics, effective_params, scores, audit


    def _validate_repair_shapes(self, values, prediction, params_list, cv_scores, n):
        if values.shape != (n, self.TRAIN_DAYS) or prediction.shape != (n, self.FORECAST_DAYS):
            raise ValueError("Invalid history or prediction shape for trend repair")
        if len(params_list) != n:
            raise ValueError("Trend repair parameters must match slot count")
        if np.asarray(cv_scores).shape != (n,):
            raise ValueError("Trend repair CV scores must match slot count")


    @staticmethod
    def _record_refit_params(audit, selected, refit_params):
        for key in ("cp_lookback", "ridge", "recency", "phi"):
            audit["refit_" + key][selected] = [item[key] for item in refit_params]


    def _run_repair_refit(self, selected, values, dates, refit_params, keys, fit_batch_size,
                          prediction, final_diagnostics, effective_params, audit):
        accepted = np.zeros(len(selected), dtype=bool)
        reasons = np.full(len(selected), "refit_failed", dtype=object)
        try:
            accepted, reasons, candidate, candidate_diagnostics, guard_days = self._refit_candidates(
                selected, values, dates, refit_params, keys, fit_batch_size)
            self._apply_refit_acceptance(
                selected, accepted, candidate, candidate_diagnostics, refit_params, keys,
                guard_days, prediction, final_diagnostics, effective_params, audit)
        except Exception as exc:
            reasons[:] = f"refit_error:{type(exc).__name__}:{str(exc)[:300]}"
            accepted[:] = False
        return accepted, reasons


    @staticmethod
    def _validate_repair_diagnostics(diagnostics, keys, n):
        final_diagnostics = {}
        for key in keys:
            value = np.asarray(
                diagnostics[key],
                dtype=np.int64 if key == "trend_guard_days" else np.float64,
            )
            if value.shape != (n,):
                raise ValueError(f"Invalid trend repair diagnostic shape: {key}")
            final_diagnostics[key] = value.copy()
        return final_diagnostics


    @staticmethod
    def _build_repair_audit(n, prediction, params_list, scores, diagnostics):
        original_max = prediction.max(axis=1)
        audit = {
            "trend_repair_action": np.full(n, "none", dtype=object),
            "trend_repair_reason": np.full(n, "", dtype=object),
            "initial_trend_guard_days": np.asarray(diagnostics["trend_guard_days"]).copy(),
            "initial_trend_raw_max": np.asarray(diagnostics["trend_raw_max"]).copy(),
            "initial_prediction_max": original_max.copy(),
            "initial_prediction_day63": prediction[:, -1].copy(),
            "repaired_prediction_max": original_max.copy(),
            "repaired_prediction_day63": prediction[:, -1].copy(),
            "refit_trend_guard_days": np.full(n, np.nan),
            "original_cv_score": scores.copy(),
        }
        for key in ("cp_lookback", "ridge", "recency", "phi"):
            audit["original_" + key] = np.asarray(
                [(item or {}).get(key, np.nan) for item in params_list],
                dtype=object if key == "cp_lookback" else float,
            )
            audit["refit_" + key] = np.full(n, None, dtype=object) if key == "cp_lookback" else np.full(n, np.nan)
        return audit


    def _repair_refit_params(self, params_list, selected):
        return [
            {"cp_lookback": None, "ridge": max(float(params_list[index]["ridge"]), 10.0),
             "recency": float(params_list[index]["recency"]),
             "phi": min(float(params_list[index]["phi"]), 0.8)}
            for index in selected
        ]


    def _refit_candidates(self, selected, values, dates, refit_params, keys, fit_batch_size):
        """Run the targeted refit and classify every candidate slot.

        Returns ``(accepted, reasons, candidate, candidate_diagnostics,
        guard_days)`` in local selected-row order.  Only a failed batch fit
        raises; classification always completes on successful output.
        """
        count = len(selected)
        candidate, candidate_diagnostics = forecast_v64_batch_cpu(
            values_matrix=values[selected], dates=dates, params_list=refit_params,
            fit_batch_size=fit_batch_size, return_diagnostics=True,
        )
        candidate = np.asarray(candidate, dtype=np.float64)
        if candidate.shape != (count, self.FORECAST_DAYS):
            raise ValueError("Invalid targeted refit prediction shape")
        candidate_diagnostics = {key: np.asarray(candidate_diagnostics[key],
                                                 dtype=np.float64) for key in keys}
        if any(value.shape != (count,) for value in candidate_diagnostics.values()):
            raise ValueError("Invalid targeted refit diagnostic shape")
        guard_days = candidate_diagnostics["trend_guard_days"]
        prediction_valid = (np.isfinite(candidate) & (candidate >= 0)).all(axis=1)
        diagnostic_valid = np.logical_and.reduce([
            np.isfinite(value) & (value >= 0) for value in candidate_diagnostics.values()
        ])
        accepted = prediction_valid & diagnostic_valid & (guard_days == 0)
        reasons = np.full(count, "refit_still_outside_envelope", dtype=object)
        reasons[~diagnostic_valid] = "invalid_refit_diagnostics"
        reasons[~prediction_valid] = "invalid_refit_prediction"
        reasons[accepted] = "stable_refit"
        return accepted, reasons, candidate, candidate_diagnostics, guard_days


    def _apply_refit_acceptance(self, selected, accepted, candidate, candidate_diagnostics,
                                refit_params, keys, guard_days, prediction, final_diagnostics,
                                effective_params, audit):
        """Merge accepted refit candidates into the shared output structures."""
        audit["refit_trend_guard_days"][selected] = np.where(np.isfinite(guard_days), guard_days, np.nan)
        accepted_rows = selected[accepted]
        prediction[accepted_rows] = candidate[accepted]
        for key in keys:
            final_diagnostics[key][accepted_rows] = candidate_diagnostics[key][accepted]
        for local_index in np.flatnonzero(accepted):
            effective_params[int(selected[local_index])] = refit_params[local_index]
        audit["trend_repair_action"][accepted_rows] = "refit"


    def _guard_fallback_levels(self, values, abnormal_rows, fallback_levels):
        fallback = np.empty(len(values), dtype=np.float64)
        if fallback_levels is None:
            fallback[abnormal_rows], _ = self._observed_level(values[abnormal_rows])
        else:
            fallback[abnormal_rows] = np.asarray(fallback_levels)[abnormal_rows]
        return fallback


    def _make_output(self, forecast, metadata, latest_adv_type, max_request):
        if forecast.empty:
            return pd.DataFrame(columns=self.FINAL_COLUMNS)
        # run() generates unique slot/date pairs from the pivot index, while
        # _prepare_windows() deduplicates metadata by these keys. Re-validating both
        # complete key sets here would repeat that work over millions of rows.
        output = forecast.copy() if metadata.empty else forecast.merge(
            metadata, on=["slot_id_norm", "date"], how="left",
        )
        output["slot_id"] = output["slot_id_norm"]
        output["predict_day"] = self._format_days(output["date"])
        generated_weekday = self._week_day(output["date"])
        output["week_day"] = (
            output["week_day_norm"].astype("string").fillna(generated_weekday)
            if "week_day_norm" in output else generated_weekday
        )
        adv_type = (
            output["adv_type_norm"].astype("string") if "adv_type_norm" in output
            else pd.Series(pd.NA, index=output.index, dtype="string")
        )
        output["adv_type"] = adv_type.fillna(output["slot_id_norm"].map(latest_adv_type).astype("string"))
        output["forcast_requset_num"], _ = safe_request_counts(
            output["pred_request"], fallback=0.0, max_request=max_request,
        )
        for col in self.FINAL_COLUMNS:
            if col not in output:
                output[col] = np.nan
        return output[self.FINAL_COLUMNS]


    @staticmethod
    def _checked_promotion_factors(values, shape):
        factors = np.asarray(values, dtype=np.float64)
        if factors.shape != shape or not np.all(np.isfinite(factors)) or np.any(factors < 1.0):
            raise ValueError("Promotion multipliers must match the forecast shape, be finite and >= 1")
        return factors


    @staticmethod
    def _check_promotion_api():
        """Reject a stale companion module before reading the large CSV input."""
        required = {
            "fit": "conflicting_slots",
            "factors": "current_conflicting_slots",
            "factor_details": "current_conflicting_slots",
        }
        incompatible = []
        for name, keyword in required.items():
            method = getattr(PromotionMultiplier, name, None)
            try:
                parameters = inspect.signature(method).parameters
            except (TypeError, ValueError):
                incompatible.append(f"{name}(): missing or unreadable signature")
                continue
            parameter = parameters.get(keyword)
            accepts_keyword = parameter is not None and parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
            )
            if not accepts_keyword and not any(
                    item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()
            ):
                incompatible.append(f"{name}() does not accept '{keyword}'")
        if incompatible:
            module_path = getattr(sys.modules.get(PromotionMultiplier.__module__), "__file__", "unknown")
            raise RuntimeError(
                f"Incompatible promotion_multiplier.py loaded from {module_path}: "
                + "; ".join(incompatible)
                + ". Replace request_forecast_task.py AND promotion_multiplier.py together "
                  "with the matching release, then restart the Python task process. "
                  "CSV input has not been read."
            )


    def _apply_repair_fallback(self, prediction, values, dates, fallback_rows,
                               effective_params, final_diagnostics, audit, keys):
        """Validate the baseline before committing a successful repair."""
        try:
            fallback_prediction = self._trend_repair_weekday_baseline(
                values[fallback_rows], dates,
            )
            fallback_prediction = np.asarray(fallback_prediction, dtype=np.float64)
        except (ValueError, TypeError, IndexError, FloatingPointError, OverflowError) as exc:
            raise ValueError(
                f"Weekday repair baseline failed for {len(fallback_rows)} slot rows: {exc}"
            ) from exc
        expected_shape = (len(fallback_rows), self.FORECAST_DAYS)
        if fallback_prediction.shape != expected_shape:
            raise ValueError(f"Weekday repair baseline must have shape {expected_shape}")
        if not np.all(np.isfinite(fallback_prediction)) or np.any(fallback_prediction < 0):
            raise ValueError("Weekday repair baseline must be finite and nonnegative")
        guard_days = final_diagnostics.get("trend_guard_days")
        if guard_days is None or np.shape(guard_days) != (len(prediction),):
            raise ValueError("Trend repair guard diagnostics must match all slot rows")
        # The caller validated all diagnostic vectors before choosing rows.
        prediction[fallback_rows] = fallback_prediction
        audit["trend_repair_action"][fallback_rows] = "weekday_fallback"
        for index in fallback_rows:
            effective_params[int(index)] = None
        guard_days[fallback_rows] = 0
        for key in keys[1:]:
            final_diagnostics[key][fallback_rows] = np.nan

    def _guard_predictions(self, raw, values, max_request,
                           fallback_levels=None, future_factors=None):
        """Apply the original numerical output policy, retaining only counters."""
        raw = np.asarray(raw, dtype=np.float64)
        expected_shape = (len(values), self.FORECAST_DAYS)
        if raw.shape != expected_shape:
            raise ValueError(f"Expected prediction shape {expected_shape}; received {raw.shape}")
        finite = np.isfinite(raw)
        invalid = ~finite
        negative = finite & (raw < 0)
        above_limit = finite & (raw > max_request)
        abnormal = invalid | negative | above_limit
        counters = {
            "invalid_count": int(invalid.sum()), "negative_count": int(negative.sum()),
            "clipped_count": int(above_limit.sum()), "corrected_count": int(abnormal.sum()),
        }
        if counters.get("corrected_count", 0) == 0:
            return raw, counters
        corrected = raw.copy()
        abnormal_rows = np.flatnonzero(abnormal.any(axis=1))
        fallback = self._guard_fallback_levels(values, abnormal_rows, fallback_levels)
        rows, days = np.nonzero(invalid)
        if future_factors is None:
            corrected[rows, days] = fallback[rows]
        else:
            factors = np.asarray(future_factors)[rows, days]
            corrected[rows, days] = np.minimum(fallback[rows], max_request / factors) * factors
        np.clip(corrected, 0.0, max_request, out=corrected)
        return corrected, counters

    def _prepare_run(self):
        """Validate configuration and read the fixed valid slot whitelist."""
        started = time.perf_counter()
        self._check_promotion_api()
        shard_max_bytes = self._forecast_shard_max_bytes()
        forecast_start = self._resolve_task_dates()
        self._promotion = PromotionMultiplier(
            self.predict_cfg.get("promotion", {}), as_of_date=self._period_date,
        )
        save_dir = self.cfg.get("save_dir")
        if not save_dir:
            raise ValueError("cfg.save_dir is required")
        state = SimpleNamespace(
            started=started, forecast_start=forecast_start, save_dir=save_dir,
            shard_max_bytes=shard_max_bytes, requested_backend=self._compute_backend(),
            auto_tune=self._parse_bool(self.predict_cfg.get("auto_tune", True), "predict.auto_tune"),
            repair_enabled=self._parse_bool(
                self.predict_cfg.get("repair_unstable_trend", True), "predict.repair_unstable_trend",
            ),
            max_request=_request_limit(self.predict_cfg.get("max_forecast_request", 1e12)),
            fit_batch_size=self._config_integer("fit_batch_size", 2048, "forecast_batch_size"),
            final_batch_size=self._config_integer("final_batch_size", 8192),
            skipped=Counter(),
        )
        self._valid_data_path = self._resolve_validation_path()
        state.valid_slots, state.valid_input = self._read_valid_slot_membership()
        logging.info(
            "Request adapter release=v64_forecast_only_20260924; task_file=%s; "
            "promotion_file=%s; effective_min_factor=%s; reports=disabled",
            __file__, getattr(sys.modules.get(PromotionMultiplier.__module__), "__file__", None),
            getattr(self._promotion, "min_factor", None),
        )
        return state

    def _check_training_dates(self, history, train_dates):
        """Keep the original global-date availability check."""
        global_dates = set(pd.DatetimeIndex(history["date"].unique()))
        missing_dates = [date for date in train_dates if date not in global_dates]
        if missing_dates:
            raise ValueError(
                "Missing global dates inside training window: "
                + ", ".join(date.strftime("%Y-%m-%d") for date in missing_dates[:10])
                + "; parsed_input_range={}..{}, invalid_actual_rows={}, nonfinite_aggregate_rows={}. "
                  "Training dates must exist with usable actual_requset_num; "
                  "missing dates are not filled with zero.".format(
                    self._input_diagnostics.get("date_min"), self._input_diagnostics.get("date_max"),
                    self._input_diagnostics.get("invalid_actual_rows"),
                    self._input_diagnostics.get("nonfinite_aggregate_rows"),
                )
            )

    def _prepare_forecast_matrix(self, state):
        """Aggregate current history and preserve slot/date order."""
        history, state.metadata, state.latest_adv_type = self._prepare_windows(
            *self._read_input_windows(state.forecast_start), forecast_start=state.forecast_start,
        )
        train_start = state.forecast_start - pd.Timedelta(days=self.TRAIN_DAYS)
        state.train_dates = pd.date_range(train_start, periods=self.TRAIN_DAYS, freq="D")
        state.future_dates = pd.date_range(state.forecast_start, periods=self.FORECAST_DAYS, freq="D")
        self._check_training_dates(history, state.train_dates)
        state.forecast_started = time.perf_counter()
        stats = self._history_stats(history)
        state.candidate_count = len(stats)
        no_input = stats["input_days"].eq(0)
        no_usable_history = stats["valid_days"].eq(0)
        state.skipped["no_training_history"] = int(no_input.sum())
        state.skipped["no_valid_training_history"] = int((~no_input & no_usable_history).sum())
        eligible_slots = stats.index[~no_input & ~no_usable_history]
        eligible_history = history.loc[history["slot_id_norm"].isin(eligible_slots)]
        pivot_started = time.perf_counter()
        matrix = eligible_history.pivot(
            index="slot_id_norm", columns="date", values="actual_request",
        ).reindex(columns=state.train_dates)
        matrix.index = self._plain_slot_index(matrix.index)
        matrix = matrix.iloc[np.argsort(matrix.index.to_numpy(dtype=str), kind="stable")]
        state.slot_ids = matrix.index.to_numpy()
        state.raw_values = matrix.to_numpy(dtype=np.float64, copy=False)
        logging.info("Current training matrix finished: shape=%s, elapsed=%.3fs",
                     state.raw_values.shape, time.perf_counter() - pivot_started)
        self._normalize_forecast_history(state)

    def _normalize_forecast_history(self, state):
        """Remove learned date effects before both tuning and prediction."""
        state.current_types = self._promotion_current_types.reindex(state.slot_ids).to_numpy()
        factors = self._checked_promotion_factors(
            self._promotion.factors(
                state.slot_ids, state.current_types, state.train_dates,
                current_conflicting_slots=self._current_promotion_conflicts(state.slot_ids),
            ), state.raw_values.shape,
        )
        adjusted_days = np.count_nonzero((factors != 1.0) & np.isfinite(state.raw_values), axis=1)
        state.promotion_history_days = int(adjusted_days.sum())
        state.values = state.raw_values
        if np.any(adjusted_days):
            with np.errstate(over="ignore", invalid="ignore"):
                state.values = state.raw_values / factors
            overflow = np.isfinite(state.raw_values) & np.isposinf(state.values)
            state.values[overflow] = np.finfo(np.float64).max
        observed = np.isfinite(state.values)
        state.missing_slot_days = int((~observed).sum())
        complete = observed.all(axis=1)
        state.model_indices = np.flatnonzero(complete)
        state.fallback_indices = np.flatnonzero(~complete)
        state.baseline, _ = self._observed_level(state.values)
        logging.info(
            "Forecast routing: slots=%d, complete_history_v64=%d, observed_level=%d, "
            "missing_slot_days=%d, skipped_no_history=%d",
            len(state.slot_ids), len(state.model_indices), len(state.fallback_indices),
            state.missing_slot_days, sum(state.skipped.values()),
        )

    def _prepare_parameter_search(self, state):
        model_params, model_scores, state.compute_backend, failures = self._tune(
            state.values[state.model_indices], state.train_dates,
            state.auto_tune, state.requested_backend,
        )
        state.params = [None] * len(state.slot_ids)
        state.cv_scores = np.full(len(state.slot_ids), np.nan)
        for local_index, index in enumerate(state.model_indices):
            state.params[int(index)] = model_params[local_index]
        state.cv_scores[state.model_indices] = model_scores
        failed_indices = {int(state.model_indices[index]) for index in failures}
        state.skipped["auto_tune_failed"] = len(failed_indices)
        state.ready_indices = np.asarray(
            [index for index in state.model_indices if index not in failed_indices], dtype=int,
        )
        state.prediction = np.empty((len(state.slot_ids), self.FORECAST_DAYS), dtype=np.float64)
        state.success = np.zeros(len(state.slot_ids), dtype=bool)
        state.corrections = Counter()
        state.repairs = Counter()
        state.promotion_forecast_days = 0
        state.factor_min = np.inf
        state.factor_max = -np.inf

    def _store_predictions(self, state, indices, normal_prediction):
        """Apply the date multiplier exactly once, then the numerical guard."""
        future_factors = self._checked_promotion_factors(
            self._promotion.factors(
                state.slot_ids[indices], state.current_types[indices], state.future_dates,
                current_conflicting_slots=self._current_promotion_conflicts(state.slot_ids[indices]),
            ), (len(indices), self.FORECAST_DAYS),
        )
        with np.errstate(over="ignore", invalid="ignore"):
            adjusted_prediction = normal_prediction * future_factors
        overflow = np.isfinite(normal_prediction) & np.isposinf(adjusted_prediction)
        adjusted_prediction[overflow] = np.finfo(np.float64).max
        guarded, counters = self._guard_predictions(
            adjusted_prediction, state.raw_values[indices], state.max_request,
            fallback_levels=state.baseline[indices], future_factors=future_factors,
        )
        state.prediction[indices] = guarded
        state.success[indices] = True
        state.corrections.update(counters)
        state.promotion_forecast_days += int(np.count_nonzero(future_factors != 1.0))
        state.factor_min = min(state.factor_min, float(future_factors.min()))
        state.factor_max = max(state.factor_max, float(future_factors.max()))

    def _predict_model_rows(self, state, indices):
        params = [state.params[int(index)] for index in indices]
        prediction, diagnostics = forecast_v64_batch_cpu(
            values_matrix=state.values[indices], dates=state.train_dates, params_list=params,
            fit_batch_size=state.fit_batch_size, return_diagnostics=True,
        )
        prediction, diagnostics, effective_params, scores, audit = self._repair_unstable_trend(
            state.values[indices], state.train_dates, prediction, diagnostics,
            params, state.cv_scores[indices], state.fit_batch_size, enabled=state.repair_enabled,
        )
        self._store_predictions(state, indices, prediction)
        for local, index in enumerate(indices):
            state.params[int(index)] = effective_params[local]
        state.cv_scores[indices] = scores
        actions = np.asarray(audit.get("trend_repair_action"), dtype=object)
        initial_days = np.asarray(audit.get("initial_trend_guard_days"))
        remaining_days = np.asarray(diagnostics.get("trend_guard_days"))
        state.repairs.update({
            "initial_slots": int(np.count_nonzero(initial_days > 0)),
            "initial_slot_days": int(initial_days.sum()),
            "refitted_slots": int(np.count_nonzero(actions == "refit")),
            "weekday_fallback_slots": int(np.count_nonzero(actions == "weekday_fallback")),
            "remaining_guard_slots": int(np.count_nonzero(remaining_days > 0)),
            "remaining_guard_slot_days": int(remaining_days.sum()),
        })

    def _predict_isolated_batch(self, state, indices):
        """Retry a failed batch per slot without accepting failed predictions."""
        try:
            self._predict_model_rows(state, indices)
        except Exception as exc:
            logging.warning("Final forecast chunk failed; isolating %d slots: %s: %s",
                            len(indices), type(exc).__name__, exc)
            for index in indices:
                try:
                    self._predict_model_rows(state, np.asarray([index], dtype=int))
                except Exception as row_exc:
                    state.success[index] = False
                    state.skipped["forecast_failed"] += 1
                    logging.warning("Forecast failed: slot=%s, error=%s: %s",
                                    state.slot_ids[index], type(row_exc).__name__, row_exc)

    def _forecast_batches(self, state):
        started = time.perf_counter()
        for start in range(0, len(state.fallback_indices), state.final_batch_size):
            indices = state.fallback_indices[start:start + state.final_batch_size]
            self._store_predictions(state, indices, np.broadcast_to(
                state.baseline[indices, None], (len(indices), self.FORECAST_DAYS),
            ))
        logging.info("Start V6.4 batch final forecast: slots=%d, eligible=%d, "
                     "tuning_backend=%s, final_batch_size=%d",
                     state.candidate_count, len(state.ready_indices),
                     state.compute_backend, state.final_batch_size)
        for start in range(0, len(state.ready_indices), state.final_batch_size):
            indices = state.ready_indices[start:start + state.final_batch_size]
            self._predict_isolated_batch(state, indices)
            if start // state.final_batch_size % 10 == 0 or start + len(indices) == len(state.ready_indices):
                logging.info("V6.4 batch final forecast progress: %d/%d slots",
                             start + len(indices), len(state.ready_indices))
        logging.info("Targeted trend repair finished: enabled=%s, counts=%s",
                     state.repair_enabled, dict(state.repairs))
        logging.info("Promotion application: adjusted_history_slot_days=%d, "
                     "adjusted_forecast_slot_days=%d, factor_min=%s, factor_max=%s",
                     state.promotion_history_days, state.promotion_forecast_days,
                     state.factor_min if np.isfinite(state.factor_min) else None,
                     state.factor_max if np.isfinite(state.factor_max) else None)
        logging.info("V6.4 forecasting finished: slots=%d, success=%d, skipped=%d, "
                     "skip_reasons=%s, numerical_corrections=%s, elapsed=%.3fs",
                     state.candidate_count, int(state.success.sum()), sum(state.skipped.values()),
                     dict(state.skipped), dict(state.corrections), time.perf_counter() - started)

    def _publish_forecast(self, state):
        """Keep successful valid-listed slots, with the complete 63-day horizon."""
        selected = state.success & pd.Index(state.slot_ids).isin(state.valid_slots)
        selected_slots = state.slot_ids[selected]
        forecast = pd.DataFrame({
            "slot_id_norm": np.repeat(selected_slots, self.FORECAST_DAYS),
            "date": np.tile(state.future_dates.to_numpy(), len(selected_slots)),
            "pred_request": state.prediction[selected].reshape(-1),
        })
        started = time.perf_counter()
        output = self._make_output(forecast, state.metadata, state.latest_adv_type, state.max_request)
        logging.info("Output assembly finished: rows=%d, elapsed=%.3fs",
                     len(output), time.perf_counter() - started)
        output_path = os.path.join(
            state.save_dir, "forecast", f"request_forecast_{state.forecast_start:%Y%m%d}.csv",
        )
        started = time.perf_counter()
        output_files = self._write_forecast_csv(
            output, output_path, state.shard_max_bytes,
            delimiter=self.predict_cfg.get("output_delimiter", ","),
        )
        selection = {
            "status": "ok" if len(selected_slots) > 0 else "no_successful_valid_slots",
            "selection_basis": "successful_prediction_and_any_parsed_valid_slot_membership",
            "raw_success_slots": int(state.success.sum()), "valid_membership_slots": len(state.valid_slots),
            "selected_slots": len(selected_slots), "forecast_days": self.FORECAST_DAYS,
            "forecast_rows": len(output),
            "excluded_success_slots": int(state.success.sum()) - len(selected_slots),
            "unpredicted_valid_slots": len(state.valid_slots) - len(selected_slots),
        }
        logging.info("Forecast valid-slot selection: %s", selection)
        logging.info("Output write finished: rows=%d, files=%s, bytes=%s, elapsed=%.3fs",
                     len(output), output_files.get("output_shard_count"),
                     output_files.get("output_total_bytes"), time.perf_counter() - started)
        return {
            "forecast": forecast, "output": output, **output_files,
            "compute_backend": state.compute_backend, "forecast_backend": "CPU",
            "forecast_selection_diagnostics": selection,
            "forecast_corrections": dict(state.corrections),
            "skipped_reason_counts": dict(state.skipped),
            "promotion_diagnostics": dict(self._promotion.summary),
        }

    def run(self):
        """Run prediction only; no validation, report tables or report scratch files."""
        self.result = None
        state = self._prepare_run()
        self._prepare_forecast_matrix(state)
        self._prepare_parameter_search(state)
        self._forecast_batches(state)
        self.result = self._publish_forecast(state)
        logging.info("RequestForecastTask total elapsed=%.3fs", time.perf_counter() - state.started)
        return self.result
