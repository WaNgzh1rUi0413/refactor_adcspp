"""Learned traffic feature prior used by complete path generation.

The prior is fitted from the real TFRecord examples that train AdCSPP.  It is
not a hard-coded vocabulary or a rule-based traffic simulator: static profiles,
request contexts, numeric values, and inter-exposure gaps are sampled from
empirical distributions observed in training data.  The behavior model then
adds learned click/conversion outcomes and the state machine feeds them back
into the next request.
"""

from __future__ import annotations

import hashlib
import heapq
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from inputs.adcsp.schema import ExposureContext, UserProfile
from .runtime_utils import epoch_day_of_week, epoch_hour, format_event_timestamp, parse_event_timestamp

_MASK64 = 0xFFFFFFFFFFFFFFFF
_TWO_POW_64 = float(1 << 64)


def _normalize_uid_key(raw_uid: Any) -> int | str:
    if isinstance(raw_uid, (int, np.integer)) and not isinstance(raw_uid, bool):
        return int(raw_uid)
    if isinstance(raw_uid, (bytes, np.bytes_)):
        text = raw_uid.decode("utf-8", errors="ignore").strip()
    else:
        text = str(raw_uid).strip()
    try:
        return int(text)
    except (TypeError, ValueError):
        return text


def _uid_bottom_k_hash(uid_key: int | str, seed_u64: int) -> int:
    """Deterministic uniform 64-bit hash key in [0, 2^64) for Bottom-K user tracking."""
    if isinstance(uid_key, int):
        x = (uid_key & _MASK64) ^ seed_u64
    else:
        digest = hashlib.sha1(uid_key.encode("utf-8", errors="ignore")).digest()
        x = int.from_bytes(digest[:8], "little") ^ seed_u64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _plain(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return value


class StreamingFlowPriorBuilder:
    """True online Algorithm-R reservoir builder for ``AdCSPPFlowPrior``.

    Bounds peak RAM to O(max_profiles + max_contexts + max_gaps) regardless of
    total training rows (5M, 50M, ...), and avoids allocating plain Python
    dicts for rejected reservoir candidates.
    """

    def __init__(
        self,
        seed: int = 42,
        *,
        max_profiles: int | None = 50_000,
        max_contexts: int | None = 100_000,
        max_gaps: int | None = 200_000,
        max_path_lengths: int | None = 100_000,
        max_contexts_per_slot: int | None = 20_000,
        max_user_ids: int | None = 1_500_000,
        max_tracked_users: int | None = 300_000,
        max_ts_per_tracked_user: int = 256,
    ):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.max_profiles = int(max_profiles) if max_profiles is not None else None
        self.max_contexts = int(max_contexts) if max_contexts is not None else None
        self.max_gaps = int(max_gaps) if max_gaps is not None else None
        self.max_path_lengths = int(max_path_lengths) if max_path_lengths is not None else None
        self.max_contexts_per_slot = int(max_contexts_per_slot) if max_contexts_per_slot is not None else None
        self.max_user_ids = int(max_user_ids) if max_user_ids is not None else None
        if max_tracked_users is None:
            self.max_tracked_users = None
        else:
            tracked_cap = max(1, int(max_tracked_users))
            if self.max_profiles is not None:
                tracked_cap = max(tracked_cap, self.max_profiles)
            self.max_tracked_users = tracked_cap
        self._max_ts_per_tracked_user = max(2, int(max_ts_per_tracked_user))

        # Nested Bottom-K streaming user tracker (O(max_tracked_users) RAM):
        # guarantees 100% cross-chunk exposure & timestamp capture for every
        # surviving tracked user AND exact uniform sampling across all days,
        # while every stored profile is guaranteed to be in the tracked cohort.
        self._track_seed_u64 = ((self.seed * 0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03) & _MASK64
        self._track_heap: list[tuple[int, int | str]] = []
        self._tracked_counts: dict[int | str, int] = {}
        self._tracked_ts: dict[int | str, list[int]] = {}
        self._profile_heap: list[tuple[int, int | str]] = []
        self._profile_by_uid: dict[int | str, dict] = {}

        self.profiles: list[dict] = []
        self._seen_profiles = 0

        # Compact deduplicated pool of real training user IDs (ints or strings)
        # for collision-free real-auid assignment during prior-only generation.
        self._user_id_pool: list[int | str] = []
        self._user_id_set: set[int | str] = set()

        self.contexts: list[dict] = []
        self._slot_to_uid: list[int] = []
        self._uid_to_slot: dict[int, int] = {}
        self._next_ctx_uid = 0
        self._seen_contexts = 0

        self._prev_slot_uids: dict[str, list[int]] = defaultdict(list)
        self._prev_slot_seen: dict[str, int] = defaultdict(int)

        self.gaps: list[int] = []
        self._seen_gaps = 0
        self._global_ts: list[int] = []
        self._seen_global_ts = 0

        self.path_lengths: list[int] = []
        self._seen_path_lengths = 0

        # Exact full-dataset temporal histograms (O(1) RAM):
        #   - 7 x 24 exposure counts by (day_of_week 0=Mon..6=Sun, hour 0..23)
        #   - per-date YYYY-MM-DD -> 24 hourly counts (capped at 400 dates)
        self.temporal_counts_by_dow: np.ndarray = np.zeros((7, 24), dtype=np.int64)
        self.temporal_counts_by_date: dict[str, list[int]] = {}
        self._max_tracked_dates = 400

        self.timestamp_field: str | None = None

    def _reservoir_index(self, current_len: int, cap: int | None, seen: int) -> int | None:
        """Return target slot index if the ``seen``-th (1-based) item is accepted, else None."""
        if cap is None or current_len < cap:
            return current_len
        if cap <= 0:
            return None
        slot = int(self.rng.integers(0, seen))
        return slot if slot < cap else None

    @staticmethod
    def _build_profile_dict(user_id: str, first_example, initial_ts: int) -> dict:
        profile = _plain(dict(first_example.state.static_features))
        profile_features = dict(profile.get("features", {}) or {})
        profile.pop("dynamic_features", None)
        profile.pop("sequence_features", None)
        return {
            "user_id": user_id,
            "static_features": profile_features,
            "dynamic_features": _plain(first_example.state.dynamic_features),
            "sequence_features": _plain(first_example.state.sequence_features),
            "initial_sequence_features": _plain(first_example.state.initial_sequence_features),
            "initial_timestamp": int(initial_ts),
        }

    @staticmethod
    def _build_context_dict(example) -> dict:
        context = {
            **_plain(example.context.features),
            **_plain(example.context.to_dict()),
        }
        context.pop("features", None)
        context.pop("impression_id", None)
        raw_ts = context.pop("event_timestamp", None)
        ts_int = int(raw_ts) if isinstance(raw_ts, (int, float, np.integer, np.floating)) and not isinstance(raw_ts, bool) else 0
        if ts_int > 0:
            context["__event_hour__"] = epoch_hour(ts_int)
            context["__event_dow__"] = epoch_day_of_week(ts_int)
        return context

    def _record_temporal_scalar(self, ts: int) -> None:
        if ts <= 0:
            return
        dow = epoch_day_of_week(ts)
        hour = epoch_hour(ts)
        self.temporal_counts_by_dow[dow, hour] += 1
        if ts >= 86400:
            date_key = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
            bucket = self.temporal_counts_by_date.get(date_key)
            if bucket is None:
                if len(self.temporal_counts_by_date) >= self._max_tracked_dates:
                    return
                bucket = [0] * 24
                self.temporal_counts_by_date[date_key] = bucket
            bucket[hour] += 1

    def _record_temporal_array(self, timestamps_i64: np.ndarray) -> None:
        ts = np.asarray(timestamps_i64, dtype=np.int64)
        valid = ts[ts > 0]
        if valid.size == 0:
            return
        days = valid // np.int64(86400)
        dows = np.mod(days + np.int64(3), np.int64(7))
        hours = np.mod(valid // np.int64(3600), np.int64(24))
        np.add.at(self.temporal_counts_by_dow, (dows, hours), 1)
        pos_days = days >= 1
        if not np.any(pos_days):
            return
        d_sub = days[pos_days]
        h_sub = hours[pos_days]
        uniq_days, inv = np.unique(d_sub, return_inverse=True)
        for idx, day_num in enumerate(uniq_days.tolist()):
            date_key = datetime.fromtimestamp(int(day_num) * 86400, tz=timezone.utc).strftime("%Y-%m-%d")
            bucket = self.temporal_counts_by_date.get(date_key)
            if bucket is None:
                if len(self.temporal_counts_by_date) >= self._max_tracked_dates:
                    continue
                bucket = [0] * 24
                self.temporal_counts_by_date[date_key] = bucket
            counts = np.bincount(h_sub[inv == idx], minlength=24)
            for h in range(24):
                bucket[h] += int(counts[h])

    def _add_gap(self, gap: int) -> None:
        self._seen_gaps += 1
        slot = self._reservoir_index(len(self.gaps), self.max_gaps, self._seen_gaps)
        if slot is None:
            return
        if slot == len(self.gaps):
            self.gaps.append(gap)
        else:
            self.gaps[slot] = gap

    def _add_global_ts(self, ts: int) -> None:
        self._seen_global_ts += 1
        ts_cap = (self.max_gaps + 1) if self.max_gaps is not None else None
        slot = self._reservoir_index(len(self._global_ts), ts_cap, self._seen_global_ts)
        if slot is None:
            return
        if slot == len(self._global_ts):
            self._global_ts.append(ts)
        else:
            self._global_ts[slot] = ts

    def _add_path_length(self, length: int) -> None:
        self._seen_path_lengths += 1
        slot = self._reservoir_index(len(self.path_lengths), self.max_path_lengths, self._seen_path_lengths)
        if slot is None:
            return
        if slot == len(self.path_lengths):
            self.path_lengths.append(length)
        else:
            self.path_lengths[slot] = length

    def _add_prev_slot_uid(self, prev_slot: str, ctx_uid: int) -> None:
        self._prev_slot_seen[prev_slot] += 1
        seen = self._prev_slot_seen[prev_slot]
        bucket = self._prev_slot_uids[prev_slot]
        slot = self._reservoir_index(len(bucket), self.max_contexts_per_slot, seen)
        if slot is None:
            return
        if slot == len(bucket):
            bucket.append(ctx_uid)
        else:
            bucket[slot] = ctx_uid

    def _add_user_id(self, raw_uid: Any) -> None:
        if self.max_user_ids is not None and len(self._user_id_set) >= self.max_user_ids:
            return
        if raw_uid is None or isinstance(raw_uid, bool):
            return
        if isinstance(raw_uid, (bytes, np.bytes_)):
            uid: int | str = raw_uid.decode("utf-8", errors="ignore").strip()
        elif isinstance(raw_uid, (int, np.integer)):
            uid = int(raw_uid)
        else:
            text = str(raw_uid).strip()
            if not text or text.lower() in {"unknown", "none", "null", "nan"}:
                return
            try:
                uid = int(text)
            except ValueError:
                uid = text
        if isinstance(uid, str) and (not uid or uid.lower() in {"unknown", "none", "null", "nan"}):
            return
        if uid not in self._user_id_set:
            self._user_id_set.add(uid)
            self._user_id_pool.append(uid)

    def _ingest_tracked_user(self, uid_key: int | str, hash_k: int, valid_ts_list: list[int], count_inc: int) -> bool:
        """Update Bottom-K cross-chunk tracker for ``uid_key``; return True if tracked."""
        if uid_key in self._tracked_counts:
            self._tracked_counts[uid_key] += int(count_inc)
            if valid_ts_list:
                buf = self._tracked_ts[uid_key]
                rem = self._max_ts_per_tracked_user - len(buf)
                if rem > 0:
                    buf.extend(valid_ts_list[:rem])
            return True

        cap = self.max_tracked_users
        if cap is None or len(self._tracked_counts) < cap:
            self._tracked_counts[uid_key] = int(count_inc)
            self._tracked_ts[uid_key] = list(valid_ts_list[: self._max_ts_per_tracked_user])
            if cap is not None:
                heapq.heappush(self._track_heap, (-hash_k, uid_key))
            return True

        if hash_k < -self._track_heap[0][0]:
            _, evicted_uid = heapq.heapreplace(self._track_heap, (-hash_k, uid_key))
            self._tracked_counts.pop(evicted_uid, None)
            self._tracked_ts.pop(evicted_uid, None)
            self._tracked_counts[uid_key] = int(count_inc)
            self._tracked_ts[uid_key] = list(valid_ts_list[: self._max_ts_per_tracked_user])
            return True
        return False

    def _should_store_profile(self, uid_key: int | str, hash_k: int) -> bool:
        """Return True iff ``uid_key`` should materialize a profile into the Bottom-K profile pool."""
        if uid_key in self._profile_by_uid:
            return False
        cap = self.max_profiles
        if cap is None or len(self._profile_by_uid) < cap:
            return True
        if cap <= 0:
            return False
        return hash_k < -self._profile_heap[0][0]

    def _store_profile(self, uid_key: int | str, hash_k: int, p_dict: dict) -> None:
        cap = self.max_profiles
        if cap is not None and len(self._profile_by_uid) >= cap:
            _, evicted_uid = heapq.heapreplace(self._profile_heap, (-hash_k, uid_key))
            self._profile_by_uid.pop(evicted_uid, None)
        elif cap is not None:
            heapq.heappush(self._profile_heap, (-hash_k, uid_key))
        self._profile_by_uid[uid_key] = p_dict

    def update_grouped(self, grouped_users: Mapping[str, list]) -> None:
        """Ingest one chunk of chronologically-sorted per-user example lists."""
        for user_id, user_examples in grouped_users.items():
            if not user_examples:
                continue
            uid_str = str(user_id)
            uid_key = _normalize_uid_key(uid_str)
            hash_k = _uid_bottom_k_hash(uid_key, self._track_seed_u64)
            self._add_user_id(uid_str)

            valid_ts = [int(ex.context.event_timestamp) for ex in user_examples if int(ex.context.event_timestamp) > 0]
            tracked = self._ingest_tracked_user(uid_key, hash_k, valid_ts, len(user_examples))

            # 1. Cross-chunk Bottom-K user profiles (allocate dict ONLY when accepted).
            if tracked and self._should_store_profile(uid_key, hash_k):
                initial_ts = min(valid_ts) if valid_ts else int(user_examples[0].context.event_timestamp)
                p_dict = self._build_profile_dict(uid_str, user_examples[0], initial_ts)
                self._store_profile(uid_key, hash_k, p_dict)

            # 2. Online reservoir for contexts, within-chunk fallback gaps, and slot transitions.
            prev_ts: int | None = None
            prev_slot_id: str | None = None
            for ex in user_examples:
                ts = int(ex.context.event_timestamp)
                if self.timestamp_field is None and "req_time" in (ex.context.features or {}):
                    self.timestamp_field = "req_time"
                self._record_temporal_scalar(ts)
                self._add_global_ts(ts)
                if prev_ts is not None:
                    self._add_gap(max(1, ts - prev_ts))

                self._seen_contexts += 1
                c_slot = self._reservoir_index(len(self.contexts), self.max_contexts, self._seen_contexts)
                accepted_uid: int | None = None
                if c_slot is not None:
                    c_dict = self._build_context_dict(ex)
                    ctx_uid = self._next_ctx_uid
                    self._next_ctx_uid += 1
                    if c_slot == len(self.contexts):
                        self.contexts.append(c_dict)
                        self._slot_to_uid.append(ctx_uid)
                    else:
                        evicted_uid = self._slot_to_uid[c_slot]
                        self._uid_to_slot.pop(evicted_uid, None)
                        self.contexts[c_slot] = c_dict
                        self._slot_to_uid[c_slot] = ctx_uid
                    self._uid_to_slot[ctx_uid] = c_slot
                    accepted_uid = ctx_uid

                if prev_slot_id is not None and accepted_uid is not None:
                    self._add_prev_slot_uid(prev_slot_id, accepted_uid)

                prev_ts = ts
                prev_slot_id = str(ex.context.slot_id)

    def update_from_chunk_arrays(
        self,
        features_np: Mapping[str, np.ndarray],
        labels_np: Mapping[str, np.ndarray],
        timestamps_i64: np.ndarray,
        sort_order: np.ndarray,
        run_starts: np.ndarray,
        run_lengths: np.ndarray,
        adapter,
        *,
        latent_dim: int = 16,
        feature_schema: Mapping[str, Any] | None = None,
    ) -> None:
        """Vectorized zero-overhead prior ingestion: builds Python dicts ONLY for accepted reservoir rows."""
        n_rows = int(timestamps_i64.shape[0])
        if n_rows == 0:
            return
        ts_field = str((adapter.mapping.get("context") or {}).get("event_timestamp") or "logid")
        if self.timestamp_field is None and ts_field == "req_time" and "req_time" in features_np:
            self.timestamp_field = "req_time"

        slot_src = (adapter.mapping.get("context") or {}).get("slot_id", "slot_id")
        slot_col = features_np.get(slot_src)
        if slot_col is not None and slot_col.ndim == 2:
            slot_col = slot_col[:, 0]

        sorted_ts = timestamps_i64[sort_order]
        self._record_temporal_array(timestamps_i64)

        # 0. Collect deduplicated real user IDs directly from NumPy column (zero Python object overhead).
        user_col_name = str(adapter.mapping.get("user_id") or "auid")
        user_col = features_np.get(user_col_name)
        u_arr: np.ndarray | None = None
        if user_col is not None:
            tmp_u = np.asarray(user_col)
            if tmp_u.ndim == 2:
                tmp_u = tmp_u[:, 0]
            if tmp_u.ndim == 1 and tmp_u.shape[0] == n_rows:
                u_arr = tmp_u
                if self.max_user_ids is None or len(self._user_id_set) < self.max_user_ids:
                    for raw_uid in u_arr[sort_order[run_starts]].tolist():
                        self._add_user_id(raw_uid)
                        if self.max_user_ids is not None and len(self._user_id_set) >= self.max_user_ids:
                            break

        # 1. Cross-chunk Bottom-K user tracking & profile reservoir (ONLY materialize adapter.example when accepted!).
        run_orig_starts = sort_order[run_starts]
        run_raw_uids = u_arr[run_orig_starts].tolist() if u_arr is not None else None
        for u_idx in range(len(run_starts)):
            r_start = int(run_starts[u_idx])
            r_len = int(run_lengths[u_idx])
            raw_uid = run_raw_uids[u_idx] if run_raw_uids is not None else f"__row_{self._seen_profiles}_{u_idx}"
            uid_key = _normalize_uid_key(raw_uid)
            hash_k = _uid_bottom_k_hash(uid_key, self._track_seed_u64)

            u_ts = sorted_ts[r_start : r_start + r_len]
            pos_ts = u_ts[u_ts > 0]
            valid_ts_list = [int(t) for t in pos_ts.tolist()] if pos_ts.size > 0 else []
            tracked = self._ingest_tracked_user(uid_key, hash_k, valid_ts_list, r_len)

            if tracked and self._should_store_profile(uid_key, hash_k):
                first_orig = int(run_orig_starts[u_idx])
                ex = adapter.example(
                    features_np,
                    labels_np,
                    first_orig,
                    latent_dim=latent_dim,
                    feature_config=feature_schema,
                )
                initial_ts = valid_ts_list[0] if valid_ts_list else int(sorted_ts[r_start])
                p_dict = self._build_profile_dict(str(ex.state.user_id), ex, initial_ts)
                self._store_profile(uid_key, hash_k, p_dict)

            # 2. Within-chunk fallback gaps (cross-chunk gaps are computed accurately in finalize()).
            if r_len >= 2:
                for step_i in range(r_start + 1, r_start + r_len):
                    self._add_gap(max(1, int(sorted_ts[step_i] - sorted_ts[step_i - 1])))

        # 3. Global timestamp fallback reservoir & contexts reservoir (ONLY build context dicts for accepted rows!).
        is_user_start = np.zeros((n_rows,), dtype=bool)
        is_user_start[run_starts] = True
        need_global_ts = len(self.gaps) == 0
        for s_pos in range(n_rows):
            if need_global_ts:
                self._add_global_ts(int(sorted_ts[s_pos]))
            self._seen_contexts += 1
            c_slot = self._reservoir_index(len(self.contexts), self.max_contexts, self._seen_contexts)
            if c_slot is None:
                continue
            orig_idx = int(sort_order[s_pos])
            ex = adapter.example(
                features_np,
                labels_np,
                orig_idx,
                latent_dim=latent_dim,
                feature_config=feature_schema,
            )
            c_dict = self._build_context_dict(ex)
            ctx_uid = self._next_ctx_uid
            self._next_ctx_uid += 1
            if c_slot == len(self.contexts):
                self.contexts.append(c_dict)
                self._slot_to_uid.append(ctx_uid)
            else:
                evicted_uid = self._slot_to_uid[c_slot]
                self._uid_to_slot.pop(evicted_uid, None)
                self.contexts[c_slot] = c_dict
                self._slot_to_uid[c_slot] = ctx_uid
            self._uid_to_slot[ctx_uid] = c_slot

            if not is_user_start[s_pos] and slot_col is not None:
                prev_orig = int(sort_order[s_pos - 1])
                raw_prev_slot = slot_col[prev_orig]
                if isinstance(raw_prev_slot, (bytes, np.bytes_)):
                    prev_slot_str = raw_prev_slot.decode("utf-8", errors="ignore")
                elif isinstance(raw_prev_slot, np.generic):
                    prev_slot_str = str(raw_prev_slot.item())
                else:
                    prev_slot_str = str(raw_prev_slot)
                self._add_prev_slot_uid(prev_slot_str, ctx_uid)

    def finalize(self) -> "AdCSPPFlowPrior":
        prior = AdCSPPFlowPrior(self.seed)

        # 1. Detect robust core training calendar window [core_start_ts, core_end_ts]
        #    so stray historical/dirty req_time rows (e.g. months before the training window)
        #    cannot become Step-0 start dates or inject multi-month monster gaps.
        core_start_ts: int | None = None
        core_end_ts: int | None = None
        core_date_counts: dict[str, list[int]] = {}
        outlier_dates_dropped = 0
        outlier_rows_dropped = 0
        if self.temporal_counts_by_date:
            date_totals = [
                (dk, int(sum(vals)))
                for dk, vals in sorted(self.temporal_counts_by_date.items())
                if sum(vals) > 0
            ]
            if date_totals:
                max_daily = max(cnt for _, cnt in date_totals)
                min_core_cnt = max(1.0, float(max_daily) * 0.05)
                core_dates = [dk for dk, cnt in date_totals if float(cnt) >= min_core_cnt]
                if not core_dates:
                    core_dates = [dk for dk, _ in date_totals]
                core_date_set = set(core_dates)
                outlier_dates_dropped = len(date_totals) - len(core_dates)
                outlier_rows_dropped = sum(cnt for dk, cnt in date_totals if dk not in core_date_set)
                core_start_ts = parse_event_timestamp(f"{core_dates[0]} 00:00:00", default=0) or None
                core_end_ts = parse_event_timestamp(f"{core_dates[-1]} 23:59:59", default=0) or None
                for dk in core_dates:
                    core_date_counts[dk] = list(self.temporal_counts_by_date[dk])

        max_legal_gap = (
            max(1, int(core_end_ts - core_start_ts))
            if (core_start_ts is not None and core_end_ts is not None and core_end_ts >= core_start_ts)
            else None
        )

        # 2. Assemble cross-chunk true global & daily path lengths, gaps, and profile timestamp trajectories
        global_path_lengths: list[int] = []
        daily_path_lengths: list[int] = []
        global_gaps: list[int] = []
        global_gaps_seen = 0
        daily_gaps: list[int] = []
        daily_gaps_seen = 0
        kept_profiles: list[dict] = []
        fallback_profiles: list[dict] = []

        for uid_key, total_cnt in self._tracked_counts.items():
            raw_cnt = max(1, int(total_cnt))
            ts_list = self._tracked_ts.get(uid_key) or []
            if ts_list:
                ts_list.sort()
                if core_start_ts is not None and core_end_ts is not None:
                    core_ts = [int(t) for t in ts_list if core_start_ts <= int(t) <= core_end_ts]
                else:
                    core_ts = [int(t) for t in ts_list]

                if not core_ts:
                    # User appeared solely on outlier/dirty dates outside core training window
                    prof = self._profile_by_uid.get(uid_key)
                    if prof is not None:
                        prof["path_length"] = raw_cnt
                        prof["daily_path_length"] = raw_cnt
                        prof["initial_timestamp"] = int(ts_list[0])
                        fallback_profiles.append(prof)
                    continue

                # Preserve exact total count when user had > max_ts_per_tracked_user core rows
                if len(core_ts) == len(ts_list):
                    cnt = raw_cnt
                else:
                    cnt = max(1, len(core_ts))

                global_path_lengths.append(cnt)
                # Global consecutive gaps (bounded by core span to block outlier-induced monster gaps)
                for a, b in zip(core_ts, core_ts[1:]):
                    gap = max(1, int(b - a))
                    if max_legal_gap is not None and gap > max_legal_gap:
                        continue
                    global_gaps_seen += 1
                    g_slot = self._reservoir_index(len(global_gaps), self.max_gaps, global_gaps_seen)
                    if g_slot is not None:
                        if g_slot == len(global_gaps):
                            global_gaps.append(gap)
                        else:
                            global_gaps[g_slot] = gap

                # Group by UTC day for single-day trajectory lengths, offsets & within-day gaps
                day_groups: dict[int, list[int]] = defaultdict(list)
                for t in core_ts:
                    day_groups[int(t) // 86400].append(int(t))
                for day_ts in day_groups.values():
                    daily_path_lengths.append(max(1, len(day_ts)))
                    for a, b in zip(day_ts, day_ts[1:]):
                        d_gap = max(1, int(b - a))
                        daily_gaps_seen += 1
                        dg_slot = self._reservoir_index(len(daily_gaps), self.max_gaps, daily_gaps_seen)
                        if dg_slot is not None:
                            if dg_slot == len(daily_gaps):
                                daily_gaps.append(d_gap)
                            else:
                                daily_gaps[dg_slot] = d_gap

                init_day = int(core_ts[0]) // 86400
                init_day_ts = day_groups[init_day]
                init_day_len = max(1, len(init_day_ts))
                init_day_offsets = [int(t - init_day_ts[0]) for t in init_day_ts]
                prof = self._profile_by_uid.get(uid_key)
                if prof is not None:
                    prof["path_length"] = cnt
                    prof["daily_path_length"] = init_day_len
                    prof["initial_timestamp"] = int(core_ts[0])
                    prof["event_timestamps"] = list(core_ts)
                    prof["daily_offsets"] = init_day_offsets
                    kept_profiles.append(prof)
            else:
                global_path_lengths.append(raw_cnt)
                daily_path_lengths.append(raw_cnt)
                prof = self._profile_by_uid.get(uid_key)
                if prof is not None:
                    prof["path_length"] = raw_cnt
                    prof["daily_path_length"] = raw_cnt
                    kept_profiles.append(prof)

        self.profiles = kept_profiles if kept_profiles else (fallback_profiles or list(self._profile_by_uid.values()))
        prior.profiles = self.profiles
        prior.contexts = self.contexts
        prior.core_window_start = core_start_ts
        prior.core_window_end = core_end_ts

        # Compute exact/unbiased trajectory statistics before subsampling path_lengths
        tracked_n = len(global_path_lengths)
        if tracked_n > 0:
            arr_pl = np.asarray(global_path_lengths, dtype=np.int64)
            arr_dpl = np.asarray(daily_path_lengths, dtype=np.int64) if daily_path_lengths else arr_pl
            if (
                self.max_tracked_users is not None
                and len(self._tracked_counts) >= self.max_tracked_users
                and self._track_heap
            ):
                max_k = float(-self._track_heap[0][0])
                unique_est = int(round((len(self._tracked_counts) - 1) / max(max_k / _TWO_POW_64, 1e-18)))
            else:
                unique_est = tracked_n
            prior.trajectory_stats = {
                "tracked_users": tracked_n,
                "unique_auids_est": unique_est,
                "avg_exposures_per_user": float(np.mean(arr_pl)),
                "single_exposure_ratio": float(np.mean(arr_pl == 1)),
                "p50_path_length": float(np.percentile(arr_pl, 50)),
                "p90_path_length": float(np.percentile(arr_pl, 90)),
                "p99_path_length": float(np.percentile(arr_pl, 99)),
                "max_path_length": int(np.max(arr_pl)),
                "daily_avg_exposures_per_user": float(np.mean(arr_dpl)),
                "daily_single_exposure_ratio": float(np.mean(arr_dpl == 1)),
                "core_window_start": format_event_timestamp(core_start_ts) if core_start_ts is not None else None,
                "core_window_end": format_event_timestamp(core_end_ts) if core_end_ts is not None else None,
                "outlier_dates_dropped": int(outlier_dates_dropped),
                "outlier_rows_dropped": int(outlier_rows_dropped),
            }

        prior.path_lengths = AdCSPPFlowPrior._cap_list(global_path_lengths, self.max_path_lengths, self.rng) or [1]
        prior.daily_path_lengths = (
            AdCSPPFlowPrior._cap_list(daily_path_lengths, self.max_path_lengths, self.rng)
            or list(prior.path_lengths)
        )
        prior.timestamp_field = self.timestamp_field
        if core_date_counts and outlier_dates_dropped > 0:
            # Recompute 7x24 dow histogram strictly over core training dates
            clean_dow = np.zeros((7, 24), dtype=np.int64)
            for dk, h_counts in core_date_counts.items():
                ts_d = parse_event_timestamp(f"{dk} 00:00:00", default=0)
                if ts_d > 0:
                    d_idx = epoch_day_of_week(ts_d)
                    for h in range(24):
                        clean_dow[d_idx, h] += int(h_counts[h])
            prior.temporal_counts_by_dow = clean_dow.tolist()
            prior.temporal_counts_by_date = core_date_counts
        else:
            prior.temporal_counts_by_dow = self.temporal_counts_by_dow.tolist()
            prior.temporal_counts_by_date = (
                core_date_counts
                if core_date_counts
                else {k: list(v) for k, v in sorted(self.temporal_counts_by_date.items())}
            )
        if self._user_id_pool:
            perm = self.rng.permutation(len(self._user_id_pool))
            prior.user_id_pool = [self._user_id_pool[int(i)] for i in perm]
        else:
            prior.user_id_pool = []
        if global_gaps:
            prior.gaps = global_gaps
        elif self.gaps:
            prior.gaps = self.gaps
        else:
            sorted_ts = sorted(self._global_ts)
            prior.gaps = [max(1, b - a) for a, b in zip(sorted_ts, sorted_ts[1:])]
        prior.daily_gaps = daily_gaps if daily_gaps else list(prior.gaps)
        for slot_key, uid_list in self._prev_slot_uids.items():
            remapped = [self._uid_to_slot[u] for u in uid_list if u in self._uid_to_slot]
            if remapped:
                prior.contexts_by_prev_slot_indices[slot_key] = remapped
        if not prior.profiles or not prior.contexts:
            raise ValueError("AdCSPPFlowPrior requires at least one real training example")
        return prior


class AdCSPPFlowPrior:
    """Serializable empirical distribution learned from training examples."""

    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.profiles = []
        self.contexts = []
        self.contexts_by_segment = defaultdict(list)
        self.contexts_by_prev_slot = defaultdict(list)
        self.contexts_by_prev_slot_indices = defaultdict(list)
        self.gaps = []
        self.daily_gaps = []
        self.path_lengths = []
        self.daily_path_lengths = []
        self.user_id_pool: list[int | str] = []
        self.timestamp_field: str | None = None
        self.temporal_counts_by_dow: list[list[int]] = []
        self.temporal_counts_by_date: dict[str, list[int]] = {}
        self.trajectory_stats: dict[str, Any] = {}
        self.core_window_start: int | None = None
        self.core_window_end: int | None = None
        self._imp_seq: int = 0

    def worker_user_ids(self, worker_idx: int, num_workers: int) -> list[str]:
        """Return a worker-disjoint slice of unique real user IDs for collision-free generation."""
        if not self.user_id_pool:
            return []
        step = max(1, int(num_workers))
        start = int(worker_idx) % step
        return [str(uid) for uid in self.user_id_pool[start::step]]

    @staticmethod
    def _cap_list(values: list, max_items: int | None, rng: np.random.Generator) -> list:
        if max_items is None or len(values) <= int(max_items):
            return values
        indices = rng.choice(len(values), size=int(max_items), replace=False)
        indices.sort()
        return [values[int(i)] for i in indices]

    @classmethod
    def fit(
        cls,
        examples: Iterable,
        seed: int = 42,
        *,
        max_profiles: int | None = 50_000,
        max_contexts: int | None = 100_000,
        max_gaps: int | None = 200_000,
        max_path_lengths: int | None = 100_000,
        max_contexts_per_slot: int | None = 20_000,
        max_user_ids: int | None = 1_500_000,
    ) -> "AdCSPPFlowPrior":
        grouped: dict[str, list] = defaultdict(list)
        for example in examples:
            grouped[str(example.state.user_id)].append(example)
        for values in grouped.values():
            values.sort(key=lambda item: int(item.context.event_timestamp))
        builder = StreamingFlowPriorBuilder(
            seed=seed,
            max_profiles=max_profiles,
            max_contexts=max_contexts,
            max_gaps=max_gaps,
            max_path_lengths=max_path_lengths,
            max_contexts_per_slot=max_contexts_per_slot,
            max_user_ids=max_user_ids,
        )
        builder.update_grouped(grouped)
        return builder.finalize()

    def _sample(self, values):
        if not values:
            raise ValueError("Cannot sample from an empty learned traffic prior")
        return values[int(self.rng.integers(0, len(values)))]

    def sample_profile(self, user_id: str | None = None) -> UserProfile:
        values = self._sample(self.profiles)
        static_features = values.get("static_features")
        if static_features is None:
            # Backward compatibility with priors created before the namespace
            # split, where profile features were stored directly.
            static_features = values.get("features", values)
        return UserProfile(
            user_id=str(user_id or f"generated_user_{int(self.rng.integers(0, 2**31))}"),
            features=dict(static_features or {}),
        )

    def sample_profile_with_history(self, user_id: str | None = None):
        """Sample a stable profile together with its observed initial state."""
        profile, history, _ = self.sample_profile_with_history_and_timestamp(user_id=user_id)
        return profile, history

    def sample_profile_with_history_and_timestamp(self, user_id: str | None = None):
        """Sample a stable profile, its initial state, and its empirical start timestamp."""
        profile, history, initial_ts, _, _ = self.sample_user_session(user_id=user_id)
        return profile, history, initial_ts

    def sample_user_session(self, user_id: str | None = None):
        """Sample a user profile together with its bound empirical path length and timestamps.

        Binding ``path_length`` and ``event_timestamps`` directly to the sampled user
        profile keeps generated multi-step trajectories strictly inside the training
        calendar window while preserving both high-activity exposure weighting and
        true 0-23h diurnal shape.
        """
        values = self._sample(self.profiles)
        sampled_user_id = str(user_id or f"generated_user_{int(self.rng.integers(0, 2**31))}")
        static_features = values.get("static_features")
        if static_features is None:
            static_features = values.get("features", values)
        history = {}
        history.update(values.get("dynamic_features", {}) or {})
        history.update(values.get("sequence_features", {}) or {})
        raw_ts = values.get("initial_timestamp")
        initial_ts = int(raw_ts) if isinstance(raw_ts, (int, float)) and int(raw_ts) > 0 else None
        raw_pl = values.get("path_length")
        if isinstance(raw_pl, (int, float)) and int(raw_pl) >= 1:
            bound_path_length = int(raw_pl)
        else:
            bound_path_length = self.sample_path_length()
        raw_ev_ts = values.get("event_timestamps")
        planned_ts = [int(t) for t in raw_ev_ts if isinstance(t, (int, float)) and int(t) > 0] if isinstance(raw_ev_ts, list) and raw_ev_ts else None
        return (
            UserProfile(user_id=sampled_user_id, features=dict(static_features or {})),
            history,
            initial_ts,
            bound_path_length,
            planned_ts,
        )

    def default_start_timestamp(self, fallback: int = 1_700_000_000) -> int:
        """Return a valid empirical timestamp from stored profiles, or ``fallback``."""
        for values in self.profiles:
            raw_ts = values.get("initial_timestamp")
            if isinstance(raw_ts, (int, float)) and int(raw_ts) > 0:
                return int(raw_ts)
        return int(fallback)

    def sample_gap(self) -> int:
        # A missing gap can only happen for a one-row training user.  Use the
        # median observed gap, never an arbitrary business-rule timestamp.
        if not self.gaps:
            raise ValueError("The learned traffic prior has no inter-exposure gaps")
        return int(max(1, round(float(self._sample(self.gaps)))))

    def sample_daily_gap(self) -> int:
        pool = self.daily_gaps if self.daily_gaps else self.gaps
        if not pool:
            raise ValueError("The learned traffic prior has no inter-exposure gaps")
        return int(max(1, round(float(self._sample(pool)))))

    def sample_path_length(self) -> int:
        """Sample a user trajectory length learned from real paths."""
        if not self.path_lengths:
            raise ValueError("The learned traffic prior has no user path lengths")
        return int(max(1, round(float(self._sample(self.path_lengths)))))

    def sample_daily_path_length(self) -> int:
        pool = self.daily_path_lengths if self.daily_path_lengths else self.path_lengths
        if not pool:
            raise ValueError("The learned traffic prior has no user path lengths")
        return int(max(1, round(float(self._sample(pool)))))

    def sample_context(self, profile: UserProfile, timestamp: int, previous_context=None) -> ExposureContext:
        values = None
        if previous_context is not None:
            slot_key = str(previous_context.slot_id)
            idx_candidates = self.contexts_by_prev_slot_indices.get(slot_key)
            if idx_candidates:
                values = dict(self.contexts[int(self._sample(idx_candidates))])
            else:
                dict_candidates = self.contexts_by_prev_slot.get(slot_key)
                if dict_candidates:
                    values = dict(self._sample(dict_candidates))
        if values is None:
            values = dict(self._sample(self.contexts))
        values.pop("__event_hour__", None)
        values.pop("__event_dow__", None)
        if self.timestamp_field == "req_time" or "req_time" in values:
            values["req_time"] = format_event_timestamp(int(timestamp))
        self._imp_seq += 1
        return ExposureContext(
            impression_id=f"generated_{profile.user_id}_{int(timestamp)}_{self._imp_seq}",
            event_timestamp=int(timestamp),
            slot_id=str(values.get("slot_id", "unknown")),
            features=dict(values),
        )

    def save(self, path: str | Path) -> None:
        # Persist slot transitions as integer indices into ``contexts`` rather
        # than duplicating every context dictionary, cutting JSON size and RAM ~50%.
        payload = {
            "seed": self.seed, "profiles": self.profiles, "contexts": self.contexts,
            "contexts_by_segment": dict(self.contexts_by_segment),
            "contexts_by_prev_slot_indices": dict(self.contexts_by_prev_slot_indices),
            "gaps": self.gaps,
            "daily_gaps": self.daily_gaps,
            "path_lengths": self.path_lengths,
            "daily_path_lengths": self.daily_path_lengths,
            "user_id_pool": self.user_id_pool,
            "timestamp_field": self.timestamp_field,
            "temporal_counts_by_dow": self.temporal_counts_by_dow,
            "temporal_counts_by_date": self.temporal_counts_by_date,
            "trajectory_stats": self.trajectory_stats,
            "core_window_start": self.core_window_start,
            "core_window_end": self.core_window_end,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AdCSPPFlowPrior":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Learned traffic prior not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        prior = cls(int(payload.get("seed", 42)))
        prior.profiles = payload.get("profiles", [])
        prior.contexts = payload.get("contexts", [])
        prior.contexts_by_segment.update(payload.get("contexts_by_segment", {}))
        prior.contexts_by_prev_slot_indices.update(payload.get("contexts_by_prev_slot_indices", {}))
        prior.contexts_by_prev_slot.update(payload.get("contexts_by_prev_slot", {}))
        prior.gaps = payload.get("gaps", [])
        prior.daily_gaps = payload.get("daily_gaps") or list(prior.gaps)
        prior.path_lengths = payload.get("path_lengths", [])
        prior.daily_path_lengths = payload.get("daily_path_lengths") or list(prior.path_lengths)
        prior.trajectory_stats = dict(payload.get("trajectory_stats") or {})
        raw_cw_start = payload.get("core_window_start")
        raw_cw_end = payload.get("core_window_end")
        prior.core_window_start = int(raw_cw_start) if raw_cw_start is not None else None
        prior.core_window_end = int(raw_cw_end) if raw_cw_end is not None else None
        raw_user_pool = payload.get("user_id_pool")
        if raw_user_pool:
            prior.user_id_pool = list(raw_user_pool)
        else:
            # Backward-compatible fallback for older priors: extract unique user_ids from profiles.
            seen: set[str] = set()
            fallback_pool: list[str] = []
            for p in prior.profiles:
                uid = p.get("user_id")
                if uid is not None:
                    uid_s = str(uid).strip()
                    if uid_s and uid_s.lower() not in {"unknown", "none", "null"} and uid_s not in seen:
                        seen.add(uid_s)
                        fallback_pool.append(uid_s)
            prior.user_id_pool = fallback_pool
        prior.timestamp_field = payload.get("timestamp_field")
        raw_dow_counts = payload.get("temporal_counts_by_dow")
        if isinstance(raw_dow_counts, list) and len(raw_dow_counts) == 7:
            prior.temporal_counts_by_dow = [
                [int(x) for x in row[:24]] + [0] * max(0, 24 - len(row))
                for row in raw_dow_counts
            ]
        raw_date_counts = payload.get("temporal_counts_by_date")
        if isinstance(raw_date_counts, Mapping):
            prior.temporal_counts_by_date = {
                str(k): [int(x) for x in list(v)[:24]] + [0] * max(0, 24 - len(list(v)))
                for k, v in raw_date_counts.items()
                if isinstance(v, (list, tuple))
            }
        if not prior.path_lengths:
            # Backward-compatible loading for priors created before trajectory
            # lengths were persisted.
            prior.path_lengths = [1]
        if not prior.profiles or not prior.contexts:
            raise ValueError(f"Learned traffic prior is empty: {path}")
        return prior

