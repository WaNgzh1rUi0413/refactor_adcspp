"""Multi-process parallel streaming workers for high-throughput AdCSPP generation."""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from inputs.adcsp.feature_map_decoder import FeatureMapDecoder
from models.adcsp.conditional import ConditionSpec, ConditionalPriorSampler
from models.adcsp.evaluation import StreamingConstraintEvaluator, StreamingDistributionEvaluator
from models.adcsp.fast_inference import FastAdCSPPModel
from models.adcsp.flow_prior import AdCSPPFlowPrior
from models.adcsp.generator import AdCSPPPathGenerator
from models.adcsp.joint_generator import JointTrafficGenerator
from models.adcsp.runtime_utils import format_event_timestamp, parse_event_timestamp
from models.adcsp.state import UserStateBuilder

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _fast_json_loads(line: str | bytes) -> Any:
    if _orjson is not None:
        return _orjson.loads(line)
    return json.loads(line)


def _fast_json_dumps_line(row: Mapping[str, Any]) -> str:
    if _orjson is not None:
        return _orjson.dumps(row).decode("utf-8") + "\n"
    return json.dumps(row, ensure_ascii=False) + "\n"


_CLK_PAIRED_SEQS = (
    "auid_hwdsp_clk_slotid_seq_time_365d",
)
_CONV_PAIRED_SEQS = (
    "auid_hwdsp_conv_slotid_seq_time_365d",
    "auid_hwdsp_conv_evttyp_seq_time_365d",
    "auid_hwdsp_conv_ocpx_trgt_seq_time_365d",
)


def _filter_future_ts_group(
    row: dict[str, Any],
    ts_key: str,
    paired_keys: tuple[str, ...],
    row_ts: int,
) -> None:
    """Drop future-timestamp entries and enforce reverse-chronological order symmetrically."""
    ts_seq = row.get(ts_key)
    if not isinstance(ts_seq, list) or not ts_seq:
        return
    n_ts = len(ts_seq)
    parsed: list[int] = []
    has_future = False
    for item in ts_seq:
        iv = 0
        if type(item) is int:
            iv = item
        elif type(item) is str:
            try:
                iv = int(item)
            except ValueError:
                iv = 0
        else:
            try:
                iv = int(item)
            except (TypeError, ValueError):
                iv = 0
        parsed.append(iv)
        # Only compare actual epoch timestamps (>= 1e9); raw featuremap indices
        # or non-numeric placeholders are left untouched.
        if iv >= 1_000_000_000 and iv > row_ts:
            has_future = True

    indices = (
        [i for i, iv in enumerate(parsed) if not (iv >= 1_000_000_000 and iv > row_ts)]
        if has_future
        else list(range(n_ts))
    )

    # Verify reverse-chronological order among valid epoch timestamps (>= 1e9)
    needs_sort = False
    prev_valid: int | None = None
    for i in indices:
        iv = parsed[i]
        if iv >= 1_000_000_000:
            if prev_valid is not None and iv > prev_valid:
                needs_sort = True
                break
            prev_valid = iv

    if not has_future and not needs_sort:
        return

    if needs_sort:
        # Stably sort valid epoch timestamps descending while keeping non-epoch slots in place
        valid_pos = [pos for pos, i in enumerate(indices) if parsed[i] >= 1_000_000_000]
        sorted_valid = sorted((indices[pos] for pos in valid_pos), key=lambda i: parsed[i], reverse=True)
        for pos, new_i in zip(valid_pos, sorted_valid):
            indices[pos] = new_i

    row[ts_key] = [ts_seq[i] for i in indices]
    for pkey in paired_keys:
        pseq = row.get(pkey)
        if isinstance(pseq, list) and len(pseq) == n_ts:
            row[pkey] = [pseq[i] for i in indices]


_INTERNAL_TRACKING_FIELDS = frozenset({
    "exposure_count",
    "last_exposure_slot",
    "last_exposure_timestamp",
    "click_count",
    "last_click_slot",
    "last_click_timestamp",
    "conversion_count",
    "last_conversion_timestamp",
})


def sanitize_row_history_timestamps(row: dict[str, Any]) -> dict[str, Any]:
    """Remove inherited future-timestamp dirty entries from decoded history sequences."""
    raw_ts = row.get("last_exposure_timestamp")
    row_ts = 0
    if isinstance(raw_ts, (int, np.integer)) and not isinstance(raw_ts, bool):
        row_ts = int(raw_ts)
    elif raw_ts is not None:
        row_ts = parse_event_timestamp(raw_ts, default=0)
    if row_ts <= 0 and "req_time" in row and row["req_time"] is not None:
        row_ts = parse_event_timestamp(row["req_time"], default=0)
    if row_ts <= 0 and "logid" in row and row["logid"] is not None:
        row_ts = parse_event_timestamp(row["logid"], default=0)
    if row_ts <= 0:
        return row
    _filter_future_ts_group(row, "auid_hwdsp_clk_ts_seq_time_365d", _CLK_PAIRED_SEQS, row_ts)
    _filter_future_ts_group(row, "auid_hwdsp_conv_ts_seq_time_365d", _CONV_PAIRED_SEQS, row_ts)
    return row


def jsonable(value: Any) -> Any:
    if hasattr(value, "numpy"):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def format_traffic_row(
    step: Mapping[str, Any],
    *,
    include_decode_hints: bool = False,
    include_internal_fields: bool = False,
    allowed_output_fields: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Serialize one exposure step using strictly pre-exposure (``state_before``) features.

    Writing ``state_before`` guarantees:
    1. Zero future label leakage (clicks/conversions occurring after ``req_time``
       never appear in the current exposure's historical sequences).
    2. Zero cross-exposure contamination when a subsequent exposure arrives
       before an earlier exposure's click/conversion window closes.
    3. A uniform output schema across non-click, click, and conversion rows.

    By default (``include_internal_fields=False``), simulator tracking fields
    (``exposure_count``, ``last_exposure_*``, ``click_count``, ``last_click_*``,
    ``conversion_count``, ``last_conversion_timestamp``) are omitted so output
    rows contain only training features plus ``is_click`` / ``is_conversion``.
    """
    context = step["context"]
    if isinstance(context, dict):
        context_features = dict(context.get("features", {}) or {})
        slot_id = context.get("slot_id", "unknown")
        event_timestamp = context.get("event_timestamp", step["timestamp"])
        impression_id = context.get("impression_id")
    else:
        context_features = dict(getattr(context, "features", {}) or {})
        slot_id = context.slot_id
        event_timestamp = context.event_timestamp
        impression_id = getattr(context, "impression_id", None)
    state_before = step.get("state_before")
    row: dict[str, Any] = {}
    before_dyn: dict[str, Any] = {}
    if state_before is not None:
        static_features = getattr(state_before, "static_features", {}) or {}
        row.update(dict(static_features.get("features", static_features) or {}))
        before_dyn = dict(getattr(state_before, "dynamic_features", {}) or {})
        if include_internal_fields:
            row.update(before_dyn)
        else:
            for dyn_key, dyn_val in before_dyn.items():
                if dyn_key not in _INTERNAL_TRACKING_FIELDS:
                    row[dyn_key] = dyn_val
    row.update(context_features)
    event_ts_int = int(event_timestamp) if isinstance(event_timestamp, (int, float, np.integer, np.floating)) and not isinstance(event_timestamp, bool) else 0
    logid_value = context_features.get("logid")
    if logid_value is None:
        logid_value = impression_id if impression_id else event_timestamp
    row.update({
        "auid": step["user_id"],
        "slot_id": slot_id,
        "logid": logid_value,
        "is_click": int(step["is_click"]),
        "is_conversion": int(step["is_conversion"]),
    })
    if include_internal_fields:
        row.update({
            # Strictly pre-exposure counters + current exposure snapshot (uniform schema).
            "exposure_count": int(before_dyn.get("exposure_count", 0)) + 1,
            "last_exposure_slot": slot_id,
            "last_exposure_timestamp": event_ts_int if event_ts_int > 0 else event_timestamp,
            "click_count": int(before_dyn.get("click_count", 0)),
            "last_click_slot": before_dyn.get("last_click_slot"),
            "last_click_timestamp": before_dyn.get("last_click_timestamp"),
            "conversion_count": int(before_dyn.get("conversion_count", 0)),
            "last_conversion_timestamp": before_dyn.get("last_conversion_timestamp"),
        })
    if "req_time" in row or "req_time" in context_features:
        if event_ts_int > 0:
            row["req_time"] = format_event_timestamp(event_ts_int)
    if state_before is not None:
        for seq_key in (
            "auid_hwdsp_clk_slotid_seq_time_365d",
            "auid_hwdsp_clk_ts_seq_time_365d",
            "auid_hwdsp_conv_slotid_seq_time_365d",
            "auid_hwdsp_conv_ts_seq_time_365d",
            "auid_hwdsp_conv_evttyp_seq_time_365d",
            "auid_hwdsp_conv_ocpx_trgt_seq_time_365d",
            "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h",
        ):
            row.setdefault(seq_key, [])
        for name, values in state_before.sequence_features.items():
            row[name] = list(values)
    if allowed_output_fields is not None:
        allowed = set(allowed_output_fields)
        if include_internal_fields:
            allowed.update(_INTERNAL_TRACKING_FIELDS)
        row = {k: v for k, v in row.items() if k in allowed}
    elif not include_internal_fields:
        for key in _INTERNAL_TRACKING_FIELDS:
            row.pop(key, None)
    if state_before is not None and include_decode_hints:
        raw_sources = getattr(state_before, "sequence_value_sources", None) or {}
        hints = {
            name: list(sources)
            for name, sources in raw_sources.items()
            if name in row and any(src is not None for src in sources)
        }
        if hints:
            row["__seq_sources__"] = hints
    return jsonable(row)


def _load_post_decoder(decode_cfg: Mapping[str, Any] | None) -> FeatureMapDecoder | None:
    if not decode_cfg:
        return None
    fmap_path = decode_cfg.get("featuremap_path")
    if not fmap_path:
        return None
    try:
        return FeatureMapDecoder.from_file(
            fmap_path,
            known_feature_names=decode_cfg.get("known_feature_names"),
            only_feature_names=decode_cfg.get("only_feature_names"),
            build_global_reverse_map=False,
        )
    except Exception:
        return None


def _open_writer(shard_path: str | None):
    if not shard_path:
        return None
    path = Path(shard_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("w", encoding="utf-8", buffering=1024 * 1024)


def run_v1_prior_worker(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Generate V1 prior-only user trajectories in a worker and stream raw JSONL."""
    model = FastAdCSPPModel(
        payload["compiled_weights"],
        max_sequence_length=int(payload["max_sequence_length"]),
        click_hazard_scale=float(payload.get("click_hazard_scale", 1.0)),
        conversion_hazard_scale=float(payload.get("conversion_hazard_scale", 1.0)),
    )
    base_prior = AdCSPPFlowPrior.load(payload["prior_path"])
    worker_seed = int(payload["seed"])
    base_prior.rng = np.random.default_rng(worker_seed)

    worker_idx = int(payload.get("worker_idx", 0))
    num_workers = max(1, int(payload.get("num_workers", 1)))
    cond_payload = payload.get("condition_spec")
    condition_spec = ConditionSpec.from_dict(cond_payload) if cond_payload else None
    if condition_spec is not None and condition_spec.has_any_constraint:
        prior = ConditionalPriorSampler(
            base_prior,
            condition_spec,
            worker_idx=worker_idx,
            num_workers=num_workers,
        )
    else:
        prior = base_prior

    generator = AdCSPPPathGenerator(
        model,
        click_window_seconds=int(payload["click_window_seconds"]),
        conversion_window_seconds=int(payload["conversion_window_seconds"]),
        max_sequence_length=int(payload["max_sequence_length"]),
        seed=worker_seed,
    )

    target_records = payload.get("target_records")
    num_users = payload.get("num_users")
    configured_steps = payload.get("configured_steps")
    raw_start_ts = payload.get("start_timestamp")
    fixed_start_timestamp = int(raw_start_ts) if raw_start_ts is not None else None
    sample = bool(payload["sample"])
    latent_dim = int(payload["latent_dim"])
    user_offset = int(payload["user_offset"])
    use_real_user_ids = bool(payload.get("use_real_user_ids", False))
    real_uid_slice = prior.worker_user_ids(worker_idx, num_workers) if use_real_user_ids else []
    real_uid_overflow = 0
    keep_in_memory = bool(payload.get("keep_in_memory", False))
    shard_path = payload.get("shard_path")
    fmap_path = (payload.get("decode_cfg") or {}).get("featuremap_path")
    include_decode_hints = bool(fmap_path and Path(str(fmap_path)).exists())
    include_internal_fields = bool(payload.get("include_internal_fields", False))
    raw_allowed = payload.get("allowed_output_fields")
    allowed_output_fields = frozenset(raw_allowed) if raw_allowed is not None else None

    dist_eval = StreamingDistributionEvaluator()
    constraint_eval = StreamingConstraintEvaluator()
    trajectories: list[dict] = []
    all_events: list[dict] = []
    generated_users = 0
    step_count = 0

    handle = _open_writer(shard_path)
    try:
        while (target_records is not None and step_count < int(target_records)) or (
            target_records is None and generated_users < int(num_users)
        ):
            user_index = user_offset + generated_users
            if use_real_user_ids and generated_users < len(real_uid_slice):
                assigned_user_id = real_uid_slice[generated_users]
            else:
                if use_real_user_ids:
                    real_uid_overflow += 1
                assigned_user_id = f"generated_user_{user_index}"
            if hasattr(prior, "sample_user_session"):
                session = prior.sample_user_session(user_id=assigned_user_id)
                if len(session) >= 5:
                    profile, history, empirical_ts, bound_steps, sampled_planned_ts = session[:5]
                else:
                    profile, history, empirical_ts, bound_steps = session[:4]
                    sampled_planned_ts = None
            else:
                profile, history, empirical_ts = prior.sample_profile_with_history_and_timestamp(
                    user_id=assigned_user_id
                )
                bound_steps = None
                sampled_planned_ts = None
            state = UserStateBuilder.build(profile, aggregate_features=history, latent_dim=latent_dim)
            use_empirical_start = fixed_start_timestamp is None
            user_start_ts = (
                fixed_start_timestamp
                if fixed_start_timestamp is not None
                else (empirical_ts if empirical_ts is not None else prior.default_start_timestamp())
            )
            step_target = configured_steps if configured_steps is not None else bound_steps
            if (
                condition_spec is not None
                and condition_spec.clamp_to_window
                and condition_spec.window_end is not None
            ):
                window_max_ts = int(condition_spec.window_end)
            elif use_empirical_start:
                raw_core_end = getattr(base_prior, "core_window_end", None)
                window_max_ts = int(raw_core_end) if raw_core_end is not None else None
            else:
                window_max_ts = None
            planned_ts = sampled_planned_ts if use_empirical_start else None
            steps = generator.generate(
                state=state,
                prior=prior,
                num_steps=step_target,
                start_timestamp=user_start_ts,
                sample=sample,
                first_step_at_start=use_empirical_start,
                max_timestamp=window_max_ts,
                planned_timestamps=planned_ts,
            )
            if target_records is not None:
                remaining = int(target_records) - step_count
                if len(steps) > remaining:
                    steps = steps[:remaining]

            if generator.last_result is not None:
                constraint_eval.update_user_events(generator.last_result.events)
                if keep_in_memory:
                    all_events.extend(generator.last_result.events)

            for step in steps:
                step_dict = step.to_dict()
                row = format_traffic_row(
                    step_dict,
                    include_decode_hints=include_decode_hints,
                    include_internal_fields=include_internal_fields,
                    allowed_output_fields=allowed_output_fields,
                )
                dist_eval.update_row(row)
                if handle is not None:
                    if not include_decode_hints:
                        sanitize_row_history_timestamps(row)
                    handle.write(_fast_json_dumps_line(row))
                if keep_in_memory:
                    trajectories.append(step_dict)
                step_count += 1
            generated_users += 1
    finally:
        if handle is not None:
            handle.close()

    return {
        "user_count": generated_users,
        "step_count": step_count,
        "real_uid_overflow": real_uid_overflow,
        "shard_path": shard_path,
        "dist_state": dist_eval.to_state_dict(),
        "constraint_report": constraint_eval.finalize(),
        "trajectories": trajectories if keep_in_memory else None,
        "events": all_events if keep_in_memory else None,
    }


def run_v1_dataset_worker(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Roll out or extend dataset-seeded user paths in a worker and stream raw JSONL."""
    model = FastAdCSPPModel(
        payload["compiled_weights"],
        max_sequence_length=int(payload["max_sequence_length"]),
    )
    worker_seed = int(payload["seed"])
    prior_path = payload.get("prior_path")
    prior = AdCSPPFlowPrior.load(prior_path) if prior_path else None
    if prior is not None:
        prior.rng = np.random.default_rng(worker_seed)

    generator = AdCSPPPathGenerator(
        model,
        click_window_seconds=int(payload["click_window_seconds"]),
        conversion_window_seconds=int(payload["conversion_window_seconds"]),
        max_sequence_length=int(payload["max_sequence_length"]),
        seed=worker_seed,
    )

    target_records = payload.get("target_records")
    configured_steps = payload.get("configured_steps")
    raw_start_ts = payload.get("start_timestamp")
    default_start_ts = int(raw_start_ts) if raw_start_ts is not None else 1_700_000_000
    fixed_start_ts = int(raw_start_ts) if raw_start_ts is not None else None
    sample = bool(payload["sample"])
    latent_dim = int(payload.get("latent_dim", model.latent_dim))
    user_offset = int(payload.get("user_offset", 0))
    keep_in_memory = bool(payload.get("keep_in_memory", False))
    shard_path = payload.get("shard_path")
    fmap_path = (payload.get("decode_cfg") or {}).get("featuremap_path")
    include_decode_hints = bool(fmap_path and Path(str(fmap_path)).exists())
    include_internal_fields = bool(payload.get("include_internal_fields", False))
    raw_allowed = payload.get("allowed_output_fields")
    allowed_output_fields = frozenset(raw_allowed) if raw_allowed is not None else None
    user_items = payload["user_items"]

    dist_eval = StreamingDistributionEvaluator()
    constraint_eval = StreamingConstraintEvaluator()
    trajectories: list[dict] = []
    all_events: list[dict] = []
    processed_users = 0
    step_count = 0

    def _emit_steps(steps) -> None:
        nonlocal step_count
        if target_records is not None:
            remaining = int(target_records) - step_count
            if len(steps) > remaining:
                steps = steps[:remaining]

        if generator.last_result is not None:
            constraint_eval.update_user_events(generator.last_result.events)
            if keep_in_memory:
                all_events.extend(generator.last_result.events)

        for step in steps:
            step_dict = step.to_dict()
            row = format_traffic_row(
                step_dict,
                include_decode_hints=include_decode_hints,
                include_internal_fields=include_internal_fields,
                allowed_output_fields=allowed_output_fields,
            )
            dist_eval.update_row(row)
            if handle is not None:
                if not include_decode_hints:
                    sanitize_row_history_timestamps(row)
                handle.write(_fast_json_dumps_line(row))
            if keep_in_memory:
                trajectories.append(step_dict)
            step_count += 1

    handle = _open_writer(shard_path)
    try:
        for initial_state, contexts in user_items:
            if target_records is not None and step_count >= int(target_records):
                break
            if prior is not None:
                last_context_ts = int(contexts[-1].event_timestamp) if contexts else 0
                start_ts = max(
                    last_context_ts,
                    int(initial_state.last_update_timestamp),
                    default_start_ts if fixed_start_ts is not None else 0,
                )
                if start_ts <= 0:
                    start_ts = prior.default_start_timestamp(default_start_ts)
                steps = generator.generate(
                    state=initial_state,
                    prior=prior,
                    num_steps=configured_steps,
                    start_timestamp=start_ts,
                    sample=sample,
                )
            else:
                steps = generator.rollout(initial_state, contexts, sample=sample)

            _emit_steps(steps)
            processed_users += 1

        # If target_records exceeds what dataset seed users produced and a prior
        # is available, keep sampling fresh users from the training prior until
        # the requested record count is met.
        extra_user_idx = 0
        while prior is not None and target_records is not None and step_count < int(target_records):
            profile, history, empirical_ts = prior.sample_profile_with_history_and_timestamp(
                user_id=f"generated_user_{user_offset + extra_user_idx}"
            )
            state = UserStateBuilder.build(profile, aggregate_features=history, latent_dim=latent_dim)
            use_empirical_start = fixed_start_ts is None
            user_start_ts = (
                fixed_start_ts
                if fixed_start_ts is not None
                else (empirical_ts if empirical_ts is not None else prior.default_start_timestamp(default_start_ts))
            )
            steps = generator.generate(
                state=state,
                prior=prior,
                num_steps=configured_steps,
                start_timestamp=user_start_ts,
                sample=sample,
                first_step_at_start=use_empirical_start,
            )
            _emit_steps(steps)
            processed_users += 1
            extra_user_idx += 1
    finally:
        if handle is not None:
            handle.close()

    return {
        "user_count": processed_users,
        "step_count": step_count,
        "shard_path": shard_path,
        "dist_state": dist_eval.to_state_dict(),
        "constraint_report": constraint_eval.finalize(),
        "trajectories": trajectories if keep_in_memory else None,
        "events": all_events if keep_in_memory else None,
    }


def run_v2_joint_worker(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Generate V2 autonomous joint user trajectories in a worker and stream raw JSONL."""
    model = FastAdCSPPModel(
        payload["compiled_weights"],
        max_sequence_length=int(payload["max_sequence_length"]),
    )
    prior = AdCSPPFlowPrior.load(payload["prior_path"])
    worker_seed = int(payload["seed"])
    prior.rng = np.random.default_rng(worker_seed)

    joint_generator = JointTrafficGenerator(
        model,
        click_window_seconds=int(payload["click_window_seconds"]),
        conversion_window_seconds=int(payload["conversion_window_seconds"]),
        seed=worker_seed,
        max_sequence_length=int(payload["max_sequence_length"]),
    )

    num_users = int(payload["num_users"])
    user_offset = int(payload["user_offset"])
    use_real_user_ids = bool(payload.get("use_real_user_ids", False))
    worker_idx = int(payload.get("worker_idx", 0))
    num_workers = max(1, int(payload.get("num_workers", 1)))
    real_uid_slice = prior.worker_user_ids(worker_idx, num_workers) if use_real_user_ids else []
    real_uid_overflow = 0
    latent_dim = int(payload["latent_dim"])
    candidate_pool = payload["candidate_pool"]
    start_timestamp = int(payload["start_timestamp"])
    horizon_seconds = int(payload["horizon_seconds"])
    policy_embedding = payload.get("policy_embedding")
    mask_constraints = payload.get("mask_constraints")
    sample = bool(payload["sample"])
    max_events = int(payload["max_events"])
    keep_in_memory = bool(payload.get("keep_in_memory", False))
    shard_path = payload.get("shard_path")

    constraint_eval = StreamingConstraintEvaluator()
    all_events: list[dict] = []
    all_trajectories: list[dict] = []
    event_count = 0

    handle = _open_writer(shard_path)
    try:
        include_req_time = payload.get("event_timestamp_field") == "req_time"
        for local_idx in range(num_users):
            user_index = user_offset + local_idx
            if use_real_user_ids and local_idx < len(real_uid_slice):
                assigned_user_id = real_uid_slice[local_idx]
            else:
                if use_real_user_ids:
                    real_uid_overflow += 1
                assigned_user_id = f"generated_user_{user_index}"
            profile, history = prior.sample_profile_with_history(user_id=assigned_user_id)
            state = UserStateBuilder.build(profile, aggregate_features=history, latent_dim=latent_dim)
            sim_result = joint_generator.simulate(
                state,
                candidate_pool,
                start_timestamp=start_timestamp,
                horizon_seconds=horizon_seconds,
                policy_embedding=policy_embedding,
                mask_constraints=mask_constraints,
                sample=sample,
                max_events=max_events,
            )
            constraint_eval.update_user_events(sim_result.events)
            event_count += len(sim_result.events)
            if handle is not None:
                for event in sim_result.events:
                    row = jsonable(event)
                    if include_req_time and isinstance(row.get("timestamp"), (int, float)) and int(row["timestamp"]) > 0:
                        row["req_time"] = format_event_timestamp(int(row["timestamp"]))
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if keep_in_memory:
                all_events.extend(sim_result.events)
                all_trajectories.extend(step.to_dict() for step in sim_result.steps)
    finally:
        if handle is not None:
            handle.close()

    return {
        "user_count": num_users,
        "event_count": event_count,
        "real_uid_overflow": real_uid_overflow,
        "shard_path": shard_path,
        "constraint_report": constraint_eval.finalize(),
        "events": all_events if keep_in_memory else None,
        "trajectories": all_trajectories if keep_in_memory else None,
    }


def decode_and_finalize_shards(
    shard_paths: Sequence[str],
    output_path: Path,
    *,
    sharded: bool,
    decode_cfg: Mapping[str, Any] | None = None,
    joint_mode: bool = False,
) -> tuple[str | None, list[str]]:
    """Load FeatureMapDecoder ONCE in the parent process after workers exit and stream-decode."""
    active_shards = [path for path in shard_paths if path]
    if not active_shards:
        return None, []
    decoder = _load_post_decoder(decode_cfg)
    seq_names = set() if joint_mode else (decode_cfg or {}).get("sequence_feature_names")
    scalar_names = (decode_cfg or {}).get("scalar_feature_names")
    exclude_names = (decode_cfg or {}).get("exclude_feature_names")
    aliases = (decode_cfg or {}).get("feature_aliases")
    compiled_decoder = (
        decoder.compile_row_decoder(
            sequence_feature_names=seq_names,
            scalar_feature_names=scalar_names,
            feature_aliases=aliases,
            exclude_feature_names=exclude_names,
            preserve_unmapped=True,
        )
        if decoder is not None
        else None
    )

    def _stream_decode_file(src_path: Path, dst_handle) -> None:
        if not src_path.exists():
            return
        decode_fn = compiled_decoder.decode_row
        with src_path.open("r", encoding="utf-8", buffering=2 * 1024 * 1024) as src:
            for line in src:
                if not line or line == "\n":
                    continue
                row = _fast_json_loads(line)
                decode_fn(row)
                if not joint_mode:
                    sanitize_row_history_timestamps(row)
                dst_handle.write(_fast_json_dumps_line(row))

    if sharded:
        if decoder is not None:
            for shard in active_shards:
                src_file = Path(shard)
                tmp_file = src_file.with_suffix(src_file.suffix + ".dec.tmp")
                with tmp_file.open("w", encoding="utf-8", buffering=1024 * 1024) as dst:
                    _stream_decode_file(src_file, dst)
                tmp_file.replace(src_file)
        return active_shards[0], active_shards

    if decoder is None:
        if len(active_shards) == 1 and Path(active_shards[0]) == output_path:
            return str(output_path), [str(output_path)]
        merged = merge_shard_files(active_shards, output_path, delete_shards=True)
        return merged, [merged]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_target = output_path.with_suffix(output_path.suffix + ".dec.tmp") if (
        len(active_shards) == 1 and Path(active_shards[0]) == output_path
    ) else output_path
    with write_target.open("w", encoding="utf-8", buffering=1024 * 1024) as dst:
        for shard in active_shards:
            src_file = Path(shard)
            _stream_decode_file(src_file, dst)
            if src_file != write_target:
                src_file.unlink(missing_ok=True)
    if write_target != output_path:
        write_target.replace(output_path)
    return str(output_path), [str(output_path)]


def merge_shard_files(shard_paths: Sequence[str], output_path: Path, *, delete_shards: bool = True) -> str:
    """Concatenate worker shard files into one output file using constant memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as dst:
        for shard in shard_paths:
            shard_file = Path(shard)
            if not shard_file.exists():
                continue
            with shard_file.open("rb") as src:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            if delete_shards:
                shard_file.unlink(missing_ok=True)
    return str(output_path)


def execute_parallel_workers(
    worker_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
    payloads: Sequence[Mapping[str, Any]],
    num_workers: int,
) -> list[dict[str, Any]]:
    """Run worker payloads in parallel across spawned CPU processes when num_workers > 1."""
    if not payloads:
        return []
    effective_workers = min(max(1, int(num_workers)), len(payloads))
    if effective_workers <= 1:
        return [worker_fn(payload) for payload in payloads]

    # Hide GPU from spawned CPU worker processes so child workers never touch
    # GPU VRAM or clash with CUDA state initialized by the parent process.
    prev_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=effective_workers, mp_context=ctx) as executor:
            futures = [executor.submit(worker_fn, payload) for payload in payloads]
            return [future.result() for future in futures]
    finally:
        if prev_cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda
