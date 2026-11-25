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
from models.adcsp.evaluation import StreamingConstraintEvaluator, StreamingDistributionEvaluator
from models.adcsp.fast_inference import FastAdCSPPModel
from models.adcsp.flow_prior import AdCSPPFlowPrior
from models.adcsp.generator import AdCSPPPathGenerator
from models.adcsp.joint_generator import JointTrafficGenerator
from models.adcsp.runtime_utils import format_event_timestamp
from models.adcsp.state import UserStateBuilder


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


def format_traffic_row(step: Mapping[str, Any]) -> dict[str, Any]:
    context = step["context"]
    if isinstance(context, dict):
        context_features = dict(context.get("features", {}) or {})
        slot_id = context.get("slot_id", "unknown")
        event_timestamp = context.get("event_timestamp", step["timestamp"])
    else:
        context_features = dict(getattr(context, "features", {}) or {})
        slot_id = context.slot_id
        event_timestamp = context.event_timestamp
    state_before = step.get("state_before")
    state_after = step.get("state_after")
    row: dict[str, Any] = {}
    if state_before is not None:
        static_features = getattr(state_before, "static_features", {}) or {}
        row.update(dict(static_features.get("features", static_features) or {}))
        row.update(dict(getattr(state_before, "dynamic_features", {}) or {}))
    row.update(context_features)
    row.update({
        "auid": step["user_id"],
        "slot_id": slot_id,
        "logid": context_features.get("logid", event_timestamp),
        "is_click": int(step["is_click"]),
        "is_conversion": int(step["is_conversion"]),
    })
    if "req_time" in row or "req_time" in context_features:
        if (
            isinstance(event_timestamp, (int, float, np.integer, np.floating))
            and not isinstance(event_timestamp, bool)
            and int(event_timestamp) > 0
        ):
            row["req_time"] = format_event_timestamp(int(event_timestamp))
    if state_after is not None:
        row.update(dict(getattr(state_after, "dynamic_features", {}) or {}))
        for name, values in state_after.sequence_features.items():
            row[name] = list(values)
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
    )
    prior = AdCSPPFlowPrior.load(payload["prior_path"])
    worker_seed = int(payload["seed"])
    prior.rng = np.random.default_rng(worker_seed)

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
    start_timestamp = int(payload["start_timestamp"])
    sample = bool(payload["sample"])
    latent_dim = int(payload["latent_dim"])
    user_offset = int(payload["user_offset"])
    keep_in_memory = bool(payload.get("keep_in_memory", False))
    shard_path = payload.get("shard_path")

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
            profile, history = prior.sample_profile_with_history(user_id=f"generated_user_{user_index}")
            state = UserStateBuilder.build(profile, aggregate_features=history, latent_dim=latent_dim)
            steps = generator.generate(
                state=state,
                prior=prior,
                num_steps=configured_steps,
                start_timestamp=start_timestamp,
                sample=sample,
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
                row = format_traffic_row(step_dict)
                dist_eval.update_row(row)
                if handle is not None:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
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
    default_start_ts = int(payload["start_timestamp"])
    sample = bool(payload["sample"])
    keep_in_memory = bool(payload.get("keep_in_memory", False))
    shard_path = payload.get("shard_path")
    user_items = payload["user_items"]

    dist_eval = StreamingDistributionEvaluator()
    constraint_eval = StreamingConstraintEvaluator()
    trajectories: list[dict] = []
    all_events: list[dict] = []
    processed_users = 0
    step_count = 0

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
                    default_start_ts,
                )
                steps = generator.generate(
                    state=initial_state,
                    prior=prior,
                    num_steps=configured_steps,
                    start_timestamp=start_ts,
                    sample=sample,
                )
            else:
                steps = generator.rollout(initial_state, contexts, sample=sample)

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
                row = format_traffic_row(step_dict)
                dist_eval.update_row(row)
                if handle is not None:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                if keep_in_memory:
                    trajectories.append(step_dict)
                step_count += 1
            processed_users += 1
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
            profile, history = prior.sample_profile_with_history(user_id=f"generated_user_{user_index}")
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

    def _stream_decode_file(src_path: Path, dst_handle) -> None:
        if not src_path.exists():
            return
        with src_path.open("r", encoding="utf-8", buffering=1024 * 1024) as src:
            for line in src:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                decoder.decode_row(
                    row,
                    sequence_feature_names=seq_names,
                    scalar_feature_names=scalar_names,
                    feature_aliases=aliases,
                    exclude_feature_names=exclude_names,
                    preserve_unmapped=True,
                )
                dst_handle.write(json.dumps(row, ensure_ascii=False) + "\n")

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
