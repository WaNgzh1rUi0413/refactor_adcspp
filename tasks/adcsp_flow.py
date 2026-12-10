"""TFRecord-backed AdCSPP behavior training and prediction tasks."""

from __future__ import annotations

import gc
import logging
import json
import queue
import threading
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import tensorflow as tf

from inputs.adcsp.tfrecord_adapter import AdCSPPTFRecordAdapter, batch_size, prepare_batch
from inputs.adcsp.feature_map_decoder import FeatureMapDecoder
from models.adcsp.state import UserStateBuilder
from models.adcsp.model import AdCSPPModel
from models.adcsp.generator import AdCSPPPathGenerator
from models.adcsp.flow_prior import AdCSPPFlowPrior, StreamingFlowPriorBuilder
from models.adcsp.joint_generator import JointTrafficGenerator
from models.adcsp.fast_inference import FastAdCSPPModel, export_compiled_weights
from models.adcsp.conditional import (
    ConditionSpec,
    ConditionalPriorSampler,
    calibrate_behavior_scales,
    collect_condition_feature_names,
    compile_condition_spec,
)
from models.adcsp.batch_trainer import (
    BatchedBehaviorTrainer,
    build_behavior_batches,
    build_behavior_batches_from_chunk_arrays,
    build_timestamp_lookup,
    decode_timestamps_vectorized,
    ensure_all_embeddings_built,
    train_opportunity_head_batched,
)
from models.adcsp.runtime_utils import format_event_timestamp, parse_event_timestamp
from models.adcsp.parallel import (
    decode_and_finalize_shards,
    execute_parallel_workers,
    format_traffic_row,
    jsonable,
    merge_shard_files,
    run_v1_dataset_worker,
    run_v1_prior_worker,
    run_v2_joint_worker,
)
from models.adcsp.evaluation import (
    StreamingConstraintEvaluator,
    StreamingDistributionEvaluator,
    TrafficFidelityEvaluator,
    evaluate_constraints,
    evaluate_distributions,
    save_evaluation_report,
)
from losses.adcsp_losses import AdCSPPSurvivalLoss, ExposureOpportunityLoss
from utils import global_variables as gv
from utils.easydict import EasyDict
from .abstract_task import AbstractTask

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _fast_json_loads(line: str | bytes) -> Any:
    if _orjson is not None:
        return _orjson.loads(line)
    return json.loads(line)


def _root_config() -> Mapping[str, Any]:
    return getattr(gv, "TOTAL_CONFIG", {}) or {}


class _AdCSPPTaskBase(AbstractTask):
    self_managed = False
    uses_custom_model = True

    def __init__(self, cfg: EasyDict | None = None):
        self.cfg = cfg or EasyDict()
        self.result = None

    def _config(self, name: str, default=None):
        if name in self.cfg:
            return self.cfg.get(name)
        return _root_config().get(name, default)

    def _model(self) -> AdCSPPModel:
        # Reset Keras auto-naming counters so sequential tasks in the same
        # process (train -> generate / predict) produce identical layer names
        # for strict HDF5 weight restore without mismatch warnings.
        tf.keras.backend.clear_session()
        model_cfg = self._config("model", {}) or {}
        return AdCSPPModel(
            latent_dim=int(model_cfg.get("latent_dim", 16)),
            static_dim=int(model_cfg.get("static_dim", 16)),
            context_dim=int(model_cfg.get("context_dim", 16)),
            hidden_dim=int(model_cfg.get("hidden_dim", 32)),
            seed=int(model_cfg.get("seed", 42)),
            feature_config=model_cfg.get("feature_schema", model_cfg.get("feature_config", {})),
        )

    def _resolve_adapter_featuremap_path(self) -> str | None:
        model_cfg = self._config("model", {}) or {}
        output_cfg = self.cfg.get("output", {}) or {}
        gen_output_cfg = (_root_config().get("adcsp_flow_generate", {}) or {}).get("output", {}) or {}
        raw_path = (
            self.cfg.get("featuremap_path")
            or output_cfg.get("featuremap_path")
            or model_cfg.get("featuremap_path")
            or gen_output_cfg.get("featuremap_path")
        )
        if not raw_path:
            return None
        path_str = str(raw_path)
        if "$dataDir" in path_str:
            out_dir = Path(output_cfg.get("output_dir") or gen_output_cfg.get("output_dir") or "outputs")
            path_str = path_str.replace("$dataDir", str(out_dir.parent))
        return path_str

    def _adapter(self) -> AdCSPPTFRecordAdapter:
        model_cfg = self._config("model", {}) or {}
        mapping = dict(model_cfg.get("feature_mapping", {}) or {})
        schema = model_cfg.get("feature_schema", {}) or {}
        if schema.get("user_id_field"):
            mapping["user_id"] = schema["user_id_field"]
        if schema.get("labels"):
            mapping["labels"] = dict(schema["labels"])
        if schema.get("sequence_fields"):
            mapping["sequence"] = {name: name for name in schema["sequence_fields"]}

        ts_field = str(schema.get("event_timestamp_field", "logid"))
        ts_decoder = None
        fmap_path = self._resolve_adapter_featuremap_path()
        if fmap_path:
            try:
                ts_decoder = FeatureMapDecoder.from_file(
                    fmap_path,
                    known_feature_names={ts_field},
                    only_feature_names={ts_field},
                    build_global_reverse_map=False,
                )
                logging.info("Loaded timestamp featuremap (%s) from %s", ts_field, fmap_path)
            except Exception as e:
                logging.warning("Failed to load timestamp featuremap from %s: %s", fmap_path, e)
        return AdCSPPTFRecordAdapter(mapping, schema, feature_map_decoder=ts_decoder)

    @staticmethod
    def _build_auxiliary_heads(model: AdCSPPModel, state, context) -> None:
        """Create optional head weights before checkpoint restore or training."""
        model.differentiable_opportunity_rate(state, context)
        model.differentiable_candidate_scores(state, [context])

    @staticmethod
    def _build_all_weights(
        model: AdCSPPModel,
        state,
        context,
        click_window: int,
        conversion_window: int,
    ) -> None:
        """Deterministically build the exact full weight set matching training checkpoints."""
        model.differentiable_probabilities(state, context, click_window, conversion_window, click_outcome=1)
        model.transition_state(state, context, 0, 0, context.event_timestamp)
        _AdCSPPTaskBase._build_auxiliary_heads(model, state, context)
        ensure_all_embeddings_built(model)
        model.built = True

    @staticmethod
    def _restore(model: AdCSPPModel, checkpoint_path: str | None) -> None:
        if checkpoint_path and Path(checkpoint_path).exists():
            try:
                model.load_weights(checkpoint_path)
            except ValueError as error:
                # Older checkpoints may not contain the optional heads. Keep
                # compatible behavior weights and
                # leave those heads at their initialized values until a
                # head-training run produces a complete checkpoint.
                logging.warning("Partial AdCSPP checkpoint restore for optional heads: %s", error)
                model.load_weights(checkpoint_path, by_name=True, skip_mismatch=True)


class AdCSPPFlowTrainTask(_AdCSPPTaskBase):
    """Train click and post-click conversion behavior from platform TFRecords."""

    step = "train"

    def run(self) -> None:
        if self.train_dataset is None:
            raise ValueError("AdCSPPFlowTrainTask requires the platform train_dataset")
        model_cfg = self._config("model", {}) or {}
        model = self._model()
        adapter = self._adapter()
        optimizer = tf.keras.optimizers.Adam(learning_rate=float(self.cfg.get("learning_rate", model_cfg.get("learning_rate", 1e-3))))
        conversion_weight = float(self.cfg.get("conversion_loss_weight", 2.0))
        behavior_loss_fn = AdCSPPSurvivalLoss(conversion_weight=conversion_weight)
        click_window = int(self.cfg.get("click_window_seconds", 30))
        conversion_window = int(self.cfg.get("conversion_window_seconds", 3600))
        epochs = int(self.cfg.get("epochs", 1))
        max_train_examples = self.cfg.get("max_train_examples", None)
        if max_train_examples is not None:
            max_train_examples = int(max_train_examples)
            if max_train_examples <= 0:
                raise ValueError("max_train_examples must be positive when provided")
        log_every_batches = max(1, int(self.cfg.get("log_every_batches", 20)))
        log_every_examples = max(1, int(self.cfg.get("log_every_examples", 1000)))
        train_chunk_examples = max(1, int(self.cfg.get("train_chunk_examples", 50_000)))
        user_batch_size = int(self.cfg.get("user_batch_size", 512))
        max_steps_per_chunk = int(self.cfg.get("max_steps_per_chunk", min(64, int(self.cfg.get("gradient_chunk_size", 2048)))))
        max_seq_len = int(self.cfg.get("max_sequence_length", 20))
        latent_dim = int(model_cfg.get("latent_dim", 16))
        feature_schema = model_cfg.get("feature_schema", model_cfg.get("feature_config", {}))

        checkpoint_path = self.cfg.get(
            "checkpoint_path",
            model_cfg.get("checkpoint_path", "checkpoints/adcsp_model.weights.h5"),
        )
        prior_path = self.cfg.get(
            "flow_prior_path",
            model_cfg.get("flow_prior_path", str(Path(checkpoint_path).with_name("adcsp_flow_prior.json"))),
        )
        opportunity_cfg = self.cfg.get("opportunity_training", {}) or {}
        opportunity_enabled = bool(opportunity_cfg.get("enabled", opportunity_cfg.get("train_opportunity", False)))
        max_opp_users = int(opportunity_cfg.get("max_users", 50_000))

        ts_field = str((adapter.mapping.get("context") or {}).get("event_timestamp") or "logid")
        ts_lut = build_timestamp_lookup(adapter.feature_map_decoder, ts_field)

        logging.info(
            "AdCSPP vectorized streaming training start: devices=%s epochs=%d chunk_examples=%d user_batch_size=%d ts_lut=%d max_train_examples=%s",
            [d.name for d in tf.config.list_logical_devices()],
            epochs,
            train_chunk_examples,
            user_batch_size,
            len(ts_lut),
            max_train_examples or "all",
        )

        prior_max_profiles = self.cfg.get("prior_max_profiles", 50_000)
        prior_max_contexts = self.cfg.get("prior_max_contexts", 100_000)
        prior_max_tracked_users = self.cfg.get("prior_max_tracked_users", 300_000)
        prior_max_user_ids = self.cfg.get("prior_max_user_ids", 1_500_000)
        prior_builder = StreamingFlowPriorBuilder(
            seed=int(model_cfg.get("seed", 42)),
            max_profiles=int(prior_max_profiles) if prior_max_profiles is not None else None,
            max_contexts=int(prior_max_contexts) if prior_max_contexts is not None else None,
            max_tracked_users=int(prior_max_tracked_users) if prior_max_tracked_users is not None else None,
            max_user_ids=int(prior_max_user_ids) if prior_max_user_ids is not None else None,
        )
        trainer: BatchedBehaviorTrainer | None = None
        opp_grouped_sample: dict[str, list] = {}
        last_metrics: dict[str, Any] = {}
        total_seen_epoch0 = 0

        def _concat_dicts(items: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
            if len(items) == 1:
                return items[0]
            out: dict[str, np.ndarray] = {}
            for key in items[0].keys():
                parts = [d[key] for d in items if key in d]
                if len(parts) == 1:
                    out[key] = parts[0]
                    continue
                if parts[0].ndim == 2:
                    max_w = max(p.shape[1] for p in parts)
                    if any(p.shape[1] != max_w for p in parts):
                        padded = []
                        for p in parts:
                            if p.shape[1] < max_w:
                                pad_val = b"" if p.dtype.kind in ("S", "U", "O") else 0
                                pad = np.full((p.shape[0], max_w - p.shape[1]), pad_val, dtype=p.dtype)
                                padded.append(np.concatenate([p, pad], axis=1))
                            else:
                                padded.append(p)
                        parts = padded
                out[key] = np.concatenate(parts, axis=0)
            return out

        def _slice_dict(d: dict[str, np.ndarray], take: int) -> dict[str, np.ndarray]:
            return {k: v[:take] if v.ndim > 0 else v for k, v in d.items()}

        def _pack_chunk(
            feat_batches: list[dict[str, np.ndarray]],
            label_batches: list[dict[str, np.ndarray]],
            *,
            epoch: int,
            need_seed_example: bool,
        ) -> tuple[list[dict[str, Any]], int, Any]:
            features_np = _concat_dicts(feat_batches)
            labels_np = _concat_dicts(label_batches) if label_batches else {}
            n_chunk = batch_size(features_np, labels_np)
            raw_ts_col = features_np.get(ts_field, features_np.get("logid"))
            timestamps_i64 = decode_timestamps_vectorized(raw_ts_col, n_chunk, ts_lut)

            seed_example = None
            if need_seed_example and n_chunk > 0:
                seed_example = adapter.example(
                    features_np,
                    labels_np,
                    0,
                    latent_dim=latent_dim,
                    feature_config=feature_schema,
                )

            behavior_batches, sort_order, run_starts, run_lengths = build_behavior_batches_from_chunk_arrays(
                model,
                adapter,
                features_np,
                labels_np,
                timestamps_i64,
                user_batch_size=user_batch_size,
                max_steps_per_chunk=max_steps_per_chunk,
                max_seq_len=max_seq_len,
            )

            if epoch == 0:
                prior_builder.update_from_chunk_arrays(
                    features_np,
                    labels_np,
                    timestamps_i64,
                    sort_order,
                    run_starts,
                    run_lengths,
                    adapter,
                    latent_dim=latent_dim,
                    feature_schema=feature_schema,
                )
                if opportunity_enabled and len(opp_grouped_sample) < max_opp_users:
                    for u_idx in range(len(run_starts)):
                        r_len = int(run_lengths[u_idx])
                        if r_len < 2:
                            continue
                        r_start = int(run_starts[u_idx])
                        first_ex = adapter.example(
                            features_np, labels_np, int(sort_order[r_start]),
                            latent_dim=latent_dim, feature_config=feature_schema,
                        )
                        uid = str(first_ex.state.user_id)
                        if uid in opp_grouped_sample or len(opp_grouped_sample) < max_opp_users:
                            bucket = opp_grouped_sample.setdefault(uid, [])
                            bucket.append(first_ex)
                            for s_pos in range(r_start + 1, r_start + r_len):
                                bucket.append(
                                    adapter.example(
                                        features_np, labels_np, int(sort_order[s_pos]),
                                        latent_dim=latent_dim, feature_config=feature_schema,
                                    )
                                )
            return behavior_batches, n_chunk, seed_example

        for epoch in range(epochs):
            epoch_sums = {"loss": 0.0, "click_loss": 0.0, "conversion_loss": 0.0}
            epoch_count = 0
            next_log = max(1, int(log_every_examples))
            parsed_records_box = [0]

            chunk_queue: queue.Queue = queue.Queue(maxsize=2)
            need_seed = [trainer is None]

            def _producer(cur_epoch: int = epoch) -> None:
                try:
                    feat_buf: list[dict[str, np.ndarray]] = []
                    label_buf: list[dict[str, np.ndarray]] = []
                    buf_rows = 0
                    parsed_batches = 0
                    parsed_records = 0

                    for batch in self.train_dataset:
                        parsed_batches += 1
                        raw_features, raw_labels = batch[:2]
                        features_np, labels_np = prepare_batch(raw_features, raw_labels)
                        cur_bs = batch_size(features_np, labels_np)
                        if cur_bs <= 0:
                            continue
                        if max_train_examples is not None:
                            remaining = max_train_examples - parsed_records
                            if remaining <= 0:
                                break
                            if cur_bs > remaining:
                                features_np = _slice_dict(features_np, remaining)
                                labels_np = _slice_dict(labels_np, remaining)
                                cur_bs = remaining

                        feat_buf.append(features_np)
                        label_buf.append(labels_np)
                        buf_rows += cur_bs
                        parsed_records += cur_bs

                        if buf_rows >= train_chunk_examples:
                            packed = _pack_chunk(
                                feat_buf,
                                label_buf,
                                epoch=cur_epoch,
                                need_seed_example=need_seed[0],
                            )
                            need_seed[0] = False
                            feat_buf.clear()
                            label_buf.clear()
                            buf_rows = 0
                            chunk_queue.put(("CHUNK", packed))

                        if parsed_batches % log_every_batches == 0:
                            logging.info(
                                "AdCSPP training: epoch %d/%d streamed %d batches / %d examples",
                                cur_epoch + 1,
                                epochs,
                                parsed_batches,
                                parsed_records,
                            )
                        if max_train_examples is not None and parsed_records >= max_train_examples:
                            break

                    if buf_rows > 0:
                        packed = _pack_chunk(
                            feat_buf,
                            label_buf,
                            epoch=cur_epoch,
                            need_seed_example=need_seed[0],
                        )
                        need_seed[0] = False
                        feat_buf.clear()
                        label_buf.clear()
                        chunk_queue.put(("CHUNK", packed))

                    parsed_records_box[0] = parsed_records
                    chunk_queue.put(("DONE", None))
                except Exception as exc:
                    chunk_queue.put(("ERROR", exc))

            worker_thread = threading.Thread(target=_producer, daemon=True)
            worker_thread.start()

            try:
                while True:
                    tag, payload = chunk_queue.get()
                    if tag == "ERROR":
                        raise payload
                    if tag == "DONE":
                        break
                    behavior_batches, _, seed_example = payload
                    if trainer is None and seed_example is not None:
                        self._build_all_weights(
                            model, seed_example.state, seed_example.context, click_window, conversion_window
                        )
                        trainer = BatchedBehaviorTrainer(model, optimizer, behavior_loss_fn, click_window, conversion_window)

                    if trainer is not None and behavior_batches:
                        res = trainer.run_batches(
                            behavior_batches,
                            epoch=epoch,
                            epochs=epochs,
                            log_every_examples=log_every_examples,
                            total_examples=max_train_examples if max_train_examples is not None else (total_seen_epoch0 if epoch > 0 else None),
                            processed_offset=epoch_count,
                            next_log_threshold=next_log,
                        )
                        for k, v in res["metric_sums"].items():
                            epoch_sums[k] += v
                        epoch_count += int(res["count"])
                        next_log = int(res["next_log"])
                    del behavior_batches, payload
            finally:
                worker_thread.join(timeout=5.0)

            parsed_records = parsed_records_box[0]
            if epoch == 0:
                if parsed_records == 0:
                    raise ValueError("AdCSPPFlowTrainTask received an empty train dataset")
                total_seen_epoch0 = parsed_records
                flow_prior = prior_builder.finalize()
                flow_prior.save(prior_path)
                logging.info(
                    "AdCSPP training: streaming traffic prior saved to %s (profiles=%d contexts=%d gaps=%d daily_gaps=%d user_ids=%d)",
                    prior_path,
                    len(flow_prior.profiles),
                    len(flow_prior.contexts),
                    len(flow_prior.gaps),
                    len(flow_prior.daily_gaps),
                    len(flow_prior.user_id_pool),
                )
                tstats = getattr(flow_prior, "trajectory_stats", None) or {}
                if tstats:
                    logging.info(
                        "AdCSPP training: cross-chunk trajectory stats: unique_auids_est=%d (tracked=%d) "
                        "avg_exposures_per_user=%.3f single_exposure_ratio=%.4f p50=%.1f p90=%.1f p99=%.1f max=%d "
                        "daily_avg=%.3f daily_single_ratio=%.4f core_window=%s~%s outlier_dates_dropped=%d outlier_rows_dropped=%d",
                        int(tstats.get("unique_auids_est", 0)),
                        int(tstats.get("tracked_users", 0)),
                        float(tstats.get("avg_exposures_per_user", 0.0)),
                        float(tstats.get("single_exposure_ratio", 0.0)),
                        float(tstats.get("p50_path_length", 0.0)),
                        float(tstats.get("p90_path_length", 0.0)),
                        float(tstats.get("p99_path_length", 0.0)),
                        int(tstats.get("max_path_length", 0)),
                        float(tstats.get("daily_avg_exposures_per_user", 0.0)),
                        float(tstats.get("daily_single_exposure_ratio", 0.0)),
                        tstats.get("core_window_start"),
                        tstats.get("core_window_end"),
                        int(tstats.get("outlier_dates_dropped", 0)),
                        int(tstats.get("outlier_rows_dropped", 0)),
                    )
                del flow_prior
                gc.collect()

            last_metrics = {name: value / max(1, epoch_count) for name, value in epoch_sums.items()}
            logging.info(
                "AdCSPP training: epoch %d/%d finished, %d behavior examples, loss=%.6f",
                epoch + 1,
                epochs,
                epoch_count,
                last_metrics["loss"],
            )

        if opportunity_enabled:
            last_metrics.update(train_opportunity_head_batched(
                model,
                opp_grouped_sample,
                ExposureOpportunityLoss(),
                epochs=int(opportunity_cfg.get("epochs", opportunity_cfg.get("opportunity_epochs", epochs))),
                learning_rate=float(opportunity_cfg.get("learning_rate", opportunity_cfg.get("opportunity_learning_rate", 1e-3))),
                batch_size=int(opportunity_cfg.get("batch_size", 2048)),
                max_seq_len=max_seq_len,
            ))
            opp_grouped_sample.clear()

        checkpoint = Path(checkpoint_path)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        model.built = True
        model.save_weights(str(checkpoint))
        self.result = {"checkpoint_path": str(checkpoint), "flow_prior_path": str(prior_path), **last_metrics}
        logging.info("AdCSPP behavior training finished: %s", self.result)

    @staticmethod
    def _train_behavior_epoch(model, grouped, optimizer, loss_fn, click_window, conversion_window,
                              epoch, epochs, log_every_examples, total_examples, chunk_size=2048):
        chunk_size = max(1, int(chunk_size))
        processed = 0
        metric_sums = {"loss": 0.0, "click_loss": 0.0, "conversion_loss": 0.0}
        metric_count = 0
        for user_examples in grouped.values():
            latent = tf.convert_to_tensor(user_examples[0].state.latent_state, dtype=tf.float32)
            previous_timestamp = None
            for start in range(0, len(user_examples), chunk_size):
                chunk = user_examples[start:start + chunk_size]
                with tf.GradientTape() as tape:
                    click_probs, conversion_probs = [], []
                    click_labels, conversion_labels = [], []
                    click_censored, conversion_censored = [], []
                    for example in chunk:
                        if previous_timestamp is not None:
                            example.state.last_update_timestamp = int(previous_timestamp)
                        click_prob, conversion_prob = model.differentiable_probabilities(
                            example.state, example.context, click_window, conversion_window,
                            latent_state=latent, click_outcome=example.is_click,
                        )
                        click_probs.append(tf.reshape(click_prob, []))
                        conversion_probs.append(tf.reshape(conversion_prob, []))
                        click_labels.append(example.is_click)
                        conversion_labels.append(example.is_conversion)
                        click_censored.append(getattr(example, "click_censored", 0.0))
                        conversion_censored.append(getattr(example, "conversion_censored", 0.0))
                        latent = model.differentiable_transition(
                            latent, example.state, example.context,
                            example.is_click, example.is_conversion,
                        )
                        previous_timestamp = int(example.context.event_timestamp)
                    click_label = tf.convert_to_tensor(click_labels, dtype=tf.float32)
                    conversion_label = tf.convert_to_tensor(conversion_labels, dtype=tf.float32)
                    losses = loss_fn(
                        tf.stack(click_probs), click_label,
                        tf.stack(conversion_probs), conversion_label,
                        conversion_mask=tf.stop_gradient(click_label),
                        click_observed_fraction=1.0 - tf.convert_to_tensor(click_censored, dtype=tf.float32),
                        conversion_observed_fraction=1.0 - tf.convert_to_tensor(conversion_censored, dtype=tf.float32),
                    )
                gradients = tape.gradient(losses["loss"], model.trainable_variables)
                optimizer.apply_gradients((g, v) for g, v in zip(gradients, model.trainable_variables) if g is not None)
                latent = tf.stop_gradient(latent)
                weight = len(chunk)
                for name in metric_sums:
                    metric_sums[name] += float(losses[name].numpy()) * weight
                metric_count += weight
                processed += weight
                if processed % log_every_examples == 0 or processed == total_examples:
                    logging.info("AdCSPP training: epoch %d/%d processed %d/%d behavior examples", epoch + 1, epochs, processed, total_examples)
        return {name: value / max(1, metric_count) for name, value in metric_sums.items()}

    @staticmethod
    def _train_opportunity_head(model, grouped, epochs: int, learning_rate: float) -> dict:
        """Fit the opportunity intensity from observed inter-exposure gaps."""
        pairs = []
        for user_examples in grouped.values():
            ordered = sorted(user_examples, key=lambda item: item.context.event_timestamp)
            for current, following in zip(ordered, ordered[1:]):
                gap = max(1, int(following.context.event_timestamp) - int(current.context.event_timestamp))
                pairs.append((current.state, current.context, gap))
        if not pairs:
            logging.warning("Opportunity training skipped: no within-user exposure gaps")
            return {"opportunity_loss": None, "opportunity_pairs": 0}

        # Build the head before selecting its variables. Only the opportunity
        # head is optimized here; behavior encoders use the behavior loss.
        model.differentiable_opportunity_rate(pairs[0][0], pairs[0][1])
        optimizer = tf.keras.optimizers.Adam(learning_rate=float(learning_rate))
        loss_fn = ExposureOpportunityLoss()
        last_loss = None
        for _ in range(max(1, int(epochs))):
            with tf.GradientTape() as tape:
                rates = [model.differentiable_opportunity_rate(state, context) for state, context, _ in pairs]
                gaps = tf.convert_to_tensor([gap for _, _, gap in pairs], dtype=tf.float32)
                loss = loss_fn(tf.stack(rates), gaps)
            variables = model.opportunity_head.trainable_variables
            gradients = tape.gradient(loss, variables)
            optimizer.apply_gradients((gradient, variable) for gradient, variable in zip(gradients, variables) if gradient is not None)
            last_loss = float(loss.numpy())
        return {"opportunity_loss": last_loss, "opportunity_pairs": len(pairs)}


class AdCSPPSyntheticTrainTask(AdCSPPFlowTrainTask):
    """Offline-only training task backed by the logical trajectory fixture."""

    step = "synthetic_train"
    self_managed = True
    uses_custom_model = True

    def run(self) -> None:
        from inputs.adcsp.synthetic_trajectory import SyntheticTrajectoryConfig, SyntheticTrajectoryGenerator

        synthetic = self.cfg.get("synthetic", {}) or {}
        config = SyntheticTrajectoryConfig(
            num_users=int(synthetic.get("num_users", 32)),
            exposures_per_user=int(synthetic.get("exposures_per_user", 8)),
            sequence_length=int(synthetic.get("sequence_length", 20)),
            seed=int(synthetic.get("seed", 7)),
            start_timestamp=int(synthetic.get("start_timestamp", 1_700_000_000)),
            exposure_gap_seconds=int(synthetic.get("exposure_gap_seconds", 300)),
        )
        self.train_dataset = SyntheticTrajectoryGenerator(config).as_dataset(
            batch_size=int(synthetic.get("batch_size", 32))
        )
        super().run()


class AdCSPPFlowPredictTask(_AdCSPPTaskBase):
    """Predict click and conversion behavior from platform test TFRecords."""

    step = "predict"

    def run(self) -> None:
        if self.test_dataset is None:
            raise ValueError("AdCSPPFlowPredictTask requires the platform test_dataset")
        model_cfg = self._config("model", {}) or {}
        model = self._model()
        adapter = self._adapter()
        click_window = int(self.cfg.get("click_window_seconds", 30))
        conversion_window = int(self.cfg.get("conversion_window_seconds", 3600))
        outputs = {"pred_click_probability": [], "pred_conversion_probability": []}
        restored = False
        for batch in self.test_dataset:
            features, labels = prepare_batch(*batch[:2])
            for index in range(batch_size(features, labels)):
                example = adapter.example(features, labels, index, latent_dim=int(model_cfg.get("latent_dim", 16)), feature_config=model_cfg.get("feature_schema", model_cfg.get("feature_config", {})))
                if not restored:
                    # Build all Keras variables identically to training before restoring the checkpoint.
                    self._build_all_weights(model, example.state, example.context, click_window, conversion_window)
                    self._restore(model, self.cfg.get("checkpoint_path", model_cfg.get("checkpoint_path")))
                    restored = True
                outputs["pred_click_probability"].append(model.click_probability(example.state, example.context, click_window))
                outputs["pred_conversion_probability"].append(
                    model.conversion_probability(example.state, example.context, conversion_window, click_outcome=1)
                )
        self.results = outputs
        self.result = {"record_count": len(outputs["pred_click_probability"]), "outputs": outputs}
        logging.info("AdCSPP behavior prediction finished: %d records", self.result["record_count"])


class AdCSPPFlowGenerateTask(_AdCSPPTaskBase):
    """Generate continuous user paths from real platform request contexts.

    The platform supplies TFRecord features and this task rolls the trained
    behavior model over those request contexts.  It samples click/conversion
    events, feeds each event into the next state, and optionally writes the
    platform traffic schema to JSONL for inspection or downstream use.
    """

    step = "generate"
    self_managed = False
    uses_custom_model = True

    @staticmethod
    def _jsonable(value):
        if hasattr(value, "numpy"):
            value = value.numpy()
        if isinstance(value, np.ndarray):
            return [AdCSPPFlowGenerateTask._jsonable(item) for item in value.tolist()]
        if isinstance(value, (np.generic,)):
            return value.item()
        if isinstance(value, dict):
            return {str(key): AdCSPPFlowGenerateTask._jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [AdCSPPFlowGenerateTask._jsonable(item) for item in value]
        return value

    _INTERNAL_NUMERIC_OR_LABEL_FIELDS = frozenset({
        "is_click",
        "is_conversion",
        "exposure_count",
        "click_count",
        "conversion_count",
        "last_exposure_timestamp",
        "last_click_timestamp",
        "last_conversion_timestamp",
    })

    _V1_FEATURE_ALIASES = {
        "last_exposure_slot": ("slot_id",),
        "last_click_slot": ("slot_id",),
        "auid_hwdsp_clk_slotid_seq_time_365d": ("slot_id",),
        "auid_hwdsp_conv_slotid_seq_time_365d": ("slot_id",),
        "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h": ("indu_name",),
        "auid_hwdsp_conv_evttyp_seq_time_365d": ("crtvid_conversion_target", "promotion_target"),
        "auid_hwdsp_conv_ocpx_trgt_seq_time_365d": ("promotion_target",),
    }

    @staticmethod
    def _column_name_and_dtype(entry: Any, default_dtype: str) -> tuple[str | None, str]:
        if isinstance(entry, Mapping):
            name = entry.get("name")
            dtype = str(entry.get("data_type", default_dtype)).lower()
            return (str(name) if name else None), dtype
        if entry:
            return str(entry), default_dtype.lower()
        return None, default_dtype.lower()

    def _collect_known_feature_names(self, output_cfg: Mapping[str, Any]) -> set[str]:
        known: set[str] = {"auid", "logid", "req_time", "slot_id", "ad_id", "adid"}
        input_columns = (self._config("input", {}) or {}).get("input_column", {}) or {}
        for section, entries in input_columns.items():
            for entry in entries or ():
                name, _ = self._column_name_and_dtype(entry, "int64")
                if name:
                    known.add(name)
        model_schema = (self._config("model", {}) or {}).get("feature_schema", {}) or {}
        for field_key in (
            "static_categorical_fields",
            "static_numeric_fields",
            "context_categorical_fields",
            "context_numeric_fields",
            "sequence_fields",
            "deferred_sequence_fields",
            "extra_input_fields",
        ):
            for name in model_schema.get(field_key, []) or ():
                known.add(str(name))
        for single_key in ("user_id_field", "event_timestamp_field"):
            value = model_schema.get(single_key)
            if value:
                known.add(str(value))
        for cfg_key in ("sequence_feature_names", "scalar_feature_names"):
            for name in output_cfg.get(cfg_key, []) or ():
                known.add(str(name))
        return known

    @staticmethod
    def _resolve_featuremap_path(raw_path: str, output_dir: Path) -> str:
        path_str = str(raw_path)
        if "$dataDir" not in path_str:
            return path_str
        # For standard output_dir like "<dataDir>/output", output_dir.parent is
        # <dataDir>. Fall back to output_dir.parent when output_dir has another name.
        data_dir = output_dir.parent
        return path_str.replace("$dataDir", str(data_dir))

    def _load_featuremap_decoder(self, output_cfg: Mapping[str, Any], output_dir: Path) -> FeatureMapDecoder | None:
        featuremap_path = output_cfg.get("featuremap_path")
        if not featuremap_path:
            return None
        resolved_path = self._resolve_featuremap_path(str(featuremap_path), output_dir)
        try:
            known_names = self._collect_known_feature_names(output_cfg)
            decoder = FeatureMapDecoder.from_file(resolved_path, known_feature_names=known_names)
            logging.info("Loaded featuremap from %s", resolved_path)
            return decoder
        except Exception as e:
            logging.warning("Failed to load featuremap from %s: %s", resolved_path, e)
            return None

    def _v1_decode_settings(self, output_cfg: Mapping[str, Any]) -> tuple[set[str] | None, set[str] | None, set[str], dict[str, tuple[str, ...]]]:
        """Determine non-numeric fields to decode and numeric/internal fields to exclude."""
        input_columns = (self._config("input", {}) or {}).get("input_column", {}) or {}
        model_schema = (self._config("model", {}) or {}).get("feature_schema", {}) or {}

        dense_cols: set[str] = set()
        label_cols: set[str] = set()
        sparse_seq_cols: set[str] = set()
        sparse_int_cols: set[str] = set()
        sparse_float_cols: set[str] = set()

        for entry in input_columns.get("dense", []) or ():
            name, _ = self._column_name_and_dtype(entry, "float32")
            if name:
                dense_cols.add(name)
        for entry in input_columns.get("labels", []) or ():
            name, _ = self._column_name_and_dtype(entry, "float32")
            if name:
                label_cols.add(name)
        for entry in input_columns.get("sparse_seq", []) or ():
            name, _ = self._column_name_and_dtype(entry, "int64")
            if name:
                sparse_seq_cols.add(name)
        for entry in input_columns.get("sparse", []) or ():
            name, dtype = self._column_name_and_dtype(entry, "int64")
            if not name:
                continue
            if dtype.startswith("float"):
                sparse_float_cols.add(name)
            else:
                sparse_int_cols.add(name)

        exclude_features: set[str] = set(self._INTERNAL_NUMERIC_OR_LABEL_FIELDS)
        exclude_features.update(dense_cols)
        exclude_features.update(label_cols)
        exclude_features.update(sparse_float_cols)
        for label_name in (model_schema.get("labels", {}) or {}).values():
            if label_name:
                exclude_features.add(str(label_name))
        # Treat schema numeric fields as numeric exclusions unless explicitly
        # declared as non-float sparse / sparse_seq columns in input_column.
        for field_key in ("static_numeric_fields", "context_numeric_fields"):
            for name in model_schema.get(field_key, []) or ():
                name_str = str(name)
                if name_str not in sparse_int_cols and name_str not in sparse_seq_cols:
                    exclude_features.add(name_str)
        for name in output_cfg.get("numeric_feature_names", []) or ():
            exclude_features.add(str(name))

        configured_sequences = set(output_cfg.get("sequence_feature_names", []) or ())
        if configured_sequences:
            sequence_features: set[str] | None = (
                configured_sequences
                | sparse_seq_cols
                | {str(name) for name in (model_schema.get("sequence_fields", []) or ())}
            ) - exclude_features
        else:
            sequence_features = None

        configured_scalars = set(output_cfg.get("scalar_feature_names", []) or ())
        scalar_features: set[str] | None = (configured_scalars - exclude_features) if configured_scalars else None

        aliases: dict[str, tuple[str, ...]] = dict(self._V1_FEATURE_ALIASES)
        user_id_field = str(model_schema.get("user_id_field", "auid"))
        if user_id_field != "auid":
            aliases["auid"] = (user_id_field,)

        return sequence_features, scalar_features, exclude_features, aliases

    def _compile_condition(
        self,
        raw_condition_cfg: Mapping[str, Any] | None,
        output_cfg: Mapping[str, Any],
        output_dir: Path,
        *,
        default_total_records: int | None = None,
    ) -> ConditionSpec:
        if not raw_condition_cfg or not bool(raw_condition_cfg.get("enabled", False)):
            return ConditionSpec(enabled=False)
        cond_fields = collect_condition_feature_names(raw_condition_cfg)
        cond_decoder = None
        if cond_fields:
            raw_path = output_cfg.get("featuremap_path") or self._resolve_adapter_featuremap_path()
            resolved = self._resolve_featuremap_path(str(raw_path), output_dir) if raw_path else None
            if resolved and Path(resolved).exists():
                try:
                    cond_decoder = FeatureMapDecoder.from_file(
                        resolved,
                        known_feature_names=cond_fields,
                        only_feature_names=cond_fields,
                        build_global_reverse_map=False,
                    )
                except Exception as exc:
                    logging.warning("AdCSPP condition: failed to load featuremap %s: %s", resolved, exc)
        return compile_condition_spec(
            raw_condition_cfg,
            feature_map_decoder=cond_decoder,
            default_total_records=default_total_records,
        )

    def _output_field_settings(self, output_cfg: Mapping[str, Any]) -> tuple[bool, set[str] | None]:
        """Resolve whether internal simulator fields are emitted and the exact allowed feature whitelist."""
        include_internal = bool(output_cfg.get("include_internal_fields", False))
        only_training = bool(output_cfg.get("only_training_features", True))
        if not only_training:
            return include_internal, None
        input_columns = (self._config("input", {}) or {}).get("input_column", {}) or {}
        if not input_columns:
            return include_internal, None
        allowed: set[str] = {"is_click", "is_conversion"}
        for section in ("sparse", "sparse_seq", "dense"):
            for entry in input_columns.get(section, []) or ():
                name, _ = self._column_name_and_dtype(entry, "int64")
                if name:
                    allowed.add(name)
        return include_internal, allowed

    @classmethod
    def _traffic_row(
        cls,
        step: dict,
        *,
        include_decode_hints: bool = False,
        include_internal_fields: bool = False,
        allowed_output_fields: set[str] | frozenset[str] | None = None,
    ) -> dict:
        return format_traffic_row(
            step,
            include_decode_hints=include_decode_hints,
            include_internal_fields=include_internal_fields,
            allowed_output_fields=allowed_output_fields,
        )

    def _save_generated_traffic(self, generated: list[dict]) -> str | None:
        output_cfg = self.cfg.get("output", {}) or {}
        if not bool(output_cfg.get("save_traffic", False)):
            return None
        output_dir = Path(output_cfg.get("output_dir", "outputs"))
        file_name = str(output_cfg.get("file_name", "generated_traffic.jsonl"))
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / file_name
        decoder = self._load_featuremap_decoder(output_cfg, output_dir)
        sequence_features, scalar_features, exclude_features, aliases = self._v1_decode_settings(output_cfg)
        include_internal, allowed_fields = self._output_field_settings(output_cfg)
        with output_path.open("w", encoding="utf-8") as handle:
            for step in generated:
                row = self._traffic_row(
                    step,
                    include_decode_hints=bool(decoder),
                    include_internal_fields=include_internal,
                    allowed_output_fields=allowed_fields,
                )
                if decoder:
                    row = decoder.decode_row(
                        row,
                        sequence_feature_names=sequence_features,
                        scalar_feature_names=scalar_features,
                        feature_aliases=aliases,
                        exclude_feature_names=exclude_features,
                        preserve_unmapped=True,
                    )
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        logging.info("AdCSPP generated traffic saved to %s (%d rows)", output_path, len(generated))
        return str(output_path)

    def _distribution_report(self, generated: list[dict], real_rows=None) -> dict:
        """Section 11.2 distribution summary over generated trajectory steps."""
        rows = [self._traffic_row(step) for step in generated]
        return evaluate_distributions(rows, real_rows=real_rows)

    def _target_records(self) -> int | None:
        """Return the requested total row count, if generation is bounded."""
        value = None
        for key in ("num_records", "num_record", "target_records", "n_gen"):
            candidate = self.cfg.get(key)
            if candidate is not None:
                value = candidate
                break
        if value is None:
            return None
        value = int(value)
        if value <= 0:
            raise ValueError("num_records must be positive when provided")
        return value

    def _configured_steps(self) -> int | None:
        """Read an optional fixed-length override for backward compatibility."""
        value = self.cfg.get("num_steps")
        return None if value is None else max(1, int(value))

    def _num_workers(self) -> int:
        return max(1, int(self.cfg.get("num_workers", 1)))

    def _keep_in_memory(self) -> bool:
        return bool(self.cfg.get("keep_in_memory", True))

    def _start_timestamp(self, default: int = 1) -> int:
        raw = self.cfg.get("start_timestamp", default)
        if raw is None:
            return int(default)
        return parse_event_timestamp(raw, default=default)

    def _worker_decode_payload(
        self,
        output_cfg: Mapping[str, Any],
        output_dir: Path,
        *,
        joint_mode: bool = False,
        exclude_user_id: bool = False,
    ) -> dict[str, Any]:
        raw_path = output_cfg.get("featuremap_path")
        resolved_path = self._resolve_featuremap_path(str(raw_path), output_dir) if raw_path else None
        known_names = self._collect_known_feature_names(output_cfg)
        if joint_mode:
            model_schema = (self._config("model", {}) or {}).get("feature_schema", {}) or {}
            user_id_field = str(model_schema.get("user_id_field", "auid"))
            only_names = {user_id_field, "auid", "slot_id", "ad_id", "adid"}
            return {
                "featuremap_path": resolved_path,
                "known_feature_names": known_names,
                "only_feature_names": only_names,
                "scalar_feature_names": {"user_id", "slot_id", "ad_id"},
                "feature_aliases": {
                    "user_id": (user_id_field, "auid"),
                    "slot_id": ("slot_id",),
                    "ad_id": ("ad_id", "adid"),
                },
            }
        sequence_features, scalar_features, exclude_features, aliases = self._v1_decode_settings(output_cfg)
        input_columns = (self._config("input", {}) or {}).get("input_column", {}) or {}
        model_schema = (self._config("model", {}) or {}).get("feature_schema", {}) or {}
        user_id_field = str(model_schema.get("user_id_field", "auid"))
        if exclude_user_id:
            exclude_features = set(exclude_features) | {"auid", user_id_field}
        only_names: set[str] | None = None
        if input_columns or model_schema:
            only_names = (set(known_names) - set(exclude_features)) - {"req_time"}
            if sequence_features:
                only_names.update(sequence_features)
            if scalar_features:
                only_names.update(scalar_features)
            for alias_targets in aliases.values():
                only_names.update(alias_targets)
            if exclude_user_id:
                only_names.discard("auid")
                only_names.discard(user_id_field)
        return {
            "featuremap_path": resolved_path,
            "known_feature_names": known_names,
            "only_feature_names": only_names,
            "sequence_feature_names": sequence_features,
            "scalar_feature_names": scalar_features,
            "exclude_feature_names": exclude_features,
            "feature_aliases": aliases,
        }

    @staticmethod
    def _prepare_output_shards(
        output_cfg: Mapping[str, Any],
        num_shards: int,
        *,
        default_file_name: str,
        default_save: bool,
    ) -> tuple[bool, bool, Path, Path | None, list[str | None]]:
        save_traffic = bool(output_cfg.get("save_traffic", default_save))
        sharded = bool(output_cfg.get("sharded", False))
        output_dir = Path(output_cfg.get("output_dir", "outputs"))
        if not save_traffic:
            return False, sharded, output_dir, None, [None] * num_shards
        output_dir.mkdir(parents=True, exist_ok=True)
        file_name = str(output_cfg.get("file_name", default_file_name))
        output_path = output_dir / file_name
        stem = output_path.stem
        suffix = output_path.suffix or ".jsonl"
        if sharded:
            shard_paths = [str(output_dir / f"{stem}.part-{idx:03d}{suffix}") for idx in range(num_shards)]
        elif num_shards == 1:
            shard_paths = [str(output_path)]
        else:
            shard_paths = [str(output_dir / f".{stem}.worker-{idx:03d}.tmp") for idx in range(num_shards)]
        return True, sharded, output_dir, output_path, shard_paths

    @staticmethod
    def _finalize_output_shards(
        save_traffic: bool,
        sharded: bool,
        output_path: Path | None,
        shard_paths: list[str | None],
        *,
        decode_cfg: Mapping[str, Any] | None = None,
        joint_mode: bool = False,
    ) -> tuple[str | None, list[str]]:
        active_shards = [path for path in shard_paths if path]
        if not save_traffic or output_path is None:
            return None, []
        return decode_and_finalize_shards(
            active_shards,
            output_path,
            sharded=sharded,
            decode_cfg=decode_cfg,
            joint_mode=joint_mode,
        )

    def _run_joint_generation(self) -> None:
        """Run the autonomous-opportunity mode through the same generate task."""
        model_cfg = self._config("model", {}) or {}
        candidate_pool = list(self.cfg.get("candidate_pool", []) or [])
        if not candidate_pool:
            raise ValueError("joint generation requires an upstream candidate_pool")
        prior_path = self.cfg.get("flow_prior_path", model_cfg.get("flow_prior_path", "checkpoints/adcsp_flow_prior.json"))
        prior = AdCSPPFlowPrior.load(prior_path)
        model = self._model()
        profile, history = prior.sample_profile_with_history(user_id="joint_build")
        latent_dim = int(model_cfg.get("latent_dim", 16))
        state = UserStateBuilder.build(profile, aggregate_features=history, latent_dim=latent_dim)
        from inputs.adcsp.schema import ExposureContext
        first_candidate = candidate_pool[0]
        start_timestamp = self._start_timestamp(prior.default_start_timestamp(1))
        if not isinstance(first_candidate, ExposureContext):
            first_candidate = ExposureContext(
                "joint_build_candidate",
                start_timestamp,
                str(first_candidate.get("slot_id", "unknown")),
                dict(first_candidate),
            )
        click_window = int(self.cfg.get("click_window_seconds", 30))
        conversion_window = int(self.cfg.get("conversion_window_seconds", 3600))
        max_sequence_length = int(self.cfg.get("max_sequence_length", 20))
        self._build_all_weights(model, state, first_candidate, click_window, conversion_window)
        self._restore(model, self.cfg.get("checkpoint_path", model_cfg.get("checkpoint_path")))

        num_users = max(1, int(self.cfg.get("num_users", 1)))
        horizon_seconds = int(self.cfg.get("horizon_seconds", 86400))
        base_seed = int(self.cfg.get("seed", model_cfg.get("seed", 42)))
        keep_in_memory = self._keep_in_memory()
        output_cfg = self.cfg.get("output", {}) or {}
        event_timestamp_field = str((model_cfg.get("feature_schema", {}) or {}).get("event_timestamp_field", "logid"))

        num_workers = min(self._num_workers(), num_users)
        save_traffic, sharded, output_dir, output_path, shard_paths = self._prepare_output_shards(
            output_cfg,
            num_workers,
            default_file_name="generated_joint_traffic.jsonl",
            default_save=True,
        )
        compiled_weights = export_compiled_weights(model)
        decode_cfg = self._worker_decode_payload(output_cfg, output_dir, joint_mode=True) if save_traffic else {}

        use_real_user_ids = bool(self.cfg.get("use_real_user_ids", False))
        base_users, remainder = divmod(num_users, num_workers)
        payloads = []
        offset = 0
        for worker_idx in range(num_workers):
            worker_users = base_users + (1 if worker_idx < remainder else 0)
            payloads.append({
                "compiled_weights": compiled_weights,
                "prior_path": str(prior_path),
                "click_window_seconds": click_window,
                "conversion_window_seconds": conversion_window,
                "max_sequence_length": max_sequence_length,
                "seed": base_seed + worker_idx * 1_000_003,
                "num_users": worker_users,
                "user_offset": offset,
                "use_real_user_ids": use_real_user_ids,
                "worker_idx": worker_idx,
                "num_workers": num_workers,
                "latent_dim": latent_dim,
                "candidate_pool": candidate_pool,
                "start_timestamp": start_timestamp,
                "horizon_seconds": horizon_seconds,
                "policy_embedding": self.cfg.get("policy_embedding"),
                "mask_constraints": self.cfg.get("candidate_constraints"),
                "sample": bool(self.cfg.get("sample", True)),
                "max_events": int(self.cfg.get("max_events", 10000)),
                "keep_in_memory": keep_in_memory,
                "shard_path": shard_paths[worker_idx],
                "decode_cfg": decode_cfg,
                "event_timestamp_field": event_timestamp_field,
            })
            offset += worker_users

        del model, prior
        gc.collect()
        worker_results = execute_parallel_workers(run_v2_joint_worker, payloads, num_workers)
        traffic_path, traffic_paths = self._finalize_output_shards(
            save_traffic, sharded, output_path, shard_paths, decode_cfg=decode_cfg, joint_mode=True
        )

        constraint_eval = StreamingConstraintEvaluator()
        all_events = []
        all_trajectories = []
        total_events = 0
        for res in worker_results:
            constraint_eval.merge_report(res["constraint_report"])
            total_events += int(res["event_count"])
            if keep_in_memory:
                all_events.extend(res["events"] or [])
                all_trajectories.extend(res["trajectories"] or [])

        constraint_report = constraint_eval.finalize()
        if not constraint_report["all_passed"]:
            logging.warning("AdCSPP joint generation constraint violations: %s", constraint_report)
        self.results = {"events": all_events, "trajectories": all_trajectories}
        self.result = {
            "user_count": num_users,
            "event_count": total_events,
            "traffic_path": traffic_path,
            "traffic_paths": traffic_paths,
            "constraint_report": constraint_report,
            "num_workers": num_workers,
        }

    def run(self) -> None:
        generation_mode = str(self.cfg.get("generation_mode", "conditional")).lower()
        if generation_mode in {"joint", "autonomous"}:
            self._run_joint_generation()
            return
        dataset = getattr(self, "generate_dataset", None)
        if dataset is None:
            dataset = getattr(self, "test_dataset", None)
        prior_only = bool(self.cfg.get("generate_from_prior", False))
        if dataset is None and not prior_only:
            raise ValueError("AdCSPPFlowGenerateTask requires the platform generation/test dataset")

        model_cfg = self._config("model", {}) or {}
        model = self._model()
        click_window = int(self.cfg.get("click_window_seconds", 30))
        conversion_window = int(self.cfg.get("conversion_window_seconds", 3600))
        max_sequence_length = int(self.cfg.get("max_sequence_length", 20))
        latent_dim = int(model_cfg.get("latent_dim", 16))
        base_seed = int(self.cfg.get("seed", model_cfg.get("seed", 42)))
        checkpoint_path = self.cfg.get(
            "checkpoint_path",
            model_cfg.get("checkpoint_path", "checkpoints/adcsp_model.weights.h5"),
        )
        prior_path = self.cfg.get(
            "flow_prior_path",
            model_cfg.get("flow_prior_path", str(Path(checkpoint_path).with_name("adcsp_flow_prior.json"))),
        )
        use_prior_contexts = bool(self.cfg.get("generate_new_contexts", False))
        target_records = self._target_records()
        configured_steps = self._configured_steps()
        keep_in_memory = self._keep_in_memory()
        output_cfg = self.cfg.get("output", {}) or {}

        if prior_only:
            # Fully synthetic mode generates purely from the training-fitted
            # flow prior, completely decoupled from test_dataset (which stays
            # reserved for evaluation).  There is deliberately no hand-written
            # feature fallback here.
            flow_prior = AdCSPPFlowPrior.load(prior_path)
            requested_users = self.cfg.get("num_users")
            seed_profile, seed_history = flow_prior.sample_profile_with_history()
            seed_state = UserStateBuilder.build(
                seed_profile,
                aggregate_features=seed_history,
                latent_dim=latent_dim,
            )
            raw_start_ts = self.cfg.get("start_timestamp")
            prior_start_ts = (
                parse_event_timestamp(raw_start_ts, default=flow_prior.default_start_timestamp())
                if raw_start_ts is not None
                else None
            )
            seed_ts = prior_start_ts if prior_start_ts is not None else flow_prior.default_start_timestamp()
            seed_context = flow_prior.sample_context(seed_profile, seed_ts)
            self._build_all_weights(model, seed_state, seed_context, click_window, conversion_window)
            self._restore(model, checkpoint_path)
            compiled_weights = export_compiled_weights(model)

            use_real_user_ids = bool(self.cfg.get("use_real_user_ids", False))
            prior_user_pool_size = len(flow_prior.user_id_pool)

            # Compile optional conditional generation spec & calibrate hazard scales
            output_dir_preview = Path(output_cfg.get("output_dir", "outputs"))
            condition_spec = self._compile_condition(
                self.cfg.get("condition"),
                output_cfg,
                output_dir_preview,
                default_total_records=target_records,
            )
            if target_records is None and condition_spec.enabled and condition_spec.volume_targets:
                primary_vol = next(iter(condition_spec.volume_targets.values()))
                inferred = sum(int(v) for v in primary_vol.values())
                if inferred > 0:
                    target_records = inferred
            if target_records is None and requested_users is None:
                raise ValueError("prior-only generation requires num_records, num_users, or condition.volume_targets")

            click_hazard_scale = 1.0
            conversion_hazard_scale = 1.0
            calibration_summary: dict[str, Any] | None = None
            if condition_spec.enabled and condition_spec.has_any_constraint:
                # Validate condition filters upfront before spawning workers, and
                # run fast Monte-Carlo hazard calibration when target CTR/CVR is set.
                probe_sampler = ConditionalPriorSampler(flow_prior, condition_spec)
                if condition_spec.has_behavior_targets:
                    probe_model = FastAdCSPPModel(compiled_weights, max_sequence_length=max_sequence_length)
                    click_hazard_scale, conversion_hazard_scale, calibration_summary = calibrate_behavior_scales(
                        probe_model,
                        probe_sampler,
                        condition_spec,
                        click_window_seconds=click_window,
                        conversion_window_seconds=conversion_window,
                        latent_dim=latent_dim,
                        seed=base_seed,
                    )
                    logging.info(
                        "AdCSPP conditional behavior calibration: base_ctr=%.4f target_ctr=%s calibrated_ctr=%.4f "
                        "(click_scale=%.4f) | base_cvr=%.4f target_cvr=%s calibrated_cvr=%.4f (conv_scale=%.4f)",
                        calibration_summary["base_ctr"],
                        calibration_summary["target_ctr"],
                        calibration_summary["calibrated_ctr"],
                        click_hazard_scale,
                        calibration_summary["base_cvr"],
                        calibration_summary["target_cvr"],
                        calibration_summary["calibrated_cvr"],
                        conversion_hazard_scale,
                    )
                    del probe_model
                del probe_sampler

            condition_payload = condition_spec.to_dict() if condition_spec.has_any_constraint else None

            total_work = int(target_records) if target_records is not None else int(requested_users)
            num_workers = min(self._num_workers(), max(1, total_work))
            save_traffic, sharded, output_dir, output_path, shard_paths = self._prepare_output_shards(
                output_cfg,
                num_workers,
                default_file_name="generated_traffic.jsonl",
                default_save=False,
            )
            decode_cfg = (
                self._worker_decode_payload(
                    output_cfg,
                    output_dir,
                    joint_mode=False,
                    exclude_user_id=not use_real_user_ids,
                )
                if save_traffic
                else {}
            )
            include_internal_fields, allowed_output_fields = self._output_field_settings(output_cfg)

            payloads = []
            if target_records is not None:
                base_rec, rem_rec = divmod(int(target_records), num_workers)
                for worker_idx in range(num_workers):
                    worker_target = base_rec + (1 if worker_idx < rem_rec else 0)
                    payloads.append({
                        "compiled_weights": compiled_weights,
                        "prior_path": str(prior_path),
                        "click_window_seconds": click_window,
                        "conversion_window_seconds": conversion_window,
                        "max_sequence_length": max_sequence_length,
                        "seed": base_seed + worker_idx * 1_000_003,
                        "target_records": worker_target,
                        "num_users": None,
                        "configured_steps": configured_steps,
                        "start_timestamp": prior_start_ts,
                        "sample": bool(self.cfg.get("sample", True)),
                        "latent_dim": latent_dim,
                        "user_offset": worker_idx * max(1, worker_target),
                        "use_real_user_ids": use_real_user_ids,
                        "worker_idx": worker_idx,
                        "num_workers": num_workers,
                        "keep_in_memory": keep_in_memory,
                        "shard_path": shard_paths[worker_idx],
                        "decode_cfg": decode_cfg,
                        "include_internal_fields": include_internal_fields,
                        "allowed_output_fields": allowed_output_fields,
                        "condition_spec": condition_payload,
                        "click_hazard_scale": click_hazard_scale,
                        "conversion_hazard_scale": conversion_hazard_scale,
                    })
            else:
                base_users, rem_users = divmod(int(requested_users), num_workers)
                offset = 0
                for worker_idx in range(num_workers):
                    worker_users = base_users + (1 if worker_idx < rem_users else 0)
                    payloads.append({
                        "compiled_weights": compiled_weights,
                        "prior_path": str(prior_path),
                        "click_window_seconds": click_window,
                        "conversion_window_seconds": conversion_window,
                        "max_sequence_length": max_sequence_length,
                        "seed": base_seed + worker_idx * 1_000_003,
                        "target_records": None,
                        "num_users": worker_users,
                        "configured_steps": configured_steps,
                        "start_timestamp": prior_start_ts,
                        "sample": bool(self.cfg.get("sample", True)),
                        "latent_dim": latent_dim,
                        "user_offset": offset,
                        "use_real_user_ids": use_real_user_ids,
                        "worker_idx": worker_idx,
                        "num_workers": num_workers,
                        "keep_in_memory": keep_in_memory,
                        "shard_path": shard_paths[worker_idx],
                        "decode_cfg": decode_cfg,
                        "include_internal_fields": include_internal_fields,
                        "allowed_output_fields": allowed_output_fields,
                        "condition_spec": condition_payload,
                        "click_hazard_scale": click_hazard_scale,
                        "conversion_hazard_scale": conversion_hazard_scale,
                    })
                    offset += worker_users

            del model, flow_prior
            gc.collect()
            worker_results = execute_parallel_workers(run_v1_prior_worker, payloads, num_workers)
            total_uid_overflow = sum(int(res.get("real_uid_overflow", 0)) for res in worker_results)
            if use_real_user_ids and total_uid_overflow > 0:
                logging.warning(
                    "AdCSPP generation exhausted real user_id_pool (%d unique IDs); "
                    "%d overflow users fell back to generated_user_* to avoid trajectory collisions. "
                    "Increase adcsp_flow_train.prior_max_user_ids if needed.",
                    prior_user_pool_size,
                    total_uid_overflow,
                )
            traffic_path, traffic_paths = self._finalize_output_shards(
                save_traffic, sharded, output_path, shard_paths, decode_cfg=decode_cfg, joint_mode=False
            )

            dist_states = [res["dist_state"] for res in worker_results]
            constraint_eval = StreamingConstraintEvaluator()
            generated = []
            all_events = []
            generated_users = 0
            step_count = 0
            for res in worker_results:
                constraint_eval.merge_report(res["constraint_report"])
                generated_users += int(res["user_count"])
                step_count += int(res["step_count"])
                if keep_in_memory:
                    generated.extend(res["trajectories"] or [])
                    all_events.extend(res["events"] or [])

            self.results = {"trajectories": generated, "events": all_events}
            self.result = {
                "user_count": generated_users,
                "step_count": step_count,
                "results": self.results,
                "traffic_path": traffic_path,
                "traffic_paths": traffic_paths,
                "distribution_report": StreamingDistributionEvaluator.finalize_merged(dist_states),
                "constraint_report": constraint_eval.finalize(),
                "num_workers": num_workers,
                "condition_enabled": condition_spec.enabled,
                "calibration_summary": calibration_summary,
            }
            return

        # Group the stream by user and use request timestamps to restore the
        # chronological path.  Labels, if present, are intentionally ignored:
        # generation samples outcomes from the trained model.
        adapter = self._adapter()
        grouped = {}
        for batch in dataset:
            features, labels = prepare_batch(*batch[:2])
            for index in range(batch_size(features, labels)):
                example = adapter.example(
                    features,
                    labels,
                    index,
                    latent_dim=latent_dim,
                    feature_config=model_cfg.get("feature_schema", model_cfg.get("feature_config", {})),
                )
                grouped.setdefault(example.state.user_id, []).append(example)

        user_items = []
        for examples in grouped.values():
            examples.sort(key=lambda item: item.context.event_timestamp)
            user_items.append((examples[0].state.clone(), [item.context for item in examples]))

        if not user_items:
            self.results = {"trajectories": [], "events": []}
            self.result = {
                "user_count": 0,
                "step_count": 0,
                "results": self.results,
                "traffic_path": None,
                "traffic_paths": [],
                "distribution_report": StreamingDistributionEvaluator().finalize(),
                "constraint_report": StreamingConstraintEvaluator().finalize(),
                "num_workers": 1,
            }
            return

        if use_prior_contexts:
            # Validate prior exists upfront before spawning workers.
            AdCSPPFlowPrior.load(prior_path)

        first_state, first_contexts = user_items[0]
        self._build_all_weights(model, first_state, first_contexts[0], click_window, conversion_window)
        self._restore(model, checkpoint_path)
        compiled_weights = export_compiled_weights(model)

        num_workers = min(self._num_workers(), len(user_items))
        save_traffic, sharded, output_dir, output_path, shard_paths = self._prepare_output_shards(
            output_cfg,
            num_workers,
            default_file_name="generated_traffic.jsonl",
            default_save=False,
        )
        decode_cfg = self._worker_decode_payload(output_cfg, output_dir, joint_mode=False) if save_traffic else {}
        include_internal_fields, allowed_output_fields = self._output_field_settings(output_cfg)

        chunks: list[list] = [[] for _ in range(num_workers)]
        for idx, item in enumerate(user_items):
            chunks[idx % num_workers].append(item)

        payloads = []
        raw_start_ts = self.cfg.get("start_timestamp")
        dataset_start_ts = (
            parse_event_timestamp(raw_start_ts, default=1_700_000_000)
            if raw_start_ts is not None
            else None
        )
        base_rec, rem_rec = divmod(int(target_records), num_workers) if target_records is not None else (0, 0)
        for worker_idx in range(num_workers):
            worker_target = (base_rec + (1 if worker_idx < rem_rec else 0)) if target_records is not None else None
            payloads.append({
                "compiled_weights": compiled_weights,
                "prior_path": str(prior_path) if use_prior_contexts else None,
                "click_window_seconds": click_window,
                "conversion_window_seconds": conversion_window,
                "max_sequence_length": max_sequence_length,
                "seed": base_seed + worker_idx * 1_000_003,
                "target_records": worker_target,
                "configured_steps": configured_steps,
                "start_timestamp": dataset_start_ts,
                "sample": bool(self.cfg.get("sample", True)),
                "latent_dim": latent_dim,
                "user_offset": worker_idx * max(1, worker_target or len(chunks[worker_idx])),
                "keep_in_memory": keep_in_memory,
                "shard_path": shard_paths[worker_idx],
                "decode_cfg": decode_cfg,
                "include_internal_fields": include_internal_fields,
                "allowed_output_fields": allowed_output_fields,
                "user_items": chunks[worker_idx],
            })

        del grouped, user_items, chunks, model
        gc.collect()
        worker_results = execute_parallel_workers(run_v1_dataset_worker, payloads, num_workers)
        traffic_path, traffic_paths = self._finalize_output_shards(
            save_traffic, sharded, output_path, shard_paths, decode_cfg=decode_cfg, joint_mode=False
        )

        dist_states = [res["dist_state"] for res in worker_results]
        constraint_eval = StreamingConstraintEvaluator()
        generated = []
        all_events = []
        processed_users = 0
        step_count = 0
        for res in worker_results:
            constraint_eval.merge_report(res["constraint_report"])
            processed_users += int(res["user_count"])
            step_count += int(res["step_count"])
            if keep_in_memory:
                generated.extend(res["trajectories"] or [])
                all_events.extend(res["events"] or [])

        self.results = {"trajectories": generated, "events": all_events}
        self.result = {
            "user_count": processed_users,
            "step_count": step_count,
            "results": self.results,
            "traffic_path": traffic_path,
            "traffic_paths": traffic_paths,
            "distribution_report": StreamingDistributionEvaluator.finalize_merged(dist_states),
            "constraint_report": constraint_eval.finalize(),
            "num_workers": num_workers,
        }
        logging.info(
            "AdCSPP continuous path generation finished: users=%d steps=%d workers=%d",
            self.result["user_count"],
            self.result["step_count"],
            num_workers,
        )


class AdCSPPFlowEvaluateTask(AdCSPPFlowGenerateTask):
    """Evaluate generated traffic fidelity against real (test) traffic across all features."""

    step = "evaluate"

    def _resolve_generated_paths(self) -> list[Path]:
        explicit_many = self.cfg.get("generated_traffic_paths")
        if explicit_many:
            return [Path(p) for p in explicit_many if p]
        explicit_one = self.cfg.get("generated_traffic_path")
        if explicit_one:
            return [Path(explicit_one)]

        dep = getattr(self, "dependent_task", None)
        dep_result = getattr(dep, "result", None) if dep is not None else None
        if isinstance(dep_result, Mapping):
            paths = dep_result.get("traffic_paths") or []
            if paths:
                return [Path(p) for p in paths if p]
            single = dep_result.get("traffic_path")
            if single:
                return [Path(single)]

        gen_output = (_root_config().get("adcsp_flow_generate", {}) or {}).get("output", {}) or {}
        out_dir = Path(self.cfg.get("output_dir") or gen_output.get("output_dir") or "outputs")
        file_name = str(self.cfg.get("generated_file_name") or gen_output.get("file_name") or "generated_traffic.jsonl")
        candidate = out_dir / file_name
        if candidate.exists():
            return [candidate]
        # Fall back to sharded files if sharded output was used.
        stem = candidate.stem
        suffix = candidate.suffix
        shards = sorted(out_dir.glob(f"{stem}.part-*{suffix}"))
        if shards:
            return shards
        return [candidate]

    def _feature_type_lists(self) -> tuple[list[str] | None, list[str] | None, list[str] | None, list[str]]:
        input_columns = (self._config("input", {}) or {}).get("input_column", {}) or {}
        model_schema = (self._config("model", {}) or {}).get("feature_schema", {}) or {}
        static_num = [str(f) for f in (model_schema.get("static_numeric_fields", []) or ())]

        if not input_columns and not model_schema:
            return None, None, None, static_num

        seq_set: set[str] = set()
        num_set: set[str] = set()
        cat_set: set[str] = set()

        for entry in input_columns.get("sparse_seq", []) or ():
            name, _ = self._column_name_and_dtype(entry, "int64")
            if name:
                seq_set.add(name)
        for name in model_schema.get("sequence_fields", []) or ():
            seq_set.add(str(name))

        for entry in input_columns.get("dense", []) or ():
            name, _ = self._column_name_and_dtype(entry, "float32")
            if name:
                num_set.add(name)

        sparse_int_set: set[str] = set()
        for entry in input_columns.get("sparse", []) or ():
            name, dtype = self._column_name_and_dtype(entry, "int64")
            if not name:
                continue
            if dtype.startswith("float"):
                num_set.add(name)
            else:
                sparse_int_set.add(name)
                cat_set.add(name)

        for field_key in ("static_categorical_fields", "context_categorical_fields"):
            for name in model_schema.get(field_key, []) or ():
                name_str = str(name)
                if name_str not in seq_set and name_str not in num_set:
                    cat_set.add(name_str)
        for field_key in ("static_numeric_fields", "context_numeric_fields"):
            for name in model_schema.get(field_key, []) or ():
                name_str = str(name)
                if name_str not in seq_set and name_str not in sparse_int_set:
                    num_set.add(name_str)

        # Ensure disjoint sets (sequence > numerical > categorical)
        num_set -= seq_set
        cat_set -= seq_set
        cat_set -= num_set

        return (
            sorted(cat_set) if cat_set else None,
            sorted(num_set) if num_set else None,
            sorted(seq_set) if seq_set else None,
            static_num,
        )

    @staticmethod
    def _example_to_traffic_row(example, *, include_req_time: bool) -> dict[str, Any]:
        row: dict[str, Any] = {}
        static_features = getattr(example.state, "static_features", {}) or {}
        row.update(dict(static_features.get("features", static_features) or {}))
        row.update(dict(getattr(example.state, "dynamic_features", {}) or {}))
        row.update(dict(getattr(example.context, "features", {}) or {}))
        for name, values in (getattr(example.state, "sequence_features", {}) or {}).items():
            row[name] = list(values)
        ts = int(example.context.event_timestamp)
        row["auid"] = example.state.user_id
        row["slot_id"] = example.context.slot_id
        row["is_click"] = int(round(float(example.is_click)))
        row["is_conversion"] = int(round(float(example.is_conversion)))
        if (include_req_time or "req_time" in row) and ts > 0:
            row["req_time"] = format_event_timestamp(ts)
        return jsonable(row)

    def _stream_real_rows(self, evaluator: TrafficFidelityEvaluator, output_cfg: Mapping[str, Any], output_dir: Path) -> int:
        max_real = self.cfg.get("max_real_rows")
        max_real = int(max_real) if max_real is not None else None
        real_path = self.cfg.get("real_traffic_path")
        count = 0

        if real_path:
            path = Path(real_path)
            if not path.exists():
                raise FileNotFoundError(f"Real reference traffic file not found: {path}")
            with path.open("r", encoding="utf-8", buffering=2 * 1024 * 1024) as handle:
                for line in handle:
                    if not line or line == "\n":
                        continue
                    evaluator.update_real_row(_fast_json_loads(line))
                    count += 1
                    if max_real is not None and count >= max_real:
                        break
            return count

        dataset = getattr(self, "test_dataset", None)
        if dataset is None:
            raise ValueError("AdCSPPFlowEvaluateTask requires test_dataset or real_traffic_path")

        model_cfg = self._config("model", {}) or {}
        model_schema = model_cfg.get("feature_schema", model_cfg.get("feature_config", {})) or {}
        include_req_time = str(model_schema.get("event_timestamp_field", "logid")) == "req_time"
        adapter = self._adapter()
        ts_field = str((adapter.mapping.get("context") or {}).get("event_timestamp") or "logid")
        ts_lut = build_timestamp_lookup(adapter.feature_map_decoder, ts_field)

        # Load FeatureMapDecoder using the exact same feature whitelist as
        # prior-only generation so it hits the in-process cache in 0.000s when
        # evaluate runs right after generate (and avoids indexing 50M+ unused keys).
        decode_cfg = self._worker_decode_payload(output_cfg, output_dir, joint_mode=False, exclude_user_id=True)
        fmap_path = decode_cfg.get("featuremap_path")
        compiled_decoder = None
        if fmap_path and Path(str(fmap_path)).exists():
            try:
                decoder = FeatureMapDecoder.from_file(
                    fmap_path,
                    known_feature_names=decode_cfg.get("known_feature_names"),
                    only_feature_names=decode_cfg.get("only_feature_names"),
                    build_global_reverse_map=False,
                )
                compiled_decoder = decoder.compile_row_decoder(
                    sequence_feature_names=decode_cfg.get("sequence_feature_names"),
                    scalar_feature_names=decode_cfg.get("scalar_feature_names"),
                    feature_aliases=decode_cfg.get("feature_aliases"),
                    exclude_feature_names=decode_cfg.get("exclude_feature_names"),
                    preserve_unmapped=True,
                )
            except Exception as e:
                logging.warning("AdCSPP evaluate: failed to load featuremap %s: %s", fmap_path, e)

        user_col = str(adapter.mapping.get("user_id") or "auid")
        static_map = list((adapter.mapping.get("static") or {}).items())
        state_map = list((adapter.mapping.get("state") or {}).items())
        context_map = [
            (field, src)
            for field, src in (adapter.mapping.get("context") or {}).items()
            if field != "event_timestamp"
        ]
        seq_map = list((adapter.mapping.get("sequence") or {}).items())
        label_map = adapter.mapping.get("labels") or {}
        click_col = str(label_map.get("click", "label"))
        conv_col = str(label_map.get("conversion", "label_keyaction"))

        def _extract_scalar_list(arr: np.ndarray, n: int) -> list[Any]:
            a = np.asarray(arr)
            if a.ndim == 2 and a.shape[1] == 1:
                a = a[:, 0]
            elif a.ndim == 0:
                v = a.item()
                if isinstance(v, (bytes, np.bytes_)):
                    v = v.decode("utf-8", errors="ignore")
                return [v] * n
            if a.dtype.kind == "S":
                return [x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, np.bytes_)) else x for x in a.tolist()]
            return a.tolist()

        def _extract_seq_lists(arr: np.ndarray, n: int) -> list[list[Any]]:
            a = np.asarray(arr)
            if a.ndim == 1:
                raw_rows = [[v] for v in a.tolist()]
            else:
                raw_rows = a.tolist()
            if a.dtype.kind == "S":
                return [
                    [
                        item.decode("utf-8", errors="ignore") if isinstance(item, (bytes, np.bytes_)) else item
                        for item in seq
                        if item not in (None, b"", "", 0)
                    ]
                    for seq in raw_rows
                ]
            return [[item for item in seq if item not in (None, "", 0)] for seq in raw_rows]

        # Memoize formatted req_time strings per unique epoch second within the run
        ts_str_cache: dict[int, str] = {}
        decode_fn = compiled_decoder.decode_row if compiled_decoder is not None else None
        update_real = evaluator.update_real_row

        for batch in dataset:
            features, labels = prepare_batch(*batch[:2])
            bs = batch_size(features, labels)
            if bs <= 0:
                continue
            take = bs if max_real is None else min(bs, max_real - count)
            if take <= 0:
                break

            raw_ts_col = features.get(ts_field, features.get("logid"))
            timestamps_i64 = decode_timestamps_vectorized(raw_ts_col, bs, ts_lut)

            # Convert each present column from NumPy -> Python list ONCE per batch
            # (eliminating per-row UserProfile / UserState / ExposureContext / jsonable overhead).
            col_lists: dict[str, list[Any]] = {}
            seq_lists: dict[str, list[list[Any]]] = {}
            needed_scalars: set[str] = {user_col, "slot_id"}
            for _, src in static_map:
                needed_scalars.add(src)
            for _, src in state_map:
                needed_scalars.add(src)
            for _, src in context_map:
                needed_scalars.add(src)
            for src in needed_scalars:
                if src in features:
                    col_lists[src] = _extract_scalar_list(features[src], bs)
            for name, src in seq_map:
                if src in features:
                    seq_lists[name] = _extract_seq_lists(features[src], bs)

            labels_map = labels if isinstance(labels, Mapping) else {}
            click_src = labels_map.get(click_col, features.get(click_col))
            conv_src = labels_map.get(conv_col, features.get(conv_col))
            click_vals = _extract_scalar_list(click_src, bs) if click_src is not None else None
            conv_vals = _extract_scalar_list(conv_src, bs) if conv_src is not None else None

            user_vals = col_lists.get(user_col)
            slot_vals = col_lists.get("slot_id")

            for idx in range(take):
                row: dict[str, Any] = {}
                for field, src in static_map:
                    vals = col_lists.get(src)
                    row[field] = vals[idx] if vals is not None else None
                for field, src in state_map:
                    vals = col_lists.get(src)
                    raw_val = vals[idx] if vals is not None else None
                    row[src] = raw_val
                    row[field] = 0.0 if raw_val is None else raw_val
                for _, src in context_map:
                    vals = col_lists.get(src)
                    row[src] = vals[idx] if vals is not None else None
                for name, _ in seq_map:
                    s_list = seq_lists.get(name)
                    row[name] = s_list[idx] if s_list is not None else []

                ts = int(timestamps_i64[idx])
                uid = user_vals[idx] if user_vals is not None else "unknown"
                row["auid"] = str(uid) if uid is not None else "unknown"
                sid = slot_vals[idx] if slot_vals is not None else "unknown"
                row["slot_id"] = str(sid) if sid is not None else "unknown"
                c_val = click_vals[idx] if click_vals is not None else 0.0
                v_val = conv_vals[idx] if conv_vals is not None else 0.0
                row["is_click"] = int(round(float(c_val if c_val is not None else 0.0)))
                row["is_conversion"] = int(round(float(v_val if v_val is not None else 0.0)))
                if (include_req_time or "req_time" in row) and ts > 0:
                    ts_str = ts_str_cache.get(ts)
                    if ts_str is None:
                        ts_str = format_event_timestamp(ts)
                        ts_str_cache[ts] = ts_str
                    row["req_time"] = ts_str

                if decode_fn is not None:
                    decode_fn(row)
                update_real(row)
                count += 1

            if max_real is not None and count >= max_real:
                break

        return count

    def _stream_generated_rows(self, evaluator: TrafficFidelityEvaluator, gen_paths: list[Path]) -> int:
        max_gen = self.cfg.get("max_generated_rows")
        max_gen = int(max_gen) if max_gen is not None else None
        count = 0
        update_gen = evaluator.update_generated_row
        for path in gen_paths:
            if not path.exists():
                raise FileNotFoundError(f"Generated traffic file not found for evaluation: {path}")
            with path.open("r", encoding="utf-8", buffering=2 * 1024 * 1024) as handle:
                for line in handle:
                    if not line or line == "\n":
                        continue
                    update_gen(_fast_json_loads(line))
                    count += 1
                    if max_gen is not None and count >= max_gen:
                        return count
        return count

    def run(self) -> None:
        gen_cfg = _root_config().get("adcsp_flow_generate", {}) or {}
        gen_output_cfg = gen_cfg.get("output", {}) or {}
        output_cfg = dict(gen_output_cfg)
        output_cfg.update(self.cfg.get("output", {}) or {})
        output_dir = Path(self.cfg.get("output_dir") or output_cfg.get("output_dir") or "outputs")
        report_prefix = str(self.cfg.get("report_prefix", "evaluation"))

        raw_condition_cfg = self.cfg.get("condition")
        if raw_condition_cfg is None:
            raw_condition_cfg = gen_cfg.get("condition")
        condition_spec = self._compile_condition(
            raw_condition_cfg,
            output_cfg,
            output_dir,
            default_total_records=gen_cfg.get("num_records"),
        )

        cat_fields, num_fields, seq_fields, static_num = self._feature_type_lists()
        evaluator = TrafficFidelityEvaluator(
            categorical_fields=cat_fields,
            numerical_fields=num_fields,
            sequence_fields=seq_fields,
            static_numeric_fields=static_num,
            click_window_seconds=int(self.cfg.get("click_window_seconds", 30)),
            num_bins=int(self.cfg.get("num_bins", 20)),
            reservoir_size=int(self.cfg.get("reservoir_size", 50_000)),
            corr_reservoir_size=int(self.cfg.get("corr_reservoir_size", 20_000)),
            seed=int(self.cfg.get("seed", 42)),
            condition_spec=condition_spec if condition_spec.enabled else None,
        )

        gen_paths = self._resolve_generated_paths()
        real_count = self._stream_real_rows(evaluator, output_cfg, output_dir)
        gen_count = self._stream_generated_rows(evaluator, gen_paths)
        real_users = evaluator.real.per_user_exposure
        gen_users = evaluator.gen.per_user_exposure
        logging.info(
            "AdCSPP evaluate unique auid stats: real_rows=%d real_unique_auids=%d real_samples=%s | "
            "gen_rows=%d gen_unique_auids=%d gen_samples=%s",
            real_count,
            len(real_users),
            list(real_users.keys())[:5],
            gen_count,
            len(gen_users),
            list(gen_users.keys())[:5],
        )
        report = evaluator.finalize()

        report_paths = {}
        if bool(self.cfg.get("save_report", True)):
            report_paths = save_evaluation_report(report, output_dir, prefix=report_prefix)

        self.results = report
        self.result = {
            **report,
            "real_count": real_count,
            "generated_count": gen_count,
            "generated_paths": [str(p) for p in gen_paths],
            "report_paths": report_paths,
        }
        s = report["summary"]
        logging.info(
            "AdCSPP traffic evaluation finished: real=%d gen=%d overall_score=%.4f "
            "cat_js=%.4f num_ks=%.4f num_js=%.4f seq_len_js=%.4f seq_tok_js=%.4f "
            "corr_sim=%s hour_js=%.4f ctr(%.4f vs %.4f) hard_logic=%s reports=%s",
            real_count,
            gen_count,
            s["overall_fidelity_score"],
            s["categorical_mean_js"],
            s["numerical_mean_ks"],
            s["numerical_mean_js"],
            s["sequence_mean_length_js"],
            s["sequence_mean_token_js"],
            f"{s['numeric_correlation_similarity']:.4f}" if s["numeric_correlation_similarity"] is not None else "N/A",
            s["hour_of_day_js"],
            s["ctr_real"],
            s["ctr_gen"],
            s["all_hard_logic_passed"],
            report_paths,
        )

