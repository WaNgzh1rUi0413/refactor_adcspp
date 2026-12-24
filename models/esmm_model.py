import tensorflow as tf
from tensorflow import keras

from features.feature_builder import FeatureBuilder
from networks.network_builder import NetworkBuilder
from optimizers.optimizer_builder import OptimizerBuilder
from utils.logger import log_decorator
from .abstract_model import AbstractModel


class ESMMModel(AbstractModel):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.feature_op = None
        self.network_op = None
        self.optimizer_op = None
        self.is_predictable = False
        self.is_trainable = False
        self.ctr_label_name = cfg.get("ctr_label", "ctr")
        self.ctcvr_label_name = cfg.get("ctcvr_label", "ctcvr")
        self.conversion_label_name = cfg.get("conversion_label", "is_conversion")

        # Counterfactual-robust training options (touchpoint dropout over click history)
        feature_cfg = cfg.get("feature", {}) or {}
        self.click_slot_seq_name = feature_cfg.get(
            "click_slot_seq_name", "auid_hwdsp_clk_slotid_seq_time_365d"
        )
        self.click_ts_seq_name = feature_cfg.get(
            "click_ts_seq_name", "auid_hwdsp_clk_ts_seq_time_365d"
        )
        self.touchpoint_dropout_rate = float(cfg.get("touchpoint_dropout_rate", 0.0) or 0.0)
        self.empty_history_dropout_rate = float(cfg.get("empty_history_dropout_rate", 0.0) or 0.0)

        # Match online_before defaults: fixed loss weighting with strong cvr_aux_weight
        self.loss_weight_mode = cfg.get("loss_weight_mode", "fixed")
        self.cvr_aux_weight = float(cfg.get("cvr_aux_weight", 5.0))
        self.grad_clip_norm = float(cfg.get("grad_clip_norm", 5.0))

        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.ctr_loss_tracker = keras.metrics.Mean(name="ctr_loss")
        self.ctcvr_loss_tracker = keras.metrics.Mean(name="ctcvr_loss")
        self.cvr_aux_loss_tracker = keras.metrics.Mean(name="cvr_aux_loss")
        self.auc_ctr = keras.metrics.AUC(name="auc_ctr")
        self.auc_ctcvr = keras.metrics.AUC(name="auc_ctcvr")

        use_uncertainty_weights = self.loss_weight_mode == "uncertainty"
        if use_uncertainty_weights:
            self.log_var_ctr = self.add_weight(
                name="log_var_ctr", shape=(1,),
                initializer=tf.zeros_initializer(), trainable=True
            )
            self.log_var_ctcvr = self.add_weight(
                name="log_var_ctcvr", shape=(1,),
                initializer=tf.zeros_initializer(), trainable=True
            )
            self.log_var_cvr = self.add_weight(
                name="log_var_cvr", shape=(1,),
                initializer=tf.zeros_initializer(), trainable=True
            )
        else:
            self.log_var_ctr = None
            self.log_var_ctcvr = None
            self.log_var_cvr = None

        self.ctcvr_pos_weight = cfg.get("ctcvr_pos_weight", 3.0)
        self.pos_weight_mode = cfg.get("pos_weight_mode", "fixed")
        self.pos_weight_max = cfg.get("pos_weight_max", 20.0)
        if self.pos_weight_mode != "fixed":
            pos_rate_init = cfg.get("ctcvr_pos_rate_init", 0.01)
            self.ctcvr_pos_rate_ema = self.add_weight(
                name="ctcvr_pos_rate_ema", shape=(1,),
                initializer=tf.constant_initializer([pos_rate_init]), trainable=False
            )

        self._debug_batch_counter = tf.Variable(0, trainable=False, dtype=tf.int64)

        self.build_predictable_model()

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.ctr_loss_tracker,
            self.ctcvr_loss_tracker,
            self.cvr_aux_loss_tracker,
            self.auc_ctr,
            self.auc_ctcvr,
        ]

    @property
    def export_outputs(self):
        return self.cfg.get("output_names", ["ctr_prob", "ctcvr_prob"])

    @log_decorator
    def build_predictable_model(self):
        self.build_feature_op()
        self.build_network_op()
        self.is_predictable = True

    @log_decorator
    def build_trainable_model(self):
        self.build_optimizer_op()
        self.compile(
            optimizer=self.optimizer_op,
            run_eagerly=self.cfg.get("run_eagerly", False),
            weighted_metrics=[]
        )
        self.is_trainable = True

    @log_decorator
    def build_feature_op(self):
        self.feature_op = FeatureBuilder.build(self.cfg["feature"])

    @log_decorator
    def build_network_op(self):
        self.network_op = NetworkBuilder.build(self.cfg["network"])

    def build_loss_op(self):
        return None

    @log_decorator
    def build_optimizer_op(self):
        self.optimizer_op = OptimizerBuilder.build(self.cfg["optimizer"])

    def build_metric_op(self):
        return self.metrics

    def _apply_touchpoint_dropout(self, inputs, training):
        """Synchronously mask historical click touchpoints during training."""
        if not training:
            return inputs
        if self.touchpoint_dropout_rate <= 0.0 and self.empty_history_dropout_rate <= 0.0:
            return inputs
        if self.click_slot_seq_name not in inputs:
            return inputs

        masked_inputs = dict(inputs)
        slot_seq = masked_inputs[self.click_slot_seq_name]
        seq_shape = tf.shape(slot_seq)

        keep_mask = tf.ones(seq_shape, dtype=tf.bool)
        if self.touchpoint_dropout_rate > 0.0:
            keep_mask = tf.logical_and(
                keep_mask,
                tf.random.uniform(seq_shape, dtype=tf.float32) >= self.touchpoint_dropout_rate,
            )
        if self.empty_history_dropout_rate > 0.0:
            sample_keep = tf.random.uniform([seq_shape[0], 1], dtype=tf.float32) >= self.empty_history_dropout_rate
            keep_mask = tf.logical_and(keep_mask, sample_keep)

        masked_inputs[self.click_slot_seq_name] = tf.where(
            keep_mask, slot_seq, tf.zeros_like(slot_seq)
        )
        if self.click_ts_seq_name in masked_inputs:
            ts_seq = masked_inputs[self.click_ts_seq_name]
            masked_inputs[self.click_ts_seq_name] = tf.where(
                keep_mask, ts_seq, tf.zeros_like(ts_seq)
            )
        return masked_inputs

    def call(self, inputs, training=False):
        processed_inputs = self._apply_touchpoint_dropout(inputs, training=training)
        features = self.feature_op(processed_inputs, training=training)
        return self.network_op(features, training=training)

    def predict_with_attribution(self, inputs, bypass_calibration=False):
        """Inference helper that also returns target-attention weights on click history."""
        features = self.feature_op(inputs, training=False)
        return self.network_op(
            features,
            training=False,
            return_attention=True,
            bypass_calibration=bypass_calibration,
        )

    def predict_counterfactual(self, inputs, return_attention=False, bypass_calibration=True):
        """Counterfactual inference helper (bypasses piecewise-constant isotonic calibration by default)."""
        features = self.feature_op(inputs, training=False)
        return self.network_op(
            features,
            training=False,
            return_attention=return_attention,
            bypass_calibration=bypass_calibration,
        )

    @staticmethod
    def _binary_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-7, 1.0 - 1e-7)
        return keras.backend.binary_crossentropy(y_true, y_pred)

    def _compute_loss(self, labels, outputs):
        ctr_label = tf.reshape(tf.cast(labels[self.ctr_label_name], tf.float32), [-1, 1])
        has_ctcvr = self.ctcvr_label_name in labels
        has_conv = self.conversion_label_name in labels
        if not has_ctcvr and not has_conv:
            raise KeyError(
                "ESMM needs either '{}' or '{}' in labels".format(
                    self.ctcvr_label_name,
                    self.conversion_label_name,
                )
            )

        if has_conv:
            conversion_label = tf.reshape(tf.cast(labels[self.conversion_label_name], tf.float32), [-1, 1])
        else:
            conversion_label = tf.reshape(tf.cast(labels[self.ctcvr_label_name], tf.float32), [-1, 1])

        if has_ctcvr:
            ctcvr_label = tf.reshape(tf.cast(labels[self.ctcvr_label_name], tf.float32), [-1, 1])
        else:
            ctcvr_label = ctr_label * conversion_label

        # CTR loss: numerically stable sigmoid_cross_entropy_with_logits (matches online_before)
        if "ctr_logits" in outputs:
            ctr_loss = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(labels=ctr_label, logits=outputs["ctr_logits"])
            )
        else:
            ctr_loss = tf.reduce_mean(self._binary_loss(ctr_label, outputs["ctr_prob"]))

        if self.pos_weight_mode == "fixed":
            pos_weight = self.ctcvr_pos_weight
        else:
            current_pos_rate = tf.reduce_mean(ctcvr_label)
            new_ema = 0.99 * self.ctcvr_pos_rate_ema + 0.01 * current_pos_rate
            self.ctcvr_pos_rate_ema.assign(new_ema)
            neg_rate = 1.0 - self.ctcvr_pos_rate_ema
            ratio = neg_rate / tf.maximum(self.ctcvr_pos_rate_ema, 1e-7)
            if self.pos_weight_mode == "sqrt":
                pos_weight = tf.clip_by_value(tf.sqrt(ratio), 1.0, self.pos_weight_max)
            elif self.pos_weight_mode == "log":
                pos_weight = tf.clip_by_value(tf.math.log(1.0 + ratio), 1.0, self.pos_weight_max)
            else:
                pos_weight = self.ctcvr_pos_weight
            pos_weight = tf.stop_gradient(pos_weight)

        # CTCVR loss: clip at 1e-10 (wider than keras 1e-7) to avoid low-prob dead zone
        ctcvr_prob_safe = tf.clip_by_value(tf.cast(outputs["ctcvr_prob"], tf.float32), 1e-10, 1.0 - 1e-7)
        ctcvr_bce = -(
            ctcvr_label * tf.math.log(ctcvr_prob_safe)
            + (1.0 - ctcvr_label) * tf.math.log(1.0 - ctcvr_prob_safe)
        )
        ctcvr_weight = ctcvr_label * (pos_weight - 1.0) + 1.0
        ctcvr_loss = tf.reduce_mean(ctcvr_bce * ctcvr_weight)

        # CVR aux loss on clicked samples using cvr_logits (numerically stable, no dead zone)
        click_mask = ctr_label > 0.5

        def _cvr_aux_loss():
            if "cvr_logits" in outputs:
                return tf.reduce_mean(
                    tf.nn.sigmoid_cross_entropy_with_logits(
                        labels=tf.boolean_mask(conversion_label, click_mask),
                        logits=tf.boolean_mask(outputs["cvr_logits"], click_mask),
                    )
                )
            return tf.reduce_mean(
                self._binary_loss(
                    tf.boolean_mask(conversion_label, click_mask),
                    tf.boolean_mask(outputs["cvr_prob"], click_mask),
                )
            )

        cvr_aux_loss = tf.cond(
            tf.reduce_any(click_mask),
            _cvr_aux_loss,
            lambda: tf.constant(0.0)
        )

        if self.loss_weight_mode == "uncertainty" and self.log_var_ctr is not None:
            w_ctr = tf.exp(-self.log_var_ctr)
            w_ctcvr = tf.exp(-self.log_var_ctcvr)
            w_cvr = tf.exp(-self.log_var_cvr)
            total_loss = tf.squeeze(
                w_ctr * ctr_loss + self.log_var_ctr +
                w_ctcvr * ctcvr_loss + self.log_var_ctcvr +
                w_cvr * cvr_aux_loss + self.log_var_cvr
            )
        else:
            total_loss = ctr_loss + ctcvr_loss + self.cvr_aux_weight * cvr_aux_loss

        return {
            "ctr_label": ctr_label,
            "ctcvr_label": ctcvr_label,
            "ctr_loss": ctr_loss,
            "ctcvr_loss": ctcvr_loss,
            "cvr_aux_loss": cvr_aux_loss,
            "total_loss": total_loss,
            "pos_weight": pos_weight,
        }

    def train_step(self, data):
        inputs, labels, _ = data
        with tf.GradientTape() as tape:
            outputs = self(inputs, training=True)
            loss_result = self._compute_loss(labels, outputs)
            loss = loss_result["total_loss"]
            if self.losses:
                loss += tf.reduce_sum(self.losses)

        gradients = tape.gradient(loss, self.trainable_variables)
        # Match online_before: sanitize NaN/Inf gradients and clip global norm
        sanitized_grads = []
        for g, v in zip(gradients, self.trainable_variables):
            if g is None:
                sanitized_grads.append(None)
            elif isinstance(g, tf.IndexedSlices):
                clean_vals = tf.where(tf.math.is_finite(g.values), g.values, tf.zeros_like(g.values))
                sanitized_grads.append(tf.IndexedSlices(clean_vals, g.indices, g.dense_shape))
            else:
                sanitized_grads.append(tf.where(tf.math.is_finite(g), g, tf.zeros_like(g)))

        if self.grad_clip_norm > 0:
            sanitized_grads, _ = tf.clip_by_global_norm(sanitized_grads, self.grad_clip_norm)
        self.optimizer.apply_gradients(
            [(g, v) for g, v in zip(sanitized_grads, self.trainable_variables) if g is not None]
        )
        self._maybe_debug_batch(
            loss_result["ctr_label"], loss_result["ctcvr_label"], outputs, loss,
            loss_result["ctr_loss"], loss_result["ctcvr_loss"], loss_result["cvr_aux_loss"],
            loss_result["pos_weight"],
        )
        self._update_metrics(
            loss_result["ctr_label"], loss_result["ctcvr_label"], outputs, loss,
            loss_result["ctr_loss"], loss_result["ctcvr_loss"], loss_result["cvr_aux_loss"],
        )
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        inputs, labels, _ = data
        outputs = self(inputs, training=False)
        loss_result = self._compute_loss(labels, outputs)
        loss = loss_result["total_loss"]
        self._update_metrics(
            loss_result["ctr_label"], loss_result["ctcvr_label"], outputs, loss,
            loss_result["ctr_loss"], loss_result["ctcvr_loss"], loss_result["cvr_aux_loss"],
        )
        return {metric.name: metric.result() for metric in self.metrics}

    def _update_metrics(self, ctr_label, ctcvr_label, outputs, loss, ctr_loss, ctcvr_loss, cvr_aux_loss):
        self.loss_tracker.update_state(loss)
        self.ctr_loss_tracker.update_state(ctr_loss)
        self.ctcvr_loss_tracker.update_state(ctcvr_loss)
        self.cvr_aux_loss_tracker.update_state(cvr_aux_loss)
        self.auc_ctr.update_state(ctr_label, outputs["ctr_prob"])
        self.auc_ctcvr.update_state(ctcvr_label, outputs["ctcvr_prob"])

    def _maybe_debug_batch(self, ctr_label, ctcvr_label, outputs, loss, ctr_loss, ctcvr_loss, cvr_aux_loss, pos_weight):
        should_log = tf.less(self._debug_batch_counter, 1)

        def _log():
            tf.print(
                "[debug][train]",
                "ctr_label_mean=", tf.reduce_mean(ctr_label),
                "ctcvr_label_mean=", tf.reduce_mean(ctcvr_label),
                "ctr_prob_min=", tf.reduce_min(outputs["ctr_prob"]),
                "ctr_prob_max=", tf.reduce_max(outputs["ctr_prob"]),
                "ctcvr_prob_min=", tf.reduce_min(outputs["ctcvr_prob"]),
                "ctcvr_prob_max=", tf.reduce_max(outputs["ctcvr_prob"]),
                "cvr_prob_min=", tf.reduce_min(outputs["cvr_prob"]),
                "cvr_prob_max=", tf.reduce_max(outputs["cvr_prob"]),
                "ctr_loss=", ctr_loss,
                "ctcvr_loss=", ctcvr_loss,
                "cvr_aux_loss=", cvr_aux_loss,
                "cvr_aux_weighted=", self.cvr_aux_weight * cvr_aux_loss,
                "pos_weight=", pos_weight,
                "loss=", loss,
            )
            return 0

        tf.cond(should_log, _log, lambda: 0)
        self._debug_batch_counter.assign_add(1)

    def load_weights(self, filepath, *args, **kwargs):
        if not self.built:
            self._build_variables()
        return super().load_weights(filepath, *args, **kwargs)

    @staticmethod
    def _get_feature_names(cfg, keys, default):
        for key in keys:
            if key in cfg:
                return cfg.get(key) if cfg.get(key) is not None else default
        return default

    def _build_variables(self):
        feature_cfg = self.cfg["feature"]
        default_feature_names = [f"feat_{i}" for i in range(feature_cfg.get("num_field", 23))]
        sparse_seq_feature_names = self._get_feature_names(
            feature_cfg,
            ("sparse_seq", "sparse_seq_feature_names", "feature_names"),
            default_feature_names,
        )
        sparse_feature_names = feature_cfg.get("sparse", feature_cfg.get("sparse_feature_names", []))
        dense_feature_names = feature_cfg.get("dense", feature_cfg.get("dense_feature_names", []))
        max_len = feature_cfg.get("max_len", 3)
        dummy_inputs = {
            name: tf.zeros([1, max_len], dtype=tf.int64)
            for name in sparse_seq_feature_names
        }
        dummy_inputs.update({
            name: tf.zeros([1, 1], dtype=tf.int64)
            for name in sparse_feature_names
        })
        dummy_inputs.update({
            name: tf.zeros([1, 1], dtype=tf.float32)
            for name in dense_feature_names
        })
        self(dummy_inputs, training=False)
