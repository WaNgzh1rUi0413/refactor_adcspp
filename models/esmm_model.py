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

        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.ctr_loss_tracker = keras.metrics.Mean(name="ctr_loss")
        self.ctcvr_loss_tracker = keras.metrics.Mean(name="ctcvr_loss")
        self.cvr_aux_loss_tracker = keras.metrics.Mean(name="cvr_aux_loss")
        self.auc_ctr = keras.metrics.AUC(name="auc_ctr")
        self.auc_ctcvr = keras.metrics.AUC(name="auc_ctcvr")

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
        self.ctcvr_pos_weight = cfg.get("ctcvr_pos_weight", 5.0)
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

    def call(self, inputs, training=False):
        features = self.feature_op(inputs, training=training)
        return self.network_op(features, training=training)

    @staticmethod
    def _binary_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-7, 1.0 - 1e-7)
        return keras.backend.binary_crossentropy(y_true, y_pred)

    @staticmethod
    def _weighted_binary_loss(y_true, y_pred, pos_weight):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-7, 1.0 - 1e-7)
        bce = keras.backend.binary_crossentropy(y_true, y_pred)
        weight = y_true * (pos_weight - 1.0) + 1.0
        return bce * weight

    def _compute_loss(self, labels, outputs):
        ctr_label = tf.reshape(tf.cast(labels[self.ctr_label_name], tf.float32), [-1, 1])
        if self.ctcvr_label_name in labels:
            ctcvr_label = tf.reshape(tf.cast(labels[self.ctcvr_label_name], tf.float32), [-1, 1])
        elif self.conversion_label_name in labels:
            conversion_label = tf.reshape(tf.cast(labels[self.conversion_label_name], tf.float32), [-1, 1])
            ctcvr_label = ctr_label * conversion_label
        else:
            raise KeyError(
                "ESMM needs either '{}' or '{}' in labels".format(
                    self.ctcvr_label_name,
                    self.conversion_label_name,
                )
            )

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

        ctcvr_loss = tf.reduce_mean(
            self._weighted_binary_loss(ctcvr_label, outputs["ctcvr_prob"], pos_weight=pos_weight)
        )

        click_mask = ctr_label > 0.5

        def _cvr_aux_loss():
            return tf.reduce_mean(
                self._binary_loss(
                    tf.boolean_mask(conversion_label, click_mask),
                    tf.boolean_mask(outputs["cvr_prob"], click_mask)
                )
            )

        cvr_aux_loss = tf.cond(
            tf.reduce_any(click_mask),
            _cvr_aux_loss,
            lambda: tf.constant(0.0)
        )

        w_ctr = tf.exp(-self.log_var_ctr)
        w_ctcvr = tf.exp(-self.log_var_ctcvr)
        w_cvr = tf.exp(-self.log_var_cvr)

        total_loss = (
            w_ctr * ctr_loss + self.log_var_ctr +
            w_ctcvr * ctcvr_loss + self.log_var_ctcvr +
            w_cvr * cvr_aux_loss + self.log_var_cvr
        )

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
            loss += tf.reduce_sum(self.losses)

        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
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
                "pos_weight=", pos_weight,
                "w_ctr=", tf.exp(-self.log_var_ctr),
                "w_ctcvr=", tf.exp(-self.log_var_ctcvr),
                "w_cvr=", tf.exp(-self.log_var_cvr),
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
