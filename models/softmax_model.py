import json
import logging
import os

import numpy as np
import tensorflow as tf
from tensorflow import keras

from utils.easydict import EasyDict
from .ranking_model import RankingModel


class SoftmaxModel(RankingModel):
    """
    Softmax多分类模型，继承RankingModel，覆盖metrics/train_step/test_step/build_trainable_model。

    与RankingModel的区别：
      1. label_key/pred_key可配置，不再硬编码'label'/'pred'
      2. 不使用Keras compiled_metrics（SparseCategoricalAccuracy存在广播bug），
         改为自定义Mean metric + 手动计算top-1/top-k accuracy
      3. compile时weighted_metrics=[]，避免Keras自动追踪不兼容的metric
      4. num_classes支持"auto"，从modelTrain.json自动读取maxIndex+1

    使用方式：在YAML中配置 model.type = "SoftmaxModel"，可选配 label_key / pred_key / num_classes
    """

    def __init__(self, cfg: EasyDict) -> None:
        # 必须在 super().__init__() 之前解析 num_classes，因为父类会构建网络
        self._resolve_num_classes(cfg)
        super(SoftmaxModel, self).__init__(cfg)
        self.label_key = cfg.get('label_key', 'label')
        self.pred_key = cfg.get('pred_key', 'pred')

        # 推理时从 logit 计算 top-k，输出 pkg_name_index + score
        # Java 侧通过 featureMap.sparse.{labelKey} 反查 index→pkg_name，模型不输出 string tensor
        # infer_top_k: top-k 候选数，默认5
        # infer_temperature: 温度采样参数，T>1更均匀(给尾部类更多机会)，T<1更集中(接近top-1)
        #   T=0 等价于直接取 top-1 (确定性)，T=1.0 标准softmax概率采样
        self.infer_top_k = int(cfg.get('infer_top_k', 5))
        self.infer_temperature = float(cfg.get('infer_temperature', 0.0))

        # Logit Adjustment for long-tail classification (Menon et al., ICLR 2021)
        # 默认 tau=0.0 (关闭)，配置 logit_adjustment.tau > 0 时启用
        self.tau = float(cfg.get('logit_adjustment', {}).get('tau', 0.0))
        self.log_class_prior = None
        if self.tau > 0:
            self._init_log_class_prior(cfg.get('logit_adjustment', {}))

        # 自定义 metric tracker — 绕过 Keras SparseCategoricalAccuracy 广播 bug
        # 注意: loss_tracker 不放入 self.metrics, 因为 Keras metrics_names 已内置 'loss' 位
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.feature_loss_tracker = keras.metrics.Mean(name="feature_loss")
        self.model_loss_tracker = keras.metrics.Mean(name="model_loss")
        self.acc_tracker = keras.metrics.Mean(name="sparse_categorical_accuracy")
        self.top5_tracker = keras.metrics.Mean(name="sparse_top_5_categorical_accuracy")
        self.top10_tracker = keras.metrics.Mean(name="sparse_top_10_categorical_accuracy")

    @property
    def metrics(self):
        # 不包含 loss_tracker — Keras metrics_names 已内置 'loss' 位
        # loss_tracker 仅用于 train_step 内部追踪，evaluate 阶段由 Keras 内置 loss 机制处理
        return [
            self.feature_loss_tracker,
            self.model_loss_tracker,
            self.acc_tracker,
            self.top5_tracker,
            self.top10_tracker,
        ]

    @staticmethod
    def _resolve_num_classes(cfg: EasyDict):
        """
        从 modelTrain.json 自动解析 num_classes (maxIndex + 1)，并注入到 network 配置中。
        必须在 super().__init__() 之前调用，因为父类会构建网络。

        YAML 配置:
          model.num_classes: "auto"   → 自动从 modelTrain.json 读取
          model.num_classes: 7437     → 显式指定，不覆盖
          不配置 num_classes          → 也自动读取（默认行为）

        注入位置:
          network.modules 中 name="logits_raw" 的 hidden_units[-1]
          network.modules 中 name="logit" 的 target_shape[0]
        """
        num_classes_cfg = cfg.get('num_classes', None)
        if num_classes_cfg is not None and str(num_classes_cfg) != 'auto':
            return  # 显式指定，无需自动解析

        from utils.global_variables import MTP_TASK_CONFIG, IS_MTP
        from utils.config.constants import MTP_DATA_DIR, LOCAL_OUTPUT_DIR, DPP_MODEL_TRAIN_CONFIG, MAX_INDEX_KEY

        label_key = cfg.get('label_key', 'label')

        # 读取 modelTrain.json
        if IS_MTP:
            config_path = os.path.join(MTP_DATA_DIR, MTP_TASK_CONFIG.scene_name,
                                       MTP_TASK_CONFIG.model_id, "config",
                                       MTP_TASK_CONFIG.date, DPP_MODEL_TRAIN_CONFIG)
        else:
            config_path = os.path.join(LOCAL_OUTPUT_DIR, "config", DPP_MODEL_TRAIN_CONFIG)

        try:
            model_train_config = json.loads(open(config_path, 'r').read())
            max_index = model_train_config.get(MAX_INDEX_KEY, {}).get(label_key, 0)
            num_classes = int(max_index) + 1
        except Exception as e:
            logging.warning("Failed to auto-resolve num_classes from modelTrain.json: %s. "
                            "Falling back to YAML values.", e)
            return

        logging.info("Auto-resolved num_classes=%d from modelTrain.json "
                     "(label=%s, maxIndex=%d)", num_classes, label_key, max_index)

        # 注入到 cfg
        cfg.num_classes = num_classes
        for module in cfg.network.modules:
            module_name = module.get('name', '')
            if module_name == 'logits_raw':
                module['params']['hidden_units'][-1] = num_classes
            elif module_name == 'logit':
                module['params']['target_shape'][-1] = num_classes

    def _init_log_class_prior(self, la_cfg: EasyDict):
        """
        初始化 log class prior 用于 Logit Adjustment。
        从 class_prior_file 加载类频率，归一化后取 log。
        训练时 logit += tau * log(π_c)，使少数类获得更高偏置。
        若文件不存在，自动从训练 TFRecord 数据计算并缓存。

        :param la_cfg: EasyDict, 包含:
            - class_prior_file: str, .npy 或 .json 文件路径，存储各类的样本计数 (shape: [num_classes])
            - tau 已在 __init__ 中设置
        """
        class_prior_file = la_cfg.get('class_prior_file')
        if class_prior_file is None:
            logging.warning("logit_adjustment.tau=%.4f but no class_prior_file provided, "
                            "adjustment disabled", self.tau)
            self.tau = 0.0
            return

        try:
            if class_prior_file.endswith('.npy'):
                class_freq = np.load(class_prior_file)
            elif class_prior_file.endswith('.json'):
                with open(class_prior_file, 'r') as f:
                    class_freq = np.array(json.load(f), dtype=np.float64)
            else:
                logging.warning("Unsupported class_prior_file format: %s, adjustment disabled",
                                class_prior_file)
                self.tau = 0.0
                return
        except FileNotFoundError:
            logging.info("class_prior_file not found: %s, computing from training data...",
                         class_prior_file)
            class_freq = self._compute_class_prior_from_tfrecord(la_cfg)
            if class_freq is None:
                logging.warning("Failed to compute class_prior, adjustment disabled")
                self.tau = 0.0
                return
            # 缓存到文件，后续训练无需重复计算
            output_dir = os.path.dirname(class_prior_file)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
            np.save(class_prior_file, class_freq)
            logging.info("Saved class_prior to %s for future use, shape=%s",
                         class_prior_file, class_freq.shape)

        # 归一化为概率分布，clip 避免 log(0)
        class_prior = class_freq.astype(np.float64) / class_freq.sum()
        class_prior = np.clip(class_prior, 1e-8, None)
        log_prior = np.log(class_prior).astype(np.float32)
        self.log_class_prior = tf.constant(log_prior, dtype=tf.float32)

        logging.info("Logit adjustment enabled: tau=%.4f, %d classes, "
                     "prior range [%.6f, %.6f], log_prior range [%.4f, %.4f]",
                     self.tau, len(class_prior),
                     float(class_prior.min()), float(class_prior.max()),
                     float(log_prior.min()), float(log_prior.max()))

    def _compute_class_prior_from_tfrecord(self, la_cfg: EasyDict):
        """
        从训练 TFRecord 数据中动态计算 class prior。
        当 class_prior_file 不存在时自动调用，避免需要单独运行预处理脚本。

        :param la_cfg: EasyDict, logit_adjustment 配置
        :return: np.ndarray shape=(num_classes,) int64, 各类样本计数；失败返回 None
        """
        from utils.global_variables import MTP_TASK_CONFIG, IS_MTP
        from utils.config.constants import MTP_DATA_DIR, LOCAL_OUTPUT_DIR, DPP_MODEL_TRAIN_CONFIG, MAX_INDEX_KEY

        label_name = self.label_key

        # 确定训练数据路径和 modelTrain 配置路径
        if IS_MTP:
            period = MTP_TASK_CONFIG.date
            data_dir = os.path.join(MTP_DATA_DIR, MTP_TASK_CONFIG.scene_name,
                                    MTP_TASK_CONFIG.model_id, "data", period, "train")
            config_path = os.path.join(MTP_DATA_DIR, MTP_TASK_CONFIG.scene_name,
                                       MTP_TASK_CONFIG.model_id, "config", period,
                                       DPP_MODEL_TRAIN_CONFIG)
        else:
            data_dir = os.path.join(LOCAL_OUTPUT_DIR, "data", "train")
            config_path = os.path.join(LOCAL_OUTPUT_DIR, "config", DPP_MODEL_TRAIN_CONFIG)

        # 从 modelTrain.json 读取 num_classes (maxIndex + 1)
        try:
            model_train_config = json.loads(open(config_path, 'r').read())
            max_index = model_train_config.get(MAX_INDEX_KEY, {}).get(label_name, 0)
            num_classes = int(max_index) + 1
        except Exception as e:
            logging.warning("Failed to read modelTrain config for num_classes: %s", e)
            return None

        logging.info("Computing class prior from training data: data_dir=%s, "
                     "label=%s, num_classes=%d", data_dir, label_name, num_classes)

        # 遍历 TFRecord 文件统计类频率
        files = sorted([
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.endswith('.tfrecord.gz') or f.endswith('.tfrecord')
        ])
        if not files:
            logging.warning("No TFRecord files found in %s", data_dir)
            return None

        feature_desc = {label_name: tf.io.FixedLenFeature(dtype=tf.int64, shape=1)}
        counts = np.zeros(num_classes, dtype=np.int64)
        total_samples = 0

        for file_path in files:
            dataset = tf.data.TFRecordDataset(file_path, compression_type='GZIP')
            dataset = dataset.batch(8192).prefetch(tf.data.AUTOTUNE)
            for batch in dataset:
                examples = tf.io.parse_example(batch, feature_desc)
                labels = examples[label_name].numpy().flatten().astype(np.int64)
                valid = (labels >= 0) & (labels < num_classes)
                counts += np.bincount(labels[valid], minlength=num_classes)
                total_samples += len(labels)

        logging.info("Class prior computed: %d samples, %d/%d classes have count>0",
                     total_samples, int(np.sum(counts > 0)), num_classes)
        return counts

    def compile(self, optimizer=None, loss=None, metrics=None, **kwargs):
        """
        覆盖父类compile：忽略传入的Keras metrics，强制weighted_metrics=[]。
        原因：Keras SparseCategoricalAccuracy存在不可修复的广播bug，
        即使外部（如predict.py run_keras_eval）尝试重新compile with metrics，
        也不会注入有bug的Keras metric。所有accuracy由自定义Mean tracker计算。
        """
        # 丢弃 metrics 参数，不传给 super().compile()
        # 保留已有的optimizer/loss，避免evaluate阶段重置
        if optimizer is None and hasattr(self, 'optimizer_op') and self.optimizer_op is not None:
            optimizer = self.optimizer_op
        if loss is None and hasattr(self, 'loss_op') and self.loss_op is not None:
            loss = self.loss_op
        kwargs.setdefault('weighted_metrics', [])
        super(SoftmaxModel, self).compile(
            optimizer=optimizer,
            loss=loss,
            weighted_metrics=kwargs.pop('weighted_metrics'),
            **kwargs
        )

    def build_trainable_model(self):
        """
        覆盖父类：compile时不传Keras metrics，weighted_metrics=[]。
        所有accuracy指标由自定义Mean tracker手动更新。
        """
        self.build_optimizer_op()
        self.build_loss_op()
        self.compile(
            optimizer=self.optimizer_op,
            loss=self.loss_op,
            weighted_metrics=[]
        )
        self.is_trainable = True

    def _compute_topk_accuracy(self, y_true, y_pred, k):
        """
        计算top-k accuracy，避免tf.math.in_top_k在tf.function中的dtype问题。
        使用 tf.math.top_k + tf.equal + tf.reduce_any 实现。

        :param y_true: (batch,) int64
        :param y_pred: (batch, num_classes) float32 logits
        :param k: int
        :return: scalar float32, batch均值
        """
        # top_k_values: (batch, k), top_k_indices: (batch, k)
        _, top_k_indices = tf.math.top_k(y_pred, k=k)
        # (batch, 1) == (batch, k) -> (batch, k) bool
        y_true_expanded = tf.cast(tf.expand_dims(y_true, axis=-1), top_k_indices.dtype)
        matches = tf.equal(y_true_expanded, top_k_indices)
        # (batch,) bool -> float
        return tf.reduce_mean(tf.cast(tf.reduce_any(matches, axis=-1), tf.float32))

    def _update_metrics(self, loss, feature_loss, model_loss, y_true, y_pred):
        """
        更新所有自定义metric tracker。

        :param y_true: (batch,) int64, 已squeeze
        :param y_pred: (batch, num_classes) float32 logits
        """
        self.loss_tracker.update_state(loss)
        self.feature_loss_tracker.update_state(feature_loss)
        self.model_loss_tracker.update_state(model_loss)
        self.acc_tracker.update_state(self._compute_topk_accuracy(y_true, y_pred, k=1))
        self.top5_tracker.update_state(self._compute_topk_accuracy(y_true, y_pred, k=5))
        self.top10_tracker.update_state(self._compute_topk_accuracy(y_true, y_pred, k=10))

    def _get_history(self):
        """
        构建返回给Keras的history dict。
        包含 'loss' (Keras内置要求) + 所有 self.metrics tracker 结果。
        """
        history = {'loss': self.loss_tracker.result()}
        history.update({m.name: m.result() for m in self.metrics})
        return history

    def _extract_label_pred(self, y, y_pred):
        """
        从dict中提取label和pred tensor，并squeeze label到1D。
        """
        y_true = y[self.label_key] if isinstance(y, dict) else y
        y_pred_tensor = y_pred[self.pred_key] if isinstance(y_pred, dict) else y_pred
        # squeeze (batch, 1) -> (batch,) 以确保y_true是1D
        if isinstance(y_true, tf.Tensor) and len(y_true.shape) > 1 and y_true.shape[-1] == 1:
            y_true = tf.squeeze(y_true, axis=-1)
        return y_true, y_pred_tensor

    def train_step(self, data) -> dict:
        """
        定义在fit中每个step的行为
        :param data:
        :return:
        """
        x, y, _ = data

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)  # Forward pass

            # Logit Adjustment: 训练时 logit += tau * log(π_c)
            # 仅影响 loss 计算，不影响 metrics (metrics 用原始 y_pred)
            if self.tau > 0 and self.log_class_prior is not None:
                loss_input = dict(y_pred)  # shallow copy, 不修改原始 y_pred
                if 'logit' in loss_input:
                    loss_input['logit'] = loss_input['logit'] + self.tau * self.log_class_prior
                else:
                    loss_input = y_pred  # fallback: 无 logit key 则不调整
            else:
                loss_input = y_pred

            # Compute the loss value
            loss = self.loss_op(y, loss_input, sample_weight=y)
            model_loss = tf.reduce_sum(self.network_op.losses)
            loss += model_loss
            feature_loss = tf.reduce_sum(self.feature_op.losses)
            loss += feature_loss
        # Compute gradients
        trainable_vars = self.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)
        # Update weights
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        # 更新自定义 metrics
        y_true, y_pred_tensor = self._extract_label_pred(y, y_pred)
        self._update_metrics(loss, feature_loss, model_loss, y_true, y_pred_tensor)

        return self._get_history()

    def eval_call(self, inputs, training=False):
        """
        返回完整网络输出 {pred, logit}，供评估场景使用（如 per_group_eval）。
        绕过 call() 的推理分支（推理分支只返回 {pkg_name_index, score}，
        丢失类别维度，无法计算 top-k accuracy）。

        与 test_step 中 super().call(x, training=False) 等价，
        但作为公共接口供外部调用，无需知道父类细节。
        """
        return super().call(inputs, training=training)

    def call(self, inputs, training=False):
        """
        覆盖父类call，推理时只输出1D float tensor（Java ModelParser不支持2D和string）。
        训练时返回原始 {pred, logit}，推理时只返回选中结果。

        推理策略:
          - infer_temperature=0: 确定性 top-1
          - infer_temperature>0: 从 top-k 候选中按温度缩放概率采样选 1 个
            T>1 更均匀（给尾部类更多机会），T<1 更集中（接近 top-1）

        输出说明 (推理模式，均为2D float32 shape=(batch,1)):
          - pkg_name_index: (batch, 1) float32 — 选中 class index
            Java ModelParser 要求输出比期望多一个维度（2D→squeeze→1D List<Float>），
            1D 输出会报 "cannot copy Tensor with 1 dimensions into an object with 0"
          - score: (batch, 1) float32 — 选中的置信度分数
        """
        network_out = super().call(inputs, training=training)
        if training:
            return network_out

        # 推理模式：输出 2D float32 tensor (batch, 1)，适配 Java ModelParser 的维度约定
        # ModelParser 期望输出 tensor 比目标多一个维度：2D (batch,1) → squeeze → 1D List<Float>
        # 若输出 1D (batch,) 则报 "cannot copy Tensor with 1 dimensions into an object with 0"
        # 父类 network_out 的 pred/logit 为 (batch, num_classes) 也不行（2D→1D 但 num_classes>1 无法 squeeze）
        # Java AdxModelInferTaskImpl.fillRecommendItemForPkgName 读 pkg_name_index + score
        result = {}

        logit_tensor = network_out.get('logit')
        if logit_tensor is not None and self.infer_top_k > 0:
            top_k_scores, top_k_indices = tf.math.top_k(logit_tensor, k=self.infer_top_k)

            if self.infer_temperature > 0 and self.infer_top_k > 1:
                # 温度采样: softmax(logits/T) 作为采样概率，按概率选 1 个
                top_k_logits_scaled = top_k_scores / self.infer_temperature
                sampled_idx = tf.random.categorical(top_k_logits_scaled, num_samples=1)  # (batch, 1) int32
                sampled_idx = tf.cast(sampled_idx, tf.int32)

                batch_size = tf.shape(top_k_indices)[0]
                batch_indices = tf.range(batch_size, dtype=tf.int32)
                gather_indices = tf.stack([batch_indices, sampled_idx[:, 0]], axis=1)  # (batch, 2)
                result['pkg_name_index'] = tf.expand_dims(tf.cast(
                    tf.gather_nd(top_k_indices, gather_indices), tf.float32), axis=-1)   # (batch, 1)
                result['score'] = tf.expand_dims(
                    tf.gather_nd(top_k_scores, gather_indices), axis=-1)                # (batch, 1)
            else:
                # 确定性 top-1
                result['pkg_name_index'] = tf.expand_dims(
                    tf.cast(top_k_indices[:, 0], tf.float32), axis=-1)                 # (batch, 1)
                result['score'] = tf.expand_dims(top_k_scores[:, 0], axis=-1)            # (batch, 1)

        return result

    def test_step(self, data) -> dict:
        """
        定义在fit时evaluate的行为。
        注意：evaluate 阶段需要完整的 network_out（含 pred/logit）来计算 loss 和 top-k accuracy，
        而非推理分支的精简输出（pkg_name_index/score）。因此直接调用 super().call()。
        """
        x, y, _ = data

        # 使用完整网络输出（含 pred/logit），而非推理分支的精简输出
        y_pred = super().call(x, training=False)
        loss = self.loss_op(y, y_pred, sample_weight=y)

        # 更新自定义 metrics (eval阶段无feature_loss/model_loss)
        y_true, y_pred_tensor = self._extract_label_pred(y, y_pred)
        self._update_metrics(loss, tf.constant(0.0), tf.constant(0.0), y_true, y_pred_tensor)

        return self._get_history()
