import json
import logging
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import TensorBoard

from core.callbacks import LogLossCallback
from metrics.callback_funcs.r2 import R2Validator
from models.abstract_model import AbstractModel
from utils import global_variables as gv
from utils.config import constants
from utils.easydict import EasyDict
from utils.logger import log_decorator
from .abstract_task import AbstractTask
from core.model_export import export_onnx


class Train(AbstractTask):
    step = 'train'

    def __init__(self,
                 cfg: EasyDict = None,
                 model: AbstractModel = None,
                 train_dataset: tf.data.Dataset = None,
                 valid_dataset: tf.data.Dataset = None):
        """
        构建一个训练任务对象
        :param cfg: EasyDict, 训练相关配置。示例
            {
                "epochs": 2,
                "save_checkpoint": True,
                "tensorboard": {
                   "log_dir": '.'
                }
            }
        :param model: AbstractModel，需要执行训练的模型。默认值None
        :param train_dataset: tf.data.Dataset. 训练集，默认值=None
        :param valid_dataset: tf.data.Dataset. 验证集，默认值=None
        """
        self.model = model
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        logging.info('Initializing task with config %s', cfg)
        self.cfg = cfg
        self.history = None
        self.checkpoint_path = None
        self.model_export_path = None

    def _check_input_arguments(self):
        """
        检查model、train_dataset是否符合训练要求
        """
        if not isinstance(self.train_dataset, tf.data.Dataset):
            raise ValueError('Input train_dataset must be a `tf.data.Dataset`. Got {}'.format(type(self.train_dataset)))
        if not isinstance(self.model, AbstractModel):
            raise ValueError('Input model must be an `AbstractModel`. Got {}.'.format(type(self.model)))
        if not self.model.is_trainable:
            raise ValueError('Input model must be trainable')

    def _build_callbacks(self) -> list:
        """
        构建keras的回调函数列表
        :return callbacks: list[callback]
        """
        log_step = self.cfg.get('log_step', 10)
        callbacks = [
            LogLossCallback(self.cfg.get('log_step', log_step)),
        ]
        if self.cfg.get("is_use_r2", False):
            r2_val_output = self.cfg.get("r2_val_output", [])
            r2_val_label = self.cfg.get("r2_val_label", [])
            callbacks.append(R2Validator(self.valid_dataset, r2_val_output, r2_val_label))

        save_checkpoint = self.cfg.get('save_checkpoint', True)
        save_best = self.cfg.get('save_best', False)
        monitor_metric = self.cfg.get('monitor_metric', 'loss')
        monitor_mode = self.cfg.get('monitor_mode', 'min')
        save_freq = self.cfg.get('save_freq', 'epoch')
        if save_checkpoint:
            callbacks.append(
                keras.callbacks.ModelCheckpoint(
                    gv.PATH_CONFIG.checkpoint_path, monitor=monitor_metric,
                    mode=monitor_mode,
                    verbose=1,
                    save_best_only=save_best,
                    save_freq=save_freq,
                    save_weights_only=True))

        if self.cfg.get('tensorboard', {}):
            tensorboard_callback = TensorBoard(
                # 日志文件保存路径
                log_dir=self.cfg.tensorboard.get('log_dir', constants.TENSORBOARD_LOG_DIR),
                # 计算权重直方图的频率（0=禁用）
                histogram_freq=self.cfg.tensorboard.get('histogram_freq', 0),
                # 是否记录模型计算图
                write_graph=self.cfg.tensorboard.get('write_graph', True),
                # 是否将模型权重以图像形式保存
                write_images=self.cfg.tensorboard.get('write_images', False),
                # 是否记录每秒处理的步数
                write_steps_per_second=self.cfg.tensorboard.get('write_steps_per_second', False),
                # 日志更新频率：'epoch'、'batch'或整数
                update_freq=self.cfg.tensorboard.get('update_freq', 10),
                # 分析指定批次的性能（0=禁用）
                profile_batch=self.cfg.tensorboard.get('profile_batch', 0),
                # 计算嵌入层可视化的频率（0=禁用）
                embeddings_freq=self.cfg.tensorboard.get('embeddings_freq', 0),
                # 嵌入层元数据（如标签名称）
                embeddings_metadata=self.cfg.tensorboard.get('embeddings_metadata', None)
            )
            callbacks.append(tensorboard_callback)

        return callbacks

    def _train_by_keras_fit(self) -> None:
        epochs = self.cfg.epochs
        if isinstance(self.train_dataset, tf.data.Dataset):
            logging.info('Using dataset for training')
            batch_size = None
        else:
            batch_size = self.cfg.get("batch_size")

        self.history = self.model.fit(
            x=self.train_dataset, batch_size=batch_size, epochs=epochs,
            validation_data=self.valid_dataset,
            callbacks=self._build_callbacks(),
            verbose=self.cfg.get('verbose', 'auto')
        )

    def _build_model_path(self) -> None:
        self.checkpoint_path = gv.PATH_CONFIG.checkpoint_path
        self.model_export_path = gv.PATH_CONFIG.model_export_path
        logging.info('Checkpoints will go to %s. Exported model will be saved at %s',
                     self.checkpoint_path, self.model_export_path)

    @log_decorator
    def run_training(self):
        """
        通过调用模型的fit接口执行训练
        """
        use_custom_train_loop = self.cfg.get('use_custom_train_loop', False)
        if use_custom_train_loop:
            self._train_loop()
        else:
            self._train_by_keras_fit()

    @log_decorator
    def export_model(self, path: str = None):
        """
        将模型导出到指定路径
        :param path: str, 模型导出路径。如果不传参或设置为None，则将基于规则自动推断导出路径
        """
        save_path = path or self.model_export_path

        logging.info('Try exporting model to %s', save_path)
        # 若导出最优模型，则先加载保存的最优模型，再导出
        if self.cfg.get('save_best', False):
            self.model.load_weights(self.checkpoint_path)
        self.model.save(save_path, include_optimizer=False)

        if self.cfg.get("save_model_train_best_score", False):
            save_train_path = self.cfg.get("save_model_train_best_train_score_path", "")
            save_valid_path = self.cfg.get("save_model_train_best_valid_score_path", "")
            if save_train_path:
                self._do_save_score(save_train_path, self.train_dataset)
            if save_valid_path:
                self._do_save_score(save_valid_path, self.valid_dataset)

        if self.cfg.get("is_use_model_version", False):
            self._save_model_version_file()

        if self.cfg.get('save_onnx', False):
            try:
                remove_dummy_opset = self.cfg.get('remove_dummpy_opset', True)
                export_onnx(self.model, save_path, remove_dummy_opset)
            except Exception as e:
                logging.error(str(e))
        logging.info('Export model done')

    def _do_save_score(self, save_path, dataset):
        logging.info(f'do save score, save path:{save_path}')
        try:
            date = gv.MTP_TASK_CONFIG.date
            save_path = save_path.replace("#period_date_placeholder", date)
            check_path = "/".join(save_path.split("/")[:-1])
            if not os.path.exists(check_path):
                os.makedirs(check_path)
            if os.path.isfile(save_path):
                os.remove(save_path)
            write_column_name = self.cfg.get("save_score_column_name", [])
            for one_batch in dataset:
                concat_list = []
                one_batch_input = one_batch[0]
                one_batch_label = one_batch[1]
                one_batch_pred = self.model.predict(one_batch_input, verbose=0)
                for key in write_column_name:
                    if key in one_batch_label:
                        concat_list.append(np.asarray(one_batch_label[key]).reshape(-1, 1))
                    elif key in one_batch_pred:
                        concat_list.append(np.asarray(one_batch_pred[key]).reshape(-1, 1))
                    else:
                        raise Exception(f"{key} not found in label or pred")
                concat_result = np.concatenate(concat_list, axis=1)
                df = pd.DataFrame(concat_result)
                df.to_csv(save_path, mode='a', index=False, header=False, encoding='utf-8', float_format='%.6f')
        except Exception as e:
            logging.info(f'do_save_score fail, not save best score. error info:{e}')
            if os.path.isfile(save_path):
                os.remove(save_path)
        logging.info(f'do save score end')

    def _save_model_version_file(self):
        logging.info("start to save model version file.")
        logging.info("checkpoint path is %s", self.checkpoint_path)
        logging.info("model export path is %s", self.model_export_path)
        try:
            save_model_version_path = gv.PATH_CONFIG.model_version_path
            if not os.path.exists(save_model_version_path):
                os.makedirs(save_model_version_path)
            version_file = os.path.join(save_model_version_path, "model_version.csv")
            version_data = {}
            if os.path.exists(version_file):
                with open(version_file, 'r', encoding='utf-8') as file:
                    json_str = file.readline().strip()
                    if json_str:
                        version_data = json.loads(json_str)
            version_data[gv.MTP_TASK_CONFIG.date] = self.checkpoint_path

            with open(version_file, 'w', encoding='utf-8', newline='') as file:
                logging.info("model version file is : %s", version_data)
                file.write(json.dumps(version_data, ensure_ascii=False))
            logging.info("end to save model version file.")

        except Exception as e:
            logging.error(f'save model version file error info: {e}')

    @log_decorator
    def _train_loop(self):
        epochs = self.cfg.epochs
        batch_size = self.cfg.batch_size
        log_step = self.cfg.get('log_step', 10)

        for epoch in range(epochs):
            logging.info("\nStart of epoch %d", epoch)

            # Iterate over the batches of the dataset.
            for step, (x_batch_train, y_batch_train) in enumerate(self.train_dataset):

                # Open a GradientTape to record the operations run
                # during the forward pass, which enables auto-differentiation.
                with tf.GradientTape() as tape:

                    # Run the forward pass of the layer.
                    # The operations that the layer applies
                    # to its inputs are going to be recorded
                    # on the GradientTape.
                    logits = self.model(x_batch_train, training=True)  # Logits for this minibatch

                    # Compute the loss value for this minibatch.
                    loss_value = self.model.loss_op(y_batch_train, logits)

                # Use the gradient tape to automatically retrieve
                # the gradients of the trainable variables with respect to the loss.
                grads = tape.gradient(loss_value, self.model.trainable_weights)

                # Run one step of gradient descent by updating
                # the value of the variables to minimize the loss.
                self.model.optimizer.apply_gradients(zip(grads, self.model.trainable_weights))

                # Log every batch.
                if step % log_step == 0:
                    logging.info(
                        "Training loss (for one batch) at step %d: %.4f",
                        step, float(loss_value))
                    logging.info("Seen so far: %s samples" % ((step + 1) * batch_size))

    def run(self):
        """
        执行任务，包含训练和导出
        """
        if not self.model:
            raise ValueError('Model is not built for train task')
        if not self.model.is_trainable:
            self.model.build_trainable_model()
        self._check_input_arguments()

        self._build_model_path()
        self.run_training()
        # 打印模型summary，包含参数量
        self.model.summary()
        self.export_model()
