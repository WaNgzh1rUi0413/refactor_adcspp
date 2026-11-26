import glob
import inspect
import json
import logging
import os
from typing import Optional

import numpy as np
import tensorflow as tf

from inputs.dataset_builder import DatasetBuilder
from models.model_builder import ModelBuilder
from core.model_export import export_onnx
from utils.global_variables import MTP_TASK_CONFIG, PATH_CONFIG
from .abstract_task import AbstractTask
from utils.path_utils import expand_path_vars, resolve_output_path, ensure_parent_dir


FLOW_RUNTIME_CACHE = {}


class GenerationTrain(AbstractTask):
    step = "generation_train"
    self_managed = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.checkpoint_path: Optional[str] = None
        self.model_export_path: Optional[str] = None

    @staticmethod
    def _safe_model_save(model, save_path: str, include_optimizer: bool = False) -> None:
        save_fn = getattr(model, "save", None)
        if not callable(save_fn):
            raise AttributeError("Model has no callable save()")

        try:
            sig = inspect.signature(save_fn)
            if "include_optimizer" in sig.parameters:
                save_fn(save_path, include_optimizer=include_optimizer)
            else:
                save_fn(save_path)
        except (TypeError, ValueError):
            save_fn(save_path)

    def _build_model_paths(self) -> None:
        output_cfg = self.cfg.get("output", {})
        input_output_dir = self.cfg.input.get("output_dir", "output")
        output_dir = expand_path_vars(input_output_dir)

        checkpoint_name = output_cfg.get("model_checkpoint")
        if checkpoint_name:
            self.checkpoint_path = resolve_output_path(output_dir, checkpoint_name)
        else:
            self.checkpoint_path = os.path.join(PATH_CONFIG.checkpoint_path, "generation_model")

        self.model_export_path = PATH_CONFIG.model_export_path

        self.checkpoint_path = expand_path_vars(self.checkpoint_path)
        self.model_export_path = expand_path_vars(self.model_export_path)
        logging.info(
            "Checkpoints will go to %s. Exported model will be saved at %s",
            self.checkpoint_path,
            self.model_export_path,
        )

    def _save_model_version_file(self) -> None:
        logging.info("Start saving model version file")
        try:
            save_model_version_path = expand_path_vars(PATH_CONFIG.model_version_path)
            if not os.path.exists(save_model_version_path):
                os.makedirs(save_model_version_path)

            version_file = os.path.join(save_model_version_path, "model_version.csv")
            version_data = {}
            if os.path.exists(version_file):
                with open(version_file, "r", encoding="utf-8") as file:
                    json_str = file.readline().strip()
                    if json_str:
                        version_data = json.loads(json_str)

            version_data[MTP_TASK_CONFIG.date] = self.checkpoint_path
            with open(version_file, "w", encoding="utf-8", newline="") as file:
                file.write(json.dumps(version_data, ensure_ascii=False))

            logging.info("Saved model version file to %s", version_file)
        except Exception as exc:
            logging.error("Save model version file failed: %s", exc, exc_info=True)

    def _load_splits(self, input_cfg, schema):
        tfrecord_dir = input_cfg.get("tfrecord_dir", "")
        file_pattern = input_cfg.get("file_pattern", "*.tfrecord.gz")
        compression_type = input_cfg.get("compression_type", "GZIP")
        compression_type_map = {"GZIP": "GZIP", "ZLIB": "ZLIB", None: None}
        compression = compression_type_map.get(compression_type)

        def list_files(base_dir, split_name):
            if not base_dir:
                return []
            path = expand_path_vars(base_dir)
            split_path = os.path.join(path, split_name)
            files = sorted(glob.glob(os.path.join(split_path, file_pattern)))
            if not files:
                logging.warning("No files found in %s with pattern %s", split_path, file_pattern)
            return files

        def _detect_feature_types(file_list, schema):
            """Read one record to detect each column's TF feature type (int64/float/bytes)"""
            raw = tf.data.TFRecordDataset(file_list[:1], compression_type=compression)
            example = None
            for raw_record in raw.take(1):
                example = tf.train.Example()
                example.ParseFromString(raw_record.numpy())
            if example is None:
                raise ValueError("Cannot read first record for type detection")
            col_types = {}
            for col in schema:
                feat = example.features.feature[col]
                kind = feat.WhichOneof("kind")
                if kind == "int64_list":
                    col_types[col] = tf.int64
                elif kind == "float_list":
                    col_types[col] = tf.float32
                else:
                    col_types[col] = tf.string
            return col_types

        def create_dataset(file_list, col_types):
            if not file_list:
                return None
            raw_dataset = tf.data.TFRecordDataset(file_list, compression_type=compression)

            feature_desc = {col: tf.io.VarLenFeature(col_types[col]) for col in schema}

            def parse_function(serialized):
                parsed = tf.io.parse_single_example(serialized, feature_desc)
                result = {}
                for col in schema:
                    sparse_val = parsed[col]
                    dtype = col_types[col]
                    if dtype == tf.string:
                        default_val = tf.constant(b"", dtype=tf.string)
                    elif dtype == tf.int64:
                        default_val = tf.constant(0, dtype=tf.int64)
                    else:
                        default_val = tf.constant(0.0, dtype=tf.float32)
                    val = tf.cond(
                        tf.greater(sparse_val.dense_shape[0], 0),
                        lambda: sparse_val.values[0],
                        lambda: default_val
                    )
                    if dtype != tf.string:
                        val = tf.strings.as_string(val)
                    result[col] = val
                return result

            return raw_dataset.map(parse_function, num_parallel_calls=tf.data.AUTOTUNE)

        train_files = list_files(tfrecord_dir, "train")
        valid_files = list_files(tfrecord_dir, "valid")
        test_files = list_files(tfrecord_dir, "test")

        if not train_files:
            raise ValueError(f"No tfrecord files found in {tfrecord_dir}/train")

        col_types = _detect_feature_types(train_files, schema)
        logging.info("Detected TFRecord column types: %s", {k: v.name for k, v in col_types.items()})

        train_ds = create_dataset(train_files, col_types)
        valid_ds = create_dataset(valid_files, col_types) if valid_files else None
        test_ds = create_dataset(test_files, col_types) if test_files else None

        return train_ds, valid_ds, test_ds

    def run(self) -> None:
        train_cfg = getattr(MTP_TASK_CONFIG, 'train_cfg', None)
        if not self.cfg.get("input") and train_cfg:
            self.cfg.input = getattr(train_cfg, 'input', None) or {}
        if not self.cfg.get("output") and train_cfg:
            self.cfg.output = getattr(train_cfg, 'output', None) or {}

        input_cfg = self.cfg.get("input", {})
        output_cfg = self.cfg.get("output", {})
        schema = self.cfg.get("schema") or (getattr(train_cfg, 'schema', None) if train_cfg else None)

        if not schema:
            raise ValueError("GenerationTrain requires schema config")

        train_ds, valid_ds, test_ds = self._load_splits(input_cfg, schema)

        if test_ds is not None:
            logging.info("Loaded test dataset")
        else:
            logging.info("Loaded test dataset: 0 (fallback to valid/train for evaluation)")

        model_cfg = self.cfg
        model_cfg.type = model_cfg.model.get("type", "GenerationModel")
        model = ModelBuilder.build(model_cfg)
        model.fit(train_ds, df_valid=valid_ds)

        self._build_model_paths()
        if hasattr(model, "save"):
            ensure_parent_dir(self.checkpoint_path)
            self._safe_model_save(model, self.checkpoint_path)
            logging.info("Saved model checkpoint to %s", os.path.abspath(self.checkpoint_path))

            if self.model_export_path:
                ensure_parent_dir(self.model_export_path)
                self._safe_model_save(model, self.model_export_path, include_optimizer=False)
                logging.info("Saved exported model to %s", os.path.abspath(self.model_export_path))
        else:
            logging.warning("Model has no save(); skip checkpoint/export step")

        FLOW_RUNTIME_CACHE["model"] = model
        FLOW_RUNTIME_CACHE["train_df"] = None
        FLOW_RUNTIME_CACHE["train_ds"] = train_ds
        FLOW_RUNTIME_CACHE["valid_ds"] = valid_ds
        FLOW_RUNTIME_CACHE["test_ds"] = test_ds
        FLOW_RUNTIME_CACHE["cfg"] = self.cfg
        logging.info("Cached train artifacts for GenerationPredict")
