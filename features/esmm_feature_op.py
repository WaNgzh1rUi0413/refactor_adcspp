import tensorflow as tf
from tensorflow import keras


class ESMMFeatureOp(keras.layers.Layer):
    def __init__(self, cfg, **kwargs):
        super().__init__(**kwargs)
        default_sparse_seq_names = [f"feat_{i}" for i in range(cfg.get("num_field", 23))]
        self.sparse_seq_feature_names = self._get_feature_names(
            cfg,
            ("sparse_seq", "sparse_seq_feature_names", "feature_names"),
            default_sparse_seq_names,
        )
        self.sparse_feature_names = cfg.get("sparse", cfg.get("sparse_feature_names", []))
        self.dense_feature_names = cfg.get("dense", cfg.get("dense_feature_names", []))

    @staticmethod
    def _get_feature_names(cfg, keys, default):
        for key in keys:
            if key in cfg:
                return cfg.get(key) if cfg.get(key) is not None else default
        return default

    @staticmethod
    def _to_2d(tensor, dtype):
        tensor = tf.cast(tensor, dtype)
        if tensor.shape.rank == 1:
            tensor = tf.expand_dims(tensor, axis=1)
        return tensor

    def call(self, inputs, **kwargs):
        del kwargs
        sparse_seq_features = [
            self._to_2d(inputs[name], tf.int64)
            for name in self.sparse_seq_feature_names
        ]
        sparse_scalar_features = [
            self._to_2d(inputs[name], tf.int64)
            for name in self.sparse_feature_names
        ]

        outputs = {}
        if sparse_seq_features:
            outputs["sparse_seq_features"] = sparse_seq_features
        if sparse_scalar_features:
            outputs["sparse_scalar_features"] = sparse_scalar_features

        # Backward compat: also provide combined list
        all_sparse = sparse_seq_features + sparse_scalar_features
        if all_sparse:
            outputs["sparse_features"] = all_sparse

        if self.dense_feature_names:
            dense_features = [
                tf.reshape(tf.cast(inputs[name], tf.float32), [tf.shape(inputs[name])[0], -1])
                for name in self.dense_feature_names
            ]
            outputs["dense_features"] = tf.concat(dense_features, axis=1)

        return outputs
