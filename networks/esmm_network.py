import math

import tensorflow as tf
from tensorflow import keras


class SequenceAttention(keras.layers.Layer):
    def __init__(self, dim, num_heads=2, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.query = keras.layers.Dense(dim)
        self.key = keras.layers.Dense(dim)
        self.value = keras.layers.Dense(dim)
        self.dropout = keras.layers.Dropout(dropout)
        self.out_proj = keras.layers.Dense(dim)

    def call(self, x, mask=None, training=False):
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = tf.reshape(q, [batch_size, seq_len, self.num_heads, self.head_dim])
        k = tf.reshape(k, [batch_size, seq_len, self.num_heads, self.head_dim])
        v = tf.reshape(v, [batch_size, seq_len, self.num_heads, self.head_dim])

        q = tf.transpose(q, [0, 2, 1, 3])
        k = tf.transpose(k, [0, 2, 1, 3])
        v = tf.transpose(v, [0, 2, 1, 3])

        attn = tf.matmul(q, k, transpose_b=True) * self.scale

        if mask is not None:
            mask = tf.expand_dims(tf.expand_dims(mask, axis=1), axis=-1)
            attn = tf.where(mask > 0, attn, tf.float32.min)

        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.dropout(attn, training=training)

        out = tf.matmul(attn, v)
        out = tf.transpose(out, [0, 2, 1, 3])
        out = tf.reshape(out, [batch_size, seq_len, self.dim])

        return self.out_proj(out)


class ESMMNetwork(keras.layers.Layer):
    def __init__(self, cfg, **kwargs):
        super().__init__(name=cfg.get("name", "esmm_network"), **kwargs)
        self.sparse_feature_number = cfg.get("sparse_feature_number")
        self.sparse_feature_dim = cfg.get("sparse_feature_dim")
        self.num_sparse_fields = cfg.get("num_sparse_fields", cfg.get("num_field", 0))
        self.dense_dim = cfg.get("dense_dim", 0)
        self.ctr_layer_sizes = cfg.get("ctr_fc_sizes")
        self.cvr_layer_sizes = cfg.get("cvr_fc_sizes")
        self.use_attention = cfg.get("use_attention", True)
        self.num_attention_heads = cfg.get("num_attention_heads", 2)
        mlp_input_dim = self.sparse_feature_dim * self.num_sparse_fields + self.dense_dim

        self.embedding = keras.layers.Embedding(
            input_dim=self.sparse_feature_number,
            output_dim=self.sparse_feature_dim,
            embeddings_initializer=keras.initializers.RandomUniform(),
            name="SparseFeatFactors",
        )

        if self.use_attention:
            self.attention = SequenceAttention(
                dim=self.sparse_feature_dim,
                num_heads=self.num_attention_heads,
                name="seq_attention"
            )

        self.ctr_mlp_layers = self._build_mlp(
            [mlp_input_dim] + self.ctr_layer_sizes + [1],
            use_bn=cfg.get("use_bn", False),
            dropout_rate=cfg.get("dropout_rate", 0.0),
        )
        self.cvr_mlp_layers = self._build_mlp(
            [mlp_input_dim] + self.cvr_layer_sizes + [1],
            use_bn=cfg.get("use_bn", False),
            dropout_rate=cfg.get("dropout_rate", 0.0),
        )

    @staticmethod
    def _build_mlp(sizes, use_bn=False, dropout_rate=0.0):
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(keras.layers.Dense(
                units=sizes[i + 1],
                kernel_initializer=keras.initializers.RandomNormal(
                    stddev=1.0 / math.sqrt(sizes[i])
                ),
            ))
            if i < len(sizes) - 2:
                if use_bn:
                    layers.append(keras.layers.BatchNormalization())
                layers.append(keras.layers.ReLU())
                if dropout_rate > 0:
                    layers.append(keras.layers.Dropout(dropout_rate))
        return layers

    def call(self, inputs, training=False):
        sparse_seq_features = inputs.get("sparse_seq_features", [])
        sparse_scalar_features = inputs.get("sparse_scalar_features", [])

        sparse_vectors = []
        for sparse_feature in sparse_seq_features:
            sparse_feature = tf.cast(sparse_feature, tf.int32)
            sparse_feature = sparse_feature % self.sparse_feature_number
            emb = self.embedding(sparse_feature)
            mask = tf.cast(tf.not_equal(sparse_feature, 0), emb.dtype)

            if self.use_attention:
                mask_expanded = tf.expand_dims(mask, axis=-1)
                emb = emb * mask_expanded
                attn_out = self.attention(emb, mask=mask, training=training)
                seq_vec = tf.reduce_sum(attn_out, axis=1)
            else:
                emb = emb * tf.expand_dims(mask, axis=-1)
                seq_vec = tf.reduce_sum(emb, axis=1)

            sparse_vectors.append(seq_vec)

        for sparse_feature in sparse_scalar_features:
            sparse_feature = tf.cast(sparse_feature, tf.int32)
            sparse_feature = sparse_feature % self.sparse_feature_number
            emb = self.embedding(sparse_feature)
            mask = tf.cast(tf.not_equal(sparse_feature, 0), emb.dtype)
            emb = emb * tf.expand_dims(mask, axis=-1)
            seq_vec = tf.reduce_sum(emb, axis=1)
            sparse_vectors.append(seq_vec)

        # Backward compat: if no split keys, fall back to single list
        if not sparse_seq_features and not sparse_scalar_features:
            for sparse_feature in inputs.get("sparse_features", []):
                sparse_feature = tf.cast(sparse_feature, tf.int32)
                sparse_feature = sparse_feature % self.sparse_feature_number
                emb = self.embedding(sparse_feature)
                mask = tf.cast(tf.not_equal(sparse_feature, 0), emb.dtype)
                if self.use_attention:
                    mask_expanded = tf.expand_dims(mask, axis=-1)
                    emb = emb * mask_expanded
                    attn_out = self.attention(emb, mask=mask, training=training)
                    seq_vec = tf.reduce_sum(attn_out, axis=1)
                else:
                    emb = emb * tf.expand_dims(mask, axis=-1)
                    seq_vec = tf.reduce_sum(emb, axis=1)
                sparse_vectors.append(seq_vec)

        concat_inputs = []
        if sparse_vectors:
            concat_inputs.append(tf.concat(sparse_vectors, axis=1))
        if "dense_features" in inputs:
            concat_inputs.append(tf.cast(inputs["dense_features"], tf.float32))

        if not concat_inputs:
            raise ValueError("ESMMNetwork requires at least one sparse or dense feature")

        concat_emb = tf.concat(concat_inputs, axis=1)

        ctr_logits = concat_emb
        for layer in self.ctr_mlp_layers:
            ctr_logits = layer(ctr_logits, training=training)
        ctr_prop_one = tf.nn.sigmoid(ctr_logits)

        cvr_logits = concat_emb
        for layer in self.cvr_mlp_layers:
            cvr_logits = layer(cvr_logits, training=training)
        cvr_prop_one = tf.nn.sigmoid(cvr_logits)

        ctcvr_prop_one = ctr_prop_one * cvr_prop_one

        return {
            "ctr_prob": ctr_prop_one,
            "cvr_prob": cvr_prop_one,
            "ctcvr_prob": ctcvr_prop_one,
        }
