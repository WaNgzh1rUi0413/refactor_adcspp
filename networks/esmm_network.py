import math

import tensorflow as tf
from tensorflow import keras

from networks.layers.scale_and_shift import IsotonicCalibration


class SequenceAttention(keras.layers.Layer):
    """Multi-head self-attention with proper key & query padding masks."""

    def __init__(self, dim, num_heads=2, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.supports_masking = True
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
            mask_f = tf.cast(mask > 0, attn.dtype)
            # Mask padded keys: shape [B, 1, 1, L]
            key_mask = tf.expand_dims(tf.expand_dims(mask_f, axis=1), axis=2)
            attn = tf.where(key_mask > 0, attn, tf.cast(-1e9, attn.dtype))

        attn = tf.nn.softmax(attn, axis=-1)
        if mask is not None:
            # Zero out attention weights on padded keys (handles all-zero sequences cleanly)
            attn = attn * key_mask
            attn = attn / (tf.reduce_sum(attn, axis=-1, keepdims=True) + 1e-8)

        attn = self.dropout(attn, training=training)

        out = tf.matmul(attn, v)
        out = tf.transpose(out, [0, 2, 1, 3])
        out = tf.reshape(out, [batch_size, seq_len, self.dim])
        out = self.out_proj(out)

        if mask is not None:
            # Zero out padded query positions so removed/padded slots have exact zero contribution
            query_mask = tf.expand_dims(tf.cast(mask > 0, out.dtype), axis=-1)
            out = out * query_mask

        return out


class SlotHistoryTargetAttention(keras.layers.Layer):
    """DIN-style Target Attention over time-paired historical click slot_id sequence.

    Binds historical click ``slot_id`` embeddings with aligned timestamp embeddings
    and recency positional embeddings, then computes target-conditioned attention
    weights using the current request's ``slot_id`` embedding as query.
    """

    def __init__(self, dim, max_seq_len=64, hidden_dim=32, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.hidden_dim = hidden_dim

        self.pos_embedding = keras.layers.Embedding(
            input_dim=max_seq_len,
            output_dim=dim,
            name="slot_history_pos_emb",
        )
        self.kv_proj = keras.layers.Dense(dim, name="slot_history_kv_proj")
        self.attn_hidden = keras.layers.Dense(hidden_dim, activation="relu", name="slot_target_attn_fc1")
        self.attn_dropout = keras.layers.Dropout(dropout)
        self.attn_score = keras.layers.Dense(1, name="slot_target_attn_score")

    def call(self, target_emb, seq_slot_emb, mask, seq_ts_emb=None, training=False):
        """
        :param target_emb: Tensor [B, D], current request slot embedding
        :param seq_slot_emb: Tensor [B, L, D], historical click slot embeddings
        :param mask: Tensor [B, L], 1 for valid touchpoints, 0 for padding/removed touchpoints
        :param seq_ts_emb: Optional Tensor [B, L, D], aligned historical click timestamp embeddings
        :return: (attended_vec [B, D], attn_weights [B, L])
        """
        seq_len = tf.shape(seq_slot_emb)[1]
        pos_ids = tf.minimum(tf.range(seq_len, dtype=tf.int32), self.max_seq_len - 1)
        pos_emb = tf.expand_dims(self.pos_embedding(pos_ids), axis=0)

        kv = seq_slot_emb + pos_emb
        if seq_ts_emb is not None:
            kv = kv + seq_ts_emb

        mask_f = tf.cast(mask > 0, kv.dtype)
        mask_expanded = tf.expand_dims(mask_f, axis=-1)
        kv = self.kv_proj(kv) * mask_expanded

        target_expanded = tf.tile(tf.expand_dims(target_emb, axis=1), [1, seq_len, 1])
        interaction = tf.concat(
            [target_expanded, kv, target_expanded - kv, target_expanded * kv],
            axis=-1,
        )
        h = self.attn_hidden(interaction)
        h = self.attn_dropout(h, training=training)
        scores = tf.squeeze(self.attn_score(h), axis=-1)  # [B, L]

        masked_scores = tf.where(mask_f > 0, scores, tf.cast(-1e9, scores.dtype))
        weights = tf.nn.softmax(masked_scores, axis=-1) * mask_f
        weights = weights / (tf.reduce_sum(weights, axis=-1, keepdims=True) + 1e-8)

        attended = tf.reduce_sum(tf.expand_dims(weights, axis=-1) * kv, axis=1)  # [B, D]
        return attended, weights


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
        self.use_slot_target_attention = cfg.get("use_slot_target_attention", True)
        self.slot_target_attn_hidden_dim = int(cfg.get("slot_target_attn_hidden_dim", 32))
        self.max_history_len = int(cfg.get("max_history_len", 64))
        self.l2_reg = float(cfg.get("l2_reg", 0.0) or 0.0)
        self.embedding_dropout_rate = float(cfg.get("embedding_dropout", 0.0) or 0.0)
        self.use_calibration = bool(cfg.get("use_calibration", False))
        self.calibration_log = bool(cfg.get("calibration_log", False))

        extra_target_dim = self.sparse_feature_dim if self.use_slot_target_attention else 0
        mlp_input_dim = self.sparse_feature_dim * self.num_sparse_fields + self.dense_dim + extra_target_dim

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
                name="seq_attention",
            )

        if self.use_slot_target_attention:
            self.slot_target_attention = SlotHistoryTargetAttention(
                dim=self.sparse_feature_dim,
                max_seq_len=self.max_history_len,
                hidden_dim=self.slot_target_attn_hidden_dim,
                dropout=float(cfg.get("attention_dropout", 0.1)),
                name="slot_target_attention",
            )

        self.embedding_dropout = (
            keras.layers.Dropout(self.embedding_dropout_rate, name="embedding_dropout")
            if self.embedding_dropout_rate > 0
            else None
        )

        self.ctr_mlp_layers = self._build_mlp(
            [mlp_input_dim] + self.ctr_layer_sizes + [1],
            use_bn=cfg.get("use_bn", False),
            dropout_rate=cfg.get("dropout_rate", 0.0),
            l2_reg=self.l2_reg,
        )
        self.cvr_mlp_layers = self._build_mlp(
            [mlp_input_dim] + self.cvr_layer_sizes + [1],
            use_bn=cfg.get("use_bn", False),
            dropout_rate=cfg.get("dropout_rate", 0.0),
            l2_reg=self.l2_reg,
        )

        if self.use_calibration:
            self.cvr_isotonic_calibration = IsotonicCalibration(
                name="cvr_isotonic_calibration",
                enable_log=self.calibration_log,
            )
            self.ctcvr_isotonic_calibration = IsotonicCalibration(
                name="ctcvr_isotonic_calibration",
                enable_log=self.calibration_log,
            )
        else:
            self.cvr_isotonic_calibration = None
            self.ctcvr_isotonic_calibration = None

    @staticmethod
    def _build_mlp(sizes, use_bn=False, dropout_rate=0.0, l2_reg=0.0):
        layers = []
        regularizer = keras.regularizers.l2(l2_reg) if l2_reg > 0 else None
        for i in range(len(sizes) - 1):
            layers.append(keras.layers.Dense(
                units=sizes[i + 1],
                kernel_initializer=keras.initializers.RandomNormal(
                    stddev=1.0 / math.sqrt(max(sizes[i], 1))
                ),
                kernel_regularizer=regularizer,
            ))
            if i < len(sizes) - 2:
                if use_bn:
                    layers.append(keras.layers.BatchNormalization())
                layers.append(keras.layers.ReLU())
                if dropout_rate > 0:
                    layers.append(keras.layers.Dropout(dropout_rate))
        return layers

    def _lookup_embedding(self, feature_tensor):
        ids = tf.cast(feature_tensor, tf.int32)
        hashed = ids % self.sparse_feature_number
        emb = self.embedding(hashed)
        mask = tf.cast(tf.not_equal(ids, 0), emb.dtype)
        return emb, mask

    def call(self, inputs, training=False, return_attention=False):
        sparse_seq_features = inputs.get("sparse_seq_features", [])
        sparse_scalar_features = inputs.get("sparse_scalar_features", [])

        sparse_vectors = []
        for sparse_feature in sparse_seq_features:
            emb, mask = self._lookup_embedding(sparse_feature)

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
            emb, mask = self._lookup_embedding(sparse_feature)
            emb = emb * tf.expand_dims(mask, axis=-1)
            seq_vec = tf.reduce_sum(emb, axis=1)
            sparse_vectors.append(seq_vec)

        # Backward compat: if no split keys, fall back to single list
        if not sparse_seq_features and not sparse_scalar_features:
            for sparse_feature in inputs.get("sparse_features", []):
                emb, mask = self._lookup_embedding(sparse_feature)
                if self.use_attention:
                    mask_expanded = tf.expand_dims(mask, axis=-1)
                    emb = emb * mask_expanded
                    attn_out = self.attention(emb, mask=mask, training=training)
                    seq_vec = tf.reduce_sum(attn_out, axis=1)
                else:
                    emb = emb * tf.expand_dims(mask, axis=-1)
                    seq_vec = tf.reduce_sum(emb, axis=1)
                sparse_vectors.append(seq_vec)

        # Target Attention over time-paired historical click slot sequence
        clk_slot_attn_weights = None
        clk_slot_mask = None
        if (
            self.use_slot_target_attention
            and "click_slot_seq" in inputs
            and "current_slot_id" in inputs
        ):
            seq_slot_emb, clk_slot_mask = self._lookup_embedding(inputs["click_slot_seq"])
            seq_ts_emb = None
            if "click_ts_seq" in inputs:
                seq_ts_emb, ts_mask = self._lookup_embedding(inputs["click_ts_seq"])
                seq_ts_emb = seq_ts_emb * tf.expand_dims(ts_mask, axis=-1)

            cur_slot_emb, cur_slot_mask = self._lookup_embedding(inputs["current_slot_id"])
            target_emb = tf.reduce_sum(cur_slot_emb * tf.expand_dims(cur_slot_mask, axis=-1), axis=1)

            attended_slot_vec, clk_slot_attn_weights = self.slot_target_attention(
                target_emb=target_emb,
                seq_slot_emb=seq_slot_emb,
                mask=clk_slot_mask,
                seq_ts_emb=seq_ts_emb,
                training=training,
            )
            sparse_vectors.append(attended_slot_vec)

        concat_inputs = []
        if sparse_vectors:
            concat_inputs.append(tf.concat(sparse_vectors, axis=1))
        if "dense_features" in inputs:
            concat_inputs.append(tf.cast(inputs["dense_features"], tf.float32))

        if not concat_inputs:
            raise ValueError("ESMMNetwork requires at least one sparse or dense feature")

        concat_emb = tf.concat(concat_inputs, axis=1)
        if self.embedding_dropout is not None:
            concat_emb = self.embedding_dropout(concat_emb, training=training)

        ctr_logits = concat_emb
        for layer in self.ctr_mlp_layers:
            ctr_logits = layer(ctr_logits, training=training)
        ctr_prop_one = tf.nn.sigmoid(ctr_logits)

        cvr_logits = concat_emb
        for layer in self.cvr_mlp_layers:
            cvr_logits = layer(cvr_logits, training=training)
        cvr_prop_one = tf.nn.sigmoid(cvr_logits)

        ctcvr_prop_one = ctr_prop_one * cvr_prop_one

        if self.cvr_isotonic_calibration is not None:
            cvr_prop_one = self.cvr_isotonic_calibration(cvr_prop_one, training=training)
        if self.ctcvr_isotonic_calibration is not None:
            ctcvr_prop_one = self.ctcvr_isotonic_calibration(ctcvr_prop_one, training=training)

        outputs = {
            "ctr_prob": ctr_prop_one,
            "cvr_prob": cvr_prop_one,
            "ctcvr_prob": ctcvr_prop_one,
        }
        if return_attention and clk_slot_attn_weights is not None:
            outputs["clk_slot_attn_weights"] = clk_slot_attn_weights
            outputs["clk_slot_mask"] = clk_slot_mask
        return outputs
