"""VAE + DDPM 训练逻辑 — 条件生成版本"""

import logging
import math
from typing import Dict, List, Optional

import numpy as np
import tensorflow as tf
from tqdm.auto import trange

from networks.layers.condition_layers import ConditionalEncoder
from networks.layers.ddpm_layers import CondDenoiserLight
from networks.layers.vae_layers import VAE

from .vocab import VocabBuilder


class GenerationTrainer:
    """封装 VAE 和 DDPM 的训练流程，支持条件生成和 classifier-free guidance"""

    def __init__(self, model: "GenerationModel"):
        self.model = model
        self._dow_all: Optional[np.ndarray] = None
        self._hour_all: Optional[np.ndarray] = None

    @staticmethod
    def emb_dim(card: int) -> int:
        if card <= 2:
            return 8
        return max(8, int(math.log2(card + 1) * 6))

    def fit_dataset(self, dataset: tf.data.Dataset, df_valid=None) -> None:
        model = self.model
        if model.use_mixed_precision:
            logging.info("Enabling mixed precision training (float16)")
            tf.keras.mixed_precision.set_global_policy("mixed_float16")

        # 流式构建 vocab
        vocab_cols = list(
            set(model.core_model_cols)
            | set(model.cat_cols_topk.keys())
            | set(model.text_cols_topk.keys())
        )
        counters = VocabBuilder.stream_vocabs(dataset, vocab_cols, "train dataset")

        for col in model.core_model_cols:
            if col in counters and len(counters[col]) > 0:
                if col in model.id_sampling:
                    topk = len(counters[col])
                    logging.info(
                        "[BUILD_VOCAB] %s: id_sampling column, keeping all %d "
                        "unique values (no topk truncation)", col, topk
                    )
                else:
                    topk = model.cat_cols_topk.get(col, 100000)
                model.vocab_builder.vocabs[col], model.vocab_builder.oov_idx[col], \
                    model.vocab_builder.vocab_items[col], model.vocab_builder.vocab_prob[col] = \
                    VocabBuilder.build_vocab_from_counter(counters[col], topk)
            else:
                logging.warning("[BUILD_VOCAB] core_model_cols column '%s' not found in dataset", col)

        for col, k in model.cat_cols_topk.items():
            if col not in model.vocab_builder.vocabs and col in counters and len(counters[col]) > 0:
                model.vocab_builder.vocabs[col], model.vocab_builder.oov_idx[col], \
                    model.vocab_builder.vocab_items[col], model.vocab_builder.vocab_prob[col] = \
                    VocabBuilder.build_vocab_from_counter(counters[col], k)

        for col, k in model.text_cols_topk.items():
            if col not in model.vocab_builder.vocabs and col in counters and len(counters[col]) > 0:
                model.vocab_builder.vocabs[col], model.vocab_builder.oov_idx[col], \
                    model.vocab_builder.vocab_items[col], model.vocab_builder.vocab_prob[col] = \
                    VocabBuilder.build_vocab_from_counter(counters[col], k)

        # 同步到 model 的属性
        model.vocabs = model.vocab_builder.vocabs
        model.oov_idx = model.vocab_builder.oov_idx
        model.vocab_items = model.vocab_builder.vocab_items
        model.vocab_prob = model.vocab_builder.vocab_prob
        model.cat_col_order = list(model.cat_cols_topk.keys())
        model.text_col_order = list(model.text_cols_topk.keys())

        logging.info(
            "[VOCAB_DEBUG] Vocab sizes: %s",
            {c: len(model.vocab_items.get(c, [])) for c in model.core_model_cols}
        )
        for c in model.id_sampling:
            items = model.vocab_items.get(c, [])
            probs = model.vocab_prob.get(c, None)
            if items:
                oov_prob = 0.0
                for i, x in enumerate(items):
                    if str(x).strip() == "1":
                        oov_prob = probs[i] if probs is not None else 0.0
                        break
                nonnull_count = sum(1 for x in items if str(x).strip() != "1" and str(x).strip() != "")
                logging.info("[VOCAB_DEBUG] %s vocab size=%d, top-3: %s, OOV('1')_prob=%.4f, valid_nonnull=%d",
                             c, len(items), items[:3], oov_prob, nonnull_count)
            else:
                logging.info("[VOCAB_DEBUG] %s vocab is EMPTY", c)

        # 流式编码训练数据
        y_tr, dow_all, hour_all = model.vocab_builder.encode_dataset(
            dataset, model.core_model_cols, model.id_sampling, "train dataset"
        )
        y_tr["dow"] = dow_all
        y_tr["hour"] = hour_all

        self._dow_all = dow_all
        self._hour_all = hour_all

        # 保存训练数据用于条件生成时的分布采样
        freq_sampled_cols = {
            k
            for k, v in model.id_sampling.items()
            if v == "frequency"
        }

        cond_col_order_init = [
            c
            for c in model.condition_cols
            if c in model.vocabs and c not in freq_sampled_cols
        ]
        if cond_col_order_init:
            cond_tr_data = {c: y_tr[c] for c in cond_col_order_init if c in y_tr}
            object.__setattr__(model, "_cond_tr_data", cond_tr_data)

        # 处理 valid 数据
        if df_valid is not None:
            df_valid = VocabBuilder.collect_dataset_to_df(df_valid, "valid dataset")
        y_va = model.vocab_builder.prepare_df_for_vae(df_valid, model.core_model_cols, model.id_sampling) \
            if df_valid is not None else {"dow": np.zeros(1, dtype=np.int32), "hour": np.zeros(1, dtype=np.int32)}
        logging.info("VAE dataset rows train=%d valid=%d", len(y_tr["dow"]), len(y_va["dow"]))

        # 构建模型 — 三类字段：freq_sampled / condition / gen
        cols_for_vae = [c for c in model.core_model_cols if c not in freq_sampled_cols]

        cond_set = set(model.condition_cols) & set(cols_for_vae)
        gen_cols = [c for c in cols_for_vae if c not in cond_set]
        cond_col_order = [c for c in model.condition_cols if c in cond_set]

        all_vae_cols = gen_cols + cond_col_order
        cat_sizes = {c: len(model.vocab_items[c]) + 1 for c in all_vae_cols if c in model.vocabs}
        cat_emb_dims = {c: self.emb_dim(cat_sizes[c]) for c in cat_sizes}

        # 构建条件编码配置
        condition_specs = {}
        condition_specs["dow"] = {"type": "cyclic", "period": 7}
        condition_specs["hour"] = {"type": "cyclic", "period": 24}
        for c in cond_col_order:
            if c in cat_sizes:
                condition_specs[c] = {"type": "categorical", "vocab_size": cat_sizes[c]}

        object.__setattr__(model, "_condition_specs", condition_specs)
        object.__setattr__(model, "_gen_cols", gen_cols)
        object.__setattr__(model, "_cond_col_order", cond_col_order)
        object.__setattr__(model, "_freq_sampled_cols", freq_sampled_cols)
        object.__setattr__(model, "_all_vae_cols", all_vae_cols)

        logging.info("[VAE_BUILD] gen_cols=%d, cond_cols=%d, freq_sampled=%d",
                     len(gen_cols), len(cond_col_order), len(freq_sampled_cols))
        logging.info("[VAE_BUILD] gen_cols: %s", gen_cols)
        logging.info("[VAE_BUILD] cond_cols: %s", cond_col_order)
        logging.info("[VAE_BUILD] condition_specs: %s", {k: v for k, v in condition_specs.items()})
        logging.info("[VAE_BUILD] embedding sizes: %s", {c: f"{cat_sizes[c]}x{cat_emb_dims[c]}" for c in cat_sizes})

        # 构建共享 ConditionalEncoder
        model.cond_encoder = ConditionalEncoder(
            condition_specs=condition_specs,
            cond_dim=model.cond_dim,
            out_dim=model.hidden,
        )
        model.vae = VAE(
            zdim=model.z_dim,
            cond_encoder=model.cond_encoder,
            cat_sizes=cat_sizes,
            cat_emb_dims=cat_emb_dims,
            cat_col_order=gen_cols,
            condition_col_order=cond_col_order,
            hidden=model.hidden,
        )

        self._train_vae(y_tr, y_va, cat_sizes, gen_cols, cond_col_order, all_vae_cols)

    def _train_vae(self, y_tr, y_va, cat_sizes, gen_cols, cond_col_order, all_vae_cols) -> None:
        model = self.model
        gen_cols_in_vocabs = [c for c in gen_cols if c in model.vocabs]

        # 构建逆频率 CE 权重：只为生成字段计算
        ce_weights = self._build_ce_weights(gen_cols_in_vocabs, cat_sizes)

        # 构建 tf.data
        vae_data_cols = list(set(all_vae_cols + ["dow", "hour"]))
        y_tr_arr = {c: np.array(y_tr[c], dtype=np.int32) for c in vae_data_cols if c in y_tr}
        y_tr_ds = tf.data.Dataset.from_tensor_slices(y_tr_arr)
        y_tr_ds = y_tr_ds.shuffle(
            buffer_size=min(500000, len(y_tr["dow"])),
            seed=model.seed, reshuffle_each_iteration=True
        )
        y_tr_ds = y_tr_ds.batch(model.vae_batch, drop_remainder=True)
        y_tr_ds = y_tr_ds.prefetch(tf.data.AUTOTUNE)

        # VAE 训练
        self._run_vae_training(y_tr, y_tr_ds, gen_cols_in_vocabs, all_vae_cols, ce_weights)

        # 编码训练数据到隐空间
        z_all = self._encode_to_latent(y_tr, all_vae_cols)
        dow_all = y_tr["dow"]
        hour_all = y_tr["hour"]

        # z 标准化
        z_all = self._normalize_z(z_all)

        # DDPM 训练
        n_z = int(z_all.shape[0])
        self._run_ddpm_training(z_all, y_tr, dow_all, hour_all, n_z, cat_sizes, gen_cols_in_vocabs, cond_col_order)

    def _build_ce_weights(self, gen_cols_in_vocabs: List[str],
                          cat_sizes: Dict[str, int]) -> Dict[str, Optional[tf.Tensor]]:
        """构建逆频率 CE 权重：只为生成字段计算"""
        model = self.model
        ce_weights: Dict[str, Optional[tf.Tensor]] = {}
        for c in gen_cols_in_vocabs:
            probs = model.vocab_prob.get(c, None)
            if probs is not None and len(probs) > 0:
                w = 1.0 / (probs + 1e-6)
                w = np.clip(w, 1.0, w.max())
                w = w / w.mean()
                if len(w) < cat_sizes[c]:
                    w = np.concatenate([w, np.ones(cat_sizes[c] - len(w))])
                ce_weights[c] = tf.constant(w, dtype=tf.float32)
            else:
                ce_weights[c] = None
        logging.info("[VAE_TRAIN] Built inverse-frequency CE weights for %d gen columns", len(ce_weights))
        return ce_weights

    def _run_vae_training(self, y_tr: Dict[str, np.ndarray], y_tr_ds: tf.data.Dataset,
                          gen_cols_in_vocabs: List[str], all_vae_cols: List[str],
                          ce_weights: Dict[str, Optional[tf.Tensor]]) -> None:
        """VAE 训练循环（含 early stopping 和 condition dropout）"""
        model = self.model
        opt_vae = tf.keras.optimizers.Adam(learning_rate=model.vae_lr)
        epochs = model.vae_epochs
        steps_per_epoch = len(y_tr["dow"]) // model.vae_batch

        @tf.function(experimental_relax_shapes=True)
        def train_step(batch_dict, condition_inputs, condition_mask, beta_val):
            with tf.GradientTape() as tape:
                logits, mu, lv = model.vae(
                    {c: batch_dict[c] for c in all_vae_cols if c in batch_dict},
                    condition_inputs, condition_mask, training=True
                )
                ce_total = tf.constant(0.0, dtype=tf.float32)
                for c in gen_cols_in_vocabs:
                    if c in logits:
                        ce = tf.keras.losses.sparse_categorical_crossentropy(batch_dict[c], logits[c], from_logits=True)
                        if ce_weights.get(c) is not None:
                            sample_weights = tf.gather(ce_weights[c], batch_dict[c])
                            ce_total = ce_total + tf.reduce_mean(tf.cast(ce, tf.float32) * sample_weights)
                        else:
                            ce_total = ce_total + tf.reduce_mean(tf.cast(ce, tf.float32))
                kld = -0.5 * tf.reduce_mean(1.0 + lv - tf.square(mu) - tf.exp(lv))
                kld = tf.cast(kld, tf.float32)
                loss = ce_total + tf.cast(beta_val, tf.float32) * kld
            grads = tape.gradient(loss, model.vae.trainable_variables)
            grads, _ = tf.clip_by_global_norm(grads, 5.0)
            opt_vae.apply_gradients(zip(grads, model.vae.trainable_variables))
            return loss

        @tf.function(experimental_relax_shapes=True)
        def compute_ce_per_col(batch_dict, condition_inputs, condition_mask):
            logits, _, _ = model.vae(
                {c: batch_dict[c] for c in all_vae_cols if c in batch_dict},
                condition_inputs, condition_mask, training=False
            )
            ce_per_col = {}
            for c in gen_cols_in_vocabs:
                if c in logits:
                    ce = tf.keras.losses.sparse_categorical_crossentropy(batch_dict[c], logits[c], from_logits=True)
                    ce_per_col[c] = tf.reduce_mean(tf.cast(ce, tf.float32))
            return ce_per_col

        best_loss = float("inf")
        patience_counter = 0

        for ep in trange(epochs, desc="[MLP VAE]"):
            beta = model.kl_beta_start + (model.kl_beta_end - model.kl_beta_start) * ep / max(1, epochs - 1)
            epoch_loss = 0.0
            for step, batch in enumerate(y_tr_ds):
                if step >= steps_per_epoch:
                    break
                # 构建 condition_inputs 和 condition_mask
                cond_inputs = {ck: batch[ck] for ck in model.condition_spec_keys() if ck in batch}
                drop_cond = tf.cast(tf.random.uniform(()) < model.condition_drop_rate, tf.float32)
                cond_mask = {ck: tf.fill(tf.shape(cond_inputs[ck]), 1.0 - drop_cond) for ck in cond_inputs}
                loss = train_step({k: v for k, v in batch.items()}, cond_inputs, cond_mask, beta)
                epoch_loss += loss

            avg_loss = epoch_loss / steps_per_epoch

            if avg_loss < best_loss - model.early_stop_min_delta:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= model.early_stop_patience:
                logging.info("VAE Early stopping at epoch %d/%d, best_loss=%.4f", ep + 1, epochs, best_loss)
                break

            if (ep + 1) % 10 == 0 or ep == 0:
                first_batch = next(iter(y_tr_ds))
                cond_inputs_eval = {ck: first_batch[ck] for ck in model.condition_spec_keys() if ck in first_batch}
                cond_mask_eval = model.build_ones_mask(cond_inputs_eval)
                ce_cols = compute_ce_per_col(
                    {k: v for k, v in first_batch.items()},
                    cond_inputs_eval, cond_mask_eval
                )
                ce_str = " | ".join([f"{c}: {float(v):.4f}" for c, v in ce_cols.items()])
                logging.info(f"VAE Epoch {ep + 1}/{epochs}, avg_loss: {avg_loss:.4f} | CE per col: {ce_str}")

            logging.info("VAE Epoch %d/%d, avg_loss: %.4f", ep + 1, epochs, avg_loss)

    def _encode_to_latent(self, y_tr: Dict[str, np.ndarray], all_vae_cols: List[str]) -> np.ndarray:
        """将训练数据编码到 VAE 隐空间（分批处理避免内存爆炸）"""
        model = self.model
        logging.info("Encoding training data to latent space...")
        n_total = len(y_tr["dow"])
        batch_size = 4096
        z_chunks = []
        core_cols_for_encode = [c for c in all_vae_cols if c in model.vocabs]

        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            cond_inputs_enc = model.build_condition_inputs(
                np.arange(start, end), y_tr, y_tr["dow"], y_tr["hour"]
            )
            batch_data = {c: tf.constant(y_tr[c][start:end], dtype=tf.int32) for c in core_cols_for_encode}
            mu, _ = model.vae.encode(batch_data, cond_inputs_enc, training=False)
            z_chunks.append(mu.numpy())
            if (start // batch_size + 1) % 100 == 0:
                n_chunks = (n_total + batch_size - 1) // batch_size
                logging.info("Encoding progress: %d/%d chunks", start // batch_size + 1, n_chunks)

        import gc
        gc.collect()
        z_all = np.concatenate(z_chunks, axis=0)
        del z_chunks
        gc.collect()
        logging.info("Encoding complete: z_all shape = %s", z_all.shape)
        return z_all

    def _normalize_z(self, z_all: np.ndarray) -> np.ndarray:
        """z 标准化：DDPM 在标准化空间训练，生成后反归一化"""
        z_mean = np.mean(z_all, axis=0)
        z_std = np.std(z_all, axis=0) + 1e-8
        z_all = (z_all - z_mean) / z_std
        object.__setattr__(self.model, "_z_mean", z_mean)
        object.__setattr__(self.model, "_z_std", z_std)
        logging.info("[Z_NORM] z_mean avg=%.4f, z_std avg=%.4f | after norm: mean=%.6f, std=%.6f",
                     float(np.mean(np.abs(z_mean))), float(np.mean(z_std)),
                     float(np.mean(z_all)), float(np.std(z_all)))
        return z_all

    def _run_ddpm_training(self, z_all: np.ndarray, y_tr: Dict[str, np.ndarray],
                           dow_np: np.ndarray, hour_np: np.ndarray, n_z: int,
                           cat_sizes: Dict[str, int], gen_cols_in_vocabs: List[str],
                           cond_col_order: List[str]) -> None:
        """DDPM 训练 + 诊断 + logit bias 校准"""
        model = self.model
        model.den = CondDenoiserLight(
            zdim=model.z_dim, cond_encoder=model.cond_encoder,
            tdim=model.tdim, hidden=model.hidden
        )
        opt_den = tf.keras.optimizers.Adam(learning_rate=model.denoiser_lr)
        betas, alphas, abar = model.schedule_tf(model.timesteps)
        model.betas, model.alphas, model.abar = betas, alphas, abar
        z_all_np = z_all
        n_z = int(z_all_np.shape[0])
        ddpm_batch_size = 1024

        @tf.function
        def ddpm_train_step(zt, t, condition_inputs, condition_mask, eps_target):
            with tf.GradientTape() as tape:
                pred = model.den(zt, t, condition_inputs, condition_mask, training=True)
                loss = tf.reduce_mean(tf.square(pred - eps_target))
            grads = tape.gradient(loss, model.den.trainable_variables)
            opt_den.apply_gradients(zip(grads, model.den.trainable_variables))
            return loss

        ddpm_best_loss = float("inf")
        ddpm_patience_counter = 0

        for step in trange(model.ddpm_steps, desc="[MLP DDPM]"):
            bs = min(ddpm_batch_size, n_z)
            sel = np.random.randint(0, n_z, size=(bs,))
            z0 = tf.constant(z_all_np[sel], dtype=tf.float32)
            cond_inputs_ddpm = model.build_condition_inputs(sel, y_tr, dow_np, hour_np)
            drop_cond = tf.cast(tf.random.uniform(()) < model.condition_drop_rate, tf.float32)
            cond_mask_ddpm = {ck: tf.fill(tf.shape(cond_inputs_ddpm[ck]), 1.0 - drop_cond) for ck in cond_inputs_ddpm}
            t = tf.random.uniform((bs,), minval=0, maxval=model.timesteps, dtype=tf.int32)
            a_bar = tf.expand_dims(tf.gather(abar, t), axis=-1)
            eps = tf.random.normal(tf.shape(z0), dtype=tf.float32)
            zt = tf.sqrt(a_bar) * z0 + tf.sqrt(1.0 - a_bar) * eps

            loss = ddpm_train_step(zt, t, cond_inputs_ddpm, cond_mask_ddpm, eps)

            if (step + 1) % 500 == 0:
                loss_val = float(loss)
                z_check_n = min(2000, n_z)
                z_check = tf.random.normal((z_check_n, model.z_dim), dtype=tf.float32)
                cond_inputs_check = model.build_condition_inputs(np.arange(z_check_n), y_tr, dow_np, hour_np)
                cond_mask_check = model.build_ones_mask(cond_inputs_check)
                z_check = model.ddpm_reverse_sample(z_check, cond_inputs_check, cond_mask_check)
                z_check_np = z_check.numpy()
                logging.info("DDPM step %d  loss=%.6f | z_gen: mean=%.4f, std=%.4f (target std≈1.0)",
                             step + 1, loss_val, float(np.mean(z_check_np)), float(np.std(z_check_np)))
                if loss_val < ddpm_best_loss - model.ddpm_early_stop_min_delta:
                    ddpm_best_loss = loss_val
                    ddpm_patience_counter = 0
                else:
                    ddpm_patience_counter += 1
                if ddpm_patience_counter >= model.ddpm_early_stop_patience:
                    logging.info(
                        "DDPM Early stopping at step %d/%d, best_loss=%.6f",
                        step + 1, model.ddpm_steps, ddpm_best_loss
                    )
                    break

        model.build_onnx_export_model()
        core_cols_for_encode = [c for c in getattr(model, '_all_vae_cols', []) if c in model.vocabs]
        self._run_reconstruction_diagnostics(y_tr, n_z, core_cols_for_encode, gen_cols_in_vocabs)
        self._run_z_diagnostics(z_all, y_tr, dow_np, hour_np, n_z)
        self._compute_logit_bias(z_all, y_tr, dow_np, hour_np, n_z, cat_sizes, gen_cols_in_vocabs, cond_col_order)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def _run_reconstruction_diagnostics(
        self, y_tr: Dict[str, np.ndarray], n_z: int,
        core_cols_for_encode: List[str], gen_cols_in_vocabs: List[str],
    ) -> None:
        """Encode real data -> decode -> compare distributions."""
        model = self.model
        from collections import Counter
        logging.info("[VAE_RECON_DIAG] Evaluating VAE reconstruction quality...")
        recon_sample_size = min(10000, n_z)
        sel = np.random.choice(n_z, size=recon_sample_size, replace=False)
        recon_batch = {c: tf.constant(y_tr[c][sel], dtype=tf.int32) for c in core_cols_for_encode}
        cond_inputs_recon = model.build_condition_inputs(sel, y_tr, y_tr["dow"], y_tr["hour"])
        mu_recon, _ = model.vae.encode(recon_batch, cond_inputs_recon, training=False)
        logits_recon = model.vae.decode(mu_recon, cond_inputs_recon, training=False)
        for c in gen_cols_in_vocabs:
            if c in logits_recon:
                pred_idx = tf.argmax(logits_recon[c], axis=-1).numpy()
                real_idx = recon_batch[c].numpy()
                real_counts = Counter(real_idx.tolist())
                pred_counts = Counter(pred_idx.tolist())
                total = len(real_idx)
                real_top = sorted(real_counts.items(), key=lambda x: x[1], reverse=True)[:5]
                pred_top = sorted(pred_counts.items(), key=lambda x: x[1], reverse=True)[:5]
                real_dist = {k: f"{v/total:.3f}" for k, v in real_top}
                pred_dist = {k: f"{v/total:.3f}" for k, v in pred_top}
                acc = np.mean(pred_idx == real_idx)
                logging.info("[VAE_RECON_DIAG] %s: acc=%.3f, real_top=%s, recon_top=%s", c, acc, real_dist, pred_dist)

    def _run_z_diagnostics(
        self, z_all: np.ndarray, y_tr: Dict[str, np.ndarray],
        dow_np: np.ndarray, hour_np: np.ndarray, n_z: int,
    ) -> None:
        """Compare DDPM-sampled z vs real z distributions."""
        model = self.model
        from collections import Counter as _Counter
        logging.info("[Z_DIAG] Real z (normalized): mean=%.6f, std=%.6f",
                     float(np.mean(z_all)), float(np.std(z_all)))
        z_diag_n = min(5000, n_z)
        z_diag = tf.random.normal((z_diag_n, model.z_dim), dtype=tf.float32)

        combo_cnt = _Counter(zip(dow_np.tolist(), hour_np.tolist()))
        most_common_dow, most_common_hour = combo_cnt.most_common(1)[0][0]

        cond_inputs_diag = model.build_condition_inputs(np.arange(z_diag_n), y_tr, dow_np, hour_np)
        cond_inputs_diag["dow"] = tf.fill((z_diag_n,), most_common_dow)
        cond_inputs_diag["hour"] = tf.fill((z_diag_n,), most_common_hour)
        cond_col_order = getattr(model, '_cond_col_order', [])
        for ck in cond_col_order:
            if ck in y_tr:
                val_cnt = _Counter(y_tr[ck].tolist())
                most_common_val = val_cnt.most_common(1)[0][0]
                cond_inputs_diag[ck] = tf.fill((z_diag_n,), most_common_val)

        cond_mask_diag = model.build_ones_mask(cond_inputs_diag)
        z_diag = model.ddpm_reverse_sample(z_diag, cond_inputs_diag, cond_mask_diag)

        z_diag_np = z_diag.numpy()
        logging.info("[Z_DIAG] DDPM sampled z (normalized): mean=%.6f, std=%.6f",
                     float(np.mean(z_diag_np)), float(np.std(z_diag_np)))
        z_diag_per_dim_mean = np.mean(z_diag_np, axis=0)
        z_diag_per_dim_std = np.std(z_diag_np, axis=0)
        z_real_per_dim_mean = np.mean(z_all, axis=0)
        z_real_per_dim_std = np.std(z_all, axis=0)
        mean_diff = np.mean(np.abs(z_diag_per_dim_mean - z_real_per_dim_mean))
        std_diff = np.mean(np.abs(z_diag_per_dim_std - z_real_per_dim_std))
        logging.info("[Z_DIAG] Per-dim mean_abs_diff=%.6f, std_abs_diff=%.6f", float(mean_diff), float(std_diff))

    def _compute_logit_bias(
        self, z_all: np.ndarray, y_tr: Dict[str, np.ndarray],
        dow_np: np.ndarray, hour_np: np.ndarray, n_z: int,
        cat_sizes: Dict[str, int], gen_cols_in_vocabs: List[str],
        cond_col_order: List[str],
    ) -> None:
        """Compute per-column logit bias to calibrate generation distribution."""
        model = self.model
        logging.info("[LOGIT_BIAS] Computing post-hoc logit bias calibration...")
        bias_sample_n = min(100000, n_z)
        bias_sel = np.random.choice(n_z, size=bias_sample_n, replace=False)

        z_bias = tf.random.normal((bias_sample_n, model.z_dim), dtype=tf.float32)
        cond_inputs_bias = model.build_condition_inputs(bias_sel, y_tr, dow_np, hour_np)
        cond_mask_bias = model.build_ones_mask(cond_inputs_bias)
        z_bias = model.ddpm_reverse_sample(z_bias, cond_inputs_bias, cond_mask_bias)

        if hasattr(model, '_z_mean') and hasattr(model, '_z_std'):
            z_bias = z_bias * tf.constant(model.z_std, dtype=tf.float32) + tf.constant(
                model.z_mean, dtype=tf.float32
            )

        logit_bias = {}
        bias_batch_size = 4096
        gen_col_counts = {
            c: np.zeros(cat_sizes.get(c, 0), dtype=np.float64)
            for c in gen_cols_in_vocabs
            if c in cat_sizes
        }
        for b_start in range(0, bias_sample_n, bias_batch_size):
            b_end = min(b_start + bias_batch_size, bias_sample_n)
            z_b = z_bias[b_start:b_end]
            b_size = b_end - b_start
            cond_inputs_b = model.build_condition_inputs(bias_sel[b_start:b_end], y_tr, dow_np, hour_np)
            logits_b = model.vae.decode(z_b, cond_inputs_b, training=False, skip_cols=set(cond_col_order))
            for c in gen_cols_in_vocabs:
                if c in logits_b and c in cat_sizes:
                    cat_sz = logits_b[c].shape[-1]
                    temp = 0.2 + 0.4 * math.log10(max(cat_sz, 2))
                    p = tf.nn.softmax(logits_b[c] / temp, axis=-1).numpy()
                    if cat_sz <= gen_col_counts[c].shape[0]:
                        gen_col_counts[c][:cat_sz] += np.sum(p[:, :cat_sz], axis=0)

        eps_bias_val = 1e-6
        for c in gen_cols_in_vocabs:
            if c not in cat_sizes:
                continue
            cat_sz = cat_sizes[c]
            real_counts = np.bincount(y_tr[c][:n_z], minlength=cat_sz).astype(np.float64)[:cat_sz]
            real_prob = real_counts / (real_counts.sum() + 1e-12)
            gen_counts = gen_col_counts[c][:cat_sz]
            gen_prob = gen_counts / (gen_counts.sum() + 1e-12)
            bias = np.log(real_prob + eps_bias_val) - np.log(gen_prob + eps_bias_val)
            bias = np.clip(bias, -3.0, 3.0)
            logit_bias[c] = bias
            top_bias_vals = np.argsort(np.abs(bias))[-5:][::-1]
            bias_info = {
                int(idx): f"b={bias[idx]:.3f}(r={real_prob[idx]:.4f},g={gen_prob[idx]:.4f})"
                for idx in top_bias_vals
            }
            from .validation import DistributionValidator
            js = DistributionValidator.js_div(
                {str(i): float(real_prob[i]) for i in range(min(cat_sz, 300))},
                {str(i): float(gen_prob[i]) for i in range(min(cat_sz, 300))}
            )
            logging.info("[LOGIT_BIAS] %s: JS=%.4f, max_abs_bias=%.3f, top_bias=%s",
                         c, js, float(np.max(np.abs(bias))), bias_info)

        object.__setattr__(model, "_logit_bias", logit_bias)
