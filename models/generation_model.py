import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from networks.layers.condition_layers import ConditionalEncoder, FilmConditioner, TimeEmbed
from networks.layers.vae_layers import VAE
from networks.layers.ddpm_layers import CondDenoiserLight

from .generation.vocab import VocabBuilder
from .generation.training import GenerationTrainer
from .generation.sampling import GenerationSampler
from .generation.validation import DistributionValidator


class GenerationModel(tf.keras.Model):
    """
    Tabular VAE + 条件 DDPM (FiLM 条件版本)
    基于 TensorFlow/Keras，支持 SavedModel 与 ONNX 导出

    支持条件生成和 classifier-free guidance：
    - condition_cols: 指定哪些列作为条件（如 scenario, device_type）
    - condition_drop_rate: 训练时随机丢弃条件的概率
    - guidance_scale: 生成时 classifier-free guidance 强度

    业务逻辑拆分到子模块：
    - VocabBuilder: 词表构建与数据编码
    - GenerationTrainer: VAE + DDPM 训练
    - GenerationSampler: 生成/采样
    - DistributionValidator: 分布验证
    """

    def __init__(
        self,
        core_model_cols: List[str] = None,
        z_dim: int = 48,
        hidden: int = 256,
        vae_epochs: int = 40,
        vae_batch: int = 512,
        vae_lr: float = 2e-3,
        kl_beta_start: float = 1e-3,
        kl_beta_end: float = 5e-3,
        timesteps: int = 100,
        ddpm_steps: int = 1800,
        denoiser_lr: float = 2e-3,
        seed: int = 42,
        cond_dim: int = 32,
        tdim: int = 64,
        use_mixed_precision: bool = False,
        schema: List[str] = None,
        cat_cols_topk: Dict[str, int] = None,
        id_sampling: Dict[str, str] = None,
        early_stop_patience: int = 7,
        early_stop_min_delta: float = 1e-4,
        ddpm_early_stop_patience: int = 100,
        ddpm_early_stop_min_delta: float = 1e-5,
        sample_temperature: float = 1.5,
        condition_cols: List[str] = None,
        condition_drop_rate: float = 0.1,
        guidance_scale: float = 1.0,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)

        self.core_model_cols = core_model_cols or ["slot_id", "adid", "scenario"]

        self.z_dim = z_dim
        self.hidden = hidden
        self.vae_epochs = vae_epochs
        self.vae_batch = vae_batch
        self.vae_lr = vae_lr
        self.kl_beta_start = kl_beta_start
        self.kl_beta_end = kl_beta_end
        self.timesteps = timesteps
        self.ddpm_steps = ddpm_steps
        self.denoiser_lr = denoiser_lr
        self.seed = seed
        self.cond_dim = cond_dim
        self.tdim = tdim
        self.use_mixed_precision = use_mixed_precision

        self.schema = schema or []
        self.cat_cols_topk = cat_cols_topk or {}
        self.id_sampling = id_sampling or {}
        self.early_stop_patience = early_stop_patience
        self.early_stop_min_delta = early_stop_min_delta
        self.ddpm_early_stop_patience = ddpm_early_stop_patience
        self.ddpm_early_stop_min_delta = ddpm_early_stop_min_delta
        self.sample_temperature = sample_temperature
        self.condition_cols = condition_cols or []
        self.condition_drop_rate = condition_drop_rate
        self.guidance_scale = guidance_scale
        self.num_cols = {}
        self.text_cols_topk = {}

        np.random.seed(self.seed)
        tf.random.set_seed(self.seed)

        # 子模块
        self.vocab_builder = VocabBuilder()
        self._trainer = GenerationTrainer(self)
        self._sampler = GenerationSampler(self)
        self._validator = DistributionValidator()

        # 网络组件（由训练过程构建）
        self.vae: Optional[VAE] = None
        self.cond_encoder: Optional[ConditionalEncoder] = None
        self.film_cond: Optional[FilmConditioner] = None  # deprecated, kept for old model loading
        self.den: Optional[CondDenoiserLight] = None
        self.onnx_export_model: Optional[tf.keras.Model] = None

        self.betas: Optional[tf.Tensor] = None
        self.alphas: Optional[tf.Tensor] = None
        self.abar: Optional[tf.Tensor] = None

        self.cat_col_order = list(self.cat_cols_topk.keys())
        self.text_col_order = list(self.text_cols_topk.keys())

    # --- 委托到 VocabBuilder 的属性 ---
    @property
    def vocabs(self):
        return self.vocab_builder.vocabs

    @vocabs.setter
    def vocabs(self, value):
        self.vocab_builder.vocabs = value

    @property
    def oov_idx(self):
        return self.vocab_builder.oov_idx

    @oov_idx.setter
    def oov_idx(self, value):
        self.vocab_builder.oov_idx = value

    @property
    def vocab_items(self):
        return self.vocab_builder.vocab_items

    @vocab_items.setter
    def vocab_items(self, value):
        self.vocab_builder.vocab_items = value

    @property
    def vocab_prob(self):
        return self.vocab_builder.vocab_prob

    @vocab_prob.setter
    def vocab_prob(self, value):
        self.vocab_builder.vocab_prob = value

    @property
    def z_mean(self):
        return getattr(self, "_z_mean", np.zeros(self.z_dim))

    @property
    def z_std(self):
        return getattr(self, "_z_std", np.ones(self.z_dim))

    # ------------------------------------------------------------------
    # Condition-input helpers
    # ------------------------------------------------------------------

    def condition_spec_keys(self) -> List[str]:
        """Ordered list of condition-spec keys (dow, hour, then categorical)."""
        return list(getattr(self, "_condition_specs", {}).keys())

    def build_condition_inputs(
        self,
        indices: np.ndarray,
        y_tr: Dict[str, np.ndarray],
        dow_all: np.ndarray,
        hour_all: np.ndarray,
    ) -> Dict[str, tf.Tensor]:
        """Build a ``condition_inputs`` dict for the rows at *indices*."""
        cond_inputs: Dict[str, tf.Tensor] = {}
        for ck in self.condition_spec_keys():
            if ck == "dow":
                cond_inputs[ck] = tf.constant(dow_all[indices], dtype=tf.int32)
            elif ck == "hour":
                cond_inputs[ck] = tf.constant(hour_all[indices], dtype=tf.int32)
            elif ck in y_tr:
                cond_inputs[ck] = tf.constant(y_tr[ck][indices], dtype=tf.int32)
        return cond_inputs

    @staticmethod
    def build_ones_mask(cond_inputs: Dict[str, tf.Tensor]) -> Dict[str, tf.Tensor]:
        """All-ones condition mask (used during evaluation / generation)."""
        return {ck: tf.ones_like(cv) for ck, cv in cond_inputs.items()}

    # ------------------------------------------------------------------
    # DDPM reverse-diffusion sampler
    # ------------------------------------------------------------------

    def ddpm_reverse_sample(
        self,
        z_init: tf.Tensor,
        cond_inputs: Dict[str, tf.Tensor],
        cond_mask: Dict[str, tf.Tensor],
        guidance_scale: float = 1.0,
    ) -> tf.Tensor:
        """Run the full DDPM reverse diffusion starting from *z_init*."""
        z = tf.identity(z_init)
        n = int(z.shape[0])

        if guidance_scale > 1.0:
            cond_mask_null = {ck: tf.zeros_like(cv) for ck, cv in cond_inputs.items()}

        for t in range(self.timesteps - 1, -1, -1):
            tt = tf.fill((n,), tf.cast(t, tf.int32))

            if guidance_scale > 1.0:
                eps_cond = self.den(z, tt, cond_inputs, cond_mask, training=False)
                eps_uncond = self.den(z, tt, cond_inputs, cond_mask_null, training=False)
                eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps = self.den(z, tt, cond_inputs, cond_mask, training=False)

            a = self.alphas[t]
            abar_t = self.abar[t]
            b = self.betas[t]
            z = (z - b / tf.sqrt(1.0 - abar_t) * eps) / tf.sqrt(a)
            if t > 0:
                z = z + tf.sqrt(b) * tf.random.normal(tf.shape(z), dtype=tf.float32)

        return z

    # ------------------------------------------------------------------
    # Misc helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _emb_dim(card: int) -> int:
        if card <= 2:
            return 8
        return max(8, int(math.log2(card + 1) * 6))

    @staticmethod
    def schedule_tf(timesteps: int) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        betas = tf.linspace(1e-4, 2e-2, timesteps)
        alphas = 1.0 - betas
        abar = tf.math.cumprod(alphas)
        return betas, alphas, abar

    def call(self, inputs: tf.Tensor, training: Optional[bool] = None) -> tf.Tensor:
        del inputs, training
        raise NotImplementedError("Use generate() for sampling")

    # ------------------------------------------------------------------
    # 保存/加载
    # ------------------------------------------------------------------

    @staticmethod
    def _artifact_paths(filepath: Path) -> Tuple[Path, Path]:
        p = Path(filepath)
        stem = p.stem
        parent = p.parent
        if stem == "modelfile":
            ckpt_dir = parent / "modelfile"
        else:
            ckpt_dir = parent / f"{stem}_tf_ckpt"
        meta = parent / f"{stem}_tf.meta.json"
        return ckpt_dir, meta

    def save(self, filepath: str, overwrite: bool = True, include_optimizer: bool = False, **kwargs: Any) -> None:
        """保存模型：SavedModel + Meta"""
        del overwrite, include_optimizer
        if self.vae is None or self.den is None or self.cond_encoder is None:
            raise RuntimeError("Model is not trained; call fit() before save()")

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.export_saved_model(str(path))
        _, mpath = self._artifact_paths(path)

        def _json_default(obj: Any):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj) if isinstance(obj, np.floating) else int(obj)
            raise TypeError(f"Not JSON serializable: {type(obj)}")

        meta = {
            **self.vocab_builder.to_meta_dict(),
            "schema": [str(x) for x in self.schema],
            "num_cols": {str(k): dict(v) if isinstance(v, dict) else v for k, v in self.num_cols.items()},
            "cat_cols_topk": {k: int(v) for k, v in self.cat_cols_topk.items()},
            "text_cols_topk": {k: int(v) for k, v in self.text_cols_topk.items()},
            "core_model_cols": self.core_model_cols,
            "sample_temperature": self.sample_temperature,
            "z_mean": np.asarray(getattr(self, "_z_mean", np.zeros(self.z_dim))).tolist(),
            "z_std": np.asarray(getattr(self, "_z_std", np.ones(self.z_dim))).tolist(),
            "logit_bias": {c: np.asarray(v).tolist() for c, v in getattr(self, "_logit_bias", {}).items()},
            "condition_cols": self.condition_cols,
            "condition_specs": getattr(self, "_condition_specs", {}),
            "condition_drop_rate": self.condition_drop_rate,
            "guidance_scale": self.guidance_scale,
        }
        logging.info("Saved %d vocab entries", len(self.vocabs))
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, default=_json_default)
        logging.info("Saved generation model meta to %s", mpath)

    def export_saved_model(self, export_dir: str) -> None:
        """导出 SavedModel（降噪器模型）"""
        if self.den is None or self.cond_encoder is None:
            raise RuntimeError("Model is not trained; call fit() before export_saved_model()")

        target = Path(export_dir)
        target.mkdir(parents=True, exist_ok=True)

        cond_col_order = getattr(self, '_cond_col_order', [])

        z_input = tf.keras.Input(shape=(self.z_dim,), dtype=tf.float32, name="z")
        t_input = tf.keras.Input(shape=(1,), dtype=tf.int32, name="t")
        dow_input = tf.keras.Input(shape=(1,), dtype=tf.int32, name="dow")
        hour_input = tf.keras.Input(shape=(1,), dtype=tf.int32, name="hour")

        z_flat = tf.keras.layers.Flatten()(z_input)
        t_flat = tf.keras.layers.Flatten()(t_input)
        dow_flat = tf.keras.layers.Flatten()(dow_input)
        hour_flat = tf.keras.layers.Flatten()(hour_input)

        cond_inputs_export = {"dow": dow_flat, "hour": hour_flat}
        cond_inputs_raw = {"dow": dow_input, "hour": hour_input}
        for ck in cond_col_order:
            ck_input = tf.keras.Input(shape=(1,), dtype=tf.int32, name=f"cond_{ck}")
            ck_flat = tf.keras.layers.Flatten()(ck_input)
            cond_inputs_export[ck] = ck_flat
            cond_inputs_raw[ck] = ck_input

        output = self.den(z_flat, t_flat, cond_inputs_export, training=False)
        output = tf.expand_dims(output, axis=-1)

        all_inputs = [z_input, t_input, dow_input, hour_input] + [cond_inputs_raw[ck] for ck in cond_col_order]
        export_model = tf.keras.Model(
            inputs=all_inputs,
            outputs=output,
            name="generation_denoiser_export"
        )
        export_model.save(str(target), include_optimizer=False, overwrite=True)
        logging.info("Saved pb model to %s", target)

    def load_weights(self, filepath: str, **kwargs: Any) -> None:
        """加载模型权重"""
        del kwargs
        ckpt_dir, mpath = self._artifact_paths(Path(filepath))
        latest = tf.train.latest_checkpoint(str(ckpt_dir))
        if not latest:
            raise ValueError(f"No TensorFlow checkpoint found under {ckpt_dir}")
        if self.vae is None or self.den is None or self.cond_encoder is None:
            raise RuntimeError("load_weights requires networks built (run fit() first)")
        ckpt = tf.train.Checkpoint(vae=self.vae, den=self.den, cond_encoder=self.cond_encoder)
        ckpt.restore(latest).expect_partial()
        if mpath.exists():
            with open(mpath, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self._restore_meta(meta)

    def _restore_meta(self, meta: Dict[str, Any]) -> None:
        self.vocab_builder.restore_from_meta(meta)
        self.vocabs = self.vocab_builder.vocabs
        self.oov_idx = self.vocab_builder.oov_idx
        self.vocab_items = self.vocab_builder.vocab_items
        self.vocab_prob = self.vocab_builder.vocab_prob
        self.cat_col_order = list(self.cat_cols_topk.keys())
        self.text_col_order = list(self.text_cols_topk.keys())

        self.core_model_cols = meta.get("core_model_cols", self.core_model_cols)
        self.sample_temperature = meta.get("sample_temperature", self.sample_temperature)
        self.condition_cols = meta.get("condition_cols", self.condition_cols)
        self.condition_drop_rate = meta.get("condition_drop_rate", self.condition_drop_rate)
        self.guidance_scale = meta.get("guidance_scale", self.guidance_scale)

        # 恢复条件编码配置
        condition_specs = meta.get("condition_specs", {})
        if condition_specs:
            object.__setattr__(self, "_condition_specs", condition_specs)

        # 恢复条件/生成字段分类
        condition_cols_restored = meta.get("condition_cols", [])
        if condition_cols_restored:
            freq_sampled_cols = {k for k, v in self.id_sampling.items() if v == "frequency"}
            cols_for_vae = [c for c in self.core_model_cols if c not in freq_sampled_cols]
            cond_set = set(condition_cols_restored) & set(cols_for_vae)
            gen_cols = [c for c in cols_for_vae if c not in cond_set]
            cond_col_order = [c for c in condition_cols_restored if c in cond_set]
            object.__setattr__(self, "_gen_cols", gen_cols)
            object.__setattr__(self, "_cond_col_order", cond_col_order)
            object.__setattr__(self, "_all_vae_cols", gen_cols + cond_col_order)
            object.__setattr__(self, "_freq_sampled_cols", freq_sampled_cols)

        # 恢复 z 标准化参数
        z_mean_list = meta.get("z_mean", None)
        z_std_list = meta.get("z_std", None)
        if z_mean_list is not None:
            object.__setattr__(self, "_z_mean", np.asarray(z_mean_list, dtype=np.float32))
        if z_std_list is not None:
            object.__setattr__(self, "_z_std", np.asarray(z_std_list, dtype=np.float32))

        # 恢复 logit bias 校准参数
        logit_bias_raw = meta.get("logit_bias", {})
        if logit_bias_raw:
            object.__setattr__(
                self, "_logit_bias",
                {c: np.asarray(v, dtype=np.float32) for c, v in logit_bias_raw.items()}
            )
            logging.info("Restored logit bias for %d columns", len(logit_bias_raw))

    def build_onnx_export_model(self) -> None:
        """构建 ONNX 导出模型"""
        cond_col_order = getattr(self, '_cond_col_order', [])

        zt_in = tf.keras.Input(shape=(self.z_dim,), dtype=tf.float32, name="zt")
        t_in = tf.keras.Input(shape=(), dtype=tf.int32, name="t")
        dow_in = tf.keras.Input(shape=(), dtype=tf.int32, name="dow")
        hour_in = tf.keras.Input(shape=(), dtype=tf.int32, name="hour")

        cond_inputs_export = {"dow": dow_in, "hour": hour_in}
        all_inputs = [zt_in, t_in, dow_in, hour_in]
        for ck in cond_col_order:
            ck_in = tf.keras.Input(shape=(), dtype=tf.int32, name=f"cond_{ck}")
            cond_inputs_export[ck] = ck_in
            all_inputs.append(ck_in)

        out = self.den(zt_in, t_in, cond_inputs_export)
        self.onnx_export_model = tf.keras.Model(
            inputs=all_inputs,
            outputs=out,
            name="generation_denoiser_step",
        )

    # --- 训练委托 ---

    def fit(self, dataset: tf.data.Dataset, df_valid=None) -> None:
        self._trainer.fit_dataset(dataset, df_valid)

    # --- 生成委托 ---

    def generate(self, n: int, conditions: Dict[str, Any] = None,
                 guidance_scale: float = None) -> pd.DataFrame:
        """生成流量数据 — 支持条件生成和 classifier-free guidance

        Args:
            n: 生成数量
            conditions: 条件字典，支持所有条件字段，包括 dow/hour
            guidance_scale: classifier-free guidance 强度，默认用 self.guidance_scale
                           1.0 = 无引导，>1.0 = 增强条件影响
        """
        return self._sampler.generate(n, conditions=conditions, guidance_scale=guidance_scale)

    # --- 验证委托 ---

    def validate(self, real_df: pd.DataFrame, gen_df: pd.DataFrame) -> pd.DataFrame:
        return self._validator.validate(real_df, gen_df)
