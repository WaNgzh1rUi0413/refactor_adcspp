from utils.easydict import EasyDict


class ModelBuilder(object):
    """
    模型工厂类
    """

    @classmethod
    def build(cls, cfg: EasyDict):
        """
        :param cfg: EasyDict, 模型config示例
            {
                "type": "RankingModel",
                "network": {
                    "type": "DNN"
                },
                "feature": {
                    "type": "ToyFeatureOp",
                    "num_sparse": 2,
                    "output_dim": 8
                },
                "loss": {
                    "type": "BinaryCrossentropy"
                },
                "optimizer": {
                    "type": "Adam"
                },
                "metric": [
                    {"metric_name": 'AUC'},
                    {"metric_name": 'LogLoss'},
                    {"metric_name": 'PCLQ'}
                ]
            }
        :return: cfg.type指定的具体Model类的对象
        """
        model_type = cfg.type
        if model_type in ("generation_model", "FlowGenerationModel"):
            from .generation_model import GenerationModel

            # 将 cfg 转换为关键字参数
            model_cfg = cfg.model if hasattr(cfg, 'model') else cfg

            # 提取 GenerationModel 需要的参数
            gen_kwargs = {
                "core_model_cols": list(cfg.get("core_model_cols", ["slot_id", "adid", "scenario"])),
                "z_dim": int(model_cfg.get("z_dim", 48)),
                "hidden": int(model_cfg.get("hidden", 256)),
                "vae_epochs": int(model_cfg.get("vae_epochs", 40)),
                "vae_batch": int(model_cfg.get("vae_batch", 512)),
                "vae_lr": float(model_cfg.get("vae_lr", 2e-3)),
                "kl_beta_start": float(model_cfg.get("kl_beta_start", 1e-3)),
                "kl_beta_end": float(model_cfg.get("kl_beta_end", 5e-3)),
                "timesteps": int(model_cfg.get("timesteps", 100)),
                "ddpm_steps": int(model_cfg.get("ddpm_steps", 1800)),
                "denoiser_lr": float(model_cfg.get("denoiser_lr", 2e-3)),
                "seed": int(cfg.get("seed", 42)),
                "cond_dim": int(model_cfg.get("cond_dim", 32)),
                "tdim": int(model_cfg.get("tdim", 64)),
                "schema": list(cfg.get("schema", [])),
                "cat_cols_topk": dict(cfg.get("cat_cols_topk", {})),
                "id_sampling": dict(model_cfg.get("id_sampling", {})),
                "early_stop_patience": int(model_cfg.get("early_stop_patience", 7)),
                "early_stop_min_delta": float(model_cfg.get("early_stop_min_delta", 1e-4)),
                "ddpm_early_stop_patience": int(model_cfg.get("ddpm_early_stop_patience", 100)),
                "ddpm_early_stop_min_delta": float(model_cfg.get("ddpm_early_stop_min_delta", 1e-5)),
                "sample_temperature": float(model_cfg.get("sample_temperature", 1.5)),
                "condition_cols": list(model_cfg.get("condition_cols", [])),
                "condition_drop_rate": float(model_cfg.get("condition_drop_rate", 0.1)),
                "guidance_scale": float(model_cfg.get("guidance_scale", 1.0)),
            }

            return GenerationModel(**gen_kwargs)

        if model_type == "RankingModel":
            from .ranking_model import RankingModel
            return RankingModel(cfg)

        if model_type == "ESMMModel":
            from .esmm_model import ESMMModel
            return ESMMModel(cfg)

        if model_type == "SoftmaxModel":
            from .softmax_model import SoftmaxModel
            return SoftmaxModel(cfg)

        raise ValueError(f"Unknown model_type: {model_type}")
