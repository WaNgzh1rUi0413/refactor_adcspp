"""ESMM 模型推理后的专属后处理逻辑。"""
import logging

import numpy as np


def esmm_postprocess_inference(y_true_dict, y_pred_dict, cfg):
    """
    ESMM 推理结果后处理：
    1. 调试日志：打印 y_true / y_pred 的 keys 和 shapes
    2. ctcvr 标签计算：若 y_true 中无 ctcvr，由 ctr * conversion 推导
    3. cvr_prob 推导：若 y_pred 中无 cvr_prob，由 ctcvr_prob / ctr_prob 计算
    """
    # 调试日志
    logging.info("[esmm-inference] y_true_dict keys=%s, shapes=%s",
                 list(y_true_dict.keys()), {k: v.shape for k, v in y_true_dict.items()})
    logging.info("[esmm-inference] y_pred_dict keys=%s, shapes=%s",
                 list(y_pred_dict.keys()), {k: v.shape for k, v in y_pred_dict.items()})

    # ctcvr 标签计算
    if "ctcvr" not in y_true_dict:
        ctr_label = cfg.get("ctr_label", "is_click")
        conversion_label = cfg.get("conversion_label", "is_conversion")
        if ctr_label in y_true_dict and conversion_label in y_true_dict:
            y_true_dict["ctcvr"] = y_true_dict[ctr_label] * y_true_dict[conversion_label]
        else:
            logging.warning(
                "[esmm-inference] Missing required labels (%s or %s) in y_true_dict, "
                "ctcvr will not be computed",
                ctr_label, conversion_label,
            )

    # cvr_prob 推导
    if "cvr_prob" not in y_pred_dict and "ctcvr_prob" in y_pred_dict and "ctr_prob" in y_pred_dict:
        ctr_safe = np.clip(y_pred_dict["ctr_prob"], 1e-7, 1.0)
        y_pred_dict["cvr_prob"] = y_pred_dict["ctcvr_prob"] / ctr_safe
