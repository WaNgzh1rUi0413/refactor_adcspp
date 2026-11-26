import tensorflow as tf
from tensorflow.keras.losses import Loss


def _pinball_loss_fn(y_true, y_pred, tau):
    """单分位 pinball 损失"""
    error = y_true - y_pred
    return tf.maximum(tau * error, (tau - 1.0) * error)


def _resolve_tau(tau, tau_seq):
    """解析分位列表"""
    if tau_seq is not None:
        return list(tau_seq)
    return [tau]


class PinballLoss(Loss):
    """分位数损失，支持单分位和多分位"""

    def __init__(
        self,
        tau=0.5,
        tau_seq=None,
        reduction='auto',
        name='pinball_loss',
        **kwargs
    ):
        super().__init__(reduction=reduction, name=name)
        self.tau = tau
        self.tau_seq = tau_seq

    def call(self, y_true, y_pred):
        taus = _resolve_tau(self.tau, self.tau_seq)

        if y_pred.shape[-1] == len(taus):
            # (B,1) -> (B,1,1)，避免广播成(B,B,n)
            if y_pred.shape.rank == y_true.shape.rank + 1:
                y_true = y_true[..., None]

            losses = [
                _pinball_loss_fn(
                    y_true,
                    y_pred[..., i:i + 1],
                    taus[i]
                )
                for i in range(len(taus))
            ]

            return tf.reduce_mean(
                tf.concat(losses, axis=-1)
            )

        return tf.reduce_mean(
            _pinball_loss_fn(
                y_true,
                y_pred,
                taus[0]
            )
        )

    def get_config(self):
        config = super(PinballLoss, self).get_config()
        config.update({
            'tau': self.tau,
            'tau_seq': self.tau_seq
        })
        return config


class MaskedPinballLoss(Loss):
    """带掩码分位数损失，支持log1p价格空间和可选单调惩罚"""

    def __init__(
        self,
        tau=0.5,
        tau_seq=None,
        log1p_label=False,
        monotonic_weight=0.0,
        reduction='auto',
        name='masked_pinball_loss',
        **kwargs
    ):
        super().__init__(reduction=reduction, name=name)
        self.tau = tau
        self.tau_seq = tau_seq
        self.log1p_label = log1p_label
        self.monotonic_weight = monotonic_weight

    def _extract_label_mask(self, y_true, y_pred):
        if isinstance(y_true, (list, tuple)):
            return y_true[0], y_true[1]
        elif isinstance(y_pred, (list, tuple)):
            return y_pred[0], y_pred[1]
        raise ValueError("请提供 mask，例如 y_true=[label, mask]")

    def call(self, y_true, y_pred):
        label, mask = self._extract_label_mask(y_true, y_pred)
        taus = _resolve_tau(self.tau, self.tau_seq)

        # 可选log1p价格空间
        if self.log1p_label:
            label = tf.math.log1p(tf.maximum(label, 0.0))

        if y_pred.shape[-1] == len(taus):
            # 将 label/mask 扩展到与 y_pred 相同 rank，只沿 quantile 维对齐广播。
            # 无条件 +1 rank 在 rank-2 输出（[B,9]）下会把 label 扩成 [B,1,1]，
            # 与 [B,9] 广播成 [B,B,9] 的错误外积（所有样本交叉耦合），导致模型
            # 无法学习逐样本分位差异（方差塌缩）。按 rank 扩展保证：
            #   y_pred [B,9]   -> label 保持 [B,1]（[B,1]-[B,9] -> [B,9]）
            #   y_pred [B,1,9] -> label 扩展为 [B,1,1]（[B,1,1]-[B,1,9] -> [B,1,9]）
            while label.shape.rank < y_pred.shape.rank:
                label = label[..., None]
                mask = mask[..., None]

            # (n,) -> (1,1,n)
            tau_vec = tf.convert_to_tensor(
                taus,
                dtype=label.dtype
            )[None, None, :]

            error = label - y_pred

            loss = tf.maximum(
                tau_vec * error,
                (tau_vec - 1.0) * error
            )

            masked = loss * mask
            denom = tf.reduce_sum(mask)

            per_quantile = tf.math.divide_no_nan(
                tf.reduce_sum(
                    masked,
                    axis=[0, 1]
                ),
                denom
            )

            pinball_loss = tf.reduce_mean(per_quantile)

            # 可选单调惩罚，cumsum模型下天然为0
            if self.monotonic_weight > 0.0:
                crossing = tf.nn.relu(
                    y_pred[..., :-1] - y_pred[..., 1:]
                )
                crossing = crossing * mask

                monotonic_loss = tf.math.divide_no_nan(
                    tf.reduce_sum(crossing),
                    tf.reduce_sum(mask) * (len(taus) - 1)
                )

                return (
                    pinball_loss
                    + self.monotonic_weight * monotonic_loss
                )

            return pinball_loss

        # 单分位
        loss = _pinball_loss_fn(
            label,
            y_pred,
            taus[0]
        )

        masked = loss * mask

        return tf.math.divide_no_nan(
            tf.reduce_sum(masked),
            tf.reduce_sum(mask)
        )

    def get_config(self):
        config = super(MaskedPinballLoss, self).get_config()
        config.update({
            'tau': self.tau,
            'tau_seq': self.tau_seq,
            'log1p_label': self.log1p_label,
            'monotonic_weight': self.monotonic_weight
        })
        return config
