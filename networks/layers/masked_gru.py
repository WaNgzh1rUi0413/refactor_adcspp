"""
MaskedGRU：支持 padding mask 的 GRU 层。

dense_seq 分支中，序列进入 GRU 前需要按 `history_valid` 掩码跳过填充时间步，
避免用 0 值推进 RNN 状态。keras 原生 GRU 本身支持 `mask` 参数，本层把它包成
DAG 可直接消费的模块：`inputs` 可传单个 `[B, T, d]`（不掩码），或
`[ [B, T, d], mask ]`（`mask` 为 `[B, T]` 的 0/1 或 bool，非零=有效时间步）。
"""

import tensorflow as tf
from tensorflow.keras import layers


class MaskedGRU(layers.Layer):
    def __init__(self, units, return_sequences=False, **kwargs):
        """
        :param units: GRU 隐藏单元数
        :param return_sequences: 是否返回完整序列（False 时只返回最后一步 [B, units]）
        :param kwargs:
        """
        super().__init__(**kwargs)
        self.units = units
        self.return_sequences = return_sequences
        self.gru = layers.GRU(units=units, return_sequences=return_sequences)

    def call(self, inputs, training=None, **kwargs):
        """
        :param inputs: `[B, T, d]` 张量；或 `[ [B, T, d], mask ]`，mask 为 `[B, T]`（非零=有效）
        :param training: 是否是训练阶段
        :return: `[B, units]`（return_sequences=False）或 `[B, T, units]`
        """
        if isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            seq_input, mask = inputs[0], inputs[1]
            if mask is not None:
                # keras GRU 的 mask 要求 [B, T]，非零表示有效时间步
                mask_bool = mask
                if mask_bool.dtype != 'bool':
                    mask_bool = tf.cast(mask_bool, 'bool')
                return self.gru(seq_input, mask=mask_bool, training=training)
            return self.gru(seq_input, training=training)
        return self.gru(inputs, training=training)

    def get_config(self):
        config = {
            'units': self.units,
            'return_sequences': self.return_sequences,
        }
        base_config = super().get_config()
        base_config.update(config)
        return base_config
