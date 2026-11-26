"""
DIN (Deep Interest Network) layer implementation for recommendation systems.

This module implements the DIN model and DIN_V2 variant for capturing user's 
deep interests through sequence modeling.
"""

from typing import Union, List
import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense


class DIN(Layer):
    """
    Deep Interest Network (DIN) layer for sequence modeling in recommendation systems.
    
    DIN uses attention mechanism to calculate the relevance between target features
    and sequence features, enabling better user interest representation.
    """

    def __init__(self,
                 din_units: List[int],
                 activation: Union[str, List[str]] = 'relu',
                 use_same_dnn: bool = False,
                 name: str = None,
                 **kwargs):
        """
        Initialize DIN layer.
        
        Args:
            din_units: List of hidden units in DNN layers for attention computation
            activation: Activation function(s) for DNN layers
            use_same_dnn: Whether to use the same DNN across sequence groups
            name: Layer name
            **kwargs: Additional keyword arguments
        """
        super(DIN, self).__init__(name=name, **kwargs)
        self.din_units = din_units
        self.activation = activation
        self.use_same_dnn = use_same_dnn
        self.embedding_size = None
        self.attention_dense_layers = []

    def build(self, input_shape):
        """
        Build the DIN layer.

        Args:
            input_shape: Input tensor shape
        """
        if isinstance(input_shape, dict):
            self.embedding_size = None  # 初始化为 None
            for target_feature in input_shape.keys():
                if isinstance(input_shape[target_feature], list):
                    self.embedding_size = input_shape[target_feature][0][-1]
                    break
            if self.embedding_size is None:
                raise ValueError(
                    "Unable to determine embedding_size from input_shape dict. "
                    "Ensure at least one feature's input_shape is a list with embedding dimension."
                )
        else:
            self.embedding_size = input_shape[0][-1]

        # Build fixed attention DNN to avoid tf.function issues
        self.attention_dense_layers = []
        for i, dim in enumerate(self.din_units):
            self.attention_dense_layers.append(
                Dense(dim, activation=self.activation[i] if isinstance(self.activation, list) and i < len(
                    self.activation) else self.activation,
                      kernel_initializer='glorot_uniform',
                      kernel_regularizer=tf.keras.regularizers.l2(1e-4))
            )

        super(DIN, self).build(input_shape)

    def call(self, inputs):
        """
        Forward pass of DIN layer.
        
        Args:
            inputs: Input tensors (list)
            mask: Optional mask tensor
            **kwargs: Additional keyword arguments
            
        Returns:
            Attention-weighted sequence representation [batch_size, num_sequences, embedding_dim]
        """
        if not isinstance(inputs, list):
            raise ValueError(f"DIN expects list inputs, got {type(inputs)}")

        # List input format: target + sequences
        x_target = inputs[0]
        x_seq_list = inputs[1:]

        # Validate and expand dimensions
        if len(x_target.shape) == 2:
            x_target = tf.expand_dims(x_target, axis=1)

        # Stack sequence features
        x_seq = tf.stack(x_seq_list, axis=1)
        if len(x_seq.shape) == 3:
            # Expand to 4D: [batch, num_sequences, seq_len, embed_dim]
            x_seq = tf.expand_dims(x_seq, axis=1)

        # Create default masks - simple approach
        seq_mask = self._create_simple_mask(x_seq)

        attention_output = self._compute_din_attention(
            seq_mask, x_seq, x_target
        )

        return attention_output

    def _create_simple_mask(self, x_seq):
        """
        Create simple mask for sequence features.
        
        Args:
            x_seq: Stacked sequence tensor
            
        Returns:
            Mask tensor
        """
        seq_dims = tf.shape(x_seq)
        # Create mask: [batch, num_sequences, seq_len]
        default_mask = tf.ones([seq_dims[0], seq_dims[1], seq_dims[-2]], dtype=tf.bool)
        return default_mask

    def _compute_din_attention(self, seq_mask, x_seq, x_target):
        """
        Compute DIN attention mechanism.
        
        Args:
            seq_mask: Sequence mask tensor
            x_seq: Sequence features [B, N, L, D]
            x_target: Target feature [B, 1, D]
            
        Returns:
            Attention-weighted sequence representation [B, N, D]
        """
        # Expand x_target to match sequence dimensions
        n_seq = tf.shape(x_seq)[1]
        seq_len = tf.shape(x_seq)[2]

        x_target_expanded = tf.tile(
            tf.expand_dims(x_target, axis=1),
            [1, n_seq, seq_len, 1]
        )

        # Create attention features concatenation
        attention_input = tf.concat([
            x_target_expanded,
            x_seq,
            x_target_expanded - x_seq,
            x_target_expanded * x_seq
        ], axis=-1)

        # Compute attention weights using pre-built dense layers
        attention_weights = attention_input
        for _, dense_layer in enumerate(self.attention_dense_layers):
            attention_weights = dense_layer(attention_weights)

        attention_weights = tf.transpose(attention_weights, [0, 1, 3, 2])

        # Apply masking
        seq_mask_value = tf.constant(-1e18)  # Large negative value for softmax
        seq_mask_expanded = tf.cast(seq_mask, attention_weights.dtype)
        seq_mask_expanded = tf.expand_dims(seq_mask_expanded, axis=-2)
        adjusted_weights = attention_weights + (1 - seq_mask_expanded) * seq_mask_value

        # Normalize weights
        normalized_weights = tf.nn.softmax(adjusted_weights, axis=-1)

        # Compute weighted sum
        output = tf.matmul(normalized_weights, x_seq)
        output = tf.squeeze(output, axis=2)

        return output

    def get_config(self):
        """
        Get configuration for the layer.
        
        Returns:
            Configuration dictionary
        """
        config = super(DIN, self).get_config()
        config.update({
            'din_units': self.din_units,
            'activation': self.activation,
            'use_same_dnn': self.use_same_dnn,
        })
        return config
