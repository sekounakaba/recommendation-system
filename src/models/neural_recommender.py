"""
Neural Recommender — Deep Collaborative Filtering with Attention.

Implements advanced deep learning architectures for recommendation:
- Neural Collaborative Filtering (NCF) with attention mechanism
- Sequential recommendation using Transformer-based architecture
- Multi-head self-attention for capturing complex user-item relationships
- Temporal dynamics modeling for session-aware recommendations

Author: Sekouna KABA
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

logger = logging.getLogger(__name__)


class MultiHeadAttentionBlock(layers.Layer):
    """Custom multi-head self-attention block for recommendation.

    Applies scaled dot-product attention across multiple heads to capture
    different types of relationships between user and item representations.

    Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        """Initialize the multi-head attention block.

        Args:
            d_model: Model dimension (must be divisible by n_heads).
            n_heads: Number of attention heads.
            dropout_rate: Dropout rate for attention weights.
        """
        super().__init__(**kwargs)
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.wq = layers.Dense(d_model, name="query_proj")
        self.wk = layers.Dense(d_model, name="key_proj")
        self.wv = layers.Dense(d_model, name="value_proj")
        self.wo = layers.Dense(d_model, name="output_proj")

        self.dropout = layers.Dropout(dropout_rate)
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)

    def call(
        self,
        query: tf.Tensor,
        key: tf.Tensor,
        value: tf.Tensor,
        mask: Optional[tf.Tensor] = None,
        training: bool = False,
    ) -> tf.Tensor:
        """Apply multi-head attention.

        Args:
            query: Query tensor of shape (batch, seq_len, d_model).
            key: Key tensor of shape (batch, seq_len, d_model).
            value: Value tensor of shape (batch, seq_len, d_model).
            mask: Optional attention mask.
            training: Whether in training mode.

        Returns:
            Attention output of shape (batch, seq_len, d_model).
        """
        batch_size = tf.shape(query)[0]

        # Linear projections
        q = self.wq(query)
        k = self.wk(key)
        v = self.wv(value)

        # Reshape to (batch, n_heads, seq_len, d_k)
        q = tf.reshape(q, [batch_size, -1, self.n_heads, self.d_k])
        q = tf.transpose(q, [0, 2, 1, 3])
        k = tf.reshape(k, [batch_size, -1, self.n_heads, self.d_k])
        k = tf.transpose(k, [0, 2, 1, 3])
        v = tf.reshape(v, [batch_size, -1, self.n_heads, self.d_k])
        v = tf.transpose(v, [0, 2, 1, 3])

        # Scaled dot-product attention
        scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(
            tf.cast(self.d_k, tf.float32)
        )

        if mask is not None:
            mask = tf.cast(mask, tf.float32)
            scores += (1.0 - mask) * (-1e9)

        attention_weights = tf.nn.softmax(scores, axis=-1)
        attention_weights = self.dropout(attention_weights, training=training)

        context = tf.matmul(attention_weights, v)
        context = tf.transpose(context, [0, 2, 1, 3])
        context = tf.reshape(context, [batch_size, -1, self.d_model])

        # Output projection with residual connection
        output = self.wo(context)
        output = self.layer_norm(output + query)

        return output

    def get_config(self) -> Dict:
        """Return layer configuration for serialization."""
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "n_heads": self.n_heads,
        })
        return config


class PositionalEncoding(layers.Layer):
    """Sinusoidal positional encoding for sequential recommendation.

    Adds position information to item embeddings to capture temporal order
    in user interaction sequences.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int = 128, max_len: int = 200, **kwargs):
        """Initialize positional encoding.

        Args:
            d_model: Embedding dimension.
            max_len: Maximum sequence length.
        """
        super().__init__(**kwargs)
        self.d_model = d_model
        self.max_len = max_len

        # Pre-compute positional encodings
        position = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))

        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        self.pe = tf.constant(pe[np.newaxis, :, :], dtype=tf.float32)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        """Add positional encoding to input tensor.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Tensor with positional encodings added.
        """
        seq_len = tf.shape(x)[1]
        return x + self.pe[:, :seq_len, :]


class FeedForward(layers.Layer):
    """Position-wise feed-forward network with residual connection.

    FFN(x) = LayerNorm(x + Dropout(ReLU(x * W1 + b1) * W2 + b2))
    """

    def __init__(
        self,
        d_model: int = 128,
        d_ff: int = 512,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dense1 = layers.Dense(d_ff, activation="gelu")
        self.dense2 = layers.Dense(d_model)
        self.dropout = layers.Dropout(dropout_rate)
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        """Apply feed-forward with residual connection."""
        output = self.dense1(x)
        output = self.dropout(output, training=training)
        output = self.dense2(output)
        output = self.dropout(output, training=training)
        return self.layer_norm(output + x)


class TransformerEncoderBlock(layers.Layer):
    """Single Transformer encoder block for sequence modeling.

    Architecture:
        Input ──► Multi-Head Attention ──► Add & Norm ──► Feed-Forward ──► Add & Norm ──► Output
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.attention = MultiHeadAttentionBlock(d_model, n_heads, dropout_rate)
        self.ffn = FeedForward(d_model, d_ff, dropout_rate)

    def call(
        self,
        x: tf.Tensor,
        mask: Optional[tf.Tensor] = None,
        training: bool = False,
    ) -> tf.Tensor:
        """Apply transformer encoder block."""
        x = self.attention(x, x, x, mask=mask, training=training)
        x = self.ffn(x, training=training)
        return x


class NeuralRecommender(keras.Model):
    """Deep Neural Recommender with Transformer-based architecture.

    Architecture:
        ┌─────────────────────────────────────────────────┐
        │                 User Tower                      │
        │  User ID ──► Embedding ──► Dense ──────────────┐ │
        │  User Features ──► Dense ──► Dense ───────────┤ │
        └────────────────────────────────────────────────┤ │
                                                         │ │
        ┌────────────────────────────────────────────────┐ │ │
        │              Sequence Tower                     │ │ │
        │  Item Sequence ──► Embedding ──► Pos. Enc.    │ │ │
        │      ──► Transformer Encoder (xN)              │ │ │
        │      ──► Attention Pooling ──► Sequence Emb.  ─┤ │
        └────────────────────────────────────────────────┤ │
                                                         ▼ │
                                              ┌──────────────────┐
                                              │ Cross Attention   │
                                              │ (User ↔ Sequence) │
                                              └────────┬─────────┘
                                                       │
                                              ┌────────▼─────────┐
                                              │   Fusion Layer    │
                                              │  (Concat + Dense) │
                                              └────────┬─────────┘
                                                       │
                                              ┌────────▼─────────┐
                                              │  Item Tower       │
                                              │  Target Item Emb  │
                                              └────────┬─────────┘
                                                       │
                                              ┌────────▼─────────┐
                                              │  Prediction Head  │
                                              │  Dense → Sigmoid  │
                                              └──────────────────┘

    Supports both point-wise prediction (single item scoring) and
    list-wise ranking (sequence of items).
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 128,
        n_transformer_layers: int = 2,
        n_attention_heads: int = 4,
        d_ff: int = 512,
        max_seq_length: int = 50,
        dropout_rate: float = 0.3,
        user_feature_dim: int = 64,
        regularization: float = 0.01,
    ):
        """Initialize the Neural Recommender.

        Args:
            n_users: Number of unique users.
            n_items: Number of unique items.
            embedding_dim: Dimension of embeddings.
            n_transformer_layers: Number of transformer encoder blocks.
            n_attention_heads: Number of attention heads.
            d_ff: Feed-forward network hidden dimension.
            max_seq_length: Maximum sequence length for user history.
            dropout_rate: Dropout rate.
            user_feature_dim: Dimension of user feature vector.
            regularization: L2 regularization strength.
        """
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.max_seq_length = max_seq_length
        self.dropout_rate = dropout_rate
        self.regularization = regularization

        # ─── User Tower ─────────────────────────────────────────
        self.user_embedding = layers.Embedding(
            input_dim=n_users,
            output_dim=embedding_dim,
            embeddings_initializer="he_normal",
            embeddings_regularizer=keras.regularizers.l2(regularization),
            name="user_embedding",
        )
        self.user_dense = layers.Dense(
            embedding_dim,
            activation="relu",
            kernel_regularizer=keras.regularizers.l2(regularization),
            name="user_dense",
        )
        self.user_norm = layers.LayerNormalization()

        # ─── Sequence Tower ─────────────────────────────────────
        self.item_embedding = layers.Embedding(
            input_dim=n_items,
            output_dim=embedding_dim,
            embeddings_initializer="he_normal",
            embeddings_regularizer=keras.regularizers.l2(regularization),
            name="item_embedding",
            mask_zero=True,
        )
        self.positional_encoding = PositionalEncoding(
            d_model=embedding_dim,
            max_len=max_seq_length,
        )

        self.transformer_layers = [
            TransformerEncoderBlock(
                d_model=embedding_dim,
                n_heads=n_attention_heads,
                d_ff=d_ff,
                dropout_rate=dropout_rate,
                name=f"transformer_block_{i}",
            )
            for i in range(n_transformer_layers)
        ]

        # Sequence-level attention pooling
        self.sequence_attention = MultiHeadAttentionBlock(
            d_model=embedding_dim,
            n_heads=1,
            dropout_rate=dropout_rate,
            name="sequence_attention_pooling",
        )
        # Learnable query for attention pooling
        self.sequence_query = self.add_weight(
            shape=(1, 1, embedding_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="sequence_query",
        )

        # ─── Cross Attention (User ↔ Sequence) ─────────────────
        self.cross_attention = MultiHeadAttentionBlock(
            d_model=embedding_dim,
            n_heads=n_attention_heads,
            dropout_rate=dropout_rate,
            name="cross_attention",
        )

        # ─── Fusion & Prediction ────────────────────────────────
        self.fusion_dense = layers.Dense(
            embedding_dim * 2,
            activation="relu",
            kernel_regularizer=keras.regularizers.l2(regularization),
            name="fusion_dense",
        )
        self.fusion_dropout = layers.Dropout(dropout_rate)

        # Target item embedding
        self.target_item_embedding = layers.Embedding(
            input_dim=n_items,
            output_dim=embedding_dim,
            embeddings_initializer="he_normal",
            embeddings_regularizer=keras.regularizers.l2(regularization),
            name="target_item_embedding",
        )

        # Prediction head
        self.prediction_layers = [
            layers.Dense(256, activation="relu", name="pred_dense_1"),
            layers.BatchNormalization(name="pred_bn_1"),
            layers.Dropout(dropout_rate, name="pred_dropout_1"),
            layers.Dense(128, activation="relu", name="pred_dense_2"),
            layers.BatchNormalization(name="pred_bn_2"),
            layers.Dropout(dropout_rate, name="pred_dropout_2"),
            layers.Dense(64, activation="relu", name="pred_dense_3"),
            layers.Dense(1, activation="sigmoid", name="prediction"),
        ]

    def _encode_user(self, user_indices: tf.Tensor) -> tf.Tensor:
        """Encode user through the user tower.

        Args:
            user_indices: User ID tensor of shape (batch,).

        Returns:
            User representation of shape (batch, embedding_dim).
        """
        user_emb = self.user_embedding(user_indices)
        user_repr = self.user_dense(user_emb)
        user_repr = self.user_norm(user_repr)
        return user_repr

    def _encode_sequence(
        self,
        item_sequence: tf.Tensor,
        mask: Optional[tf.Tensor] = None,
        training: bool = False,
    ) -> tf.Tensor:
        """Encode item interaction sequence through transformer.

        Args:
            item_sequence: Item ID sequence of shape (batch, seq_len).
            mask: Optional padding mask.
            training: Whether in training mode.

        Returns:
            Sequence representation of shape (batch, embedding_dim).
        """
        # Item embeddings + positional encoding
        seq_emb = self.item_embedding(item_sequence)
        seq_emb = self.positional_encoding(seq_emb)

        # Create causal mask for autoregressive attention
        seq_len = tf.shape(item_sequence)[1]
        if mask is None:
            mask = tf.linalg.band_part(
                tf.ones((seq_len, seq_len)), -1, 0
            )
            mask = tf.expand_dims(mask, 0)  # (1, seq_len, seq_len)

        # Pass through transformer layers
        for transformer in self.transformer_layers:
            seq_emb = transformer(seq_emb, mask=mask, training=training)

        # Attention pooling: use learnable query to aggregate sequence
        batch_size = tf.shape(seq_emb)[0]
        query = tf.tile(self.sequence_query, [batch_size, 1, 1])
        seq_repr = self.sequence_attention(
            query, seq_emb, seq_emb, training=training
        )
        seq_repr = tf.squeeze(seq_repr, axis=1)  # (batch, embedding_dim)

        return seq_repr

    def call(
        self,
        inputs: Dict[str, tf.Tensor],
        training: bool = False,
    ) -> tf.Tensor:
        """Forward pass for the neural recommender.

        Args:
            inputs: Dict with keys:
                - 'user_id': User indices (batch,)
                - 'item_sequence': Item sequence (batch, seq_len)
                - 'target_item': Target item to score (batch,)
            training: Whether in training mode.

        Returns:
            Prediction scores of shape (batch, 1).
        """
        user_id = inputs["user_id"]
        item_sequence = inputs["item_sequence"]
        target_item = inputs["target_item"]

        # Encode user and sequence
        user_repr = self._encode_user(user_id)
        seq_repr = self._encode_sequence(item_sequence, training=training)

        # Cross attention between user and sequence representations
        user_repr_expanded = tf.expand_dims(user_repr, 1)  # (batch, 1, d)
        seq_repr_expanded = tf.expand_dims(seq_repr, 1)   # (batch, 1, d)
        cross = self.cross_attention(
            user_repr_expanded, seq_repr_expanded, seq_repr_expanded,
            training=training
        )
        cross = tf.squeeze(cross, axis=1)

        # Fuse user and sequence representations
        fused = tf.concat([user_repr, cross], axis=-1)
        fused = self.fusion_dense(fused)
        fused = self.fusion_dropout(fused, training=training)

        # Encode target item
        target_emb = self.target_item_embedding(target_item)

        # Combine with target item for final prediction
        combined = tf.concat([fused, target_emb], axis=-1)

        # Prediction head
        x = combined
        for layer in self.prediction_layers:
            if isinstance(layer, (layers.BatchNormalization, layers.Dropout)):
                x = layer(x, training=training)
            else:
                x = layer(x)

        return x

    def predict_top_k(
        self,
        user_id: int,
        item_sequence: np.ndarray,
        candidate_items: np.ndarray,
        k: int = 10,
        batch_size: int = 512,
    ) -> List[Tuple[int, float]]:
        """Predict top-k items for a user efficiently.

        Batches candidate items for memory-efficient prediction.

        Args:
            user_id: User ID.
            item_sequence: User's past item sequence.
            candidate_items: Array of candidate item IDs.
            k: Number of top items to return.
            batch_size: Prediction batch size.

        Returns:
            List of (item_id, score) tuples sorted by score descending.
        """
        n_candidates = len(candidate_items)
        all_scores = []

        user_array = np.full(n_candidates, user_id)

        # Pad sequence to max length
        padded_seq = np.zeros((n_candidates, self.max_seq_length), dtype=np.int32)
        seq_len = min(len(item_sequence), self.max_seq_length)
        padded_seq[:, :seq_len] = item_sequence[-seq_len:]

        for start in range(0, n_candidates, batch_size):
            end = min(start + batch_size, n_candidates)
            inputs = {
                "user_id": tf.constant(user_array[start:end], dtype=tf.int32),
                "item_sequence": tf.constant(padded_seq[start:end], dtype=tf.int32),
                "target_item": tf.constant(candidate_items[start:end], dtype=tf.int32),
            }
            batch_scores = self.predict(inputs, batch_size=end - start).squeeze()
            all_scores.extend(batch_scores.tolist())

        scores = np.array(all_scores)
        top_indices = np.argsort(scores)[::-1][:k]
        return [(int(candidate_items[i]), float(scores[i])) for i in top_indices]

    def get_model_summary(self) -> str:
        """Get a detailed summary of the model architecture."""
        # Build model with dummy input for summary
        dummy_inputs = {
            "user_id": keras.Input(shape=(), dtype="int32", name="user_id"),
            "item_sequence": keras.Input(
                shape=(self.max_seq_length,), dtype="int32", name="item_sequence"
            ),
            "target_item": keras.Input(shape=(), dtype="int32", name="target_item"),
        }
        _ = self(dummy_inputs)
        self.summary()


def build_neural_recommender(
    n_users: int,
    n_items: int,
    embedding_dim: int = 128,
    n_transformer_layers: int = 2,
    n_attention_heads: int = 4,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.3,
) -> NeuralRecommender:
    """Factory function to build and compile a Neural Recommender.

    Args:
        n_users: Number of unique users.
        n_items: Number of unique items.
        embedding_dim: Embedding dimension.
        n_transformer_layers: Number of transformer blocks.
        n_attention_heads: Number of attention heads.
        learning_rate: Learning rate for optimizer.
        dropout_rate: Dropout rate.

    Returns:
        Compiled NeuralRecommender model.
    """
    model = NeuralRecommender(
        n_users=n_users,
        n_items=n_items,
        embedding_dim=embedding_dim,
        n_transformer_layers=n_transformer_layers,
        n_attention_heads=n_attention_heads,
        dropout_rate=dropout_rate,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    model.get_model_summary()
    return model
