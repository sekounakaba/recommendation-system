"""
Collaborative Filtering Model — Neural Matrix Factorization.

Implements a hybrid collaborative filtering approach combining:
- Classical Matrix Factorization (ALS-inspired) as a baseline
- Neural Matrix Factorization (NeuMF) for non-linear user-item interactions
- BPR (Bayesian Personalized Ranking) loss for implicit feedback

Author: Sekouna KABA
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

logger = logging.getLogger(__name__)


class MatrixFactorization:
    """Classical Matrix Factorization for collaborative filtering.

    Decomposes the user-item interaction matrix R ≈ U * V^T where:
    - U is the user latent factor matrix (n_users x n_factors)
    - V is the item latent factor matrix (n_items x n_factors)

    Supports both explicit (ratings) and implicit (interactions) feedback.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 128,
        regularization: float = 0.01,
        learning_rate: float = 0.001,
        random_state: int = 42,
    ):
        """Initialize the Matrix Factorization model.

        Args:
            n_users: Number of unique users.
            n_items: Number of unique items.
            n_factors: Dimensionality of latent factor vectors.
            regularization: L2 regularization strength.
            learning_rate: Learning rate for SGD.
            random_state: Random seed for reproducibility.
        """
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.regularization = regularization
        self.learning_rate = learning_rate
        self.random_state = random_state

        self.user_embeddings: Optional[np.ndarray] = None
        self.item_embeddings: Optional[np.ndarray] = None
        self.user_biases: Optional[np.ndarray] = None
        self.item_biases: Optional[np.ndarray] = None
        self.global_mean: float = 0.0

        self._rng = np.random.RandomState(random_state)

    def _initialize_parameters(self) -> None:
        """Initialize latent factors and biases using Xavier initialization."""
        scale_u = np.sqrt(2.0 / (self.n_users + self.n_factors))
        scale_i = np.sqrt(2.0 / (self.n_items + self.n_factors))

        self.user_embeddings = self._rng.normal(0, scale_u, (self.n_users, self.n_factors))
        self.item_embeddings = self._rng.normal(0, scale_i, (self.n_items, self.n_factors))
        self.user_biases = np.zeros(self.n_users)
        self.item_biases = np.zeros(self.n_items)

    def fit(
        self,
        interactions: np.ndarray,
        n_epochs: int = 50,
        batch_size: int = 1024,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """Train the matrix factorization model using SGD.

        Args:
            interactions: CSR-style array of (user_idx, item_idx, rating) tuples.
            n_epochs: Number of training epochs.
            batch_size: Mini-batch size for SGD.
            verbose: Whether to print training progress.

        Returns:
            Dictionary of training metrics per epoch.
        """
        self._initialize_parameters()
        history: Dict[str, List[float]] = {"loss": [], "rmse": []}

        user_indices = interactions[:, 0].astype(np.int32)
        item_indices = interactions[:, 1].astype(np.int32)
        ratings = interactions[:, 2].astype(np.float32)
        self.global_mean = np.mean(ratings)

        n_samples = len(ratings)
        lr = self.learning_rate
        reg = self.regularization

        for epoch in range(n_epochs):
            # Shuffle training data
            perm = self._rng.permutation(n_samples)
            total_loss = 0.0
            total_sq_error = 0.0

            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                batch_idx = perm[start:end]

                u_idx = user_indices[batch_idx]
                i_idx = item_indices[batch_idx]
                r_true = ratings[batch_idx]

                # Forward pass: predict ratings
                u_emb = self.user_embeddings[u_idx]
                i_emb = self.item_embeddings[i_idx]
                u_bias = self.user_biases[u_idx]
                i_bias = self.item_biases[i_idx]

                pred = np.sum(u_emb * i_emb, axis=1) + u_bias + i_bias + self.global_mean
                error = pred - r_true

                # SGD update
                grad_u = 2 * error[:, np.newaxis] * i_emb + reg * u_emb
                grad_i = 2 * error[:, np.newaxis] * u_emb + reg * i_emb

                self.user_embeddings[u_idx] -= lr * grad_u
                self.item_embeddings[i_idx] -= lr * grad_i
                self.user_biases[u_idx] -= lr * (2 * error + reg * u_bias)
                self.item_biases[i_idx] -= lr * (2 * error + reg * i_bias)

                total_loss += np.sum(error ** 2) + reg * (
                    np.sum(u_emb ** 2) + np.sum(i_emb ** 2)
                )
                total_sq_error += np.sum(error ** 2)

            avg_loss = total_loss / n_samples
            rmse = np.sqrt(total_sq_error / n_samples)
            history["loss"].append(avg_loss)
            history["rmse"].append(rmse)

            if verbose and (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{n_epochs} — Loss: {avg_loss:.4f}, RMSE: {rmse:.4f}")

        return history

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Generate predictions for a user.

        Args:
            user_idx: Index of the target user.
            item_indices: Optional array of item indices. Defaults to all items.

        Returns:
            Array of predicted scores.
        """
        if self.user_embeddings is None or self.item_embeddings is None:
            raise RuntimeError("Model must be trained before prediction.")

        if item_indices is None:
            item_indices = np.arange(self.n_items)

        u_emb = self.user_embeddings[user_idx]
        u_bias = self.user_biases[user_idx]

        scores = np.dot(self.item_embeddings[item_indices], u_emb)
        scores += self.item_biases[item_indices] + u_bias + self.global_mean

        return scores

    def recommend(
        self,
        user_idx: int,
        n: int = 10,
        exclude_items: Optional[set] = None,
    ) -> List[Tuple[int, float]]:
        """Generate top-N recommendations for a user.

        Args:
            user_idx: Index of the target user.
            n: Number of recommendations to return.
            exclude_items: Set of item indices to exclude.

        Returns:
            List of (item_idx, score) tuples sorted by score descending.
        """
        scores = self.predict(user_idx)

        if exclude_items:
            mask = np.ones(self.n_items, dtype=bool)
            mask[list(exclude_items)] = False
            scores[~mask] = -np.inf

        top_indices = np.argsort(scores)[::-1][:n]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def save(self, path: str) -> None:
        """Save model parameters to disk."""
        os.makedirs(path, exist_ok=True)
        np.savez(
            os.path.join(path, "mf_model.npz"),
            user_embeddings=self.user_embeddings,
            item_embeddings=self.item_embeddings,
            user_biases=self.user_biases,
            item_biases=self.item_biases,
            global_mean=self.global_mean,
            n_users=self.n_users,
            n_items=self.n_items,
            n_factors=self.n_factors,
        )
        logger.info(f"Matrix Factorization model saved to {path}")

    def load(self, path: str) -> None:
        """Load model parameters from disk."""
        data = np.load(os.path.join(path, "mf_model.npz"))
        self.user_embeddings = data["user_embeddings"]
        self.item_embeddings = data["item_embeddings"]
        self.user_biases = data["user_biases"]
        self.item_biases = data["item_biases"]
        self.global_mean = float(data["global_mean"])
        self.n_users = int(data["n_users"])
        self.n_items = int(data["n_items"])
        self.n_factors = int(data["n_factors"])
        logger.info(f"Matrix Factorization model loaded from {path}")


class NeuralMatrixFactorization(keras.Model):
    """Neural Collaborative Filtering model combining MF and MLP paths.

    Architecture:
        User(ID) ──┬── MF Embedding ────────► Element-wise Product ─┐
                   │                                              ├──► Dense ──► Prediction
                   └── MLP Embedding ─► Dense ──► Dense ─────────┘
        Item(ID) ──┬── MF Embedding ────────► Element-wise Product ─┘
                   └── MLP Embedding ─► Dense ──► Dense ─────────┘

    This architecture allows the model to capture both linear (MF) and
    non-linear (MLP) patterns in user-item interactions.

    Reference: "Neural Collaborative Filtering" (He et al., WWW 2017)
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        mf_dim: int = 64,
        mlp_dim: int = 128,
        mlp_layers: List[int] = None,
        dropout_rate: float = 0.3,
        regularization: float = 0.01,
    ):
        """Initialize the NeuMF model.

        Args:
            n_users: Number of unique users.
            n_items: Number of unique items.
            mf_dim: Dimension of MF embedding vectors.
            mlp_dim: Dimension of MLP embedding vectors.
            mlp_layers: List of hidden layer sizes for the MLP tower.
            dropout_rate: Dropout rate for regularization.
            regularization: L2 regularization factor.
        """
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.mf_dim = mf_dim
        self.mlp_dim = mlp_dim
        self.mlp_layers = mlp_layers or [256, 128, 64]
        self.dropout_rate = dropout_rate
        self.regularization = regularization

        # MF embeddings (lower dimension, linear interaction)
        self.user_mf_embedding = layers.Embedding(
            input_dim=n_users,
            output_dim=mf_dim,
            embeddings_initializer="he_normal",
            embeddings_regularizer=keras.regularizers.l2(regularization),
            name="user_mf_embedding",
        )
        self.item_mf_embedding = layers.Embedding(
            input_dim=n_items,
            output_dim=mf_dim,
            embeddings_initializer="he_normal",
            embeddings_regularizer=keras.regularizers.l2(regularization),
            name="item_mf_embedding",
        )

        # MLP embeddings (higher dimension, non-linear interaction)
        self.user_mlp_embedding = layers.Embedding(
            input_dim=n_users,
            output_dim=mlp_dim,
            embeddings_initializer="he_normal",
            embeddings_regularizer=keras.regularizers.l2(regularization),
            name="user_mlp_embedding",
        )
        self.item_mlp_embedding = layers.Embedding(
            input_dim=n_items,
            output_dim=mlp_dim,
            embeddings_initializer="he_normal",
            embeddings_regularizer=keras.regularizers.l2(regularization),
            name="item_mlp_embedding",
        )

        # MLP tower layers
        self.mlp_dense_layers = []
        input_dim = mlp_dim * 2  # Concatenated user + item MLP embeddings
        for units in self.mlp_layers:
            self.mlp_dense_layers.append(
                layers.Dense(
                    units,
                    activation="relu",
                    kernel_regularizer=keras.regularizers.l2(regularization),
                    kernel_initializer="he_normal",
                )
            )
            self.mlp_dense_layers.append(layers.BatchNormalization())
            self.mlp_dense_layers.append(layers.Dropout(dropout_rate))

        # Final prediction layer (MF dim + last MLP dim)
        final_input_dim = mf_dim + self.mlp_layers[-1]
        self.prediction_layer = layers.Dense(
            1,
            activation="sigmoid",
            kernel_initializer="glorot_uniform",
            name="prediction",
        )

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        """Forward pass through the NeuMF architecture.

        Args:
            inputs: Tensor of shape (batch_size, 2) with [user_idx, item_idx].
            training: Whether in training mode (affects dropout/batchnorm).

        Returns:
            Predicted relevance scores of shape (batch_size, 1).
        """
        user_indices = inputs[:, 0]
        item_indices = inputs[:, 1]

        # MF path
        user_mf = self.user_mf_embedding(user_indices)
        item_mf = self.item_mf_embedding(item_indices)
        mf_vector = tf.multiply(user_mf, item_mf)  # Element-wise product

        # MLP path
        user_mlp = self.user_mlp_embedding(user_indices)
        item_mlp = self.item_mlp_embedding(item_indices)
        mlp_vector = tf.concat([user_mlp, item_mlp], axis=-1)

        for layer in self.mlp_dense_layers:
            mlp_vector = layer(mlp_vector, training=training)

        # Concatenate MF and MLP representations
        combined = tf.concat([mf_vector, mlp_vector], axis=-1)

        return self.prediction_layer(combined)

    def get_user_embedding(self, user_idx: int) -> Dict[str, np.ndarray]:
        """Extract the learned user embedding vectors.

        Args:
            user_idx: User index.

        Returns:
            Dictionary with 'mf' and 'mlp' embedding vectors.
        """
        user_tensor = tf.constant([[user_idx]])
        mf_emb = self.user_mf_embedding(user_tensor).numpy().squeeze()
        mlp_emb = self.user_mlp_embedding(user_tensor).numpy().squeeze()
        return {"mf": mf_emb, "mlp": mlp_emb}

    def recommend(
        self,
        user_idx: int,
        item_indices: np.ndarray,
        n: int = 10,
        exclude_items: Optional[set] = None,
    ) -> List[Tuple[int, float]]:
        """Generate top-N recommendations for a user.

        Args:
            user_idx: Target user index.
            item_indices: Array of candidate item indices.
            n: Number of recommendations.
            exclude_items: Items to exclude from results.

        Returns:
            List of (item_idx, score) tuples.
        """
        user_array = np.full(len(item_indices), user_idx)
        inputs = np.stack([user_array, item_indices], axis=1)
        scores = self.predict(inputs, batch_size=4096).squeeze()

        if exclude_items:
            for idx in exclude_items:
                mask = item_indices == idx
                scores[mask] = -np.inf

        top_k = min(n, len(scores))
        sorted_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(item_indices[i]), float(scores[i])) for i in sorted_indices]

    def build_model_graph(self) -> None:
        """Build the model graph by calling with dummy input."""
        dummy_input = keras.Input(shape=(2,), dtype="int32", name="user_item_input")
        _ = self(dummy_input)
        self.built = True


class BPRLoss(keras.losses.Loss):
    """Bayesian Personalized Ranking loss for implicit feedback.

    Optimizes the relative ordering of items: for a user u, positive item i
    should be ranked higher than negative item j.

    Loss = -log(sigmoid(x_ui - x_uj)) + λ * ||θ||²

    Reference: "BPR: Bayesian Personalized Ranking from Implicit Feedback"
               (Rendle et al., UAI 2009)
    """

    def __init__(self, regularization: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.regularization = regularization

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """Compute BPR loss.

        Args:
            y_true: Dummy labels (not used, kept for Keras API compatibility).
            y_pred: Predicted scores of shape (batch_size, 3) for (user, pos, neg).

        Returns:
            Scalar BPR loss.
        """
        # y_pred contains [x_ui, x_uj] scores
        x_ui = y_pred[:, 0]
        x_uj = y_pred[:, 1]

        # BPR loss
        diff = x_ui - x_uj
        bpr_loss = -tf.reduce_mean(tf.math.log(tf.math.sigmoid(diff) + 1e-10))

        return bpr_loss


def build_neumf_model(
    n_users: int,
    n_items: int,
    mf_dim: int = 64,
    mlp_dim: int = 128,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.3,
) -> NeuralMatrixFactorization:
    """Factory function to build and compile a NeuMF model.

    Args:
        n_users: Number of unique users.
        n_items: Number of unique items.
        mf_dim: MF embedding dimension.
        mlp_dim: MLP embedding dimension.
        learning_rate: Optimizer learning rate.
        dropout_rate: Dropout rate.

    Returns:
        Compiled NeuralMatrixFactorization model.
    """
    model = NeuralMatrixFactorization(
        n_users=n_users,
        n_items=n_items,
        mf_dim=mf_dim,
        mlp_dim=mlp_dim,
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

    model.build_model_graph()
    model.summary()

    return model
