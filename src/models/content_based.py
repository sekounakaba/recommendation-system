"""
Content-Based Filtering Model.

Implements content-based recommendation using:
- TF-IDF vectorization for text features (title, description, tags)
- Pre-trained embeddings (Word2Vec / Sentence-BERT) for semantic similarity
- Categorical encoding for structured features (category, brand)
- Cosine similarity for item-to-item recommendations
- User profile building from interaction history

Author: Sekouna KABA
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import (
    LabelEncoder,
    MultiLabelBinarizer,
    Normalizer,
    StandardScaler,
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

logger = logging.getLogger(__name__)


class TextEncoder:
    """Encodes text content using TF-IDF and/or dense embeddings.

    Combines sparse TF-IDF representations with dense semantic embeddings
    to create a rich item content representation.
    """

    def __init__(
        self,
        max_features: int = 50000,
        ngram_range: Tuple[int, int] = (1, 3),
        min_df: int = 2,
        max_df: float = 0.95,
        embedding_dim: int = 256,
    ):
        """Initialize the text encoder.

        Args:
            max_features: Maximum number of TF-IDF features.
            ngram_range: Range of n-grams to extract.
            min_df: Minimum document frequency.
            max_df: Maximum document frequency.
            embedding_dim: Dimension for dense embeddings (if using).
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.embedding_dim = embedding_dim

        self.tfidf_title = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            analyzer="word",
            stop_words="english",
        )
        self.tfidf_description = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            analyzer="word",
            stop_words="english",
        )
        self.tfidf_tags = TfidfVectorizer(
            max_features=max_features // 2,
            ngram_range=(1, 2),
            min_df=1,
            max_df=1.0,
            analyzer="word",
        )

        self.tfidf_title_matrix: Optional[np.ndarray] = None
        self.tfidf_description_matrix: Optional[np.ndarray] = None
        self.tfidf_tags_matrix: Optional[np.ndarray] = None
        self.combined_matrix: Optional[np.ndarray] = None

        self.title_svd_components = 128
        self.desc_svd_components = 192
        self.tags_svd_components = 64

    def fit_transform(
        self,
        titles: List[str],
        descriptions: List[str],
        tags: List[List[str]],
    ) -> np.ndarray:
        """Fit TF-IDF vectorizers and transform text data.

        Args:
            titles: List of item titles.
            descriptions: List of item descriptions.
            tags: List of tag lists for each item.

        Returns:
            Combined content feature matrix (n_items, n_features).
        """
        logger.info("Fitting text encoders...")

        self.tfidf_title_matrix = self.tfidf_title.fit_transform(titles)
        logger.info(f"  Title TF-IDF: {self.tfidf_title_matrix.shape}")

        self.tfidf_description_matrix = self.tfidf_description.fit_transform(descriptions)
        logger.info(f"  Description TF-IDF: {self.tfidf_description_matrix.shape}")

        tags_text = [" ".join(t) for t in tags]
        self.tfidf_tags_matrix = self.tfidf_tags.fit_transform(tags_text)
        logger.info(f"  Tags TF-IDF: {self.tfidf_tags_matrix.shape}")

        # Dimensionality reduction for sparse matrices
        from sklearn.decomposition import TruncatedSVD

        svd_title = TruncatedSVD(n_components=min(self.title_svd_components, self.tfidf_title_matrix.shape[1] - 1), random_state=42)
        svd_desc = TruncatedSVD(n_components=min(self.desc_svd_components, self.tfidf_description_matrix.shape[1] - 1), random_state=42)
        svd_tags = TruncatedSVD(n_components=min(self.tags_svd_components, self.tfidf_tags_matrix.shape[1] - 1), random_state=42)

        title_dense = svd_title.fit_transform(self.tfidf_title_matrix)
        desc_dense = svd_desc.fit_transform(self.tfidf_description_matrix)
        tags_dense = svd_tags.fit_transform(self.tfidf_tags_matrix)

        self.combined_matrix = np.hstack([title_dense, desc_dense, tags_dense])
        logger.info(f"  Combined content matrix: {self.combined_matrix.shape}")

        # L2 normalize for cosine similarity
        normalizer = Normalizer(norm="l2")
        self.combined_matrix = normalizer.fit_transform(self.combined_matrix)

        return self.combined_matrix

    def get_similarity_matrix(self) -> np.ndarray:
        """Compute the full item-item cosine similarity matrix.

        Returns:
            Similarity matrix of shape (n_items, n_items).
        """
        if self.combined_matrix is None:
            raise RuntimeError("Must call fit_transform() first.")

        logger.info("Computing item-item similarity matrix...")
        sim_matrix = cosine_similarity(self.combined_matrix)
        return sim_matrix


class ContentEmbeddingModel(keras.Model):
    """Deep learning model for generating item content embeddings.

    Architecture:
        Text features ──► Embedding ──► Bi-LSTM ──┐
                                                 ├──► Concat ──► Dense ──► Embedding
        Categorical features ──► Embedding ───────┘
    """

    def __init__(
        self,
        vocab_size: int = 50000,
        embedding_dim: int = 128,
        lstm_units: int = 64,
        n_categories: int = 50,
        output_dim: int = 256,
        dense_layers: List[int] = None,
        dropout_rate: float = 0.3,
    ):
        """Initialize the content embedding model.

        Args:
            vocab_size: Size of the text vocabulary.
            embedding_dim: Dimension of word embeddings.
            lstm_units: Number of LSTM units.
            n_categories: Number of item categories.
            output_dim: Dimension of the output embedding.
            dense_layers: Sizes of dense layers before output.
            dropout_rate: Dropout rate.
        """
        super().__init__()
        self.output_dim = output_dim
        self.dense_layers = dense_layers or [256, 128]

        # Text processing branch
        self.text_embedding = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            mask_zero=True,
        )
        self.lstm = layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=False),
            name="text_lstm",
        )

        # Category processing branch
        self.category_embedding = layers.Embedding(
            input_dim=n_categories,
            output_dim=32,
        )
        self.category_dense = layers.Dense(32, activation="relu")

        # Combined processing
        self.combined_dense_layers = []
        input_dim = lstm_units * 2 + 32  # BiLSTM output + category
        for units in self.dense_layers:
            self.combined_dense_layers.append(
                layers.Dense(units, activation="relu")
            )
            self.combined_dense_layers.append(
                layers.BatchNormalization()
            )
            self.combined_dense_layers.append(
                layers.Dropout(dropout_rate)
            )

        # Output projection (L2-normalized)
        self.output_projection = layers.Dense(
            output_dim,
            activation="linear",
            name="content_embedding",
        )
        self.l2_normalization = layers.Lambda(
            lambda x: tf.math.l2_normalize(x, axis=1),
            name="l2_normalize",
        )

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        """Forward pass.

        Args:
            inputs: Dict with 'text_input' and 'category_input' tensors.
            training: Whether in training mode.

        Returns:
            L2-normalized embedding vectors.
        """
        text_input = inputs["text_input"]
        category_input = inputs["category_input"]

        # Text branch
        text_emb = self.text_embedding(text_input)
        text_features = self.lstm(text_emb)

        # Category branch
        cat_emb = self.category_embedding(category_input)
        cat_features = self.category_dense(cat_emb)
        cat_features = tf.squeeze(cat_features, axis=1)

        # Combine
        combined = tf.concat([text_features, cat_features], axis=-1)

        for layer in self.combined_dense_layers:
            combined = layer(combined, training=training)

        # Project to output embedding space and normalize
        embedding = self.output_projection(combined)
        return self.l2_normalization(embedding)


class ContentBasedRecommender:
    """Content-based recommender using item similarity and user profiles.

    Builds a user profile from their interaction history and recommends
    items similar to those the user has previously engaged with.

    Workflow:
        1. Encode all item content into a unified feature space
        2. Build user profiles as weighted averages of interacted items
        3. Score candidate items by similarity to user profile
        4. Apply diversity re-ranking to final recommendations
    """

    def __init__(
        self,
        n_items: int,
        embedding_dim: int = 256,
        diversity_penalty: float = 0.15,
        popularity_decay: float = 0.5,
    ):
        """Initialize the content-based recommender.

        Args:
            n_items: Total number of items.
            embedding_dim: Dimension of item content embeddings.
            diversity_penalty: Weight for intra-list diversity penalty.
            popularity_decay: Decay factor for popularity-based re-ranking.
        """
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.diversity_penalty = diversity_penalty
        self.popularity_decay = popularity_decay

        self.text_encoder = TextEncoder(embedding_dim=embedding_dim)
        self.embedding_model: Optional[ContentEmbeddingModel] = None
        self.item_embeddings: Optional[np.ndarray] = None
        self.similarity_matrix: Optional[np.ndarray] = None
        self.item_popularity: Optional[np.ndarray] = None

        # User profile cache
        self.user_profiles: Dict[int, np.ndarray] = {}

    def fit(
        self,
        item_metadata: List[Dict],
        interaction_matrix: Optional[np.ndarray] = None,
    ) -> None:
        """Build the content-based model from item metadata.

        Args:
            item_metadata: List of dicts with 'title', 'description', 'tags', 'category'.
            interaction_matrix: Optional user-item interaction matrix for computing popularity.
        """
        titles = [item.get("title", "") for item in item_metadata]
        descriptions = [item.get("description", "") for item in item_metadata]
        tags = [item.get("tags", []) for item in item_metadata]

        # Build content features
        self.text_encoder.fit_transform(titles, descriptions, tags)
        self.similarity_matrix = self.text_encoder.get_similarity_matrix()
        self.item_embeddings = self.text_encoder.combined_matrix

        # Compute item popularity scores
        if interaction_matrix is not None:
            self.item_popularity = np.array(interaction_matrix.sum(axis=0)).flatten()
            self.item_popularity = np.log1p(self.item_popularity)
            max_pop = self.item_popularity.max()
            if max_pop > 0:
                self.item_popularity /= max_pop
        else:
            self.item_popularity = np.ones(self.n_items) / self.n_items

        logger.info(f"Content-based recommender fitted: {self.n_items} items")

    def build_user_profile(
        self,
        user_idx: int,
        user_items: List[Tuple[int, float]],
    ) -> np.ndarray:
        """Build a user profile from their interaction history.

        The user profile is a weighted average of interacted item content vectors,
        weighted by interaction strength (rating or implicit signal).

        Args:
            user_idx: User index.
            user_items: List of (item_idx, score) interactions.

        Returns:
            User profile vector in item embedding space.
        """
        if self.item_embeddings is None:
            raise RuntimeError("Model must be fitted first.")

        if not user_items:
            # Cold-start: return the mean item embedding
            return np.mean(self.item_embeddings, axis=0)

        item_indices = np.array([idx for idx, _ in user_items])
        weights = np.array([score for _, score in user_items])
        weights = weights / weights.sum()

        profile = np.average(self.item_embeddings[item_indices], axis=0, weights=weights)

        # L2 normalize
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile /= norm

        self.user_profiles[user_idx] = profile
        return profile

    def recommend(
        self,
        user_idx: int,
        user_items: List[Tuple[int, float]],
        n: int = 10,
        exclude_items: Optional[set] = None,
        apply_diversity: bool = True,
    ) -> List[Tuple[int, float]]:
        """Generate content-based recommendations for a user.

        Args:
            user_idx: User index.
            user_items: User's interaction history.
            n: Number of recommendations.
            exclude_items: Items to exclude.
            apply_diversity: Whether to apply diversity re-ranking.

        Returns:
            List of (item_idx, score) tuples.
        """
        if self.item_embeddings is None:
            raise RuntimeError("Model must be fitted first.")

        # Build user profile
        profile = self.build_user_profile(user_idx, user_items)

        # Compute similarity to all items
        similarities = np.dot(self.item_embeddings, profile)

        # Apply popularity decay to penalize overly popular items
        adjusted_scores = similarities * (1 - self.diversity_penalty * self.item_popularity)

        # Exclude interacted items
        if exclude_items:
            exclude_mask = np.ones(self.n_items, dtype=bool)
            exclude_mask[list(exclude_items)] = False
            adjusted_scores[~exclude_mask] = -np.inf

        if apply_diversity:
            return self._diversity_rerank(adjusted_scores, n, exclude_items)
        else:
            top_indices = np.argsort(adjusted_scores)[::-1][:n]
            return [(int(idx), float(adjusted_scores[idx])) for idx in top_indices]

    def _diversity_rerank(
        self,
        scores: np.ndarray,
        n: int,
        exclude_items: Optional[set] = None,
    ) -> List[Tuple[int, float]]:
        """Re-rank recommendations using Maximal Marginal Relevance (MMR).

        MMR balances relevance and diversity:
            MMR = λ * sim(item, profile) - (1-λ) * max(sim(item, selected))

        Args:
            scores: Pre-computed relevance scores.
            n: Number of items to select.
            exclude_items: Items to exclude.

        Returns:
            Diversified list of (item_idx, score) tuples.
        """
        if self.similarity_matrix is None:
            raise RuntimeError("Similarity matrix not computed.")

        lambda_factor = 1 - self.diversity_penalty
        selected = []
        remaining = set(range(self.n_items))

        if exclude_items:
            remaining -= exclude_items

        for _ in range(min(n, len(remaining))):
            best_item = None
            best_mmr = -np.inf

            for item_idx in remaining:
                relevance = scores[item_idx]
                if not selected:
                    diversity_penalty = 0
                else:
                    # Max similarity to already selected items
                    max_sim = max(
                        self.similarity_matrix[item_idx, sel] for sel in selected
                    )
                    diversity_penalty = max_sim

                mmr = lambda_factor * relevance - (1 - lambda_factor) * diversity_penalty

                if mmr > best_mmr:
                    best_mmr = mmr
                    best_item = item_idx

            if best_item is not None:
                selected.append(best_item)
                remaining.discard(best_item)

        return [(int(idx), float(scores[idx])) for idx in selected]

    def get_similar_items(
        self,
        item_idx: int,
        n: int = 10,
    ) -> List[Tuple[int, float]]:
        """Find items most similar to a given item.

        Args:
            item_idx: Index of the reference item.
            n: Number of similar items to return.

        Returns:
            List of (item_idx, similarity_score) tuples.
        """
        if self.similarity_matrix is None:
            raise RuntimeError("Similarity matrix not computed.")

        similarities = self.similarity_matrix[item_idx].copy()
        similarities[item_idx] = -1  # Exclude self

        top_indices = np.argsort(similarities)[::-1][:n]
        return [(int(idx), float(similarities[idx])) for idx in top_indices]

    def save(self, path: str) -> None:
        """Save the content-based model to disk."""
        os.makedirs(path, exist_ok=True)
        np.savez(
            os.path.join(path, "cb_model.npz"),
            item_embeddings=self.item_embeddings,
            similarity_matrix=self.similarity_matrix,
            item_popularity=self.item_popularity,
            n_items=self.n_items,
        )
        logger.info(f"Content-based model saved to {path}")

    def load(self, path: str) -> None:
        """Load the content-based model from disk."""
        data = np.load(os.path.join(path, "cb_model.npz"), allow_pickle=True)
        self.item_embeddings = data["item_embeddings"]
        self.similarity_matrix = data["similarity_matrix"]
        self.item_popularity = data["item_popularity"]
        self.n_items = int(data["n_items"])
        logger.info(f"Content-based model loaded from {path}")
