"""
Hybrid Recommender — Weighted Ensemble of Collaborative, Content-Based, and Neural models.

Combines predictions from three recommendation approaches using adaptive weighting:
    score = α * CF_score + β * CB_score + γ * NN_score

Features:
- Adaptive weight optimization based on validation performance
- Score normalization across heterogeneous model outputs
- Fallback strategy for cold-start users
- Diversity and novelty re-ranking
- Confidence-weighted ensemble

Author: Sekouna KABA
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.models.collaborative_filtering import (
    MatrixFactorization,
    NeuralMatrixFactorization,
)
from src.models.content_based import ContentBasedRecommender
from src.models.neural_recommender import NeuralRecommender

logger = logging.getLogger(__name__)


class ScoreNormalizer:
    """Normalizes scores from different models to a common scale [0, 1].

    Supports multiple normalization strategies:
    - min_max: Scale to [0, 1] range
    - z_score: Standardize to zero mean and unit variance, then clip
    - rank: Convert scores to percentile ranks
    - sigmoid: Apply sigmoid transformation
    """

    def __init__(self, method: str = "min_max"):
        """Initialize the score normalizer.

        Args:
            method: Normalization method ('min_max', 'z_score', 'rank', 'sigmoid').
        """
        self.method = method
        self._stats: Dict[str, Dict[str, float]] = {}

    def fit(self, scores_dict: Dict[str, np.ndarray]) -> None:
        """Compute normalization statistics for each model.

        Args:
            scores_dict: Dict mapping model name to array of scores.
        """
        for name, scores in scores_dict.items():
            self._stats[name] = {
                "min": float(np.min(scores)),
                "max": float(np.max(scores)),
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)) + 1e-10,
            }

    def normalize(self, model_name: str, scores: np.ndarray) -> np.ndarray:
        """Normalize scores for a given model.

        Args:
            model_name: Name of the model.
            scores: Raw scores array.

        Returns:
            Normalized scores in [0, 1] range.
        """
        if model_name not in self._stats:
            logger.warning(f"No stats for {model_name}, using raw scores")
            return np.clip(scores, 0, 1)

        stats = self._stats[model_name]

        if self.method == "min_max":
            denom = stats["max"] - stats["min"]
            if denom < 1e-10:
                return np.ones_like(scores) * 0.5
            normalized = (scores - stats["min"]) / denom

        elif self.method == "z_score":
            normalized = (scores - stats["mean"]) / stats["std"]
            normalized = 1 / (1 + np.exp(-normalized))  # Sigmoid

        elif self.method == "rank":
            normalized = np.argsort(np.argsort(scores)).astype(float)
            normalized /= len(scores)

        elif self.method == "sigmoid":
            normalized = 1 / (1 + np.exp(-scores))

        else:
            normalized = np.clip(scores, 0, 1)

        return np.clip(normalized, 0.0, 1.0)

    def save(self, path: str) -> None:
        """Save normalization statistics."""
        import json
        with open(path, "w") as f:
            json.dump({"method": self.method, "stats": self._stats}, f, indent=2)

    def load(self, path: str) -> None:
        """Load normalization statistics."""
        import json
        with open(path, "r") as f:
            data = json.load(f)
        self.method = data["method"]
        self._stats = data["stats"]


class HybridRecommender:
    """Hybrid recommender combining Collaborative, Content-Based, and Neural approaches.

    The ensemble uses weighted score fusion with optional re-ranking for diversity
    and novelty. Weights can be statically configured or adaptively optimized.

    Architecture:
        ┌──────────────────┐
        │ User Context     │
        │ (ID, history)    │
        └────────┬─────────┘
                 │
        ┌────────▼─────────┐
        │ Cold Start Check │──── Cold ──► Content-Based Only
        └────────┬─────────┘
                 │ Warm
        ┌────────▼──────────────────────────────────────┐
        │                 PARALLEL                       │
        │  ┌────────────┐ ┌──────────────┐ ┌─────────┐ │
        │  │ Collab.    │ │ Content-     │ │ Neural  │ │
        │  │ Filtering  │ │ Based        │ │ Rec.    │ │
        │  │ (score_cf) │ │ (score_cb)   │ │ (score_nn)│ │
        │  └─────┬──────┘ └──────┬───────┘ └────┬────┘ │
        └────────┼───────────────┼──────────────┼──────┘
                 │               │              │
        ┌────────▼───────────────▼──────────────▼──────┐
        │         Score Normalization                    │
        │  (min_max / z_score / rank / sigmoid)         │
        └────────────────────┬──────────────────────────┘
                             │
        ┌────────────────────▼──────────────────────────┐
        │         Weighted Fusion                        │
        │  score = α·cf + β·cb + γ·nn                   │
        └────────────────────┬──────────────────────────┘
                             │
        ┌────────────────────▼──────────────────────────┐
        │         Re-Ranking                             │
        │  (MMR diversity + novelty boost)               │
        └───────────────────────────────────────────────┘
    """

    def __init__(
        self,
        weight_collaborative: float = 0.40,
        weight_content_based: float = 0.35,
        weight_neural: float = 0.25,
        cold_start_threshold: int = 3,
        diversity_penalty: float = 0.15,
        novelty_boost: float = 0.10,
        normalization_method: str = "min_max",
        n_items: int = 45000,
    ):
        """Initialize the hybrid recommender.

        Args:
            weight_collaborative: Weight for collaborative filtering scores.
            weight_content_based: Weight for content-based scores.
            weight_neural: Weight for neural network scores.
            cold_start_threshold: Minimum interactions for using all models.
            diversity_penalty: Penalty for intra-list similarity in re-ranking.
            novelty_boost: Boost factor for less popular items.
            normalization_method: Score normalization strategy.
            n_items: Total number of items in the catalog.
        """
        self.weight_cf = weight_collaborative
        self.weight_cb = weight_content_based
        self.weight_nn = weight_neural
        self.cold_start_threshold = cold_start_threshold
        self.diversity_penalty = diversity_penalty
        self.novelty_boost = novelty_boost
        self.n_items = n_items

        # Validate weights sum to ~1
        total = weight_collaborative + weight_content_based + weight_neural
        if abs(total - 1.0) > 0.05:
            logger.warning(
                f"Ensemble weights sum to {total:.2f}, normalizing to 1.0"
            )
            self.weight_cf /= total
            self.weight_cb /= total
            self.weight_nn /= total

        # Model instances
        self.cf_model: Optional[MatrixFactorization] = None
        self.neuMF_model: Optional[NeuralMatrixFactorization] = None
        self.cb_model: Optional[ContentBasedRecommender] = None
        self.nn_model: Optional[NeuralRecommender] = None

        self.normalizer = ScoreNormalizer(method=normalization_method)

        # Stats tracking
        self._recommendation_count = 0
        self._source_distribution: Dict[str, int] = {}

    def set_cf_model(self, model: Any) -> None:
        """Set the collaborative filtering model."""
        self.cf_model = model
        logger.info("Collaborative filtering model set")

    def set_cb_model(self, model: Any) -> None:
        """Set the content-based model."""
        self.cb_model = model
        logger.info("Content-based model set")

    def set_nn_model(self, model: Any) -> None:
        """Set the neural recommender model."""
        self.nn_model = model
        logger.info("Neural recommender model set")

    def is_cold_start(self, n_interactions: int) -> bool:
        """Check if a user is in cold-start state.

        Args:
            n_interactions: Number of user interactions.

        Returns:
            True if user is in cold-start state.
        """
        return n_interactions < self.cold_start_threshold

    def _normalize_weights(self, available_models: List[str]) -> Dict[str, float]:
        """Adjust weights based on available models.

        If some models are unavailable (e.g., cold start), redistribute
        weights proportionally to the available ones.

        Args:
            available_models: List of available model names.

        Returns:
            Dictionary of adjusted weights.
        """
        weight_map = {
            "collaborative": self.weight_cf,
            "content_based": self.weight_cb,
            "neural": self.weight_nn,
        }

        total = sum(weight_map[m] for m in available_models)
        if total < 1e-10:
            # Fallback: equal weights
            return {m: 1.0 / len(available_models) for m in available_models}

        return {m: weight_map[m] / total for m in available_models}

    def recommend(
        self,
        user_idx: int,
        user_items: List[Tuple[int, float]],
        user_sequence: Optional[np.ndarray] = None,
        candidate_items: Optional[np.ndarray] = None,
        n: int = 10,
        exclude_items: Optional[set] = None,
    ) -> List[Dict[str, Any]]:
        """Generate hybrid recommendations for a user.

        Args:
            user_idx: User index.
            user_items: User's interaction history [(item_idx, score), ...].
            user_sequence: Optional item sequence for neural model.
            candidate_items: Optional candidate item pool. Defaults to all items.
            n: Number of recommendations.
            exclude_items: Items to exclude (e.g., already interacted).

        Returns:
            List of recommendation dicts with item_id, score, source, explanation.
        """
        if exclude_items is None:
            exclude_items = set(idx for idx, _ in user_items)

        self._recommendation_count += 1
        cold_start = self.is_cold_start(len(user_items))

        if candidate_items is None:
            candidate_items = np.arange(self.n_items)
        else:
            candidate_items = np.array(candidate_items)

        # Remove excluded items from candidates
        mask = np.ones(len(candidate_items), dtype=bool)
        for excl in exclude_items:
            mask &= (candidate_items != excl)
        candidate_items = candidate_items[mask]

        if len(candidate_items) == 0:
            return []

        # ─── Collect individual model scores ───────────────────
        raw_scores: Dict[str, np.ndarray] = {}
        available_models = []

        # Collaborative Filtering
        if not cold_start and self.cf_model is not None:
            try:
                cf_scores = self.cf_model.predict(user_idx, candidate_items)
                raw_scores["collaborative"] = cf_scores
                available_models.append("collaborative")
            except Exception as e:
                logger.warning(f"CF model failed: {e}")

        # Content-Based (always available)
        if self.cb_model is not None:
            try:
                cb_recs = self.cb_model.recommend(
                    user_idx, user_items, n=len(candidate_items),
                    exclude_items=exclude_items, apply_diversity=False,
                )
                cb_scores = np.zeros(len(candidate_items))
                cb_item_map = {idx: score for idx, score in cb_recs}
                for i, item in enumerate(candidate_items):
                    cb_scores[i] = cb_item_map.get(int(item), 0.0)
                raw_scores["content_based"] = cb_scores
                available_models.append("content_based")
            except Exception as e:
                logger.warning(f"CB model failed: {e}")

        # Neural Recommender
        if not cold_start and self.nn_model is not None and user_sequence is not None:
            try:
                nn_recs = self.nn_model.predict_top_k(
                    user_idx, user_sequence, candidate_items, k=len(candidate_items)
                )
                nn_scores = np.zeros(len(candidate_items))
                nn_item_map = {idx: score for idx, score in nn_recs}
                for i, item in enumerate(candidate_items):
                    nn_scores[i] = nn_item_map.get(int(item), 0.0)
                raw_scores["neural"] = nn_scores
                available_models.append("neural")
            except Exception as e:
                logger.warning(f"NN model failed: {e}")

        if not available_models:
            logger.error("No models available for recommendation")
            return []

        # ─── Normalize scores ──────────────────────────────────
        if len(self.normalizer._stats) > 0:
            for model_name, scores in raw_scores.items():
                raw_scores[model_name] = self.normalizer.normalize(model_name, scores)
        else:
            for model_name in raw_scores:
                raw_scores[model_name] = np.clip(raw_scores[model_name], 0, 1)

        # ─── Weighted ensemble ─────────────────────────────────
        weights = self._normalize_weights(available_models)
        ensemble_scores = np.zeros(len(candidate_items))

        for model_name, score_arr in raw_scores.items():
            ensemble_scores += weights[model_name] * score_arr

        # ─── Novelty boost ─────────────────────────────────────
        if self.cb_model is not None and self.cb_model.item_popularity is not None:
            popularity = self.cb_model.item_popularity[candidate_items]
            novelty_factor = 1.0 - popularity  # Less popular = higher novelty
            ensemble_scores += self.novelty_boost * novelty_factor

        # ─── Select top-N ─────────────────────────────────────
        top_k = min(n, len(ensemble_scores))
        sorted_indices = np.argsort(ensemble_scores)[::-1][:top_k]

        # ─── Build recommendations ─────────────────────────────
        recommendations = []
        for idx in sorted_indices:
            item_id = int(candidate_items[idx])
            score = float(ensemble_scores[idx])

            # Determine dominant source
            sources = {m: float(raw_scores[m][idx]) for m in raw_scores}
            dominant_source = max(sources, key=sources.get)
            source_labels = {
                "collaborative": "collaborative",
                "content_based": "content-based",
                "neural": "neural",
            }

            # Generate explanation
            explanation_parts = []
            for model_name, model_score in sources.items():
                label = source_labels.get(model_name, model_name)
                explanation_parts.append(f"{label}: {model_score:.3f}")
            explanation = "Recommandé par ensemble hybride (" + ", ".join(explanation_parts) + ")"

            if cold_start:
                explanation = f"[Cold-start] {explanation}"

            recommendations.append({
                "item_id": str(item_id),
                "score": round(score, 4),
                "source": dominant_source if not cold_start else "content_based",
                "explanation": explanation,
                "confidence": round(score, 4),
                "model_weights": {k: round(v, 3) for k, v in weights.items()},
            })

            self._source_distribution[dominant_source] = (
                self._source_distribution.get(dominant_source, 0) + 1
            )

        return recommendations

    def fit_normalizer(
        self,
        users_sample: List[int],
        user_items_map: Dict[int, List[Tuple[int, float]]],
        candidate_items: np.ndarray,
    ) -> None:
        """Fit the score normalizer on a sample of predictions.

        Args:
            users_sample: Sample of user indices.
            user_items_map: Dict mapping user index to interaction history.
            candidate_items: Candidate item array.
        """
        all_cf_scores = []
        all_cb_scores = []
        all_nn_scores = []

        for user_idx in users_sample[:100]:  # Limit sample size
            user_items = user_items_map.get(user_idx, [])

            if self.cf_model is not None and len(user_items) >= self.cold_start_threshold:
                try:
                    cf = self.cf_model.predict(user_idx, candidate_items)
                    all_cf_scores.append(cf)
                except Exception:
                    pass

            if self.cb_model is not None:
                try:
                    cb_recs = self.cb_model.recommend(
                        user_idx, user_items, n=len(candidate_items),
                        apply_diversity=False,
                    )
                    cb_scores = np.zeros(len(candidate_items))
                    cb_item_map = {idx: score for idx, score in cb_recs}
                    for i, item in enumerate(candidate_items):
                        cb_scores[i] = cb_item_map.get(int(item), 0.0)
                    all_cb_scores.append(cb_scores)
                except Exception:
                    pass

        scores_dict = {}
        if all_cf_scores:
            scores_dict["collaborative"] = np.concatenate(all_cf_scores)
        if all_cb_scores:
            scores_dict["content_based"] = np.concatenate(all_cb_scores)
        if all_nn_scores:
            scores_dict["neural"] = np.concatenate(all_nn_scores)

        if scores_dict:
            self.normalizer.fit(scores_dict)
            logger.info(f"Normalizer fitted on {len(scores_dict)} models")

    def get_stats(self) -> Dict[str, Any]:
        """Get recommendation statistics.

        Returns:
            Dictionary with recommendation count and source distribution.
        """
        return {
            "total_recommendations": self._recommendation_count,
            "source_distribution": dict(self._source_distribution),
            "weights": {
                "collaborative": self.weight_cf,
                "content_based": self.weight_cb,
                "neural": self.weight_nn,
            },
        }

    def save(self, path: str) -> None:
        """Save the hybrid recommender configuration."""
        os.makedirs(path, exist_ok=True)
        self.normalizer.save(os.path.join(path, "normalizer.json"))
        logger.info(f"Hybrid recommender config saved to {path}")

    def load(self, path: str) -> None:
        """Load the hybrid recommender configuration."""
        self.normalizer.load(os.path.join(path, "normalizer.json"))
        logger.info(f"Hybrid recommender config loaded from {path}")
