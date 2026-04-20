"""
Model Evaluation — Comprehensive metrics for recommendation systems.

Implements standard recommendation quality metrics:
- Precision@k: Fraction of recommended items that are relevant
- Recall@k: Fraction of relevant items that are recommended
- NDCG@k: Normalized Discounted Cumulative Gain
- Hit Rate@k: Whether at least one relevant item appears in top-k
- Coverage: Fraction of items catalog that is recommended
- Diversity: Intra-List Similarity (ILS)
- Novelty: Average inverse popularity of recommended items
- MRR: Mean Reciprocal Rank

Author: Sekouna KABA
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive evaluator for recommendation models.

    Provides evaluation methods for each model type in the hybrid system,
    computing a standard set of recommendation quality metrics.
    """

    def __init__(self, k_values: List[int] = None):
        """Initialize the evaluator.

        Args:
            k_values: List of k values for @k metrics. Defaults to [5, 10, 20].
        """
        self.k_values = k_values or [5, 10, 20]

    def precision_at_k(
        self,
        recommended: List[int],
        relevant: Set[int],
        k: int,
    ) -> float:
        """Compute Precision@k.

        Precision@k = |Recommended ∩ Relevant ∩ Top-k| / k

        Args:
            recommended: Ordered list of recommended item indices.
            relevant: Set of relevant item indices.
            k: Cut-off rank.

        Returns:
            Precision score in [0, 1].
        """
        if k <= 0 or not recommended:
            return 0.0

        top_k = set(recommended[:k])
        hits = len(top_k & relevant)
        return hits / k

    def recall_at_k(
        self,
        recommended: List[int],
        relevant: Set[int],
        k: int,
    ) -> float:
        """Compute Recall@k.

        Recall@k = |Recommended ∩ Relevant ∩ Top-k| / |Relevant|

        Args:
            recommended: Ordered list of recommended item indices.
            relevant: Set of relevant item indices.
            k: Cut-off rank.

        Returns:
            Recall score in [0, 1].
        """
        if not relevant or k <= 0 or not recommended:
            return 0.0

        top_k = set(recommended[:k])
        hits = len(top_k & relevant)
        return hits / len(relevant)

    def ndcg_at_k(
        self,
        recommended: List[int],
        relevant: Set[int],
        relevance_scores: Optional[Dict[int, float]] = None,
        k: int,
    ) -> float:
        """Compute Normalized Discounted Cumulative Gain at k.

        NDCG@k = DCG@k / IDCG@k

        where:
            DCG@k = Σ (2^rel - 1) / log2(i + 1) for i in 1..k
            IDCG@k = DCG of the ideal ranking

        Args:
            recommended: Ordered list of recommended item indices.
            relevant: Set of relevant item indices.
            relevance_scores: Optional dict mapping item to relevance grade.
            k: Cut-off rank.

        Returns:
            NDCG score in [0, 1].
        """
        if k <= 0 or not recommended:
            return 0.0

        relevance_scores = relevance_scores or {}
        top_k = recommended[:k]

        # DCG
        dcg = 0.0
        for i, item in enumerate(top_k):
            rel = relevance_scores.get(item, 1.0 if item in relevant else 0.0)
            dcg += (2 ** rel - 1) / np.log2(i + 2)  # i+2 because i is 0-indexed

        # IDCG: ideal ranking has all relevant items first
        ideal_rels = sorted(
            [relevance_scores.get(item, 1.0) for item in relevant],
            reverse=True,
        )[:k]

        idcg = 0.0
        for i, rel in enumerate(ideal_rels):
            idcg += (2 ** rel - 1) / np.log2(i + 2)

        return dcg / idcg if idcg > 0 else 0.0

    def hit_rate_at_k(
        self,
        recommended: List[int],
        relevant: Set[int],
        k: int,
    ) -> float:
        """Compute Hit Rate@k.

        HR@k = 1 if any item in Top-k is relevant, else 0.

        Args:
            recommended: Ordered list of recommended item indices.
            relevant: Set of relevant item indices.
            k: Cut-off rank.

        Returns:
            Binary hit indicator.
        """
        if k <= 0 or not recommended or not relevant:
            return 0.0

        top_k = set(recommended[:k])
        return 1.0 if len(top_k & relevant) > 0 else 0.0

    def mrr(self, recommended: List[int], relevant: Set[int]) -> float:
        """Compute Mean Reciprocal Rank.

        MRR = 1 / rank_of_first_relevant_item

        Args:
            recommended: Ordered list of recommended item indices.
            relevant: Set of relevant item indices.

        Returns:
            Reciprocal rank or 0 if no relevant item found.
        """
        for i, item in enumerate(recommended):
            if item in relevant:
                return 1.0 / (i + 1)
        return 0.0

    def coverage(
        self,
        all_recommendations: List[List[int]],
        n_items: int,
    ) -> float:
        """Compute Catalog Coverage.

        Coverage = |∪ all recommended items| / |catalog|

        Args:
            all_recommendations: List of recommendation lists.
            n_items: Total number of items in the catalog.

        Returns:
            Coverage fraction in [0, 1].
        """
        recommended_items = set()
        for recs in all_recommendations:
            recommended_items.update(recs)

        return len(recommended_items) / n_items if n_items > 0 else 0.0

    def diversity(
        self,
        all_recommendations: List[List[int]],
        similarity_matrix: Optional[np.ndarray] = None,
    ) -> float:
        """Compute Intra-List Similarity (diversity metric).

        Diversity = 1 - ILS where ILS = avg pairwise similarity within lists.

        Args:
            all_recommendations: List of recommendation lists.
            similarity_matrix: Optional item-item similarity matrix.

        Returns:
            Diversity score in [0, 1]. Higher = more diverse.
        """
        if not all_recommendations or similarity_matrix is None:
            return 0.0

        ils_scores = []
        for recs in all_recommendations:
            if len(recs) < 2:
                continue

            similarity_sum = 0.0
            pair_count = 0

            for i in range(len(recs)):
                for j in range(i + 1, len(recs)):
                    if recs[i] < similarity_matrix.shape[0] and recs[j] < similarity_matrix.shape[1]:
                        sim = similarity_matrix[recs[i], recs[j]]
                        similarity_sum += sim
                        pair_count += 1

            if pair_count > 0:
                ils_scores.append(similarity_sum / pair_count)

        avg_ils = np.mean(ils_scores) if ils_scores else 0.0
        return 1.0 - avg_ils

    def novelty(
        self,
        all_recommendations: List[List[int]],
        item_popularity: np.ndarray,
    ) -> float:
        """Compute Average Novelty of recommendations.

        Novelty = avg(-log2(P(i))) where P(i) is item i's popularity.

        Args:
            all_recommendations: List of recommendation lists.
            item_popularity: Array of item popularity scores.

        Returns:
            Average novelty score.
        """
        # Normalize popularity to probability distribution
        pop_sum = item_popularity.sum()
        if pop_sum > 0:
            item_prob = item_popularity / pop_sum
        else:
            return 0.0

        novelty_scores = []
        for recs in all_recommendations:
            for item in recs:
                if item < len(item_prob) and item_prob[item] > 0:
                    novelty_scores.append(-np.log2(item_prob[item]))

        return float(np.mean(novelty_scores)) if novelty_scores else 0.0

    def _build_user_test_data(
        self,
        test_interactions: np.ndarray,
    ) -> Dict[int, Tuple[Set[int], np.ndarray]]:
        """Build user-level test data from interactions.

        Args:
            test_interactions: Test set interaction array.

        Returns:
            Dict mapping user_idx to (relevant_items_set, item_array).
        """
        user_data = {}
        for row in test_interactions:
            user_idx = int(row[0])
            item_idx = int(row[1])
            user_data.setdefault(user_idx, set()).add(item_idx)
        return user_data

    def evaluate_cf(
        self,
        model: Any,
        test_interactions: np.ndarray,
        n_items: int,
        k: int = 10,
    ) -> Dict[str, float]:
        """Evaluate Collaborative Filtering model.

        Args:
            model: Trained MatrixFactorization model.
            test_interactions: Test interaction array.
            n_items: Total number of items.
            k: Cut-off rank.

        Returns:
            Dictionary of evaluation metrics.
        """
        user_data = self._build_user_test_data(test_interactions)
        all_metrics = {f"precision_at_{k}": [], f"recall_at_{k}": [],
                       f"ndcg_at_{k}": [], f"hit_rate_at_{k}": [],
                       f"mrr": []}
        all_recs = []

        for user_idx, relevant in user_data.items():
            recommended = model.recommend(
                user_idx, n=k, exclude_items=relevant
            )
            rec_items = [item for item, _ in recommended]

            all_metrics[f"precision_at_{k}"].append(
                self.precision_at_k(rec_items, relevant, k)
            )
            all_metrics[f"recall_at_{k}"].append(
                self.recall_at_k(rec_items, relevant, k)
            )
            all_metrics[f"ndcg_at_{k}"].append(
                self.ndcg_at_k(rec_items, relevant, k=k)
            )
            all_metrics[f"hit_rate_at_{k}"].append(
                self.hit_rate_at_k(rec_items, relevant, k)
            )
            all_metrics["mrr"].append(self.mrr(rec_items, relevant))
            all_recs.append(rec_items)

        # Aggregate metrics
        results = {}
        for metric_name, values in all_metrics.items():
            if values:
                results[metric_name] = float(np.mean(values))

        results["coverage"] = self.coverage(all_recs, n_items)

        logger.info(f"  CF Evaluation: P@{k}={results.get(f'precision_at_{k}', 0):.4f}, "
                     f"NDCG@{k}={results.get(f'ndcg_at_{k}', 0):.4f}")

        return results

    def evaluate_cb(
        self,
        model: Any,
        test_interactions: np.ndarray,
        k: int = 10,
    ) -> Dict[str, float]:
        """Evaluate Content-Based model.

        Args:
            model: Trained ContentBasedRecommender model.
            test_interactions: Test interaction array.
            k: Cut-off rank.

        Returns:
            Dictionary of evaluation metrics.
        """
        user_data = self._build_user_test_data(test_interactions)
        all_metrics = {f"precision_at_{k}": [], f"recall_at_{k}": [],
                       f"ndcg_at_{k}": [], f"hit_rate_at_{k}": []}
        all_recs = []

        for user_idx, relevant in user_data.items():
            # Use a subset of user items as history
            user_items = [(item, 1.0) for item in relevant]
            recommended = model.recommend(
                user_idx, user_items, n=k,
                exclude_items=relevant, apply_diversity=False,
            )
            rec_items = [item for item, _ in recommended]

            all_metrics[f"precision_at_{k}"].append(
                self.precision_at_k(rec_items, relevant, k)
            )
            all_metrics[f"recall_at_{k}"].append(
                self.recall_at_k(rec_items, relevant, k)
            )
            all_metrics[f"ndcg_at_{k}"].append(
                self.ndcg_at_k(rec_items, relevant, k=k)
            )
            all_metrics[f"hit_rate_at_{k}"].append(
                self.hit_rate_at_k(rec_items, relevant, k)
            )
            all_recs.append(rec_items)

        results = {}
        for metric_name, values in all_metrics.items():
            if values:
                results[metric_name] = float(np.mean(values))

        if model.item_embeddings is not None:
            results["coverage"] = self.coverage(all_recs, model.n_items)

        logger.info(f"  CB Evaluation: P@{k}={results.get(f'precision_at_{k}', 0):.4f}, "
                     f"NDCG@{k}={results.get(f'ndcg_at_{k}', 0):.4f}")

        return results

    def evaluate_nn(
        self,
        model: Any,
        test_interactions: np.ndarray,
        max_seq_length: int = 50,
        k: int = 10,
    ) -> Dict[str, float]:
        """Evaluate Neural Recommender model.

        Args:
            model: Trained NeuralRecommender model.
            test_interactions: Test interaction array.
            max_seq_length: Maximum sequence length.
            k: Cut-off rank.

        Returns:
            Dictionary of evaluation metrics.
        """
        user_data = self._build_user_test_data(test_interactions)
        all_metrics = {f"precision_at_{k}": [], f"recall_at_{k}": [],
                       f"ndcg_at_{k}": [], f"hit_rate_at_{k}": []}

        for user_idx, relevant in user_data.items():
            # Build sequence from relevant items (simulate history)
            seq_items = list(relevant)[:max_seq_length]
            sequence = np.array([0] * (max_seq_length - len(seq_items)) + seq_items)

            candidates = np.array(list(relevant))
            recommended = model.predict_top_k(
                user_idx, sequence, candidates, k=k
            )
            rec_items = [item for item, _ in recommended]

            all_metrics[f"precision_at_{k}"].append(
                self.precision_at_k(rec_items, relevant, k)
            )
            all_metrics[f"recall_at_{k}"].append(
                self.recall_at_k(rec_items, relevant, k)
            )
            all_metrics[f"ndcg_at_{k}"].append(
                self.ndcg_at_k(rec_items, relevant, k=k)
            )
            all_metrics[f"hit_rate_at_{k}"].append(
                self.hit_rate_at_k(rec_items, relevant, k)
            )

        results = {}
        for metric_name, values in all_metrics.items():
            if values:
                results[metric_name] = float(np.mean(values))

        logger.info(f"  NN Evaluation: P@{k}={results.get(f'precision_at_{k}', 0):.4f}, "
                     f"NDCG@{k}={results.get(f'ndcg_at_{k}', 0):.4f}")

        return results

    def evaluate_hybrid(
        self,
        model: Any,
        test_interactions: np.ndarray,
        max_seq_length: int = 50,
        k: int = 10,
    ) -> Dict[str, float]:
        """Evaluate Hybrid Recommender model.

        Args:
            model: Trained HybridRecommender model.
            test_interactions: Test interaction array.
            max_seq_length: Maximum sequence length.
            k: Cut-off rank.

        Returns:
            Dictionary of evaluation metrics.
        """
        user_data = self._build_user_test_data(test_interactions)
        all_metrics = {f"precision_at_{k}": [], f"recall_at_{k}": [],
                       f"ndcg_at_{k}": [], f"hit_rate_at_{k}": []}
        all_recs = []

        for user_idx, relevant in user_data.items():
            user_items = [(item, 1.0) for item in relevant]
            seq_items = list(relevant)[:max_seq_length]
            sequence = np.array([0] * (max_seq_length - len(seq_items)) + seq_items)

            recs = model.recommend(
                user_idx=user_idx,
                user_items=user_items,
                user_sequence=sequence,
                n=k,
                exclude_items=relevant,
            )
            rec_items = [int(r["item_id"]) for r in recs]

            all_metrics[f"precision_at_{k}"].append(
                self.precision_at_k(rec_items, relevant, k)
            )
            all_metrics[f"recall_at_{k}"].append(
                self.recall_at_k(rec_items, relevant, k)
            )
            all_metrics[f"ndcg_at_{k}"].append(
                self.ndcg_at_k(rec_items, relevant, k=k)
            )
            all_metrics[f"hit_rate_at_{k}"].append(
                self.hit_rate_at_k(rec_items, relevant, k)
            )
            all_recs.append(rec_items)

        results = {}
        for metric_name, values in all_metrics.items():
            if values:
                results[metric_name] = float(np.mean(values))

        results["coverage"] = self.coverage(all_recs, model.n_items)

        logger.info(f"  Hybrid Evaluation: P@{k}={results.get(f'precision_at_{k}', 0):.4f}, "
                     f"NDCG@{k}={results.get(f'ndcg_at_{k}', 0):.4f}")

        return results

    def generate_report(
        self,
        results: Dict[str, Dict[str, float]],
        output_path: Optional[str] = None,
    ) -> str:
        """Generate a formatted evaluation report.

        Args:
            results: Dictionary of model evaluation results.
            output_path: Optional path to save the report.

        Returns:
            Formatted report string.
        """
        report_lines = [
            "=" * 70,
            "RECOMMENDATION SYSTEM EVALUATION REPORT",
            "=" * 70,
            "",
        ]

        model_labels = {
            "cf": "Collaborative Filtering",
            "cb": "Content-Based",
            "nn": "Neural Recommender",
            "hybrid": "Hybrid Ensemble",
        }

        # Table header
        report_lines.append(
            f"{'Model':<30} {'Metric':<25} {'Value':<15}"
        )
        report_lines.append("-" * 70)

        for model_key, model_results in results.items():
            label = model_labels.get(model_key, model_key)
            for metric_name, value in model_results.items():
                if isinstance(value, float):
                    report_lines.append(
                        f"{label:<30} {metric_name:<25} {value:<15.4f}"
                    )

        report_lines.append("")
        report_lines.append("=" * 70)

        report = "\n".join(report_lines)

        if output_path:
            import json
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2, default=str)
            logger.info(f"Report saved to {output_path}")

        return report
