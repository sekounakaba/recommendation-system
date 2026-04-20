"""
A/B Testing Service — Multi-variant experiment framework.

Provides a complete A/B testing infrastructure for the recommendation system:
- Deterministic user-to-variant assignment (hash-based)
- Probabilistic traffic splitting with configurable weights
- Real-time metric collection per variant
- Statistical significance testing (Chi-squared, t-test)
- Automatic winner detection and reporting

Author: Sekouna KABA
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VariantConfig:
    """Configuration for an A/B test variant."""

    name: str
    weight: float  # Traffic allocation weight (0.0 to 1.0)
    description: str = ""
    # Model-specific configuration overrides
    model_weights: Optional[Dict[str, float]] = None
    diversity_penalty: Optional[float] = None
    novelty_boost: Optional[float] = None
    enabled: bool = True


@dataclass
class VariantMetrics:
    """Accumulated metrics for a single variant."""

    name: str = ""
    n_users: int = 0
    n_recommendations: int = 0
    n_clicks: int = 0
    n_conversions: int = 0
    n_positive_ratings: int = 0
    sum_ratings: float = 0.0
    sum_precision_at_10: float = 0.0
    sum_ndcg_at_10: float = 0.0
    sum_latency_ms: float = 0.0
    user_set: set = field(default_factory=set)
    # For online metric computation
    exposure_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    click_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def record_recommendation(self, user_id: str, latency_ms: float = 0.0) -> None:
        """Record a recommendation served."""
        self.n_recommendations += 1
        self.user_set.add(user_id)
        self.n_users = len(self.user_set)
        self.sum_latency_ms += latency_ms

    def record_feedback(
        self,
        item_id: str,
        interaction_type: str,
        rating: Optional[float] = None,
    ) -> None:
        """Record user feedback on a recommendation."""
        self.exposure_counts[item_id] += 1

        if interaction_type in ("click", "like", "add_to_cart", "purchase"):
            self.click_counts[item_id] += 1
            self.n_clicks += 1

        if interaction_type == "purchase":
            self.n_conversions += 1

        if rating is not None:
            self.sum_ratings += rating
            if rating >= 4.0:
                self.n_positive_ratings += 1

    @property
    def ctr(self) -> float:
        """Click-through rate."""
        return self.n_clicks / self.n_recommendations if self.n_recommendations > 0 else 0.0

    @property
    def conversion_rate(self) -> float:
        """Conversion rate (purchase rate)."""
        return self.n_conversions / self.n_recommendations if self.n_recommendations > 0 else 0.0

    @property
    def avg_rating(self) -> float:
        """Average rating."""
        return self.sum_ratings / self.n_clicks if self.n_clicks > 0 else 0.0

    @property
    def avg_latency_ms(self) -> float:
        """Average recommendation latency."""
        return self.sum_latency_ms / self.n_recommendations if self.n_recommendations > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "n_users": self.n_users,
            "n_recommendations": self.n_recommendations,
            "n_clicks": self.n_clicks,
            "n_conversions": self.n_conversions,
            "ctr": round(self.ctr, 4),
            "conversion_rate": round(self.conversion_rate, 4),
            "avg_rating": round(self.avg_rating, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }


class ABTestingService:
    """A/B testing service for recommendation variants.

    Manages multi-variant experiments with deterministic user assignment,
    metric collection, and statistical analysis.

    Traffic is split using a hash-based approach:
        hash(user_id + salt) % 10000 < weight * 10000

    This ensures:
        - Consistent variant assignment for the same user
        - Even distribution of traffic across variants
        - No re-assignment when new users are added
    """

    def __init__(
        self,
        variants: Optional[List[VariantConfig]] = None,
        salt: str = "recsys_ab_test_2024",
        min_sample_size: int = 100,
        confidence_level: float = 0.95,
    ):
        """Initialize the A/B testing service.

        Args:
            variants: List of variant configurations.
            salt: Salt for hash-based user assignment.
            min_sample_size: Minimum samples for significance testing.
            confidence_level: Statistical confidence level (default 95%).
        """
        self.salt = salt
        self.min_sample_size = min_sample_size
        self.confidence_level = confidence_level

        # Default variants if none provided
        self.variants = variants or [
            VariantConfig(name="control", weight=0.50, description="Current production model"),
            VariantConfig(name="treatment_a", weight=0.25, description="Increased neural weight"),
            VariantConfig(name="treatment_b", weight=0.25, description="Higher diversity penalty"),
        ]

        # Normalize weights
        self._normalize_weights()

        # Metrics per variant
        self._metrics: Dict[str, VariantMetrics] = {
            v.name: VariantMetrics(name=v.name) for v in self.variants
        }

        # Experiment state
        self._started_at = time.time()
        self._winner: Optional[str] = None

    def _normalize_weights(self) -> None:
        """Ensure variant weights sum to 1.0."""
        enabled_variants = [v for v in self.variants if v.enabled]
        total_weight = sum(v.weight for v in enabled_variants)

        if abs(total_weight - 1.0) > 0.001:
            logger.warning(f"Variant weights sum to {total_weight:.3f}, normalizing")
            for v in enabled_variants:
                v.weight /= total_weight

    def _hash_user(self, user_id: str) -> int:
        """Deterministic hash of user ID.

        Args:
            user_id: User identifier string.

        Returns:
            Hash value in [0, 10000).
        """
        hash_input = f"{self.salt}:{user_id}"
        hash_hex = hashlib.sha256(hash_input.encode()).hexdigest()
        return int(hash_hex, 16) % 10000

    def get_variant(self, user_id: str) -> str:
        """Assign a variant to a user deterministically.

        Args:
            user_id: User identifier.

        Returns:
            Variant name.
        """
        hash_val = self._hash_user(user_id)
        cumulative = 0.0

        for variant in self.variants:
            if not variant.enabled:
                continue
            cumulative += variant.weight * 10000
            if hash_val < cumulative:
                return variant.name

        # Fallback to last enabled variant
        return self.variants[-1].name

    def get_variant_config(self, variant_name: str) -> Optional[VariantConfig]:
        """Get the configuration for a specific variant.

        Args:
            variant_name: Name of the variant.

        Returns:
            VariantConfig or None if not found.
        """
        for v in self.variants:
            if v.name == variant_name:
                return v
        return None

    def record_impression(
        self,
        user_id: str,
        variant: str,
        latency_ms: float = 0.0,
    ) -> None:
        """Record that a recommendation was shown to a user.

        Args:
            user_id: User identifier.
            variant: Variant name.
            latency_ms: Request latency.
        """
        if variant in self._metrics:
            self._metrics[variant].record_recommendation(user_id, latency_ms)

    def record_feedback(
        self,
        user_id: str,
        item_id: str,
        interaction_type: str,
        rating: Optional[float] = None,
    ) -> None:
        """Record user feedback for A/B test tracking.

        Args:
            user_id: User identifier.
            item_id: Item identifier.
            interaction_type: Type of interaction.
            rating: Optional explicit rating.
        """
        variant = self.get_variant(user_id)
        if variant in self._metrics:
            self._metrics[variant].record_feedback(
                item_id, interaction_type, rating
            )

    def get_metrics(self, period_days: int = 7) -> Dict[str, Any]:
        """Get A/B test metrics for all variants.

        Args:
            period_days: Period to include (not implemented, returns all-time).

        Returns:
            Dictionary with metrics for each variant.
        """
        from src.api.schemas import ABMetricsResponse, ABTestSummary

        variant_metrics = {}
        for name, metrics in self._metrics.items():
            significant = None
            if metrics.n_recommendations >= self.min_sample_size:
                significant = self._check_significance("control", name)

            variant_metrics[name] = {
                "variant": name,
                "n_users": metrics.n_users,
                "n_recommendations": metrics.n_recommendations,
                "ctr": metrics.ctr,
                "conversion_rate": metrics.conversion_rate,
                "precision_at_10": (
                    metrics.sum_precision_at_10 / metrics.n_recommendations
                    if metrics.n_recommendations > 0
                    else 0.0
                ),
                "ndcg_at_10": (
                    metrics.sum_ndcg_at_10 / metrics.n_recommendations
                    if metrics.n_recommendations > 0
                    else 0.0
                ),
                "avg_latency_ms": metrics.avg_latency_ms,
                "statistical_significance": significant,
            }

        # Determine winner
        winner = None
        uplift = None
        if self._metrics["control"].n_recommendations >= self.min_sample_size:
            best_ctr = 0.0
            for name, metrics in self._metrics.items():
                if name != "control" and metrics.ctr > best_ctr:
                    best_ctr = metrics.ctr
                    winner = name

            if winner:
                control_ctr = self._metrics["control"].ctr
                if control_ctr > 0:
                    uplift = {
                        "ctr": round((best_ctr - control_ctr) / control_ctr, 4),
                    }

        return {
            "control": variant_metrics.get("control", {}),
            "treatment_a": variant_metrics.get("treatment_a"),
            "treatment_b": variant_metrics.get("treatment_b"),
            "winner": winner,
            "uplift": uplift,
        }

    def _check_significance(self, control_name: str, treatment_name: str) -> str:
        """Check statistical significance between two variants.

        Uses Chi-squared test for CTR comparison.

        Args:
            control_name: Control variant name.
            treatment_name: Treatment variant name.

        Returns:
            'significant', 'not_significant', or 'insufficient_data'.
        """
        control = self._metrics.get(control_name)
        treatment = self._metrics.get(treatment_name)

        if not control or not treatment:
            return "insufficient_data"

        if (control.n_recommendations < self.min_sample_size or
                treatment.n_recommendations < self.min_sample_size):
            return "insufficient_data"

        # Chi-squared test for CTR
        control_clicks = control.n_clicks
        control_no_clicks = control.n_recommendations - control.n_clicks
        treatment_clicks = treatment.n_clicks
        treatment_no_clicks = treatment.n_recommendations - treatment.n_clicks

        try:
            from scipy.stats import chi2_contingency

            table = [
                [control_clicks, control_no_clicks],
                [treatment_clicks, treatment_no_clicks],
            ]

            chi2, p_value, dof, expected = chi2_contingency(table, correction=False)

            alpha = 1 - self.confidence_level
            if p_value < alpha:
                return "significant"
            else:
                return "not_significant"

        except Exception:
            return "insufficient_data"

    def get_traffic_distribution(self) -> Dict[str, float]:
        """Get current traffic distribution percentages.

        Returns:
            Dictionary mapping variant names to weight percentages.
        """
        return {v.name: round(v.weight * 100, 1) for v in self.variants}

    def get_experiment_duration_hours(self) -> float:
        """Get experiment duration in hours.

        Returns:
            Duration since experiment start in hours.
        """
        return (time.time() - self._started_at) / 3600

    def reset(self) -> None:
        """Reset all metrics and start a new experiment."""
        self._metrics = {
            v.name: VariantMetrics(name=v.name) for v in self.variants
        }
        self._started_at = time.time()
        self._winner = None
        logger.info("A/B test experiment reset")
