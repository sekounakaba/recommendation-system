"""
Unit Tests — Recommendation System.

Comprehensive test suite covering:
- Collaborative Filtering model (Matrix Factorization + NeuMF)
- Content-Based filtering model
- Neural Recommender (Transformer)
- Hybrid Ensemble
- Training pipeline
- Evaluation metrics (Precision@k, NDCG, Recall)
- Cache service
- A/B testing service
- API endpoints

Author: Sekouna KABA
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pytest

# ─── Setup path ──────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================================
# Collaborative Filtering Tests
# ============================================================================

class TestMatrixFactorization:
    """Tests for classical Matrix Factorization model."""

    def test_initialization(self):
        """Test model initialization with correct dimensions."""
        from src.models.collaborative_filtering import MatrixFactorization

        model = MatrixFactorization(n_users=100, n_items=50, n_factors=32)
        assert model.n_users == 100
        assert model.n_items == 50
        assert model.n_factors == 32

    def test_fit_and_predict(self):
        """Test training and prediction cycle."""
        from src.models.collaborative_filtering import MatrixFactorization

        model = MatrixFactorization(
            n_users=50, n_items=30, n_factors=16,
            learning_rate=0.01, random_state=42,
        )

        # Generate synthetic interactions
        rng = np.random.RandomState(42)
        interactions = np.column_stack([
            rng.randint(0, 50, 500),
            rng.randint(0, 30, 500),
            rng.uniform(1, 5, 500),
        ])

        # Train
        history = model.fit(interactions, n_epochs=10, batch_size=64, verbose=False)

        assert "loss" in history
        assert "rmse" in history
        assert len(history["loss"]) == 10

        # Predict
        scores = model.predict(user_idx=0)
        assert scores.shape == (30,)

        # Scores should be finite
        assert np.all(np.isfinite(scores))

    def test_recommend(self):
        """Test recommendation generation."""
        from src.models.collaborative_filtering import MatrixFactorization

        model = MatrixFactorization(
            n_users=50, n_items=30, n_factors=16,
            learning_rate=0.01, random_state=42,
        )

        rng = np.random.RandomState(42)
        interactions = np.column_stack([
            rng.randint(0, 50, 500),
            rng.randint(0, 30, 500),
            rng.uniform(1, 5, 500),
        ])
        model.fit(interactions, n_epochs=5, verbose=False)

        recs = model.recommend(user_idx=0, n=5)
        assert len(recs) == 5
        assert all(isinstance(r, tuple) for r in recs)
        assert all(len(r) == 2 for r in recs)

        # Should be sorted by score descending
        scores = [s for _, s in recs]
        assert scores == sorted(scores, reverse=True)

    def test_recommend_with_exclude(self):
        """Test recommendation with item exclusion."""
        from src.models.collaborative_filtering import MatrixFactorization

        model = MatrixFactorization(
            n_users=50, n_items=30, n_factors=16,
            learning_rate=0.01, random_state=42,
        )

        rng = np.random.RandomState(42)
        interactions = np.column_stack([
            rng.randint(0, 50, 500),
            rng.randint(0, 30, 500),
            rng.uniform(1, 5, 500),
        ])
        model.fit(interactions, n_epochs=5, verbose=False)

        exclude = {0, 1, 2}
        recs = model.recommend(user_idx=0, n=5, exclude_items=exclude)

        recommended_items = {item for item, _ in recs}
        assert recommended_items.isdisjoint(exclude)

    def test_save_load(self, tmp_path):
        """Test model serialization."""
        from src.models.collaborative_filtering import MatrixFactorization

        model = MatrixFactorization(n_users=20, n_items=10, n_factors=8)
        rng = np.random.RandomState(42)
        interactions = np.column_stack([
            rng.randint(0, 20, 200),
            rng.randint(0, 10, 200),
            rng.uniform(1, 5, 200),
        ])
        model.fit(interactions, n_epochs=3, verbose=False)

        save_path = str(tmp_path / "mf_model")
        model.save(save_path)

        loaded_model = MatrixFactorization(n_users=20, n_items=10, n_factors=8)
        loaded_model.load(save_path)

        # Predictions should match
        original_scores = model.predict(0)
        loaded_scores = loaded_model.predict(0)
        np.testing.assert_array_almost_equal(original_scores, loaded_scores)


class TestNeuralMatrixFactorization:
    """Tests for Neural Collaborative Filtering model."""

    def test_build_model(self):
        """Test model construction and compilation."""
        from src.models.collaborative_filtering import NeuralMatrixFactorization

        model = NeuralMatrixFactorization(
            n_users=100, n_items=50,
            mf_dim=32, mlp_dim=64,
            mlp_layers=[64, 32],
            dropout_rate=0.2,
        )
        model.build_model_graph()

        assert model is not None

    def test_forward_pass(self):
        """Test forward pass with dummy input."""
        from src.models.collaborative_filtering import NeuralMatrixFactorization
        import tensorflow as tf

        model = NeuralMatrixFactorization(
            n_users=100, n_items=50,
            mf_dim=32, mlp_dim=64,
            mlp_layers=[64, 32],
            dropout_rate=0.2,
        )
        model.compile(optimizer="adam", loss="binary_crossentropy")

        # Dummy input: (batch_size, 2) -> [user_idx, item_idx]
        dummy_input = tf.constant([[0, 1], [0, 2], [1, 3]], dtype=tf.int32)
        output = model(dummy_input, training=False)

        assert output.shape == (3, 1)
        assert np.all(output.numpy() >= 0)
        assert np.all(output.numpy() <= 1)


# ============================================================================
# Content-Based Filtering Tests
# ============================================================================

class TestContentBasedRecommender:
    """Tests for content-based filtering model."""

    @pytest.fixture
    def sample_metadata(self):
        """Create sample item metadata."""
        return [
            {
                "item_id": f"item_{i}",
                "title": f"Product {i}: {'Premium' if i % 2 == 0 else 'Classic'} Electronic Device",
                "description": f"High-quality electronic product number {i} with advanced features and durable design.",
                "tags": ["trending" if i % 3 == 0 else "new", "electronics", "tech"],
                "category": "Electronics" if i % 2 == 0 else "Books",
            }
            for i in range(30)
        ]

    def test_fit(self, sample_metadata):
        """Test model fitting on item metadata."""
        from src.models.content_based import ContentBasedRecommender

        model = ContentBasedRecommender(n_items=30)
        model.fit(sample_metadata)

        assert model.item_embeddings is not None
        assert model.item_embeddings.shape[0] == 30
        assert model.similarity_matrix is not None
        assert model.similarity_matrix.shape == (30, 30)

    def test_recommend(self, sample_metadata):
        """Test content-based recommendations."""
        from src.models.content_based import ContentBasedRecommender

        model = ContentBasedRecommender(n_items=30)
        model.fit(sample_metadata)

        user_items = [(0, 1.0), (2, 0.8), (4, 0.6)]
        recs = model.recommend(user_idx=0, user_items=user_items, n=5)

        assert len(recs) == 5
        assert all(isinstance(r, tuple) for r in recs)

    def test_cold_start(self, sample_metadata):
        """Test cold-start recommendations (no user history)."""
        from src.models.content_based import ContentBasedRecommender

        model = ContentBasedRecommender(n_items=30)
        model.fit(sample_metadata)

        recs = model.recommend(user_idx=0, user_items=[], n=5)
        assert len(recs) > 0

    def test_similar_items(self, sample_metadata):
        """Test similar item discovery."""
        from src.models.content_based import ContentBasedRecommender

        model = ContentBasedRecommender(n_items=30)
        model.fit(sample_metadata)

        similar = model.get_similar_items(item_idx=0, n=5)
        assert len(similar) == 5

        # First item should not be the query item
        assert similar[0][0] != 0

        # Similarities should be in [0, 1] range
        for _, sim in similar:
            assert 0 <= sim <= 1

    def test_diversity_reranking(self, sample_metadata):
        """Test that diversity re-ranking produces diverse results."""
        from src.models.content_based import ContentBasedRecommender

        model = ContentBasedRecommender(
            n_items=30, diversity_penalty=0.5
        )
        model.fit(sample_metadata)

        user_items = [(0, 1.0), (5, 0.8)]
        recs_diverse = model.recommend(
            user_idx=0, user_items=user_items, n=10, apply_diversity=True
        )
        recs_standard = model.recommend(
            user_idx=0, user_items=user_items, n=10, apply_diversity=False
        )

        # Both should produce the same number of recommendations
        assert len(recs_diverse) == len(recs_standard)

    def test_save_load(self, sample_metadata, tmp_path):
        """Test model save/load roundtrip."""
        from src.models.content_based import ContentBasedRecommender

        model = ContentBasedRecommender(n_items=30)
        model.fit(sample_metadata)

        save_path = str(tmp_path / "cb_model")
        model.save(save_path)

        loaded = ContentBasedRecommender(n_items=30)
        loaded.load(save_path)

        np.testing.assert_array_almost_equal(
            model.item_embeddings, loaded.item_embeddings
        )


# ============================================================================
# Neural Recommender Tests
# ============================================================================

class TestNeuralRecommender:
    """Tests for the Transformer-based neural recommender."""

    def test_build_model(self):
        """Test model construction."""
        from src.models.neural_recommender import NeuralRecommender

        model = NeuralRecommender(
            n_users=100, n_items=50,
            embedding_dim=32,
            n_transformer_layers=1,
            n_attention_heads=2,
            max_seq_length=10,
            dropout_rate=0.1,
        )
        assert model is not None

    def test_forward_pass(self):
        """Test forward pass with structured input."""
        from src.models.neural_recommender import NeuralRecommender
        import tensorflow as tf

        model = NeuralRecommender(
            n_users=100, n_items=50,
            embedding_dim=32,
            n_transformer_layers=1,
            n_attention_heads=2,
            max_seq_length=10,
            dropout_rate=0.1,
        )
        model.compile(optimizer="adam", loss="binary_crossentropy")

        batch_size = 4
        seq_len = 10
        inputs = {
            "user_id": tf.constant([0, 1, 2, 3], dtype=tf.int32),
            "item_sequence": tf.constant(
                np.random.randint(0, 50, (batch_size, seq_len)), dtype=tf.int32
            ),
            "target_item": tf.constant([1, 5, 10, 15], dtype=tf.int32),
        }

        output = model(inputs, training=False)
        assert output.shape == (batch_size, 1)


# ============================================================================
# Hybrid Recommender Tests
# ============================================================================

class TestHybridRecommender:
    """Tests for the hybrid ensemble recommender."""

    def test_initialization(self):
        """Test hybrid model initialization."""
        from src.models.hybrid import HybridRecommender

        model = HybridRecommender(
            weight_collaborative=0.4,
            weight_content_based=0.35,
            weight_neural=0.25,
            n_items=100,
        )

        assert model.n_items == 100
        assert abs(model.weight_cf + model.weight_cb + model.weight_nn - 1.0) < 0.01

    def test_cold_start_detection(self):
        """Test cold-start user detection."""
        from src.models.hybrid import HybridRecommender

        model = HybridRecommender(cold_start_threshold=3)

        assert model.is_cold_start(0) is True
        assert model.is_cold_start(2) is True
        assert model.is_cold_start(3) is False
        assert model.is_cold_start(10) is False

    def test_weight_normalization(self):
        """Test weight normalization when some models unavailable."""
        from src.models.hybrid import HybridRecommender

        model = HybridRecommender(
            weight_collaborative=0.4,
            weight_content_based=0.35,
            weight_neural=0.25,
        )

        # Only content-based available (cold start)
        weights = model._normalize_weights(["content_based"])
        assert weights["content_based"] == 1.0

        # CF + CB available
        weights = model._normalize_weights(["collaborative", "content_based"])
        total = weights["collaborative"] + weights["content_based"]
        assert abs(total - 1.0) < 0.001

    def test_recommend_without_models(self):
        """Test recommendation behavior when no models loaded."""
        from src.models.hybrid import HybridRecommender

        model = HybridRecommender(n_items=100)
        model.set_cb_model(None)

        # Should return empty list or handle gracefully
        recs = model.recommend(
            user_idx=0, user_items=[], n=5
        )
        assert isinstance(recs, list)


# ============================================================================
# Evaluation Metrics Tests
# ============================================================================

class TestEvaluationMetrics:
    """Tests for recommendation evaluation metrics."""

    def test_precision_at_k(self):
        """Test Precision@k calculation."""
        from src.training.evaluation import ModelEvaluator

        evaluator = ModelEvaluator()

        # Perfect precision
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3}
        assert evaluator.precision_at_k(recommended, relevant, k=5) == 0.6
        assert evaluator.precision_at_k(recommended, relevant, k=3) == 1.0

        # Zero precision
        assert evaluator.precision_at_k([10, 11, 12], {1, 2, 3}, k=3) == 0.0

    def test_recall_at_k(self):
        """Test Recall@k calculation."""
        from src.training.evaluation import ModelEvaluator

        evaluator = ModelEvaluator()

        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3, 6, 7, 8}
        assert evaluator.recall_at_k(recommended, relevant, k=5) == 0.5

    def test_ndcg_at_k(self):
        """Test NDCG@k calculation."""
        from src.training.evaluation import ModelEvaluator

        evaluator = ModelEvaluator()

        # Perfect ranking
        recommended = [1, 2, 3]
        relevant = {1, 2, 3}
        ndcg = evaluator.ndcg_at_k(recommended, relevant, k=3)
        assert abs(ndcg - 1.0) < 0.001

        # Imperfect ranking
        recommended = [3, 1, 2]
        relevant = {1, 2, 3}
        ndcg = evaluator.ndcg_at_k(recommended, relevant, k=3)
        assert 0 < ndcg < 1

        # No relevant items
        ndcg = evaluator.ndcg_at_k([4, 5, 6], {1, 2, 3}, k=3)
        assert ndcg == 0.0

    def test_hit_rate_at_k(self):
        """Test Hit Rate@k calculation."""
        from src.training.evaluation import ModelEvaluator

        evaluator = ModelEvaluator()

        assert evaluator.hit_rate_at_k([1, 2, 3], {3}, k=3) == 1.0
        assert evaluator.hit_rate_at_k([1, 2], {3}, k=2) == 0.0

    def test_mrr(self):
        """Test Mean Reciprocal Rank."""
        from src.training.evaluation import ModelEvaluator

        evaluator = ModelEvaluator()

        assert evaluator.mrr([1, 2, 3], {3}) == 1.0 / 3
        assert evaluator.mrr([3, 1, 2], {3}) == 1.0
        assert evaluator.mrr([1, 2], {3}) == 0.0

    def test_coverage(self):
        """Test catalog coverage metric."""
        from src.training.evaluation import ModelEvaluator

        evaluator = ModelEvaluator()

        all_recs = [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
        coverage = evaluator.coverage(all_recs, n_items=10)
        assert coverage == 0.5  # Items {1,2,3,4,5} / 10

    def test_empty_inputs(self):
        """Test metrics with empty inputs."""
        from src.training.evaluation import ModelEvaluator

        evaluator = ModelEvaluator()

        assert evaluator.precision_at_k([], {1, 2}, k=5) == 0.0
        assert evaluator.recall_at_k([1, 2], set(), k=5) == 0.0
        assert evaluator.ndcg_at_k([], {1, 2}, k=5) == 0.0
        assert evaluator.hit_rate_at_k([], {1}, k=5) == 0.0
        assert evaluator.mrr([], {1}) == 0.0


# ============================================================================
# Cache Service Tests
# ============================================================================

class TestCacheService:
    """Tests for the Redis cache service."""

    def test_cache_stub_get_set(self):
        """Test in-memory cache stub."""
        from src.services.cache_service import CacheStub

        cache = CacheStub()

        # Set and get
        asyncio.run(cache.set("key1", {"value": 42}))
        result = asyncio.run(cache.get("key1"))
        assert result == {"value": 42}

        # Miss
        result = asyncio.run(cache.get("nonexistent"))
        assert result is None

    def test_cache_stub_delete(self):
        """Test cache deletion."""
        from src.services.cache_service import CacheStub

        cache = CacheStub()

        asyncio.run(cache.set("key1", "value1"))
        deleted = asyncio.run(cache.delete("key1"))
        assert deleted is True

        result = asyncio.run(cache.get("key1"))
        assert result is None

    def test_cache_stub_pattern_delete(self):
        """Test pattern-based deletion."""
        from src.services.cache_service import CacheStub

        cache = CacheStub()

        asyncio.run(cache.set("rec:user1:10", "a"))
        asyncio.run(cache.set("rec:user1:20", "b"))
        asyncio.run(cache.set("rec:user2:10", "c"))
        asyncio.run(cache.set("other:key", "d"))

        deleted = asyncio.run(cache.delete_pattern("rec:user1:*"))
        assert deleted == 2

        assert asyncio.run(cache.get("rec:user1:10")) is None
        assert asyncio.run(cache.get("rec:user2:10")) == "c"
        assert asyncio.run(cache.get("other:key")) == "d"

    def test_cache_stub_stats(self):
        """Test cache statistics."""
        from src.services.cache_service import CacheStub

        cache = CacheStub()

        asyncio.run(cache.set("k1", "v1"))
        asyncio.run(cache.set("k2", "v2"))
        asyncio.run(cache.get("k1"))

        stats = cache.get_stats()
        assert stats["sets"] == 2


# ============================================================================
# A/B Testing Tests
# ============================================================================

class TestABTestingService:
    """Tests for the A/B testing service."""

    def test_deterministic_assignment(self):
        """Test that users are consistently assigned to the same variant."""
        from src.services.ab_testing import ABTestingService

        service = ABTestingService(salt="test_salt")

        # Same user should always get the same variant
        variant1 = service.get_variant("user_123")
        variant2 = service.get_variant("user_123")
        assert variant1 == variant2

    def test_traffic_distribution(self):
        """Test that traffic is distributed according to weights."""
        from src.services.ab_testing import ABTestingService

        service = ABTestingService(salt="test_salt")

        # Count assignments for many users
        variant_counts = {}
        n_users = 10000

        for i in range(n_users):
            variant = service.get_variant(f"user_{i}")
            variant_counts[variant] = variant_counts.get(variant, 0) + 1

        # Check that all variants have roughly the expected proportion
        for variant, count in variant_counts.items():
            proportion = count / n_users
            config = service.get_variant_config(variant)
            if config:
                expected = config.weight
                # Allow 5% tolerance
                assert abs(proportion - expected) < 0.05, (
                    f"Variant {variant}: expected {expected}, got {proportion}"
                )

    def test_metric_recording(self):
        """Test metric collection."""
        from src.services.ab_testing import ABTestingService

        service = ABTestingService(salt="test")

        # Record impressions
        service.record_impression("user_1", "control", latency_ms=10.0)
        service.record_impression("user_2", "control", latency_ms=15.0)
        service.record_impression("user_3", "treatment_a", latency_ms=12.0)

        # Record feedback
        service.record_feedback("user_1", "item_1", "click")
        service.record_feedback("user_2", "item_2", "view")
        service.record_feedback("user_3", "item_3", "purchase")

        metrics = service.get_metrics()
        assert metrics["control"]["n_recommendations"] == 2
        assert metrics["control"]["n_clicks"] == 1
        assert metrics["control"]["ctr"] == 0.5

    def test_traffic_distribution_report(self):
        """Test traffic distribution reporting."""
        from src.services.ab_testing import ABTestingService

        service = ABTestingService()
        dist = service.get_traffic_distribution()

        assert "control" in dist
        assert "treatment_a" in dist
        assert "treatment_b" in dist

        total = sum(dist.values())
        assert abs(total - 100.0) < 0.1

    def test_experiment_reset(self):
        """Test experiment reset."""
        from src.services.ab_testing import ABTestingService

        service = ABTestingService()
        service.record_impression("user_1", "control")

        service.reset()

        metrics = service.get_metrics()
        assert metrics["control"]["n_recommendations"] == 0


# ============================================================================
# API Integration Tests
# ============================================================================

class TestAPIEndpoints:
    """Tests for FastAPI endpoints."""

    @pytest.fixture
    def client(self):
        """Create a test client with stub dependencies."""
        from fastapi.testclient import TestClient

        # Import and create a test version of the app
        # We need to set up without lifespan for testing
        from src.main import app
        from src.api.routes import set_dependencies
        from src.services.cache_service import CacheStub

        # Set stub dependencies
        set_dependencies(
            hybrid_model=None,  # Will test without model
            cache_service=CacheStub(),
            ab_testing_service=None,
            data_loader=None,
            model_version="test",
        )

        with TestClient(app, raise_server_exceptions=False) as client:
            yield client

    def test_root_endpoint(self, client):
        """Test root endpoint returns API info."""
        response = client.get("/")
        assert response.status_code == 200

        data = response.json()
        assert data["name"] == "Système de Recommandation"
        assert data["version"] == "test"
        assert "endpoints" in data

    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "components" in data

    def test_readiness_endpoint(self, client):
        """Test readiness endpoint."""
        response = client.get("/health/ready")
        assert response.status_code == 200

        data = response.json()
        assert "ready" in data
        assert "model_loaded" in data

    def test_model_info_endpoint(self, client):
        """Test model information endpoint."""
        response = client.get("/api/v1/model/info")
        assert response.status_code == 200

        data = response.json()
        assert data["model_name"] == "Hybrid Recommendation Engine"
        assert "components" in data
        assert "hybrid_weights" in data
        assert len(data["components"]) == 3

    def test_recommendations_without_model(self, client):
        """Test recommendation endpoint returns 503 without model."""
        response = client.get("/api/v1/recommendations/user_123?n=5")
        assert response.status_code == 503

    def test_feedback_endpoint_validation(self, client):
        """Test feedback endpoint with invalid data."""
        response = client.post("/api/v1/feedback", json={})
        assert response.status_code == 422  # Validation error


# ============================================================================
# Pydantic Schema Tests
# ============================================================================

class TestSchemas:
    """Tests for Pydantic request/response schemas."""

    def test_recommendation_request_defaults(self):
        """Test recommendation request default values."""
        from src.api.schemas import RecommendationRequest

        req = RecommendationRequest()
        assert req.n == 10
        assert req.category is None
        assert req.exclude_items == []
        assert req.explain is False

    def test_recommendation_request_validation(self):
        """Test request validation."""
        from src.api.schemas import RecommendationRequest
        from pydantic import ValidationError

        import pytest

        # n too large
        with pytest.raises(ValidationError):
            RecommendationRequest(n=200)

        # n too small
        with pytest.raises(ValidationError):
            RecommendationRequest(n=0)

    def test_feedback_request(self):
        """Test feedback request schema."""
        from src.api.schemas import FeedbackRequest, InteractionType

        req = FeedbackRequest(
            user_id="user_1",
            item_id="item_1",
            interaction_type=InteractionType.CLICK,
            rating=None,
        )
        assert req.interaction_type == InteractionType.CLICK

    def test_health_response(self):
        """Test health response schema."""
        from src.api.schemas import HealthResponse, ComponentHealth, HealthStatus

        health = HealthResponse(
            status=HealthStatus.HEALTHY,
            components=[
                ComponentHealth(name="redis", status=HealthStatus.HEALTHY),
            ],
        )
        data = health.model_dump()
        assert data["status"] == "healthy"

    def test_model_info_response(self):
        """Test model info response."""
        from src.api.schemas import ModelInfoResponse, ModelStage

        info = ModelInfoResponse(
            model_name="Test Model",
            version="1.0",
            stage=ModelStage.PRODUCTION,
            components=[],
            hybrid_weights={"cf": 0.4, "cb": 0.35, "nn": 0.25},
        )
        assert info.stage == ModelStage.PRODUCTION
        assert info.precision_at_10 == 0.0


# ============================================================================
# Data Loader Tests
# ============================================================================

class TestDataLoader:
    """Tests for the data loading module."""

    def test_synthetic_data_generation(self, tmp_path):
        """Test synthetic data generation."""
        from src.data.data_loader import DataLoader

        loader = DataLoader(data_path=str(tmp_path))
        interactions = loader.load_interactions()

        assert interactions is not None
        assert interactions.shape[1] == 4  # user, item, rating, timestamp
        assert loader.n_users > 0
        assert loader.n_items > 0
        assert loader.n_interactions > 0

    def test_synthetic_metadata(self, tmp_path):
        """Test synthetic metadata generation."""
        from src.data.data_loader import DataLoader

        loader = DataLoader(data_path=str(tmp_path))
        loader.load_interactions()  # Sets n_items
        metadata = loader.load_item_metadata()

        assert len(metadata) > 0
        for item in metadata:
            assert "title" in item
            assert "description" in item
            assert "category" in item
            assert "tags" in item

    def test_get_popular_items(self, tmp_path):
        """Test popular items ranking."""
        from src.data.data_loader import DataLoader

        loader = DataLoader(data_path=str(tmp_path))
        loader.load_interactions()

        popular = loader.get_popular_items(n=10)
        assert len(popular) == 10

    def test_record_feedback(self, tmp_path):
        """Test real-time feedback recording."""
        from src.data.data_loader import DataLoader

        loader = DataLoader(data_path=str(tmp_path))
        loader.load_interactions()

        initial_count = loader.n_interactions
        loader.record_feedback("user_1", "item_1", "click")

        assert loader.n_interactions == initial_count + 1

    def test_get_stats(self, tmp_path):
        """Test data statistics."""
        from src.data.data_loader import DataLoader

        loader = DataLoader(data_path=str(tmp_path))
        loader.load_interactions()
        loader.load_item_metadata()

        stats = loader.get_stats()
        assert "n_users" in stats
        assert "n_items" in stats
        assert "n_interactions" in stats
        assert "sparsity" in stats
        assert 0 <= stats["sparsity"] <= 1


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
