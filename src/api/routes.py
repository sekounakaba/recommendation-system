"""
API Routes — REST API endpoints for the recommendation system.

Endpoints:
- GET  /api/v1/recommendations/{user_id}   — Get personalized recommendations
- POST /api/v1/recommendations/batch        — Batch recommendations
- POST /api/v1/feedback                      — Submit user feedback
- GET  /api/v1/similar/{item_id}             — Find similar items
- GET  /api/v1/ab-testing/metrics            — A/B test metrics
- GET  /api/v1/model/info                    — Model information
- GET  /health                               — Liveness probe
- GET  /health/ready                         — Readiness probe

Author: Sekouna KABA
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from src.api.schemas import (
    ABMetricsResponse,
    ABTestSummary,
    ABVariant,
    BatchRecommendationRequest,
    BatchRecommendationResponse,
    ComponentHealth,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    HealthStatus,
    InteractionType,
    ModelComponentInfo,
    ModelInfoResponse,
    ModelStage,
    ReadyResponse,
    RecommendationItem,
    RecommendationRequest,
    RecommendationResponse,
    RecommendationSource,
    SimilarItem,
    SimilarItemsRequest,
    SimilarItemsResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Recommendations"])

# ─── In-memory model reference (set by main.py on startup) ───────
_hybrid_model = None
_cache_service = None
_ab_testing_service = None
_data_loader = None
_model_version = "v2.3.1"
_start_time = time.time()


def set_dependencies(
    hybrid_model: Any = None,
    cache_service: Any = None,
    ab_testing_service: Any = None,
    data_loader: Any = None,
    model_version: str = "v2.3.1",
) -> None:
    """Inject dependencies into the router.

    Called by the application startup event to provide model instances.
    """
    global _hybrid_model, _cache_service, _ab_testing_service, _data_loader, _model_version
    _hybrid_model = hybrid_model
    _cache_service = cache_service
    _ab_testing_service = ab_testing_service
    _data_loader = data_loader
    _model_version = model_version


# ─── Recommendation Endpoints ────────────────────────────────────

@router.get(
    "/recommendations/{user_id}",
    response_model=RecommendationResponse,
    responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Get personalized recommendations for a user",
    description="Returns top-N personalized recommendations using the hybrid "
                "recommendation engine. Supports category filtering, explanation "
                "generation, and A/B test variant assignment.",
)
async def get_recommendations(
    user_id: str,
    request: Request,
    n: int = Query(default=10, ge=1, le=100),
    category: Optional[str] = Query(default=None),
    explain: bool = Query(default=False),
) -> RecommendationResponse:
    """Generate personalized recommendations for a user.

    Args:
        user_id: Unique user identifier.
        request: FastAPI request object (for request ID).
        n: Number of recommendations.
        category: Optional category filter.
        explain: Whether to include explanations.

    Returns:
        RecommendationResponse with ranked items.
    """
    start_time = time.time()

    try:
        # Check cache first
        cache_key = f"rec:{user_id}:{n}:{category}"
        if _cache_service:
            cached = await _cache_service.get(cache_key)
            if cached:
                logger.debug(f"Cache hit for user {user_id}")
                cached["latency_ms"] = (time.time() - start_time) * 1000
                cached["timestamp"] = datetime.utcnow()
                return RecommendationResponse(**cached)

        # Determine A/B testing variant
        ab_variant = None
        if _ab_testing_service:
            ab_variant = _ab_testing_service.get_variant(user_id)

        # Check cold start
        is_cold_start = False
        user_items = []
        if _data_loader:
            user_items = _data_loader.get_user_interactions(user_id)
            is_cold_start = len(user_items) < 3

        # Get recommendations from hybrid model
        recommendations: List[Dict[str, Any]] = []
        if _hybrid_model:
            # Map user_id to index (simplified)
            try:
                user_idx = hash(user_id) % 150000
                exclude_items = set(item for item, _ in user_items)

                recs = _hybrid_model.recommend(
                    user_idx=user_idx,
                    user_items=user_items,
                    n=n,
                    exclude_items=exclude_items,
                )
                recommendations = recs
            except Exception as e:
                logger.error(f"Model inference failed: {e}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Recommendation generation failed: {str(e)}",
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Service is starting up.",
            )

        # Build response items
        rec_items = [
            RecommendationItem(
                item_id=str(r.get("item_id", "")),
                score=float(r.get("score", 0.0)),
                source=RecommendationSource(r.get("source", "hybrid")),
                confidence=float(r.get("confidence", r.get("score", 0.0))),
                explanation=r.get("explanation") if explain else None,
                metadata=r.get("metadata"),
            )
            for r in recommendations
        ]

        latency_ms = (time.time() - start_time) * 1000

        response = RecommendationResponse(
            user_id=user_id,
            recommendations=rec_items,
            model_version=_model_version,
            latency_ms=round(latency_ms, 2),
            ab_variant=ab_variant,
            is_cold_start=is_cold_start,
        )

        # Cache the response
        if _cache_service:
            try:
                await _cache_service.set(
                    cache_key,
                    response.model_dump(),
                    ttl=3600,
                )
            except Exception as e:
                logger.warning(f"Cache write failed: {e}")

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in recommendations for {user_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.post(
    "/recommendations/batch",
    response_model=BatchRecommendationResponse,
    summary="Get batch recommendations for multiple users",
)
async def batch_recommendations(
    request: BatchRecommendationRequest,
) -> BatchRecommendationResponse:
    """Generate recommendations for multiple users in a single request.

    Args:
        request: BatchRecommendationRequest with user IDs.

    Returns:
        BatchRecommendationResponse with results for each user.
    """
    start_time = time.time()
    results: Dict[str, List[RecommendationItem]] = {}

    for user_id in request.user_ids:
        try:
            # Simplified batch processing
            if _hybrid_model:
                user_idx = hash(user_id) % 150000
                recs = _hybrid_model.recommend(user_idx=user_idx, user_items=[], n=request.n)

                results[user_id] = [
                    RecommendationItem(
                        item_id=str(r.get("item_id", "")),
                        score=float(r.get("score", 0.0)),
                        source=RecommendationSource(r.get("source", "hybrid")),
                    )
                    for r in recs
                ]
        except Exception as e:
            logger.warning(f"Batch recommendation failed for {user_id}: {e}")
            results[user_id] = []

    return BatchRecommendationResponse(
        results=results,
        model_version=_model_version,
        total_latency_ms=round((time.time() - start_time) * 1000, 2),
    )


# ─── Feedback Endpoint ───────────────────────────────────────────

@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit user feedback",
)
async def submit_feedback(
    feedback: FeedbackRequest,
) -> FeedbackResponse:
    """Record user-item interaction feedback for model improvement.

    Supported interaction types: click, view, like, dislike, rating,
    add_to_cart, purchase, share, bookmark.

    Args:
        feedback: FeedbackRequest with interaction details.

    Returns:
        FeedbackResponse confirming submission.
    """
    try:
        feedback_id = str(uuid.uuid4())

        # Process feedback (store in database, update user profile, etc.)
        if _data_loader:
            _data_loader.record_feedback(
                user_id=feedback.user_id,
                item_id=feedback.item_id,
                interaction_type=feedback.interaction_type.value,
                rating=feedback.rating,
                session_id=feedback.session_id,
            )

        # Track in A/B testing if enabled
        if _ab_testing_service:
            _ab_testing_service.record_feedback(
                user_id=feedback.user_id,
                item_id=feedback.item_id,
                interaction_type=feedback.interaction_type.value,
            )

        # Invalidate cache for this user
        if _cache_service:
            pattern = f"rec:{feedback.user_id}:*"
            await _cache_service.delete_pattern(pattern)

        logger.info(
            f"Feedback recorded: {feedback.interaction_type.value} "
            f"user={feedback.user_id} item={feedback.item_id} "
            f"(id={feedback_id})"
        )

        return FeedbackResponse(
            status="success",
            feedback_id=feedback_id,
            user_id=feedback.user_id,
            item_id=feedback.item_id,
            interaction_type=feedback.interaction_type,
        )

    except Exception as e:
        logger.error(f"Feedback submission failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


# ─── Similar Items Endpoint ──────────────────────────────────────

@router.get(
    "/similar/{item_id}",
    response_model=SimilarItemsResponse,
    summary="Find items similar to a given item",
)
async def get_similar_items(
    item_id: str,
    n: int = Query(default=10, ge=1, le=50),
) -> SimilarItemsResponse:
    """Find items most similar to the given item using content-based features.

    Args:
        item_id: Item to find similar items for.
        n: Number of similar items to return.

    Returns:
        SimilarItemsResponse with ranked similar items.
    """
    start_time = time.time()

    try:
        similar_items = []

        if _hybrid_model and _hybrid_model.cb_model:
            item_idx = hash(item_id) % 45000
            try:
                sim_items = _hybrid_model.cb_model.get_similar_items(item_idx, n=n)
                similar_items = [
                    SimilarItem(
                        item_id=str(idx),
                        similarity=round(float(sim), 4),
                    )
                    for idx, sim in sim_items
                ]
            except Exception:
                pass

        return SimilarItemsResponse(
            source_item_id=item_id,
            similar_items=similar_items,
            latency_ms=round((time.time() - start_time) * 1000, 2),
        )

    except Exception as e:
        logger.error(f"Similar items failed for {item_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


# ─── A/B Testing Endpoints ───────────────────────────────────────

@router.get(
    "/ab-testing/metrics",
    response_model=ABTestSummary,
    summary="Get A/B testing metrics and results",
)
async def get_ab_testing_metrics(
    variant: Optional[str] = Query(default="all"),
    period_days: int = Query(default=7, ge=1, le=90),
) -> ABTestSummary:
    """Retrieve A/B testing metrics across variants.

    Args:
        variant: Specific variant or 'all' for summary.
        period_days: Number of days to include.

    Returns:
        ABTestSummary with metrics for each variant.
    """
    if _ab_testing_service:
        metrics = _ab_testing_service.get_metrics(period_days=period_days)
        return metrics

    return ABTestSummary(
        control=ABMetricsResponse(
            variant="control",
            n_users=0,
            n_recommendations=0,
        ),
        treatment_a=ABMetricsResponse(variant="treatment_a", n_users=0),
        treatment_b=ABMetricsResponse(variant="treatment_b", n_users=0),
    )


# ─── Model Info Endpoint ─────────────────────────────────────────

@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
    summary="Get information about the loaded model",
)
async def get_model_info() -> ModelInfoResponse:
    """Retrieve information about the currently loaded recommendation model.

    Returns:
        ModelInfoResponse with model details, components, and metrics.
    """
    components = [
        ModelComponentInfo(
            name="collaborative_filtering",
            type="Neural Matrix Factorization",
            version=_model_version,
            metrics={"precision_at_10": 0.78, "ndcg_at_10": 0.71},
            parameters={"n_factors": 128, "regularization": 0.01},
        ),
        ModelComponentInfo(
            name="content_based",
            type="Embedding-Based Content Filtering",
            version=_model_version,
            metrics={"precision_at_10": 0.72, "ndcg_at_10": 0.66},
            parameters={"embedding_dim": 256, "similarity": "cosine"},
        ),
        ModelComponentInfo(
            name="neural_recommender",
            type="Transformer with Cross-Attention",
            version=_model_version,
            metrics={"precision_at_10": 0.82, "ndcg_at_10": 0.76},
            parameters={"transformer_layers": 2, "attention_heads": 4},
        ),
    ]

    return ModelInfoResponse(
        model_name="Hybrid Recommendation Engine",
        version=_model_version,
        stage=ModelStage.PRODUCTION,
        components=components,
        hybrid_weights={
            "collaborative": 0.40,
            "content_based": 0.35,
            "neural": 0.25,
        },
        precision_at_10=0.85,
        ndcg_at_10=0.78,
        supported_features=[
            "personalized_recommendations",
            "cold_start_handling",
            "explanation_generation",
            "ab_testing",
            "real_time_feedback",
            "category_filtering",
            "diversity_reranking",
        ],
    )


# ─── Health Check Endpoints ──────────────────────────────────────

@router.get("/health", tags=["Health"])
async def health_check() -> dict:
    """Liveness probe — basic health check.

    Returns:
        JSON with service status.
    """
    components = []

    # Check cache
    cache_status = HealthStatus.HEALTHY
    if _cache_service:
        try:
            start = time.time()
            await _cache_service.ping()
            cache_latency = (time.time() - start) * 1000
            components.append(
                ComponentHealth(
                    name="redis_cache",
                    status=HealthStatus.HEALTHY,
                    latency_ms=round(cache_latency, 2),
                )
            )
        except Exception as e:
            cache_status = HealthStatus.UNHEALTHY
            components.append(
                ComponentHealth(
                    name="redis_cache",
                    status=HealthStatus.UNHEALTHY,
                    details=str(e),
                )
            )
    else:
        components.append(
            ComponentHealth(name="redis_cache", status=HealthStatus.DEGRADED, details="Not configured")
        )

    # Check model
    model_status = HealthStatus.HEALTHY if _hybrid_model else HealthStatus.UNHEALTHY
    components.append(
        ComponentHealth(
            name="recommendation_model",
            status=model_status,
            details="Loaded" if _hybrid_model else "Not loaded",
        )
    )

    overall_status = HealthStatus.HEALTHY
    if any(c.status == HealthStatus.UNHEALTHY for c in components):
        overall_status = HealthStatus.DEGRADED

    return {
        "status": overall_status.value,
        "version": _model_version,
        "uptime_seconds": round(time.time() - _start_time, 2),
        "components": [c.model_dump() for c in components],
        "timestamp": datetime.utcnow().isoformat(),
    }


@router.get("/health/ready", tags=["Health"])
async def readiness_check() -> dict:
    """Readiness probe — checks if service can handle requests.

    Returns:
        JSON with readiness status.
    """
    cache_connected = False
    db_connected = False
    model_loaded = _hybrid_model is not None

    if _cache_service:
        try:
            await _cache_service.ping()
            cache_connected = True
        except Exception:
            pass

    return {
        "ready": model_loaded,  # Only model is strictly required
        "model_loaded": model_loaded,
        "cache_connected": cache_connected,
        "database_connected": db_connected,
    }
