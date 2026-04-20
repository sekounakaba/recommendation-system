"""
API Schemas — Pydantic request/response models for the recommendation API.

Defines all data contracts for the REST API including:
- Recommendation requests and responses
- Feedback submission
- A/B testing metrics
- Model information
- Health check responses

Author: Sekouna KABA
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ─── Enums ───────────────────────────────────────────────────────

class InteractionType(str, Enum):
    """Types of user-item interactions."""
    CLICK = "click"
    VIEW = "view"
    LIKE = "like"
    DISLIKE = "dislike"
    RATING = "rating"
    ADD_TO_CART = "add_to_cart"
    PURCHASE = "purchase"
    SHARE = "share"
    BOOKMARK = "bookmark"


class RecommendationSource(str, Enum):
    """Source model for a recommendation."""
    COLLABORATIVE = "collaborative"
    CONTENT_BASED = "content_based"
    NEURAL = "neural"
    HYBRID = "hybrid"
    POPULARITY = "popularity"
    COLD_START = "cold_start"


class ABVariant(str, Enum):
    """A/B testing variant names."""
    CONTROL = "control"
    TREATMENT_A = "treatment_a"
    TREATMENT_B = "treatment_b"


class ModelStage(str, Enum):
    """MLflow model lifecycle stages."""
    NONE = "None"
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


class HealthStatus(str, Enum):
    """Service health status."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


# ─── Recommendation Schemas ──────────────────────────────────────

class RecommendationRequest(BaseModel):
    """Request model for getting recommendations."""

    n: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of recommendations to return",
    )
    category: Optional[str] = Field(
        default=None,
        description="Optional category filter for recommendations",
    )
    exclude_items: List[str] = Field(
        default_factory=list,
        description="List of item IDs to exclude from recommendations",
    )
    explain: bool = Field(
        default=False,
        description="Whether to include explanation for each recommendation",
    )
    diversity_boost: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Boost factor for diversity re-ranking (0=off, 1=max)",
    )

    @field_validator("n")
    @classmethod
    def validate_n(cls, v: int) -> int:
        if v < 1 or v > 100:
            raise ValueError("n must be between 1 and 100")
        return v


class RecommendationItem(BaseModel):
    """A single recommended item."""

    item_id: str = Field(..., description="Unique item identifier")
    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score")
    source: RecommendationSource = Field(
        ..., description="Source model that generated this recommendation"
    )
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Prediction confidence"
    )
    explanation: Optional[str] = Field(
        default=None, description="Human-readable explanation of the recommendation"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None, description="Additional item metadata"
    )


class RecommendationResponse(BaseModel):
    """Response model for recommendations."""

    user_id: str = Field(..., description="User identifier")
    recommendations: List[RecommendationItem] = Field(
        ..., description="List of recommended items"
    )
    model_version: str = Field(
        default="unknown", description="Version of the model used"
    )
    latency_ms: float = Field(
        ..., ge=0, description="Response latency in milliseconds"
    )
    ab_variant: Optional[ABVariant] = Field(
        default=None, description="A/B testing variant assigned to this user"
    )
    is_cold_start: bool = Field(
        default=False, description="Whether cold-start strategy was used"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow, description="Response timestamp"
    )


class BatchRecommendationRequest(BaseModel):
    """Request for batch recommendations."""

    user_ids: List[str] = Field(
        ..., min_length=1, max_length=1000,
        description="List of user IDs to get recommendations for",
    )
    n: int = Field(default=10, ge=1, le=100)
    category: Optional[str] = None


class BatchRecommendationResponse(BaseModel):
    """Response for batch recommendations."""

    results: Dict[str, List[RecommendationItem]]
    model_version: str = "unknown"
    total_latency_ms: float = 0.0


# ─── Feedback Schemas ────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    """Request model for submitting user feedback."""

    user_id: str = Field(..., description="User identifier")
    item_id: str = Field(..., description="Item identifier")
    interaction_type: InteractionType = Field(
        ..., description="Type of interaction"
    )
    rating: Optional[float] = Field(
        default=None, ge=0.0, le=5.0,
        description="Explicit rating (only for RATING interaction type)",
    )
    session_id: Optional[str] = Field(
        default=None, description="Session identifier for implicit feedback"
    )
    timestamp: Optional[datetime] = Field(
        default_factory=datetime.utcnow,
        description="Interaction timestamp",
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None, description="Additional interaction metadata"
    )


class FeedbackResponse(BaseModel):
    """Response model for feedback submission."""

    status: str = Field(default="success")
    feedback_id: Optional[str] = None
    user_id: str
    item_id: str
    interaction_type: InteractionType
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─── Similar Items Schemas ──────────────────────────────────────

class SimilarItemsRequest(BaseModel):
    """Request for similar items."""

    item_id: str = Field(..., description="Item to find similar items for")
    n: int = Field(default=10, ge=1, le=50, description="Number of similar items")
    category: Optional[str] = None


class SimilarItem(BaseModel):
    """A similar item with similarity score."""

    item_id: str
    similarity: float = Field(..., ge=0.0, le=1.0)
    metadata: Optional[Dict[str, Any]] = None


class SimilarItemsResponse(BaseModel):
    """Response for similar items."""

    source_item_id: str
    similar_items: List[SimilarItem]
    latency_ms: float


# ─── A/B Testing Schemas ────────────────────────────────────────

class ABMetricsResponse(BaseModel):
    """Response for A/B testing metrics."""

    variant: str
    n_users: int = 0
    n_recommendations: int = 0
    ctr: float = 0.0
    conversion_rate: float = 0.0
    precision_at_10: float = 0.0
    ndcg_at_10: float = 0.0
    avg_latency_ms: float = 0.0
    statistical_significance: Optional[str] = None
    confidence_interval: Optional[Dict[str, float]] = None


class ABTestSummary(BaseModel):
    """Summary of A/B test results across all variants."""

    control: ABMetricsResponse
    treatment_a: Optional[ABMetricsResponse] = None
    treatment_b: Optional[ABMetricsResponse] = None
    winner: Optional[str] = None
    uplift: Optional[Dict[str, float]] = None


# ─── Model Info Schemas ──────────────────────────────────────────

class ModelComponentInfo(BaseModel):
    """Information about a model component."""

    name: str
    type: str
    version: str
    metrics: Dict[str, float] = {}
    parameters: Dict[str, Any] = {}


class ModelInfoResponse(BaseModel):
    """Response with model information."""

    model_name: str
    version: str
    stage: ModelStage
    components: List[ModelComponentInfo]
    hybrid_weights: Dict[str, float]
    last_trained: Optional[datetime] = None
    precision_at_10: float = 0.0
    ndcg_at_10: float = 0.0
    supported_features: List[str] = []


# ─── Health Check Schemas ────────────────────────────────────────

class ComponentHealth(BaseModel):
    """Health status of a single component."""

    name: str
    status: HealthStatus
    latency_ms: float = 0.0
    details: Optional[str] = None


class HealthResponse(BaseModel):
    """Overall health check response."""

    status: HealthStatus
    version: str = "2.3.1"
    uptime_seconds: float = 0.0
    components: List[ComponentHealth]
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ReadyResponse(BaseModel):
    """Readiness probe response."""

    ready: bool
    model_loaded: bool
    cache_connected: bool
    database_connected: bool


# ─── Error Schemas ───────────────────────────────────────────────

class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: Optional[str] = None
    status_code: int = 500
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    request_id: Optional[str] = None


class ValidationError(BaseModel):
    """Validation error detail."""

    field: str
    message: str
    value: Optional[Any] = None
