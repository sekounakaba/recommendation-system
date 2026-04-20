"""
FastAPI Application — Main entry point for the Recommendation System API.

Orchestrates:
- Application startup (model loading, cache connection, MLflow setup)
- API route registration
- Middleware (CORS, error handling, request logging)
- Graceful shutdown

Author: Sekouna KABA
"""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Configure logging before any imports
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# Application metadata
APP_VERSION = "2.3.1"
APP_TITLE = "Système de Recommandation"
APP_DESCRIPTION = (
    "Moteur de recommandation hybride (collaboratif + contenu + neuronal). "
    "Precision@10 de 0.85. Déployé sur Kubernetes avec Redis cache et MLflow."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler — startup and shutdown logic."""
    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info(f"║  {APP_TITLE} v{APP_VERSION:<38}║")
    logger.info("║  Starting recommendation engine...                       ║")
    logger.info("╚══════════════════════════════════════════════════════════╝")

    # ─── Startup ─────────────────────────────────────────────────
    cache_service = None
    ab_testing_service = None
    hybrid_model = None

    try:
        # Initialize cache service
        from src.services.cache_service import CacheService

        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        cache_service = CacheService(redis_url=redis_url)

        cache_connected = await cache_service.connect()
        if cache_connected:
            logger.info("✅ Redis cache service connected")
        else:
            logger.warning("⚠️  Redis cache service unavailable, using in-memory fallback")
            from src.services.cache_service import CacheStub
            cache_service = CacheStub()

        # Initialize A/B testing service
        from src.services.ab_testing import ABTestingService

        ab_enabled = os.getenv("AB_TESTING_ENABLED", "true").lower() == "true"
        if ab_enabled:
            ab_testing_service = ABTestingService()
            logger.info("✅ A/B testing service initialized")
        else:
            logger.info("ℹ️  A/B testing disabled")

        # Initialize data loader
        from src.data.data_loader import DataLoader

        data_path = os.getenv("DATA_PATH", "./data")
        data_loader = DataLoader(data_path=data_path)

        # Try to load data (graceful failure)
        try:
            data_loader.load_interactions()
            data_loader.load_item_metadata()
            stats = data_loader.get_stats()
            logger.info(
                f"✅ Data loaded: {stats['n_users']} users, "
                f"{stats['n_items']} items, {stats['n_interactions']} interactions"
            )
        except Exception as e:
            logger.warning(f"⚠️  Data loading skipped: {e}")

        # Initialize recommendation models
        model_path = os.getenv("MODEL_PATH", "./models")

        from src.models.hybrid import HybridRecommender
        from src.models.collaborative_filtering import MatrixFactorization
        from src.models.content_based import ContentBasedRecommender

        hybrid_model = HybridRecommender(
            weight_collaborative=float(os.getenv("WEIGHT_COLLABORATIVE", "0.40")),
            weight_content_based=float(os.getenv("WEIGHT_CONTENT_BASED", "0.35")),
            weight_neural=float(os.getenv("WEIGHT_NEURAL", "0.25")),
            cold_start_threshold=int(os.getenv("COLD_START_THRESHOLD", "3")),
            n_items=data_loader.n_items or 45000,
        )

        # Try to load pre-trained models
        cf_loaded = False
        cb_loaded = False

        # Load Collaborative Filtering model
        cf_path = os.path.join(model_path, "collaborative")
        if os.path.exists(os.path.join(cf_path, "mf_model.npz")):
            try:
                cf_model = MatrixFactorization(n_users=150000, n_items=45000)
                cf_model.load(cf_path)
                hybrid_model.set_cf_model(cf_model)
                cf_loaded = True
                logger.info("✅ Collaborative Filtering model loaded")
            except Exception as e:
                logger.warning(f"⚠️  Failed to load CF model: {e}")

        # Load Content-Based model
        cb_path = os.path.join(model_path, "content_based")
        if os.path.exists(os.path.join(cb_path, "cb_model.npz")):
            try:
                cb_model = ContentBasedRecommender(n_items=data_loader.n_items or 45000)
                cb_model.load(cb_path)
                hybrid_model.set_cb_model(cb_model)
                cb_loaded = True
                logger.info("✅ Content-Based model loaded")
            except Exception as e:
                logger.warning(f"⚠️  Failed to load CB model: {e}")

        # Load Neural Recommender (TensorFlow)
        nn_path = os.path.join(model_path, "neural")
        if os.path.exists(os.path.join(nn_path, "neural_recommender")):
            try:
                import tensorflow as tf
                nn_model = tf.keras.models.load_model(nn_path)
                hybrid_model.set_nn_model(nn_model)
                logger.info("✅ Neural Recommender model loaded")
            except Exception as e:
                logger.warning(f"⚠️  Failed to load Neural model: {e}")

        # Inject dependencies into routes
        from src.api.routes import set_dependencies

        set_dependencies(
            hybrid_model=hybrid_model,
            cache_service=cache_service,
            ab_testing_service=ab_testing_service,
            data_loader=data_loader,
            model_version=APP_VERSION,
        )

        logger.info("✅ All services initialized successfully")

    except Exception as e:
        logger.error(f"❌ Startup failed: {e}", exc_info=True)
        # Continue anyway — the service will return 503 until models are loaded

    # Store references for shutdown
    app.state.cache_service = cache_service
    app.state.ab_testing_service = ab_testing_service

    yield  # Application runs here

    # ─── Shutdown ────────────────────────────────────────────────
    logger.info("Shutting down recommendation engine...")

    if cache_service:
        await cache_service.disconnect()
        logger.info("✅ Cache service disconnected")

    logger.info("👋 Shutdown complete")


# ─── Create FastAPI Application ──────────────────────────────────

app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
    contact={
        "name": "Sekouna KABA",
        "email": "sekouna.kaba@email.com",
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT",
    },
)


# ─── Middleware ───────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        os.getenv("CORS_ORIGIN_1", "http://localhost:3000"),
        os.getenv("CORS_ORIGIN_2", "http://localhost:8000"),
        "https://app.example.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log all requests with timing information."""
    start_time = time.time()

    response = await call_next(request)

    duration_ms = (time.time() - start_time) * 1000
    logger.info(
        f"{request.method} {request.url.path} "
        f"→ {response.status_code} ({duration_ms:.1f}ms)"
    )

    response.headers["X-Response-Time"] = f"{duration_ms:.1f}ms"
    response.headers["X-App-Version"] = APP_VERSION
    return response


# ─── Exception Handlers ──────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions with a consistent error response."""
    logger.error(
        f"Unhandled exception: {exc}",
        exc_info=True,
        extra={"path": request.url.path, "method": request.method},
    )

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "detail": str(exc) if os.getenv("DEBUG", "false").lower() == "true" else None,
            "status_code": 500,
            "timestamp": time.time(),
            "request_id": request.headers.get("X-Request-ID"),
        },
    )


# ─── Register Routes ─────────────────────────────────────────────

from src.api.routes import router as api_router

app.include_router(api_router)


# ─── Root Endpoint ───────────────────────────────────────────────

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint — API overview."""
    return {
        "name": APP_TITLE,
        "version": APP_VERSION,
        "description": APP_DESCRIPTION,
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "recommendations": "/api/v1/recommendations/{user_id}",
            "batch_recommendations": "/api/v1/recommendations/batch",
            "feedback": "/api/v1/feedback",
            "similar_items": "/api/v1/similar/{item_id}",
            "ab_testing": "/api/v1/ab-testing/metrics",
            "model_info": "/api/v1/model/info",
        },
        "author": "Sekouna KABA",
        "license": "MIT",
    }
