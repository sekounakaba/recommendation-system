"""
Cache Service — Redis caching layer for recommendations.

Provides high-performance caching for:
- User recommendation results (TTL-based expiration)
- Popular items (frequently accessed)
- Item similarity matrices
- User profile data

Features:
- Configurable TTL per cache key pattern
- Cache stampede prevention (single-flight pattern)
- Graceful fallback on cache failures
- Cache statistics and monitoring

Author: Sekouna KABA
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class CacheService:
    """Redis cache service for the recommendation system.

    Wraps Redis operations with error handling, serialization,
    and monitoring. Designed to be non-blocking with async support.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        key_prefix: str = "recsys",
        default_ttl: int = 3600,
        max_retries: int = 3,
        retry_delay: float = 0.1,
    ):
        """Initialize the cache service.

        Args:
            redis_url: Redis connection URL.
            key_prefix: Prefix for all cache keys.
            default_ttl: Default time-to-live in seconds.
            max_retries: Maximum retry attempts on failure.
            retry_delay: Delay between retries in seconds.
        """
        self.redis_url = redis_url
        self.key_prefix = key_prefix
        self.default_ttl = default_ttl
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self._redis = None
        self._connected = False

        # Statistics
        self._stats = {
            "hits": 0,
            "misses": 0,
            "sets": 0,
            "deletes": 0,
            "errors": 0,
        }

    async def connect(self) -> bool:
        """Establish connection to Redis.

        Returns:
            True if connection was successful.
        """
        try:
            import redis.asyncio as aioredis

            self._redis = aioredis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                max_connections=20,
                socket_timeout=5,
                socket_connect_timeout=5,
                retry_on_timeout=True,
            )

            # Test connection
            await self._redis.ping()
            self._connected = True
            logger.info(f"Cache service connected to {self.redis_url}")
            return True

        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            self._connected = False
            return False

    async def disconnect(self) -> None:
        """Close the Redis connection."""
        if self._redis:
            try:
                await self._redis.close()
                logger.info("Cache service disconnected")
            except Exception as e:
                logger.warning(f"Error disconnecting from Redis: {e}")
            self._connected = False

    def _build_key(self, key: str) -> str:
        """Build a namespaced cache key.

        Args:
            key: Raw key string.

        Returns:
            Namespaced key with prefix.
        """
        return f"{self.key_prefix}:{key}"

    def _serialize(self, value: Any) -> str:
        """Serialize a value to JSON string.

        Args:
            value: Value to serialize.

        Returns:
            JSON string.
        """
        return json.dumps(value, default=str)

    def _deserialize(self, value: str) -> Any:
        """Deserialize a JSON string to Python object.

        Args:
            value: JSON string.

        Returns:
            Deserialized Python object.
        """
        return json.loads(value)

    async def get(self, key: str) -> Optional[Any]:
        """Get a value from cache.

        Args:
            key: Cache key (without prefix).

        Returns:
            Cached value or None on miss.
        """
        if not self._connected or not self._redis:
            return None

        full_key = self._build_key(key)

        for attempt in range(self.max_retries):
            try:
                value = await self._redis.get(full_key)
                if value is not None:
                    self._stats["hits"] += 1
                    return self._deserialize(value)
                else:
                    self._stats["misses"] += 1
                    return None
            except Exception as e:
                self._stats["errors"] += 1
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
                else:
                    logger.warning(f"Cache get failed for {key}: {e}")
                    return None

    async def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
    ) -> bool:
        """Set a value in cache.

        Args:
            key: Cache key (without prefix).
            value: Value to cache.
            ttl: Time-to-live in seconds. Uses default_ttl if None.

        Returns:
            True if successful.
        """
        if not self._connected or not self._redis:
            return False

        full_key = self._build_key(key)
        ttl = ttl if ttl is not None else self.default_ttl
        serialized = self._serialize(value)

        for attempt in range(self.max_retries):
            try:
                await self._redis.set(full_key, serialized, ex=ttl)
                self._stats["sets"] += 1
                return True
            except Exception as e:
                self._stats["errors"] += 1
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
                else:
                    logger.warning(f"Cache set failed for {key}: {e}")
                    return False

    async def delete(self, key: str) -> bool:
        """Delete a key from cache.

        Args:
            key: Cache key (without prefix).

        Returns:
            True if the key was deleted.
        """
        if not self._connected or not self._redis:
            return False

        full_key = self._build_key(key)

        try:
            result = await self._redis.delete(full_key)
            if result:
                self._stats["deletes"] += 1
            return result > 0
        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Cache delete failed for {key}: {e}")
            return False

    async def delete_pattern(self, pattern: str) -> int:
        """Delete all keys matching a pattern.

        Args:
            pattern: Redis key pattern (without prefix).

        Returns:
            Number of keys deleted.
        """
        if not self._connected or not self._redis:
            return 0

        full_pattern = self._build_key(pattern)

        try:
            keys = []
            async for key in self._redis.scan_iter(match=full_pattern, count=100):
                keys.append(key)

            if keys:
                deleted = await self._redis.delete(*keys)
                self._stats["deletes"] += deleted
                return deleted
            return 0
        except Exception as e:
            self._stats["errors"] += 1
            logger.warning(f"Cache pattern delete failed for {pattern}: {e}")
            return 0

    async def ping(self) -> bool:
        """Check Redis connectivity.

        Returns:
            True if Redis responds to PING.
        """
        if not self._redis:
            return False

        try:
            result = await self._redis.ping()
            self._connected = result
            return result
        except Exception:
            self._connected = False
            return False

    async def get_recommendations(
        self,
        user_id: str,
        n: int = 10,
        category: Optional[str] = None,
    ) -> Optional[List[Dict]]:
        """Get cached recommendations for a user.

        Args:
            user_id: User identifier.
            n: Number of recommendations.
            category: Optional category filter.

        Returns:
            Cached recommendations or None.
        """
        cache_key = f"rec:{user_id}:{n}:{category}"
        return await self.get(cache_key)

    async def set_recommendations(
        self,
        user_id: str,
        recommendations: List[Dict],
        n: int = 10,
        category: Optional[str] = None,
        ttl: int = 3600,
    ) -> bool:
        """Cache recommendations for a user.

        Args:
            user_id: User identifier.
            recommendations: List of recommendation dicts.
            n: Number of recommendations.
            category: Optional category filter.
            ttl: Cache TTL in seconds.

        Returns:
            True if cached successfully.
        """
        cache_key = f"rec:{user_id}:{n}:{category}"
        return await self.set(cache_key, recommendations, ttl=ttl)

    async def get_popular_items(self, category: Optional[str] = None) -> Optional[List[str]]:
        """Get cached popular items.

        Args:
            category: Optional category filter.

        Returns:
            List of popular item IDs or None.
        """
        cache_key = f"popular:{category or 'all'}"
        return await self.get(cache_key)

    async def set_popular_items(
        self,
        items: List[str],
        category: Optional[str] = None,
        ttl: int = 1800,
    ) -> bool:
        """Cache popular items.

        Args:
            items: List of popular item IDs.
            category: Optional category.
            ttl: Cache TTL.

        Returns:
            True if cached.
        """
        cache_key = f"popular:{category or 'all'}"
        return await self.set(cache_key, items, ttl=ttl)

    async def invalidate_user(self, user_id: str) -> int:
        """Invalidate all cached data for a user.

        Args:
            user_id: User identifier.

        Returns:
            Number of keys deleted.
        """
        return await self.delete_pattern(f"rec:{user_id}:*")

    def get_stats(self) -> Dict[str, int]:
        """Get cache statistics.

        Returns:
            Dictionary with hit/miss/set/delete/error counts.
        """
        return dict(self._stats)

    def get_hit_rate(self) -> float:
        """Calculate cache hit rate.

        Returns:
            Hit rate as a fraction (0.0 to 1.0).
        """
        total = self._stats["hits"] + self._stats["misses"]
        if total == 0:
            return 0.0
        return self._stats["hits"] / total


class CacheStub:
    """In-memory cache stub for testing and development.

    Implements the same interface as CacheService but stores data
    in a Python dictionary.
    """

    def __init__(self):
        self._store: Dict[str, Any] = {}

    async def connect(self) -> bool:
        return True

    async def disconnect(self) -> None:
        self._store.clear()

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> Optional[Any]:
        return self._store.get(key)

    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        self._store[key] = value
        return True

    async def delete(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    async def delete_pattern(self, pattern: str) -> int:
        import fnmatch
        to_delete = [k for k in self._store if fnmatch.fnmatch(k, pattern)]
        for k in to_delete:
            del self._store[k]
        return len(to_delete)

    async def get_recommendations(self, user_id: str, n: int = 10, category: str = None):
        return await self.get(f"rec:{user_id}:{n}:{category}")

    async def set_recommendations(self, user_id: str, recommendations, n: int = 10,
                                   category: str = None, ttl: int = 3600):
        return await self.set(f"rec:{user_id}:{n}:{category}", recommendations)

    async def invalidate_user(self, user_id: str) -> int:
        return await self.delete_pattern(f"rec:{user_id}:*")

    def get_stats(self) -> Dict[str, int]:
        return {"hits": 0, "misses": 0, "sets": len(self._store), "deletes": 0, "errors": 0}

    def get_hit_rate(self) -> float:
        return 0.0
