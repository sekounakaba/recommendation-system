"""
Data Loader — Data loading, preprocessing, and user interaction management.

Handles:
- Loading interaction data from various sources (CSV, Parquet, database)
- User and item ID management
- Preprocessing pipelines (normalization, filtering, encoding)
- User interaction history tracking
- Real-time feedback ingestion

Author: Sekouna KABA
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    """Data loading and preprocessing for the recommendation system.

    Provides a unified interface for loading user-item interactions,
    item metadata, and user features from various data sources.
    """

    def __init__(
        self,
        data_path: str = "./data",
        database_url: Optional[str] = None,
    ):
        """Initialize the data loader.

        Args:
            data_path: Path to data files.
            database_url: Optional database connection URL.
        """
        self.data_path = data_path
        self.database_url = database_url

        # ID mappings
        self._user_id_to_idx: Dict[str, int] = {}
        self._user_idx_to_id: Dict[int, str] = {}
        self._item_id_to_idx: Dict[str, int] = {}
        self._item_idx_to_id: Dict[int, str] = {}

        # In-memory interaction store
        self._user_interactions: Dict[str, List[Tuple[str, float, str]]] = defaultdict(list)
        self._item_interactions: Dict[str, List[Tuple[str, float, str]]] = defaultdict(list)

        # Metadata
        self._item_metadata: Dict[str, Dict[str, Any]] = {}
        self._item_categories: Set[str] = set()

        # Statistics
        self.n_users = 0
        self.n_items = 0
        self.n_interactions = 0

    def load_interactions(
        self,
        filepath: Optional[str] = None,
        format: str = "csv",
    ) -> np.ndarray:
        """Load user-item interactions from a data source.

        Args:
            filepath: Path to the data file. Uses default if None.
            format: File format ('csv', 'parquet', 'json').

        Returns:
            Numpy array of interactions: (user_id, item_id, rating, timestamp).
        """
        filepath = filepath or os.path.join(self.data_path, "interactions.csv")

        if not os.path.exists(filepath):
            logger.warning(f"Data file not found at {filepath}, generating synthetic data")
            return self._generate_synthetic_interactions()

        logger.info(f"Loading interactions from {filepath}")

        if format == "csv":
            df = pd.read_csv(filepath)
        elif format == "parquet":
            df = pd.read_parquet(filepath)
        elif format == "json":
            df = pd.read_json(filepath, lines=True)
        else:
            raise ValueError(f"Unsupported format: {format}")

        # Validate required columns
        required_cols = {"user_id", "item_id"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Fill optional columns
        if "rating" not in df.columns:
            df["rating"] = 1.0  # Implicit feedback
        if "timestamp" not in df.columns:
            df["timestamp"] = int(time.time())

        # Ensure types
        df["user_id"] = df["user_id"].astype(str)
        df["item_id"] = df["item_id"].astype(str)
        df["rating"] = df["rating"].astype(float)
        df["timestamp"] = df["timestamp"].astype(int)

        # Build ID mappings
        unique_users = df["user_id"].unique()
        unique_items = df["item_id"].unique()

        self._user_id_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}
        self._user_idx_to_id = {idx: uid for uid, idx in self._user_id_to_idx.items()}
        self._item_id_to_idx = {iid: idx for idx, iid in enumerate(unique_items)}
        self._item_idx_to_id = {idx: iid for iid, idx in self._item_id_to_idx.items()}

        self.n_users = len(unique_users)
        self.n_items = len(unique_items)
        self.n_interactions = len(df)

        # Build in-memory interaction stores
        self._build_interaction_index(df)

        # Convert to numpy array
        interactions = np.column_stack([
            df["user_id"].map(self._user_id_to_idx).values,
            df["item_id"].map(self._item_id_to_idx).values,
            df["rating"].values,
            df["timestamp"].values,
        ])

        logger.info(
            f"Loaded {self.n_interactions} interactions "
            f"({self.n_users} users, {self.n_items} items)"
        )

        return interactions

    def _build_interaction_index(self, df: pd.DataFrame) -> None:
        """Build in-memory interaction index for fast lookups.

        Args:
            df: Interactions DataFrame.
        """
        self._user_interactions = defaultdict(list)
        self._item_interactions = defaultdict(list)

        for _, row in df.iterrows():
            uid = str(row["user_id"])
            iid = str(row["item_id"])
            rating = float(row["rating"])

            self._user_interactions[uid].append((iid, rating, "historical"))
            self._item_interactions[iid].append((uid, rating, "historical"))

    def load_item_metadata(
        self,
        filepath: Optional[str] = None,
        format: str = "csv",
    ) -> List[Dict[str, Any]]:
        """Load item metadata.

        Args:
            filepath: Path to metadata file.
            format: File format.

        Returns:
            List of item metadata dictionaries.
        """
        filepath = filepath or os.path.join(self.data_path, "items.csv")

        if not os.path.exists(filepath):
            logger.warning(f"Metadata file not found at {filepath}")
            return self._generate_synthetic_item_metadata()

        logger.info(f"Loading item metadata from {filepath}")

        if format == "csv":
            df = pd.read_csv(filepath)
        elif format == "parquet":
            df = pd.read_parquet(filepath)
        else:
            df = pd.read_json(filepath, lines=True)

        # Store metadata
        for _, row in df.iterrows():
            item_id = str(row.get("item_id", ""))
            self._item_metadata[item_id] = row.to_dict()
            if "category" in row:
                self._item_categories.add(str(row["category"]))

        logger.info(f"Loaded metadata for {len(self._item_metadata)} items")

        return [self._item_metadata[iid] for iid in self._item_id_to_idx]

    def _generate_synthetic_interactions(self) -> np.ndarray:
        """Generate synthetic interaction data for testing.

        Returns:
            Synthetic interactions array.
        """
        logger.info("Generating synthetic interaction data...")

        n_users = 5000
        n_items = 1500
        n_interactions = 100000

        rng = np.random.RandomState(42)

        # Generate interactions with power-law distribution
        user_counts = rng.power(0.5, n_users)
        user_counts = (user_counts / user_counts.sum() * n_interactions).astype(int)
        user_counts = np.clip(user_counts, 5, 500)

        interactions = []
        for user_idx in range(n_users):
            n_user_interactions = user_counts[user_idx]
            # Users have preferences for certain categories
            preferred_items = rng.choice(n_items, size=min(n_user_interactions * 3, n_items), replace=False)
            item_indices = rng.choice(preferred_items, size=n_user_interactions, replace=True)
            ratings = rng.beta(2, 5, size=n_user_interactions) * 5  # Skewed towards lower ratings
            timestamps = rng.randint(
                int(time.time()) - 365 * 86400,
                int(time.time()),
                size=n_user_interactions,
            )

            for i in range(n_user_interactions):
                interactions.append([
                    user_idx, item_indices[i], ratings[i], timestamps[i]
                ])

        interactions = np.array(interactions)

        # Build ID mappings
        self.n_users = n_users
        self.n_items = n_items
        self.n_interactions = len(interactions)

        self._user_id_to_idx = {f"usr_{i}": i for i in range(n_users)}
        self._user_idx_to_id = {i: f"usr_{i}" for i in range(n_users)}
        self._item_id_to_idx = {f"item_{i}": i for i in range(n_items)}
        self._item_idx_to_id = {i: f"item_{i}" for i in range(n_items)}

        logger.info(
            f"Generated {len(interactions)} synthetic interactions "
            f"({n_users} users, {n_items} items)"
        )

        return interactions

    def _generate_synthetic_item_metadata(self) -> List[Dict[str, Any]]:
        """Generate synthetic item metadata for testing.

        Returns:
            List of item metadata dictionaries.
        """
        categories = [
            "Electronics", "Books", "Clothing", "Home & Garden", "Sports",
            "Music", "Movies", "Food", "Toys", "Automotive",
        ]
        rng = np.random.RandomState(42)

        metadata = []
        for i in range(self.n_items):
            cat = rng.choice(categories)
            metadata.append({
                "item_id": f"item_{i}",
                "title": f"Product {i}: {rng.choice(['Premium', 'Classic', 'Deluxe', 'Essential'])} {cat.replace(' & ', ' ')} Item",
                "description": f"High-quality {cat.lower()} product #{i}. Features include "
                               f"{rng.choice(['durable', 'lightweight', 'compact', 'ergonomic'])} design "
                               f"with {rng.choice(['advanced', 'premium', 'innovative'])} materials.",
                "category": cat,
                "tags": rng.choice(
                    ["trending", "new", "popular", "sale", "featured", "bestseller"],
                    size=rng.randint(1, 4),
                    replace=False,
                ).tolist(),
                "price": round(rng.uniform(9.99, 999.99), 2),
                "brand": f"Brand_{rng.randint(1, 50)}",
            })
            self._item_metadata[f"item_{i}"] = metadata[-1]
            self._item_categories.add(cat)

        return metadata

    def get_user_interactions(
        self,
        user_id: str,
        n_recent: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """Get interaction history for a user.

        Args:
            user_id: User identifier.
            n_recent: Optional limit to most recent interactions.

        Returns:
            List of (item_idx, score) tuples.
        """
        interactions = self._user_interactions.get(user_id, [])

        if n_recent:
            interactions = interactions[-n_recent:]

        # Convert to (item_idx, score) format
        result = []
        for item_id, rating, _ in interactions:
            item_idx = self._item_id_to_idx.get(item_id)
            if item_idx is not None:
                result.append((item_idx, float(rating)))

        return result

    def get_item_info(self, item_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for an item.

        Args:
            item_id: Item identifier.

        Returns:
            Item metadata dict or None.
        """
        return self._item_metadata.get(item_id)

    def get_categories(self) -> List[str]:
        """Get all available item categories.

        Returns:
            Sorted list of category names.
        """
        return sorted(self._item_categories)

    def record_feedback(
        self,
        user_id: str,
        item_id: str,
        interaction_type: str,
        rating: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> None:
        """Record a new user-item interaction in real-time.

        Args:
            user_id: User identifier.
            item_id: Item identifier.
            interaction_type: Type of interaction.
            rating: Optional rating value.
            session_id: Optional session identifier.
        """
        # Map interaction type to implicit score
        type_to_score = {
            "click": 1.0,
            "view": 0.5,
            "like": 2.0,
            "dislike": -1.0,
            "rating": rating or 3.0,
            "add_to_cart": 3.0,
            "purchase": 5.0,
            "share": 2.0,
            "bookmark": 2.0,
        }
        score = type_to_score.get(interaction_type, 1.0)

        self._user_interactions[user_id].append((item_id, score, interaction_type))
        self._item_interactions[item_id].append((user_id, score, interaction_type))

        self.n_interactions += 1

        logger.debug(
            f"Feedback recorded: {user_id} → {item_id} "
            f"({interaction_type}, score={score})"
        )

    def get_user_item_matrix(self) -> np.ndarray:
        """Build a sparse user-item interaction matrix.

        Returns:
            Dense user-item matrix (n_users x n_items).
        """
        matrix = np.zeros((self.n_users, self.n_items))

        for user_id, interactions in self._user_interactions.items():
            user_idx = self._user_id_to_idx.get(user_id)
            if user_idx is None:
                continue
            for item_id, rating, _ in interactions:
                item_idx = self._item_id_to_idx.get(item_id)
                if item_idx is not None:
                    matrix[user_idx, item_idx] = max(
                        matrix[user_idx, item_idx], rating
                    )

        return matrix

    def get_popular_items(self, n: int = 100) -> List[str]:
        """Get the most popular items by interaction count.

        Args:
            n: Number of popular items to return.

        Returns:
            List of item IDs sorted by popularity.
        """
        item_counts = {
            item_id: len(interactions)
            for item_id, interactions in self._item_interactions.items()
        }

        sorted_items = sorted(item_counts.items(), key=lambda x: x[1], reverse=True)
        return [item_id for item_id, _ in sorted_items[:n]]

    def get_stats(self) -> Dict[str, Any]:
        """Get data loading statistics.

        Returns:
            Dictionary with data statistics.
        """
        interaction_counts = [len(v) for v in self._user_interactions.values()]

        return {
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_interactions": self.n_interactions,
            "avg_interactions_per_user": (
                np.mean(interaction_counts) if interaction_counts else 0
            ),
            "median_interactions_per_user": (
                np.median(interaction_counts) if interaction_counts else 0
            ),
            "n_categories": len(self._item_categories),
            "sparsity": (
                1 - (self.n_interactions / (self.n_users * self.n_items))
                if self.n_users * self.n_items > 0
                else 0
            ),
        }
