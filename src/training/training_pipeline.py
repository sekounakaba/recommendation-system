"""
Training Pipeline — End-to-end training for all recommendation models.

Orchestrates the complete training workflow:
1. Data loading and preprocessing
2. Train/test/validation splitting (temporal split)
3. Collaborative Filtering model training
4. Content-Based model training
5. Neural Recommender model training
6. Hybrid ensemble optimization
7. Model evaluation and comparison
8. MLflow experiment tracking and model registration

Author: Sekouna KABA
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for the training pipeline."""

    # Data
    data_path: str = "./data"
    min_interactions_per_user: int = 5
    min_interactions_per_item: int = 3
    test_size: float = 0.10
    validation_size: float = 0.10

    # Collaborative Filtering
    cf_n_factors: int = 128
    cf_learning_rate: float = 0.001
    cf_regularization: float = 0.01
    cf_epochs: int = 50
    cf_batch_size: int = 1024

    # Neural MF
    neuMF_mf_dim: int = 64
    neuMF_mlp_dim: int = 128
    neuMF_learning_rate: float = 0.001
    neuMF_epochs: int = 30
    neuMF_batch_size: int = 2048

    # Content-Based
    cb_embedding_dim: int = 256
    cb_tfidf_max_features: int = 50000
    cb_diversity_penalty: float = 0.15

    # Neural Recommender
    nn_embedding_dim: int = 128
    nn_transformer_layers: int = 2
    nn_attention_heads: int = 4
    nn_d_ff: int = 512
    nn_max_seq_length: int = 50
    nn_learning_rate: float = 0.001
    nn_epochs: int = 40
    nn_batch_size: int = 256
    nn_early_stopping_patience: int = 5

    # Hybrid
    weight_cf: float = 0.40
    weight_cb: float = 0.35
    weight_nn: float = 0.25
    cold_start_threshold: int = 3

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "recommendation_system"

    # General
    model_save_path: str = "./models"
    random_state: int = 42
    seed_workers: bool = True


class TrainingPipeline:
    """End-to-end training pipeline for the hybrid recommendation system.

    Manages the full lifecycle from data preparation through model training,
    evaluation, and registration with MLflow.
    """

    def __init__(self, config: Optional[TrainingConfig] = None):
        """Initialize the training pipeline.

        Args:
            config: Training configuration. Uses defaults if None.
        """
        self.config = config or TrainingConfig()
        self._rng = np.random.RandomState(self.config.random_state)

        # Set random seeds for reproducibility
        np.random.seed(self.config.random_state)
        os.environ["PYTHONHASHSEED"] = str(self.config.random_state)
        os.environ["TF_DETERMINISTIC_OPS"] = "1"

        # Model references (populated during training)
        self.cf_model = None
        self.neuMF_model = None
        self.cb_model = None
        self.nn_model = None
        self.hybrid_model = None

        # Data references
        self.train_interactions = None
        self.val_interactions = None
        self.test_interactions = None
        self.item_metadata = None
        self.user_id_map = {}
        self.item_id_map = {}
        self.n_users = 0
        self.n_items = 0

        # Results tracking
        self.results: Dict[str, Any] = {}

    def _temporal_split(
        self,
        interactions: np.ndarray,
        val_size: float,
        test_size: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split interactions temporally: train → validation → test.

        Maintains chronological order to simulate production conditions
        where models predict future interactions from past data.

        Args:
            interactions: Array of (user_idx, item_idx, rating, timestamp).
            val_size: Fraction for validation.
            test_size: Fraction for test.

        Returns:
            Tuple of (train, val, test) interaction arrays.
        """
        # Sort by timestamp
        sorted_idx = np.argsort(interactions[:, 3])
        interactions = interactions[sorted_idx]

        n = len(interactions)
        test_end = n
        val_end = int(n * (1 - test_size))
        train_end = int(n * (1 - test_size - val_size))

        train = interactions[:train_end]
        val = interactions[train_end:val_end]
        test = interactions[val_end:test_end]

        logger.info(
            f"Temporal split: train={len(train)}, val={len(val)}, test={len(test)}"
        )
        return train, val, test

    def _filter_sparse_users_items(
        self,
        interactions: np.ndarray,
    ) -> np.ndarray:
        """Remove users and items with too few interactions.

        Args:
            interactions: Raw interaction array.

        Returns:
            Filtered interaction array.
        """
        user_counts = np.bincount(interactions[:, 0].astype(int))
        item_counts = np.bincount(interactions[:, 1].astype(int))

        valid_users = np.where(user_counts >= self.config.min_interactions_per_user)[0]
        valid_items = np.where(item_counts >= self.config.min_interactions_per_item)[0]

        user_mask = np.isin(interactions[:, 0], valid_users)
        item_mask = np.isin(interactions[:, 1], valid_items)
        mask = user_mask & item_mask

        filtered = interactions[mask]
        logger.info(
            f"Filtered: {len(interactions)} → {len(filtered)} interactions "
            f"({len(valid_users)} users, {len(valid_items)} items)"
        )
        return filtered

    def _build_id_mappings(self, interactions: np.ndarray) -> None:
        """Create user and item ID to index mappings.

        Args:
            interactions: Interaction array with original IDs.
        """
        unique_users = np.unique(interactions[:, 0])
        unique_items = np.unique(interactions[:, 1])

        self.user_id_map = {int(uid): idx for idx, uid in enumerate(unique_users)}
        self.item_id_map = {int(iid): idx for idx, iid in enumerate(unique_items)}
        self.n_users = len(unique_users)
        self.n_items = len(unique_items)

        logger.info(f"ID mappings: {self.n_users} users, {self.n_items} items")

    def _generate_negative_samples(
        self,
        positive_interactions: np.ndarray,
        n_negatives: int = 4,
    ) -> np.ndarray:
        """Generate negative samples for implicit feedback training.

        For each positive (user, item) pair, sample n_negatives items
        that the user has NOT interacted with.

        Args:
            positive_interactions: Array of positive interactions.
            n_negatives: Number of negative samples per positive.

        Returns:
            Array of negative samples with same columns as positive.
        """
        # Build user-item interaction set
        user_items = {}
        for row in positive_interactions:
            u, i = int(row[0]), int(row[1])
            user_items.setdefault(u, set()).add(i)

        negatives = []
        for u, items in user_items.items():
            all_items = set(range(self.n_items))
            candidate_negatives = list(all_items - items)

            n_sample = min(n_negatives * len(items), len(candidate_negatives))
            sampled = self._rng.choice(candidate_negatives, size=n_sample, replace=False)

            for neg_item in sampled:
                negatives.append([u, neg_item, 0.0, 0])

        return np.array(negatives)

    def _prepare_sequence_data(
        self,
        interactions: np.ndarray,
        max_length: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert interactions to sequence format for the neural recommender.

        For each interaction, creates a sequence of the user's previous items.

        Args:
            interactions: Interaction array.
            max_length: Maximum sequence length.

        Returns:
            Tuple of (user_ids, sequences, target_items).
        """
        # Group by user and sort by time
        user_interactions = {}
        for row in interactions:
            u, i = int(row[0]), int(row[1])
            user_interactions.setdefault(u, []).append(i)

        user_ids = []
        sequences = []
        targets = []

        for user_idx, items in user_interactions.items():
            items = list(items)
            if len(items) < 2:
                continue

            # For each item (after the first), create a sequence → target pair
            for i in range(1, len(items)):
                seq = items[max(0, i - max_length):i]
                # Pad to max_length
                padded = [0] * (max_length - len(seq)) + seq
                sequences.append(padded)
                user_ids.append(user_idx)
                targets.append(items[i])

        return (
            np.array(user_ids),
            np.array(sequences),
            np.array(targets),
        )

    def load_data(self, interactions: Optional[np.ndarray] = None) -> None:
        """Load and preprocess training data.

        Args:
            interactions: Optional pre-loaded interaction array.
                         If None, attempts to load from config.data_path.
        """
        logger.info("=" * 60)
        logger.info("PHASE 1: Data Loading and Preprocessing")
        logger.info("=" * 60)

        start_time = time.time()

        if interactions is None:
            from src.data.data_loader import DataLoader
            loader = DataLoader(data_path=self.config.data_path)
            interactions = loader.load_interactions()
            self.item_metadata = loader.load_item_metadata()

        # Filter sparse users/items
        interactions = self._filter_sparse_users_items(interactions)

        # Build ID mappings
        self._build_id_mappings(interactions)

        # Re-index interactions
        reindexed = interactions.copy()
        reindexed[:, 0] = np.vectorize(self.user_id_map.get)(interactions[:, 0])
        reindexed[:, 1] = np.vectorize(self.item_id_map.get)(interactions[:, 1])

        # Temporal split
        self.train_interactions, self.val_interactions, self.test_interactions = (
            self._temporal_split(reindexed, self.config.validation_size, self.config.test_size)
        )

        elapsed = time.time() - start_time
        logger.info(f"Data loading completed in {elapsed:.1f}s")

    def train_collaborative_filtering(self) -> None:
        """Train the matrix factorization collaborative filtering model."""
        from src.models.collaborative_filtering import MatrixFactorization

        logger.info("=" * 60)
        logger.info("PHASE 2: Training Collaborative Filtering (Matrix Factorization)")
        logger.info("=" * 60)

        start_time = time.time()
        cfg = self.config

        self.cf_model = MatrixFactorization(
            n_users=self.n_users,
            n_items=self.n_items,
            n_factors=cfg.cf_n_factors,
            regularization=cfg.cf_regularization,
            learning_rate=cfg.cf_learning_rate,
            random_state=cfg.random_state,
        )

        # Prepare training data (user, item, rating)
        train_data = self.train_interactions[:, :3].astype(np.float64)
        history = self.cf_model.fit(
            train_data,
            n_epochs=cfg.cf_epochs,
            batch_size=cfg.cf_batch_size,
            verbose=True,
        )

        # Evaluate on test set
        test_data = self.test_interactions[:, :3].astype(np.float64)
        test_preds = []
        for row in test_data[:10000]:  # Sample for speed
            pred = self.cf_model.predict(int(row[0]), np.array([int(row[1])]))[0]
            test_preds.append(pred)

        test_preds = np.array(test_preds)
        rmse = np.sqrt(np.mean((test_preds - test_data[:10000, 2]) ** 2))

        self.results["cf"] = {
            "training_time": time.time() - start_time,
            "final_rmse": history["rmse"][-1],
            "test_rmse": float(rmse),
            "epochs_trained": len(history["rmse"]),
            "n_factors": cfg.cf_n_factors,
        }

        logger.info(f"  CF Training completed in {self.results['cf']['training_time']:.1f}s")
        logger.info(f"  Train RMSE: {self.results['cf']['final_rmse']:.4f}")
        logger.info(f"  Test RMSE: {self.results['cf']['test_rmse']:.4f}")

        # Save model
        save_path = os.path.join(cfg.model_save_path, "collaborative")
        self.cf_model.save(save_path)

    def train_content_based(self) -> None:
        """Train the content-based filtering model."""
        from src.models.content_based import ContentBasedRecommender

        logger.info("=" * 60)
        logger.info("PHASE 3: Training Content-Based Filtering")
        logger.info("=" * 60)

        start_time = time.time()
        cfg = self.config

        self.cb_model = ContentBasedRecommender(
            n_items=self.n_items,
            embedding_dim=cfg.cb_embedding_dim,
            diversity_penalty=cfg.cb_diversity_penalty,
        )

        # Use item metadata if available, otherwise generate synthetic
        if self.item_metadata:
            self.cb_model.fit(self.item_metadata)
        else:
            logger.warning("No item metadata available, generating synthetic features")
            synthetic_metadata = [
                {
                    "title": f"Item {i}",
                    "description": f"Description for item {i} with various keywords",
                    "tags": [f"tag_{i % 20}", f"cat_{i % 10}"],
                    "category": i % 10,
                }
                for i in range(self.n_items)
            ]
            self.cb_model.fit(synthetic_metadata)

        self.results["cb"] = {
            "training_time": time.time() - start_time,
            "n_items_indexed": self.n_items,
            "embedding_dim": cfg.cb_embedding_dim,
        }

        logger.info(f"  CB Training completed in {self.results['cb']['training_time']:.1f}s")

        save_path = os.path.join(cfg.model_save_path, "content_based")
        self.cb_model.save(save_path)

    def train_neural_recommender(self) -> None:
        """Train the neural recommender (Transformer-based)."""
        import tensorflow as tf
        from src.models.neural_recommender import build_neural_recommender

        logger.info("=" * 60)
        logger.info("PHASE 4: Training Neural Recommender (Transformer)")
        logger.info("=" * 60)

        start_time = time.time()
        cfg = self.config

        # Prepare sequence data
        user_ids, sequences, targets = self._prepare_sequence_data(
            self.train_interactions, cfg.nn_max_seq_length
        )

        # Generate negative samples for training
        negatives = self._generate_negative_samples(self.train_interactions, n_negatives=4)
        neg_user_ids, neg_sequences, neg_targets = self._prepare_sequence_data(
            negatives, cfg.nn_max_seq_length
        )

        # Combine positive and negative samples
        all_users = np.concatenate([user_ids, neg_user_ids])
        all_sequences = np.concatenate([sequences, neg_sequences])
        all_targets = np.concatenate([targets, neg_targets])
        all_labels = np.concatenate([
            np.ones(len(targets)),
            np.zeros(len(neg_targets)),
        ])

        # Shuffle
        shuffle_idx = self._rng.permutation(len(all_labels))
        all_users = all_users[shuffle_idx]
        all_sequences = all_sequences[shuffle_idx]
        all_targets = all_targets[shuffle_idx]
        all_labels = all_labels[shuffle_idx]

        # Build model
        self.nn_model = build_neural_recommender(
            n_users=self.n_users,
            n_items=self.n_items,
            embedding_dim=cfg.nn_embedding_dim,
            n_transformer_layers=cfg.nn_transformer_layers,
            n_attention_heads=cfg.nn_attention_heads,
            learning_rate=cfg.nn_learning_rate,
            dropout_rate=0.3,
        )

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=cfg.nn_early_stopping_patience,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
            ),
        ]

        # Train
        history = self.nn_model.fit(
            x={"user_id": all_users, "item_sequence": all_sequences, "target_item": all_targets},
            y=all_labels,
            validation_split=0.1,
            epochs=cfg.nn_epochs,
            batch_size=cfg.nn_batch_size,
            callbacks=callbacks,
            verbose=1,
        )

        self.results["nn"] = {
            "training_time": time.time() - start_time,
            "epochs_trained": len(history.history["loss"]),
            "final_loss": float(history.history["loss"][-1]),
            "final_val_loss": float(history.history["val_loss"][-1]),
            "best_val_auc": float(max(history.history.get("val_auc", [0]))),
            "embedding_dim": cfg.nn_embedding_dim,
            "transformer_layers": cfg.nn_transformer_layers,
            "attention_heads": cfg.nn_attention_heads,
        }

        logger.info(f"  NN Training completed in {self.results['nn']['training_time']:.1f}s")
        logger.info(f"  Final loss: {self.results['nn']['final_loss']:.4f}")
        logger.info(f"  Best val AUC: {self.results['nn']['best_val_auc']:.4f}")

        # Save model
        save_path = os.path.join(cfg.model_save_path, "neural")
        os.makedirs(save_path, exist_ok=True)
        self.nn_model.save(os.path.join(save_path, "neural_recommender"))

    def train_hybrid(self) -> None:
        """Build and optimize the hybrid ensemble."""
        from src.models.hybrid import HybridRecommender

        logger.info("=" * 60)
        logger.info("PHASE 5: Building Hybrid Ensemble")
        logger.info("=" * 60)

        start_time = time.time()
        cfg = self.config

        self.hybrid_model = HybridRecommender(
            weight_collaborative=cfg.weight_cf,
            weight_content_based=cfg.weight_cb,
            weight_neural=cfg.weight_nn,
            cold_start_threshold=cfg.cold_start_threshold,
            n_items=self.n_items,
        )

        # Set sub-models
        if self.cf_model:
            self.hybrid_model.set_cf_model(self.cf_model)
        if self.cb_model:
            self.hybrid_model.set_cb_model(self.cb_model)
        if self.nn_model:
            self.hybrid_model.set_nn_model(self.nn_model)

        self.results["hybrid"] = {
            "training_time": time.time() - start_time,
            "weights": {
                "collaborative": cfg.weight_cf,
                "content_based": cfg.weight_cb,
                "neural": cfg.weight_nn,
            },
            "cold_start_threshold": cfg.cold_start_threshold,
        }

        logger.info(f"  Hybrid ensemble built in {self.results['hybrid']['training_time']:.1f}s")
        logger.info(f"  Weights: CF={cfg.weight_cf}, CB={cfg.weight_cb}, NN={cfg.weight_nn}")

        save_path = os.path.join(cfg.model_save_path, "hybrid")
        self.hybrid_model.save(save_path)

    def evaluate(self) -> Dict[str, Any]:
        """Evaluate all models on the test set.

        Returns:
            Dictionary of evaluation results per model.
        """
        from src.training.evaluation import ModelEvaluator

        logger.info("=" * 60)
        logger.info("PHASE 6: Model Evaluation")
        logger.info("=" * 60)

        evaluator = ModelEvaluator()

        # Evaluate collaborative filtering
        if self.cf_model:
            self.results["cf"]["evaluation"] = evaluator.evaluate_cf(
                model=self.cf_model,
                test_interactions=self.test_interactions,
                n_items=self.n_items,
                k=10,
            )

        # Evaluate content-based
        if self.cb_model:
            self.results["cb"]["evaluation"] = evaluator.evaluate_cb(
                model=self.cb_model,
                test_interactions=self.test_interactions,
                k=10,
            )

        # Evaluate neural recommender
        if self.nn_model:
            self.results["nn"]["evaluation"] = evaluator.evaluate_nn(
                model=self.nn_model,
                test_interactions=self.test_interactions,
                max_seq_length=self.config.nn_max_seq_length,
                k=10,
            )

        # Evaluate hybrid
        if self.hybrid_model:
            self.results["hybrid"]["evaluation"] = evaluator.evaluate_hybrid(
                model=self.hybrid_model,
                test_interactions=self.test_interactions,
                max_seq_length=self.config.nn_max_seq_length,
                k=10,
            )

        # Print summary
        self._print_evaluation_summary()

        return self.results

    def _print_evaluation_summary(self) -> None:
        """Print a formatted evaluation summary."""
        logger.info("\n" + "=" * 60)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"{'Model':<25} {'Precision@10':<15} {'NDCG@10':<15} {'Recall@10':<15}")
        logger.info("-" * 70)

        for model_name in ["cf", "cb", "nn", "hybrid"]:
            if model_name in self.results and "evaluation" in self.results[model_name]:
                eval_results = self.results[model_name]["evaluation"]
                p10 = eval_results.get("precision_at_10", 0)
                ndcg = eval_results.get("ndcg_at_10", 0)
                recall = eval_results.get("recall_at_10", 0)
                label = {
                    "cf": "Collaborative Filtering",
                    "cb": "Content-Based",
                    "nn": "Neural Recommender",
                    "hybrid": "Hybrid Ensemble",
                }[model_name]
                logger.info(f"{label:<25} {p10:<15.4f} {ndcg:<15.4f} {recall:<15.4f}")

    def log_to_mlflow(self) -> None:
        """Log all training results and models to MLflow."""
        from src.training.mlflow_tracker import MLflowTracker

        logger.info("=" * 60)
        logger.info("PHASE 7: MLflow Experiment Logging")
        logger.info("=" * 60)

        tracker = MLflowTracker(
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
        )

        with tracker.start_run(run_name="hybrid_training_pipeline"):
            # Log parameters
            tracker.log_params({
                "n_users": self.n_users,
                "n_items": self.n_items,
                "n_train": len(self.train_interactions),
                "n_val": len(self.val_interactions),
                "n_test": len(self.test_interactions),
                "weight_cf": self.config.weight_cf,
                "weight_cb": self.config.weight_cb,
                "weight_nn": self.config.weight_nn,
            })

            # Log metrics for each model
            for model_name, model_results in self.results.items():
                if "evaluation" in model_results:
                    for metric_name, metric_value in model_results["evaluation"].items():
                        tracker.log_metric(f"{model_name}_{metric_name}", metric_value)

                # Log training metrics
                for key, value in model_results.items():
                    if isinstance(value, (int, float)) and key != "training_time":
                        tracker.log_metric(f"{model_name}_{key}", value)

            # Log model artifacts
            if self.cf_model:
                tracker.log_model(self.cf_model, "collaborative_filtering")
            if self.nn_model:
                tracker.log_keras_model(self.nn_model, "neural_recommender")

            # Log model metadata
            import json
            tracker.log_artifact_json(
                self.results, "training_results.json"
            )

    def run(self) -> Dict[str, Any]:
        """Execute the complete training pipeline.

        Returns:
            Dictionary with all training results and evaluation metrics.
        """
        logger.info("╔══════════════════════════════════════════════════════════╗")
        logger.info("║   RECOMMENDATION SYSTEM TRAINING PIPELINE               ║")
        logger.info("║   Hybrid: CF + Content-Based + Neural                   ║")
        logger.info("╚══════════════════════════════════════════════════════════╝")

        total_start = time.time()

        try:
            self.load_data()
            self.train_collaborative_filtering()
            self.train_content_based()
            self.train_neural_recommender()
            self.train_hybrid()
            evaluation_results = self.evaluate()
            self.log_to_mlflow()
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}", exc_info=True)
            raise

        total_time = time.time() - total_start
        self.results["total_training_time"] = total_time

        logger.info("\n" + "=" * 60)
        logger.info(f"PIPELINE COMPLETED in {total_time:.1f}s ({total_time/60:.1f} min)")
        logger.info("=" * 60)

        return self.results


if __name__ == "__main__":
    import tensorflow as tf
    from tensorflow import keras

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = TrainingConfig()
    pipeline = TrainingPipeline(config)
    results = pipeline.run()

    print("\n✅ Training complete!")
    print(f"   Models saved to: {config.model_save_path}")
