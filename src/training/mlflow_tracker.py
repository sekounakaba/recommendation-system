"""
MLflow Experiment Tracking — Centralized tracking for model experiments.

Provides a unified interface for:
- Creating and managing MLflow experiments
- Logging parameters, metrics, and artifacts
- Registering models in the MLflow Model Registry
- Managing model lifecycle (Staging → Production)

Author: Sekouna KABA
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class MLflowTracker:
    """MLflow experiment tracking wrapper for the recommendation system.

    Simplifies the MLflow API for common operations in the training
    pipeline, providing a clean interface for logging parameters,
    metrics, and model artifacts.
    """

    def __init__(
        self,
        tracking_uri: str = "http://localhost:5000",
        experiment_name: str = "recommendation_system",
        artifact_location: Optional[str] = None,
    ):
        """Initialize the MLflow tracker.

        Args:
            tracking_uri: MLflow tracking server URI.
            experiment_name: Name of the MLflow experiment.
            artifact_location: Optional custom artifact location.
        """
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.artifact_location = artifact_location

        self._mlflow = None
        self._experiment_id = None
        self._run = None
        self._active = False

    def _import_mlflow(self):
        """Lazy import MLflow to avoid import errors when not tracking."""
        if self._mlflow is None:
            import mlflow
            self._mlflow = mlflow

    def setup_experiment(self) -> str:
        """Set up the MLflow experiment.

        Creates or retrieves the experiment, returning its ID.

        Returns:
            MLflow experiment ID.
        """
        self._import_mlflow()
        mlflow = self._mlflow

        mlflow.set_tracking_uri(self.tracking_uri)

        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            logger.info(f"Creating MLflow experiment: {self.experiment_name}")
            self._experiment_id = mlflow.create_experiment(
                name=self.experiment_name,
                artifact_location=self.artifact_location,
            )
        else:
            self._experiment_id = experiment.experiment_id

        mlflow.set_experiment(self.experiment_name)
        logger.info(f"MLflow experiment ready: {self.experiment_name} (ID: {self._experiment_id})")

        return self._experiment_id

    def start_run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> "MLflowTracker":
        """Start a new MLflow run.

        Args:
            run_name: Optional run name.
            tags: Optional dictionary of tags.

        Returns:
            Self (for context manager usage).
        """
        self._import_mlflow()
        self.setup_experiment()

        self._run = self._mlflow.start_run(run_name=run_name)

        # Set default tags
        default_tags = {
            "project": "recommendation-system",
            "author": "Sekouna KABA",
            "framework": "tensorflow",
            "timestamp": datetime.utcnow().isoformat(),
        }
        if tags:
            default_tags.update(tags)

        for key, value in default_tags.items():
            self._mlflow.set_tag(key, value)

        self._active = True
        logger.info(f"MLflow run started: {run_name or 'unnamed'} (ID: {self._run.info.run_id})")

        return self

    def end_run(self) -> None:
        """End the active MLflow run."""
        if self._active and self._mlflow:
            self._mlflow.end_run()
            self._active = False
            self._run = None
            logger.info("MLflow run ended")

    def __enter__(self) -> "MLflowTracker":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.end_run()

    def log_params(self, params: Dict[str, Any]) -> None:
        """Log parameters to the active run.

        Args:
            params: Dictionary of parameter names and values.
        """
        if not self._active:
            return

        for key, value in params.items():
            try:
                self._mlflow.log_param(key, value)
            except Exception as e:
                logger.warning(f"Failed to log param {key}: {e}")

    def log_param(self, key: str, value: Any) -> None:
        """Log a single parameter.

        Args:
            key: Parameter name.
            value: Parameter value.
        """
        self.log_params({key: value})

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log metrics to the active run.

        Args:
            metrics: Dictionary of metric names and values.
            step: Optional step number (epoch, batch, etc.).
        """
        if not self._active:
            return

        for key, value in metrics.items():
            try:
                self._mlflow.log_metric(key, float(value), step=step)
            except Exception as e:
                logger.warning(f"Failed to log metric {key}: {e}")

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a single metric.

        Args:
            key: Metric name.
            value: Metric value.
            step: Optional step number.
        """
        self.log_metrics({key: value}, step=step)

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        """Log a local file or directory as an artifact.

        Args:
            local_path: Path to the local file or directory.
            artifact_path: Optional artifact path within the run.
        """
        if not self._active:
            return

        try:
            self._mlflow.log_artifact(local_path, artifact_path=artifact_path)
        except Exception as e:
            logger.warning(f"Failed to log artifact {local_path}: {e}")

    def log_artifact_json(
        self,
        data: Any,
        artifact_path: str,
    ) -> None:
        """Log a JSON-serializable object as an artifact.

        Args:
            data: JSON-serializable data.
            artifact_path: Artifact path (filename).
        """
        if not self._active:
            return

        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False
            ) as f:
                json.dump(data, f, indent=2, default=str)
                temp_path = f.name

            dir_path, file_name = os.path.split(artifact_path)
            self._mlflow.log_artifact(temp_path, artifact_path=dir_path)
            os.unlink(temp_path)
        except Exception as e:
            logger.warning(f"Failed to log JSON artifact {artifact_path}: {e}")

    def log_model(self, model: Any, artifact_path: str) -> None:
        """Log a scikit-learn style model.

        Args:
            model: Model object with save/load methods.
            artifact_path: Artifact path for the model.
        """
        if not self._active:
            return

        try:
            # Use custom model saving
            import tempfile
            temp_dir = tempfile.mkdtemp()
            model_path = os.path.join(temp_dir, "model")

            if hasattr(model, "save"):
                model.save(model_path)

            self._mlflow.log_artifact(model_path, artifact_path=artifact_path)

            # Clean up
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception as e:
            logger.warning(f"Failed to log model {artifact_path}: {e}")

    def log_keras_model(
        self,
        model: Any,
        artifact_path: str,
        registered_model_name: Optional[str] = None,
    ) -> None:
        """Log a Keras/TensorFlow model.

        Args:
            model: Keras model instance.
            artifact_path: Artifact path.
            registered_model_name: Optional name for model registry.
        """
        if not self._active:
            return

        try:
            self._mlflow.keras.log_model(
                model,
                artifact_path=artifact_path,
                registered_model_name=registered_model_name,
            )
            logger.info(f"Keras model logged to {artifact_path}")
        except Exception as e:
            logger.warning(f"Failed to log Keras model: {e}")

    def register_model(
        self,
        model_name: str,
        model_path: Optional[str] = None,
        stage: str = "None",
        description: Optional[str] = None,
    ) -> Optional[str]:
        """Register a model in the MLflow Model Registry.

        Args:
            model_name: Name for the registered model.
            model_path: Path to the model artifact.
            stage: Initial stage (None, Staging, Production, Archived).
            description: Optional model description.

        Returns:
            Registered model version, or None on failure.
        """
        self._import_mlflow()
        mlflow = self._mlflow

        try:
            # Create or get registered model
            client = mlflow.tracking.MlflowClient()

            try:
                client.create_registered_model(model_name)
                logger.info(f"Created registered model: {model_name}")
            except Exception:
                pass  # Model already exists

            # Get the latest run's model URI
            if model_path is None and self._run:
                run_id = self._run.info.run_id
                model_path = f"runs:/{run_id}/model"

            if model_path is None:
                logger.warning("No model path available for registration")
                return None

            # Create model version
            source_uri = model_path if not model_path.startswith("runs:") else model_path
            model_version = client.create_model_version(
                name=model_name,
                source=source_uri,
                run_id=self._run.info.run_id if self._run else None,
                description=description,
            )

            # Transition to specified stage
            if stage and stage != "None":
                client.transition_model_version_stage(
                    name=model_name,
                    version=model_version.version,
                    stage=stage,
                )

            logger.info(
                f"Model registered: {model_name} v{model_version.version} (stage: {stage})"
            )
            return model_version.version

        except Exception as e:
            logger.error(f"Failed to register model: {e}")
            return None

    def get_best_run(
        self,
        metric: str = "hybrid_precision_at_10",
        direction: str = "maximize",
    ) -> Optional[Dict[str, Any]]:
        """Get the best run based on a specific metric.

        Args:
            metric: Metric name to optimize.
            direction: 'maximize' or 'minimize'.

        Returns:
            Dictionary with best run info, or None.
        """
        self._import_mlflow()
        mlflow = self._mlflow

        try:
            self.setup_experiment()
            client = mlflow.tracking.MlflowClient()

            runs = client.search_runs(
                experiment_ids=[self._experiment_id],
                order_by=[f"metrics.{metric} {'DESC' if direction == 'maximize' else 'ASC'}"],
                max_results=1,
            )

            if runs:
                run = runs[0]
                return {
                    "run_id": run.info.run_id,
                    "metrics": run.data.metrics,
                    "params": run.data.params,
                    "artifact_uri": run.info.artifact_uri,
                }
        except Exception as e:
            logger.warning(f"Failed to get best run: {e}")

        return None

    def get_run_history(
        self,
        metric: str = "loss",
        run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Get the metric history for a run.

        Args:
            metric: Metric name.
            run_id: Optional run ID. Uses active run if None.

        Returns:
            List of metric history entries.
        """
        self._import_mlflow()

        try:
            if run_id is None and self._run:
                run_id = self._run.info.run_id

            if run_id is None:
                return []

            client = self._mlflow.tracking.MlflowClient()
            history = client.get_metric_history(run_id, metric)

            return [
                {"step": h.step, "value": h.value, "timestamp": h.timestamp}
                for h in history
            ]
        except Exception as e:
            logger.warning(f"Failed to get run history: {e}")
            return []

    def compare_runs(
        self,
        run_ids: List[str],
        metrics: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Compare multiple runs side by side.

        Args:
            run_ids: List of run IDs to compare.
            metrics: Optional list of metrics to compare.

        Returns:
            List of run comparison dictionaries.
        """
        self._import_mlflow()

        try:
            client = self._mlflow.tracking.MlflowClient()
            comparisons = []

            for run_id in run_ids:
                run = client.get_run(run_id)
                run_data = {
                    "run_id": run_id,
                    "params": dict(run.data.params),
                    "metrics": {},
                }

                if metrics:
                    for m in metrics:
                        run_data["metrics"][m] = run.data.metrics.get(m)
                else:
                    run_data["metrics"] = dict(run.data.metrics)

                comparisons.append(run_data)

            return comparisons

        except Exception as e:
            logger.warning(f"Failed to compare runs: {e}")
            return []
