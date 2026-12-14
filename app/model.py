"""Model loading and inference.

The artifact is a scikit-learn Pipeline (StandardScaler -> LogisticRegression)
trained by ``train/train.py``. It is loaded from disk exactly once per process,
inside the FastAPI lifespan handler, and then shared by every request.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
META_PATH = ARTIFACT_DIR / "model_meta.json"

FEATURES = 64


@dataclass(frozen=True)
class LoadedModel:
    """A model plus the metadata written by the training script."""

    pipeline: object
    meta: dict
    load_ms: float

    @property
    def version(self) -> str:
        return self.meta["version"]

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (predicted digit per row, probability matrix per row).

        Column j of the probability matrix is the probability of digit j,
        because the classifier's classes_ are 0..9 in order.
        """
        labels = self.pipeline.predict(features)
        probabilities = self.pipeline.predict_proba(features)
        return labels, probabilities


def load_model(model_path: Path = MODEL_PATH, meta_path: Path = META_PATH) -> LoadedModel:
    started = time.perf_counter()
    pipeline = joblib.load(model_path)
    meta = json.loads(meta_path.read_text())
    load_ms = (time.perf_counter() - started) * 1000
    return LoadedModel(pipeline=pipeline, meta=meta, load_ms=round(load_ms, 3))
