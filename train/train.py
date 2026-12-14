"""Train the digit classifier and write the two artifacts the API serves.

    python -m train.train

Dataset: scikit-learn's bundled 8x8 digits set (1,797 images, values 0-16).
Values are multiplied by 255/16 so the artifact matches the API contract, which
takes 0-255 pixel intensities. The scaling is constant, and the pipeline
standardises anyway, so it does not change the result.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
SEED = 0
VERSION = "digits-logreg-1.0.0"


def main() -> None:
    digits = load_digits()
    X = digits.data.astype(np.float64) * (255.0 / 16.0)  # 0-16 -> 0-255, matching the API
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
        ]
    )

    started = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - started

    predictions = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))
    matrix = confusion_matrix(y_test, predictions).tolist()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "model.joblib"
    joblib.dump(pipeline, model_path, compress=3)

    meta = {
        "version": VERSION,
        "dataset": "sklearn.datasets.load_digits (8x8 grayscale digits, 1797 images)",
        "features": 64,
        "feature_spec": {
            "name": "pixels",
            "length": 64,
            "range": [0, 255],
            "layout": "8x8 row-major",
            "note": "dataset values are 0-16 and are multiplied by 255/16 at train time",
        },
        "classes": [int(c) for c in pipeline.classes_],
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "test_accuracy": round(accuracy, 4),
        "confusion_matrix": matrix,
        "train_seconds": round(train_seconds, 3),
        "model_bytes": model_path.stat().st_size,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "seed": SEED,
    }
    (ARTIFACT_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"version        {VERSION}")
    print(f"train rows     {meta['n_train']}   test rows {meta['n_test']}")
    print(f"test accuracy  {accuracy:.4f}")
    print(f"train time     {train_seconds:.3f}s")
    print(f"artifact       {model_path} ({meta['model_bytes']} bytes)")
    print(f"metadata       {ARTIFACT_DIR / 'model_meta.json'}")


if __name__ == "__main__":
    main()
