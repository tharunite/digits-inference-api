"""Smoke tests for the API: startup, a correct prediction, and the validation edges."""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from app.main import app

SEED = 0


@pytest.fixture(scope="module")
def client():
    # Entering the context manager runs the lifespan handler, so the model is
    # loaded exactly once for the whole module, the way the server loads it.
    with TestClient(app) as test_client:
        yield test_client


def _test_rows() -> tuple[np.ndarray, np.ndarray]:
    digits = load_digits()
    X = digits.data.astype(float) * (255.0 / 16.0)
    _, X_test, _, y_test = train_test_split(
        X, digits.target, test_size=0.2, random_state=SEED, stratify=digits.target
    )
    return X_test, y_test


def test_health_reports_loaded_model(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_predict_returns_the_right_digit(client) -> None:
    X_test, y_test = _test_rows()
    correct = 0
    for pixels, label in zip(X_test[:10], y_test[:10]):
        response = client.post("/predict", json={"pixels": pixels.tolist()})
        assert response.status_code == 200
        body = response.json()
        assert len(body["probabilities"]) == 10
        assert 0.0 <= body["confidence"] <= 1.0
        correct += int(body["digit"] == int(label))
    assert correct >= 8  # the model scores ~97% on this split


def test_batch_matches_single_predictions(client) -> None:
    X_test, _ = _test_rows()
    rows = [row.tolist() for row in X_test[:5]]
    batch = client.post("/predict/batch", json={"samples": rows})
    assert batch.status_code == 200
    assert batch.json()["count"] == 5
    for row, prediction in zip(rows, batch.json()["predictions"]):
        single = client.post("/predict", json={"pixels": row}).json()
        assert prediction["digit"] == single["digit"]


def test_rejects_wrong_length(client) -> None:
    response = client.post("/predict", json={"pixels": [0.0] * 63})
    assert response.status_code == 422


def test_rejects_out_of_range_pixel(client) -> None:
    response = client.post("/predict", json={"pixels": [0.0] * 63 + [300.0]})
    assert response.status_code == 422


def test_rejects_nan_pixel(client) -> None:
    # httpx refuses to serialise NaN, so send the body as a raw string the way
    # a permissive client (or a proxy) could. Before the custom validation
    # handler this returned 500: the error body echoed the NaN input.
    body = '{"pixels": ' + json.dumps([0.0] * 63 + [float("nan")]) + "}"
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"]


def test_rejects_missing_field(client) -> None:
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_rejects_empty_batch(client) -> None:
    response = client.post("/predict/batch", json={"samples": []})
    assert response.status_code == 422


def test_rejects_ragged_batch(client) -> None:
    response = client.post("/predict/batch", json={"samples": [[0.0] * 64, [0.0] * 10]})
    assert response.status_code == 422


def test_unknown_route_is_404(client) -> None:
    assert client.get("/nope").status_code == 404
