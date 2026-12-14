"""Request and response models.

Validation lives here rather than in the handlers: pydantic rejects a bad
payload with a 422 and a machine-readable list of problems before any handler
code runs.
"""
from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field, field_validator

FEATURES = 64
MAX_BATCH = 256

class PredictRequest(BaseModel):
    pixels: List[float] = Field(
        ...,
        min_length=FEATURES,
        max_length=FEATURES,
        description="64 pixel intensities (0-255) of an 8x8 image, row-major",
    )

    @field_validator("pixels")
    @classmethod
    def _bounded(cls, pixels: List[float]) -> List[float]:
        for i, value in enumerate(pixels):
            if not isinstance(value, (int, float)):
                raise ValueError(f"pixel {i} is not a number")
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"pixel {i} must be finite")
            if not 0.0 <= float(value) <= 255.0:
                raise ValueError(f"pixel {i}={value} is outside 0-255")
        return pixels


class BatchPredictRequest(BaseModel):
    samples: List[List[float]] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH,
        description=f"1-{MAX_BATCH} images, each 64 pixel intensities (0-255)",
    )

    @field_validator("samples")
    @classmethod
    def _rows(cls, rows: List[List[float]]) -> List[List[float]]:
        for i, row in enumerate(rows):
            if len(row) != FEATURES:
                raise ValueError(f"sample {i} has {len(row)} values, expected {FEATURES}")
            for j, value in enumerate(row):
                if value != value or value in (float("inf"), float("-inf")):
                    raise ValueError(f"sample {i} pixel {j} must be finite")
                if not 0.0 <= float(value) <= 255.0:
                    raise ValueError(f"sample {i} pixel {j}={value} is outside 0-255")
        return rows


class Prediction(BaseModel):
    digit: int = Field(..., ge=0, le=9)
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: List[float] = Field(..., min_length=10, max_length=10)


class PredictResponse(Prediction):
    model_version: str
    latency_ms: float = Field(..., description="inference time measured inside the handler")


class BatchPredictResponse(BaseModel):
    predictions: List[Prediction]
    count: int
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    uptime_s: float
