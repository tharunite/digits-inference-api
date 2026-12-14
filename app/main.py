"""HTTP service in front of the trained digit classifier.

Endpoints:
    GET  /health          liveness plus whether the model is loaded
    POST /predict         one 8x8 image -> digit, confidence, probabilities
    POST /predict/batch   1-256 images in one call

Handlers are plain ``def`` on purpose: the sklearn call is blocking, so FastAPI
runs it in its threadpool and the event loop stays free to accept connections.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.model import LoadedModel, load_model
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    Prediction,
)

STARTED_AT = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once, before the first request is accepted. Nothing
    # downstream ever touches the artifact on disk again.
    app.state.model = load_model()
    yield
    app.state.model = None


app = FastAPI(
    title="Digit classifier inference API",
    version="1.0.0",
    summary="A small trained classifier behind a validated, versioned HTTP API.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return 422 with only location, message and type.

    The default handler echoes the whole request body back inside "input".
    For a 256-sample batch that is a large response, and a NaN pixel makes that
    echoed body unserialisable, which turned a clean 422 into a 500. Returning
    only location, message and type keeps the error small and serialisable.
    """
    detail = [
        {"loc": list(error.get("loc", ())), "msg": error.get("msg", ""), "type": error.get("type", "")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


def _model(request: Request) -> LoadedModel:
    model = getattr(request.app.state, "model", None)
    if model is None:  # only reachable if lifespan did not finish
        raise RuntimeError("model not loaded")
    return model


@app.get("/", include_in_schema=False)
def index() -> dict:
    return {
        "service": "digits-inference-api",
        "version": app.version,
        "endpoints": {"health": "/health", "predict": "/predict", "batch": "/predict/batch", "docs": "/docs"},
    }


@app.get("/health", response_model=HealthResponse, responses={503: {"description": "model not loaded"}})
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    body = HealthResponse(
        status="ok" if model is not None else "unavailable",
        model_loaded=model is not None,
        model_version=model.version if model is not None else None,
        uptime_s=round(time.time() - STARTED_AT, 3),
    )
    # A health check that answers 200 while the model is missing is worse than
    # useless in a container: it keeps a broken instance in the load balancer.
    return body if model is not None else JSONResponse(status_code=503, content=body.model_dump())


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    model = _model(request)
    features = np.asarray([payload.pixels], dtype=np.float64)

    started = time.perf_counter()
    labels, probabilities = model.predict(features)
    latency_ms = (time.perf_counter() - started) * 1000

    row = probabilities[0]
    return PredictResponse(
        digit=int(labels[0]),
        confidence=float(row.max()),
        probabilities=[round(float(p), 6) for p in row],
        model_version=model.version,
        latency_ms=round(latency_ms, 3),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    model = _model(request)
    features = np.asarray(payload.samples, dtype=np.float64)

    started = time.perf_counter()
    labels, probabilities = model.predict(features)
    latency_ms = (time.perf_counter() - started) * 1000

    predictions = [
        Prediction(
            digit=int(label),
            confidence=float(row.max()),
            probabilities=[round(float(p), 6) for p in row],
        )
        for label, row in zip(labels, probabilities)
    ]
    return BatchPredictResponse(
        predictions=predictions,
        count=len(predictions),
        model_version=model.version,
        latency_ms=round(latency_ms, 3),
    )
