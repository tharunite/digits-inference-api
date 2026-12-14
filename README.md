# digits-inference-api

A trained classifier behind an HTTP API: FastAPI service, request/response schemas, input validation, a health endpoint, a Dockerfile and a compose file that starts it with one command, and a load test whose measured latency percentiles and throughput are quoted below.

The model is deliberately small. The point of the project is the serving layer around it: a validated contract, a model that is loaded once, a container that starts the same way every time, and numbers instead of guesses about how fast it goes.

## Repository layout

| Path | What it is |
| --- | --- |
| `app/main.py` | FastAPI app, lifespan handler, endpoints, validation error handler |
| `app/schemas.py` | Pydantic request and response models |
| `app/model.py` | Loads the artifact once and wraps inference |
| `train/train.py` | Trains the model, writes `artifacts/model.joblib` and `model_meta.json` |
| `artifacts/` | The trained model (7 KB) and its metadata, committed so the image builds without training |
| `tests/test_api.py` | 10 tests: startup, predictions, batch, validation edges |
| `loadtest/loadtest.py` | Closed-loop load generator, prints percentiles and throughput |
| `loadtest/run_load_tests.sh` | Starts the server, runs four scenarios, writes `results_*.json` |
| `Dockerfile`, `docker-compose.yml` | One-command container |

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | 200 with model status and version; 503 if the model is not loaded |
| POST | `/predict` | One 8x8 image (64 pixel values) -> digit, confidence, all 10 probabilities |
| POST | `/predict/batch` | 1-256 images in one call |
| GET | `/docs` | Generated OpenAPI documentation |

```bash
curl -s localhost:8000/health
# {"status":"ok","model_loaded":true,"model_version":"digits-logreg-1.0.0","uptime_s":0.711}

curl -s -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"pixels": [0,0,111.6,127.5,207.2,255,239.1,15.9, ... 56 more values]}'
# {"digit":7,"confidence":0.9994,"probabilities":[...10 values...],
#  "model_version":"digits-logreg-1.0.0","latency_ms":0.844}
```

`latency_ms` is measured inside the handler around `pipeline.predict`, so it is model time only, not network or queueing time. That separation is what makes the load-test numbers readable.

## Why FastAPI

- **The schema is the contract.** The same Pydantic models validate requests, serialise responses and generate `/docs`. There is no second description of the API to drift out of date, and a bad payload is rejected with a 422 before the handler runs.
- **Typed responses are checked on the way out.** `response_model` validates what the handler returns, so a wrong-shaped response fails loudly during development instead of reaching a client.
- **Sync handlers get a threadpool.** `predict` is a plain `def`, so the blocking scikit-learn call runs off the event loop and the server keeps accepting connections while a batch is being scored.
- **It is small.** One file of routing plus two files of schema and model code. Flask would need a validation library bolted on and still not generate the docs; Django is a lot of framework for one endpoint.

The cost is per-request Pydantic validation, which is real but small next to the HTTP round trip here (see the load test).

## Design

**Request path.** uvicorn accepts the connection, the ASGI app routes it, Pydantic validates and coerces the body, the handler runs in the threadpool, the pipeline scores, the response model serialises the result.

**The model is loaded once, at startup.** `lifespan` calls `load_model()` before the first request is accepted and stores it on `app.state`. Every request reuses that object. `joblib.load` of this artifact takes a median of 0.45 ms, which is what each request would pay if loading happened inside the handler, plus a fresh 7 KB deserialisation and garbage on every call. Loading at startup also means the process either starts healthy or fails immediately, instead of failing on the first user request.

**Health that can fail.** `/health` returns 503 when the model is missing. A check that answers 200 while the model is absent keeps a broken container in rotation, which is worse than no check at all.

**Validation, not trust.** Each request must carry exactly 64 finite values in 0-255; batches must be 1-256 rows of exactly 64 values. `NaN`, `inf`, wrong lengths, ragged batches and missing fields are all rejected with 422 before reaching numpy.

**Versioned responses.** Every prediction carries `model_version` read from `artifacts/model_meta.json`, so a stored prediction can be traced back to the artifact that produced it.

**One worker, model in process.** No cache, queue or external service sits between the request and the model. That keeps the deployment one container and makes the load-test numbers mean something.

## The model

A scikit-learn `Pipeline(StandardScaler -> LogisticRegression)` trained on `sklearn.datasets.load_digits`: 1,797 8x8 grayscale digit images, 1,437 for training and 360 held out, split with `random_state=0` and stratification.

| | |
| --- | --- |
| Test accuracy | 0.9667 |
| Training time | 0.023 s |
| Artifact size | 7,132 bytes |
| Version | `digits-logreg-1.0.0` |
| Input | 64 values, 0-255, row-major 8x8 |

The dataset stores values 0-16 and the training script multiplies by 255/16 so the artifact matches the API's 0-255 contract; the scaling is constant and the pipeline standardises anyway, so it does not change accuracy. Retrain with `python -m train.train`; the metadata file records accuracy, the confusion matrix, library versions and the timestamp.

## Run it

Local:

```bash
pip install -r requirements.txt
python -m train.train                 # optional: the artifact is committed
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Container, one command:

```bash
docker compose up --build
curl localhost:8000/health
```

The image is `python:3.11-slim`, installs dependencies before copying code so the layer caches, runs as a non-root user, ships the trained artifact, and declares a `HEALTHCHECK` that polls `/health`.

Tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q        # 10 passed
```

## Load test

Method: closed-loop. Each of C workers sends requests back to back for a fixed duration after a warm-up, so the test measures the service at a fixed concurrency rather than at a fixed arrival rate. Latency is measured client-side around the HTTP call, and the server-side `latency_ms` is collected from the same responses. Percentiles are computed over every successful request in the window.

```bash
./loadtest/run_load_tests.sh
```

Environment: one vCPU (Intel Xeon Platinum 8375C @ 2.90 GHz), 2 GB RAM, Python 3.10.12, uvicorn 0.54.0, one worker. The load generator ran on the same machine, so client and server shared that single core.

Measured (15 s per scenario, 10 s for the batch scenario, zero errors in all four):

| Scenario | Throughput | p50 | p95 | p99 | Server inference p50 |
| --- | --- | --- | --- | --- | --- |
| 1 client, single image | 335.6 req/s | 2.88 ms | 3.55 ms | 4.69 ms | 0.56 ms |
| 8 clients, single image | 304.4 req/s | 20.46 ms | 61.13 ms | 120.65 ms | 0.57 ms |
| 32 clients, single image | 223.9 req/s | 92.64 ms | 425.14 ms | 636.82 ms | 0.57 ms |
| 4 clients, batch of 32 | 224.3 req/s (7,178 images/s) | 17.37 ms | 22.33 ms | 26.12 ms | 0.57 ms |

What the numbers say:

- Inference stays at about 0.6 ms at every concurrency. The model is not the bottleneck.
- Throughput peaked at concurrency 1 and fell as concurrency rose. On one core, extra clients cannot buy throughput; they only queue, which is what p99 going from 4.69 ms to 637 ms while inference stayed flat shows. Part of that is the load generator competing for the same core.
- At concurrency 1, client p50 (2.88 ms) minus server inference (0.56 ms) leaves about 2.3 ms of HTTP, JSON and client overhead per request. That is the floor for this setup.
- Batching amortises the per-request cost: 32 images per call reached 7,178 images/s, about 21x the single-image rate, at the cost of a larger body and more memory per request.
- Repeat runs: 336-384 req/s at concurrency 1, 304-363 at 8, 219-243 at 32, and 218-235 (7.0-7.5k images/s) for the batch scenario. The curve had the same shape every time; the absolute numbers move with what else the machine is doing.

These numbers describe one small single-core machine, not a production deployment. They are useful for the shape of the curve, not as a capacity plan.

## What I would change in production

- **Several workers, sized to the cores.** `--workers N` gives one model copy per worker: more throughput, more RAM. At some point the copy is better shared behind a dedicated inference server than duplicated per process.
- **Measure from outside the box.** A load generator on the same host competes for the CPU it is measuring. Separate host, and server-side metrics (a latency histogram, not just client timings).
- **Split liveness from readiness.** `/healthz` for the process, `/readyz` for "model loaded and warm", wired to the orchestrator's probes so a starting container is not sent traffic.
- **A model registry instead of a committed artifact.** Fetch the artifact at startup by version, verify a checksum, record the version in a response header, and support rolling a new version out behind the same API contract.
- **Limits and auth.** Request body size caps, per-request timeouts, rate limiting, an API key or OAuth, CORS only where needed. None of that is here because it is not what this project is demonstrating.
- **Observability.** Structured logs with a request id and duration, OpenTelemetry traces, and an error-rate alert. Right now a 500 shows up only in uvicorn's log.
- **Graceful shutdown and draining**, so an in-flight batch is finished before the process exits.
- **If the model grows:** dynamic batching, or export to ONNX and serve it with a runtime that releases the GIL properly. The HTTP contract stays the same, which is the point of having one.
- **A real input path.** Accepting 64 floats assumes the image is already preprocessed. In production I would accept an upload, run preprocessing as a separate versioned step, and keep the classifier's contract unchanged.
- **CI.** Tests, image build, a container smoke test against `/health` and one prediction, then the load test against a staging deploy.

## What I learned

- I measured `joblib.load` at a 0.45 ms median, which is what every request would pay if the model were loaded inside the handler, along with a fresh 7 KB deserialisation each time. Loading it once in the lifespan handler means the first request is as fast as the rest.
- A `NaN` in the payload turned a 422 into a 500. Pydantic rejected the input correctly, then the default error handler tried to echo the request body back and the body was not JSON-serialisable. I wrote a handler that returns only the location, message and error type, and the response is smaller for batch requests too.
- Throughput did not rise with concurrency. I expected more clients to mean more requests per second; on one core they only queue. The p99 moving from 4.69 ms to 637 ms while inference stayed around 0.6 ms made the bottleneck obvious in a way I could not have guessed from reading the code.
- Sync handlers in FastAPI run in a threadpool, not on the event loop. That is why a blocking scikit-learn call does not stop the server from accepting connections.
- Writing the schemas first made most of the tests trivial: six of the ten just assert that a malformed payload is rejected.
- The artifact belongs in the image. A container that trains or downloads its model at start-up is slower to boot and adds a failure mode that is hard to see from outside.

## What I ran

- `python -m train.train`: trained, wrote both artifacts, test accuracy 0.9667.
- `python -m pytest -q`: 10 passed.
- Ran the server with uvicorn and called `/health`, `/predict` with a real digit, `/predict/batch`, and malformed payloads (63 values, 300, NaN, empty batch, ragged batch) by hand: 200s where expected, 422s where expected.
- `./loadtest/run_load_tests.sh`: the four scenarios and the numbers in the table above.
