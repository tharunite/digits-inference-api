"""Closed-loop load test for the inference API.

Each of C workers sends requests back to back until the deadline, so the test
measures how the service behaves at a fixed concurrency. Latency is measured
client-side around the HTTP call; the server-side inference time reported by
the API is collected too, so queueing and network time can be separated from
model time.

    python loadtest/loadtest.py --url http://127.0.0.1:8000/predict \
        --concurrency 8 --duration 15 --out loadtest/results_c8.json

Reported numbers: request throughput, error rate, and p50/p90/p95/p99 latency.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np

DEFAULT_PIXELS = [
    # one 8x8 digit, 0-255, row-major
    0, 0, 20, 240, 220, 30, 0, 0,
    0, 0, 130, 250, 250, 140, 0, 0,
    0, 10, 240, 120, 200, 250, 40, 0,
    0, 0, 250, 60, 0, 250, 90, 0,
    0, 0, 250, 90, 20, 250, 80, 0,
    0, 0, 200, 230, 250, 240, 30, 0,
    0, 0, 20, 120, 130, 20, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
]


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else float("nan")


def summarize(label: str, latencies: list[float], server_ms: list[float], elapsed: float, errors: list[str]) -> dict:
    total = len(latencies) + len(errors)
    summary = {
        "label": label,
        "concurrency": None,  # filled by caller
        "requests": total,
        "ok": len(latencies),
        "errors": len(errors),
        "error_rate": round(len(errors) / total, 4) if total else None,
        "elapsed_s": round(elapsed, 3),
        "throughput_rps": round(len(latencies) / elapsed, 1) if elapsed > 0 else None,
        "client_latency_ms": {
            "min": round(min(latencies), 2) if latencies else None,
            "mean": round(float(np.mean(latencies)), 2) if latencies else None,
            "p50": round(percentile(latencies, 50), 2),
            "p90": round(percentile(latencies, 90), 2),
            "p95": round(percentile(latencies, 95), 2),
            "p99": round(percentile(latencies, 99), 2),
            "max": round(max(latencies), 2) if latencies else None,
        },
        "server_inference_ms": {
            "mean": round(float(np.mean(server_ms)), 3) if server_ms else None,
            "p50": round(percentile(server_ms, 50), 3),
            "p95": round(percentile(server_ms, 95), 3),
            "p99": round(percentile(server_ms, 99), 3),
        },
        "sample_errors": errors[:5],
    }
    return summary


async def worker(client: httpx.AsyncClient, url: str, body: dict, deadline: float,
                 latencies: list[float], server_ms: list[float], errors: list[str]) -> None:
    while time.perf_counter() < deadline:
        started = time.perf_counter()
        try:
            response = await client.post(url, json=body)
            client_ms = (time.perf_counter() - started) * 1000
            if response.status_code != 200:
                errors.append(f"HTTP {response.status_code}: {response.text[:120]}")
                continue
            latencies.append(client_ms)
            payload = response.json()
            if isinstance(payload, dict):
                if "latency_ms" in payload:
                    server_ms.append(float(payload["latency_ms"]))
        except Exception as exc:  # noqa: BLE001 - a failed request is a data point
            errors.append(f"{type(exc).__name__}: {exc}"[:160])


async def run(args: argparse.Namespace) -> dict:
    if args.batch > 1:
        body = {"samples": [DEFAULT_PIXELS] * args.batch}
        target = args.url.rstrip("/") + "/predict/batch"
    else:
        body = {"pixels": DEFAULT_PIXELS}
        target = args.url.rstrip("/") + "/predict"

    limits = httpx.Limits(max_connections=args.concurrency * 2, max_keepalive_connections=args.concurrency * 2)
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        # warm-up: connection setup, model already loaded, but let the threadpool spin up
        for _ in range(args.warmup):
            await client.post(target, json=body)

        latencies: list[float] = []
        server_ms: list[float] = []
        errors: list[str] = []
        started = time.perf_counter()
        deadline = started + args.duration
        await asyncio.gather(*[
            worker(client, target, body, deadline, latencies, server_ms, errors)
            for _ in range(args.concurrency)
        ])
        elapsed = time.perf_counter() - started

    summary = summarize(args.label or target, latencies, server_ms, elapsed, errors)
    summary["concurrency"] = args.concurrency
    summary["batch_size"] = args.batch
    summary["url"] = target
    summary["duration_s"] = args.duration
    summary["warmup_requests"] = args.warmup
    if args.batch > 1:
        summary["throughput_samples_rps"] = round(summary["throughput_rps"] * args.batch, 1)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop load test")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--duration", type=float, default=10.0, help="seconds of measured load")
    parser.add_argument("--warmup", type=int, default=10, help="unmeasured requests before timing")
    parser.add_argument("--batch", type=int, default=1, help="images per request (>1 hits /predict/batch)")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default="", help="write the summary JSON here")
    args = parser.parse_args()

    summary = asyncio.run(run(args))
    print(json.dumps(summary, indent=2))
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
