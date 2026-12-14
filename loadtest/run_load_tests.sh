#!/usr/bin/env bash
# Start the API on localhost, run the load tests, stop it again.
# Results land in loadtest/results_*.json and are the numbers quoted in README.md.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-8000}"
BASE="http://127.0.0.1:${PORT}"

python3 -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" --workers 1 --log-level warning &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl -sf "${BASE}/health" >/dev/null 2>&1; then break; fi
  sleep 0.25
done
curl -sf "${BASE}/health" >/dev/null || { echo "server did not come up" >&2; exit 1; }

run() {  # label concurrency duration batch
  python3 loadtest/loadtest.py --url "$BASE" --concurrency "$2" --duration "$3" \
    --batch "$4" --label "$1" --out "loadtest/results_${1}.json" >/dev/null
  echo "--- $1 ---"
  python3 - "$1" <<'PY'
import json, sys
label = sys.argv[1]
s = json.load(open(f"loadtest/results_{label}.json"))
lat = s["client_latency_ms"]; srv = s["server_inference_ms"]
print(f"{s['throughput_rps']} req/s  errors {s['errors']}/{s['requests']}  "
      f"p50 {lat['p50']} ms  p95 {lat['p95']} ms  p99 {lat['p99']} ms  "
      f"server p50 {srv['p50']} ms")
PY
}

run c1  1  15 1
run c8  8  15 1
run c32 32 15 1
run b32 4  10 32
