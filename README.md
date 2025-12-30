# Anomaly Detection API (Time Series)

A small FastAPI service that trains and serves an anomaly detector **per `series_id`**

## What this project delivers

- **Train per `series_id`** (`POST /fit/{series_id}`) and **predict per `series_id`** (`POST /predict/{series_id}`)
- **Model versioning** per series (`v1`, `v2`, …)
- **Persistence on disk** (model survives restart)
- **Healthcheck** with simple latency stats (**avg / p95**) for training and inference
- **Per-series training lock** to prevent concurrent version collisions
- **Automated tests** (including **persistence across “restart”**)
- **Benchmarks**:
  - **Sequential benchmark (primary)**
  - **Parallel benchmark (extra / optional)**

---

## Baseline model

**Model:** mean/std thresholding (z-score style).  
**Anomaly rule (improvement applied):** a point is anomalous if it is **outside**:

`[mean - 3*std, mean + 3*std]`

> The original baseline in the case example only flagged high anomalies (`value > mean + 3*std`).
> This implementation improves it by detecting **both high and low anomalies** while keeping the same model simplicity.

---

## Project structure

```
app/
  main.py                 # FastAPI routes: /fit, /predict, /healthcheck
  schemas/                # request/response models (Pydantic)
  services/               # persistence registry, locks, metrics, time parsing
scripts/
  benchmark.py            # sequential benchmark (PRIMARY)
  benchmark_parallel.py   # parallel benchmark (EXTRA)
tests/                    # pytest suite
.env.example              # example env vars
```

---

## Quickstart (Windows PowerShell)

### 1) Create & activate venv

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install fastapi uvicorn numpy joblib
pip install pytest httpx
```

### 3) Run the API

```powershell
uvicorn app.main:app --reload
```

Open Swagger UI:
- http://127.0.0.1:8000/docs

---

## API usage

### Train (fit)

Endpoint: `POST /fit/{series_id}`

Example body:

```json
{
  "timestamps": [1, 2, 3, 4, 5],
  "values": [10, 11, 9, 10, 10]
}
```

Example response:

```json
{ "series_id": "seriesA", "version": "v1", "points_used": 5 }
```

### Predict (latest)

Endpoint: `POST /predict/{series_id}`

```json
{
  "timestamp": "2025-01-01T00:00:00Z",
  "value": 99
}
```

Example response:

```json
{ "anomaly": true, "model_version": "v1" }
```

### Predict (specific version)

`POST /predict/{series_id}?version=v1`

---

## curl on Windows (important)

PowerShell often aliases `curl` to `Invoke-WebRequest`. Use `curl.exe`:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/fit/seriesA" `
  -H "Content-Type: application/json" `
  --data-raw "{\"timestamps\":[1,2,3,4,5],\"values\":[10,11,9,10,10]}"
```

If quoting becomes annoying, prefer Swagger (`/docs`) or `Invoke-RestMethod`.

---

## Tests

```powershell
pytest -q
```

Key test coverage includes:
- training creates `v1` and persists artifacts on disk
- version increments (`v1` -> `v2`)
- input validation (reject constant series)
- prediction behavior:
  - 404 if no model exists
  - default uses **latest version**
  - can force a specific version with `?version=v1`
  - timestamp contract validation
- **persistence across restart** (reload module simulating server restart)

---

## Benchmark

### Why sequential is the primary benchmark

The **sequential benchmark** measures *single-request latency* in the simplest and most stable way (no queueing effects).
This is the best baseline to report first.

### Why parallel is an extra benchmark

The **parallel benchmark** is **extra** and included to observe behavior under concurrency:
- It reports **throughput (req/s)** and tail latencies (**p95/p99**) under load.
- Under concurrency, individual request latency naturally increases due to queueing/contension (expected in local testing).

> In short: sequential shows “best-case per-request latency”, parallel shows “behavior under load”.

---

### Sequential (PRIMARY)

> Start the API: `uvicorn app.main:app --reload`

```powershell
python .\scripts\benchmark.py --n-fit-points 500 --n-predict 500
```

Example output (local):

- `FIT ok: version=v3 | 26.10 ms`
- `PREDICT ok: n=500 anomalies=29`
- `Latency ms: avg=5.94 p95=9.22 max=35.40`

### Parallel (EXTRA / 50 concurrent)

> Start the API without reload:
> `uvicorn app.main:app --host 127.0.0.1 --port 8000`

```powershell
python .\scripts\benchmark_parallel.py --n-parallel 50 --n-total 1000
```

Example output (local):

- `FIT ok: version=v4 | 25.55 ms`
- `PREDICT parallel ok: total=1000 workers=50 anomalies=42`
- `Total time: 3629.13 ms | throughput ~ 275.55 req/s`
- `Latency ms: avg=175.46 p95=324.17 p99=500.98 max=615.79`

---

## Configuration

- `MODEL_ROOT_DIR` — where model artifacts are stored (default: `data/models`)

---

## Improvements beyond the basic baseline

- **High + low anomaly detection**: uses both `mean + 3*std` and `mean - 3*std`
- **Persistence on disk**: model artifacts stored in `MODEL_ROOT_DIR` and survive restart
- **Model versioning per series**: retraining creates `v1`, `v2`, `v3`, ...
- **Per-series lock** during training: prevents version collisions under concurrent `/fit`
- **Input validation**: rejects invalid payloads and constant series (`std=0`)
- **Timestamp validation** in `/predict`: parses and validates format (without affecting the baseline logic)
- **Operational endpoint**: `/healthcheck` reports number of trained series and latency stats
- **Test suite**: covers happy paths + failure cases + persistence/restart scenario
- **Benchmarks**: sequential (primary) and parallel (extra)

---

## Future work (next improvements)

If this were extended:

1) **Time-aware anomaly scoring (rolling window)**
   - Use a rolling mean/std (last N points) OR
   - Use a time-based window (last X minutes/hours)
   - This would allow the detector to adapt to drift and seasonal changes.

2) **Multi-worker safety**
   - Current per-series lock protects concurrency within a single process.
   - For multiple workers/processes, implement a file-based lock or atomic meta updates.

3) **Richer monitoring**
   - Expose metrics in Prometheus format
   - Add request counts, error rates, and histogram buckets for latency.

4) **Optional plot endpoint**
   - `/plot?series_id=...&version=...`
   - Show training values and thresholds for debugging.