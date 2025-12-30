"""
benchmark_parallel.py (EXTRA / OPCIONAL)

Benchmark paralelo "mais justo":
- Usa UM único httpx.Client compartilhado (pool de conexões)
- Evita criar client/conexão por request (que costuma ser o maior gargalo no Windows)
- Mede throughput e latências (avg/p95/p99/max)

Ainda é um EXTRA: resultado local pode variar muito (especialmente com uvicorn --reload).
"""


import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean

import httpx


def percentile(values: list[float], p: float) -> float:
    """Percentil simples (p=0.95 -> p95)"""
    if not values:
        return 0.0
    values_sorted = sorted(values)
    idx = int(p * (len(values_sorted) - 1))
    return values_sorted[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel benchmark for /predict (extra/optional).")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--series-id", default="benchParallel")
    parser.add_argument("--n-fit-points", type=int, default=500)
    parser.add_argument("--n-total", type=int, default=1000, help="Total predict requests")
    parser.add_argument("--n-parallel", type=int, default=50, help="Concurrent workers (try 25/50/100)")
    parser.add_argument("--anomaly-rate", type=float, default=0.05)
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout (seconds)")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    fit_url = f"{base}/fit/{args.series_id}"
    pred_url = f"{base}/predict/{args.series_id}"

    # Dados de treino
    timestamps = list(range(1, args.n_fit_points + 1))
    values = [100 + random.gauss(0, 2) for _ in range(args.n_fit_points)]
    fit_payload = {"timestamps": timestamps, "values": values}


    # max_connections: quantas conexões simultâneas o client pode manter
    # max_keepalive_connections: quantas ficam reaproveitaveis (keep-alive)
    limits = httpx.Limits(
        max_connections=max(20, args.n_parallel * 2),
        max_keepalive_connections=max(20, args.n_parallel),
    )

    # Timeout bem definido evita "travar para sempre"
    timeout = httpx.Timeout(args.timeout, connect=args.timeout, read=args.timeout, write=args.timeout)

    with httpx.Client(timeout=timeout, limits=limits) as client:

        # FIT 

        t0 = time.perf_counter()
        r = client.post(fit_url, json=fit_payload)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        if r.status_code != 200:
            print("FIT failed:", r.status_code, r.text)
            return

        version = r.json().get("version")
        print(f"FIT ok: version={version} | {fit_ms:.2f} ms")


        #Funçao de predict (reusa o mesmo client)

        def do_predict(_: int) -> tuple[float, bool]:
            # Escolhe valor normal x anomalia
            if random.random() < args.anomaly_rate:
                val = 150
            else:
                val = 100 + random.gauss(0, 2)

            payload = {"timestamp": "2025-01-01T00:00:00Z", "value": val}

            t1 = time.perf_counter()
            rp = client.post(pred_url, json=payload)
            ms = (time.perf_counter() - t1) * 1000.0

            if rp.status_code != 200:
                raise RuntimeError(f"PREDICT failed: {rp.status_code} {rp.text}")

            is_anom = bool(rp.json().get("anomaly") is True)
            return ms, is_anom


        #Disparar requests em paralelo

        latencies: list[float] = []
        anomalies = 0

        t_all = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.n_parallel) as ex:
            futures = [ex.submit(do_predict, i) for i in range(args.n_total)]
            for fut in as_completed(futures):
                ms, is_anom = fut.result()
                latencies.append(ms)
                anomalies += int(is_anom)

        total_ms = (time.perf_counter() - t_all) * 1000.0

    #Metricas
    avg = mean(latencies) if latencies else 0.0
    p95 = percentile(latencies, 0.95)
    p99 = percentile(latencies, 0.99)
    mx = max(latencies) if latencies else 0.0
    throughput = (args.n_total / (total_ms / 1000.0)) if total_ms > 0 else 0.0

    print(f"PREDICT parallel ok: total={args.n_total} workers={args.n_parallel} anomalies={anomalies}")
    print(f"Total time: {total_ms:.2f} ms | throughput ~ {throughput:.2f} req/s")
    print(f"Latency ms: avg={avg:.2f} p95={p95:.2f} p99={p99:.2f} max={mx:.2f}")



if __name__ == "__main__":
    main()
