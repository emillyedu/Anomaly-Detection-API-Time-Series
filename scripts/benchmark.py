# benchmark.py tem como objetivo medir performance
# mede latencia e P95 da API de anomalias

from __future__ import annotations

import argparse
import random
import time
from statistics import mean

import httpx


def p95(values: list[float]) -> float:
    """
    Calcula o percentil 95 de uma lista de valores.

    Por que p95:
    - média (avg) pode esconder picos
    - p95 mostra um "pior caso típico":
      95% das requisições ficaram abaixo desse tempo.
    """
    if not values:
        return 0.0
    values_sorted = sorted(values)
    idx = int(0.95 * (len(values_sorted) - 1))
    return values_sorted[idx]


def main():
    """
    Benchmark sequencial simples da API.

    O que ele faz:
    1) Gera uma série temporal "normal" e chama /fit/{series_id}
    2) Faz N chamadas para /predict/{series_id}
    3) Mede latência de cada /predict e imprime:
       - avg (média)
       - p95
       - max
    4) Conta quantas predições deram anomaly=True
    """
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--series-id", default="benchSeries")
    parser.add_argument("--n-fit-points", type=int, default=500)
    parser.add_argument("--n-predict", type=int, default=500)
    parser.add_argument("--anomaly-rate", type=float, default=0.05)
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    fit_url = f"{base}/fit/{args.series_id}"
    pred_url = f"{base}/predict/{args.series_id}"

    # gera dados "normais" para treino
    timestamps = list(range(1, args.n_fit_points + 1))
    values = [100 + random.gauss(0, 2) for _ in range(args.n_fit_points)]

    fit_payload = {"timestamps": timestamps, "values": values}

    with httpx.Client(timeout=30) as client:
        # FIT
        t0 = time.perf_counter()
        r = client.post(fit_url, json=fit_payload)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        if r.status_code != 200:
            print("FIT failed:", r.status_code, r.text)
            return

        version = r.json()["version"]
        print(f"FIT ok: version={version} | {fit_ms:.2f} ms")

        # PREDICT loop
        latencies = []
        anomalies = 0

        for i in range(args.n_predict):
            # 95% normal, 5% anomalia (configurável)
            if random.random() < args.anomaly_rate:
                val = 100 + 3 * 2 + 50  # bem acima do threshold
            else:
                val = 100 + random.gauss(0, 2)

            payload = {"timestamp": "2025-01-01T00:00:00Z", "value": val}

            t1 = time.perf_counter()
            rp = client.post(pred_url, json=payload)
            lat_ms = (time.perf_counter() - t1) * 1000.0

            if rp.status_code != 200:
                print("PREDICT failed:", rp.status_code, rp.text)
                return

            latencies.append(lat_ms)
            if rp.json().get("anomaly") is True:
                anomalies += 1

        print(f"PREDICT ok: n={args.n_predict} anomalies={anomalies}")
        print(f"Latency ms: avg={mean(latencies):.2f} p95={p95(latencies):.2f} max={max(latencies):.2f}")


if __name__ == "__main__":
    main()
