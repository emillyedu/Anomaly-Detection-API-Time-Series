from __future__ import annotations

import time
from typing import Optional

import os
import numpy as np
from fastapi import FastAPI, HTTPException, Query

from app.schemas.training import TrainData, TrainResponse
from app.schemas.prediction import PredictData, PredictResponse
from app.schemas.health import HealthCheckResponse, LatencyStats

# ==================================================
# Services (regras auxiliares)
# - parse de timestamp
# - persistência/versionamento do modelo
# - métricas de latência
# - lock por série (concorrência)
# ==================================================
from app.services.time_utils import parse_timestamp_to_unix_seconds
from app.services.model_registry import ModelRegistry, BaselineModel
from app.services.metrics import LatencyTracker
from app.services.locks import SeriesLocks


# ============================================================
# Instancia principal da aplicaçao FastAPI
# - title/version/description aparecem no /docs (Swagger UI)
# ============================================================
app = FastAPI(
    title="Time-Series Anomaly Detection API (baseline)",
    version="0.2.0",
    description=(
        "Minimal implementation for the interview case: "
        "train per series_id and predict anomalies for single points."
    ),
)

# ============================================================
# Registry em disco (persistência)
# - decide onde salvar no disco
# - cria versões (v1, v2, ...)
# - carrega modelo na hora do predict
# ============================================================
MODEL_ROOT_DIR = os.getenv("MODEL_ROOT_DIR", "data/models")
registry = ModelRegistry(root_dir=MODEL_ROOT_DIR)

# ============================================================
# Métricas de latencia
# Esses trackers guardam tempos (em ms) das ultimas requisiçoes
# para retornar no /healthcheck
# ============================================================
training_tracker = LatencyTracker()
inference_tracker = LatencyTracker()


# ============================================================
# Locks para concorrencia
# ============================================================
# O problema: se duas pessoas treinarem o mesmo series_id ao mesmo tempo,
# pode dar conflito na versão (ex.: ambas gerarem v2).
# Solução: lock por series_id, garantindo que o trecho que mexe em meta/version
# rode de forma "exclusiva" para aquela serie.
series_locks = SeriesLocks()

def _validate_training_payload(data: TrainData):
    """
    Validações básicas antes de treinar.

    Objetivo:
    - evitar treinar com dados inconsistentes (tamanhos diferentes)
    - evitar treinar com dados insuficientes
    - evitar NaN/Inf
    - evitar série constante (std=0), pois não existe "faixa normal" para detectar anomalia
    """
    
    if len(data.timestamps) != len(data.values):
        raise HTTPException(status_code=400, detail="timestamps and values must have the same length.")

    if len(data.values) < 3:
        raise HTTPException(status_code=400, detail="need at least 3 points to train a mean/std model.")

    arr = np.asarray(data.values, dtype=float)

    if not np.all(np.isfinite(arr)):
        raise HTTPException(status_code=400, detail="values must be finite numbers (no NaN/Inf).")

    if float(np.std(arr)) == 0.0:
        raise HTTPException(status_code=400, detail="values are constant; std=0, cannot detect anomalies.")


@app.post("/fit/{series_id}", response_model=TrainResponse)
def fit(series_id: str, payload: TrainData):
    """
    Treina o modelo baseline para um `series_id`.

    O que esse "treino" faz no baseline:
    - calcula média (mean) e desvio padrão (std) dos valores históricos
    - salva em disco como um modelo versionado (v1, v2, v3...)

    Retorna:
    - series_id
    - version gerada
    - points_used (quantidade de pontos usados no treino)
    """
    
    t0 = time.perf_counter()
    _validate_training_payload(payload)

    values = np.asarray(payload.values, dtype=float)
    mean = float(values.mean())
    std = float(values.std())

    lock = series_locks.get(series_id)

    # Tudo que mexe com versionamento e meta.json fica protegido no lock
    with lock:
        version = registry.next_version(series_id)

        model = BaselineModel(
            mean=mean,
            std=std,
            version=version,
            points_used=int(len(values)),
            trained_at_unix=int(time.time()),
        )

        # Persistência em disco (para sobreviver a restart do servidor)
        registry.save_model(series_id, model)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    training_tracker.add(elapsed_ms)

    return TrainResponse(series_id=series_id, version=version, points_used=model.points_used)

@app.post("/predict/{series_id}", response_model=PredictResponse)
def predict(
    series_id: str,
    payload: PredictData,
    version: Optional[str] = Query(default=None, description="Model version to use (optional)."),
):
    """
    Prediz se um ponto é anomalia.

    Como escolhe o modelo:
    - se o usuário passar ?version=v1, usa essa versão
    - senão, usa a última versão treinada (latest)

    Regras do baseline (com limite superior e inferior):
    - lower = mean - 3*std
    - upper = mean + 3*std
    - anomalia se value < lower OU value > upper
    """
    t0 = time.perf_counter()

    # O modelo baseline não usa tempo na fórmula,
    # mas validamos o timestamp para:
    # - garantir dados bem formados
    # - seguir o contrato e preparar evoluções futuras
    _ = parse_timestamp_to_unix_seconds(payload.timestamp)

    # Descobre a versão a usar
    use_version = version or registry.get_latest_version(series_id)
    if not use_version:
        raise HTTPException(status_code=404, detail=f"series_id '{series_id}' has no trained model yet.")

    # Carrega o modelo persistido
    model = registry.load_model(series_id, use_version)
    if model is None:
        raise HTTPException(status_code=404, detail=f"model version '{use_version}' not found for series_id '{series_id}'.")

    # Calcula limites (faixa "normal") usando mean e std treinados
    lower = model.mean - 3.0 * model.std
    upper = model.mean + 3.0 * model.std

    anomaly = bool(payload.value > upper or payload.value < lower)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    inference_tracker.add(elapsed_ms)

    return PredictResponse(anomaly=anomaly, model_version=use_version)


@app.get("/healthcheck", response_model=HealthCheckResponse)
def healthcheck():
    """
    Endpoint de saúde/monitoramento simples.

    Retorna:
    - quantas séries já foram treinadas (contando pastas no disco)
    - latência média e p95 do /fit e do /predict

    Importante:
    - as latências são estatísticas em memória (resetam ao reiniciar o servidor)
    - o número de séries treinadas vem do disco (continua após restart)
    """
    
    train_avg, train_p95 = training_tracker.stats()
    inf_avg, inf_p95 = inference_tracker.stats()

    # Como persistimos em disco, contar pastas dá um número estável
    series_trained = len([p for p in registry.root.iterdir() if p.is_dir()])

    return HealthCheckResponse(
        series_trained=series_trained,
        inference_latency_ms=LatencyStats(avg=inf_avg, p95=inf_p95),
        training_latency_ms=LatencyStats(avg=train_avg, p95=train_p95),
    )

@app.get("/", tags=["home"])
def home():
    """
    Página inicial:
    Deixa um texto com links uteis.
    """
    return {
        "name": "Time-Series Anomaly Detection API",
        "status": "ok",
        "docs": "/docs",
        "openapi": "/openapi.json",
        "endpoints": {
            "fit": "POST /fit/{series_id}",
            "predict": "POST /predict/{series_id}",
            "healthcheck": "GET /healthcheck",
        },
    }