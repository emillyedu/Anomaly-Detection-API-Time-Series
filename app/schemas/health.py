# Schemas (contratos) do endpoint /healthcheck.
# Aqui a gente define exatamente o formato do JSON de resposta do healthcheck.
# Isso ajuda a:
# - padronizar a saída da API
# - documentar automaticamente no /docs (Swagger)
# - validar que o retorno do endpoint está correto

from pydantic import BaseModel


class LatencyStats(BaseModel):
    """
    Representa estatísticas simples de latência (em milissegundos)

    avg  -> média das latências coletadas
    p95  -> percentil 95 (um valor "pior caso tiico"):
            95% das requisições foram mais rápidas que esse número
    """
    
    avg: float
    p95: float


class HealthCheckResponse(BaseModel):
    """
    Resposta do endpoint /healthcheck.

    series_trained:
        Quantas séries já possuem modelo treinado

    inference_latency_ms:
        Latência do endpoint /predict (inferência)

    training_latency_ms:
        Latência do endpoint /fit (treinamento)
    """
    series_trained: int
    inference_latency_ms: LatencyStats
    training_latency_ms: LatencyStats
