# Schemas (contrato) do endpoint /predict.
# Aqui a gente define:
# - como o JSON de entrada deve ser (PredictData)
# - como o JSON de saída deve ser (PredictResponse)

from pydantic import BaseModel, Field

class PredictData(BaseModel):
    """
    Corpo da requisição de predição.
    """
    
    #timestamp é string para seguir o contrato do OpenAPI do case.
    # Normalmente usamos ISO-8601, por exemplo:
    # "2025-01-01T00:00:00Z"
    timestamp: str = Field(..., description="Timestamp as string (ISO-8601 recommended).")
    value: float = Field(..., description="Numeric value to score.")
    
class PredictResponse(BaseModel):
    """
    Corpo da resposta do /predict
    """

    anomaly: bool
    model_version: str
