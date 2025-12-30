# Schemas (contrato) do endpoint /fit.
# Aqui a gente define:
# - como o JSON de treino deve chegar (TrainData)
# - como o JSON de resposta deve ser (TrainResponse)

from pydantic import BaseModel, Field
from typing import List


class TrainData(BaseModel):
    """
    Corpo da requisição de treino.

    Contém uma série temporal univariada em formato simples:
    - timestamps: lista de timestamps (Unix em segundos)
    - values: lista de valores numéricos (mesmo tamanho e mesma ordem)
    """


    timestamps: List[int] = Field(..., description="Unix timestamps (seconds).")
    values: List[float] = Field(..., description="Numeric values aligned with timestamps.")


class TrainResponse(BaseModel):
    """
    Corpo da resposta após treinar um modelo.

    Retorna metadados importantes para o usuário:
    - series_id treinada
    - version gerada
    - points_used (quantos pontos foram usados no treino)
    """

    series_id: str
    version: str
    points_used: int
