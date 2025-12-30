"""
Este módulo é responsável por:
- Persistir modelos em disco (para sobreviver a restart do servidor)
- Versionar modelos por series_id (v1, v2, v3...)
- Descobrir qual é a última versão treinada (latest)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import joblib


@dataclass
class BaselineModel:
    """
    Modelo baseline extremamente simples.

    O modelo "aprende" apenas:
    - mean (média dos valores de treino)
    - std (desvio padrão dos valores de treino)

    E guarda também metadados úteis para auditoria e debug:
    - version
    - points_used (quantidade de pontos do treino)
    - trained_at_unix (quando foi treinado)
    """
    mean: float
    std: float
    version: str
    points_used: int
    trained_at_unix: int


class ModelRegistry:
    """
    Camada de persistência/versionamento.

    Responsabilidades:
    - Saber onde salvar os modelos (root_dir)
    - Calcular a próxima versão para um series_id
    - Salvar modelo em disco
    - Carregar modelo do disco
    - Saber a versão 'latest' (via meta.json)
    """

    def __init__(self, root_dir: str = "data/models"):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)


    # -------------------------
    # Helpers de caminhos
    # -------------------------
    
    def _series_dir(self, series_id: str) -> Path:
        """
        Retorna a pasta da série.
        Ex.: data/models/seriesA
        """
        d = self.root / series_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _meta_path(self, series_id: str) -> Path:
        """
        Retorna o caminho do meta.json da série.
        Ex.: data/models/seriesA/meta.json
        """
        return self._series_dir(series_id) / "meta.json"


    def model_path(self, series_id: str, version: str) -> Path:
        """
        Arquivo do modelo serializado.
        Ex.: data/models/seriesA/v2/model.joblib
        """
        vdir = self._series_dir(series_id) / version
        vdir.mkdir(parents=True, exist_ok=True)
        return vdir / "model.joblib"


    # -------------------------
    # Versionamento
    # -------------------------
    
    def get_latest_version(self, series_id: str) -> Optional[str]:
        """
        Lê o meta.json e retorna a versão mais recente (latest).
        Se não existir ainda, retorna None.
        """
        meta_path = self._meta_path(series_id)
        if not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("latest_version")

    def set_latest_version(self, series_id: str, version: str) -> None:
        """
        Atualiza (ou cria) o arquivo meta.json de uma série, registrando qual é a
        versão mais recente ("latest") que deve ser usada por padrão no /predict.
        """
        meta_path = self._meta_path(series_id)
        meta = {"latest_version": version}
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def next_version(self, series_id: str) -> str:
        """
        Calcula a próxima versão:
        - Se não existe meta.json -> v1
        - Se latest_version = v3 -> retorna v4
        """
        current = self.get_latest_version(series_id)
        if current is None:
            return "v1"
        try:
            n = int(current.lstrip("v"))
        except ValueError:
            n = 0
        return f"v{n+1}"


    # -------------------------
    # Persistência
    # -------------------------
    
    def save_model(self, series_id: str, model: BaselineModel) -> None:
        """
        Salva o modelo no disco e atualiza o meta.json com latest_version.

        O que é salvo:
        - Arquivo do modelo: model.joblib dentro da pasta da versão
        - meta.json com a última versão
        """
        path = self.model_path(series_id, model.version)
        joblib.dump(asdict(model), path)  # salva dict simples
        self.set_latest_version(series_id, model.version)

    def load_model(self, series_id: str, version: str) -> Optional[BaselineModel]:
        """
        Carrega o modelo do disco.

        Retorna:
        - BaselineModel se existir
        - None se não existir (para o endpoint devolver 404)
        """
        path = self.model_path(series_id, version)
        if not path.exists():
            return None
        data = joblib.load(path)
        return BaselineModel(**data)
