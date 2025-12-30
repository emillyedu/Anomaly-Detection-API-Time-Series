import json
from pathlib import Path


def test_fit_creates_v1_and_persists(client):
    """
    Testa o fluxo básico do /fit:
    - trina uma série nova -> deve criar a versão v1
    - Deve persistir em disco (meta.json + model.joblib)
    - meta.json deve registrar latest_version = v1
    """
    payload = {"timestamps": [1, 2, 3, 4, 5], "values": [10, 11, 9, 10, 10]}
    r = client.post("/fit/seriesA", json=payload)
    assert r.status_code == 200, r.text

    data = r.json()
    assert data["series_id"] == "seriesA"
    assert data["version"] == "v1"
    assert data["points_used"] == 5

    # confere se criou os arquivos em disco
    # (o diretório raiz é temporário, configurado no conftest)
    # como o registry salva: {root}/{series_id}/meta.json e {root}/{series_id}/v1/model.joblib
    # então verifica se aparece "meta.json" e "model.joblib" em algum lugar
    # (isso evita depender do caminho exato do Windows)
    import os
    root = Path(os.getenv("MODEL_ROOT_DIR"))
    assert (root / "seriesA" / "meta.json").exists()
    assert (root / "seriesA" / "v1" / "model.joblib").exists()

    meta = json.loads((root / "seriesA" / "meta.json").read_text(encoding="utf-8"))
    assert meta["latest_version"] == "v1"


def test_fit_increments_version(client):
    """
    Testa o versionamento:
    - 1º treino da mesma série -> v1
    - 2º treino (retreino) -> v2

    Isso garante que o registry está incrementando versões corretamente.
    """
    payload = {"timestamps": [1, 2, 3], "values": [10, 11, 9]}

    r1 = client.post("/fit/seriesA", json=payload)
    assert r1.status_code == 200
    assert r1.json()["version"] == "v1"

    r2 = client.post("/fit/seriesA", json=payload)
    assert r2.status_code == 200
    assert r2.json()["version"] == "v2"


def test_fit_rejects_constant_series(client):
    """
    Testa validação do /fit:
    - Se a série é constante (std=0), deve ser rejeitada.

    Por quê?
    - O baseline depende de std para criar um limite (mean ± 3*std).
    - Se std = 0, o limite vira exatamente mean e não faz sentido para detectar outliers.
    """
    payload = {"timestamps": [1, 2, 3], "values": [5, 5, 5]}  # std=0
    r = client.post("/fit/seriesConst", json=payload)
    assert r.status_code == 400
