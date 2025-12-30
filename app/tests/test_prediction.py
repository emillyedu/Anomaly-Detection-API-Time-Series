def test_predict_without_fit_returns_404(client):
    """
    Se tentar prever para uma série que nunca foi treinada,
    a API deve responder 404 (não existe modelo).
    """
    r = client.post("/predict/noModel", json={"timestamp": "2025-01-01T00:00:00Z", "value": 10})
    assert r.status_code == 404

def test_predict_uses_latest_version(client):
    """
    Se existirem múltiplas versões do modelo para o mesmo series_id,
    e o usuário NÃO passar ?version=..., o /predict deve usar a versão mais recente (latest).
    """
    
    # treina v1
    client.post("/fit/seriesA", json={"timestamps": [1, 2, 3], "values": [10, 11, 9]})
    # treina v2
    client.post("/fit/seriesA", json={"timestamps": [4, 5, 6], "values": [100, 101, 99]})

    r = client.post("/predict/seriesA", json={"timestamp": "2025-01-01T00:00:00Z", "value": 120})
    assert r.status_code == 200
    data = r.json()
    assert data["model_version"] == "v2"
    assert "anomaly" in data

def test_predict_can_force_specific_version(client):
    """
    O usuário pode forçar uma versão específica do modelo usando ?version=v1.

    Isso é importante para:
    - reprodutibilidade
    - auditoria
    - comparar versões antigas vs novas
    """
    
    client.post("/fit/seriesA", json={"timestamps": [1, 2, 3], "values": [10, 11, 9]})   # v1
    client.post("/fit/seriesA", json={"timestamps": [4, 5, 6], "values": [100, 101, 99]}) # v2

    r = client.post("/predict/seriesA?version=v1", json={"timestamp": "2025-01-01T00:00:00Z", "value": 12})
    assert r.status_code == 200
    assert r.json()["model_version"] == "v1"

def test_predict_accepts_iso_timestamp(client):
    """
    O contrato do endpoint /predict exige timestamp como string.
    Um caso comum é ISO-8601, ex: "2025-01-01T00:00:00Z".

    Aqui garantimos que esse formato é aceito.
    """
    client.post("/fit/seriesA", json={"timestamps": [1, 2, 3], "values": [10, 11, 9]})

    r = client.post("/predict/seriesA", json={"timestamp": "2025-01-01T00:00:00Z", "value": 12})
    assert r.status_code == 200

def test_predict_accepts_unix_timestamp_string(client):
    """
    Também aceitamos timestamp Unix em segundos, mas como STRING,
    para não quebrar o contrato do OpenAPI (que define timestamp como string).

    Ex.: "1735689600" (string numérica)
    """
    client.post("/fit/seriesA", json={"timestamps": [1, 2, 3], "values": [10, 11, 9]})
    r = client.post("/predict/seriesA", json={"timestamp": "1735689600", "value": 12})
    assert r.status_code == 200

def test_predict_rejects_unix_timestamp_int(client):
    """
    Este teste garante aderência ao contrato:
    timestamp deve ser string.

    Se o cliente mandar int (1735689600), o FastAPI/Pydantic deve rejeitar com 422
    (erro de validação de schema).
    """
    client.post("/fit/seriesA", json={"timestamps": [1, 2, 3], "values": [10, 11, 9]})
    r = client.post("/predict/seriesA", json={"timestamp": 1735689600, "value": 12})
    assert r.status_code == 422

def test_predict_detects_low_anomaly(client):
    """
    Garante detectar anomalias muito baixas também (limite inferior).

    Se o treino tem valores ~10, um valor -100 deve cair muito abaixo do normal
    e ser marcado como anomalia.
    """
    
    # treino com valores ~10
    client.post("/fit/seriesA", json={"timestamps": [1, 2, 3, 4, 5], "values": [10, 11, 9, 10, 10]})

    # valor muito baixo deve ser anomalia
    r = client.post("/predict/seriesA", json={"timestamp": "2025-01-01T00:00:00Z", "value": -100})
    assert r.status_code == 200
    assert r.json()["anomaly"] is True