import os
import importlib
from pathlib import Path
from fastapi.testclient import TestClient


def test_predict_works_after_restart(tmp_path, monkeypatch):
    """
    Este teste verifica se:
    o modelo precisa persistir em disco e continuar funcionando após "restart".

    Como simulamos restart aqui?
    - Em vez de realmente subir e derrubar o servidor, a gente faz:
      importlib.reload(app.main)
    - Isso recria as variáveis globais do módulo (como registry, trackers, etc.)
      parecido com o que acontece quando você reinicia o servidor.
    """
    
    model_dir = tmp_path / "models"
    monkeypatch.setenv("MODEL_ROOT_DIR", str(model_dir))

    # primeira execução (treina)
    import app.main
    importlib.reload(app.main)
    client1 = TestClient(app.main.app)

    rfit = client1.post("/fit/seriesA", json={"timestamps": [1, 2, 3, 4, 5], "values": [10, 11, 9, 10, 10]})
    assert rfit.status_code == 200

    # confirma arquivo existe
    root = Path(os.getenv("MODEL_ROOT_DIR"))
    assert (root / "seriesA" / "v1" / "model.joblib").exists()

    # restart: recarrega módulo (simula subir o servidor de novo)
    importlib.reload(app.main)
    client2 = TestClient(app.main.app)

    rpred = client2.post("/predict/seriesA", json={"timestamp": "2025-01-01T00:00:00Z", "value": 99})
    assert rpred.status_code == 200
    assert rpred.json()["model_version"] == "v1"
