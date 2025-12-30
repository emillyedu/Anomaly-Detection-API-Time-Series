import os
import importlib
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # cada teste ganha uma pasta temporária exclusiva
    model_dir = tmp_path / "models"
    monkeypatch.setenv("MODEL_ROOT_DIR", str(model_dir))

    # IMPORTANTE: recarrega o módulo pra pegar a env var nova
    import app.main
    importlib.reload(app.main)

    return TestClient(app.main.app)
