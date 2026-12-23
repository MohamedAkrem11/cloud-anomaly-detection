# TestClient calls the API without starting a real server
from fastapi.testclient import TestClient

# the application defined in api/main.py
from api.main import app

client = TestClient(app)


def test_health():
    # 200 means success
    assert client.get("/health").status_code == 200
