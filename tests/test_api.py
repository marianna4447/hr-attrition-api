from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
VALID = {"Age": 30, "MonthlyIncome": 4000, "OverTime": "No", "JobSatisfaction": 3, "YearsAtCompany": 3}


def test_health():
    assert client.get("/health").status_code == 200


def test_explain():
    response = client.post("/explain", json=VALID)
    assert response.status_code == 200
    assert len(response.json()["factors"]) == 14


def test_invalid_age():
    assert client.post("/predict", json={**VALID, "Age": -5}).status_code == 422
