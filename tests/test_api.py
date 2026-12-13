import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from qasper_rag import api


def test_api_roundtrip(toy_system):
    api._S["sys"] = toy_system  # skip lifespan: reuse the session fixture
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    assert any("Conformer" in p["title"] for p in client.get("/papers", params={"q": "conformer"}).json())
    r = client.post("/ask", json={"question": "How many encoder layers does the model have?", "paper_id": "P4", "mode": "agentic"})
    assert r.status_code == 200
    body = r.json()
    assert body["answerable"] and "12" in body["answer"] and body["trace"]
    assert client.post("/ask", json={"question": "anything?", "paper_id": "nope"}).status_code == 404
