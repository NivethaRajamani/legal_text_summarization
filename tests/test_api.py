import pytest
from fastapi.testclient import TestClient

from app.main import create_app


class FakeSummarizer:
    def summarize(self, text, guard=True, long_mode="truncate", ratio=None):
        if len(text.strip()) < 20:
            raise ValueError("The document is too short to summarise.")
        return {"summary": "Contoso pays $12,500.", "source_tokens": 120, "summary_tokens": 6, "compression": 0.05,
                "route": "single pass", "warning": None, "dropped_sentences": [], "guard_applied": guard,
                "grounding": {"num_score": 1.0, "term_score": 1.0, "n_numbers": 1, "n_terms": 1,
                              "ungrounded_numbers": [], "ungrounded_terms": []},
                "model": "fake", "elapsed_ms": 5}

    def dry_run(self, text, steps=8):
        return {"cleaned_preview": text[:50], "tokenisation": {}, "architecture": {}, "encoder": {}, "decoder": {"steps": []}}

    def info(self):
        return {"model": "fake", "device": "cpu"}


@pytest.fixture()
def client():
    app = create_app(load_model=False)
    c = TestClient(app)
    yield c


@pytest.fixture()
def ready(client):
    client.app.state.summarizer = FakeSummarizer()
    return client


DOC = "This agreement says Contoso pays $12,500 every month for services."


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Precis" in r.text


def test_health_without_model(client):
    assert client.get("/api/health").json() == {"status": "model_not_loaded", "model_loaded": False}


def test_summarize_503_without_model(client):
    assert client.post("/api/summarize", json={"text": DOC}).status_code == 503


def test_summarize_ok(ready):
    r = ready.post("/api/summarize", json={"text": DOC, "long_mode": "chunk", "compression": 0.2})
    assert r.status_code == 200 and r.json()["summary"].startswith("Contoso")


def test_summarize_validation(ready):
    assert ready.post("/api/summarize", json={"text": "short"}).status_code == 422
    assert ready.post("/api/summarize", json={"text": DOC, "long_mode": "bogus"}).status_code == 422
    assert ready.post("/api/summarize", json={"text": DOC, "compression": 0.9}).status_code == 422


def test_summarize_file(ready):
    r = ready.post("/api/summarize-file", files={"file": ("a.txt", DOC.encode(), "text/plain")}, data={"long_mode": "truncate"})
    assert r.status_code == 200
    bad = ready.post("/api/summarize-file", files={"file": ("a.txt", b"\xff\xfe\x00", "text/plain")})
    assert bad.status_code == 422


def test_dry_run_and_sample(ready):
    assert ready.post("/api/dry-run", json={"text": DOC}).status_code == 200
    assert "MASTER SERVICES AGREEMENT" in ready.get("/api/sample").json()["text"]


def test_static_assets(client):
    assert client.get("/static/js/app.js").status_code == 200
    assert client.get("/static/css/styles.css").status_code == 200
