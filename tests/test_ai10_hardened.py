
import sys
import asyncio
import threading

from pathlib import Path

import pytest

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

import ai10_hardened as api

from ai10_reliability import SimulatedAPIError


QUESTION = {
    "question": "What is the minimum employee password length?"
}

HEADERS = {
    "X-API-Key": "synthetic-test-key"
}


# ========================================
# 1. SIMULATED SUCCESSFUL RAG RESPONSE
# ========================================

def fake_process(question, top_k):

    return api.HardenedResponse(
        status="answered",
        answerable=True,
        question=question,
        answer="Minimum password length is 12 characters.",
        citations=[
            {
                "source": "password_security.md",
                "chunk_id": "test-chunk"
            }
        ],
        model=api.PRIMARY_MODEL,
        retrieved_chunks=2,
        token_usage={
            "input": 100,
            "output": 20,
            "total": 120
        },
        estimated_cost_usd=0.000055,
        latency_seconds=0.01,
        fallback_used=False
    )


# ========================================
# 2. OFFLINE TEST CONFIGURATION
# ========================================

@pytest.fixture
def client(monkeypatch):

    monkeypatch.setenv(
        "AI10_API_KEY",
        "synthetic-test-key"
    )

    monkeypatch.setattr(
        api, "get_tracer", lambda: None
    )

    monkeypatch.setattr(
        api, "hardened_process", fake_process
    )

    monkeypatch.setattr(
        api, "REQUEST_LOCK", asyncio.Lock()
    )

    api.REQUEST_HISTORY.clear()

    with TestClient(api.app) as test_client:
        yield test_client

    api.REQUEST_HISTORY.clear()


# ========================================
# 3. HEALTH ENDPOINT
# ========================================

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


# ========================================
# 4. MISSING API KEY
# ========================================

def test_missing_api_key(client):

    response = client.post(
        "/ask",
        json=QUESTION
    )

    assert response.status_code == 401


# ========================================
# 5. INVALID API KEY
# ========================================

def test_invalid_api_key(client):

    response = client.post(
        "/ask",
        json=QUESTION,
        headers={"X-API-Key": "incorrect-key"}
    )

    assert response.status_code == 401


# ========================================
# 6. AUTHENTICATED REQUEST
# ========================================

def test_authenticated_request(client):

    response = client.post(
        "/ask",
        json=QUESTION,
        headers=HEADERS
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answerable"] is True

    assert "12 characters" in data["answer"]

    assert data["citations"][0]["source"] == (
        "password_security.md"
    )


# ========================================
# 7. REQUEST VALIDATION
# ========================================

def test_invalid_request(client):

    response = client.post(
        "/ask",
        json={"question": ""},
        headers=HEADERS
    )

    assert response.status_code == 422

    response = client.post(
        "/ask?top_k=0",
        json=QUESTION,
        headers=HEADERS
    )

    assert response.status_code == 422


# ========================================
# 8. RATE LIMIT
# ========================================

def test_rate_limit(client, monkeypatch):

    # Lower limit for a fast offline test.

    monkeypatch.setattr(
        api, "RATE_LIMIT", 2
    )

    for _ in range(2):

        response = client.post(
            "/ask",
            json=QUESTION,
            headers=HEADERS
        )

        assert response.status_code == 200

    response = client.post(
        "/ask",
        json=QUESTION,
        headers=HEADERS
    )

    assert response.status_code == 429

    assert "Retry-After" in response.headers


# ========================================
# 9. FALLBACK MODEL RECOVERY
# ========================================

def test_fallback_model(monkeypatch):

    calls = []

    monkeypatch.setattr(
        api, "PRIMARY_MODEL", "test-primary"
    )

    monkeypatch.setattr(
        api, "FALLBACK_MODEL", "test-fallback"
    )

    def simulated_generation(model, prompt, attempts):

        calls.append(model)

        if model == "test-primary":

            raise SimulatedAPIError(503)

        return {
            "raw": "Fallback response",
            "usage": None,
            "cost": None
        }

    monkeypatch.setattr(
        api,
        "generate_with_model",
        simulated_generation
    )

    result, model, fallback_used = (
        api.generate_with_fallback("Test prompt")
    )

    assert model == "test-fallback"

    assert fallback_used is True

    assert result["raw"] == "Fallback response"

    assert calls == [
        "test-primary",
        "test-fallback"
    ]


# ========================================
# 10. PERMANENT ERROR HANDLING
# ========================================

def test_permanent_error_no_fallback(monkeypatch):

    calls = []

    def failing_generation(model, prompt, attempts):

        calls.append(model)

        raise SimulatedAPIError(400)

    monkeypatch.setattr(
        api,
        "generate_with_model",
        failing_generation
    )

    with pytest.raises(SimulatedAPIError):

        api.generate_with_fallback("Test prompt")

    assert len(calls) == 1


# ========================================
# 11. GRACEFUL DEGRADATION
# ========================================

def test_service_unavailable(client, monkeypatch):

    def unavailable_process(question, top_k):

        raise SimulatedAPIError(503)

    monkeypatch.setattr(
        api,
        "hardened_process",
        unavailable_process
    )

    response = client.post(
        "/ask",
        json=QUESTION,
        headers=HEADERS
    )

    assert response.status_code == 503

    assert "temporarily unavailable" in (
        response.json()["detail"]
    )


# ========================================
# 12. TIMEOUT AND CONCURRENCY PROTECTION
# ========================================

def test_request_timeout(client, monkeypatch):

    release = threading.Event()

    def slow_process(question, top_k):

        release.wait(timeout=5)

        return fake_process(question, top_k)

    monkeypatch.setattr(
        api,
        "hardened_process",
        slow_process
    )

    monkeypatch.setattr(
        api, "REQUEST_TIMEOUT", 0.05
    )

    try:

        response = client.post(
            "/ask",
            json=QUESTION,
            headers=HEADERS
        )

        assert response.status_code == 504

        # The unfinished worker retains its slot.

        response = client.post(
            "/ask",
            json=QUESTION,
            headers=HEADERS
        )

        assert response.status_code == 429

    finally:

        release.set()
