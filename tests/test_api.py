"""FastAPI TestClient tests for /health, /models, and /v1/extract."""

import json

from fastapi.testclient import TestClient

from slm_bench.api import app, get_ollama_client
from slm_bench.ollama_client import OllamaStreamResult


class MockOllamaService:
    """In-memory fake OllamaClient for FastAPI route tests."""

    def __init__(self, responses: list[str] | None = None, connected: bool = True) -> None:
        self._responses = list(responses or [])
        self._connected = connected

    async def health_check(self) -> tuple[bool, list[str]]:
        if self._connected:
            return True, ["llama3.2:3b-instruct-q4_K_M"]
        return False, []

    async def list_models(self) -> list[dict]:
        return [{"name": "llama3.2:3b-instruct-q4_K_M", "size": 2_000 * 1024 * 1024}]

    async def get_running_models(self) -> list[dict]:
        return [{"name": "llama3.2:3b-instruct-q4_K_M", "size_vram": 2_400 * 1024 * 1024}]

    async def get_model_vram_mb(self, model: str) -> float | None:
        return 2400.0 if model == "llama3.2:3b-instruct-q4_K_M" else None

    async def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        num_ctx: int | None = None,
    ) -> OllamaStreamResult:
        content = self._responses.pop(0)
        return OllamaStreamResult(
            content=content,
            ttft_ms=120.0,
            total_latency_ms=600.0,
            prompt_eval_count=80,
            prompt_eval_duration_ns=200_000_000,
            prompt_eval_tps=400.0,
            eval_count=30,
            eval_duration_ns=500_000_000,
            decode_tps=60.0,
            load_duration_ns=0,
        )


def test_health_ok() -> None:
    app.dependency_overrides[get_ollama_client] = lambda: MockOllamaService(connected=True)
    try:
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["ollama_connected"] is True
        assert body["loaded_models"] == ["llama3.2:3b-instruct-q4_K_M"]
    finally:
        app.dependency_overrides.clear()


def test_health_degraded_when_ollama_down() -> None:
    app.dependency_overrides[get_ollama_client] = lambda: MockOllamaService(connected=False)
    try:
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["ollama_connected"] is False
    finally:
        app.dependency_overrides.clear()


def test_list_models() -> None:
    app.dependency_overrides[get_ollama_client] = lambda: MockOllamaService()
    try:
        client = TestClient(app)
        resp = client.get("/models")
        assert resp.status_code == 200
        models = resp.json()["models"]
        assert len(models) == 1
        assert models[0]["name"] == "llama3.2:3b-instruct-q4_K_M"
        assert models[0]["loaded"] is True
        assert models[0]["size_vram_mb"] == 2400.0
    finally:
        app.dependency_overrides.clear()


def test_extract_endpoint_returns_validated_payload_and_metrics() -> None:
    valid_invoice = json.dumps(
        {
            "invoice_number": "INV-2026-0412",
            "vendor_name": "Northwind Cloud Services Ltd.",
            "invoice_date": "2026-03-14",
            "currency": "USD",
            "total_amount": 2894.40,
            "line_items": [],
        }
    )
    app.dependency_overrides[get_ollama_client] = lambda: MockOllamaService(
        responses=[valid_invoice]
    )
    try:
        client = TestClient(app)
        resp = client.post(
            "/v1/extract",
            json={
                "schema_name": "invoice",
                "text": (
                    "INVOICE #INV-2026-0412 from Northwind Cloud Services Ltd. Total: $2,894.40"
                ),
                "model": "llama3.2:3b-instruct-q4_K_M",
                "temperature": 0.0,
                "max_retries": 2,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["valid"] is True
        assert body["attempts"] == 1
        assert body["recovered_on_retry"] is False
        assert body["data"]["invoice_number"] == "INV-2026-0412"
        assert body["metrics"]["size_vram_mb"] == 2400.0
        assert body["metrics"]["mean_decode_tps"] == 60.0
    finally:
        app.dependency_overrides.clear()


def test_extract_rejects_unknown_schema() -> None:
    app.dependency_overrides[get_ollama_client] = lambda: MockOllamaService()
    try:
        client = TestClient(app)
        resp = client.post(
            "/v1/extract",
            json={"schema_name": "unknown", "text": "hello"},
        )
        assert resp.status_code == 422
    finally:
        app.dependency_overrides.clear()
