"""Unit tests for OllamaClient streaming parser, TTFT, tok/s math, and /api/ps."""

import json

import httpx
import pytest
import respx

from slm_bench.ollama_client import OllamaClient, compute_tps


def _ndjson(events: list[dict]) -> bytes:
    return ("\n".join(json.dumps(e) for e in events) + "\n").encode("utf-8")


def test_compute_tps_guards_zero_and_negative() -> None:
    assert compute_tps(0, 1_000_000_000) == 0.0
    assert compute_tps(50, 0) == 0.0
    assert compute_tps(50, -5) == 0.0
    assert compute_tps(100, 2_000_000_000) == pytest.approx(50.0)


@respx.mock
async def test_chat_stream_parses_chunks_and_metrics() -> None:
    events = [
        {"message": {"role": "assistant", "content": ""}, "done": False},
        {"message": {"role": "assistant", "content": '{"ok": '}, "done": False},
        {"message": {"role": "assistant", "content": "true}"}, "done": False},
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "prompt_eval_count": 120,
            "prompt_eval_duration": 300_000_000,  # 0.3s -> 400 tok/s
            "eval_count": 40,
            "eval_duration": 800_000_000,  # 0.8s -> 50 tok/s
            "load_duration": 50_000_000,
        },
    ]
    route = respx.post("http://test-ollama:11434/api/chat").mock(
        return_value=httpx.Response(200, content=_ndjson(events))
    )

    client = OllamaClient(base_url="http://test-ollama:11434", num_ctx=4096)
    result = await client.chat_stream(
        model="llama3.2:3b-instruct-q4_K_M",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.3,
    )

    assert route.called
    sent_body = json.loads(route.calls.last.request.content)
    assert sent_body["stream"] is True
    assert sent_body["options"] == {"temperature": 0.3, "num_ctx": 4096}

    assert result.content == '{"ok": true}'
    assert result.ttft_ms is not None and result.ttft_ms >= 0.0
    assert result.total_latency_ms >= result.ttft_ms
    assert result.prompt_eval_count == 120
    assert result.eval_count == 40
    assert result.prompt_eval_tps == pytest.approx(400.0)
    assert result.decode_tps == pytest.approx(50.0)
    assert result.load_duration_ns == 50_000_000


@respx.mock
async def test_chat_stream_zero_eval_duration_returns_zero_tps() -> None:
    events = [
        {
            "message": {"role": "assistant", "content": "{}"},
            "done": True,
            "eval_count": 5,
            "eval_duration": 0,
        }
    ]
    respx.post("http://test-ollama:11434/api/chat").mock(
        return_value=httpx.Response(200, content=_ndjson(events))
    )
    client = OllamaClient(base_url="http://test-ollama:11434")
    result = await client.chat_stream(model="m", messages=[{"role": "user", "content": "x"}])
    assert result.decode_tps == 0.0
    assert result.prompt_eval_tps == 0.0


@respx.mock
async def test_chat_stream_raises_on_ollama_error_event() -> None:
    events = [{"error": "model not found"}]
    respx.post("http://test-ollama:11434/api/chat").mock(
        return_value=httpx.Response(200, content=_ndjson(events))
    )
    client = OllamaClient(base_url="http://test-ollama:11434")
    with pytest.raises(RuntimeError, match="model not found"):
        await client.chat_stream(model="missing", messages=[{"role": "user", "content": "x"}])


@respx.mock
async def test_get_model_vram_mb_from_api_ps() -> None:
    vram_bytes = 2500 * 1024 * 1024
    respx.get("http://test-ollama:11434/api/ps").mock(
        return_value=httpx.Response(
            200,
            json={"models": [{"name": "llama3.2:3b-instruct-q4_K_M", "size_vram": vram_bytes}]},
        )
    )
    client = OllamaClient(base_url="http://test-ollama:11434")
    vram_mb = await client.get_model_vram_mb("llama3.2:3b-instruct-q4_K_M")
    assert vram_mb == pytest.approx(2500.0)
    assert await client.get_model_vram_mb("other-model") is None


@respx.mock
async def test_health_check_handles_connection_failure() -> None:
    respx.get("http://test-ollama:11434/api/ps").mock(side_effect=httpx.ConnectError("refused"))
    client = OllamaClient(base_url="http://test-ollama:11434")
    connected, loaded = await client.health_check()
    assert connected is False
    assert loaded == []
