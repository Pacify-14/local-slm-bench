"""Async streaming Ollama REST API client with TTFT and throughput metrics."""

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class OllamaStreamResult:
    """Captured content and timing telemetry from a streamed /api/chat call."""

    content: str
    ttft_ms: float | None
    total_latency_ms: float
    prompt_eval_count: int
    prompt_eval_duration_ns: int
    prompt_eval_tps: float
    eval_count: int
    eval_duration_ns: int
    decode_tps: float
    load_duration_ns: int


def compute_tps(count: int, duration_ns: int) -> float:
    """Compute tokens per second from Ollama count and nanosecond duration."""
    if count <= 0 or duration_ns <= 0:
        return 0.0
    return count / (duration_ns / 1e9)


class OllamaClient:
    """Async client for Ollama's streaming chat and model-inspection endpoints."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        num_ctx: int = 4096,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx
        self._external_client = http_client

    async def _get_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._external_client is not None:
            return self._external_client, False
        return httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout), True

    async def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        num_ctx: int | None = None,
    ) -> OllamaStreamResult:
        """Stream POST /api/chat and measure TTFT and native Ollama throughput."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx if num_ctx is not None else self.num_ctx,
            },
        }

        client, should_close = await self._get_client()
        chunks: list[str] = []
        ttft_ms: float | None = None
        final_meta: dict[str, Any] = {}
        start = time.perf_counter()

        try:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    event = json.loads(stripped)
                    if "error" in event:
                        raise RuntimeError(f"Ollama error: {event['error']}")

                    message = event.get("message") or {}
                    delta = message.get("content") or ""
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - start) * 1000.0
                        chunks.append(delta)

                    if event.get("done") is True:
                        final_meta = event
        finally:
            if should_close:
                await client.aclose()

        total_latency_ms = (time.perf_counter() - start) * 1000.0
        prompt_eval_count = int(final_meta.get("prompt_eval_count") or 0)
        prompt_eval_duration_ns = int(final_meta.get("prompt_eval_duration") or 0)
        eval_count = int(final_meta.get("eval_count") or 0)
        eval_duration_ns = int(final_meta.get("eval_duration") or 0)
        load_duration_ns = int(final_meta.get("load_duration") or 0)

        return OllamaStreamResult(
            content="".join(chunks),
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            prompt_eval_count=prompt_eval_count,
            prompt_eval_duration_ns=prompt_eval_duration_ns,
            prompt_eval_tps=compute_tps(prompt_eval_count, prompt_eval_duration_ns),
            eval_count=eval_count,
            eval_duration_ns=eval_duration_ns,
            decode_tps=compute_tps(eval_count, eval_duration_ns),
            load_duration_ns=load_duration_ns,
        )

    async def get_running_models(self) -> list[dict[str, Any]]:
        """Query GET /api/ps for currently loaded models and VRAM usage."""
        client, should_close = await self._get_client()
        try:
            resp = await client.get(f"{self.base_url}/api/ps")
            resp.raise_for_status()
            data = resp.json()
            return list(data.get("models") or [])
        finally:
            if should_close:
                await client.aclose()

    async def get_model_vram_mb(self, model: str) -> float | None:
        """Return size_vram in MB for a loaded model, or None if not loaded."""
        running = await self.get_running_models()
        for entry in running:
            name = entry.get("name") or entry.get("model") or ""
            if name == model or name.startswith(f"{model}:"):
                size_vram = entry.get("size_vram")
                if isinstance(size_vram, (int, float)):
                    return round(size_vram / (1024 * 1024), 2)
        return None

    async def list_models(self) -> list[dict[str, Any]]:
        """Query GET /api/tags for installed local models."""
        client, should_close = await self._get_client()
        try:
            resp = await client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            return list(data.get("models") or [])
        finally:
            if should_close:
                await client.aclose()

    async def health_check(self) -> tuple[bool, list[str]]:
        """Check Ollama connectivity and return (connected, loaded_model_names)."""
        try:
            running = await self.get_running_models()
            loaded = [
                str(m.get("name") or m.get("model"))
                for m in running
                if m.get("name") or m.get("model")
            ]
            return True, loaded
        except (httpx.HTTPError, ValueError, RuntimeError):
            return False, []
