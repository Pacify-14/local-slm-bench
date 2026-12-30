"""Unit tests for Pydantic v2 extraction engine and self-correction retry loop."""

import json

from slm_bench.extractor import extract_structured, strip_markdown_fences
from slm_bench.ollama_client import OllamaStreamResult
from slm_bench.schemas import InvoiceRecord, SupportTicket


class FakeOllamaClient:
    """Minimal mocked OllamaClient yielding scripted streaming responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    async def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        num_ctx: int | None = None,
    ) -> OllamaStreamResult:
        self.calls.append([dict(m) for m in messages])
        content = self._responses.pop(0)
        return OllamaStreamResult(
            content=content,
            ttft_ms=100.0,
            total_latency_ms=450.0,
            prompt_eval_count=100,
            prompt_eval_duration_ns=200_000_000,
            prompt_eval_tps=500.0,
            eval_count=50,
            eval_duration_ns=1_000_000_000,
            decode_tps=50.0,
            load_duration_ns=0,
        )


VALID_INVOICE_JSON = json.dumps(
    {
        "invoice_number": "INV-100",
        "vendor_name": "Northwind",
        "invoice_date": "2026-03-14",
        "currency": "USD",
        "total_amount": 250.0,
        "line_items": [
            {"description": "Hosting", "quantity": 1, "unit_price": 250.0, "total": 250.0}
        ],
    }
)


def test_strip_markdown_fences() -> None:
    fenced = '```json\n{"a": 1}\n```'
    assert strip_markdown_fences(fenced) == '{"a": 1}'
    assert strip_markdown_fences('  {"a": 1}  ') == '{"a": 1}'


async def test_extract_passes_on_first_attempt_with_fences() -> None:
    client = FakeOllamaClient([f"```json\n{VALID_INVOICE_JSON}\n```"])
    result = await extract_structured(
        client=client,  # type: ignore[arg-type]
        text="Invoice INV-100 from Northwind...",
        schema=InvoiceRecord,
        model="llama3.2:3b-instruct-q4_K_M",
        temperature=0.0,
        max_retries=2,
    )
    assert result.valid is True
    assert result.attempts == 1
    assert result.recovered_on_retry is False
    assert result.errors == []
    assert result.data is not None
    assert result.data["invoice_number"] == "INV-100"
    assert result.metrics.total_latency_ms == 450.0
    assert result.metrics.first_ttft_ms == 100.0
    assert result.metrics.mean_decode_tps == 50.0


async def test_extract_recovers_on_retry_after_validation_error() -> None:
    # Missing required 'total_amount' and invalid 'currency' length on try 1.
    bad_json = json.dumps(
        {
            "invoice_number": "INV-100",
            "vendor_name": "Northwind",
            "invoice_date": "2026-03-14",
            "currency": "DOLLARS",
        }
    )
    client = FakeOllamaClient([bad_json, VALID_INVOICE_JSON])
    result = await extract_structured(
        client=client,  # type: ignore[arg-type]
        text="Invoice INV-100 from Northwind...",
        schema=InvoiceRecord,
        model="llama3.2:3b-instruct-q4_K_M",
        max_retries=2,
    )
    assert result.valid is True
    assert result.attempts == 2
    assert result.recovered_on_retry is True
    assert len(result.errors) == 1
    assert "total_amount" in result.errors[0]
    # Verify correction message fed ValidationError JSON back into attempt 2.
    assert len(client.calls) == 2
    retry_prompt = client.calls[1][-1]["content"]
    assert "total_amount" in retry_prompt
    assert result.metrics.total_latency_ms == 900.0
    assert result.metrics.total_eval_tokens == 100


async def test_extract_recovers_after_json_decode_error() -> None:
    valid_ticket = json.dumps(
        {
            "category": "outage",
            "priority": "critical",
            "summary": "SSO login loop blocking EU-West",
            "requires_escalation": True,
        }
    )
    client = FakeOllamaClient(["Sorry, here is the JSON: {broken", valid_ticket])
    result = await extract_structured(
        client=client,  # type: ignore[arg-type]
        text="Production SSO login loop...",
        schema=SupportTicket,
        model="mistral:7b-instruct-v0.3-q4_K_M",
        max_retries=2,
    )
    assert result.valid is True
    assert result.attempts == 2
    assert result.recovered_on_retry is True
    assert result.errors[0].startswith("JSONDecodeError:")


async def test_extract_exhausts_retries() -> None:
    client = FakeOllamaClient(["not json", "{still bad", '{"invoice_number": "only"}'])
    result = await extract_structured(
        client=client,  # type: ignore[arg-type]
        text="Broken text",
        schema=InvoiceRecord,
        model="phi4:14b-q4_K_M",
        max_retries=2,
    )
    assert result.valid is False
    assert result.data is None
    assert result.attempts == 3
    assert result.recovered_on_retry is False
    assert len(result.errors) == 3
    assert len(result.metrics.per_attempt) == 3
