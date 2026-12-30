"""Pydantic v2 structured-extraction engine with automated self-correction retries."""

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from slm_bench.ollama_client import OllamaClient
from slm_bench.schemas import AttemptMetrics, AttemptRecord, ExtractionResult

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def strip_markdown_fences(raw_text: str) -> str:
    """Remove accidental markdown code fences wrapping a JSON payload."""
    stripped = raw_text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def build_system_prompt(schema: type[BaseModel]) -> str:
    """Build a strict system prompt embedding the target JSON schema."""
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    return (
        "You are a precise structured data extraction assistant.\n"
        "Extract fields from the user text and output ONLY a valid raw JSON object "
        "matching this exact JSON Schema.\n"
        "Do NOT include markdown fences (```), explanations, or extra text.\n\n"
        f"JSON Schema:\n{schema_json}"
    )


def _format_correction_message(error_summary: str) -> str:
    return (
        "Your previous output failed JSON/schema validation.\n"
        f"Validation error:\n{error_summary}\n"
        "Return ONLY the corrected raw JSON object matching the schema. No markdown fences."
    )


def _aggregate_metrics(
    attempts: list[AttemptRecord],
    size_vram_mb: float | None = None,
) -> AttemptMetrics:
    ttfts = [a.ttft_ms for a in attempts if a.ttft_ms is not None]
    decode_rates = [a.decode_tps for a in attempts if a.decode_tps > 0]
    prompt_rates = [a.prompt_eval_tps for a in attempts if a.prompt_eval_tps > 0]
    return AttemptMetrics(
        total_latency_ms=round(sum(a.total_latency_ms for a in attempts), 3),
        first_ttft_ms=round(ttfts[0], 3) if ttfts else None,
        mean_ttft_ms=round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
        mean_decode_tps=round(sum(decode_rates) / len(decode_rates), 3) if decode_rates else 0.0,
        mean_prompt_eval_tps=(
            round(sum(prompt_rates) / len(prompt_rates), 3) if prompt_rates else 0.0
        ),
        total_prompt_tokens=sum(a.prompt_eval_count for a in attempts),
        total_eval_tokens=sum(a.eval_count for a in attempts),
        size_vram_mb=size_vram_mb,
        per_attempt=attempts,
    )


def _serialize_validation_errors(exc: ValidationError) -> str:
    clean_errors: list[dict[str, Any]] = []
    for err in exc.errors():
        clean_errors.append(
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg", ""),
                "type": err.get("type", ""),
            }
        )
    return json.dumps(clean_errors)


async def extract_structured(
    client: OllamaClient,
    text: str,
    schema: type[BaseModel],
    model: str,
    temperature: float = 0.0,
    max_retries: int = 2,
    num_ctx: int | None = None,
    size_vram_mb: float | None = None,
) -> ExtractionResult:
    """Run extraction with Pydantic v2 validation and self-correction retries."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": build_system_prompt(schema)},
        {"role": "user", "content": text},
    ]

    attempt_records: list[AttemptRecord] = []
    errors: list[str] = []
    total_attempts = max_retries + 1

    for attempt_num in range(1, total_attempts + 1):
        stream_res = await client.chat_stream(
            model=model,
            messages=messages,
            temperature=temperature,
            num_ctx=num_ctx,
        )
        cleaned = strip_markdown_fences(stream_res.content)

        error_msg: str | None = None
        parsed_data: dict[str, Any] | None = None
        is_valid = False

        try:
            raw_obj = json.loads(cleaned)
            validated = schema.model_validate(raw_obj)
            parsed_data = validated.model_dump()
            is_valid = True
        except json.JSONDecodeError as exc:
            error_msg = f"JSONDecodeError: {exc.msg} at line {exc.lineno} col {exc.colno}"
        except ValidationError as exc:
            error_msg = _serialize_validation_errors(exc)

        attempt_records.append(
            AttemptRecord(
                attempt=attempt_num,
                ttft_ms=round(stream_res.ttft_ms, 3) if stream_res.ttft_ms is not None else None,
                total_latency_ms=round(stream_res.total_latency_ms, 3),
                prompt_eval_count=stream_res.prompt_eval_count,
                prompt_eval_duration_ns=stream_res.prompt_eval_duration_ns,
                prompt_eval_tps=round(stream_res.prompt_eval_tps, 3),
                eval_count=stream_res.eval_count,
                eval_duration_ns=stream_res.eval_duration_ns,
                decode_tps=round(stream_res.decode_tps, 3),
                load_duration_ns=stream_res.load_duration_ns,
                valid=is_valid,
                error=error_msg,
            )
        )

        if is_valid:
            return ExtractionResult(
                valid=True,
                data=parsed_data,
                attempts=attempt_num,
                recovered_on_retry=attempt_num > 1,
                errors=errors,
                metrics=_aggregate_metrics(attempt_records, size_vram_mb=size_vram_mb),
            )

        assert error_msg is not None
        errors.append(error_msg)
        messages.append({"role": "assistant", "content": stream_res.content})
        messages.append({"role": "user", "content": _format_correction_message(error_msg)})

    return ExtractionResult(
        valid=False,
        data=None,
        attempts=total_attempts,
        recovered_on_retry=False,
        errors=errors,
        metrics=_aggregate_metrics(attempt_records, size_vram_mb=size_vram_mb),
    )
