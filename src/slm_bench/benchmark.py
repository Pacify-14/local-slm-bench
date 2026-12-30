"""Typer CLI benchmark harness across model x quantization x temperature."""

import asyncio
import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from slm_bench.extractor import extract_structured
from slm_bench.ollama_client import OllamaClient
from slm_bench.schemas import SCHEMA_REGISTRY

DEFAULT_MODELS: list[str] = [
    "llama3.2:3b-instruct-q4_K_M",
    "llama3.2:3b-instruct-q5_K_M",
    "mistral:7b-instruct-v0.3-q4_K_M",
    "mistral:7b-instruct-v0.3-q5_K_M",
    "phi4:14b-q4_K_M",
    "hf.co/bartowski/phi-4-GGUF:Q5_K_M",
]

DEFAULT_TEMPERATURES: list[float] = [0.0, 0.3, 0.7]
DEFAULT_NUM_CTX = 4096

app = typer.Typer(help="Benchmark local SLMs on structured extraction via Ollama.")
console = Console()


@dataclass
class DatasetSample:
    """Single evaluation sample loaded from JSONL."""

    sample_id: str
    schema_name: str
    text: str
    notes: str | None = None


def parse_model_meta(tag: str) -> tuple[str, str]:
    """Derive human-readable family and quantization label from an Ollama tag."""
    lower = tag.lower()
    if "llama3.2" in lower:
        family = "Llama-3.2-3B"
    elif "mistral" in lower:
        family = "Mistral-7B-v0.3"
    elif "phi4" in lower or "phi-4" in lower:
        family = "Phi-4-14B"
    else:
        family = tag.split(":", 1)[0]

    if "q5_k_m" in lower:
        quant = "Q5_K_M"
    elif "q4_k_m" in lower:
        quant = "Q4_K_M"
    else:
        quant = "custom"
    return family, quant


def load_dataset(path: Path) -> list[DatasetSample]:
    """Load and validate evaluation samples from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    samples: list[DatasetSample] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        sample_id = str(obj["id"])
        schema_name = str(obj["schema_name"])
        text = str(obj["text"]).strip()
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample id '{sample_id}' on line {line_no}")
        if schema_name not in SCHEMA_REGISTRY:
            raise ValueError(
                f"Unknown schema_name '{schema_name}' on line {line_no}; "
                f"expected one of {sorted(SCHEMA_REGISTRY)}"
            )
        if not text:
            raise ValueError(f"Empty text for sample '{sample_id}' on line {line_no}")
        seen_ids.add(sample_id)
        samples.append(
            DatasetSample(
                sample_id=sample_id,
                schema_name=schema_name,
                text=text,
                notes=obj.get("notes"),
            )
        )
    if not samples:
        raise ValueError(f"Dataset contains no samples: {path}")
    return samples


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def summarize_combo(
    model: str,
    temperature: float,
    records: list[dict[str, Any]],
    vram_mb: float | None,
) -> dict[str, Any]:
    """Aggregate per-sample records into a single model x temperature summary row."""
    family, quant = parse_model_meta(model)
    total = len(records)
    first_pass = sum(1 for r in records if r["valid"] and r["attempts"] == 1)
    post_retry = sum(1 for r in records if r["valid"])
    recovered = sum(1 for r in records if r["recovered_on_retry"])
    ttfts = [float(r["first_ttft_ms"]) for r in records if r["first_ttft_ms"] is not None]
    decode_rates = [float(r["mean_decode_tps"]) for r in records if r["mean_decode_tps"] > 0]
    prompt_rates = [
        float(r["mean_prompt_eval_tps"]) for r in records if r["mean_prompt_eval_tps"] > 0
    ]
    latencies = [float(r["total_latency_ms"]) for r in records]
    attempts = [float(r["attempts"]) for r in records]

    return {
        "model": model,
        "family": family,
        "quant": quant,
        "temperature": temperature,
        "num_ctx": DEFAULT_NUM_CTX,
        "samples": total,
        "first_pass_compliance_pct": round((first_pass / total) * 100.0, 2) if total else 0.0,
        "post_retry_compliance_pct": round((post_retry / total) * 100.0, 2) if total else 0.0,
        "recovered_count": recovered,
        "avg_attempts": round(_mean(attempts), 2),
        "avg_ttft_ms": round(_mean(ttfts), 2),
        "avg_decode_tps": round(_mean(decode_rates), 2),
        "avg_prompt_eval_tps": round(_mean(prompt_rates), 2),
        "avg_latency_ms": round(_mean(latencies), 2),
        "vram_mb": vram_mb,
    }


def write_results(
    summaries: list[dict[str, Any]],
    details: list[dict[str, Any]],
    output_json: Path,
    output_csv: Path | None,
    source: str = "ollama",
) -> None:
    """Persist benchmark JSON (and optional CSV summary)."""
    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": source,
        "num_ctx": DEFAULT_NUM_CTX,
        "summary": summaries,
        "results": details,
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "model",
            "family",
            "quant",
            "temperature",
            "num_ctx",
            "samples",
            "first_pass_compliance_pct",
            "post_retry_compliance_pct",
            "recovered_count",
            "avg_attempts",
            "avg_ttft_ms",
            "avg_decode_tps",
            "avg_prompt_eval_tps",
            "avg_latency_ms",
            "vram_mb",
        ]
        with output_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in summaries:
                writer.writerow(row)


async def run_matrix(
    samples: list[DatasetSample],
    models: list[str],
    temperatures: list[float],
    ollama_url: str,
    max_retries: int,
    timeout: float,
    output_json: Path | None,
    output_csv: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run benchmark matrix against Ollama and checkpoint after each model."""
    client = OllamaClient(base_url=ollama_url, timeout=timeout, num_ctx=DEFAULT_NUM_CTX)
    summaries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []

    for model in models:
        try:
            vram_mb = await client.get_model_vram_mb(model)
        except Exception:
            vram_mb = None

        for temp in temperatures:
            combo_records: list[dict[str, Any]] = []
            for sample in samples:
                schema = SCHEMA_REGISTRY[sample.schema_name]
                result = await extract_structured(
                    client=client,
                    text=sample.text,
                    schema=schema,
                    model=model,
                    temperature=temp,
                    max_retries=max_retries,
                    num_ctx=DEFAULT_NUM_CTX,
                    size_vram_mb=vram_mb,
                )
                record = {
                    "sample_id": sample.sample_id,
                    "schema_name": sample.schema_name,
                    "model": model,
                    "temperature": temp,
                    "valid": result.valid,
                    "attempts": result.attempts,
                    "recovered_on_retry": result.recovered_on_retry,
                    "errors": result.errors,
                    "first_ttft_ms": result.metrics.first_ttft_ms,
                    "mean_decode_tps": result.metrics.mean_decode_tps,
                    "mean_prompt_eval_tps": result.metrics.mean_prompt_eval_tps,
                    "total_latency_ms": result.metrics.total_latency_ms,
                    "total_prompt_tokens": result.metrics.total_prompt_tokens,
                    "total_eval_tokens": result.metrics.total_eval_tokens,
                    "vram_mb": vram_mb,
                }
                combo_records.append(record)
                details.append(record)

            if vram_mb is None:
                try:
                    vram_mb = await client.get_model_vram_mb(model)
                except Exception:
                    vram_mb = None
            summaries.append(summarize_combo(model, temp, combo_records, vram_mb))

        if output_json is not None:
            write_results(summaries, details, output_json, output_csv, source="ollama")

    return summaries, details


def _render_dry_run(
    samples: list[DatasetSample],
    models: list[str],
    temperatures: list[float],
) -> None:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.schema_name] = counts.get(sample.schema_name, 0) + 1

    schema_table = Table(title="Dataset Validation (Dry Run)")
    schema_table.add_column("Schema", style="cyan")
    schema_table.add_column("Samples", justify="right")
    schema_table.add_column("JSON Schema Valid", style="green")
    for schema_name in sorted(SCHEMA_REGISTRY):
        SCHEMA_REGISTRY[schema_name].model_json_schema()
        schema_table.add_row(schema_name, str(counts.get(schema_name, 0)), "yes")
    console.print(schema_table)

    matrix_table = Table(
        title=f"Benchmark Matrix ({len(models)} models x {len(temperatures)} temps "
        f"x {len(samples)} samples = {len(models) * len(temperatures) * len(samples)} runs)"
    )
    matrix_table.add_column("Model Tag", style="magenta")
    matrix_table.add_column("Family")
    matrix_table.add_column("Quant")
    matrix_table.add_column("Temperatures")
    matrix_table.add_column("num_ctx", justify="right")
    temp_str = ", ".join(str(t) for t in temperatures)
    for model in models:
        family, quant = parse_model_meta(model)
        matrix_table.add_row(model, family, quant, temp_str, str(DEFAULT_NUM_CTX))
    console.print(matrix_table)


def _render_summary(summaries: list[dict[str, Any]]) -> None:
    table = Table(title="Benchmark Summary")
    table.add_column("Model", style="magenta")
    table.add_column("Temp", justify="right")
    table.add_column("1st-Pass %", justify="right")
    table.add_column("Post-Retry %", justify="right")
    table.add_column("TTFT (ms)", justify="right")
    table.add_column("Decode tok/s", justify="right")
    table.add_column("VRAM (MB)", justify="right")
    for row in summaries:
        vram = f"{row['vram_mb']:.0f}" if row["vram_mb"] is not None else "n/a"
        table.add_row(
            row["model"],
            f"{row['temperature']:.1f}",
            f"{row['first_pass_compliance_pct']:.1f}",
            f"{row['post_retry_compliance_pct']:.1f}",
            f"{row['avg_ttft_ms']:.1f}",
            f"{row['avg_decode_tps']:.1f}",
            vram,
        )
    console.print(table)


@app.command()
def main(
    dataset: Path = typer.Option(
        Path("data/eval_dataset.jsonl"),
        "--dataset",
        help="Path to the JSONL evaluation dataset.",
    ),
    models: list[str] | None = typer.Option(
        None,
        "--models",
        help="One or more Ollama model tags (repeat flag to pass multiple).",
    ),
    temperatures: list[float] | None = typer.Option(
        None,
        "--temperatures",
        help="Sampling temperatures to sweep (repeat flag to pass multiple).",
    ),
    ollama_url: str = typer.Option(
        "http://localhost:11434",
        "--ollama-url",
        help="Ollama base URL.",
    ),
    max_retries: int = typer.Option(
        2,
        "--max-retries",
        min=0,
        max=10,
        help="Maximum self-correction retries per sample.",
    ),
    timeout: float = typer.Option(
        180.0,
        "--timeout",
        help="Per-request timeout in seconds.",
    ),
    output_json: Path = typer.Option(
        Path("docs/data/benchmark_results.json"),
        "--output-json",
        help="Destination path for benchmark JSON output.",
    ),
    output_csv: Path | None = typer.Option(
        Path("docs/data/benchmark_summary.csv"),
        "--output-csv",
        help="Destination path for benchmark summary CSV.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Validate dataset, schemas, and matrix without calling Ollama.",
    ),
) -> None:
    """Validate dataset and run the local SLM quantization benchmark matrix."""
    selected_models = models if models else DEFAULT_MODELS
    selected_temps = temperatures if temperatures else DEFAULT_TEMPERATURES
    samples = load_dataset(dataset)

    if dry_run:
        _render_dry_run(samples, selected_models, selected_temps)
        console.print("[green]Dry run passed:[/green] dataset, schemas, and matrix are valid.")
        return

    summaries, _ = asyncio.run(
        run_matrix(
            samples=samples,
            models=selected_models,
            temperatures=selected_temps,
            ollama_url=ollama_url,
            max_retries=max_retries,
            timeout=timeout,
            output_json=output_json,
            output_csv=output_csv,
        )
    )
    _render_summary(summaries)
    console.print(f"[green]Saved JSON results:[/green] {output_json}")
    if output_csv is not None:
        console.print(f"[green]Saved CSV summary:[/green] {output_csv}")


if __name__ == "__main__":
    app()
