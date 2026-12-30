# SPEC: `local-slm-bench` — Offline Local SLM Inference & Quantization Benchmark

## 1. Objective
Build a reproducible, air-gapped FastAPI structured-extraction service backed by quantized local SLMs on Ollama, paired with:
1. A Pydantic v2 validation + automated self-correction retry engine.
2. A CLI + Kaggle Dual-T4 GPU benchmark harness evaluating **Llama-3.2-3B**, **Mistral-7B-v0.3**, and **Phi-4-14B** across **GGUF Q4_K_M / Q5_K_M** quantization and sampling temperatures (`0.0`, `0.3`, `0.7`) on **TTFT**, **decode throughput (tok/s)**, **VRAM usage**, and **first-pass vs. post-retry schema compliance**.
3. A zero-backend static interactive dashboard (`docs/index.html`) deployable on GitHub Pages.

## 2. Tech Stack & Constraints
- **Python 3.12+**, `uv` or `pyproject.toml` (`fastapi`, `uvicorn[standard]`, `pydantic>=2.9`, `httpx`, `typer`, `rich`, `pytest`, `pytest-asyncio`, `respx`).
- **Runtime:** Ollama REST API (`/api/chat` with `stream: true` for accurate client-side TTFT measurement + native Ollama `eval_count` / `eval_duration` metrics).
- **Air-gapped guarantee:** `docker-compose.yml` must isolate `api` and `ollama` on a Docker bridge network with `internal: true` (zero outbound internet egress at inference time; weights pre-populated into a named volume).
- **No paid APIs, no cloud dependencies.**

## 3. Repository Structure
```text
local-slm-bench/
├── pyproject.toml
├── Makefile                    # test, lint, up-airgap, bench-local, kaggle-push, kaggle-pull
├── Dockerfile                  # slim Python 3.12 FastAPI container
├── docker-compose.yml          # api + ollama on `internal: true` air-gapped network
├── src/slm_bench/
│   ├── __init__.py
│   ├── config.py               # pydantic-settings (OLLAMA_BASE_URL, DEFAULT_MODEL, MAX_RETRIES, TIMEOUT)
│   ├── schemas.py              # 3 realistic extraction schemas (InvoiceRecord, SupportTicket, ClinicalNote) + API request/response models
│   ├── ollama_client.py        # async streaming httpx client measuring TTFT (ms), total latency, prompt_eval_tok/s, decode_tok/s
│   ├── extractor.py            # Pydantic v2 validation + self-correction retry loop (feeds ValidationError JSON back to model)
│   ├── api.py                  # FastAPI app: GET /health, GET /models, POST /v1/extract
│   └── benchmark.py            # Typer CLI running model x quant x temperature matrix over golden dataset
├── data/
│   └── eval_dataset.jsonl      # 24 realistic unstructured text samples (8 per schema: Invoice, SupportTicket, ClinicalNote) including edge cases (missing fields, currency formats, nested line items, dates)
├── kaggle/
│   ├── kernel-metadata.json    # Kaggle CLI push config (enable_gpu: true, machine_shape: NvidiaTeslaT4, enable_internet: true)
│   └── run_kaggle_bench.py     # Self-contained Kaggle script: installs Ollama, starts daemon, pulls each model sequentially (deleting after sweep to fit Kaggle disk), runs benchmark.py, writes results.json + summary.csv
├── docs/
│   ├── index.html              # Self-contained interactive benchmark explorer (Chart.js) loading ./data/benchmark_results.json
│   └── data/
│       └── benchmark_results.json  # Sample/latest benchmark output
├── tests/
│   ├── test_extractor.py       # Unit tests with mocked Ollama responses (pass on try 1, fail->self-correct on try 2, exhaust retries)
│   ├── test_ollama_client.py   # Streaming chunk parser + TTFT / tok/s math verification using respx
│   └── test_api.py             # FastAPI TestClient tests for /health and /v1/extract
└── README.md                   # Architecture diagram (Mermaid), quickstart, air-gapped verification steps, benchmark table placeholder
```

## 4. Model & Quantization Matrix
Use these exact Ollama tags:
- **Llama-3.2 3B:** `llama3.2:3b-instruct-q4_K_M`, `llama3.2:3b-instruct-q5_K_M`
- **Mistral 7B v0.3:** `mistral:7b-instruct-v0.3-q4_K_M`, `mistral:7b-instruct-v0.3-q5_K_M`
- **Phi-4 14B:** `phi4:14b-q4_K_M`, `hf.co/bartowski/phi-4-GGUF:Q5_K_M`

Temperatures to sweep: `[0.0, 0.3, 0.7]`.
Context length: `num_ctx: 4096` across all runs for apples-to-apples comparison.

## 5. Core Implementation Details
### A. Streaming Metrics (`ollama_client.py`)
- Call `POST {OLLAMA_BASE_URL}/api/chat` with `stream: true`, `options: {"temperature": temp, "num_ctx": 4096}`.
- Measure `ttft_ms`: time from request send (`time.perf_counter()`) to the first non-empty content delta chunk.
- From the final `done: true` chunk, extract `prompt_eval_count`, `prompt_eval_duration`, `eval_count`, `eval_duration`, `load_duration`.
- Compute `decode_tps = eval_count / (eval_duration / 1e9)` (guard against zero division).
- Also query `GET /api/ps` once per model to record `size_vram` (MB).

### B. Self-Correction Retry Loop (`extractor.py`)
- System prompt instructs the model to output ONLY raw JSON matching `schema.model_json_schema()` (no markdown fences).
- Strip accidental ```json fences before `json.loads()`, then validate with `schema.model_validate()`.
- On `json.JSONDecodeError` or `pydantic.ValidationError`:
  - Append the failed assistant output and a concise correction user message containing the exact Pydantic error list (`e.errors()`).
  - Retry up to `max_retries` (default `2`, so up to 3 total attempts).
- Return `ExtractionResult`: `valid: bool`, `data: dict | None`, `attempts: int`, `recovered_on_retry: bool`, `errors: list[str]`, `metrics: AttemptMetrics` (summed latency, per-attempt TTFT & tok/s).

### C. FastAPI Service (`api.py`)
- `GET /health`: returns service status + Ollama connectivity check + loaded models.
- `POST /v1/extract`: accepts `{ "schema_name": "invoice" | "ticket" | "clinical", "text": str, "model": str, "temperature": float, "max_retries": int }`. Returns validated payload + full latency/retry telemetry.

### D. Kaggle GPU Runner (`kaggle/run_kaggle_bench.py`)
- Installs Ollama (`curl -fsSL [https://ollama.com/install.sh](https://ollama.com/install.sh) | sh`), launches `ollama serve` in background, waits for `localhost:11434`.
- Loops through the 6 model tags **one at a time**: `ollama pull <tag>` -> warmup request -> run benchmark across all 3 temperatures -> `ollama rm <tag>` (critical so Kaggle's `/root` disk doesn't fill up).
- Saves `/kaggle/working/benchmark_results.json` and `/kaggle/working/benchmark_summary.csv` after EVERY model finishes (checkpointing so partial runs aren't lost).

## 6. Acceptance Criteria (Must Pass Before Finishing)
1. `pytest -v` passes 100% offline with mocked Ollama streams (zero network required).
2. `ruff check src tests` passes cleanly.
3. `python -m slm_bench.benchmark --dry-run` validates the dataset, schemas, and matrix cleanly.
4. `docs/index.html` renders interactive charts (TTFT vs. Throughput scatter, First-Pass vs. Post-Retry Compliance bar chart, Temperature sensitivity) from `docs/data/benchmark_results.json` with realistic mock/dry-run data until replaced by Kaggle output.