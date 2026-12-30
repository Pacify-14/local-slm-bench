# local-slm-bench

Reproducible, air-gapped FastAPI structured-extraction service backed by quantized local SLMs on Ollama, paired with a Pydantic v2 self-correction retry engine, a CLI + Kaggle Dual-T4 GPU benchmark harness, and a static Chart.js benchmark explorer.

## Architecture

```mermaid
flowchart LR
    Client["HTTP Client / Benchmark CLI"] --> API["FastAPI Service (api.py)"]
    API --> Extractor["Self-Correction Engine (extractor.py)"]
    Extractor --> ClientLib["Streaming Ollama Client (ollama_client.py)"]
    ClientLib --> Ollama["Ollama Runtime (/api/chat, /api/ps)"]
    subgraph AirGap["Docker bridge network: internal: true"]
        API
        Ollama
    end
    Bench["benchmark.py / Kaggle T4 Runner"] --> Extractor
    Bench --> JSON["docs/data/benchmark_results.json"]
    JSON --> Dash["GitHub Pages Dashboard (docs/index.html)"]
```

## Quickstart

```bash
# Install runtime + dev dependencies
uv sync --extra dev

# Run offline tests & lint
make test
make lint

# Validate dataset, Pydantic schemas, and benchmark matrix without Ollama
make dry-run
```

## Air-Gapped Deployment & Verification

`docker-compose.yml` places `api` and `ollama` on a bridge network with `internal: true` so containers have zero outbound internet egress at inference time. Pre-populate the `slm_bench_ollama_data` named volume with your desired model weights before bringing the stack up.

```bash
# Start air-gapped stack
make up-airgap

# Verify health
curl -s http://127.0.0.1:8000/health | jq .

# Verify zero external egress from the api container (should fail)
docker compose exec api python -c "import urllib.request; urllib.request.urlopen('https://example.com', timeout=3)"
```

## Kaggle Dual-T4 Benchmark Runner

`kaggle/run_kaggle_bench.py` clones this repository into `/tmp/repo`, installs it with `pip install --no-build-isolation -e .`, installs Ollama, and sweeps all 6 model tags sequentially (`pull` → warmup → `[0.0, 0.3, 0.7]` → checkpoint → `rm`), writing outputs strictly to `/kaggle/working/benchmark_results.json` and `/kaggle/working/benchmark_summary.csv`.

```bash
make kaggle-push
make kaggle-pull
```

## Model & Quantization Matrix

Evaluated across temperatures `[0.0, 0.3, 0.7]` with `num_ctx: 4096`:

| Model | Quant | Ollama Tag | 1st-Pass % | Post-Retry % | TTFT (ms) | Decode tok/s | VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.2 3B | Q4_K_M | `llama3.2:3b-instruct-q4_K_M` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Llama-3.2 3B | Q5_K_M | `llama3.2:3b-instruct-q5_K_M` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Mistral 7B v0.3 | Q4_K_M | `mistral:7b-instruct-v0.3-q4_K_M` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Mistral 7B v0.3 | Q5_K_M | `mistral:7b-instruct-v0.3-q5_K_M` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Phi-4 14B | Q4_K_M | `phi4:14b-q4_K_M` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Phi-4 14B | Q5_K_M | `hf.co/bartowski/phi-4-GGUF:Q5_K_M` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

## Static Dashboard

Preview the interactive Chart.js dashboard locally:

```bash
python3 -m http.server -d docs 8080
# Open http://localhost:8080
```
