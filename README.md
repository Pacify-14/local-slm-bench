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

Evaluated on an NVIDIA T4 GPU (`nvidia_t4_colab`) across temperatures `[0.0, 0.3, 0.7]` (24 samples/run, 72 total per model) with `num_ctx: 4096`, averaged across temperatures:

| Model | Quant | Ollama Tag | 1st-Pass % | Post-Retry % | TTFT (ms) | Decode tok/s | Avg Latency (ms) | VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.2 3B | Q4_K_M | `llama3.2:3b-instruct-q4_K_M` | 84.72% | 91.67% | 78.7 | 60.18 | 3613.4 | 2436 |
| Llama-3.2 3B | Q5_K_M | `llama3.2:3b-instruct-q5_K_M` | 87.50% | 94.44% | 84.8 | 50.03 | 3897.5 | 2725 |
| Mistral 7B v0.3 | Q4_K_M | `mistral:7b-instruct-v0.3-q4_K_M` | 100.00% | 100.00% | 187.6 | 25.33 | 7862.1 | 4722 |
| Mistral 7B v0.3 | Q5_K_M | `mistral:7b-instruct-v0.3-q5_K_M` | 100.00% | 100.00% | 196.0 | 22.21 | 8995.1 | 5434 |
| Phi-4 14B | Q4_K_M | `phi4:14b-q4_K_M` | 100.00% | 100.00% | 281.7 | 11.56 | 13689.5 | 9294 |
| Phi-4 14B | Q5_K_M | `hf.co/bartowski/phi-4-GGUF:Q5_K_M` | 100.00% | 100.00% | 294.6 | 10.24 | 15532.4 | 10712 |

### Key Findings

- **Llama-3.2 retry recovery:** The Pydantic v2 self-correction loop recovers **5/72 samples (+6.9 pp)** for both Llama-3.2 3B variants, lifting post-retry compliance from **84.72% → 91.67%** (Q4_K_M) and **87.50% → 94.44%** (Q5_K_M) while keeping decode throughput at **50–60 tok/s** and VRAM under **2.8 GB**.
- **Mistral-7B Q4 Pareto optimality:** `mistral:7b-instruct-v0.3-q4_K_M` achieves **100.00% first-pass compliance** across all temperatures (`[0.0, 0.3, 0.7]`) with zero retries, using **4,722 MB VRAM** at **25.33 tok/s** and **7.86 s** average latency; stepping up to Q5_K_M adds **712 MB VRAM** and **1.13 s** latency with no compliance gain.
- **Phi-4 14B diminishing returns:** Both Phi-4 14B quantizations match Mistral-7B Q4's **100.00% first-pass compliance**, but require **2.0–2.3× more VRAM** (9,294–10,712 MB), decode **2.2–2.5× slower** (10.24–11.56 tok/s), and increase average latency to **13.7–15.5 s**.

## Static Dashboard

Preview the interactive Chart.js dashboard locally:

```bash
python3 -m http.server -d docs 8080
# Open http://localhost:8080
```
