"""Self-contained Kaggle Dual-T4 benchmark runner for local-slm-bench.

Kaggle only uploads this single script file (not src/ or data/), so this script:
1. Clones REPO_URL into /tmp/repo.
2. Installs the package with `pip install .` inside /tmp/repo.
3. Installs and starts Ollama, waiting for http://localhost:11434.
4. Sweeps each exact model tag sequentially (pull -> warmup -> sweep -> checkpoint -> rm)
   to keep Kaggle disk usage within limits.
5. Writes outputs strictly to /kaggle/working/.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_URL = "https://github.com/Pacify-14/local-slm-bench.git"
REPO_DIR = Path("/tmp/repo")
OUTPUT_DIR = Path("/kaggle/working")
OUTPUT_JSON = OUTPUT_DIR / "benchmark_results.json"
OUTPUT_CSV = OUTPUT_DIR / "benchmark_summary.csv"
OLLAMA_URL = "http://localhost:11434"

MODEL_TAGS = [
    "llama3.2:3b-instruct-q4_K_M",
    "llama3.2:3b-instruct-q5_K_M",
    "mistral:7b-instruct-v0.3-q4_K_M",
    "mistral:7b-instruct-v0.3-q5_K_M",
    "phi4:14b-q4_K_M",
    "hf.co/bartowski/phi-4-GGUF:Q5_K_M",
]
TEMPERATURES = [0.0, 0.3, 0.7]


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check)


def clone_and_install_repo() -> Path:
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run_cmd(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])
    run_cmd(
        [sys.executable, "-m", "pip", "install", "."],
        cwd=REPO_DIR,
    )
    return REPO_DIR / "data" / "eval_dataset.jsonl"


def install_ollama() -> None:
    if shutil.which("ollama") is None:
        if shutil.which("zstd") is None:
            print("Installing zstd and pciutils...", flush=True)
            subprocess.run(
                "apt-get update -qq && apt-get install -y -qq zstd pciutils",
                shell=True,
                check=True,
            )
        print("Installing Ollama...", flush=True)
        subprocess.run(
            "curl -fsSL https://ollama.com/install.sh | sh",
            shell=True,
            check=True,
        )
    else:
        print("Ollama already installed.", flush=True)


def detect_source() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle_dual_t4"
    return "nvidia_t4_colab"


def wait_for_ollama(timeout_s: int = 90) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as resp:
                if resp.status == 200:
                    print("Ollama server is ready.", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2)
    raise RuntimeError(f"Ollama did not become ready within {timeout_s}s.")


def warmup_model(model: str) -> None:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK"}],
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": 4096},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        resp.read()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path = clone_and_install_repo()

    # Import after installing package from /tmp/repo.
    import asyncio

    from slm_bench.benchmark import load_dataset, run_matrix, write_results

    install_ollama()
    env = os.environ.copy()
    env.setdefault("OLLAMA_HOST", "0.0.0.0:11434")
    ollama_proc = subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    all_summaries: list[dict] = []
    all_details: list[dict] = []

    try:
        wait_for_ollama()
        samples = load_dataset(dataset_path)

        for model in MODEL_TAGS:
            print(f"\n=== Sweeping {model} ===", flush=True)
            run_cmd(["ollama", "pull", model])
            try:
                print(f"Warming up {model}...", flush=True)
                warmup_model(model)

                summaries, details = asyncio.run(
                    run_matrix(
                        samples=samples,
                        models=[model],
                        temperatures=TEMPERATURES,
                        ollama_url=OLLAMA_URL,
                        max_retries=2,
                        timeout=240.0,
                        output_json=None,
                        output_csv=None,
                    )
                )
                all_summaries.extend(summaries)
                all_details.extend(details)

                # Checkpoint after every model strictly to /kaggle/working/.
                write_results(
                    all_summaries,
                    all_details,
                    OUTPUT_JSON,
                    OUTPUT_CSV,
                    source=detect_source(),
                )
                print(f"Checkpointed results to {OUTPUT_JSON} and {OUTPUT_CSV}", flush=True)
            finally:
                print(f"Removing {model} to reclaim Kaggle disk space...", flush=True)
                run_cmd(["ollama", "rm", model], check=False)
    finally:
        ollama_proc.terminate()
        try:
            ollama_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            ollama_proc.kill()

    print(f"\nDone. Outputs written to {OUTPUT_JSON} and {OUTPUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
