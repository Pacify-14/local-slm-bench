"""FastAPI structured-extraction service backed by local Ollama SLMs."""

from fastapi import Depends, FastAPI, HTTPException

from slm_bench import __version__
from slm_bench.config import Settings, get_settings
from slm_bench.extractor import extract_structured
from slm_bench.ollama_client import OllamaClient
from slm_bench.schemas import (
    SCHEMA_REGISTRY,
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
    ModelInfo,
    ModelsResponse,
)

app = FastAPI(
    title="local-slm-bench",
    version=__version__,
    description="Air-gapped structured-extraction API backed by quantized local SLMs on Ollama.",
)


def get_ollama_client(settings: Settings = Depends(get_settings)) -> OllamaClient:
    """Dependency returning an OllamaClient configured from runtime settings."""
    return OllamaClient(
        base_url=settings.ollama_base_url,
        timeout=settings.timeout,
        num_ctx=settings.num_ctx,
    )


@app.get("/health", response_model=HealthResponse)
async def health(
    settings: Settings = Depends(get_settings),
    client: OllamaClient = Depends(get_ollama_client),
) -> HealthResponse:
    """Return service status, Ollama connectivity, and currently loaded models."""
    connected, loaded_models = await client.health_check()
    return HealthResponse(
        status="ok" if connected else "degraded",
        ollama_connected=connected,
        ollama_base_url=settings.ollama_base_url,
        loaded_models=loaded_models,
    )


@app.get("/models", response_model=ModelsResponse)
async def list_models(
    settings: Settings = Depends(get_settings),
    client: OllamaClient = Depends(get_ollama_client),
) -> ModelsResponse:
    """List installed Ollama models merged with live VRAM stats from /api/ps."""
    try:
        installed = await client.list_models()
        running = await client.get_running_models()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ollama unavailable: {exc}") from exc

    vram_by_name: dict[str, float | None] = {}
    for entry in running:
        name = str(entry.get("name") or entry.get("model") or "")
        raw_vram = entry.get("size_vram")
        vram_by_name[name] = (
            round(raw_vram / (1024 * 1024), 2) if isinstance(raw_vram, (int, float)) else None
        )

    models: list[ModelInfo] = []
    for entry in installed:
        name = str(entry.get("name") or entry.get("model") or "")
        raw_size = entry.get("size")
        size_mb = round(raw_size / (1024 * 1024), 2) if isinstance(raw_size, (int, float)) else None
        models.append(
            ModelInfo(
                name=name,
                size_mb=size_mb,
                size_vram_mb=vram_by_name.get(name),
                loaded=name in vram_by_name,
            )
        )

    return ModelsResponse(ollama_base_url=settings.ollama_base_url, models=models)


@app.post("/v1/extract", response_model=ExtractResponse)
async def extract(
    request: ExtractRequest,
    settings: Settings = Depends(get_settings),
    client: OllamaClient = Depends(get_ollama_client),
) -> ExtractResponse:
    """Extract and validate structured JSON with automated self-correction retries."""
    schema = SCHEMA_REGISTRY.get(request.schema_name)
    if schema is None:
        raise HTTPException(status_code=400, detail=f"Unknown schema: {request.schema_name}")

    model = request.model or settings.default_model
    max_retries = request.max_retries if request.max_retries is not None else settings.max_retries

    try:
        vram_mb = await client.get_model_vram_mb(model)
    except Exception:
        vram_mb = None

    try:
        result = await extract_structured(
            client=client,
            text=request.text,
            schema=schema,
            model=model,
            temperature=request.temperature,
            max_retries=max_retries,
            num_ctx=settings.num_ctx,
            size_vram_mb=vram_mb,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Extraction failed: {exc}") from exc

    return ExtractResponse(
        schema_name=request.schema_name,
        model=model,
        temperature=request.temperature,
        **result.model_dump(),
    )
