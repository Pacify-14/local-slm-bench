"""Pydantic v2 extraction schemas, telemetry models, and API contracts."""

from typing import Any, Literal

from pydantic import BaseModel, Field

SchemaName = Literal["invoice", "ticket", "clinical"]


class LineItem(BaseModel):
    """Single billed line item on an invoice."""

    description: str = Field(..., min_length=1)
    quantity: float = Field(..., gt=0)
    unit_price: float = Field(..., ge=0)
    total: float = Field(..., ge=0)


class InvoiceRecord(BaseModel):
    """Structured extraction schema for vendor invoices."""

    invoice_number: str = Field(..., min_length=1)
    vendor_name: str = Field(..., min_length=1)
    customer_name: str | None = None
    invoice_date: str = Field(..., description="ISO-8601 date YYYY-MM-DD when available.")
    due_date: str | None = Field(default=None, description="ISO-8601 date YYYY-MM-DD if stated.")
    currency: str = Field(default="USD", min_length=3, max_length=3)
    subtotal: float | None = Field(default=None, ge=0)
    tax_amount: float | None = Field(default=None, ge=0)
    total_amount: float = Field(..., ge=0)
    line_items: list[LineItem] = Field(default_factory=list)


class SupportTicket(BaseModel):
    """Structured extraction schema for customer support tickets."""

    ticket_id: str | None = None
    customer_email: str | None = None
    customer_name: str | None = None
    category: Literal["billing", "bug", "feature_request", "account", "outage", "other"]
    priority: Literal["low", "medium", "high", "critical"]
    summary: str = Field(..., min_length=3)
    affected_product: str | None = None
    steps_to_reproduce: list[str] = Field(default_factory=list)
    requires_escalation: bool = False


class MedicationEntry(BaseModel):
    """Structured medication dosage entry extracted from a clinical note."""

    name: str = Field(..., min_length=1)
    dose: str | None = None
    frequency: str | None = None
    route: str | None = None


class ClinicalNote(BaseModel):
    """Structured extraction schema for de-identified clinical encounter notes."""

    patient_id: str | None = None
    encounter_date: str | None = Field(default=None, description="ISO-8601 date YYYY-MM-DD.")
    chief_complaint: str = Field(..., min_length=2)
    diagnoses: list[str] = Field(default_factory=list)
    medications: list[MedicationEntry] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    vitals: dict[str, str] = Field(default_factory=dict)
    follow_up_instructions: str | None = None


SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "invoice": InvoiceRecord,
    "ticket": SupportTicket,
    "clinical": ClinicalNote,
}


class AttemptRecord(BaseModel):
    """Latency and throughput telemetry for a single model generation attempt."""

    attempt: int = Field(..., ge=1)
    ttft_ms: float | None = None
    total_latency_ms: float = 0.0
    prompt_eval_count: int = 0
    prompt_eval_duration_ns: int = 0
    prompt_eval_tps: float = 0.0
    eval_count: int = 0
    eval_duration_ns: int = 0
    decode_tps: float = 0.0
    load_duration_ns: int = 0
    valid: bool = False
    error: str | None = None


class AttemptMetrics(BaseModel):
    """Aggregated telemetry across all attempts of an extraction call."""

    total_latency_ms: float = 0.0
    first_ttft_ms: float | None = None
    mean_ttft_ms: float | None = None
    mean_decode_tps: float = 0.0
    mean_prompt_eval_tps: float = 0.0
    total_prompt_tokens: int = 0
    total_eval_tokens: int = 0
    size_vram_mb: float | None = None
    per_attempt: list[AttemptRecord] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    """Result returned by the self-correcting extraction engine."""

    valid: bool
    data: dict[str, Any] | None = None
    attempts: int = Field(..., ge=1)
    recovered_on_retry: bool = False
    errors: list[str] = Field(default_factory=list)
    metrics: AttemptMetrics = Field(default_factory=AttemptMetrics)


class ExtractRequest(BaseModel):
    """Request payload for POST /v1/extract."""

    schema_name: SchemaName
    text: str = Field(..., min_length=1)
    model: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_retries: int | None = Field(default=None, ge=0, le=10)


class ExtractResponse(ExtractionResult):
    """Response payload for POST /v1/extract."""

    schema_name: SchemaName
    model: str
    temperature: float


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok", "degraded"]
    ollama_connected: bool
    ollama_base_url: str
    loaded_models: list[str] = Field(default_factory=list)


class ModelInfo(BaseModel):
    """Metadata about an available or loaded Ollama model."""

    name: str
    size_mb: float | None = None
    size_vram_mb: float | None = None
    loaded: bool = False


class ModelsResponse(BaseModel):
    """Response payload for GET /models."""

    ollama_base_url: str
    models: list[ModelInfo] = Field(default_factory=list)
