"""Configuration loading, dynamic JSON Schema building, and result normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "questions.yaml"

FieldType = Literal["extraction", "choice"]

_EMPTY_PLACEHOLDERS = {"", "null", "none", "n/a", "na", "unknown", "not mentioned", "unspecified"}


class FieldDefinition(BaseModel):
    """Definition of a single extractable question/slot."""

    id: str = Field(..., min_length=1, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    label: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    type: FieldType
    required: bool = True
    options: list[str] | None = None
    known_values: list[str] = Field(default_factory=list)
    hint: str | None = None

    @model_validator(mode="after")
    def validate_choice_options(self) -> FieldDefinition:
        if self.known_values:
            self.known_values = [val.strip() for val in self.known_values if val and val.strip()]
        if self.type == "choice":
            if not self.options:
                raise ValueError(f"Choice field '{self.id}' must define non-empty 'options'.")
            cleaned = [opt.strip() for opt in self.options if opt and opt.strip()]
            if len(cleaned) != len(self.options):
                raise ValueError(f"Choice field '{self.id}' contains empty options.")
            self.options = cleaned
        return self


class STTConfig(BaseModel):
    """Speech-to-text configuration."""

    model: str = "small"
    available_models: list[str] = Field(
        default_factory=lambda: ["small", "small.en", "medium", "large-v3-turbo"]
    )
    language: str | None = "en"
    device: str = "cpu"
    compute_type: str = "int8"
    vad_filter: bool = True


class LLMConfig(BaseModel):
    """LLM extraction backend configuration."""

    provider: Literal["ollama", "langextract"] = "ollama"
    base_url: str = "http://localhost:11434"
    default_model: str = "qwen3:8b"
    available_models: list[str] = Field(default_factory=lambda: ["qwen3:8b", "gemma3:4b"])
    temperature: float = 0.0
    timeout_seconds: float = 60.0


class AppConfig(BaseModel):
    """Top-level application configuration loaded from config/questions.yaml."""

    stt: STTConfig = Field(default_factory=STTConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    vocabulary_hints: list[str] = Field(default_factory=list)
    fields: list[FieldDefinition]

    @model_validator(mode="after")
    def validate_unique_field_ids(self) -> AppConfig:
        if not self.fields:
            raise ValueError("Configuration must define at least one field.")
        seen: set[str] = set()
        for field in self.fields:
            if field.id in seen:
                raise ValueError(f"Duplicate field id '{field.id}' in configuration.")
            seen.add(field.id)
        return self


class ExtractedFieldResult(BaseModel):
    """Normalized extraction outcome for one configured field."""

    id: str
    label: str
    question: str
    type: FieldType
    required: bool
    options: list[str] | None = None
    value: str | None = None
    evidence: str | None = None
    found: bool = False


def load_config(path: Path | None = None) -> AppConfig:
    """Load and validate application configuration from YAML."""
    config_path = path or DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return AppConfig.model_validate(raw)


def collect_vocabulary_hints(
    config: AppConfig,
    extra_hotwords: str | None = None,
) -> list[str]:
    """Merge global hints, field known_values, and runtime hotwords with case-insensitive dedup."""
    candidates: list[str] = list(config.vocabulary_hints)
    for field in config.fields:
        candidates.extend(field.known_values)
    if extra_hotwords:
        for chunk in extra_hotwords.replace("\n", ",").split(","):
            candidates.append(chunk)

    merged: list[str] = []
    seen: set[str] = set()
    for raw_item in candidates:
        cleaned = " ".join(str(raw_item).split()).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            merged.append(cleaned)
    return merged


def build_extraction_json_schema(fields: list[FieldDefinition]) -> dict[str, Any]:
    """Build a flat inline JSON Schema without $defs/$ref for Ollama structured outputs."""
    properties: dict[str, Any] = {}
    required_keys: list[str] = []

    for field in fields:
        required_keys.append(field.id)
        if field.type == "choice":
            assert field.options is not None
            value_schema: dict[str, Any] = {"enum": [*field.options, None]}
        else:
            value_schema = {"type": ["string", "null"]}

        properties[field.id] = {
            "type": "object",
            "properties": {
                "value": value_schema,
                "evidence": {"type": ["string", "null"]},
            },
            "required": ["value", "evidence"],
            "additionalProperties": False,
        }

    return {
        "type": "object",
        "properties": properties,
        "required": required_keys,
        "additionalProperties": False,
    }


def _clean_text(raw_val: Any) -> str | None:
    """Normalize string values and turn placeholder strings into None."""
    if raw_val is None:
        return None
    text = " ".join(str(raw_val).split()).strip()
    if text.lower() in _EMPTY_PLACEHOLDERS:
        return None
    return text


def _canonicalize_choice(value: str | None, options: list[str]) -> str | None:
    """Match a value against allowed choice options (case-insensitive exact match)."""
    if value is None:
        return None
    lowered = value.lower()
    for option in options:
        if option.lower() == lowered:
            return option
    return None


def normalize_and_evaluate(
    raw_data: dict[str, Any],
    fields: list[FieldDefinition],
) -> tuple[list[ExtractedFieldResult], dict[str, str | None], list[str]]:
    """Normalize raw model output, validate choice constraints, and compute missing required fields."""
    results: list[ExtractedFieldResult] = []
    api_payload: dict[str, str | None] = {}
    missing_required: list[str] = []

    for field in fields:
        entry = raw_data.get(field.id)
        if isinstance(entry, dict):
            raw_value = entry.get("value")
            raw_evidence = entry.get("evidence")
        else:
            raw_value = entry
            raw_evidence = None

        value = _clean_text(raw_value)
        evidence = _clean_text(raw_evidence)

        if field.type == "choice" and field.options:
            value = _canonicalize_choice(value, field.options)

        found = value is not None
        if not found:
            evidence = None

        if field.required and not found:
            missing_required.append(field.id)

        api_payload[field.id] = value
        results.append(
            ExtractedFieldResult(
                id=field.id,
                label=field.label,
                question=field.question,
                type=field.type,
                required=field.required,
                options=field.options,
                value=value,
                evidence=evidence,
                found=found,
            )
        )

    return results, api_payload, missing_required
