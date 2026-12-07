"""Extractor abstraction, Ollama structured-output extractor, and LangExtract stub."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from app.schema_loader import (
    ExtractedFieldResult,
    FieldDefinition,
    LLMConfig,
    build_extraction_json_schema,
    normalize_and_evaluate,
)


class ExtractorError(RuntimeError):
    """Raised when the extraction backend fails to produce valid structured data."""


class ExtractorConnectionError(ExtractorError):
    """Raised when the extraction backend cannot be reached."""


class ExtractionResult(BaseModel):
    """Complete structured extraction output ready for UI display and API dispatch."""

    status: Literal["complete", "incomplete"]
    required_found: int
    required_total: int
    missing_required: list[str]
    fields: list[ExtractedFieldResult]
    api_payload: dict[str, str | None]
    model: str
    provider: str
    extraction_time_ms: int


class BaseExtractor(ABC):
    """Pluggable interface for structured information extraction backends."""

    provider_name: str = "base"

    @abstractmethod
    async def extract(
        self,
        transcript: str,
        fields: list[FieldDefinition],
        model: str | None = None,
    ) -> ExtractionResult:
        """Extract structured field values from a call transcript."""

    @abstractmethod
    async def health_check(self) -> dict[str, Any]:
        """Return connectivity and available-model diagnostics for the provider."""


def build_system_prompt(fields: list[FieldDefinition]) -> str:
    """Build deterministic extraction instructions from configured field definitions."""
    field_lines: list[str] = []
    for field in fields:
        req_tag = "required" if field.required else "optional"
        if field.type == "choice" and field.options:
            options_str = ", ".join(f'"{opt}"' for opt in field.options)
            desc = (
                f"- `{field.id}` ({req_tag}, choice): {field.question} "
                f"Allowed values: [{options_str}, null]."
            )
        else:
            desc = f"- `{field.id}` ({req_tag}, extraction): {field.question}"
        if field.hint:
            desc += f" Hint: {field.hint}"
        if field.known_values:
            known_str = ", ".join(f'"{val}"' for val in field.known_values)
            desc += (
                " Known names (if the transcript contains a minor STT phonetic misspelling "
                f"that clearly refers to one of these, output the exact canonical name; "
                f"otherwise extract the spoken name as-is): [{known_str}]."
            )
        field_lines.append(desc)

    fields_block = "\n".join(field_lines)
    return (
        "You are an exact information extraction engine for technical support phone calls "
        "between a service worker and a customer.\n\n"
        "Extract the requested fields from the transcript and return valid JSON matching the schema. "
        "Each field must be an object with `value` and `evidence`.\n\n"
        "Strict rules:\n"
        "1. Only extract facts explicitly stated in the transcript. NEVER guess, infer unstated facts, "
        "copy another field's value (such as a device or sensor type) into an unrelated field, or invent IDs. "
        "If a field is NOT explicitly stated in the transcript, you MUST set BOTH `value` and `evidence` to null.\n"
        "2. Transcripts come from speech-to-text and may slightly misspell proper nouns (such as Dutch place or "
        "organisation names). Never substitute an unrelated common object for a location or organisation; if a "
        "misspelling clearly matches one of a field's known names, use that canonical spelling.\n"
        "3. If a speaker corrects or updates an earlier detail (e.g. 'room 102, sorry 104'), "
        "always use the latest corrected value.\n"
        "4. For `choice` fields, map clear natural descriptions to the exact allowed option string "
        "(e.g. 'alerts are taking ten minutes to show up' -> 'delayed notification'; "
        "'we aren't getting any alerts at all' -> 'notifications not arriving'; "
        "'the unit is completely dead' -> 'device not working'). If ambiguous or not stated, use null.\n"
        "5. For spoken room numbers or IDs, normalize clearly spoken digits/letters into a clean string "
        "(e.g. 'room two oh four' -> '204', 'user U dash four eight two one' -> 'U-4821').\n"
        "6. Whenever `value` is non-null, `evidence` MUST be a short verbatim quote from the transcript "
        "that directly states that specific field's value. For example, if a transcript says "
        "'calling from Pine Ridge about a pendant not working' and mentions no room or user ID, "
        "then `room` MUST be {\"value\": null, \"evidence\": null} and `user_id` MUST be {\"value\": null, \"evidence\": null}.\n\n"
        f"Fields to extract:\n{fields_block}"
    )


class OllamaStructuredExtractor(BaseExtractor):
    """Extractor powered by Ollama's native JSON-Schema structured outputs (/api/chat)."""

    provider_name = "ollama"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        # Track models that reject the `think` flag so we don't retry on every request.
        self._no_think_models: set[str] = set()

    async def extract(
        self,
        transcript: str,
        fields: list[FieldDefinition],
        model: str | None = None,
    ) -> ExtractionResult:
        cleaned_transcript = transcript.strip()
        if not cleaned_transcript:
            raise ValueError("Transcript cannot be empty.")

        target_model = (model or self.config.default_model).strip()
        schema = build_extraction_json_schema(fields)
        system_prompt = build_system_prompt(fields)

        payload: dict[str, Any] = {
            "model": target_model,
            "stream": False,
            "format": schema,
            "options": {"temperature": self.config.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Transcript:\n{cleaned_transcript}"},
            ],
        }
        if target_model not in self._no_think_models:
            payload["think"] = False

        started = time.perf_counter()
        raw_response = await self._post_chat(payload, target_model)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        content = raw_response.get("message", {}).get("content", "")
        if not content:
            raise ExtractorError(f"Ollama returned an empty message content for model '{target_model}'.")

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ExtractorError(f"Ollama returned invalid JSON: {exc}") from exc

        if not isinstance(parsed, dict):
            raise ExtractorError("Ollama structured output must be a JSON object.")

        field_results, api_payload, missing_required = normalize_and_evaluate(parsed, fields)
        required_total = sum(1 for f in fields if f.required)
        required_found = required_total - len(missing_required)
        status: Literal["complete", "incomplete"] = "complete" if not missing_required else "incomplete"

        return ExtractionResult(
            status=status,
            required_found=required_found,
            required_total=required_total,
            missing_required=missing_required,
            fields=field_results,
            api_payload=api_payload,
            model=target_model,
            provider=self.provider_name,
            extraction_time_ms=elapsed_ms,
        )

    async def _post_chat(self, payload: dict[str, Any], target_model: str) -> dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        try:
            async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
                response = await client.post(url, json=payload)

                if response.status_code == 400 and "think" in payload:
                    body_text = response.text.lower()
                    if "think" in body_text:
                        self._no_think_models.add(target_model)
                        retry_payload = {k: v for k, v in payload.items() if k != "think"}
                        response = await client.post(url, json=retry_payload)

                response.raise_for_status()
                return response.json()
        except httpx.ConnectError as exc:
            raise ExtractorConnectionError(
                f"Could not connect to Ollama at {self.base_url}. Is `ollama serve` running?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ExtractorConnectionError(
                f"Ollama request timed out after {self.config.timeout_seconds}s for model '{target_model}'."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip() or str(exc)
            raise ExtractorError(f"Ollama returned HTTP {exc.response.status_code}: {detail}") from exc

    async def health_check(self) -> dict[str, Any]:
        url = f"{self.base_url}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(url)
                response.raise_for_status()
                data = response.json()
                models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                return {"connected": True, "installed_models": models, "error": None}
        except Exception as exc:
            return {"connected": False, "installed_models": [], "error": str(exc)}


class LangExtractExtractor(BaseExtractor):
    """Placeholder adapter for plugging in Google's `langextract` library later.

    Integration contract when enabling `provider: langextract` in `config/questions.yaml`:
      1. Install `langextract` (`uv add langextract`).
      2. Convert `fields` into a prompt description and `lx.data.ExampleData` few-shot examples
         (or map `FieldDefinition` items to `lx.data.Extraction` classes/attributes).
      3. Run `lx.extract(..., language_model_type=lx.inference.OllamaLanguageModel, ...)` inside
         `asyncio.to_thread` using `self.config.base_url` and `target_model`.
      4. Map the returned extractions back through `normalize_and_evaluate(raw_data, fields)`
         and return an `ExtractionResult`.
    """

    provider_name = "langextract"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    async def extract(
        self,
        transcript: str,
        fields: list[FieldDefinition],
        model: str | None = None,
    ) -> ExtractionResult:
        raise NotImplementedError(
            "LangExtract provider is not configured yet. Install `langextract` and implement extract() here."
        )

    async def health_check(self) -> dict[str, Any]:
        return {
            "connected": False,
            "installed_models": [],
            "error": "LangExtract provider is not configured yet.",
        }


def create_extractor(config: LLMConfig) -> BaseExtractor:
    """Instantiate the configured extraction backend."""
    if config.provider == "ollama":
        return OllamaStructuredExtractor(config)
    if config.provider == "langextract":
        return LangExtractExtractor(config)
    raise ValueError(f"Unsupported LLM provider: {config.provider}")
