"""Unit and live integration tests for the extraction layer."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.extractor import (
    LangExtractExtractor,
    OllamaStructuredExtractor,
    build_system_prompt,
    create_extractor,
)
from app.schema_loader import load_config

SAMPLE_COMPLETE_TRANSCRIPT = (
    "Service worker: Hello, support desk speaking. Which location or organisation are you calling from?\n"
    "Customer: Hi, this is Sunrise Care Home.\n"
    "Service worker: Thanks. What room is having the issue, and what type of sensor is it?\n"
    "Customer: It's room 102... sorry, I meant room 204. The bedsense unit there is taking ten minutes to send alerts.\n"
    "Service worker: Got it, delayed notification on the bedsense in room 204. What is the user ID of the affected resident?\n"
    "Customer: The user ID is U-4821."
)

SAMPLE_INCOMPLETE_TRANSCRIPT = (
    "Service worker: Support desk, how can I help?\n"
    "Customer: Hi, calling from Oakwood Manor. We have a pendant where alerts aren't arriving at all.\n"
    "Service worker: Okay, notifications not arriving on the pendant. Let me look into that."
)


def _mock_response(status_code: int, payload: dict | str) -> httpx.Response:
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    if isinstance(payload, dict):
        return httpx.Response(status_code=status_code, json=payload, request=request)
    return httpx.Response(status_code=status_code, text=payload, request=request)


@pytest.mark.asyncio
async def test_ollama_extractor_unit_complete_without_optional_sensor_id() -> None:
    cfg = load_config()
    extractor = OllamaStructuredExtractor(cfg.llm)

    fake_json = {
        "location_or_organisation": {"value": "Sunrise Care Home", "evidence": "this is Sunrise Care Home"},
        "room": {"value": "204", "evidence": "I meant room 204"},
        "sensor_id": {"value": None, "evidence": None},
        "sensor_type": {"value": "bedsense", "evidence": "The bedsense unit"},
        "issue": {"value": "delayed notification", "evidence": "taking ten minutes to send alerts"},
        "user_id": {"value": "U-4821", "evidence": "user ID is U-4821"},
    }
    mock_post = AsyncMock(
        return_value=_mock_response(200, {"message": {"content": json.dumps(fake_json)}})
    )

    with patch("httpx.AsyncClient.post", mock_post):
        result = await extractor.extract(SAMPLE_COMPLETE_TRANSCRIPT, cfg.fields)

    assert result.status == "complete"
    assert result.missing_required == []
    assert result.required_found == 5
    assert result.required_total == 5
    assert result.api_payload["room"] == "204"
    assert result.api_payload["sensor_id"] is None


@pytest.mark.asyncio
async def test_ollama_extractor_retries_without_think_on_400() -> None:
    cfg = load_config()
    extractor = OllamaStructuredExtractor(cfg.llm)

    fake_json = {
        "location_or_organisation": {"value": "Oakwood Manor", "evidence": "Oakwood Manor"},
        "room": {"value": None, "evidence": None},
        "sensor_id": {"value": None, "evidence": None},
        "sensor_type": {"value": "pendant", "evidence": "a pendant"},
        "issue": {"value": "notifications not arriving", "evidence": "alerts aren't arriving"},
        "user_id": {"value": None, "evidence": None},
    }

    mock_post = AsyncMock(
        side_effect=[
            _mock_response(400, '{"error":"think value is not supported for gemma3"}'),
            _mock_response(200, {"message": {"content": json.dumps(fake_json)}}),
            _mock_response(200, {"message": {"content": json.dumps(fake_json)}}),
        ]
    )

    with patch("httpx.AsyncClient.post", mock_post):
        first = await extractor.extract(SAMPLE_INCOMPLETE_TRANSCRIPT, cfg.fields, model="gemma3:4b")
        second = await extractor.extract(SAMPLE_INCOMPLETE_TRANSCRIPT, cfg.fields, model="gemma3:4b")

    assert first.status == "incomplete"
    assert first.missing_required == ["room", "user_id"]
    assert "gemma3:4b" in extractor._no_think_models
    # First call attempted with think=False then retried without think; second call skipped think directly.
    assert mock_post.call_count == 3
    assert "think" in mock_post.call_args_list[0].kwargs["json"]
    assert "think" not in mock_post.call_args_list[1].kwargs["json"]
    assert "think" not in mock_post.call_args_list[2].kwargs["json"]
    assert second.status == "incomplete"


@pytest.mark.asyncio
async def test_langextract_stub_raises_not_implemented() -> None:
    cfg = load_config()
    llm_cfg = cfg.llm.model_copy(update={"provider": "langextract"})
    extractor = create_extractor(llm_cfg)
    assert isinstance(extractor, LangExtractExtractor)
    with pytest.raises(NotImplementedError):
        await extractor.extract("hello", cfg.fields)


def test_system_prompt_includes_known_values_when_configured() -> None:
    cfg = load_config()
    fields = [
        f.model_copy(update={"known_values": ["Amersfoort", "Zorggroep Elde"]})
        if f.id == "location_or_organisation"
        else f
        for f in cfg.fields
    ]
    prompt = build_system_prompt(fields)
    assert "Amersfoort" in prompt
    assert "Zorggroep Elde" in prompt
    assert "Known names" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["qwen3:8b", "gemma3:4b"])
async def test_live_ollama_complete_and_incomplete_calls(model_name: str) -> None:
    cfg = load_config()
    extractor = OllamaStructuredExtractor(cfg.llm)
    health = await extractor.health_check()
    if not health["connected"]:
        pytest.skip("Local Ollama server is not running.")
    if model_name not in health["installed_models"]:
        pytest.skip(f"Model {model_name} is not installed in Ollama.")

    complete = await extractor.extract(SAMPLE_COMPLETE_TRANSCRIPT, cfg.fields, model=model_name)
    assert complete.status == "complete", f"Expected complete for {model_name}, got missing={complete.missing_required}"
    assert "Sunrise" in (complete.api_payload["location_or_organisation"] or "")
    assert complete.api_payload["room"] == "204"
    assert complete.api_payload["sensor_type"] == "bedsense"
    assert complete.api_payload["issue"] == "delayed notification"
    assert "4821" in (complete.api_payload["user_id"] or "")

    incomplete = await extractor.extract(SAMPLE_INCOMPLETE_TRANSCRIPT, cfg.fields, model=model_name)
    assert incomplete.status == "incomplete"
    assert "room" in incomplete.missing_required
    assert "user_id" in incomplete.missing_required
    assert incomplete.api_payload["sensor_type"] == "pendant"
    assert incomplete.api_payload["issue"] == "notifications not arriving"
